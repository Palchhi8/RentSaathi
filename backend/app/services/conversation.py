"""Conversation service handling incoming messages across channels.

Per PROJECT_SPEC.md:
"All chat logic lives in services, never in a channel library.
Channels implement one interface: send_text, send_photo, send_buttons, download_photo.
Bookings and messages store channel and chat id."
"""
import asyncio
import datetime
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.agent.loop import (
    detect_message_language,
    get_or_create_chat_state,
    run_turn,
)
from app.agent.tools import tool_escalate_to_owner
from app.channels.base import ChannelAdapter
from app.db import SessionLocal
from app.logging_config import booking_log_context
from app.models import (
    Booking,
    ChatState,
    CustomerProfile,
    DamageReport,
    Inspection,
    InspectionPhoto,
    Message,
    Owner,
    OwnerNotification,
    Setting,
    ToolExecution,
    Vehicle,
    VerificationDoc,
)
from app.routers.settings import get_or_create_settings
from app.services.bookings import (
    REQUIRED_INSPECTION_ANGLES,
    get_inspection_status,
    move,
    normalize_angle,
)
from app.services.owner_chat import link_owner_chat
from app.services.verification import (
    evaluate_and_record_licence,
    get_next_verification_step,
    get_or_create_customer_profile,
    is_customer_blocked,
    is_verification_submitted,
    save_private_verification_file,
)
from app.vision.compare import compare_inspection

logger = logging.getLogger(__name__)

UPLOAD_ROOT = os.path.abspath("uploads")

ANGLE_DISPLAY_NAMES = {
    "front": "front of the vehicle",
    "back": "back of the vehicle",
    "left": "left side of the vehicle",
    "right": "right side of the vehicle",
    "closeup": "close-up of dashboard / odometer",
}


# --- Plain Functions for Direct Testing & Modularity ---

def check_rate_limit(
    channel: str,
    chat_id: str,
    limit_per_minute: int,
    db: Session,
    now: Optional[datetime.datetime] = None,
) -> bool:
    """
    Check if a chat exceeds the rate limit per minute.
    Returns True if allowed, False if rate limit is exceeded.
    """
    if limit_per_minute <= 0:
        return True

    current_time = now or datetime.datetime.utcnow()
    window_start = current_time - datetime.timedelta(seconds=60)

    count = (
        db.query(Message)
        .filter(
            Message.channel == channel.strip().lower(),
            Message.chat_id == str(chat_id).strip(),
            Message.role == "user",
            Message.created_at >= window_start,
        )
        .count()
    )

    return count < limit_per_minute


def validate_photo_quality(
    photo_data: Union[str, bytes],
    min_dimension: int = 200,
    min_variance: float = 15.0,
) -> Tuple[bool, str]:
    """
    Validate photo resolution and sharpness (detects tiny or blurry images).
    Returns (is_valid, message).
    """
    try:
        if isinstance(photo_data, str):
            if not os.path.exists(photo_data):
                return False, "Photo file not found."
            img = cv2.imread(photo_data)
        else:
            nparr = np.frombuffer(photo_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return False, "Unable to read image. Please send a valid photo (JPEG or PNG)."

        height, width = img.shape[:2]
        if width < min_dimension or height < min_dimension:
            return False, f"Photo is too small ({width}x{height} pixels). Please send a clear, full-size photo."

        # Compute blur variance using Laplacian operator
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if variance < min_variance:
            return False, "The photo is too blurry or out of focus. Please retake a clear, steady photo in good lighting."

        return True, "Photo quality OK."
    except Exception as e:
        logger.exception("Error during photo quality check: %s", e)
        return False, f"Error verifying photo quality: {str(e)}"


def get_active_inspection_target(
    db: Session,
    channel: str,
    chat_id: str,
) -> Optional[Tuple[Booking, str]]:
    """
    Find customer's active booking requiring inspection photos.
    Returns (Booking, 'pickup') or (Booking, 'return') or None.
    Priority:
    1. Booking with status 'confirmed' -> pickup inspection
    2. Booking with status 'picked_up' -> return inspection
    """
    channel_clean = channel.strip().lower()
    chat_id_clean = str(chat_id).strip()

    # 1. Pickup inspection (status = confirmed)
    pickup_booking = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == channel_clean,
            Booking.customer_chat_id == chat_id_clean,
            Booking.status == "confirmed",
        )
        .order_by(Booking.id.desc())
        .first()
    )
    if pickup_booking:
        return pickup_booking, "pickup"

    # 2. Return inspection (status = picked_up)
    return_booking = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == channel_clean,
            Booking.customer_chat_id == chat_id_clean,
            Booking.status == "picked_up",
        )
        .order_by(Booking.id.desc())
        .first()
    )
    if return_booking:
        return return_booking, "return"

    return None


def get_next_expected_angle(
    db: Session,
    booking_id: int,
    kind: str,
) -> Optional[str]:
    """
    Get the next missing angle in REQUIRED_INSPECTION_ANGLES for the specified kind.
    Returns None if all 5 angles have been uploaded.
    """
    status_data = get_inspection_status(db, booking_id)
    missing = status_data[kind]["missing"]
    return missing[0] if missing else None


def save_inspection_photo_step(
    db: Session,
    booking: Booking,
    kind: str,
    angle: str,
    photo_data: Union[str, bytes],
    upload_root: Optional[str] = None,
) -> Tuple[InspectionPhoto, int, Optional[str]]:
    """
    Save an inspection photo file and update database record.
    Returns (photo_record, total_uploaded_for_kind, next_expected_angle).
    """
    root = upload_root or UPLOAD_ROOT
    kind_clean = kind.strip().lower()
    angle_clean = normalize_angle(angle)

    dest_dir = os.path.join(root, str(booking.id), kind_clean)
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"{angle_clean}.jpg")

    # Write file to disk
    if isinstance(photo_data, str) and os.path.exists(photo_data):
        with open(photo_data, "rb") as src, open(dest_path, "wb") as dst:
            dst.write(src.read())
    elif isinstance(photo_data, bytes):
        with open(dest_path, "wb") as dst:
            dst.write(photo_data)
    else:
        raise ValueError("Invalid photo data provided.")

    # Get or create Inspection record
    inspection = (
        db.query(Inspection)
        .filter(Inspection.booking_id == booking.id, Inspection.kind == kind_clean)
        .first()
    )
    if not inspection:
        inspection = Inspection(
            booking_id=booking.id,
            kind=kind_clean,
            created_at=datetime.datetime.utcnow(),
        )
        db.add(inspection)
        db.commit()
        db.refresh(inspection)

    # Add or update InspectionPhoto record
    existing_photo = (
        db.query(InspectionPhoto)
        .filter(
            InspectionPhoto.inspection_id == inspection.id,
            InspectionPhoto.angle == angle_clean,
        )
        .first()
    )
    if existing_photo:
        existing_photo.file_path = dest_path
        existing_photo.taken_at = datetime.datetime.utcnow()
        photo_record = existing_photo
    else:
        photo_record = InspectionPhoto(
            inspection_id=inspection.id,
            angle=angle_clean,
            file_path=dest_path,
            taken_at=datetime.datetime.utcnow(),
        )
        db.add(photo_record)

    db.commit()
    db.refresh(photo_record)

    # Determine progress
    status_data = get_inspection_status(db, booking.id)
    uploaded_count = len(status_data[kind_clean]["uploaded"])
    missing_angles = status_data[kind_clean]["missing"]
    next_angle = missing_angles[0] if missing_angles else None

    return photo_record, uploaded_count, next_angle


def format_owner_notification(kind: str, payload: Dict[str, Any]) -> str:
    """Format human-friendly text for owner notifications."""
    if kind == "escalation":
        channel = payload.get("channel", "chat")
        chat_id = payload.get("chat_id", "unknown")
        reason = payload.get("reason", "Customer inquiry")
        reply = payload.get("suggested_reply", "")
        return (
            f"🚨 [Customer Escalation]\n"
            f"Channel: {channel} (Chat: {chat_id})\n"
            f"Reason: {reason}\n"
            f"Suggested Reply: {reply}"
        )
    elif kind == "damage_finding":
        bid = payload.get("booking_id")
        new_dam = payload.get("new_damage", False)
        conf = payload.get("confidence", 0.0)
        token = payload.get("report_token", "")
        return (
            f"🔍 [Damage Review Required]\n"
            f"Booking #{bid} has been returned.\n"
            f"New Damage Detected: {'YES' if new_dam else 'No'}\n"
            f"Confidence: {int(conf * 100)}%\n"
            f"Report Token: {token}"
        )
    elif kind == "pickup_completed":
        bid = payload.get("booking_id")
        return f"🛵 [Vehicle Picked Up]\nBooking #{bid} pickup inspection complete. Vehicle is on the road!"
    elif kind == "booking_created":
        bid = payload.get("booking_id")
        name = payload.get("customer_name", "Customer")
        return f"📋 [New Quoted Booking]\nBooking #{bid} for {name} has been created."
    else:
        return f"🔔 [{kind.upper()}]\n{json.dumps(payload, indent=2)}"


def notify_owner(
    db: Session,
    kind: str,
    payload: Dict[str, Any],
    adapter: Optional[ChannelAdapter] = None,
) -> OwnerNotification:
    """
    Send owner notification. Reads owner.telegram_chat_id strictly from database, never from .env.
    If no owner chat is linked, stores as OwnerNotification with delivered=False.
    """
    owner = db.query(Owner).first()
    owner_chat_id = owner.telegram_chat_id if owner else None
    bid = payload.get("booking_id") if isinstance(payload, dict) else None

    with booking_log_context(int(bid) if isinstance(bid, (int, str)) and str(bid).isdigit() else None):
        delivered = False
        if owner_chat_id and adapter is not None:
            try:
                text = format_owner_notification(kind, payload)
                coro = adapter.send_text(chat_id=str(owner_chat_id), text=text)
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(coro)
                    delivered = True
                except RuntimeError:
                    delivered = asyncio.run(coro)
            except Exception as e:
                logger.warning("Failed to deliver notification to owner chat %s: %s", owner_chat_id, e)
                delivered = False

        notif = OwnerNotification(
            kind=kind,
            payload_json=json.dumps(payload),
            delivered=delivered,
        )
        db.add(notif)
        db.commit()
        db.refresh(notif)
        logger.info("Owner notification stored (kind=%s, delivered=%s)", kind, delivered)
        return notif


async def send_owner_comparison_review(
    db: Session,
    booking: Booking,
    report: DamageReport,
    compare_res: Dict[str, Any],
    adapter: Optional[ChannelAdapter] = None,
) -> None:
    """
    Send owner message after each comparison: highlighted photo, description, confidence,
    and buttons Confirm damage / Dismiss.
    """
    owner = db.query(Owner).first()
    owner_chat_id = owner.telegram_chat_id if owner else None

    # Always record OwnerNotification row in database
    notify_owner(
        db=db,
        kind="damage_finding",
        payload={
            "booking_id": booking.id,
            "report_id": report.id,
            "new_damage": compare_res.get("overall_new_damage", False),
            "confidence": compare_res.get("overall_confidence", 0.0),
            "report_token": booking.report_token,
        },
        adapter=adapter,
    )

    if not owner_chat_id or adapter is None:
        return

    # Find the best representative angle
    angles = compare_res.get("angles", [])
    damaged_angles = [a for a in angles if a.get("new_damage")]
    target_angle = damaged_angles[0] if damaged_angles else (angles[0] if angles else {})

    desc = target_angle.get("description") or (
        "New damage detected" if compare_res.get("overall_new_damage") else "No new damage detected"
    )
    conf = compare_res.get("overall_confidence", 0.0)
    highlight_path = target_angle.get("highlight_path")

    caption = (
        f"🔍 [Inspection Review] Booking #{booking.id} ({booking.customer_name})\n"
        f"AI Referee: {desc}\n"
        f"Confidence: {int(conf * 100)}%"
    )

    if highlight_path and os.path.exists(highlight_path):
        try:
            await adapter.send_photo(chat_id=str(owner_chat_id), photo=highlight_path, caption=caption)
        except Exception as e:
            logger.warning("Failed to send highlight photo to owner: %s", e)
    else:
        try:
            await adapter.send_text(chat_id=str(owner_chat_id), text=caption)
        except Exception as e:
            logger.warning("Failed to send review caption to owner: %s", e)

    # Send interactive buttons: Confirm Damage / Dismiss
    buttons = [
        ("⚠️ Confirm Damage", f"decision:{report.id}:confirm"),
        ("✅ Dismiss", f"decision:{report.id}:dismiss"),
    ]
    try:
        await adapter.send_buttons(
            chat_id=str(owner_chat_id),
            text=f"Owner action required for Booking #{booking.id}:",
            buttons=buttons,
        )
    except Exception as e:
        logger.warning("Failed to send decision buttons to owner: %s", e)


# --- Verification Helpers ---

async def _send_verification_step_prompt(
    db: Session,
    channel: str,
    chat_id: str,
    profile: CustomerProfile,
    shop_settings: Setting,
    adapter: Optional[ChannelAdapter],
    prefix_msg: str = "",
) -> Dict[str, Any]:
    """Prompt customer for the next missing verification step using channel UI controls."""
    next_step = get_next_verification_step(db, profile)
    profile.verification_step = next_step or "completed"
    db.commit()

    if next_step == "awaiting_phone":
        msg = (
            f"{prefix_msg}Before we confirm your booking, please share your phone number "
            "using the 'Share Phone Number' button below."
        )
        already_sent = False
        if adapter and hasattr(adapter, "send_contact_request"):
            already_sent = await adapter.send_contact_request(
                chat_id=chat_id,
                text=msg,
                button_label="📱 Share Phone Number",
            )
        return {"type": "verification_prompt", "step": "awaiting_phone", "text": msg, "already_sent": already_sent}

    if next_step == "awaiting_licence":
        msg = f"{prefix_msg}Thank you! Now please send a clear photo of your driving licence."
        return {"type": "verification_prompt", "step": "awaiting_licence", "text": msg, "already_sent": False}

    if next_step == "awaiting_selfie":
        msg = (
            f"{prefix_msg}Driving licence received! Now please send a selfie photo of yourself "
            "holding your driving licence."
        )
        return {"type": "verification_prompt", "step": "awaiting_selfie", "text": msg, "already_sent": False}

    if next_step == "awaiting_terms":
        terms = (getattr(shop_settings, "rental_terms_text", "") or "").strip()
        if not terms:
            terms = "Please confirm that you accept our rental terms and vehicle care responsibilities."
        msg = f"{prefix_msg}Please review and accept our Rental Terms to proceed:\n\n{terms}"
        already_sent = False
        if adapter:
            already_sent = await adapter.send_buttons(
                chat_id=chat_id,
                text=msg,
                buttons=[
                    ("✅ I Accept Terms", "terms:accept"),
                    ("❌ Decline", "terms:decline"),
                ],
            )
        return {"type": "verification_prompt", "step": "awaiting_terms", "text": msg, "already_sent": already_sent}

    # Verification complete: generate Razorpay payment link if a quoted booking awaits payment
    quoted = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == channel,
            Booking.customer_chat_id == chat_id,
            Booking.status == "quoted",
        )
        .order_by(Booking.id.desc())
        .first()
    )
    if quoted:
        from app.services.payments import create_razorpay_payment_link, razorpay_mode

        if razorpay_mode() != "not_configured":
            try:
                pay_res = create_razorpay_payment_link(db, quoted.id)
                return {
                    "type": "verification_completed",
                    "step": "completed",
                    "text": f"{prefix_msg}✅ Verification and terms recorded!\n\n{pay_res['message']}",
                    "already_sent": False,
                }
            except Exception as e:
                logger.warning("Could not create post-verification payment link for booking #%s: %s", quoted.id, e)

    return {
        "type": "verification_completed",
        "step": "completed",
        "text": f"{prefix_msg}✅ Verification and rental terms acceptance recorded! We can now proceed with your booking.",
        "already_sent": False,
    }


def _should_capture_verification_photo(
    db: Session,
    channel: str,
    chat_id: str,
    shop_settings: Setting,
) -> Optional[CustomerProfile]:
    """Return profile if incoming photo should go to KYC verification instead of vehicle inspection."""
    if not getattr(shop_settings, "verification_required", False):
        return None
    profile = (
        db.query(CustomerProfile)
        .filter(CustomerProfile.channel == channel, CustomerProfile.chat_id == chat_id)
        .first()
    )
    if not profile or profile.status == "blocked":
        return None
    if profile.verification_step in ("awaiting_licence", "awaiting_selfie"):
        return profile
    has_quoted = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == channel,
            Booking.customer_chat_id == chat_id,
            Booking.status == "quoted",
        )
        .first()
        is not None
    )
    if has_quoted and get_next_verification_step(db, profile) in ("awaiting_licence", "awaiting_selfie"):
        return profile
    return None


# --- Central Incoming Handler ---

async def handle_incoming(
    channel: str,
    chat_id: str,
    text: Optional[str] = None,
    photo: Optional[Union[str, bytes]] = None,
    contact_phone: Optional[str] = None,
    contact_name: Optional[str] = None,
    adapter: Optional[ChannelAdapter] = None,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """
    Central router for all incoming customer interactions.
    Handles rate limiting, commands, verification flow, LLM text turns, and 5-angle inspection photo flows.
    """
    session = db or SessionLocal()
    close_session = db is None

    try:
        channel_clean = channel.strip().lower()
        chat_id_clean = str(chat_id).strip()

        # 1. Enforce rate limit per chat
        shop_settings = get_or_create_settings(session)
        rate_limit = shop_settings.rate_limit_per_minute

        if not check_rate_limit(channel_clean, chat_id_clean, rate_limit, session):
            limit_msg = "You are sending messages too quickly. Please wait a moment before trying again."
            return {"type": "rate_limited", "text": limit_msg}

        # 2. Command handling
        if text:
            cleaned_text = text.strip()
            if cleaned_text.startswith("/start"):
                welcome_msg = (
                    "Namaste! Welcome to RentSaathi - your friendly two-wheeler rental assistant in Goa. 🛵🌴\n\n"
                    "How can I help you today? You can ask to book a scooter or bike, check prices, "
                    "or link your shop owner account using /link <code>."
                )
                return {"type": "command", "text": welcome_msg}

            elif cleaned_text.startswith("/help"):
                help_msg = (
                    "RentSaathi Assistant Help:\n\n"
                    "• Bookings: Ask in English, Hindi, or Hinglish (e.g., 'I need a scooter for 3 days')\n"
                    "• Inspections: Send vehicle photos when prompted during pickup and return\n"
                    "• /new: Clear conversation history (keeps your bookings and photos safe)\n"
                    "• /link <code>: Link your Telegram account as shop owner using the dashboard code\n"
                    "• /start: Welcome message\n"
                    "• /help: Show this guide"
                )
                return {"type": "command", "text": help_msg}

            elif cleaned_text.startswith("/new"):
                chat_state = get_or_create_chat_state(session, channel_clean, chat_id_clean)
                lang = chat_state.language_preference
                if not lang:
                    last_user_msg = (
                        session.query(Message)
                        .filter(
                            Message.channel == channel_clean,
                            Message.chat_id == chat_id_clean,
                            Message.role == "user",
                        )
                        .order_by(Message.id.desc())
                        .first()
                    )
                    lang = detect_message_language(last_user_msg.content) if last_user_msg else "english"

                # Clear ONLY conversation history & unconsumed tool log (keep bookings, photos, language pref)
                session.query(Message).filter(
                    Message.channel == channel_clean,
                    Message.chat_id == chat_id_clean,
                ).delete(synchronize_session=False)
                session.query(ToolExecution).filter(
                    ToolExecution.channel == channel_clean,
                    ToolExecution.chat_id == chat_id_clean,
                ).delete(synchronize_session=False)
                session.commit()

                if lang == "hindi":
                    cleared_msg = "बातचीत का इतिहास साफ़ कर दिया गया है! आपकी बुकिंग और फोटो सुरक्षित हैं। बताइए, मैं आपकी क्या मदद कर सकता हूँ?"
                elif lang == "hinglish":
                    cleared_msg = "Conversation history clear ho gaya hai! Aapki bookings aur photos safe hain. Batayein, main aapki kya madad kar sakta hoon?"
                else:
                    cleared_msg = "Conversation history cleared! Your bookings and inspection photos are safe. How can I help you today?"
                return {"type": "command", "text": cleared_msg}

            elif cleaned_text.startswith("/link"):
                parts = cleaned_text.split()
                if len(parts) < 2:
                    return {
                        "type": "command",
                        "text": "Please provide your 6-character link code from the dashboard: /link <code>",
                    }
                code = parts[1].strip()
                try:
                    link_owner_chat(code=code, channel=channel_clean, chat_id=chat_id_clean, db=session)
                    link_success_msg = (
                        "Owner account linked successfully! You will now receive booking alerts, "
                        "customer escalations, and damage reports directly in this chat."
                    )
                    return {"type": "command", "text": link_success_msg}
                except ValueError as ve:
                    return {"type": "command", "text": f"Linking failed: {str(ve)}"}

            elif cleaned_text.startswith("/charge"):
                parts = cleaned_text.split()
                if len(parts) < 3:
                    return {
                        "type": "command",
                        "text": "Usage: /charge <report_id> <amount_in_inr> (e.g. /charge 1 500)",
                    }
                try:
                    rep_id = int(parts[1])
                    charge_amt = float(parts[2])
                    from app.services.reports import apply_owner_decision
                    rep = apply_owner_decision(session, rep_id, "confirmed", charge_amt, adapter=adapter)
                    return {
                        "type": "command",
                        "text": f"✅ Damage charge of ₹{charge_amt:.2f} confirmed for Booking #{rep.booking_id}. Rental closed. Invoice generated.",
                    }
                except Exception as e:
                    return {"type": "command", "text": f"Error applying damage charge: {str(e)}"}

            elif cleaned_text in ("/terms_accept", "/terms_decline"):
                profile = get_or_create_customer_profile(session, channel_clean, chat_id_clean)
                if cleaned_text == "/terms_accept":
                    profile.terms_accepted_at = datetime.datetime.utcnow()
                    profile.terms_accepted_text = getattr(shop_settings, "rental_terms_text", "") or ""
                    session.commit()
                    return await _send_verification_step_prompt(
                        session, channel_clean, chat_id_clean, profile, shop_settings, adapter
                    )
                else:
                    return {
                        "type": "verification_declined",
                        "text": "You declined the rental terms. Booking confirmation is paused until terms are accepted.",
                        "already_sent": False,
                    }

        # 2b. Shared phone contact message
        if contact_phone:
            profile = get_or_create_customer_profile(
                session, channel_clean, chat_id_clean, full_name=contact_name
            )
            profile.phone = str(contact_phone).strip()
            session.commit()
            return await _send_verification_step_prompt(
                session,
                channel_clean,
                chat_id_clean,
                profile,
                shop_settings,
                adapter,
                prefix_msg=f"Phone number ({profile.phone}) saved! ",
            )

        # 3. Photo message handling
        if photo is not None:
            # Check photo quality (resolution & blur)
            is_valid, quality_msg = validate_photo_quality(photo)
            if not is_valid:
                return {"type": "photo_rejected", "text": quality_msg}

            # Route verification photos (licence / selfie) before vehicle inspection if onboarding is active
            ver_profile = _should_capture_verification_photo(
                session, channel_clean, chat_id_clean, shop_settings
            )
            if ver_profile is not None:
                step = get_next_verification_step(session, ver_profile)
                if step in ("awaiting_licence", "awaiting_selfie"):
                    kind = "licence" if step == "awaiting_licence" else "selfie"
                    saved_path = save_private_verification_file(ver_profile.id, kind, photo)
                    if kind == "licence":
                        _, payload, flags = evaluate_and_record_licence(
                            db=session,
                            profile=ver_profile,
                            file_path=saved_path,
                        )
                        if flags:
                            notify_owner(
                                db=session,
                                kind="verification_flagged",
                                payload={
                                    "profile_id": ver_profile.id,
                                    "chat_id": chat_id_clean,
                                    "flags": flags,
                                    "extracted": payload,
                                },
                                adapter=adapter,
                            )
                    else:
                        doc = VerificationDoc(
                            profile_id=ver_profile.id,
                            kind="selfie",
                            file_path=saved_path,
                            extracted_json="{}",
                        )
                        session.add(doc)
                        session.commit()
                    return await _send_verification_step_prompt(
                        session, channel_clean, chat_id_clean, ver_profile, shop_settings, adapter
                    )

            # Locate active booking & inspection kind
            target = get_active_inspection_target(session, channel_clean, chat_id_clean)
            if not target:
                no_target_msg = (
                    "I received your photo, but you don't currently have an active pickup or return inspection. "
                    "If you'd like to book a vehicle or need assistance, just send me a message!"
                )
                return {"type": "photo_ignored", "text": no_target_msg}

            booking, kind = target
            with booking_log_context(booking.id):
                next_angle = get_next_expected_angle(session, booking.id, kind)
                if not next_angle:
                    return {
                        "type": "photo_ignored",
                        "text": f"All photos for {kind} inspection have already been recorded.",
                    }

                # Save the photo as the next expected angle
                _, uploaded_count, following_angle = save_inspection_photo_step(
                    db=session,
                    booking=booking,
                    kind=kind,
                    angle=next_angle,
                    photo_data=photo,
                )
                logger.info("Recorded %s photo (%s): %d/5", kind, next_angle, uploaded_count)

                # If not yet complete, prompt for the following angle
                if following_angle is not None:
                    next_desc = ANGLE_DISPLAY_NAMES.get(following_angle, following_angle)
                    step_msg = (
                        f"Photo {uploaded_count} of 5 ({ANGLE_DISPLAY_NAMES.get(next_angle, next_angle)}) received! "
                        f"Please send Photo {uploaded_count + 1} of 5: {next_desc}."
                    )
                    return {
                        "type": "inspection_step",
                        "text": step_msg,
                        "kind": kind,
                        "uploaded_count": uploaded_count,
                        "next_angle": following_angle,
                    }

                # On the 5th photo: finalise
                if kind == "pickup":
                    move(booking, "picked_up", db=session)
                    session.commit()
                    notify_owner(
                        db=session,
                        kind="pickup_completed",
                        payload={"booking_id": booking.id},
                        adapter=adapter,
                    )
                    pickup_done_msg = (
                        "Pickup inspection complete! All 5 photos recorded. Your rental has started. "
                        "Enjoy your ride in Goa and ride safely! When returning the vehicle, send your return photos here."
                    )
                    return {
                        "type": "inspection_completed",
                        "kind": "pickup",
                        "status": "picked_up",
                        "text": pickup_done_msg,
                    }

                elif kind == "return":
                    # Verify all photo files actually exist on disk before comparison
                    pairs = []
                    missing_files = []
                    for a in REQUIRED_INSPECTION_ANGLES:
                        p_path = os.path.join(UPLOAD_ROOT, str(booking.id), "pickup", f"{a}.jpg")
                        r_path = os.path.join(UPLOAD_ROOT, str(booking.id), "return", f"{a}.jpg")
                        if not os.path.exists(p_path) or not os.path.exists(r_path):
                            missing_files.append(a)
                        pairs.append((a, p_path, r_path))

                    if missing_files:
                        # Remove missing return records so customer can re-upload seamlessly
                        ret_insp = (
                            session.query(Inspection)
                            .filter(Inspection.booking_id == booking.id, Inspection.kind == "return")
                            .first()
                        )
                        if ret_insp:
                            session.query(InspectionPhoto).filter(
                                InspectionPhoto.inspection_id == ret_insp.id,
                                InspectionPhoto.angle.in_(missing_files),
                            ).delete(synchronize_session=False)
                            session.commit()
                        missing_list = ", ".join(missing_files)
                        return {
                            "type": "retake_required",
                            "retake_angles": missing_files,
                            "text": f"Some inspection photos are missing ({missing_list}). Please re-send: {ANGLE_DISPLAY_NAMES.get(missing_files[0], missing_files[0])}.",
                        }

                    report_dir = os.path.join(UPLOAD_ROOT, str(booking.id), "report")
                    os.makedirs(report_dir, exist_ok=True)
                    compare_res = compare_inspection(pairs, highlight_out_dir=report_dir)

                    # Handle vision LLM provider errors or timeouts gracefully
                    if any(a.get("llm_error") for a in compare_res.get("angles", [])):
                        total_retries = max((a.get("retry_count", 0) for a in compare_res.get("angles", []) if a.get("llm_error")), default=0)
                        logger.error("Vision LLM provider error/timeout during return comparison (retry_count=%d)", total_retries)
                        notify_owner(
                            db=session,
                            kind="llm_error",
                            payload={
                                "booking_id": booking.id,
                                "channel": channel_clean,
                                "chat_id": chat_id_clean,
                                "retry_count": total_retries,
                                "error": "Vision LLM provider error or timeout during return inspection",
                            },
                            adapter=adapter,
                        )
                        return {
                            "type": "llm_error",
                            "text": (
                                "Sorry, our AI inspection service is temporarily busy. "
                                "Please try sending your last photo again in a moment — our shop owner has been notified to help!"
                            ),
                        }

                    # Check if retake required by LLM referee
                    retake_angles = [
                        a["angle"]
                        for a in compare_res.get("angles", [])
                        if not a.get("photo_quality_ok", True)
                    ]
                    if retake_angles:
                        ret_insp = (
                            session.query(Inspection)
                            .filter(Inspection.booking_id == booking.id, Inspection.kind == "return")
                            .first()
                        )
                        if ret_insp:
                            session.query(InspectionPhoto).filter(
                                InspectionPhoto.inspection_id == ret_insp.id,
                                InspectionPhoto.angle.in_(retake_angles),
                            ).delete(synchronize_session=False)
                            session.commit()
                        retake_list = ", ".join(retake_angles)
                        retake_msg = f"Our referee requires clearer photos for: {retake_list}. Please re-send {ANGLE_DISPLAY_NAMES.get(retake_angles[0], retake_angles[0])}."
                        return {
                            "type": "retake_required",
                            "retake_angles": retake_angles,
                            "text": retake_msg,
                        }

                    # Now move picked_up -> returned -> under_review
                    move(booking, "returned", db=session)
                    session.commit()

                    # Record damage report and transition to under_review
                    report = DamageReport(
                        booking_id=booking.id,
                        findings_json=json.dumps(compare_res.get("angles", [])),
                        confidence=compare_res.get("overall_confidence", 0.0),
                        owner_decision="pending",
                        damage_charge=0.0,
                    )
                    session.add(report)
                    move(booking, "under_review", db=session)
                    session.commit()

                    # Notify owner with highlighted photo, description, confidence, and action buttons
                    await send_owner_comparison_review(
                        db=session,
                        booking=booking,
                        report=report,
                        compare_res=compare_res,
                        adapter=adapter,
                    )

                    return_done_msg = (
                        "Return inspection complete! All 5 photos received. Our AI referee has analyzed the vehicle "
                        "and submitted the review to the shop owner. We will confirm your rental closure shortly. "
                        "Thank you for choosing RentSaathi!"
                    )
                    return {
                        "type": "inspection_completed",
                        "kind": "return",
                        "status": "under_review",
                        "text": return_done_msg,
                    }

        # 4. Handle customer terms reply by text if awaiting terms acceptance
        if text and getattr(shop_settings, "verification_required", False):
            profile_check = (
                session.query(CustomerProfile)
                .filter(CustomerProfile.channel == channel_clean, CustomerProfile.chat_id == chat_id_clean)
                .first()
            )
            if profile_check and profile_check.verification_step == "awaiting_terms":
                t_norm = text.strip().lower()
                if t_norm in ("accept", "i accept", "i accept terms", "agree", "i agree", "yes", "haan", "ok"):
                    profile_check.terms_accepted_at = datetime.datetime.utcnow()
                    profile_check.terms_accepted_text = getattr(shop_settings, "rental_terms_text", "") or ""
                    session.commit()
                    return await _send_verification_step_prompt(
                        session, channel_clean, chat_id_clean, profile_check, shop_settings, adapter
                    )

        # 4b. Handle customer messaging mid-inspection vs standard agent turn
        if text:
            target = get_active_inspection_target(session, channel_clean, chat_id_clean)
            if target:
                booking, kind = target
                insp_info = get_inspection_status(session, booking.id)[kind]
                uploaded_count = len(insp_info["uploaded"])
                missing_angles = insp_info["missing"]
                if 0 < uploaded_count < 5 and missing_angles:
                    with booking_log_context(booking.id):
                        next_angle = missing_angles[0]
                        next_desc = ANGLE_DISPLAY_NAMES.get(next_angle, next_angle)
                        lowered = text.strip().lower()
                        escalation_keywords = (
                            "discount", "damage", "broken", "accident",
                            "complaint", "problem", "issue", "scratch", "dent", "owner",
                        )
                        if any(w in lowered for w in escalation_keywords):
                            tool_escalate_to_owner(
                                db=session,
                                channel=channel_clean,
                                chat_id=chat_id_clean,
                                reason=f"Mid-inspection issue on Booking #{booking.id}: {text.strip()}",
                                suggested_reply="",
                                adapter=adapter,
                            )
                            return {
                                "type": "mid_inspection_escalated",
                                "text": (
                                    f"I have notified the shop owner about your message. "
                                    f"Whenever you're ready, we're on Photo {uploaded_count + 1} of 5 ({next_desc}) for your {kind} inspection."
                                ),
                            }
                        logger.info("Customer messaged mid-%s-inspection (%d/5); reminding next angle=%s", kind, uploaded_count, next_angle)
                        return {
                            "type": "mid_inspection_reminder",
                            "kind": kind,
                            "next_angle": next_angle,
                            "text": (
                                f"Your {kind} inspection is in progress ({uploaded_count} of 5 photos received). "
                                f"Please send Photo {uploaded_count + 1} of 5: {next_desc}."
                            ),
                        }

            reply_text = run_turn(
                channel=channel_clean,
                chat_id=chat_id_clean,
                user_text=text.strip(),
                db=session,
                adapter=adapter,
            )

            # If verification was just triggered (e.g. awaiting_phone), prompt with channel contact button
            if getattr(shop_settings, "verification_required", False):
                profile_after = (
                    session.query(CustomerProfile)
                    .filter(CustomerProfile.channel == channel_clean, CustomerProfile.chat_id == chat_id_clean)
                    .first()
                )
                if (
                    profile_after
                    and profile_after.status != "blocked"
                    and profile_after.verification_step == "awaiting_phone"
                    and adapter
                    and hasattr(adapter, "send_contact_request")
                ):
                    if reply_text:
                        await adapter.send_text(chat_id=chat_id_clean, text=reply_text)
                    ver_prompt = await _send_verification_step_prompt(
                        session, channel_clean, chat_id_clean, profile_after, shop_settings, adapter
                    )
                    return {
                        "type": "agent_turn",
                        "text": f"{reply_text}\n\n{ver_prompt['text']}".strip(),
                        "already_sent": True,
                    }

            return {"type": "agent_turn", "text": reply_text}

        return {"type": "empty", "text": ""}

    finally:
        if close_session:
            session.close()
