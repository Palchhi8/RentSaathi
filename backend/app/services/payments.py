"""Razorpay payments service: mode detection, payment links, and webhook processing.

Per PROJECT_SPEC.md:
"Payments: Razorpay (test mode now, live keys later with no code change), signed webhook."
"In test mode, every payment message to the customer says it is a test payment with no real money."
"Missing keys give a clear configuration error, never a fake link."
"""
import hashlib
import hmac
import json
import logging
import re
from typing import Any, Dict, Optional, Tuple

import razorpay
from sqlalchemy.orm import Session

from app.channels.base import ChannelAdapter
from app.config import settings
from app.logging_config import booking_log_context
from app.models import Booking
from app.services.bookings import move

logger = logging.getLogger(__name__)


def razorpay_mode() -> str:
    """
    Detect Razorpay mode from key prefix.
    Returns:
        'test' if key starts with 'rzp_test_'
        'live' if key starts with 'rzp_live_'
        'not_configured' if empty or invalid prefix
    """
    key = (settings.razorpay_key_id or "").strip()
    if key.startswith("rzp_test_"):
        return "test"
    elif key.startswith("rzp_live_"):
        return "live"
    else:
        return "not_configured"


def create_razorpay_payment_link(db: Session, booking_id: int) -> Dict[str, Any]:
    """
    Create a Razorpay payment link for the booking's advance amount.
    Enforces honest mode detection and clear error reporting when unconfigured.
    """
    with booking_log_context(booking_id):
        mode = razorpay_mode()
        if mode == "not_configured":
            raise ValueError("Razorpay payment integration is not configured. Missing valid API keys.")

        booking = db.query(Booking).filter(Booking.id == booking_id).first()
        if not booking:
            raise ValueError(f"Booking #{booking_id} not found.")

        if not settings.razorpay_key_secret:
            raise ValueError("Razorpay key secret is not configured.")

        client = razorpay.Client(auth=(settings.razorpay_key_id, settings.razorpay_key_secret))

        from app.routers.settings import get_or_create_settings

        shop_settings = get_or_create_settings(db)
        deposit = float(
            booking.deposit_amount
            if getattr(booking, "deposit_amount", 0.0) and float(booking.deposit_amount) > 0
            else (getattr(shop_settings, "deposit_amount", 0.0) or 0.0)
        )
        if float(getattr(booking, "deposit_amount", 0.0) or 0.0) != deposit:
            booking.deposit_amount = deposit
            db.commit()

        total_payable = round(float(booking.advance_amount) + deposit, 2)
        # Total payable (advance + deposit if > 0) in paise
        amount_paise = int(round(total_payable * 100))

        desc = f"Advance payment for RentSaathi Booking #{booking.id}"
        if deposit > 0:
            desc = (
                f"Advance ₹{booking.advance_amount:.2f} + Security Deposit ₹{deposit:.2f} "
                f"for RentSaathi Booking #{booking.id}"
            )

        data = {
            "amount": amount_paise,
            "currency": "INR",
            "accept_partial": False,
            "description": desc,
            "customer": {
                "name": booking.customer_name or "Customer",
            },
            "notes": {
                "booking_id": str(booking.id),
                "channel": booking.customer_channel,
                "chat_id": booking.customer_chat_id,
                "advance_amount": f"{booking.advance_amount:.2f}",
                "deposit_amount": f"{deposit:.2f}",
            },
        }

        try:
            link_res = client.payment_link.create(data)
            payment_url = link_res.get("short_url") or link_res.get("url") or f"https://rzp.io/i/{link_res.get('id')}"
            logger.info("Created Razorpay payment link in mode=%s", mode)
        except Exception as e:
            logger.exception("Failed to create Razorpay payment link: %s", e)
            raise RuntimeError(f"Razorpay API error: {str(e)}")

        prefix = "[TEST MODE - No real money will be charged]\n" if mode == "test" else ""
        if deposit > 0:
            message = (
                f"{prefix}Please complete your payment to confirm Booking #{booking.id}:\n"
                f"• Advance payment: ₹{booking.advance_amount:.2f}\n"
                f"• Refundable security deposit: ₹{deposit:.2f}\n"
                f"• Total due now: ₹{total_payable:.2f}\n"
                f"{payment_url}"
            )
        else:
            message = (
                f"{prefix}Please complete your advance payment of ₹{booking.advance_amount:.2f} "
                f"to confirm Booking #{booking.id}:\n"
                f"{payment_url}"
            )

        return {
            "status": "success",
            "mode": mode,
            "booking_id": booking.id,
            "advance_amount": booking.advance_amount,
            "deposit_amount": deposit,
            "amount": total_payable,
            "payment_url": payment_url,
            "message": message,
        }


def verify_razorpay_signature(body_bytes: bytes, signature: str) -> bool:
    """
    Verify Razorpay webhook HMAC-SHA256 signature using settings.razorpay_webhook_secret.
    """
    secret = (settings.razorpay_webhook_secret or "").strip()
    if not secret:
        logger.error("RAZORPAY_WEBHOOK_SECRET is not configured.")
        return False

    if not signature:
        return False

    expected = hmac.new(
        secret.encode("utf-8"),
        body_bytes,
        hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected, signature.strip())


def process_razorpay_webhook(
    db: Session,
    payload: Dict[str, Any],
    adapter: Optional[ChannelAdapter] = None,
) -> Dict[str, Any]:
    """
    Process verified Razorpay webhook payload idempotently.
    Transitions booking: quoted -> advance_paid -> confirmed.
    """
    from app.services.conversation import notify_owner

    # Extract booking_id from notes or description
    booking_id = None
    inner_payload = payload.get("payload") or {}

    # Check payment_link entity notes
    p_link = (inner_payload.get("payment_link") or {}).get("entity") or {}
    p_link_notes = p_link.get("notes") or {}
    if p_link_notes.get("booking_id"):
        try:
            booking_id = int(p_link_notes["booking_id"])
        except (ValueError, TypeError):
            pass

    # Check payment entity notes
    payment = (inner_payload.get("payment") or {}).get("entity") or {}
    if not booking_id:
        payment_notes = payment.get("notes") or {}
        if payment_notes.get("booking_id"):
            try:
                booking_id = int(payment_notes["booking_id"])
            except (ValueError, TypeError):
                pass

    # Fallback to description regex
    if not booking_id:
        desc = p_link.get("description", "") or payment.get("description", "")
        match = re.search(r"Booking #(\d+)", desc)
        if match:
            booking_id = int(match.group(1))

    if not booking_id:
        logger.warning("Could not extract booking_id from webhook payload.")
        return {"status": "ignored", "reason": "booking_id_not_found"}

    with booking_log_context(booking_id):
        booking = db.query(Booking).filter(Booking.id == booking_id).first()
        if not booking:
            logger.warning("Booking #%s in webhook not found in database.", booking_id)
            return {"status": "error", "message": f"Booking #{booking_id} not found"}

        # Idempotency check: if already past quoted, ignore duplicate webhook cleanly
        if booking.status in ("advance_paid", "confirmed", "picked_up", "returned", "under_review", "closed"):
            logger.info("Duplicate webhook event ignored (current status: %s)", booking.status)
            return {
                "status": "already_processed",
                "booking_id": booking.id,
                "current_status": booking.status,
            }

        # Move status: quoted -> advance_paid -> confirmed
        if booking.status == "inquiry":
            move(booking, "quoted", db=db)

        if booking.status == "quoted":
            from app.services.bookings import IllegalStatusTransitionError

            move(booking, "advance_paid", db=db)
            if float(getattr(booking, "deposit_amount", 0.0) or 0.0) > 0:
                booking.deposit_held = float(booking.deposit_amount)
                booking.deposit_resolution = "held"

            awaiting_owner_approval = False
            try:
                move(booking, "confirmed", db=db)
            except IllegalStatusTransitionError:
                awaiting_owner_approval = True

            db.commit()
            db.refresh(booking)

            if awaiting_owner_approval:
                logger.info("Payment received; booking at advance_paid awaiting owner approval (deposit_held=%.2f).", booking.deposit_held)
                deposit_line = (
                    f"\nSecurity deposit held: ₹{booking.deposit_held:.2f}."
                    if float(getattr(booking, "deposit_held", 0.0) or 0.0) > 0
                    else ""
                )
                cust_msg = (
                    f"✅ Payment received for Booking #{booking.id}!{deposit_line}\n\n"
                    f"Your booking is now waiting for shop owner verification approval before final confirmation."
                )
                if adapter and booking.customer_chat_id:
                    try:
                        import asyncio
                        coro = adapter.send_text(booking.customer_chat_id, cust_msg)
                        try:
                            loop = asyncio.get_running_loop()
                            loop.create_task(coro)
                        except RuntimeError:
                            asyncio.run(coro)
                    except Exception as e:
                        logger.warning("Failed to notify customer %s of advance_paid state: %s", booking.customer_chat_id, e)

                notify_owner(
                    db=db,
                    kind="payment_awaiting_owner_approval",
                    payload={
                        "booking_id": booking.id,
                        "customer_name": booking.customer_name,
                        "advance_amount": booking.advance_amount,
                        "deposit_held": booking.deposit_held,
                    },
                    adapter=adapter,
                )
                return {
                    "status": "advance_paid",
                    "awaiting_owner_approval": True,
                    "booking_id": booking.id,
                    "advance_amount": booking.advance_amount,
                    "deposit_held": booking.deposit_held,
                }

            logger.info("Payment confirmed via webhook; booking moved to confirmed (deposit_held=%.2f).", booking.deposit_held)

            # Notify customer
            deposit_line = (
                f"\nSecurity deposit held: ₹{booking.deposit_held:.2f} (refundable/adjusted on return)."
                if float(getattr(booking, "deposit_held", 0.0) or 0.0) > 0
                else ""
            )
            cust_msg = (
                f"✅ Payment received! Your Booking #{booking.id} is confirmed.{deposit_line}\n\n"
                f"When you arrive at the shop to pick up your vehicle, please send your 5 pickup inspection photos here."
            )
            if adapter and booking.customer_chat_id:
                try:
                    import asyncio
                    coro = adapter.send_text(booking.customer_chat_id, cust_msg)
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(coro)
                    except RuntimeError:
                        asyncio.run(coro)
                except Exception as e:
                    logger.warning("Failed to notify customer %s of payment confirmation: %s", booking.customer_chat_id, e)

            # Notify owner
            notify_owner(
                db=db,
                kind="payment_confirmed",
                payload={
                    "booking_id": booking.id,
                    "customer_name": booking.customer_name,
                    "advance_amount": booking.advance_amount,
                    "deposit_held": booking.deposit_held,
                },
                adapter=adapter,
            )

            return {
                "status": "confirmed",
                "booking_id": booking.id,
                "advance_amount": booking.advance_amount,
                "deposit_held": booking.deposit_held,
            }

        return {"status": "unhandled_status", "booking_status": booking.status}
