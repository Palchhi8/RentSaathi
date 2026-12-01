"""Agent tool functions with defensive argument validation and schemas."""
import datetime
import json
import os
import secrets
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from app.models import Booking, OwnerNotification, Vehicle
from app.routers.settings import get_or_create_settings
from app.services.bookings import (
    REQUIRED_INSPECTION_ANGLES,
    find_available,
    get_inspection_status,
    is_available,
    move,
)


def tool_check_availability(
    db: Session,
    vehicle_type: str,
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """Check availability of vehicles of a certain type between start_date and end_date."""
    try:
        start_d = datetime.date.fromisoformat(start_date.strip())
        end_d = datetime.date.fromisoformat(end_date.strip())
    except (ValueError, AttributeError):
        return {
            "error": "Invalid date format. Please provide dates in YYYY-MM-DD format (e.g., 2026-12-01)."
        }

    if start_d >= end_d:
        return {"error": "start_date must be strictly before end_date."}

    vehicles = find_available(db, vehicle_type, start_d, end_d)
    result: Dict[str, Any] = {
        "available": len(vehicles) > 0,
        "count": len(vehicles),
        "vehicle_type": vehicle_type.strip().lower(),
        "start_date": str(start_d),
        "end_date": str(end_d),
        "vehicles": [
            {
                "vehicle_id": v.id,
                "name": v.name,
                "price_per_day": v.price_per_day,
            }
            for v in vehicles
        ],
    }

    if not vehicles:
        from app.services.bookings import is_available
        duration_days = max(1, (end_d - start_d).days)

        # Find nearest free dates for requested vehicle_type over the next 14 days
        nearest_free = []
        for offset in range(1, 15):
            cand_start = start_d + datetime.timedelta(days=offset)
            cand_end = cand_start + datetime.timedelta(days=duration_days)
            free_for_cand = find_available(db, vehicle_type, cand_start, cand_end)
            if free_for_cand:
                nearest_free.append({
                    "start_date": str(cand_start),
                    "end_date": str(cand_end),
                    "vehicles": [v.name for v in free_for_cand],
                })
                if len(nearest_free) >= 2:
                    break

        # Find other active vehicle types available on the requested dates
        req_type_norm = vehicle_type.strip().lower()
        distinct_types = [
            row[0]
            for row in db.query(Vehicle.type)
            .filter(Vehicle.active.is_(True), Vehicle.type != req_type_norm)
            .distinct()
            .all()
        ]
        other_types = []
        for t_name in distinct_types:
            alt_vehicles = find_available(db, t_name, start_d, end_d)
            if alt_vehicles:
                other_types.append({
                    "vehicle_type": t_name,
                    "vehicles": [
                        {"vehicle_id": v.id, "name": v.name, "price_per_day": v.price_per_day}
                        for v in alt_vehicles
                    ],
                })

        result["nearest_free_dates"] = nearest_free
        result["other_available_types"] = other_types

    return result


def tool_create_booking(
    db: Session,
    vehicle_id: int,
    customer_name: str,
    start_date: str,
    end_date: str,
    channel: str,
    chat_id: str,
) -> Dict[str, Any]:
    """Create a new booking and calculate quote and advance."""
    try:
        start_d = datetime.date.fromisoformat(start_date.strip())
        end_d = datetime.date.fromisoformat(end_date.strip())
    except (ValueError, AttributeError):
        return {"error": "Invalid date format. Use YYYY-MM-DD."}

    if start_d >= end_d:
        return {"error": "start_date must be before end_date."}

    vehicle = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not vehicle or not vehicle.active:
        return {"error": f"Vehicle #{vehicle_id} is not available."}

    channel_clean = channel.strip().lower()
    chat_id_clean = str(chat_id).strip()
    days = (end_d - start_d).days
    settings_row = get_or_create_settings(db)

    from app.services.verification import (
        get_next_verification_step,
        get_or_create_customer_profile,
        is_customer_blocked,
        is_verification_submitted,
    )

    if is_customer_blocked(db, channel_clean, chat_id_clean):
        return {"error": "Customer profile is blocked and cannot create bookings."}

    profile = get_or_create_customer_profile(db, channel_clean, chat_id_clean, full_name=customer_name)
    deposit_amt = float(getattr(settings_row, "deposit_amount", 0.0) or 0.0)

    # Idempotency: return existing active booking for same chat, vehicle, and dates
    existing = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == channel_clean,
            Booking.customer_chat_id == chat_id_clean,
            Booking.vehicle_id == vehicle.id,
            Booking.start_date == start_d,
            Booking.end_date == end_d,
            Booking.status.notin_(["cancelled", "closed"]),
        )
        .order_by(Booking.id.desc())
        .first()
    )
    if existing:
        return {
            "booking_id": existing.id,
            "vehicle_name": vehicle.name,
            "status": existing.status,
            "total_amount": existing.total_amount,
            "advance_amount": existing.advance_amount,
            "currency": settings_row.currency,
            "start_date": str(existing.start_date),
            "end_date": str(existing.end_date),
            "days": days,
            "idempotent": True,
        }

    if not is_available(db, vehicle.id, start_d, end_d):
        return {
            "error": f"Vehicle '{vehicle.name}' is not available for {start_d} to {end_d}."
        }

    total_amount = round(days * vehicle.price_per_day, 2)
    advance_amount = round(total_amount * (settings_row.advance_percent / 100.0), 2)
    report_token = secrets.token_urlsafe(24)

    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name=customer_name.strip(),
        customer_channel=channel_clean,
        customer_chat_id=chat_id_clean,
        start_date=start_d,
        end_date=end_d,
        total_amount=total_amount,
        advance_amount=advance_amount,
        deposit_amount=deposit_amt,
        status="inquiry",
        report_token=report_token,
    )
    move(booking, "quoted", db=db)
    db.add(booking)
    db.commit()
    db.refresh(booking)

    verification_pending = bool(
        getattr(settings_row, "verification_required", False)
        and not is_verification_submitted(db, profile)
    )
    next_verification_step = None
    if verification_pending:
        next_verification_step = get_next_verification_step(db, profile)
        profile.verification_step = next_verification_step
        db.commit()

    return {
        "booking_id": booking.id,
        "vehicle_name": vehicle.name,
        "status": booking.status,
        "total_amount": booking.total_amount,
        "advance_amount": booking.advance_amount,
        "deposit_amount": booking.deposit_amount,
        "currency": settings_row.currency,
        "start_date": str(booking.start_date),
        "end_date": str(booking.end_date),
        "days": days,
        "verification_required": verification_pending,
        "next_verification_step": next_verification_step,
    }


def tool_create_payment_link(
    db: Session,
    booking_id: int,
) -> Dict[str, Any]:
    """
    Create a payment link for the booking advance (and deposit if > 0).
    If verification is required and incomplete, returns verification_required instead.
    If Razorpay keys are not configured, returns a clear error and directs the agent to escalate.
    """
    from app.services.payments import create_razorpay_payment_link, razorpay_mode
    from app.services.verification import (
        get_next_verification_step,
        get_or_create_customer_profile,
        is_customer_blocked,
        is_verification_submitted,
    )

    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        return {"error": f"Booking #{booking_id} not found."}

    if is_customer_blocked(db, booking.customer_channel, booking.customer_chat_id):
        return {"error": "Customer profile is blocked and cannot confirm bookings."}

    settings_row = get_or_create_settings(db)
    if getattr(settings_row, "verification_required", False):
        profile = get_or_create_customer_profile(
            db,
            booking.customer_channel,
            booking.customer_chat_id,
            full_name=booking.customer_name,
        )
        if not is_verification_submitted(db, profile):
            next_step = get_next_verification_step(db, profile)
            profile.verification_step = next_step
            db.commit()
            return {
                "status": "verification_required",
                "booking_id": booking.id,
                "next_step": next_step,
                "message": (
                    "Customer verification (phone, driving licence, selfie, and terms acceptance) "
                    "must be completed before generating a payment link or confirming this booking."
                ),
            }

    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        return {"error": f"Booking #{booking_id} not found."}

    mode = razorpay_mode()
    if mode == "not_configured":
        return {
            "status": "payments_not_configured",
            "message": "Razorpay payment integration is not configured yet. Escalate to the shop owner for payment assistance.",
            "should_escalate": True,
            "advance_amount": booking.advance_amount,
        }

    try:
        res = create_razorpay_payment_link(db, booking_id)
        return {
            "status": "success",
            "payment_url": res["payment_url"],
            "amount": booking.advance_amount,
            "mode": mode,
            "message": res["message"],
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Failed to generate payment link: {str(e)}. Escalate to owner.",
            "should_escalate": True,
        }


def tool_request_inspection(
    db: Session,
    booking_id: int,
    kind: str = "pickup",
) -> Dict[str, Any]:
    """Request vehicle inspection photos for pickup or return."""
    kind_clean = kind.strip().lower()
    if kind_clean not in ("pickup", "return"):
        return {"error": "kind must be 'pickup' or 'return'."}

    status_data = get_inspection_status(db, booking_id)
    missing = status_data[kind_clean]["missing"]
    return {
        "booking_id": booking_id,
        "kind": kind_clean,
        "complete": status_data[kind_clean]["complete"],
        "missing_angles": missing,
        "instructions": (
            "Please upload 5 clear photos of the vehicle: front, back, left, right, and close-up."
            if missing
            else "All photos for this inspection have been received."
        ),
    }


def tool_escalate_to_owner(
    db: Session,
    channel: str,
    chat_id: str,
    reason: str,
    suggested_reply: str,
    adapter: Optional[Any] = None,
) -> Dict[str, Any]:
    """Escalate discounts, complaints, damage arguments, or complex requests to the owner."""
    from app.services.conversation import notify_owner

    payload = {
        "channel": channel,
        "chat_id": chat_id,
        "reason": reason,
        "suggested_reply": suggested_reply,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }
    notif = notify_owner(
        db=db,
        kind="escalation",
        payload=payload,
        adapter=adapter,
    )

    return {
        "status": "escalated",
        "notification_id": notif.id,
        "reason": reason,
        "reply_to_customer": suggested_reply or "I have forwarded your request to the shop owner who will review and reply shortly.",
    }


# Tool Declarations / Specifications for LLM Function Calling
TOOL_DEFINITIONS = [
    {
        "name": "check_availability",
        "description": "Check real database availability for vehicle types across a date range. Always call this first when a customer inquires about availability or prices.",
        "parameters": {
            "type": "object",
            "properties": {
                "vehicle_type": {
                    "type": "string",
                    "description": "Type of vehicle (e.g., 'scooter' or 'bike')",
                },
                "start_date": {
                    "type": "string",
                    "description": "Rental start date in YYYY-MM-DD format",
                },
                "end_date": {
                    "type": "string",
                    "description": "Rental return date in YYYY-MM-DD format",
                },
            },
            "required": ["vehicle_type", "start_date", "end_date"],
        },
    },
    {
        "name": "create_booking",
        "description": "Create a quoted booking in the database for an available vehicle. Calculates rental quote and required advance.",
        "parameters": {
            "type": "object",
            "properties": {
                "vehicle_id": {
                    "type": "integer",
                    "description": "ID of the vehicle from check_availability",
                },
                "customer_name": {
                    "type": "string",
                    "description": "Name of the customer",
                },
                "start_date": {
                    "type": "string",
                    "description": "Rental start date (YYYY-MM-DD)",
                },
                "end_date": {
                    "type": "string",
                    "description": "Rental end date (YYYY-MM-DD)",
                },
            },
            "required": ["vehicle_id", "customer_name", "start_date", "end_date"],
        },
    },
    {
        "name": "create_payment_link",
        "description": "Generate a Razorpay payment link for the advance payment of a quoted booking. If payments are not configured, escalate to the owner.",
        "parameters": {
            "type": "object",
            "properties": {
                "booking_id": {
                    "type": "integer",
                    "description": "ID of the booking",
                },
            },
            "required": ["booking_id"],
        },
    },
    {
        "name": "request_inspection",
        "description": "Request customer to upload 5 inspection photos (front, back, left, right, close-up) for pickup or return.",
        "parameters": {
            "type": "object",
            "properties": {
                "booking_id": {
                    "type": "integer",
                    "description": "ID of the booking",
                },
                "kind": {
                    "type": "string",
                    "enum": ["pickup", "return"],
                    "description": "Whether this is pickup or return inspection",
                },
            },
            "required": ["booking_id", "kind"],
        },
    },
    {
        "name": "escalate_to_owner",
        "description": "Escalate to the shop owner whenever a customer asks for a discount, expresses a complaint, disputes damage, or asks for something unusual.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Why this is being escalated (e.g., 'customer requested discount', 'complaint')",
                },
                "suggested_reply": {
                    "type": "string",
                    "description": "Friendly polite reply to show to the customer while waiting for the owner",
                },
            },
            "required": ["reason", "suggested_reply"],
        },
    },
]
