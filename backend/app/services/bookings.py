"""Booking domain services and status lifecycle enforcement.

Every status change goes through move(booking, new_status).
Nothing else sets booking.status.
"""
import datetime
import logging
import secrets
from typing import Dict, List, Optional, Set, Union
from sqlalchemy.orm import Session

from app.logging_config import booking_log_context
from app.models import Booking, Inspection, InspectionPhoto, Vehicle

logger = logging.getLogger(__name__)

REPORT_TOKEN_TTL_DAYS = 30


# Single source of truth for allowed booking transitions
ALLOWED_TRANSITIONS: Dict[str, Set[str]] = {
    "inquiry": {"quoted", "cancelled"},
    "quoted": {"advance_paid", "cancelled"},
    "advance_paid": {"confirmed"},
    "confirmed": {"picked_up", "cancelled"},
    "picked_up": {"returned"},
    "returned": {"under_review"},
    "under_review": {"closed"},
    "closed": set(),
    "cancelled": set(),
}

# Only these statuses block vehicle calendar availability
BLOCKING_STATUSES: Set[str] = {
    "advance_paid",
    "confirmed",
    "picked_up",
    "returned",
}

# Required 5-angle inspection photos
REQUIRED_INSPECTION_ANGLES: List[str] = ["front", "back", "left", "right", "closeup"]


class IllegalStatusTransitionError(ValueError):
    """Raised when an illegal booking status transition is attempted."""
    pass


def normalize_angle(angle: str) -> str:
    """Normalize angle string (e.g. 'close-up' -> 'closeup')."""
    cleaned = angle.strip().lower()
    if cleaned in ("close-up", "close_up"):
        return "closeup"
    return cleaned


def get_inspection_status(db: Session, booking_id: int) -> Dict[str, dict]:
    """Retrieve completion and missing angle status for pickup and return inspections."""
    status_report = {}
    for kind in ("pickup", "return"):
        inspection = (
            db.query(Inspection)
            .filter(Inspection.booking_id == booking_id, Inspection.kind == kind)
            .first()
        )
        uploaded_angles = set()
        if inspection:
            uploaded_angles = {normalize_angle(p.angle) for p in inspection.photos}
        
        missing = [a for a in REQUIRED_INSPECTION_ANGLES if a not in uploaded_angles]
        status_report[kind] = {
            "complete": len(missing) == 0,
            "uploaded": sorted(list(uploaded_angles)),
            "missing": missing,
        }
    return status_report


def move(booking: Booking, new_status: str, db: Optional[Session] = None) -> Booking:
    """
    Enforce single source of truth for booking status transitions.
    Raises IllegalStatusTransitionError on any illegal transition.
    
    Service layer enforcement:
    - Moving to picked_up requires all 5 pickup inspection photos.
    - Moving to returned requires all 5 return inspection photos.
    """
    current_status = getattr(booking, "status", None)
    if current_status not in ALLOWED_TRANSITIONS:
        raise IllegalStatusTransitionError(
            f"Current booking status '{current_status}' is invalid."
        )

    allowed_targets = ALLOWED_TRANSITIONS[current_status]
    if new_status not in allowed_targets:
        allowed_list = sorted(list(allowed_targets)) if allowed_targets else ["(none, terminal status)"]
        raise IllegalStatusTransitionError(
            f"Cannot move booking #{getattr(booking, 'id', None)} from '{current_status}' to '{new_status}'. "
            f"Allowed transitions from '{current_status}': {allowed_list}"
        )

    # Service layer inspection & verification enforcement when db session is available
    if db is not None and getattr(booking, "id", None) is not None:
        if new_status == "confirmed":
            from app.models import CustomerProfile, Setting
            from app.services.verification import is_verification_submitted

            profile = (
                db.query(CustomerProfile)
                .filter(
                    CustomerProfile.channel == booking.customer_channel,
                    CustomerProfile.chat_id == booking.customer_chat_id,
                )
                .first()
            )
            if profile and profile.status == "blocked":
                raise IllegalStatusTransitionError(
                    f"Cannot confirm booking #{booking.id}: customer profile is blocked."
                )
            shop_settings = db.query(Setting).first()
            if shop_settings and getattr(shop_settings, "verification_required", False):
                if not is_verification_submitted(db, profile):
                    raise IllegalStatusTransitionError(
                        f"Cannot confirm booking #{booking.id}: customer verification "
                        f"(phone, licence, selfie, and terms acceptance) is required."
                    )
        elif new_status == "picked_up":
            insp_status = get_inspection_status(db, booking.id)
            if not insp_status["pickup"]["complete"]:
                raise IllegalStatusTransitionError(
                    f"Cannot move booking #{booking.id} to 'picked_up': missing pickup photos: {insp_status['pickup']['missing']}"
                )
        elif new_status == "returned":
            insp_status = get_inspection_status(db, booking.id)
            if not insp_status["return"]["complete"]:
                raise IllegalStatusTransitionError(
                    f"Cannot move booking #{booking.id} to 'returned': missing return photos: {insp_status['return']['missing']}"
                )

    booking.status = new_status
    with booking_log_context(getattr(booking, "id", None)):
        logger.info("Booking status transitioned: %s -> %s", current_status, new_status)
    return booking


def is_report_token_expired(booking: Booking, ttl_days: int = REPORT_TOKEN_TTL_DAYS) -> bool:
    """Check whether a booking's public report token has expired."""
    created = getattr(booking, "created_at", None)
    if created is None:
        return False
    return created < (datetime.datetime.utcnow() - datetime.timedelta(days=ttl_days))


def is_report_token_valid(booking: Booking, token: Optional[str]) -> bool:
    """Verify report token match and check expiration."""
    if not token or not getattr(booking, "report_token", None):
        return False
    if not secrets.compare_digest(booking.report_token, token.strip()):
        return False
    return not is_report_token_expired(booking)


def _ensure_date(d: Union[datetime.date, datetime.datetime, str]) -> datetime.date:
    """Normalize input to datetime.date."""
    if isinstance(d, datetime.datetime):
        return d.date()
    if isinstance(d, datetime.date):
        return d
    if isinstance(d, str):
        return datetime.date.fromisoformat(d.strip())
    raise TypeError(f"Expected date or ISO date string, got {type(d)}")


def is_available(
    db: Session,
    vehicle_id: int,
    start: Union[datetime.date, str],
    end: Union[datetime.date, str],
) -> bool:
    """
    Check if a vehicle is active and available for the given date range.
    Treats advance_paid, confirmed, picked_up, and returned as blocking.
    Same-day return and next pickup are explicitly allowed (non-overlapping).
    """
    start_date = _ensure_date(start)
    end_date = _ensure_date(end)

    if start_date >= end_date:
        raise ValueError(
            f"start_date ({start_date}) must be strictly before end_date ({end_date})."
        )

    # Inactive or non-existent vehicles are unavailable
    vehicle = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not vehicle or not vehicle.active:
        return False

    # Interval overlap: existing booking intersects if existing.start < end AND existing.end > start
    # Same-day handover: if existing.end == start, existing.end > start is False -> NO conflict.
    conflicting_booking = (
        db.query(Booking)
        .filter(
            Booking.vehicle_id == vehicle_id,
            Booking.status.in_(BLOCKING_STATUSES),
            Booking.start_date < end_date,
            Booking.end_date > start_date,
        )
        .first()
    )

    return conflicting_booking is None


def find_available(
    db: Session,
    vehicle_type: str,
    start: Union[datetime.date, str],
    end: Union[datetime.date, str],
) -> List[Vehicle]:
    """
    Find all active vehicles of the requested type available for the date range.
    """
    normalized_type = vehicle_type.strip().lower()

    active_vehicles = (
        db.query(Vehicle)
        .filter(
            Vehicle.type == normalized_type,
            Vehicle.active.is_(True),
        )
        .all()
    )

    return [v for v in active_vehicles if is_available(db, v.id, start, end)]
