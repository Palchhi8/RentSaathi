"""Booking domain services and status lifecycle enforcement.

Every status change goes through move(booking, new_status).
Nothing else sets booking.status.
"""
import datetime
from typing import Dict, List, Set, Union
from sqlalchemy.orm import Session

from app.models import Booking, Vehicle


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


class IllegalStatusTransitionError(ValueError):
    """Raised when an illegal booking status transition is attempted."""
    pass


def move(booking: Booking, new_status: str) -> Booking:
    """
    Enforce single source of truth for booking status transitions.
    Raises IllegalStatusTransitionError on any illegal transition.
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

    booking.status = new_status
    return booking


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
