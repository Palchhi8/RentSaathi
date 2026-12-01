"""Public routes accessible via unguessable random tokens without authentication."""
import datetime
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.db import get_db
from app.logging_config import booking_log_context
from app.models import Booking
from app.services.bookings import is_report_token_expired

router = APIRouter(prefix="/public", tags=["public"])


class PublicReportResponse(BaseModel):
    booking_id: int
    vehicle_name: str
    vehicle_type: str
    start_date: datetime.date
    end_date: datetime.date
    status: str
    total_amount: float
    advance_amount: float
    report_token: str
    created_at: datetime.datetime
    damage_findings: Optional[str] = None
    confidence: Optional[float] = None
    damage_charge: Optional[float] = None
    owner_decision: Optional[str] = None
    pickup_photos: Dict[str, str] = {}
    return_photos: Dict[str, str] = {}

    model_config = ConfigDict(from_attributes=True)


@router.get("/report/{token}", response_model=PublicReportResponse)
def get_public_report(token: str, db: Session = Depends(get_db)):
    """
    Public report view accessible strictly via the random report token.
    Exposes no owner-only or internal secret fields.
    """
    booking = db.query(Booking).filter(Booking.report_token == token.strip()).first()
    if not booking:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Public report not found or invalid report token.",
        )

    if is_report_token_expired(booking):
        with booking_log_context(booking.id):
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail="Public report link has expired.",
            )

    import os
    pickup_photos = {}
    return_photos = {}
    for insp in booking.inspections:
        target_map = pickup_photos if insp.kind == "pickup" else return_photos
        for photo in insp.photos:
            norm = os.path.normpath(photo.file_path).replace("\\", "/")
            if "uploads/" in norm:
                rel = norm.split("uploads/", 1)[1]
            else:
                rel = f"{booking.id}/{insp.kind}/{photo.angle}.jpg"
            target_map[photo.angle] = rel

    return {
        "booking_id": booking.id,
        "vehicle_name": booking.vehicle.name if booking.vehicle else "Vehicle",
        "vehicle_type": booking.vehicle.type if booking.vehicle else "scooter",
        "start_date": booking.start_date,
        "end_date": booking.end_date,
        "status": booking.status,
        "total_amount": booking.total_amount,
        "advance_amount": booking.advance_amount,
        "report_token": booking.report_token,
        "created_at": booking.created_at,
        "damage_findings": (
            booking.damage_report.findings_json if booking.damage_report else None
        ),
        "confidence": (
            booking.damage_report.confidence if booking.damage_report else None
        ),
        "damage_charge": (
            booking.damage_report.damage_charge if booking.damage_report else None
        ),
        "owner_decision": (
            booking.damage_report.owner_decision if booking.damage_report else None
        ),
        "pickup_photos": pickup_photos,
        "return_photos": return_photos,
    }
