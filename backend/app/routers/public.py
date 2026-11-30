"""Public routes accessible via unguessable random tokens without authentication."""
import datetime
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Booking

router = APIRouter(prefix="/public", tags=["public"])


class PublicReportResponse(BaseModel):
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

    return {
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
    }
