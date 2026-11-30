"""Bookings and availability router."""
import datetime
import os
import secrets
from typing import List, Optional
from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies import get_current_owner, verify_bot_key
from app.models import Booking, Owner, Vehicle
from app.routers.settings import get_or_create_settings
from app.schemas.bookings import (
    AvailabilityResponse,
    BookingCreate,
    BookingResponse,
)
from app.services.auth import decode_access_token
from app.services.bookings import (
    IllegalStatusTransitionError,
    find_available,
    is_available,
    move,
)
from app.services.invoice import generate_invoice_pdf

router = APIRouter(tags=["bookings"])


@router.get("/availability", response_model=AvailabilityResponse)
def check_availability(
    type: str = Query(..., description="Vehicle type (e.g. scooter, bike)"),
    start: datetime.date = Query(..., description="Rental start date (YYYY-MM-DD)"),
    end: datetime.date = Query(..., description="Rental end date (YYYY-MM-DD)"),
    db: Session = Depends(get_db),
    _bot: bool = Depends(verify_bot_key),
):
    """
    Check availability for vehicle type across date range (bot key protected).
    """
    if start >= end:
        raise HTTPException(
            status_code=422,
            detail=f"start_date ({start}) must be strictly before end_date ({end})",
        )

    available_vehicles = find_available(db, type, start, end)
    return {
        "available": len(available_vehicles) > 0,
        "count": len(available_vehicles),
        "vehicles": [
            {
                "id": v.id,
                "name": v.name,
                "type": v.type,
                "price_per_day": v.price_per_day,
            }
            for v in available_vehicles
        ],
    }


@router.post("/bookings", response_model=BookingResponse, status_code=status.HTTP_201_CREATED)
def create_booking(
    payload: BookingCreate,
    db: Session = Depends(get_db),
    _bot: bool = Depends(verify_bot_key),
):
    """
    Create a new booking.
    Calculates total from vehicle price and advance from Settings.
    Initializes status as inquiry and moves inquiry -> quoted via move().
    """
    vehicle = db.query(Vehicle).filter(Vehicle.id == payload.vehicle_id).first()
    if not vehicle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Vehicle with ID {payload.vehicle_id} not found",
        )

    if not vehicle.active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Vehicle '{vehicle.name}' is currently inactive and cannot be booked",
        )

    # Check vehicle availability
    if not is_available(db, vehicle.id, payload.start_date, payload.end_date):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Vehicle '{vehicle.name}' is not available for dates {payload.start_date} to {payload.end_date}",
        )

    # Calculate total and advance amounts
    duration_days = (payload.end_date - payload.start_date).days
    total_amount = round(duration_days * vehicle.price_per_day, 2)

    settings_row = get_or_create_settings(db)
    advance_amount = round(total_amount * (settings_row.advance_percent / 100.0), 2)

    report_token = secrets.token_urlsafe(24)

    # All status transitions strictly via move()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name=payload.customer_name.strip(),
        customer_channel=payload.customer_channel.strip().lower(),
        customer_chat_id=payload.customer_chat_id.strip(),
        start_date=payload.start_date,
        end_date=payload.end_date,
        total_amount=total_amount,
        advance_amount=advance_amount,
        status="inquiry",
        report_token=report_token,
    )
    move(booking, "quoted")

    db.add(booking)
    db.commit()
    db.refresh(booking)
    return booking


@router.get("/bookings", response_model=List[BookingResponse])
def list_bookings(
    status_filter: Optional[str] = Query(None, alias="status"),
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
):
    """List bookings, optionally filtered by status (owner only)."""
    query = db.query(Booking)
    if status_filter:
        query = query.filter(Booking.status == status_filter.strip().lower())
    return query.order_by(Booking.id.desc()).all()


@router.get("/bookings/{booking_id}", response_model=BookingResponse)
def get_booking(
    booking_id: int,
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
):
    """Retrieve booking by ID (owner only)."""
    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Booking #{booking_id} not found",
        )
    return booking


@router.post("/bookings/{booking_id}/cancel", response_model=BookingResponse)
def cancel_booking(
    booking_id: int,
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
):
    """Cancel a booking via move() (owner only)."""
    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Booking #{booking_id} not found",
        )

    try:
        move(booking, "cancelled")
    except IllegalStatusTransitionError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        )

    db.commit()
    db.refresh(booking)
    return booking


@router.get("/bookings/{booking_id}/invoice")
def get_booking_invoice(
    booking_id: int,
    token: Optional[str] = Query(None, description="Public report token"),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """
    Retrieve or download the invoice PDF for a booking.
    Accessible to the authenticated owner OR via a valid booking report token.
    """
    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Booking #{booking_id} not found",
        )

    is_authorized = False

    # Check owner authorization if header present
    if authorization and authorization.startswith("Bearer "):
        jwt_token = authorization[7:].strip()
        try:
            payload = decode_access_token(jwt_token)
            owner_id = int(payload.get("sub"))
            owner = db.query(Owner).filter(Owner.id == owner_id).first()
            if owner:
                is_authorized = True
        except Exception:
            is_authorized = False

    # Check report token if not authorized via owner
    if not is_authorized and token:
        if booking.report_token == token.strip():
            is_authorized = True

    if not is_authorized:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access denied. Owner authentication or valid report token required to view invoice.",
        )

    # Generate invoice PDF if it does not already exist
    invoice_path = generate_invoice_pdf(booking, db)

    return FileResponse(
        invoice_path,
        media_type="application/pdf",
        filename=f"invoice_booking_{booking_id}.pdf",
    )
