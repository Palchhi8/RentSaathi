"""Vehicle fleet router."""
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies import get_current_owner
from app.models import Vehicle
from app.schemas.vehicles import (
    VehicleActiveUpdate,
    VehicleCreate,
    VehicleResponse,
    VehicleUpdate,
)

router = APIRouter(tags=["vehicles"])


@router.get("/vehicles", response_model=List[VehicleResponse])
def list_vehicles(
    db: Session = Depends(get_db),
):
    """List all vehicles in the fleet."""
    return db.query(Vehicle).order_by(Vehicle.id.asc()).all()


@router.post("/vehicles", response_model=VehicleResponse, status_code=status.HTTP_201_CREATED)
def create_vehicle(
    payload: VehicleCreate,
    db: Session = Depends(get_db),
    _owner: dict = Depends(get_current_owner),
):
    """Create a new vehicle (owner only)."""
    vehicle = Vehicle(
        name=payload.name,
        type=payload.type,
        price_per_day=payload.price_per_day,
        active=payload.active,
    )
    db.add(vehicle)
    db.commit()
    db.refresh(vehicle)
    return vehicle


@router.put("/vehicles/{vehicle_id}", response_model=VehicleResponse)
def update_vehicle(
    vehicle_id: int,
    payload: VehicleUpdate,
    db: Session = Depends(get_db),
    _owner: dict = Depends(get_current_owner),
):
    """Update vehicle details (owner only)."""
    vehicle = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not vehicle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Vehicle with ID {vehicle_id} not found",
        )

    vehicle.name = payload.name
    vehicle.type = payload.type
    vehicle.price_per_day = payload.price_per_day
    db.commit()
    db.refresh(vehicle)
    return vehicle


@router.patch("/vehicles/{vehicle_id}/active", response_model=VehicleResponse)
def set_vehicle_active_status(
    vehicle_id: int,
    payload: VehicleActiveUpdate,
    db: Session = Depends(get_db),
    _owner: dict = Depends(get_current_owner),
):
    """Deactivate or activate a vehicle (owner only)."""
    vehicle = db.query(Vehicle).filter(Vehicle.id == vehicle_id).first()
    if not vehicle:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Vehicle with ID {vehicle_id} not found",
        )

    vehicle.active = payload.active
    db.commit()
    db.refresh(vehicle)
    return vehicle


@router.get("/vehicle-types", response_model=List[str])
def list_vehicle_types(
    db: Session = Depends(get_db),
):
    """Return distinct vehicle types in use, normalised to lowercase."""
    types = (
        db.query(Vehicle.type)
        .distinct()
        .order_by(Vehicle.type.asc())
        .all()
    )
    return [t[0] for t in types if t[0]]
