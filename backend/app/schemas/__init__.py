"""Schemas package."""
from app.schemas.settings import SettingBase, SettingResponse, SettingUpdate
from app.schemas.vehicles import (
    VehicleActiveUpdate,
    VehicleCreate,
    VehicleResponse,
    VehicleUpdate,
)
from app.schemas.bookings import (
    AvailabilityResponse,
    BookingCreate,
    BookingResponse,
)

__all__ = [
    "SettingBase",
    "SettingResponse",
    "SettingUpdate",
    "VehicleActiveUpdate",
    "VehicleCreate",
    "VehicleResponse",
    "VehicleUpdate",
    "AvailabilityResponse",
    "BookingCreate",
    "BookingResponse",
]
