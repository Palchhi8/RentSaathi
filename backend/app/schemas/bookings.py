"""Pydantic schemas for bookings."""
import datetime
from pydantic import BaseModel, ConfigDict, Field, model_validator


class BookingCreate(BaseModel):
    vehicle_id: int
    customer_name: str = Field(..., min_length=1, max_length=100)
    customer_channel: str = Field(default="telegram", min_length=1, max_length=20)
    customer_chat_id: str = Field(..., min_length=1, max_length=100)
    start_date: datetime.date
    end_date: datetime.date

    @model_validator(mode="after")
    def validate_dates(self) -> "BookingCreate":
        if self.start_date >= self.end_date:
            raise ValueError(
                f"start_date ({self.start_date}) must be strictly before end_date ({self.end_date})"
            )
        return self


class BookingResponse(BaseModel):
    id: int
    vehicle_id: int
    customer_name: str
    customer_channel: str
    customer_chat_id: str
    start_date: datetime.date
    end_date: datetime.date
    total_amount: float
    advance_amount: float
    deposit_amount: float = 0.0
    deposit_held: float = 0.0
    deposit_resolution: str = "none"
    deposit_deducted: float = 0.0
    deposit_refunded: float = 0.0
    status: str
    report_token: str
    created_at: datetime.datetime

    model_config = ConfigDict(from_attributes=True)


class AvailabilityResponse(BaseModel):
    available: bool
    count: int
    vehicles: list
