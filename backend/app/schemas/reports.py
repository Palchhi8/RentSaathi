"""Schemas for damage report decisions and reviews."""
from typing import Optional
from pydantic import BaseModel, Field


class DecisionRequest(BaseModel):
    decision: str = Field(..., description="'confirmed' or 'dismissed'")
    damage_charge: Optional[float] = Field(default=0.0, ge=0.0, description="Approved damage charge in INR")


class DecisionResponse(BaseModel):
    status: str
    report_id: int
    booking_id: int
    decision: str
    damage_charge: float
    booking_status: str
