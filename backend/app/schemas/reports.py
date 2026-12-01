"""Schemas for damage report decisions and reviews."""
from typing import Optional
from pydantic import BaseModel, Field


class DecisionRequest(BaseModel):
    decision: str = Field(..., description="'confirmed' or 'dismissed'")
    damage_charge: Optional[float] = Field(default=0.0, ge=0.0, description="Approved damage charge in INR")
    deposit_action: Optional[str] = Field(default=None, description="Optional 'refund' or 'deduct' when a deposit is held")


class DecisionResponse(BaseModel):
    status: str
    report_id: int
    booking_id: int
    decision: str
    damage_charge: float
    booking_status: str
    deposit_resolution: str = "none"
    deposit_deducted: float = 0.0
    deposit_refunded: float = 0.0
