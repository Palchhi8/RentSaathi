"""Pydantic schemas for shop settings."""
from pydantic import BaseModel, ConfigDict, Field


class SettingBase(BaseModel):
    shop_name: str = Field(default="RentSaathi Two-Wheeler Rentals", min_length=1, max_length=100)
    advance_percent: float = Field(default=20.0, ge=0.0, le=100.0)
    currency: str = Field(default="INR", max_length=10)
    rate_limit_per_minute: int = Field(default=10, gt=0)
    daily_llm_call_cap: int = Field(default=500, gt=0)
    verification_required: bool = Field(default=False)
    deposit_amount: float = Field(default=0.0, ge=0.0)
    id_retention_days: int = Field(default=30, gt=0)
    rental_terms_text: str = Field(default="")


class SettingUpdate(BaseModel):
    shop_name: str = Field(..., min_length=1, max_length=100)
    advance_percent: float = Field(..., ge=0.0, le=100.0)
    currency: str = Field(default="INR", max_length=10)
    rate_limit_per_minute: int = Field(default=10, gt=0)
    daily_llm_call_cap: int = Field(default=500, gt=0)
    verification_required: bool = Field(default=False)
    deposit_amount: float = Field(default=0.0, ge=0.0)
    id_retention_days: int = Field(default=30, gt=0)
    rental_terms_text: str = Field(default="")


class SettingResponse(SettingBase):
    id: int
    model_config = ConfigDict(from_attributes=True)
