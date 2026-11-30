"""Pydantic schemas for vehicle fleet management."""
from pydantic import BaseModel, ConfigDict, Field, field_validator


class VehicleCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    type: str = Field(..., min_length=1, max_length=50)
    price_per_day: float = Field(..., gt=0.0)
    active: bool = Field(default=True)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Vehicle name cannot be empty")
        return s

    @field_validator("type")
    @classmethod
    def normalize_type(cls, v: str) -> str:
        s = v.strip().lower()
        if not s:
            raise ValueError("Vehicle type cannot be empty")
        return s


class VehicleUpdate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    type: str = Field(..., min_length=1, max_length=50)
    price_per_day: float = Field(..., gt=0.0)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Vehicle name cannot be empty")
        return s

    @field_validator("type")
    @classmethod
    def normalize_type(cls, v: str) -> str:
        s = v.strip().lower()
        if not s:
            raise ValueError("Vehicle type cannot be empty")
        return s


class VehicleActiveUpdate(BaseModel):
    active: bool


class VehicleResponse(BaseModel):
    id: int
    name: str
    type: str
    price_per_day: float
    active: bool

    model_config = ConfigDict(from_attributes=True)
