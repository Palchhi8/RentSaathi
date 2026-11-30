"""Pydantic schemas for authentication and owner account management."""
from typing import Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field


class OwnerStatusResponse(BaseModel):
    owner_exists: bool


class OwnerSetupRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=100)


class OwnerLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class OwnerInfo(BaseModel):
    id: int
    email: str
    telegram_chat_id: Optional[str] = None
    chat_linked: bool = False

    model_config = ConfigDict(from_attributes=True)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    owner: OwnerInfo


class LinkCodeResponse(BaseModel):
    code: str
    expires_in_seconds: int = 600
    message: str = "Send /link <code> to the Telegram bot within 10 minutes to link your chat."
