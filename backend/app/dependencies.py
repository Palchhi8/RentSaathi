"""FastAPI dependencies for database, owner JWT authentication, and bot API keys."""
from typing import Optional
from fastapi import Depends, Header, HTTPException, status
import jwt
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.models import Owner
from app.services.auth import decode_access_token


async def get_current_owner(
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
) -> Owner:
    """
    Enforces JWT authentication for owner routes.
    Refuses anonymous or invalid requests with 401 Unauthorized.
    """
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = authorization[7:].strip()
    try:
        payload = decode_access_token(token)
        owner_id = int(payload.get("sub"))
    except (jwt.PyJWTError, ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    owner = db.query(Owner).filter(Owner.id == owner_id).first()
    if not owner:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Owner account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return owner


async def verify_bot_key(x_bot_key: Optional[str] = Header(None)) -> bool:
    """
    Verifies the BOT_API_KEY header for bot-specific routes.
    """
    expected_key = settings.bot_api_key
    if expected_key:
        if not x_bot_key or x_bot_key != expected_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing bot API key header (X-Bot-Key).",
            )
    return True
