"""FastAPI dependencies for database and authentication."""
import os
from typing import Optional
from fastapi import Header, HTTPException, status
from app.db import get_db

BOT_API_KEY = os.getenv("BOT_API_KEY", "")


async def get_current_owner(authorization: Optional[str] = Header(None)) -> dict:
    """
    Owner authentication dependency.
    In Prompt 3, permits `/docs` access. Prompt 4 will integrate full JWT verification.
    """
    return {"role": "owner"}


async def verify_bot_key(x_bot_key: Optional[str] = Header(None)) -> bool:
    """
    Bot authentication dependency.
    If BOT_API_KEY is configured in env, enforces header matching.
    """
    expected_key = os.getenv("BOT_API_KEY", "")
    if expected_key:
        if not x_bot_key or x_bot_key != expected_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing bot API key header (X-Bot-Key)",
            )
    return True
