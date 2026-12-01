"""Razorpay signed webhook endpoint."""
import json
import logging
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.channels.telegram import TelegramAdapter
from app.config import settings
from app.db import get_db
from app.services.payments import process_razorpay_webhook, verify_razorpay_signature

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks", tags=["webhooks"])


@router.post("/razorpay")
async def razorpay_webhook(
    request: Request,
    x_razorpay_signature: str = Header(..., alias="X-Razorpay-Signature"),
    db: Session = Depends(get_db),
):
    """
    Handle verified incoming Razorpay webhooks.
    Enforces HMAC-SHA256 signature verification and idempotent booking status transitions.
    """
    body_bytes = await request.body()

    # 1. Verify signature
    if not verify_razorpay_signature(body_bytes, x_razorpay_signature):
        logger.warning("Razorpay webhook received with invalid signature.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid webhook signature.",
        )

    # 2. Parse JSON payload
    try:
        payload = json.loads(body_bytes.decode("utf-8"))
    except Exception as e:
        logger.error("Failed to parse Razorpay webhook JSON: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON payload.",
        )

    # 3. Process webhook event idempotently
    adapter = TelegramAdapter() if settings.telegram_bot_token else None
    result = process_razorpay_webhook(db=db, payload=payload, adapter=adapter)
    return result
