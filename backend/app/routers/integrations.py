"""Integrations status and live test endpoints router."""
import asyncio
import logging
from typing import Any, Dict
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.channels.telegram import TelegramAdapter
from app.config import settings
from app.db import get_db
from app.dependencies import get_current_owner
from app.models import Owner
from app.services.payments import razorpay_mode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/integrations", tags=["integrations"])


@router.get("/status")
def get_integrations_status(
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """
    Get live status of integrations: LLM, Telegram, Razorpay, and WhatsApp.
    Accessible publicly or by owner to show system banners.
    """
    owner = db.query(Owner).first()
    owner_chat_linked = bool(owner and owner.telegram_chat_id)
    rzp = razorpay_mode()

    llm_status = "live" if bool(settings.llm_api_key) else "not_configured"
    tg_status = "live" if bool(settings.telegram_bot_token) else "not_configured"

    return {
        "llm": {
            "status": llm_status,
            "model": settings.llm_model,
        },
        "telegram": {
            "status": tg_status,
            "chat_linked": owner_chat_linked,
            "telegram_chat_id": owner.telegram_chat_id if owner else None,
        },
        "razorpay": {
            "status": rzp,
            "is_test_mode": rzp == "test",
        },
        "whatsapp": {
            "status": "not_configured",
        },
    }


@router.post("/test/telegram")
def test_telegram_integration(
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
) -> Dict[str, Any]:
    """Send a test message to the owner's linked Telegram chat."""
    owner = db.query(Owner).first()
    if not owner or not owner.telegram_chat_id:
        return {
            "success": False,
            "message": "Owner Telegram chat is not linked yet. Please link using a code first.",
        }

    if not settings.telegram_bot_token:
        return {
            "success": False,
            "message": "TELEGRAM_BOT_TOKEN is not configured on the backend.",
        }

    adapter = TelegramAdapter()
    try:
        success = asyncio.run(
            adapter.send_text(
                chat_id=owner.telegram_chat_id,
                text="🔔 Test notification from your RentSaathi Dashboard: Telegram integration is working!",
            )
        )
        if success:
            return {"success": True, "message": "Test notification sent to your Telegram chat!"}
        else:
            return {"success": False, "message": "Failed to send message via Telegram Bot API."}
    except Exception as e:
        return {"success": False, "message": f"Telegram test failed: {str(e)}"}


@router.post("/test/razorpay")
def test_razorpay_integration(
    _owner: Owner = Depends(get_current_owner),
) -> Dict[str, Any]:
    """Verify configured Razorpay API keys."""
    mode = razorpay_mode()
    if mode == "not_configured":
        return {
            "success": False,
            "message": "Razorpay keys are not configured in environment.",
        }

    try:
        import razorpay
        client = razorpay.Client(auth=(settings.razorpay_key_id, settings.razorpay_key_secret))
        # Fetching 1 order verifies authentication with Razorpay server
        client.order.all({"count": 1})
        return {
            "success": True,
            "mode": mode,
            "message": f"Razorpay credentials verified successfully ({mode.upper()} mode)!",
        }
    except Exception as e:
        return {"success": False, "message": f"Razorpay verification failed: {str(e)}"}


@router.post("/test/llm")
def test_llm_integration(
    _owner: Owner = Depends(get_current_owner),
) -> Dict[str, Any]:
    """Run a test prompt against the configured LLM API."""
    if not settings.llm_api_key:
        return {
            "success": False,
            "message": "LLM_API_KEY / GEMINI_API_KEY is not configured.",
        }

    try:
        from google import genai
        client = genai.Client(api_key=settings.llm_api_key)
        response = client.models.generate_content(
            model=settings.llm_model,
            contents="Say 'RentSaathi AI is online' and nothing else.",
        )
        text = response.text.strip() if response.text else "No response text"
        return {
            "success": True,
            "model": settings.llm_model,
            "message": f"LLM test succeeded: {text}",
        }
    except Exception as e:
        return {"success": False, "message": f"LLM test failed: {str(e)}"}
