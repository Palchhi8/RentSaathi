"""Shared pytest configuration ensuring tests are isolated from developer .env secrets."""
import pytest
from app.config import settings


@pytest.fixture(autouse=True)
def isolate_settings_from_local_env(monkeypatch):
    """Ensure local .env keys do not leak into automated tests unless patched explicitly."""
    monkeypatch.setattr(settings, "bot_api_key", "")
    monkeypatch.setattr(settings, "llm_api_key", "")
    monkeypatch.setattr(settings, "llm_fallback_model", "")
    monkeypatch.setattr(settings, "telegram_bot_token", "")
    monkeypatch.setattr(settings, "razorpay_key_id", "")
    monkeypatch.setattr(settings, "razorpay_key_secret", "")
    monkeypatch.setattr(settings, "razorpay_webhook_secret", "")
