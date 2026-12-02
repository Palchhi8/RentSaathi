"""Tests for LLM resilience: retries, backoff with jitter, timeout, fallback model,
idempotent tool execution & create_booking, and Telegram typing indicator.
"""
import asyncio
import datetime
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.loop import run_turn
from app.agent.tools import tool_create_booking
from app.channels.base import InMemoryChannelAdapter
from app.channels.telegram import TelegramAdapter
from app.config import settings
from app.db import Base, init_db
from app.llm_client import (
    GEMINI_TIMEOUT_MS,
    LLMCallExhaustedError,
    generate_content_with_resilience,
    is_retryable_error,
)
from app.models import Booking, Owner, OwnerNotification, ToolExecution, Vehicle
from app.routers.settings import get_or_create_settings


class FakeAPIError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"{code} {message}")
        self.code = code


@pytest.fixture
def llm_db():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    owner = Owner(
        email="owner@rentsaathi.com",
        password_hash="hashed",
        telegram_chat_id="owner_chat_1",
    )
    session.add(owner)
    vehicle = Vehicle(name="Jupiter", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)
    get_or_create_settings(session)
    session.commit()

    yield session, vehicle

    session.close()
    Base.metadata.drop_all(bind=test_engine)


# --- 1. Error classification & timeout config ---

def test_timeout_constant_is_45_seconds():
    assert GEMINI_TIMEOUT_MS == 45_000


def test_retry_classification_rules():
    assert is_retryable_error(FakeAPIError(429, "RESOURCE_EXHAUSTED")) is True
    assert is_retryable_error(FakeAPIError(500, "INTERNAL")) is True
    assert is_retryable_error(FakeAPIError(503, "UNAVAILABLE")) is True
    assert is_retryable_error(FakeAPIError(504, "DEADLINE_EXCEEDED")) is True
    assert is_retryable_error(TimeoutError("network timeout")) is True

    assert is_retryable_error(FakeAPIError(400, "INVALID_ARGUMENT")) is False
    assert is_retryable_error(FakeAPIError(401, "UNAUTHENTICATED")) is False
    assert is_retryable_error(FakeAPIError(403, "PERMISSION_DENIED")) is False


# --- 2. Recovers after two 503s (no owner alert) ---

def test_recovers_after_two_503s_with_backoff_and_no_owner_alert(llm_db):
    session, _ = llm_db
    adapter = InMemoryChannelAdapter()

    mock_client = MagicMock()
    calls = 0

    def side_effect(**kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise FakeAPIError(503, "UNAVAILABLE")
        return SimpleNamespace(text="Scooter available hai!", function_calls=None)

    mock_client.models.generate_content.side_effect = side_effect

    sleep_calls = []
    with patch.object(settings, "llm_api_key", "live-mock-key"), \
         patch.object(settings, "llm_model", "gemini-2.5-flash"), \
         patch.object(settings, "llm_fallback_model", ""), \
         patch("app.llm_client.create_gemini_client", return_value=mock_client), \
         patch("app.llm_client.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        reply = run_turn("telegram", "cust_503", "hi", db=session, adapter=adapter)

    assert reply == "Scooter available hai!"
    assert calls == 3
    # Backoff around ~1s, ~3s
    assert len(sleep_calls) == 2
    assert 0.8 <= sleep_calls[0] <= 1.2
    assert 2.4 <= sleep_calls[1] <= 3.6
    # Recovered failures must NOT alert owner
    assert session.query(OwnerNotification).count() == 0
    assert len(adapter.sent_texts) == 0


# --- 3. Gives up after retry cap and notifies owner once with retry_count ---

def test_gives_up_after_cap_and_notifies_owner_once(llm_db):
    session, _ = llm_db
    adapter = InMemoryChannelAdapter()

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = FakeAPIError(504, "DEADLINE_EXCEEDED")

    sleep_calls = []
    with patch.object(settings, "llm_api_key", "live-mock-key"), \
         patch.object(settings, "llm_model", "gemini-2.5-flash"), \
         patch.object(settings, "llm_fallback_model", ""), \
         patch("app.llm_client.create_gemini_client", return_value=mock_client), \
         patch("app.llm_client.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        reply = run_turn("telegram", "cust_cap", "hi", db=session, adapter=adapter)

    # 1 initial + 3 retries = 4 calls
    assert mock_client.models.generate_content.call_count == 4
    assert len(sleep_calls) == 3
    assert 0.8 <= sleep_calls[0] <= 1.2
    assert 2.4 <= sleep_calls[1] <= 3.6
    assert 5.6 <= sleep_calls[2] <= 8.4

    assert "trouble connecting" in reply.lower()
    notifs = session.query(OwnerNotification).filter(OwnerNotification.kind == "llm_error").all()
    assert len(notifs) == 1
    payload = json.loads(notifs[0].payload_json)
    assert payload["retry_count"] == 3
    assert len(adapter.sent_texts) == 1


# --- 4. Does not retry 400 (or 401/403) ---

def test_does_not_retry_400():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = FakeAPIError(400, "INVALID_ARGUMENT")

    sleep_calls = []
    with patch("app.llm_client.time.sleep", side_effect=lambda s: sleep_calls.append(s)):
        with pytest.raises(LLMCallExhaustedError) as exc_info:
            generate_content_with_resilience(
                contents="hello",
                model="gemini-2.5-flash",
                fallback_model="gemini-2.5-flash-lite",
                client=mock_client,
            )

    assert mock_client.models.generate_content.call_count == 1
    assert len(sleep_calls) == 0
    assert exc_info.value.retry_count == 0
    assert exc_info.value.fallback_attempted is False


# --- 5. Falls back to second model after primary exhausts retries ---

def test_falls_back_to_second_model(llm_db):
    session, _ = llm_db
    adapter = InMemoryChannelAdapter()

    mock_client = MagicMock()
    models_called = []

    def side_effect(**kwargs):
        m = kwargs["model"]
        models_called.append(m)
        if m == "gemini-2.5-flash":
            raise FakeAPIError(503, "UNAVAILABLE")
        return SimpleNamespace(text="Fallback model answered cleanly!", function_calls=None)

    mock_client.models.generate_content.side_effect = side_effect

    with patch.object(settings, "llm_api_key", "live-mock-key"), \
         patch.object(settings, "llm_model", "gemini-2.5-flash"), \
         patch.object(settings, "llm_fallback_model", "gemini-2.5-flash-lite"), \
         patch("app.llm_client.create_gemini_client", return_value=mock_client), \
         patch("app.llm_client.time.sleep"):
        reply = run_turn("telegram", "cust_fb", "hi", db=session, adapter=adapter)

    assert reply == "Fallback model answered cleanly!"
    # 4 attempts on primary + 1 attempt on fallback
    assert models_called == [
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ]
    # Recovered via fallback -> NO owner alert
    assert session.query(OwnerNotification).count() == 0


# --- 6. Does not duplicate a booking when an LLM call fails after a tool ran ---

def test_does_not_duplicate_booking_when_call_fails_after_tool_ran(llm_db):
    session, vehicle = llm_db
    adapter = InMemoryChannelAdapter()

    from app.models import BookingDraft
    today = datetime.date.today()
    s_date = today + datetime.timedelta(days=2)
    e_date = today + datetime.timedelta(days=5)
    session.add(
        BookingDraft(
            channel="telegram",
            chat_id="cust_palchhi",
            vehicle_type="scooter",
            vehicle_id=vehicle.id,
            start_date=s_date,
            end_date=e_date,
            customer_name="Palchhi",
            confirmed=True,
            candidate_vehicle_ids_json=json.dumps([vehicle.id]),
        )
    )
    session.commit()

    mock_client = MagicMock()
    step = 0

    def side_effect(**kwargs):
        nonlocal step
        step += 1
        # Turn 1 Step 1: Gemini requests create_booking (succeeds)
        if step == 1:
            fc = SimpleNamespace(
                name="create_booking",
                args={
                    "vehicle_id": vehicle.id,
                    "customer_name": "Palchhi",
                    "start_date": str(s_date),
                    "end_date": str(e_date),
                },
            )
            return SimpleNamespace(text=None, function_calls=[fc])
        # Turn 1 Step 2: Gemini fails all 4 attempts with 504 DEADLINE_EXCEEDED
        elif 2 <= step <= 5:
            raise FakeAPIError(504, "DEADLINE_EXCEEDED")
        # Turn 2 Step 1 (retry by customer): Gemini tries calling create_booking again, or sees saved tool result
        elif step == 6:
            fc = SimpleNamespace(
                name="create_booking",
                args={
                    "vehicle_id": vehicle.id,
                    "customer_name": "Palchhi",
                    "start_date": str(s_date),
                    "end_date": str(e_date),
                },
            )
            return SimpleNamespace(text=None, function_calls=[fc])
        # Turn 2 Step 2: final reply
        return SimpleNamespace(text="Booking confirmed for Palchhi!", function_calls=None)

    mock_client.models.generate_content.side_effect = side_effect

    with patch.object(settings, "llm_api_key", "live-mock-key"), \
         patch.object(settings, "llm_model", "gemini-2.5-flash"), \
         patch.object(settings, "llm_fallback_model", ""), \
         patch("app.llm_client.create_gemini_client", return_value=mock_client), \
         patch("app.llm_client.time.sleep"):
        # Turn 1: create_booking succeeds, next LLM call exhausts retries -> friendly error + 1 owner alert
        reply1 = run_turn("telegram", "cust_palchhi", "palchhi", db=session, adapter=adapter)
        assert "trouble connecting" in reply1.lower()
        assert session.query(Booking).count() == 1
        # Tool result persisted immediately before Step 2 failed
        assert session.query(ToolExecution).filter(ToolExecution.consumed_in_turn.is_(False)).count() == 1

        # Turn 2: customer retries -> does NOT create a duplicate booking
        reply2 = run_turn("telegram", "cust_palchhi", "try again", db=session, adapter=adapter)
        assert reply2 == "Booking confirmed for Palchhi!"
        assert session.query(Booking).count() == 1
        assert session.query(ToolExecution).filter(ToolExecution.consumed_in_turn.is_(False)).count() == 0


def test_tool_create_booking_is_idempotent_for_active_booking(llm_db):
    session, vehicle = llm_db
    r1 = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Palchhi",
        start_date="2026-12-03",
        end_date="2026-12-06",
        channel="telegram",
        chat_id="same_chat_1",
    )
    assert "booking_id" in r1
    assert r1.get("idempotent") is None

    # Second call with same chat, vehicle, and dates returns existing booking
    r2 = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Palchhi",
        start_date="2026-12-03",
        end_date="2026-12-06",
        channel="telegram",
        chat_id="same_chat_1",
    )
    assert r2["booking_id"] == r1["booking_id"]
    assert r2["idempotent"] is True
    assert session.query(Booking).count() == 1


# --- 7. Telegram typing indicator test ---

def test_telegram_sends_typing_indicator_while_working():
    adapter = TelegramAdapter(token="123456:FAKE_TOKEN")
    mock_bot = MagicMock()
    mock_bot.send_chat_action = AsyncMock()
    mock_bot.send_message = AsyncMock()
    adapter._app = SimpleNamespace(bot=mock_bot)

    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=98765),
        message=SimpleNamespace(text="scooter chahiye"),
    )

    with patch("app.services.conversation.handle_incoming", new=AsyncMock(return_value={"text": "Haan ji!"})):
        asyncio.run(adapter._on_text_message(update, None))

    mock_bot.send_chat_action.assert_called()
    assert mock_bot.send_chat_action.call_args.kwargs["chat_id"] == 98765
    mock_bot.send_message.assert_awaited_once_with(chat_id=98765, text="Haan ji!", parse_mode="HTML")
