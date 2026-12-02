"""Tests for tool-call output filtering, BookingDraft validation, Confirm/Change buttons,
multilingual deterministic HTML templates, HTML escaping, and AUTO / temperature 0.2 config.
"""
import asyncio
import datetime
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.loop import (
    LLMTurnResponse,
    ToolCallResult,
    _call_llm_turn,
    is_leaked_tool_or_json_text,
    run_turn,
)
from app.agent.templates import (
    escape_html,
    render_availability_html,
    render_booking_summary_html,
    render_payment_link_html,
    render_quote_html,
    render_verification_prompt_html,
    sanitize_to_html,
)
from app.agent.tools import TOOL_DEFINITIONS
from app.channels.base import InMemoryChannelAdapter
from app.config import settings
from app.db import Base, init_db
from app.models import Booking, BookingDraft, Message, Vehicle
from app.routers.settings import get_or_create_settings
from app.services.conversation import handle_incoming


@pytest.fixture
def draft_db():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    scooter = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    bike = Vehicle(name="Royal Enfield", type="bike", price_per_day=1000.0, active=True)
    session.add_all([scooter, bike])
    get_or_create_settings(session)
    session.commit()

    yield session, scooter.id, bike.id

    session.close()
    Base.metadata.drop_all(bind=test_engine)


def test_tool_call_text_filtered_and_retried(draft_db):
    """Any leaked [Tool Call: ...], tool_call, function call, or JSON text is dropped and retried once."""
    session, _, _ = draft_db
    chat_id = "chat_leak_1"

    assert is_leaked_tool_or_json_text('[Tool Call: create_booking({"vehicle_id": 1})]') is True
    assert is_leaked_tool_or_json_text("tool_call create_booking") is True
    assert is_leaked_tool_or_json_text('{"vehicle_id": 1, "start_date": "2026-12-10"}') is True
    assert is_leaked_tool_or_json_text("create_booking(vehicle_id=1)") is True
    assert is_leaked_tool_or_json_text("Sure! Please tell me your rental dates.") is False

    calls = []

    def mock_llm(messages, tools):
        calls.append(messages)
        if len(calls) == 1:
            return LLMTurnResponse(text='[Tool Call: create_booking({"vehicle_id": 1})]')
        return LLMTurnResponse(text="Please share your rental dates and vehicle preference.")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply = run_turn("telegram", chat_id, "Hi", db=session)

    assert len(calls) == 2
    assert "[Tool Call" not in reply
    assert "Please share your rental dates" in reply
    # Second call includes instruction to use real structured function calling
    retry_notes = "\n".join(m["content"] for m in calls[1])
    assert "function calling" in retry_notes.lower()
    # Leaked text never persisted to Message history
    asst_rows = session.query(Message).filter_by(channel="telegram", chat_id=chat_id, role="assistant").all()
    assert len(asst_rows) == 1
    assert "[Tool Call" not in asst_rows[0].content


def test_altered_customer_name_blocked(draft_db):
    """Altered customer name ('Palchhi Jainok' vs 'Palchhi Jain') is blocked before create_booking runs."""
    session, scooter_id, _ = draft_db
    chat_id = "chat_name_guard"
    today = datetime.date.today()
    s_d = str(today + datetime.timedelta(days=5))
    e_d = str(today + datetime.timedelta(days=8))

    step = 0

    def mock_llm(messages, tools):
        nonlocal step
        step += 1
        if step == 1:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="check_availability",
                        args={"vehicle_type": "scooter", "start_date": s_d, "end_date": e_d},
                    )
                ]
            )
        if step == 2:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="create_booking",
                        args={
                            "vehicle_id": scooter_id,
                            "customer_name": "Palchhi Jainok",  # altered spelling!
                            "start_date": s_d,
                            "end_date": e_d,
                        },
                    )
                ]
            )
        return LLMTurnResponse(text="Could you please confirm your exact name?")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply = run_turn(
            "telegram",
            chat_id,
            f"My name is Palchhi Jain, I want a scooter from {s_d} to {e_d}",
            db=session,
        )

    assert session.query(Booking).count() == 0
    assert "confirm your exact name" in reply.lower() or "palchhi" in reply.lower() or "scooter" in reply.lower()


def test_unseen_vehicle_id_blocked(draft_db):
    """A vehicle_id not returned by check_availability in this conversation is blocked."""
    session, scooter_id, bike_id = draft_db
    chat_id = "chat_vid_guard"
    today = datetime.date.today()
    s_d = str(today + datetime.timedelta(days=4))
    e_d = str(today + datetime.timedelta(days=6))

    step = 0

    def mock_llm(messages, tools):
        nonlocal step
        step += 1
        if step == 1:
            # Availability only checked for scooter (returns scooter_id, NOT bike_id)
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="check_availability",
                        args={"vehicle_type": "scooter", "start_date": s_d, "end_date": e_d},
                    )
                ]
            )
        if step == 2:
            # Model ignores check_availability result and tries bike_id!
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="create_booking",
                        args={
                            "vehicle_id": bike_id,
                            "customer_name": "Rohan",
                            "start_date": s_d,
                            "end_date": e_d,
                        },
                    )
                ]
            )
        return LLMTurnResponse(text="Which scooter would you prefer?")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        run_turn(
            "telegram",
            chat_id,
            f"I am Rohan, book a scooter from {s_d} to {e_d}",
            db=session,
        )

    assert session.query(Booking).count() == 0
    draft = session.query(BookingDraft).filter_by(channel="telegram", chat_id=chat_id).one()
    assert draft.confirmed is False


def test_booking_not_created_before_confirm_button_then_confirm_creates(draft_db):
    """Summary with Confirm/Change buttons must appear first; booking is ONLY created after Confirm."""
    session, scooter_id, _ = draft_db
    adapter = InMemoryChannelAdapter()
    chat_id = "chat_confirm_btn"
    today = datetime.date.today()
    s_d = str(today + datetime.timedelta(days=3))
    e_d = str(today + datetime.timedelta(days=6))

    step = 0

    def mock_llm(messages, tools):
        nonlocal step
        step += 1
        if step == 1:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="check_availability",
                        args={"vehicle_type": "scooter", "start_date": s_d, "end_date": e_d},
                    )
                ]
            )
        return LLMTurnResponse(
            tool_calls=[
                ToolCallResult(
                    name="create_booking",
                    args={
                        "vehicle_id": scooter_id,
                        "customer_name": "Meera",
                        "start_date": s_d,
                        "end_date": e_d,
                    },
                )
            ]
        )

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        res_before = asyncio.run(
            handle_incoming(
                channel="telegram",
                chat_id=chat_id,
                text=f"I am Meera, book Honda Activa 6G from {s_d} to {e_d}",
                adapter=adapter,
                db=session,
            )
        )

    # Booking must NOT exist before Confirm button press!
    assert session.query(Booking).count() == 0
    assert res_before["type"] == "draft_confirmation"
    assert "<b>" in res_before["text"]
    assert "*" not in res_before["text"]
    assert len(adapter.sent_buttons) == 1
    cb_vals = [btn[1] for btn in adapter.sent_buttons[0]["buttons"]]
    assert "draft:confirm" in cb_vals
    assert "draft:change" in cb_vals

    # Pressing Confirm button creates the booking!
    res_confirm = asyncio.run(
        handle_incoming(
            channel="telegram",
            chat_id=chat_id,
            text="/draft_confirm",
            adapter=adapter,
            db=session,
        )
    )
    assert res_confirm["type"] == "booking_created"
    assert session.query(Booking).count() == 1
    booking = session.query(Booking).one()
    assert booking.customer_name == "Meera"
    assert booking.status == "quoted"


def test_deterministic_templates_languages_and_html_escaping():
    """Templates render English/Hindi/Hinglish with HTML <b> and escape unsafe user input cleanly."""
    xss_name = '<script>alert("x")</script> & Co'
    avail = {
        "vehicle_type": "scooter",
        "start_date": "2026-12-10",
        "end_date": "2026-12-12",
        "days": 2,
        "vehicles": [{"vehicle_id": 1, "name": "Activa <6G>", "price_per_day": 500.0, "total_price": 1000.0}],
    }

    for lang in ("english", "hindi", "hinglish"):
        a_html = render_availability_html(lang, avail)
        q_html = render_quote_html(lang, "Activa <6G>", "2026-12-10", "2026-12-12", 2, 500.0, 1000.0, 200.0, 1000.0)
        s_html = render_booking_summary_html(lang, xss_name, "Activa <6G>", "2026-12-10", "2026-12-12", 2, 500.0, 1000.0, 200.0, 1000.0)
        p_html = render_payment_link_html(lang, 7, 200.0, 1000.0, 1200.0, "https://rzp.io/i/test&x=1", True)
        v_html = render_verification_prompt_html(lang, "awaiting_selfie", selfie_code="AB12CD", terms_text="No rash driving & wear helmet")

        for block in (a_html, q_html, s_html, p_html, v_html):
            assert "<b>" in block
            assert "**" not in block
        assert "&lt;script&gt;" in s_html
        assert "<script>" not in s_html
        assert "&amp; Co" in s_html
        assert "Activa &lt;6G&gt;" in a_html

    assert escape_html("A < B & C > D") == "A &lt; B &amp; C &gt; D"
    assert sanitize_to_html("Hello **World** & <tag>") == "Hello World &amp; &lt;tag&gt;"
    assert sanitize_to_html("<b>Bold</b> *italic*") == "<b>Bold</b> italic"


def test_llm_config_uses_auto_mode_and_temperature_02(monkeypatch):
    """Gemini call config enforces function calling mode AUTO and temperature 0.2."""
    monkeypatch.setattr(settings, "llm_api_key", "fake-live-key")
    captured = {}

    def fake_generate(contents, model=None, config=None):
        captured["config"] = config
        captured["contents"] = contents
        return SimpleNamespace(text="How can I help?", function_calls=None)

    with patch("app.agent.loop.generate_content_with_resilience", side_effect=fake_generate):
        resp = _call_llm_turn([{"role": "user", "content": "Hello"}], TOOL_DEFINITIONS)

    assert resp.text == "How can I help?"
    cfg = captured["config"]
    assert cfg.temperature == 0.2
    assert str(cfg.tool_config.function_calling_config.mode).endswith("AUTO")
