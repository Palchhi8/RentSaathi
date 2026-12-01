"""Tests for agent language detection/preference, state injection, history hygiene, guards, and /new command."""
import asyncio
import datetime
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.loop import (
    LLMTurnResponse,
    ToolCallResult,
    build_state_context_block,
    detect_explicit_language_request,
    detect_message_language,
    run_turn,
)
from app.agent.tools import tool_check_availability
from app.db import init_db, Base
from app.models import (
    Booking,
    ChatState,
    Inspection,
    InspectionPhoto,
    Message,
    ToolExecution,
    Vehicle,
)
from app.routers.settings import get_or_create_settings
from app.services.conversation import handle_incoming


@pytest.fixture
def db_session():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    scooter = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    bike = Vehicle(name="Royal Enfield Classic", type="bike", price_per_day=1000.0, active=True)
    session.add_all([scooter, bike])
    get_or_create_settings(session)
    session.commit()

    yield session, scooter.id, bike.id

    session.close()
    Base.metadata.drop_all(bind=test_engine)


def test_language_switch_on_request_and_persistence(db_session):
    """Explicit language request ('speak in english') stores per-chat preference and persists across turns."""
    session, _, _ = db_session
    captured_prompts = []

    def mock_llm(messages, tools):
        captured_prompts.append(messages)
        if len(captured_prompts) <= 2:
            return LLMTurnResponse(text="Sure! I will speak with you in English from now on.")
        return LLMTurnResponse(text="Haan ji, main Hindi mein baat karunga.")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply1 = run_turn("telegram", "chat_lang_1", "speak in english", db=session)

    assert "English" in reply1
    state = session.query(ChatState).filter_by(channel="telegram", chat_id="chat_lang_1").one()
    assert state.language_preference == "english"

    # Second turn without explicit mention should still carry english preference in prompt
    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply2 = run_turn("telegram", "chat_lang_1", "scooter price?", db=session)

    assert reply2
    state_msgs = [m["content"] for m in captured_prompts[1] if m.get("role") == "system"]
    assert any("english" in msg.lower() for msg in state_msgs)

    # Switch preference explicitly to hindi
    assert detect_explicit_language_request("please speak in hindi") == "hindi"
    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        run_turn("telegram", "chat_lang_1", "speak in hindi", db=session)

    session.refresh(state)
    assert state.language_preference == "hindi"


def test_english_message_after_hinglish_history_gets_english_reply(db_session):
    """An English latest message after Hinglish chat history injects English instruction and gets English reply."""
    session, _, _ = db_session
    chat_id = "chat_hinglish_hist"

    session.add_all([
        Message(channel="telegram", chat_id=chat_id, role="user", content="scooter chahiye 2 din ke liye"),
        Message(channel="telegram", chat_id=chat_id, role="assistant", content="Haan ji, kaunsi dates ke liye chahiye?"),
        Message(channel="telegram", chat_id=chat_id, role="user", content="kal se parso tk"),
        Message(channel="telegram", chat_id=chat_id, role="assistant", content="Activa available hai ₹500 per day mein."),
    ])
    session.commit()

    captured = {}

    def mock_llm(messages, tools):
        captured["messages"] = messages
        return LLMTurnResponse(text="Yes, we accept UPI or cash at pickup once your booking is confirmed.")

    user_msg = "Do you accept UPI payments for the scooter rental?"
    assert detect_message_language(user_msg) == "english"

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply = run_turn("telegram", chat_id, user_msg, db=session)

    assert reply == "Yes, we accept UPI or cash at pickup once your booking is confirmed."
    system_text = "\n".join(m["content"] for m in captured["messages"] if m.get("role") == "system")
    assert "english" in system_text.lower()


def test_state_block_contains_active_booking_and_available_types(db_session):
    """State context block injects customer's active booking, next step, and available vehicle types."""
    session, scooter_id, _ = db_session
    chat_id = "chat_state_1"

    booking = Booking(
        vehicle_id=scooter_id,
        customer_channel="telegram",
        customer_chat_id=chat_id,
        customer_name="Aarav",
        start_date=datetime.date(2026, 12, 1),
        end_date=datetime.date(2026, 12, 4),
        total_amount=1500.0,
        advance_amount=300.0,
        report_token="tok_state_1",
        status="picked_up",
    )
    session.add(booking)
    session.commit()

    block = build_state_context_block(
        db=session,
        channel="telegram",
        chat_id=chat_id,
        user_text="I want to book a bike from 2026-12-10 to 2026-12-12",
        detected_lang="english",
        explicit_preference=None,
    )

    assert str(booking.id) in block
    assert "Honda Activa 6G" in block
    assert "picked_up" in block
    assert "2026-12-01" in block
    assert "2026-12-04" in block
    assert "return" in block.lower()
    assert "bike" in block.lower()
    assert "new" in block.lower()

    captured = {}

    def mock_llm(messages, tools):
        captured["messages"] = messages
        return LLMTurnResponse(text="Your Activa booking is picked up; let me help with a new bike booking!")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        run_turn("telegram", chat_id, "I want a new bike booking for 2026-12-10 to 2026-12-12", db=session)

    all_system = "\n".join(m["content"] for m in captured["messages"] if m.get("role") == "system")
    assert f"#{booking.id}" in all_system or str(booking.id) in all_system
    assert "picked_up" in all_system


def test_duplicate_reply_guard_regenerates_once(db_session):
    """If the model repeats the exact previous assistant reply, the loop regenerates once with a non-repeat note."""
    session, _, _ = db_session
    chat_id = "chat_dup_guard"
    repeated_text = "Aapki query check kar li hai. Kripya batayein kya booking aage process karein?"

    session.add_all([
        Message(channel="telegram", chat_id=chat_id, role="user", content="hello"),
        Message(channel="telegram", chat_id=chat_id, role="assistant", content=repeated_text),
    ])
    session.commit()

    calls = []

    def mock_llm(messages, tools):
        calls.append(messages)
        if len(calls) == 1:
            return LLMTurnResponse(text=repeated_text)
        return LLMTurnResponse(text="Yes, our shop is open from 8 AM to 9 PM daily.")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply = run_turn("telegram", chat_id, "What are your shop timings?", db=session)

    assert len(calls) == 2
    assert reply == "Yes, our shop is open from 8 AM to 9 PM daily."
    second_call_text = "\n".join(m["content"] for m in calls[1])
    assert "repeat" in second_call_text.lower() or "identical" in second_call_text.lower() or "different" in second_call_text.lower()


def test_no_filler_tool_reprompt_and_empty_availability_alternatives(db_session):
    """Booking/availability question without tool call reprompts once; full fleet returns nearest dates & other types."""
    session, scooter_id, _ = db_session
    chat_id = "chat_tool_reprompt"

    # Block the only scooter from 2026-12-20 to 2026-12-22
    session.add(
        Booking(
            vehicle_id=scooter_id,
            customer_channel="telegram",
            customer_chat_id="other_chat",
            customer_name="Blocked",
            start_date=datetime.date(2026, 12, 20),
            end_date=datetime.date(2026, 12, 22),
            total_amount=1500.0,
            advance_amount=300.0,
            report_token="tok_blocked_1",
            status="confirmed",
        )
    )
    session.commit()

    # Verify tool returns nearest free dates and other available types when scooter is unavailable
    avail = tool_check_availability(session, "scooter", "2026-12-20", "2026-12-22")
    assert avail["available"] is False
    assert avail["vehicles"] == []
    assert avail.get("nearest_free_dates")
    assert "bike" in repr(avail.get("other_available_types", [])).lower()

    calls = []

    def mock_llm(messages, tools):
        calls.append(messages)
        if len(calls) == 1:
            # First returns filler text with no tool call on an availability question
            return LLMTurnResponse(text="Let me check on that for you.")
        if len(calls) == 2:
            # After reprompt, calls check_availability
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="check_availability",
                        args={"vehicle_type": "scooter", "start_date": "2026-12-20", "end_date": "2026-12-22"},
                    )
                ]
            )
        return LLMTurnResponse(
            text="No scooters are available from 2026-12-20 to 2026-12-22, but scooters are free from 2026-12-23 and bikes are available now."
        )

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply = run_turn(
            "telegram",
            chat_id,
            "Is a scooter available from 2026-12-20 to 2026-12-22?",
            db=session,
        )

    assert len(calls) == 3
    assert "2026-12-23" in reply or "bike" in reply.lower()
    reprompt_text = "\n".join(m["content"] for m in calls[1])
    assert "tool" in reprompt_text.lower()


def test_history_hygiene_cap_12_and_filters_errors_and_dups(db_session):
    """Only last 12 messages are sent, error/alert strings are dropped, consecutive dups collapsed, errors not persisted."""
    session, _, _ = db_session
    chat_id = "chat_hygiene"

    rows = []
    # 16 normal pairs + consecutive duplicates + an error string
    for i in range(8):
        rows.append(Message(channel="telegram", chat_id=chat_id, role="user", content=f"user msg {i}"))
        rows.append(Message(channel="telegram", chat_id=chat_id, role="assistant", content=f"assistant msg {i}"))
    rows.append(Message(channel="telegram", chat_id=chat_id, role="assistant", content="assistant msg 7"))  # consecutive dup
    rows.append(
        Message(
            channel="telegram",
            chat_id=chat_id,
            role="assistant",
            content="Sorry, I am having trouble connecting right now. Please try sending your message again in a moment — our shop owner has also been notified to help!",
        )
    )
    rows.append(Message(channel="telegram", chat_id=chat_id, role="assistant", content="[LLM_ERROR] 503"))
    session.add_all(rows)
    session.commit()

    captured = {}

    def mock_llm(messages, tools):
        captured["messages"] = messages
        return LLMTurnResponse(text="Clean final answer.")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        reply = run_turn("telegram", chat_id, "Latest question", db=session)

    assert reply == "Clean final answer."
    non_system = [m for m in captured["messages"] if m.get("role") != "system"]
    # Up to 12 history messages + 1 current user turn = <= 13
    assert len(non_system) <= 13
    contents = [m["content"] for m in non_system]
    assert not any("[LLM_ERROR]" in c or "having trouble connecting" in c for c in contents)
    # No consecutive identical assistant messages
    assistant_only = [m["content"] for m in non_system if m.get("role") == "assistant"]
    for idx in range(1, len(assistant_only)):
        assert assistant_only[idx] != assistant_only[idx - 1]

    # Now simulate an LLM turn failure and verify the error fallback is NOT saved into Message history
    before_count = session.query(Message).filter_by(channel="telegram", chat_id=chat_id).count()
    with patch(
        "app.agent.loop._call_llm_turn",
        return_value=LLMTurnResponse(is_error=True, error_detail="503 UNAVAILABLE", retry_count=3),
    ):
        err_reply = run_turn("telegram", chat_id, "Trigger error turn", db=session)

    assert "trouble connecting" in err_reply.lower() or "sorry" in err_reply.lower()
    saved_msgs = session.query(Message).filter_by(channel="telegram", chat_id=chat_id).order_by(Message.id.asc()).all()
    assert len(saved_msgs) == before_count + 1  # Only user message saved, not fallback assistant error
    assert saved_msgs[-1].role == "user"
    assert saved_msgs[-1].content == "Trigger error turn"


def test_new_command_clears_history_only_and_preserves_bookings_and_photos(db_session):
    """/new clears Message and ToolExecution history only, keeps Booking, InspectionPhoto, and ChatState."""
    session, scooter_id, _ = db_session
    chat_id = "chat_new_cmd"

    session.add(ChatState(channel="telegram", chat_id=chat_id, language_preference="english"))
    session.add_all([
        Message(channel="telegram", chat_id=chat_id, role="user", content="Hi"),
        Message(channel="telegram", chat_id=chat_id, role="assistant", content="Hello!"),
    ])
    session.add(
        ToolExecution(
            channel="telegram",
            chat_id=chat_id,
            tool_name="check_availability",
            args_json="{}",
            result_json="{}",
        )
    )
    booking = Booking(
        vehicle_id=scooter_id,
        customer_channel="telegram",
        customer_chat_id=chat_id,
        customer_name="Maya",
        start_date=datetime.date(2026, 12, 1),
        end_date=datetime.date(2026, 12, 3),
        total_amount=1000.0,
        advance_amount=200.0,
        report_token="tok_new_cmd_1",
        status="confirmed",
    )
    session.add(booking)
    session.flush()
    inspection = Inspection(booking_id=booking.id, kind="pickup")
    session.add(inspection)
    session.flush()
    photo = InspectionPhoto(inspection_id=inspection.id, angle="front", file_path="/tmp/front.jpg")
    session.add(photo)
    session.commit()

    result = asyncio.run(handle_incoming(channel="telegram", chat_id=chat_id, text="/new", db=session))

    assert result["type"] == "command"
    assert "clear" in result["text"].lower() or "fresh" in result["text"].lower() or "new" in result["text"].lower()
    assert session.query(Message).filter_by(channel="telegram", chat_id=chat_id).count() == 0
    assert session.query(ToolExecution).filter_by(channel="telegram", chat_id=chat_id).count() == 0
    assert session.query(Booking).filter_by(customer_channel="telegram", customer_chat_id=chat_id).count() == 1
    assert session.query(InspectionPhoto).filter_by(inspection_id=inspection.id).count() == 1
    state = session.query(ChatState).filter_by(channel="telegram", chat_id=chat_id).one()
    assert state.language_preference == "english"
