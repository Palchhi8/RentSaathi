"""Tests for Gemini SDK thought_signature preservation, plain-text history, cleanup migration, parallel calls, and 400 recovery."""
import datetime
import json
import logging
import pytest
from google.genai import types
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.loop import _call_llm_turn, run_turn
from app.config import settings
from app.db import clean_polluted_message_rows, init_db
from app.models import Booking, BookingDraft, Message, Vehicle
from app.routers.settings import get_or_create_settings


class _FakeSDKResponse:
    """Minimal stand-in matching google-genai GenerateContentResponse interface."""

    def __init__(self, content: types.Content, text: str | None = None):
        self.candidates = [type("Candidate", (), {"content": content})()]
        self.function_calls = [
            p.function_call for p in (content.parts or []) if getattr(p, "function_call", None) is not None
        ]
        self.text = text


@pytest.fixture
def ts_db():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    v1 = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    v2 = Vehicle(name="Royal Enfield Classic 350", type="bike", price_per_day=1200.0, active=True)
    session.add_all([v1, v2])
    s = get_or_create_settings(session)
    s.verification_required = False
    session.commit()
    session.refresh(v1)
    session.refresh(v2)
    try:
        yield session, test_engine, v1, v2
    finally:
        session.close()
        test_engine.dispose()


def test_two_step_tool_turn_preserves_exact_sdk_content_and_stores_text_only(ts_db, monkeypatch):
    """Two-step tool turn (check_availability -> create_booking) keeps exact SDK Content parts with thought_signatures and persists text-only history."""
    db, _, v1, _ = ts_db
    monkeypatch.setattr(settings, "llm_api_key", "secret-test-key")

    start_d = (datetime.date.today() + datetime.timedelta(days=2)).isoformat()
    end_d = (datetime.date.today() + datetime.timedelta(days=4)).isoformat()

    # Pre-confirm draft and seed prior plain-text user message containing customer_name
    # so a single confirmed turn executes both check_availability and create_booking end-to-end.
    db.add(
        Message(
            channel="telegram",
            chat_id="ts_chat_1",
            role="user",
            content=f"My name is Palchhi Jain, I want a scooter from {start_d} to {end_d}",
        )
    )
    draft = BookingDraft(
        channel="telegram",
        chat_id="ts_chat_1",
        vehicle_type="scooter",
        vehicle_id=v1.id,
        start_date=datetime.date.fromisoformat(start_d),
        end_date=datetime.date.fromisoformat(end_d),
        customer_name="Palchhi Jain",
        confirmed=True,
    )
    db.add(draft)
    db.commit()

    step1_content = types.Content(
        role="model",
        parts=[
            types.Part(thought=True, text="Checking scooter availability"),
            types.Part(
                function_call=types.FunctionCall(
                    name="check_availability",
                    args={"vehicle_type": "scooter", "start_date": start_d, "end_date": end_d},
                ),
                thought_signature=b"sig-check-avail-001",
            ),
        ],
    )
    step2_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="create_booking",
                    args={
                        "vehicle_id": v1.id,
                        "start_date": start_d,
                        "end_date": end_d,
                        "customer_name": "Palchhi Jain",
                    },
                ),
                thought_signature=b"sig-create-booking-002",
            ),
        ],
    )
    step3_content = types.Content(
        role="model",
        parts=[types.Part.from_text(text="Your booking for Honda Activa 6G is created.")],
    )

    captured_calls = []

    def fake_generate(*, contents, config=None, model=None, fallback_model=None, client=None):
        captured_calls.append({"contents": list(contents), "config": config})
        idx = len(captured_calls)
        if idx == 1:
            return _FakeSDKResponse(step1_content)
        if idx == 2:
            return _FakeSDKResponse(step2_content)
        if idx == 3:
            return _FakeSDKResponse(step3_content, text="Your booking for Honda Activa 6G is created.")
        return _FakeSDKResponse(
            types.Content(role="model", parts=[types.Part.from_text(text="Confirmed!")]),
            text="Confirmed!",
        )

    monkeypatch.setattr("app.agent.loop.generate_content_with_resilience", fake_generate)

    reply = run_turn(
        channel="telegram",
        chat_id="ts_chat_1",
        user_text="Please complete my confirmed booking now.",
        db=db,
    )
    assert reply
    assert len(captured_calls) == 3

    # Step 2 must receive exact step1_content object unchanged, followed by check_availability response
    call2_contents = captured_calls[1]["contents"]
    assert call2_contents[-2] is step1_content
    assert call2_contents[-2].parts[1].thought_signature == b"sig-check-avail-001"
    assert call2_contents[-1].role == "user"
    assert call2_contents[-1].parts[0].function_response.name == "check_availability"

    # Step 3 must preserve BOTH exact step1_content and step2_content objects in order
    call3_contents = captured_calls[2]["contents"]
    assert call3_contents[-4] is step1_content
    assert call3_contents[-3].parts[0].function_response.name == "check_availability"
    assert call3_contents[-2] is step2_content
    assert call3_contents[-2].parts[0].thought_signature == b"sig-create-booking-002"
    assert call3_contents[-1].parts[0].function_response.name == "create_booking"

    # Thinking settings must remain untouched (no skip_thought_signature_validator)
    for c in captured_calls:
        assert not hasattr(c["config"], "skip_thought_signature_validator") or not getattr(
            c["config"], "skip_thought_signature_validator", False
        )

    # DB booking created
    booking = db.query(Booking).filter(Booking.customer_chat_id == "ts_chat_1").first()
    assert booking is not None

    # Stored Message history must contain ONLY plain text (no function_call, function_response, thoughts, or [Tool Call])
    saved_msgs = db.query(Message).filter(Message.chat_id == "ts_chat_1").order_by(Message.id.asc()).all()
    assert [m.role for m in saved_msgs] == ["user", "user", "assistant"]
    for m in saved_msgs:
        lower = m.content.lower()
        assert "[tool call" not in lower
        assert "[tool result" not in lower
        assert "function_call" not in lower
        assert "function_response" not in lower
        assert "thought_signature" not in lower

    # Next turn must load ONLY plain text into contents (never replaying unsigned function_call parts across turns)
    turn2_contents = []

    def fake_generate_turn2(*, contents, config=None, model=None, fallback_model=None, client=None):
        turn2_contents.append(list(contents))
        return _FakeSDKResponse(
            types.Content(role="model", parts=[types.Part.from_text(text="You are welcome!")]),
            text="You are welcome!",
        )

    monkeypatch.setattr("app.agent.loop.generate_content_with_resilience", fake_generate_turn2)
    run_turn(channel="telegram", chat_id="ts_chat_1", user_text="Thanks!", db=db)
    assert len(turn2_contents) == 1
    next_turn_contents = turn2_contents[0]
    for content_item in next_turn_contents:
        for p in content_item.parts or []:
            assert getattr(p, "function_call", None) is None
            assert getattr(p, "function_response", None) is None
            assert getattr(p, "text", None) is not None


def test_startup_migration_removes_polluted_message_rows(ts_db):
    """Startup cleanup migration removes stored rows with tool-call or function-call content while preserving clean text."""
    db, test_engine, _, _ = ts_db

    db.add_all([
        Message(channel="telegram", chat_id="mig_1", role="user", content="Hi, need a scooter"),
        Message(channel="telegram", chat_id="mig_1", role="assistant", content='[Tool Call: check_availability({"vehicle_type": "scooter"})]'),
        Message(channel="telegram", chat_id="mig_1", role="user", content='[Tool Result: {"available": []}]'),
        Message(channel="telegram", chat_id="mig_1", role="tool", content="raw tool payload"),
        Message(channel="telegram", chat_id="mig_1", role="assistant", content="function_call: create_booking()"),
        Message(channel="telegram", chat_id="mig_1", role="assistant", content="function_response: {}"),
        Message(channel="telegram", chat_id="mig_1", role="assistant", content="Missing thought_signature debug"),
        Message(channel="telegram", chat_id="mig_1", role="assistant", content="Honda Activa 6G is available!"),
    ])
    db.commit()

    deleted_count = clean_polluted_message_rows(test_engine)
    assert deleted_count == 6

    # Verify clean plain-text messages remain intact and init_db is idempotent
    init_db(engine_override=test_engine)
    remaining = db.query(Message).filter(Message.chat_id == "mig_1").order_by(Message.id.asc()).all()
    assert [(m.role, m.content) for m in remaining] == [
        ("user", "Hi, need a scooter"),
        ("assistant", "Honda Activa 6G is available!"),
    ]


def test_parallel_tool_calls_order_all_calls_before_all_responses(ts_db, monkeypatch):
    """Parallel tool calls keep all function_call parts first in exact SDK Content, followed by all function_responses in call order."""
    db, _, _, _ = ts_db
    monkeypatch.setattr(settings, "llm_api_key", "secret-test-key")

    start_d = (datetime.date.today() + datetime.timedelta(days=5)).isoformat()
    end_d = (datetime.date.today() + datetime.timedelta(days=6)).isoformat()

    parallel_content = types.Content(
        role="model",
        parts=[
            types.Part(
                function_call=types.FunctionCall(
                    name="check_availability",
                    args={"vehicle_type": "scooter", "start_date": start_d, "end_date": end_d},
                ),
                thought_signature=b"sig-parallel-head",
            ),
            types.Part(
                function_call=types.FunctionCall(
                    name="check_availability",
                    args={"vehicle_type": "bike", "start_date": start_d, "end_date": end_d},
                ),
            ),
        ],
    )

    captured_contents = []

    def fake_generate(*, contents, config=None, model=None, fallback_model=None, client=None):
        captured_contents.append(list(contents))
        if len(captured_contents) == 1:
            return _FakeSDKResponse(parallel_content)
        return _FakeSDKResponse(
            types.Content(role="model", parts=[types.Part.from_text(text="Both scooters and bikes are available.")]),
            text="Both scooters and bikes are available.",
        )

    monkeypatch.setattr("app.agent.loop.generate_content_with_resilience", fake_generate)

    reply = run_turn(
        channel="telegram",
        chat_id="ts_parallel",
        user_text=f"Do you have scooter or bike from {start_d} to {end_d}?",
        db=db,
    )
    assert reply
    assert len(captured_contents) == 2

    second_call = captured_contents[1]
    model_calls_item = second_call[-2]
    user_responses_item = second_call[-1]

    # Exact Content preserved first with all function calls before responses
    assert model_calls_item is parallel_content
    assert model_calls_item.role == "model"
    assert [p.function_call.name for p in model_calls_item.parts] == ["check_availability", "check_availability"]
    assert model_calls_item.parts[0].thought_signature == b"sig-parallel-head"

    # Responses follow in one user turn matching the exact order of calls
    assert user_responses_item.role == "user"
    assert len(user_responses_item.parts) == 2
    assert [p.function_response.name for p in user_responses_item.parts] == ["check_availability", "check_availability"]
    # First response is for scooter (Honda Activa 6G), second is for bike (Royal Enfield Classic 350)
    resp0_names = [v["name"] for v in user_responses_item.parts[0].function_response.response["vehicles"]]
    resp1_names = [v["name"] for v in user_responses_item.parts[1].function_response.response["vehicles"]]
    assert "Honda Activa 6G" in resp0_names
    assert "Royal Enfield Classic 350" in resp1_names


def test_400_thought_signature_logs_structure_rebuilds_text_and_retries_once(monkeypatch, caplog):
    """On Gemini 400 missing thought_signature, log roles/part types (no secrets), rebuild text-only contents, and retry once."""
    monkeypatch.setattr(settings, "llm_api_key", "super-secret-api-key-123")

    unsigned_content = types.Content(
        role="model",
        parts=[
            types.Part.from_function_call(name="check_availability", args={"vehicle_type": "scooter"}),
        ],
    )
    messages = [
        {"role": "system", "content": "MANDATORY REPLY LANGUAGE: english"},
        {"role": "user", "content": "I want a scooter tomorrow"},
        {"role": "raw_model_content", "content": unsigned_content},
        {"role": "tool_responses", "responses": [("check_availability", {"available_vehicles": []})]},
    ]

    attempts = []

    def fake_generate(*, contents, config=None, model=None, fallback_model=None, client=None):
        attempts.append(list(contents))
        if len(attempts) == 1:
            raise RuntimeError(
                "400 INVALID_ARGUMENT: Function call is missing a thought_signature in functionCall parts "
                "(function call default_api:check_availability, position 13)"
            )
        return _FakeSDKResponse(
            types.Content(role="model", parts=[types.Part.from_text(text="Recovered clean answer")]),
            text="Recovered clean answer",
        )

    monkeypatch.setattr("app.agent.loop.generate_content_with_resilience", fake_generate)

    with caplog.at_level(logging.ERROR):
        res = _call_llm_turn(messages, tools=[])

    assert not res.is_error
    assert res.text == "Recovered clean answer"
    assert len(attempts) == 2

    # First attempt had function_call + function_response; recovery attempt MUST be pure text-only
    assert len(attempts[1]) == 1
    assert attempts[1][0].role == "user"
    assert attempts[1][0].parts[0].text == "I want a scooter tomorrow"
    assert getattr(attempts[1][0].parts[0], "function_call", None) is None

    # Error log must include structure (roles and part types) and NEVER leak API keys
    error_logs = "\n".join(r.message for r in caplog.records if r.levelno >= logging.ERROR)
    assert "thought_signature" in error_logs
    assert '"function_call"' in error_logs
    assert '"function_response"' in error_logs
    assert '"has_thought_signature": false' in error_logs
    assert "super-secret-api-key-123" not in error_logs

    # If the single recovery retry also fails with 400, do NOT retry again
    attempts.clear()

    def always_400(*, contents, config=None, model=None, fallback_model=None, client=None):
        attempts.append(list(contents))
        raise RuntimeError("400 INVALID_ARGUMENT: Function call is missing a thought_signature")

    monkeypatch.setattr("app.agent.loop.generate_content_with_resilience", always_400)
    res_fail = _call_llm_turn(messages, tools=[])
    assert res_fail.is_error
    assert len(attempts) == 2  # initial attempt + 1 recovery retry only
