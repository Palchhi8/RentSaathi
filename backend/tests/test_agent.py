"""Tests for the booking agent loop, tools, step cap, and escalation."""
import datetime
import json
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from unittest.mock import MagicMock, patch

from app.agent.loop import (
    LLMTurnResponse,
    ToolCallResult,
    _execute_tool,
    run_turn,
)
from app.db import Base, init_db
from app.models import (
    Booking,
    DailyLLMUsage,
    Message,
    OwnerNotification,
    Setting,
    Vehicle,
)
from app.routers.settings import get_or_create_settings


@pytest.fixture
def agent_db():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    # Create active scooter
    vehicle = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)

    # Initialize settings
    get_or_create_settings(session)
    session.commit()

    yield session, vehicle.id

    session.close()
    Base.metadata.drop_all(bind=test_engine)


def test_tool_loop_happy_path_booking(agent_db):
    """Test full tool calling chain: check_availability -> confirmed create_booking -> create_payment_link -> text response."""
    session, vehicle_id = agent_db

    from app.models import BookingDraft
    today = datetime.date.today()
    s_date = today + datetime.timedelta(days=5)
    e_date = today + datetime.timedelta(days=8)

    # Pre-confirm draft as if user clicked Confirm button
    session.add(
        BookingDraft(
            channel="telegram",
            chat_id="chat_123",
            vehicle_type="scooter",
            vehicle_id=vehicle_id,
            start_date=s_date,
            end_date=e_date,
            customer_name="Rohan",
            confirmed=True,
            candidate_vehicle_ids_json=json.dumps([vehicle_id]),
        )
    )
    session.commit()

    step_counter = 0

    def mock_llm_chain(messages, tools):
        nonlocal step_counter
        step_counter += 1

        if step_counter == 1:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="check_availability",
                        args={"vehicle_type": "scooter", "start_date": str(s_date), "end_date": str(e_date)},
                    )
                ]
            )
        elif step_counter == 2:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="create_booking",
                        args={
                            "vehicle_id": vehicle_id,
                            "customer_name": "Rohan",
                            "start_date": str(s_date),
                            "end_date": str(e_date),
                        },
                    )
                ]
            )
        elif step_counter == 3:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="create_payment_link",
                        args={"booking_id": 1},
                    )
                ]
            )
        else:
            return LLMTurnResponse(
                text="Aapka Activa 6G book ho gaya hai! Advance pay karne ke liye link pe click karein."
            )

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm_chain):
        reply = run_turn(
            channel="telegram",
            chat_id="chat_123",
            user_text="scooter chahiye 3 din ke liye, mera naam Rohan hai",
            db=session,
        )

        assert "Aapka Activa 6G book ho gaya hai" in reply
        assert step_counter == 4

        booking = session.query(Booking).filter(Booking.customer_chat_id == "chat_123").first()
        assert booking is not None
        assert booking.status == "quoted"
        assert booking.total_amount == 1500.0
        assert booking.advance_amount == 300.0

        messages = session.query(Message).filter(Message.chat_id == "chat_123").all()
        assert len(messages) == 2


def test_step_cap_stops_infinite_tool_loop(agent_db):
    """Test that tool calling is strictly capped at 5 steps."""
    session, _ = agent_db

    call_count = 0

    def endless_tools(messages, tools):
        nonlocal call_count
        call_count += 1
        return LLMTurnResponse(
            tool_calls=[
                ToolCallResult(
                    name="check_availability",
                    args={"vehicle_type": "scooter", "start_date": "2026-12-01", "end_date": "2026-12-04"},
                )
            ]
        )

    with patch("app.agent.loop._call_llm_turn", side_effect=endless_tools):
        reply = run_turn(
            channel="telegram",
            chat_id="chat_infinite",
            user_text="check again",
            db=session,
        )
        assert call_count == 5  # Exactly 5 steps
        assert reply is not None


def test_unknown_tool_name_handled_defensively(agent_db):
    """Test that an unknown tool returned by the model is handled without crashing."""
    session, _ = agent_db

    result = _execute_tool(
        name="non_existent_tool_xyz",
        args={"foo": "bar"},
        channel="telegram",
        chat_id="123",
        db=session,
    )
    assert "error" in result
    assert "Unknown tool name" in result["error"]


def test_escalation_creates_owner_notification(agent_db):
    """Test that discount requests or complaints trigger escalate_to_owner and create notification."""
    session, _ = agent_db

    def discount_escalate(messages, tools):
        return LLMTurnResponse(
            tool_calls=[
                ToolCallResult(
                    name="escalate_to_owner",
                    args={
                        "reason": "Customer requested 20% discount",
                        "suggested_reply": "Maine shop owner ko aapki discount request bhej di hai, woh jald sampark karenge.",
                    },
                )
            ]
        )

    with patch("app.agent.loop._call_llm_turn", side_effect=discount_escalate):
        reply = run_turn(
            channel="telegram",
            chat_id="customer_bargain",
            user_text="can I get a discount on this scooter?",
            db=session,
        )

        assert "Maine shop owner ko" in reply

        # Verify OwnerNotification in DB
        notification = session.query(OwnerNotification).filter(OwnerNotification.kind == "escalation").first()
        assert notification is not None
        payload = json.loads(notification.payload_json)
        assert payload["chat_id"] == "customer_bargain"
        assert "discount" in payload["reason"].lower()


def test_daily_llm_call_cap_stops_calls(agent_db):
    """Test that exceeding the daily LLM call cap politely stops calling the model."""
    session, _ = agent_db

    # Set daily cap to 2 calls
    settings = get_or_create_settings(session)
    settings.daily_llm_call_cap = 2
    session.commit()

    llm_call_count = 0

    def mock_llm(messages, tools):
        nonlocal llm_call_count
        llm_call_count += 1
        return LLMTurnResponse(text="Hello from AI!")

    with patch("app.agent.loop._call_llm_turn", side_effect=mock_llm):
        # 1. First call -> succeeds
        res1 = run_turn("telegram", "chat_cap", "Hi 1", db=session)
        assert res1 == "Hello from AI!"
        assert llm_call_count == 1

        # 2. Second call -> succeeds (reaches cap of 2)
        res2 = run_turn("telegram", "chat_cap", "Hi 2", db=session)
        assert res2 == "Hello from AI!"
        assert llm_call_count == 2

        # 3. Third call -> BLOCKED by daily cap before calling LLM
        res3 = run_turn("telegram", "chat_cap", "Hi 3", db=session)
        assert "daily conversation limit" in res3
        assert llm_call_count == 2  # Model was NOT called a 3rd time
