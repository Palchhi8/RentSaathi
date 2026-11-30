"""Unit and integration tests for Channel layer, Telegram adapter, and conversation service.

Covers:
- Angle-sequencing for 5-angle pickup & return inspections
- Rate-limit logic as plain functions
- Tiny and blurry image quality validation
- Commands: /start, /help, /link <code>
- Owner notifications reading strictly from database (never .env)
"""
import asyncio
import datetime
import io
import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.channels.base import InMemoryChannelAdapter
from app.db import Base, init_db
from app.models import (
    Booking,
    DamageReport,
    Inspection,
    InspectionPhoto,
    Message,
    Owner,
    OwnerNotification,
    Setting,
    Vehicle,
)
from app.routers.settings import get_or_create_settings
from app.services.conversation import (
    check_rate_limit,
    get_active_inspection_target,
    get_next_expected_angle,
    handle_incoming,
    notify_owner,
    save_inspection_photo_step,
    validate_photo_quality,
)
from app.services.owner_chat import generate_link_code


def create_synthetic_image(width=400, height=400, sharp=True) -> bytes:
    """Create a synthetic test image with high-contrast sharp edges or smooth blur."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if sharp:
        # High contrast geometric checkerboard/lines for high Laplacian variance
        for i in range(0, width, 40):
            cv2.line(img, (i, 0), (i, height), (255, 255, 255), 3)
        for j in range(0, height, 40):
            cv2.line(img, (0, j), (width, j), (255, 255, 255), 3)
        cv2.putText(img, "TEST SCOOTER", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        # Uniform or heavily blurred low variance image
        img[:] = (128, 128, 128)
    _, buf = cv2.imencode(".jpg", img)
    return bytes(buf)


@pytest.fixture
def conversation_db():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    # Create active vehicle
    vehicle = Vehicle(name="Activa 6G", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)

    # Init settings (default rate_limit_per_minute = 10)
    get_or_create_settings(session)
    session.commit()

    temp_dir = tempfile.mkdtemp()

    yield session, vehicle, temp_dir

    session.close()
    Base.metadata.drop_all(bind=test_engine)
    shutil.rmtree(temp_dir, ignore_errors=True)


# --- 1. Rate Limit Plain Function Tests ---

def test_check_rate_limit_plain_function(conversation_db):
    session, vehicle, _ = conversation_db
    channel = "telegram"
    chat_id = "test_user_123"

    now = datetime.datetime.utcnow()

    # Under limit: 0 messages sent, limit is 3
    assert check_rate_limit(channel, chat_id, limit_per_minute=3, db=session, now=now) is True

    # Add 2 user messages within the window
    session.add(Message(channel=channel, chat_id=chat_id, role="user", content="msg 1", created_at=now))
    session.add(Message(channel=channel, chat_id=chat_id, role="user", content="msg 2", created_at=now))
    session.commit()
    assert check_rate_limit(channel, chat_id, limit_per_minute=3, db=session, now=now) is True

    # Add 3rd message -> hits limit
    session.add(Message(channel=channel, chat_id=chat_id, role="user", content="msg 3", created_at=now))
    session.commit()
    assert check_rate_limit(channel, chat_id, limit_per_minute=3, db=session, now=now) is False

    # Old messages outside 60-second window do not count
    two_minutes_later = now + datetime.timedelta(seconds=65)
    assert check_rate_limit(channel, chat_id, limit_per_minute=3, db=session, now=two_minutes_later) is True


def test_rate_limit_integration_in_handle_incoming(conversation_db):
    session, _, _ = conversation_db
    channel = "telegram"
    chat_id = "spammer_user"

    now = datetime.datetime.utcnow()
    # Fill up rate limit with 10 messages
    for i in range(10):
        session.add(Message(channel=channel, chat_id=chat_id, role="user", content=f"spam {i}", created_at=now))
    session.commit()

    # Next incoming message should be rate limited
    res = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, text="hello", db=session))
    assert res["type"] == "rate_limited"
    assert "too quickly" in res["text"].lower()


# --- 2. Image Quality Plain Function Tests ---

def test_validate_photo_quality_sharp():
    sharp_bytes = create_synthetic_image(400, 400, sharp=True)
    is_valid, msg = validate_photo_quality(sharp_bytes)
    assert is_valid is True
    assert "OK" in msg


def test_validate_photo_quality_tiny():
    # Tiny 80x80 image
    tiny_bytes = create_synthetic_image(80, 80, sharp=True)
    is_valid, msg = validate_photo_quality(tiny_bytes)
    assert is_valid is False
    assert "too small" in msg.lower()


def test_validate_photo_quality_blurry():
    # Solid gray / completely flat blurry image with 0 variance
    blurry_bytes = create_synthetic_image(400, 400, sharp=False)
    is_valid, msg = validate_photo_quality(blurry_bytes)
    assert is_valid is False
    assert "blurry" in msg.lower() or "focus" in msg.lower()


# --- 3. Commands Tests ---

def test_start_command(conversation_db):
    session, _, _ = conversation_db
    res = asyncio.run(handle_incoming(channel="telegram", chat_id="user_1", text="/start", db=session))
    assert res["type"] == "command"
    assert "RentSaathi" in res["text"]
    assert "Goa" in res["text"]


def test_help_command(conversation_db):
    session, _, _ = conversation_db
    res = asyncio.run(handle_incoming(channel="telegram", chat_id="user_1", text="/help", db=session))
    assert res["type"] == "command"
    assert "/link" in res["text"]
    assert "Bookings" in res["text"]


def test_link_command_success_and_failures(conversation_db):
    session, _, _ = conversation_db
    # Create owner
    owner = Owner(email="owner@rentsaathi.com", password_hash="dummy_hash")
    session.add(owner)
    session.commit()

    # Generate link code
    valid_code = generate_link_code(session)

    # Missing code
    res_no_code = asyncio.run(handle_incoming(channel="telegram", chat_id="owner_chat_99", text="/link", db=session))
    assert "provide your 6-character link code" in res_no_code["text"]

    # Invalid code
    res_invalid = asyncio.run(handle_incoming(channel="telegram", chat_id="owner_chat_99", text="/link WRONG1", db=session))
    assert "Linking failed" in res_invalid["text"]

    # Valid code
    res_valid = asyncio.run(handle_incoming(channel="telegram", chat_id="owner_chat_99", text=f"/link {valid_code}", db=session))
    assert "Owner account linked successfully" in res_valid["text"]

    # Verify owner has telegram_chat_id
    session.refresh(owner)
    assert owner.telegram_chat_id == "owner_chat_99"

    # Reusing the same code fails
    res_reused = asyncio.run(handle_incoming(channel="telegram", chat_id="owner_chat_99", text=f"/link {valid_code}", db=session))
    assert "already been used" in res_reused["text"]


# --- 4. Angle Sequencing and Rental Lifecycle Tests ---

def test_angle_sequencing_pickup_and_return_lifecycle(conversation_db):
    session, vehicle, temp_upload_dir = conversation_db
    channel = "telegram"
    chat_id = "customer_goa_01"

    # 1. Create a confirmed booking
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Rohan",
        customer_channel=channel,
        customer_chat_id=chat_id,
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="confirmed",
        report_token="test_report_token_angle_seq",
    )
    session.add(booking)
    session.commit()

    # Test get_active_inspection_target
    target = get_active_inspection_target(session, channel, chat_id)
    assert target is not None
    assert target[0].id == booking.id
    assert target[1] == "pickup"

    # Test get_next_expected_angle
    assert get_next_expected_angle(session, booking.id, "pickup") == "front"

    # Patch UPLOAD_ROOT in conversation module to temp_upload_dir
    with patch("app.services.conversation.UPLOAD_ROOT", temp_upload_dir):
        sharp_photo = create_synthetic_image(400, 400, sharp=True)

        # Upload Photo 1 (front)
        res1 = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
        assert res1["type"] == "inspection_step"
        assert "Photo 1 of 5 (front of the vehicle) received!" in res1["text"]
        assert "Photo 2 of 5: back of the vehicle" in res1["text"]
        assert get_next_expected_angle(session, booking.id, "pickup") == "back"

        # Reject blurry photo in the middle of sequencing without advancing angle
        blurry_photo = create_synthetic_image(400, 400, sharp=False)
        res_blurry = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=blurry_photo, db=session))
        assert res_blurry["type"] == "photo_rejected"
        # Angle must still be 'back'
        assert get_next_expected_angle(session, booking.id, "pickup") == "back"

        # Upload Photo 2 (back)
        res2 = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
        assert res2["type"] == "inspection_step"
        assert "Photo 2 of 5 (back of the vehicle) received!" in res2["text"]
        assert "Photo 3 of 5: left side of the vehicle" in res2["text"]

        # Upload Photo 3 (left)
        res3 = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
        assert res3["type"] == "inspection_step"
        assert "Photo 3 of 5 (left side of the vehicle) received!" in res3["text"]
        assert "Photo 4 of 5: right side of the vehicle" in res3["text"]

        # Upload Photo 4 (right)
        res4 = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
        assert res4["type"] == "inspection_step"
        assert "Photo 4 of 5 (right side of the vehicle) received!" in res4["text"]
        assert "Photo 5 of 5: close-up of dashboard / odometer" in res4["text"]

        # Upload Photo 5 (closeup) -> Completes pickup!
        res5 = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
        assert res5["type"] == "inspection_completed"
        assert res5["status"] == "picked_up"
        assert "Pickup inspection complete!" in res5["text"]

        # Verify DB status moved to 'picked_up'
        session.refresh(booking)
        assert booking.status == "picked_up"

        # Now active inspection target is 'return'
        target_return = get_active_inspection_target(session, channel, chat_id)
        assert target_return is not None
        assert target_return[1] == "return"
        assert get_next_expected_angle(session, booking.id, "return") == "front"

        # Mock compare_inspection for return finalization
        mock_compare_result = {
            "overall_new_damage": False,
            "overall_confidence": 0.95,
            "angles": [
                {"angle": "front", "new_damage": False, "photo_quality_ok": True},
                {"angle": "back", "new_damage": False, "photo_quality_ok": True},
                {"angle": "left", "new_damage": False, "photo_quality_ok": True},
                {"angle": "right", "new_damage": False, "photo_quality_ok": True},
                {"angle": "closeup", "new_damage": False, "photo_quality_ok": True},
            ],
            "raw": [],
        }

        with patch("app.services.conversation.compare_inspection", return_value=mock_compare_result) as mock_cmp:
            # Upload return photos 1 through 4
            for i in range(4):
                ret_res = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
                assert ret_res["type"] == "inspection_step"

            # Upload return photo 5 -> triggers comparison and moves to under_review
            ret_res_5 = asyncio.run(handle_incoming(channel=channel, chat_id=chat_id, photo=sharp_photo, db=session))
            assert ret_res_5["type"] == "inspection_completed"
            assert ret_res_5["status"] == "under_review"
            assert "Return inspection complete!" in ret_res_5["text"]
            assert mock_cmp.called

            # Verify DB status moved to 'under_review' and DamageReport was stored
            session.refresh(booking)
            assert booking.status == "under_review"

            report = session.query(DamageReport).filter(DamageReport.booking_id == booking.id).first()
            assert report is not None
            assert report.owner_decision == "pending"
            assert report.confidence == 0.95


# --- 5. Owner Notifications Test ---

def test_owner_notifications_reads_strictly_from_db_never_env(conversation_db):
    session, _, _ = conversation_db
    adapter = InMemoryChannelAdapter()

    # Ensure no owner telegram chat is linked yet
    owner = Owner(email="owner2@rentsaathi.com", password_hash="dummy_hash", telegram_chat_id=None)
    session.add(owner)
    session.commit()

    # Even if environment variable TELEGRAM_OWNER_CHAT_ID is present, notification must NOT deliver to it
    with patch.dict(os.environ, {"TELEGRAM_OWNER_CHAT_ID": "12345_sneaky_env"}):
        notif = notify_owner(
            db=session,
            kind="escalation",
            payload={"reason": "Customer discount inquiry"},
            adapter=adapter,
        )
        assert notif.delivered is False
        assert len(adapter.sent_texts) == 0

    # Now link owner telegram_chat_id in the database
    owner.telegram_chat_id = "linked_tg_chat_888"
    session.commit()

    notif2 = notify_owner(
        db=session,
        kind="escalation",
        payload={"reason": "Customer discount inquiry", "channel": "telegram", "chat_id": "cust1"},
        adapter=adapter,
    )
    assert notif2.delivered is True
    assert len(adapter.sent_texts) == 1
    assert adapter.sent_texts[0]["chat_id"] == "linked_tg_chat_888"
    assert "Customer Escalation" in adapter.sent_texts[0]["text"]
