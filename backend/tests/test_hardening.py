"""Hardening tests covering all failure paths, concurrency, logging, and health checks."""
import asyncio
import datetime
import io
import json
import logging
import os
import shutil
import tempfile
import threading
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.loop import LLMTurnResponse, run_turn
from app.channels.base import InMemoryChannelAdapter
from app.config import settings
from app.db import Base, _configure_sqlite_pragma, get_db, init_db
from app.logging_config import BookingContextFilter, booking_log_context, configure_logging
from app.main import app
from app.models import (
    Booking,
    DamageReport,
    Inspection,
    InspectionPhoto,
    Owner,
    OwnerNotification,
    Vehicle,
)
from app.routers.settings import get_or_create_settings
from app.services.auth import create_access_token, hash_password
from app.services.bookings import move
from app.services.conversation import handle_incoming
from app.services.payments import process_razorpay_webhook
from app.vision.judge import judge_pair


def _make_sharp_jpg_bytes() -> bytes:
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    for i in range(0, 400, 40):
        cv2.line(img, (i, 0), (i, 400), (255, 255, 255), 3)
    for j in range(0, 400, 40):
        cv2.line(img, (0, j), (400, j), (255, 255, 255), 3)
    _, buf = cv2.imencode(".jpg", img)
    return bytes(buf)


def _make_blurry_jpg_bytes() -> bytes:
    img = np.full((400, 400, 3), 120, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return bytes(buf)


@pytest.fixture
def hardened_env():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    owner = Owner(
        email="owner@rentsaathi.com",
        password_hash=hash_password("pass12345"),
        telegram_chat_id="owner_tg_999",
    )
    session.add(owner)
    vehicle = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)
    get_or_create_settings(session)
    session.commit()

    client = TestClient(app)
    temp_dir = tempfile.mkdtemp()

    yield session, client, owner, vehicle, temp_dir

    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(bind=test_engine)
    shutil.rmtree(temp_dir, ignore_errors=True)


# --- 1. Blurry or missing photos ---

def test_blurry_and_missing_photos_handled(hardened_env):
    session, client, _, vehicle, temp_dir = hardened_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Riya",
        customer_channel="telegram",
        customer_chat_id="chat_riya",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="confirmed",
        report_token="tok_riya_1",
    )
    session.add(booking)
    session.commit()

    # Blurry photo rejected cleanly in chat without advancing angle
    res = asyncio.run(
        handle_incoming("telegram", "chat_riya", photo=_make_blurry_jpg_bytes(), db=session)
    )
    assert res["type"] == "photo_rejected"
    assert "blurry" in res["text"].lower() or "focus" in res["text"].lower()

    # Missing photo file on disk during /compare endpoint returns 400 clearly
    pickup = Inspection(booking_id=booking.id, kind="pickup")
    ret = Inspection(booking_id=booking.id, kind="return")
    session.add_all([pickup, ret])
    session.commit()
    for a in ["front", "back", "left", "right", "closeup"]:
        session.add(InspectionPhoto(inspection_id=pickup.id, angle=a, file_path=os.path.join(temp_dir, f"missing_p_{a}.jpg")))
        session.add(InspectionPhoto(inspection_id=ret.id, angle=a, file_path=os.path.join(temp_dir, f"missing_r_{a}.jpg")))
    session.commit()

    with patch.object(settings, "bot_api_key", "test_bot_key"):
        cmp_res = client.post(
            f"/bookings/{booking.id}/compare",
            headers={"X-Bot-Key": "test_bot_key"},
        )
        assert cmp_res.status_code == 400
        assert "missing on disk" in cmp_res.json()["detail"].lower()

    # judge_pair directly on missing path returns photo_quality_ok=False without raising FileNotFoundError
    with patch.object(settings, "llm_api_key", "mock-key"):
        jres = judge_pair(os.path.join(temp_dir, "nope1.jpg"), os.path.join(temp_dir, "nope2.jpg"), "front")
        assert jres["photo_quality_ok"] is False
        assert "missing" in jres["description"].lower()


# --- 2. Duplicate angle upload & return retake flow ---

def test_duplicate_angle_and_return_retake_flow(hardened_env):
    session, _, _, vehicle, temp_dir = hardened_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Kabir",
        customer_channel="telegram",
        customer_chat_id="chat_kabir",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="picked_up",
        report_token="tok_kabir_1",
    )
    session.add(booking)
    session.commit()

    # Create pickup photos on disk so return comparison can pair them
    pickup = Inspection(booking_id=booking.id, kind="pickup")
    session.add(pickup)
    session.commit()
    sharp = _make_sharp_jpg_bytes()
    pickup_dir = os.path.join(temp_dir, str(booking.id), "pickup")
    os.makedirs(pickup_dir, exist_ok=True)
    for a in ["front", "back", "left", "right", "closeup"]:
        p = os.path.join(pickup_dir, f"{a}.jpg")
        with open(p, "wb") as f:
            f.write(sharp)
        session.add(InspectionPhoto(inspection_id=pickup.id, angle=a, file_path=p))
    session.commit()

    retake_payload = {
        "overall_new_damage": False,
        "overall_confidence": 0.8,
        "angles": [
            {"angle": "front", "new_damage": False, "photo_quality_ok": True},
            {"angle": "back", "new_damage": False, "photo_quality_ok": False},
            {"angle": "left", "new_damage": False, "photo_quality_ok": True},
            {"angle": "right", "new_damage": False, "photo_quality_ok": True},
            {"angle": "closeup", "new_damage": False, "photo_quality_ok": True},
        ],
        "raw": [],
    }
    clean_payload = {
        "overall_new_damage": False,
        "overall_confidence": 0.95,
        "angles": [
            {"angle": a, "new_damage": False, "photo_quality_ok": True}
            for a in ["front", "back", "left", "right", "closeup"]
        ],
        "raw": [],
    }

    with patch("app.services.conversation.UPLOAD_ROOT", temp_dir):
        with patch("app.services.conversation.compare_inspection", return_value=retake_payload):
            for _ in range(4):
                r = asyncio.run(handle_incoming("telegram", "chat_kabir", photo=sharp, db=session))
                assert r["type"] == "inspection_step"
            r5 = asyncio.run(handle_incoming("telegram", "chat_kabir", photo=sharp, db=session))
            assert r5["type"] == "retake_required"
            assert r5["retake_angles"] == ["back"]
            session.refresh(booking)
            # Booking stays picked_up until retake passes so customer can re-upload in chat
            assert booking.status == "picked_up"

        # Now customer sends retake photo for 'back' and passes
        with patch("app.services.conversation.compare_inspection", return_value=clean_payload):
            r_retake = asyncio.run(handle_incoming("telegram", "chat_kabir", photo=sharp, db=session))
            assert r_retake["type"] == "inspection_completed"
            assert r_retake["status"] == "under_review"
            session.refresh(booking)
            assert booking.status == "under_review"


# --- 3. Customer messaging mid-inspection ---

def test_customer_messaging_mid_inspection(hardened_env):
    session, _, _, vehicle, temp_dir = hardened_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Neha",
        customer_channel="telegram",
        customer_chat_id="chat_neha",
        start_date=today,
        end_date=today + datetime.timedelta(days=1),
        total_amount=500.0,
        advance_amount=100.0,
        status="confirmed",
        report_token="tok_neha_1",
    )
    session.add(booking)
    session.commit()

    sharp = _make_sharp_jpg_bytes()
    with patch("app.services.conversation.UPLOAD_ROOT", temp_dir):
        # Send 2 of 5 pickup photos (front, back)
        asyncio.run(handle_incoming("telegram", "chat_neha", photo=sharp, db=session))
        asyncio.run(handle_incoming("telegram", "chat_neha", photo=sharp, db=session))

        # Customer sends casual text mid-inspection
        res_text = asyncio.run(handle_incoming("telegram", "chat_neha", text="wait which photo next?", db=session))
        assert res_text["type"] == "mid_inspection_reminder"
        assert "2 of 5" in res_text["text"]
        assert "left side of the vehicle" in res_text["text"]

        # Customer reports an issue mid-inspection -> escalates AND reminds next photo
        res_issue = asyncio.run(handle_incoming("telegram", "chat_neha", text="there is a scratch problem here", db=session))
        assert res_issue["type"] == "mid_inspection_escalated"
        assert "notified the shop owner" in res_issue["text"].lower()
        notif = session.query(OwnerNotification).filter(OwnerNotification.kind == "escalation").first()
        assert notif is not None


# --- 4. Duplicate webhook & null nested payload fields ---

def test_webhook_null_nested_payload_and_duplicate(hardened_env):
    session, _, _, vehicle, _ = hardened_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Arjun",
        customer_channel="telegram",
        customer_chat_id="chat_arjun",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="quoted",
        report_token="tok_arjun_1",
    )
    session.add(booking)
    session.commit()

    # Malformed null inner payload does not crash
    bad_res = process_razorpay_webhook(session, {"payload": None})
    assert bad_res["status"] == "ignored"

    valid_payload = {"payload": {"payment_link": {"entity": {"notes": {"booking_id": str(booking.id)}}}}}
    res1 = process_razorpay_webhook(session, valid_payload)
    assert res1["status"] == "confirmed"
    res2 = process_razorpay_webhook(session, valid_payload)
    assert res2["status"] == "already_processed"


# --- 5. Expired or wrong report token ---

def test_expired_and_wrong_report_tokens(hardened_env):
    session, client, _, vehicle, _ = hardened_env
    expired_time = datetime.datetime.utcnow() - datetime.timedelta(days=35)
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Old Customer",
        customer_channel="telegram",
        customer_chat_id="chat_old",
        start_date=datetime.date(2026, 10, 1),
        end_date=datetime.date(2026, 10, 3),
        total_amount=1000.0,
        advance_amount=200.0,
        status="closed",
        report_token="expired_token_1234567890",
        created_at=expired_time,
    )
    session.add(booking)
    session.commit()

    # Wrong token -> 404
    r_wrong = client.get("/public/report/non_existent_token")
    assert r_wrong.status_code == 404

    # Expired token on public report -> 410 Gone
    r_exp = client.get("/public/report/expired_token_1234567890")
    assert r_exp.status_code == 410
    assert "expired" in r_exp.json()["detail"].lower()

    # Expired token on invoice -> 401
    r_inv = client.get(f"/bookings/{booking.id}/invoice?token=expired_token_1234567890")
    assert r_inv.status_code == 401


# --- 6. SQLite concurrency from bot plus API ---

def test_sqlite_wal_concurrency_bot_and_api():
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "concurrent_test.db")
    try:
        conc_engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False, "timeout": 30},
        )
        init_db(engine_override=conc_engine)

        # Verify WAL pragma active
        with conc_engine.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode;")).scalar()
            assert str(mode).lower() == "wal"

        ConcSession = sessionmaker(autocommit=False, autoflush=False, bind=conc_engine)
        errors = []

        def worker(worker_name: str):
            try:
                for i in range(15):
                    s = ConcSession()
                    try:
                        v = Vehicle(name=f"{worker_name}_scooter_{i}", type="scooter", price_per_day=500.0, active=True)
                        s.add(v)
                        s.commit()
                    finally:
                        s.close()
            except Exception as e:
                errors.append(e)

        t_bot = threading.Thread(target=worker, args=("bot",))
        t_api = threading.Thread(target=worker, args=("api",))
        t_bot.start()
        t_api.start()
        t_bot.join()
        t_api.join()

        assert not errors, f"Concurrency errors occurred: {errors}"
        check_s = ConcSession()
        assert check_s.query(Vehicle).count() == 30
        check_s.close()
        conc_engine.dispose()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# --- 7. LLM provider errors or timeouts ---

def test_llm_provider_error_notifies_owner_and_friendly_retry(hardened_env):
    session, _, _, _, _ = hardened_env
    adapter = InMemoryChannelAdapter()

    # Simulate LLM timeout/exception inside _call_gemini / _call_llm_turn
    with patch("app.agent.loop._call_llm_turn", return_value=LLMTurnResponse(text=None, is_error=True, error_detail="ReadTimeout")):
        reply = run_turn(
            channel="telegram",
            chat_id="cust_timeout_1",
            user_text="hi scooter chahiye",
            db=session,
            adapter=adapter,
        )

    # Customer gets a friendly retry message with NO raw stack trace
    assert "trouble connecting" in reply.lower()
    assert "readtimeout" not in reply.lower()
    assert "shop owner has also been notified" in reply.lower()

    # Owner notification created and delivered to owner_tg_999
    notif = session.query(OwnerNotification).filter(OwnerNotification.kind == "llm_error").first()
    assert notif is not None
    assert notif.delivered is True
    assert len(adapter.sent_texts) == 1
    assert adapter.sent_texts[0]["chat_id"] == "owner_tg_999"


def test_vision_llm_timeout_during_return_notifies_owner(hardened_env):
    session, _, _, vehicle, temp_dir = hardened_env
    adapter = InMemoryChannelAdapter()
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Mira",
        customer_channel="telegram",
        customer_chat_id="chat_mira",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="picked_up",
        report_token="tok_mira_1",
    )
    session.add(booking)
    session.commit()

    pickup = Inspection(booking_id=booking.id, kind="pickup")
    session.add(pickup)
    session.commit()
    sharp = _make_sharp_jpg_bytes()
    pickup_dir = os.path.join(temp_dir, str(booking.id), "pickup")
    os.makedirs(pickup_dir, exist_ok=True)
    for a in ["front", "back", "left", "right", "closeup"]:
        p = os.path.join(pickup_dir, f"{a}.jpg")
        with open(p, "wb") as f:
            f.write(sharp)
        session.add(InspectionPhoto(inspection_id=pickup.id, angle=a, file_path=p))
    session.commit()

    timeout_res = {
        "overall_new_damage": False,
        "overall_confidence": 0.0,
        "angles": [
            {"angle": "front", "new_damage": False, "photo_quality_ok": False, "llm_error": True},
        ],
        "raw": [],
    }
    with patch("app.services.conversation.UPLOAD_ROOT", temp_dir), \
         patch("app.services.conversation.compare_inspection", return_value=timeout_res):
        for _ in range(4):
            asyncio.run(handle_incoming("telegram", "chat_mira", photo=sharp, adapter=adapter, db=session))
        r5 = asyncio.run(handle_incoming("telegram", "chat_mira", photo=sharp, adapter=adapter, db=session))

    assert r5["type"] == "llm_error"
    assert "temporarily busy" in r5["text"].lower()
    notif = session.query(OwnerNotification).filter(OwnerNotification.kind == "llm_error").first()
    assert notif is not None


# --- 8. Structured logging with booking_id on every line ---

def test_structured_logging_includes_booking_id():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    configure_logging()
    test_logger = logging.getLogger("test_structured_booking")
    test_logger.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(levelname)s | booking_id=%(booking_id)s | %(message)s"))
    handler.addFilter(BookingContextFilter())
    test_logger.addHandler(handler)

    try:
        test_logger.info("outside booking")
        with booking_log_context(777):
            test_logger.info("inside booking flow")
        test_logger.info("after booking context")
    finally:
        test_logger.removeHandler(handler)

    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 3
    assert "booking_id=- | outside booking" in lines[0]
    assert "booking_id=777 | inside booking flow" in lines[1]
    assert "booking_id=- | after booking context" in lines[2]


# --- 9. /health verification ---

def test_health_verifies_uploads_and_integrations(hardened_env):
    _, client, _, _, _ = hardened_env

    with patch.object(settings, "razorpay_key_id", "rzp_test_demo123"), \
         patch.object(settings, "llm_api_key", "fake_llm_key"), \
         patch.object(settings, "telegram_bot_token", ""):
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["uploads"]["ok"] is True
        assert data["integrations"]["razorpay"] == "test"
        assert data["integrations"]["llm"] == "live"
        assert data["integrations"]["telegram"] == "not_configured"
        assert data["integrations"]["whatsapp"] == "not_configured"

    # Simulated uploads failure -> degraded
    with patch("os.makedirs", side_effect=PermissionError("Read-only filesystem")):
        res_deg = client.get("/health")
        assert res_deg.status_code == 200
        deg_data = res_deg.json()
        assert deg_data["status"] == "degraded"
        assert deg_data["uploads"]["ok"] is False
        assert "Read-only" in deg_data["uploads"]["error"]
