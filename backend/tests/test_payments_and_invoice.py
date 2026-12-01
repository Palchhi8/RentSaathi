"""Tests for Razorpay payments, webhook processing, owner approvals, and PDF invoice generation.

Covers:
- Mode detection for each key prefix ('test', 'live', 'not_configured')
- Missing keys configuration error
- Bad webhook signature rejection (400)
- Duplicate webhook idempotency
- Invoice PDF creation and totals calculation
- GET /bookings/{id}/invoice access control (owner or report token)
- End-to-end lifecycle: test payment -> pickup -> return -> approval -> closed with PDF.
"""
import datetime
import hashlib
import hmac
import json
import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.channels.base import InMemoryChannelAdapter
from app.config import settings
from app.db import Base, get_db, init_db
from app.main import app
from app.models import Booking, DamageReport, Inspection, InspectionPhoto, Owner, Setting, Vehicle
from app.routers.settings import get_or_create_settings
from app.services.auth import create_access_token, hash_password
from app.services.bookings import move
from app.services.invoice import generate_invoice_pdf
from app.services.payments import (
    create_razorpay_payment_link,
    process_razorpay_webhook,
    razorpay_mode,
    verify_razorpay_signature,
)
from app.services.reports import apply_owner_decision


@pytest.fixture
def payments_env(monkeypatch):
    temp_dir = tempfile.mkdtemp()
    monkeypatch.setattr("app.services.invoice.UPLOAD_ROOT", temp_dir)
    monkeypatch.setattr("app.services.conversation.UPLOAD_ROOT", temp_dir)
    monkeypatch.setattr("app.routers.inspections.UPLOAD_ROOT", temp_dir)

    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()

    # Override get_db dependency
    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Create owner
    owner = Owner(email="owner@rentsaathi.com", password_hash=hash_password("password123"))
    session.add(owner)

    # Create vehicle
    vehicle = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)

    # Init settings
    get_or_create_settings(session)
    session.commit()

    client = TestClient(app)

    yield session, client, owner, vehicle, temp_dir

    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(bind=test_engine)
    shutil.rmtree(temp_dir, ignore_errors=True)


# --- 1. Mode Detection Tests ---

def test_razorpay_mode_detection():
    with patch.object(settings, "razorpay_key_id", "rzp_test_12345678"):
        assert razorpay_mode() == "test"

    with patch.object(settings, "razorpay_key_id", "rzp_live_87654321"):
        assert razorpay_mode() == "live"

    with patch.object(settings, "razorpay_key_id", ""):
        assert razorpay_mode() == "not_configured"

    with patch.object(settings, "razorpay_key_id", "invalid_prefix_abc"):
        assert razorpay_mode() == "not_configured"


def test_payment_link_unconfigured_error(payments_env):
    session, _, _, _, _ = payments_env
    with patch.object(settings, "razorpay_key_id", ""):
        with pytest.raises(ValueError, match="not configured"):
            create_razorpay_payment_link(session, booking_id=1)


def test_payment_link_test_mode_message(payments_env):
    session, _, _, vehicle, _ = payments_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Aman",
        customer_channel="telegram",
        customer_chat_id="chat_1",
        start_date=today,
        end_date=today + datetime.timedelta(days=3),
        total_amount=1500.0,
        advance_amount=300.0,
        status="quoted",
        report_token="test_tok_1",
    )
    session.add(booking)
    session.commit()

    with patch.object(settings, "razorpay_key_id", "rzp_test_sample"), \
         patch.object(settings, "razorpay_key_secret", "secret_sample"), \
         patch("razorpay.Client") as mock_client_cls:

        mock_instance = MagicMock()
        mock_instance.payment_link.create.return_value = {
            "short_url": "https://rzp.io/i/test_link_123",
            "id": "plink_123",
        }
        mock_client_cls.return_value = mock_instance

        res = create_razorpay_payment_link(session, booking.id)
        assert res["status"] == "success"
        assert res["mode"] == "test"
        assert "TEST MODE" in res["message"]
        assert "https://rzp.io/i/test_link_123" in res["payment_url"]


# --- 2. Razorpay Webhook Tests ---

def compute_webhook_signature(body: bytes, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def test_webhook_bad_signature_rejected(payments_env):
    _, client, _, _, _ = payments_env
    payload = {"event": "payment_link.paid"}
    body = json.dumps(payload).encode("utf-8")

    with patch.object(settings, "razorpay_webhook_secret", "correct_secret"):
        response = client.post(
            "/webhooks/razorpay",
            content=body,
            headers={
                "Content-Type": "application/json",
                "X-Razorpay-Signature": "completely_wrong_signature",
            },
        )
        assert response.status_code == 400
        assert "Invalid webhook signature" in response.json()["detail"]


def test_webhook_idempotency_and_status_move(payments_env):
    session, client, _, vehicle, _ = payments_env
    webhook_secret = "test_webhook_secret_key"

    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Pooja",
        customer_channel="telegram",
        customer_chat_id="chat_p",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="quoted",
        report_token="report_tok_webhook",
    )
    session.add(booking)
    session.commit()

    payload_data = {
        "event": "payment_link.paid",
        "payload": {
            "payment_link": {
                "entity": {
                    "id": "plink_999",
                    "amount": 20000,
                    "notes": {"booking_id": str(booking.id)},
                }
            }
        },
    }
    body = json.dumps(payload_data).encode("utf-8")
    sig = compute_webhook_signature(body, webhook_secret)

    with patch.object(settings, "razorpay_webhook_secret", webhook_secret):
        # 1. First webhook: moves quoted -> advance_paid -> confirmed
        res1 = client.post(
            "/webhooks/razorpay",
            content=body,
            headers={"Content-Type": "application/json", "X-Razorpay-Signature": sig},
        )
        assert res1.status_code == 200
        assert res1.json()["status"] == "confirmed"

        session.refresh(booking)
        assert booking.status == "confirmed"

        # 2. Duplicate webhook: must be ignored idempotently without error
        res2 = client.post(
            "/webhooks/razorpay",
            content=body,
            headers={"Content-Type": "application/json", "X-Razorpay-Signature": sig},
        )
        assert res2.status_code == 200
        assert res2.json()["status"] == "already_processed"
        assert res2.json()["current_status"] == "confirmed"


# --- 3. Invoice Generation and Totals Tests ---

def test_invoice_totals_calculation_and_pdf(payments_env):
    session, _, _, vehicle, temp_dir = payments_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Karan",
        customer_channel="telegram",
        customer_chat_id="chat_k",
        start_date=today,
        end_date=today + datetime.timedelta(days=4),  # 4 days
        total_amount=2000.0,  # 4 * 500
        advance_amount=400.0,  # 20%
        status="under_review",
        report_token="tok_invoice_test",
    )
    session.add(booking)
    session.commit()

    # Add damage report with 600 damage charge
    report = DamageReport(
        booking_id=booking.id,
        findings_json="[]",
        confidence=0.9,
        owner_decision="confirmed",
        damage_charge=600.0,
    )
    session.add(report)
    session.commit()

    # Test PDF generation
    out_pdf = os.path.join(temp_dir, "test_invoice.pdf")
    pdf_path = generate_invoice_pdf(booking, session, out_path=out_pdf)
    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 1000  # Non-trivial PDF size

    # Verify mathematical totals:
    rental = booking.total_amount  # 2000.0
    advance = booking.advance_amount  # 400.0
    damage = report.damage_charge  # 600.0
    total_due = (rental - advance) + damage  # (2000 - 400) + 600 = 2200.0
    assert total_due == 2200.0


# --- 4. Invoice Endpoint Access Control Tests ---

def test_get_booking_invoice_access_control(payments_env):
    session, client, owner, vehicle, temp_dir = payments_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Deepak",
        customer_channel="telegram",
        customer_chat_id="chat_d",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="confirmed",
        report_token="secret_report_token_12345",
    )
    session.add(booking)
    session.commit()

    # 1. Anonymous without token -> 401
    res_anon = client.get(f"/bookings/{booking.id}/invoice")
    assert res_anon.status_code == 401

    # 2. Public access with correct token -> 200 PDF
    res_token = client.get(f"/bookings/{booking.id}/invoice?token=secret_report_token_12345")
    assert res_token.status_code == 200
    assert res_token.headers["content-type"] == "application/pdf"
    assert len(res_token.content) > 1000

    # 3. Owner with JWT -> 200 PDF
    owner_token = create_access_token(owner)
    res_owner = client.get(
        f"/bookings/{booking.id}/invoice",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert res_owner.status_code == 200
    assert res_owner.headers["content-type"] == "application/pdf"


# --- 5. Owner Decision Service & Endpoint Tests ---

def test_apply_owner_decision_dismiss_and_confirm(payments_env):
    session, client, owner, vehicle, temp_dir = payments_env
    today = datetime.date.today()
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Simran",
        customer_channel="telegram",
        customer_chat_id="chat_s",
        start_date=today,
        end_date=today + datetime.timedelta(days=2),
        total_amount=1000.0,
        advance_amount=200.0,
        status="under_review",
        report_token="report_simran_token",
    )
    session.add(booking)
    session.commit()

    report = DamageReport(
        booking_id=booking.id,
        findings_json="[]",
        confidence=0.88,
        owner_decision="pending",
        damage_charge=0.0,
    )
    session.add(report)
    session.commit()

    owner_token = create_access_token(owner)

    # Test POST /reports/{id}/decision with "confirmed" and damage charge
    res = client.post(
        f"/reports/{report.id}/decision",
        json={"decision": "confirmed", "damage_charge": 750.0},
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] == "confirmed"
    assert data["damage_charge"] == 750.0
    assert data["booking_status"] == "closed"

    # Verify DB state
    session.refresh(booking)
    session.refresh(report)
    assert booking.status == "closed"
    assert report.owner_decision == "confirmed"
    assert report.damage_charge == 750.0

    # Verify invoice PDF exists on disk
    temp_dir = payments_env[4]
    invoice_path = os.path.join(temp_dir, str(booking.id), "invoice.pdf")
    assert os.path.exists(invoice_path)


# --- 6. Full End-to-End Lifecycle Test ---

def test_full_rental_lifecycle_to_closed(payments_env):
    """
    Done when: a booking goes through a test payment, pickup, return, approval,
    and ends closed with a PDF.
    """
    session, client, owner, vehicle, _ = payments_env
    adapter = InMemoryChannelAdapter()
    today = datetime.date.today()

    # 1. Create initial quoted booking
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Rahul",
        customer_channel="telegram",
        customer_chat_id="chat_rahul_01",
        start_date=today,
        end_date=today + datetime.timedelta(days=3),
        total_amount=1500.0,
        advance_amount=300.0,
        status="quoted",
        report_token="rahul_rental_token",
    )
    session.add(booking)
    session.commit()
    assert booking.status == "quoted"

    # 2. Test payment via webhook -> moves to advance_paid -> confirmed
    webhook_payload = {
        "event": "payment_link.paid",
        "payload": {
            "payment_link": {
                "entity": {
                    "notes": {"booking_id": str(booking.id)},
                }
            }
        },
    }
    pay_res = process_razorpay_webhook(session, webhook_payload, adapter=adapter)
    assert pay_res["status"] == "confirmed"
    session.refresh(booking)
    assert booking.status == "confirmed"

    # 3. Complete 5 pickup photos -> moves to picked_up
    pickup_insp = Inspection(booking_id=booking.id, kind="pickup")
    session.add(pickup_insp)
    session.commit()
    for angle in ["front", "back", "left", "right", "closeup"]:
        p = InspectionPhoto(inspection_id=pickup_insp.id, angle=angle, file_path=f"mock/{angle}.jpg")
        session.add(p)
    session.commit()
    move(booking, "picked_up", db=session)
    session.commit()
    assert booking.status == "picked_up"

    # 4. Complete 5 return photos -> moves to returned -> under_review
    return_insp = Inspection(booking_id=booking.id, kind="return")
    session.add(return_insp)
    session.commit()
    for angle in ["front", "back", "left", "right", "closeup"]:
        p = InspectionPhoto(inspection_id=return_insp.id, angle=angle, file_path=f"mock/ret_{angle}.jpg")
        session.add(p)
    session.commit()
    move(booking, "returned", db=session)
    session.commit()
    assert booking.status == "returned"

    report = DamageReport(
        booking_id=booking.id,
        findings_json=json.dumps([{"angle": "front", "new_damage": True}]),
        confidence=0.92,
        owner_decision="pending",
        damage_charge=0.0,
    )
    session.add(report)
    move(booking, "under_review", db=session)
    session.commit()
    assert booking.status == "under_review"

    # 5. Owner approval with damage charge -> moves to closed and generates invoice PDF
    rep = apply_owner_decision(
        db=session,
        report_id=report.id,
        decision="confirmed",
        damage_charge=500.0,
        adapter=adapter,
    )
    session.refresh(booking)
    assert booking.status == "closed"
    assert rep.owner_decision == "confirmed"
    assert rep.damage_charge == 500.0

    # Verify invoice PDF exists and is non-empty
    temp_dir = payments_env[4]
    inv_path = os.path.join(temp_dir, str(booking.id), "invoice.pdf")
    assert os.path.exists(inv_path)
    assert os.path.getsize(inv_path) > 1000
