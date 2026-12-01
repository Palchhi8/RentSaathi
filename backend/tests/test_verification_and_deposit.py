"""Tests for customer verification, Gemini extraction flags, block enforcement, retention purge, and deposits."""
import asyncio
import datetime
import hashlib
import hmac
import io
import json
import os
import shutil
import tempfile
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.agent.tools import tool_create_booking, tool_create_payment_link
from app.channels.base import InMemoryChannelAdapter
from app.config import settings
from app.db import Base, get_db, init_db
from app.main import app
from app.models import Booking, CustomerProfile, DamageReport, Owner, Vehicle, VerificationDoc
from app.routers.settings import get_or_create_settings
from app.services.auth import create_access_token, hash_password
from app.services.bookings import IllegalStatusTransitionError, move
from app.services.conversation import handle_incoming
from app.services.invoice import calculate_invoice_totals, generate_invoice_pdf
from app.services.payments import create_razorpay_payment_link, process_razorpay_webhook
from app.services.reports import apply_owner_decision
from app.services.verification import (
    evaluate_and_record_licence,
    get_or_create_customer_profile,
    purge_expired_verification_docs,
    save_private_verification_file,
)


def _make_sharp_jpeg_bytes() -> bytes:
    """Create a valid textured JPEG image that passes OpenCV sharpness/dimension checks."""
    img = Image.new("RGB", (320, 240), color=(240, 240, 240))
    pixels = img.load()
    for x in range(0, 320, 8):
        for y in range(240):
            pixels[x, y] = (20, 30, 40)
    for y in range(0, 240, 8):
        for x in range(320):
            pixels[x, y] = (200, 50, 50)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def ver_env(monkeypatch):
    temp_base = tempfile.mkdtemp()
    priv_dir = os.path.join(temp_base, "private_verification")
    up_dir = os.path.join(temp_base, "uploads")
    os.makedirs(priv_dir, exist_ok=True)
    os.makedirs(up_dir, exist_ok=True)

    monkeypatch.setattr("app.services.verification.PRIVATE_VERIFICATION_ROOT", priv_dir)
    monkeypatch.setattr("app.routers.customers.PRIVATE_VERIFICATION_ROOT", priv_dir)
    monkeypatch.setattr("app.services.invoice.UPLOAD_ROOT", up_dir)
    monkeypatch.setattr("app.routers.inspections.UPLOAD_ROOT", up_dir)
    monkeypatch.setattr("app.services.conversation.UPLOAD_ROOT", up_dir)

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

    owner = Owner(email="owner@rentsaathi.com", password_hash=hash_password("pw123456"))
    session.add(owner)
    vehicle = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)
    shop_settings = get_or_create_settings(session)
    shop_settings.verification_required = True
    shop_settings.deposit_amount = 2000.0
    shop_settings.id_retention_days = 15
    shop_settings.rental_terms_text = "Wear helmets at all times. Return with same fuel level."
    session.commit()

    token = create_access_token(owner)
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    yield session, client, headers, owner, vehicle, priv_dir

    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(bind=test_engine)
    shutil.rmtree(temp_base, ignore_errors=True)


def test_settings_verification_fields_persisted(ver_env):
    session, client, headers, _, _, _ = ver_env
    res = client.get("/settings", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["verification_required"] is True
    assert data["deposit_amount"] == 2000.0
    assert data["id_retention_days"] == 15
    assert "Wear helmets" in data["rental_terms_text"]

    upd = client.put(
        "/settings",
        headers=headers,
        json={
            "shop_name": "Goa Rides Pro",
            "advance_percent": 25.0,
            "currency": "INR",
            "rate_limit_per_minute": 12,
            "daily_llm_call_cap": 600,
            "verification_required": False,
            "deposit_amount": 1500.0,
            "id_retention_days": 7,
            "rental_terms_text": "Updated terms.",
        },
    )
    assert upd.status_code == 200
    assert upd.json()["deposit_amount"] == 1500.0
    assert upd.json()["id_retention_days"] == 7
    assert upd.json()["rental_terms_text"] == "Updated terms."


def test_gemini_extraction_flags_all_cases_never_auto_reject(ver_env):
    session, _, _, _, _, _ = ver_env
    jpg = _make_sharp_jpeg_bytes()

    # 1. Unreadable photo / missing licence number
    p1 = get_or_create_customer_profile(session, "telegram", "u_unread", full_name="Rohan Das")
    f1 = save_private_verification_file(p1.id, "licence", jpg)
    with patch(
        "app.services.verification._call_licence_vision",
        return_value=json.dumps({
            "readable": False,
            "photo_quality_ok": False,
            "full_name": None,
            "licence_number": None,
            "expiry_date": None,
            "vehicle_class": None,
            "notes": "Glare across ID",
        }),
    ):
        _, _, flags1 = evaluate_and_record_licence(session, p1, f1, expected_name="Rohan Das")
    assert "unreadable" in flags1
    assert p1.status == "flagged"

    # 2. Expired + name mismatch (still flagged, never blocked/auto-rejected)
    p2 = get_or_create_customer_profile(session, "telegram", "u_exp", full_name="Aarav Mehta")
    f2 = save_private_verification_file(p2.id, "licence", jpg)
    with patch(
        "app.services.verification._call_licence_vision",
        return_value=json.dumps({
            "readable": True,
            "photo_quality_ok": True,
            "full_name": "Vikram Singh",
            "licence_number": "GA01-2020-001122",
            "expiry_date": "2024-01-15",
            "vehicle_class": "MCWG",
            "notes": "Clear image",
        }),
    ):
        _, _, flags2 = evaluate_and_record_licence(
            session, p2, f2, expected_name="Aarav Mehta", today=datetime.date(2026, 12, 1)
        )
    assert "expired" in flags2
    assert "name_mismatch" in flags2
    assert p2.status == "flagged"

    # 3. Duplicate licence hash across a different profile
    p3 = get_or_create_customer_profile(session, "telegram", "u_dup", full_name="Vikram Singh")
    f3 = save_private_verification_file(p3.id, "licence", jpg)
    with patch(
        "app.services.verification._call_licence_vision",
        return_value=json.dumps({
            "readable": True,
            "photo_quality_ok": True,
            "full_name": "Vikram Singh",
            "licence_number": "ga01 2020 001122",
            "expiry_date": "2030-05-01",
            "vehicle_class": "MCWG",
            "notes": "Clear",
        }),
    ):
        _, _, flags3 = evaluate_and_record_licence(
            session, p3, f3, expected_name="Vikram Singh", today=datetime.date(2026, 12, 1)
        )
    assert "duplicate_licence_hash" in flags3
    assert p3.status == "flagged"

    # 4. Same licence hash matching a blocked profile -> blocked_profile + duplicate_licence_hash
    p2.status = "blocked"
    session.commit()
    p4 = get_or_create_customer_profile(session, "telegram", "u_blk", full_name="Another Alias")
    f4 = save_private_verification_file(p4.id, "licence", jpg)
    with patch(
        "app.services.verification._call_licence_vision",
        return_value=json.dumps({
            "readable": True,
            "photo_quality_ok": True,
            "full_name": "Another Alias",
            "licence_number": "GA01-2020-001122",
            "expiry_date": "2031-01-01",
            "vehicle_class": "MCWG",
            "notes": "",
        }),
    ):
        _, _, flags4 = evaluate_and_record_licence(
            session, p4, f4, expected_name="Another Alias", today=datetime.date(2026, 12, 1)
        )
    assert "duplicate_licence_hash" in flags4
    assert "blocked_profile" in flags4
    assert p4.status == "flagged"


def test_bot_verification_flow_and_private_doc_security(ver_env):
    session, client, headers, _, vehicle, priv_dir = ver_env
    adapter = InMemoryChannelAdapter()
    chat_id = "tg_cust_flow_1"
    jpg = _make_sharp_jpeg_bytes()

    # Step 1: Create quoted booking -> verification required blocks payment link & confirm
    res_book = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Meera Nair",
        start_date="2026-12-10",
        end_date="2026-12-12",
        channel="telegram",
        chat_id=chat_id,
    )
    assert res_book["verification_required"] is True
    assert res_book["deposit_amount"] == 2000.0
    booking_id = res_book["booking_id"]
    booking = session.query(Booking).filter(Booking.id == booking_id).one()

    # Payment link gated until verification completed
    pay_gate = tool_create_payment_link(session, booking_id)
    assert pay_gate["status"] == "verification_required"
    assert pay_gate["next_step"] == "awaiting_phone"

    # move(..., "confirmed") also enforces verification when required
    move(booking, "advance_paid", db=session)
    with pytest.raises(IllegalStatusTransitionError):
        move(booking, "confirmed", db=session)
    booking.status = "quoted"
    session.commit()

    # Step 2: Customer shares phone via Telegram contact button
    r_phone = asyncio.run(
        handle_incoming("telegram", chat_id, contact_phone="+919876543210", contact_name="Meera Nair", adapter=adapter, db=session)
    )
    assert r_phone["step"] == "awaiting_licence"

    # Step 3: Customer sends driving licence photo -> Gemini mocked cleanly
    with patch(
        "app.services.verification._call_licence_vision",
        return_value=json.dumps({
            "readable": True,
            "photo_quality_ok": True,
            "full_name": "Meera Nair",
            "licence_number": "GA07-2022-998877",
            "expiry_date": "2032-08-20",
            "vehicle_class": "MCWG",
            "notes": "Clean DL",
        }),
    ):
        r_lic = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
    assert r_lic["step"] == "awaiting_selfie"

    # Step 4: Customer sends selfie holding licence -> shows terms + Accept buttons
    r_selfie = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
    assert r_selfie["step"] == "awaiting_terms"
    assert "Wear helmets" in r_selfie["text"]
    assert any(b["buttons"][0][1] == "terms:accept" for b in adapter.sent_buttons)

    # Step 5: Customer clicks Accept -> timestamp saved, confirmation unlocked
    r_terms = asyncio.run(handle_incoming("telegram", chat_id, text="/terms_accept", adapter=adapter, db=session))
    assert r_terms["type"] == "verification_completed"

    profile = session.query(CustomerProfile).filter_by(channel="telegram", chat_id=chat_id).one()
    assert profile.terms_accepted_at is not None
    assert profile.status == "needs_review"

    # Verify private docs stored ONLY under priv_dir and NEVER exposed via report token or /files
    docs = session.query(VerificationDoc).filter_by(profile_id=profile.id).all()
    assert len(docs) == 2
    for d in docs:
        assert d.file_path.startswith(os.path.abspath(priv_dir))
        assert client.get(f"/files/{os.path.basename(d.file_path)}?token={booking.report_token}").status_code in (401, 403, 404)
        assert client.get(f"/customers/docs/{d.id}/file?token={booking.report_token}").status_code == 401
        assert client.get(f"/customers/docs/{d.id}/file", headers=headers).status_code == 200

    # Confirmation now succeeds
    move(booking, "advance_paid", db=session)
    move(booking, "confirmed", db=session)
    assert booking.status == "confirmed"


def test_blocked_customer_cannot_create_bookings(ver_env):
    session, client, headers, _, vehicle, _ = ver_env
    chat_id = "tg_blocked_99"
    profile = get_or_create_customer_profile(session, "telegram", chat_id, full_name="Bad Actor")

    # Owner blocks customer via dashboard endpoint
    res = client.post(
        f"/customers/{profile.id}/status",
        headers=headers,
        json={"action": "block", "notes": "Repeated damage non-payment"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "blocked"
    session.expire_all()

    # Tool-level booking creation refuses blocked customer
    tool_res = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Bad Actor",
        start_date="2026-12-15",
        end_date="2026-12-17",
        channel="telegram",
        chat_id=chat_id,
    )
    assert "blocked" in tool_res["error"].lower()
    assert session.query(Booking).count() == 0

    # API-level booking creation also refuses blocked customer
    api_res = client.post(
        "/bookings",
        json={
            "vehicle_id": vehicle.id,
            "customer_name": "Bad Actor",
            "customer_channel": "telegram",
            "customer_chat_id": chat_id,
            "start_date": "2026-12-15",
            "end_date": "2026-12-17",
        },
    )
    assert api_res.status_code == 403
    assert session.query(Booking).count() == 0


def test_retention_job_deletes_old_files_and_marks_records(ver_env):
    session, client, headers, _, _, _ = ver_env
    jpg = _make_sharp_jpeg_bytes()
    profile = get_or_create_customer_profile(session, "telegram", "tg_ret_1", full_name="Retention Test")

    now = datetime.datetime(2026, 12, 20, 12, 0, 0)
    old_path = save_private_verification_file(profile.id, "licence", jpg)
    recent_path = save_private_verification_file(profile.id, "selfie", jpg)

    old_doc = VerificationDoc(
        profile_id=profile.id,
        kind="licence",
        file_path=old_path,
        extracted_json="{}",
        created_at=now - datetime.timedelta(days=20),  # older than 15-day retention
    )
    recent_doc = VerificationDoc(
        profile_id=profile.id,
        kind="selfie",
        file_path=recent_path,
        extracted_json="{}",
        created_at=now - datetime.timedelta(days=3),   # within 15-day retention
    )
    session.add_all([old_doc, recent_doc])
    session.commit()

    deleted = purge_expired_verification_docs(session, now=now)
    assert deleted == 1

    session.refresh(old_doc)
    session.refresh(recent_doc)
    assert not os.path.exists(old_path)
    assert old_doc.file_path is None
    assert old_doc.retention_deleted_at == now
    assert os.path.exists(recent_path)
    assert recent_doc.retention_deleted_at is None

    # Owner endpoint returns 410 Gone for retained/deleted file and 200 for active file
    assert client.get(f"/customers/docs/{old_doc.id}/file", headers=headers).status_code == 410
    assert client.get(f"/customers/docs/{recent_doc.id}/file", headers=headers).status_code == 200


def test_deposit_payment_link_settlement_and_invoice_totals(ver_env, monkeypatch):
    session, client, headers, _, vehicle, _ = ver_env
    # Disable verification gate for isolated deposit/invoice test
    s = get_or_create_settings(session)
    s.verification_required = False
    s.deposit_amount = 2000.0
    session.commit()

    monkeypatch.setattr(settings, "razorpay_key_id", "rzp_test_abc123")
    monkeypatch.setattr(settings, "razorpay_key_secret", "sec_test_123")
    monkeypatch.setattr(settings, "razorpay_webhook_secret", "whsec_test_123")

    # Booking 1: 3 days @ 500 = 1500 total, 300 advance, 2000 deposit
    res_b1 = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Kabir",
        start_date="2026-12-01",
        end_date="2026-12-04",
        channel="telegram",
        chat_id="cust_dep_1",
    )
    b1_id = res_b1["booking_id"]
    assert res_b1["deposit_amount"] == 2000.0

    captured_rzp_payload = {}

    class FakeRzpClient:
        def __init__(self, auth):
            self.payment_link = self

        def create(self, data):
            captured_rzp_payload.update(data)
            return {"id": "plink_1", "short_url": "https://rzp.io/i/plink_1"}

    with patch("app.services.payments.razorpay.Client", side_effect=lambda auth: FakeRzpClient(auth)):
        pay = create_razorpay_payment_link(session, b1_id)

    # 300 advance + 2000 deposit = 2300 INR = 230000 paise
    assert captured_rzp_payload["amount"] == 230000
    assert captured_rzp_payload["notes"]["deposit_amount"] == "2000.00"
    assert "security deposit" in pay["message"].lower()
    assert pay["amount"] == 2300.0

    # Webhook marks deposit held
    wh = process_razorpay_webhook(
        session,
        {"payload": {"payment_link": {"entity": {"notes": {"booking_id": str(b1_id)}}}}},
    )
    assert wh["status"] == "confirmed"
    assert wh["deposit_held"] == 2000.0

    b1 = session.query(Booking).filter_by(id=b1_id).one()
    assert b1.deposit_held == 2000.0
    assert b1.deposit_resolution == "held"

    # Advance to under_review with damage report of 750 -> owner deducts from deposit
    b1.status = "under_review"
    rep1 = DamageReport(booking_id=b1.id, findings_json="[]", confidence=0.9, owner_decision="pending", damage_charge=0.0)
    session.add(rep1)
    session.commit()

    apply_owner_decision(session, rep1.id, decision="confirmed", damage_charge=750.0, deposit_action="deduct")
    session.refresh(b1)
    assert b1.status == "closed"
    assert b1.deposit_resolution == "deducted"
    assert b1.deposit_deducted == 750.0
    assert b1.deposit_refunded == 1250.0

    totals1 = calculate_invoice_totals(b1)
    # 1500 rental - 300 advance + 750 damage - 750 deducted from deposit = 1200 balance due
    assert totals1["total_due"] == 1200.0
    assert totals1["deposit_held"] == 2000.0
    assert totals1["deposit_refunded"] == 1250.0
    pdf1 = generate_invoice_pdf(b1, session)
    assert os.path.exists(pdf1) and os.path.getsize(pdf1) > 1000

    # Booking 2: owner refunds full deposit when closing
    res_b2 = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Ananya",
        start_date="2026-12-06",
        end_date="2026-12-09",
        channel="telegram",
        chat_id="cust_dep_2",
    )
    b2 = session.query(Booking).filter_by(id=res_b2["booking_id"]).one()
    b2.deposit_held = 2000.0
    b2.deposit_resolution = "held"
    b2.status = "under_review"
    rep2 = DamageReport(booking_id=b2.id, findings_json="[]", confidence=0.95, owner_decision="pending", damage_charge=0.0)
    session.add(rep2)
    session.commit()

    apply_owner_decision(session, rep2.id, decision="dismissed", damage_charge=0.0, deposit_action="refund")
    session.refresh(b2)
    assert b2.deposit_resolution == "refunded"
    assert b2.deposit_deducted == 0.0
    assert b2.deposit_refunded == 2000.0
    totals2 = calculate_invoice_totals(b2)
    assert totals2["total_due"] == 1200.0
    assert totals2["deposit_refunded"] == 2000.0
