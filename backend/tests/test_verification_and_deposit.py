"""Tests for strict KYC validation (front/back/selfie), flags, 3-failure escalation,
perceptual hash reuse detection, owner_approved confirmation gate, retention, and deposits.
"""
import asyncio
import datetime
import io
import json
import os
import shutil
import tempfile
from unittest.mock import patch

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
from app.models import Booking, CustomerProfile, DamageReport, Owner, OwnerNotification, Vehicle, VerificationDoc
from app.routers.settings import get_or_create_settings
from app.services.auth import create_access_token, hash_password
from app.services.bookings import IllegalStatusTransitionError, move
from app.services.conversation import handle_incoming
from app.services.invoice import calculate_invoice_totals, generate_invoice_pdf
from app.services.payments import create_razorpay_payment_link, process_razorpay_webhook
from app.services.reports import apply_owner_decision
from app.services.verification import (
    get_or_create_customer_profile,
    purge_expired_verification_docs,
    save_private_verification_file,
    validate_verification_upload,
)


def _make_jpeg_bytes(seed_color=(40, 120, 200), stripes=True) -> bytes:
    """Create distinct JPEG images with optional patterns for perceptual-hash testing."""
    img = Image.new("RGB", (320, 240), color=seed_color)
    if stripes:
        pixels = img.load()
        for x in range(0, 320, 12):
            for y in range(240):
                pixels[x, y] = (20, 30, 40)
        for y in range(0, 240, 16):
            for x in range(320):
                pixels[x, y] = (220, 60, 60)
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

    owner = Owner(
        email="owner@rentsaathi.com",
        password_hash=hash_password("pw123456"),
        telegram_chat_id="owner_tg_1",
    )
    session.add(owner)
    vehicle = Vehicle(name="Honda Activa 6G", type="scooter", price_per_day=500.0, active=True)
    session.add(vehicle)
    shop_settings = get_or_create_settings(session)
    shop_settings.verification_required = True
    shop_settings.deposit_amount = 2000.0
    shop_settings.id_retention_days = 15
    shop_settings.rental_terms_text = "Wear helmets at all times. Return with same fuel level."
    shop_settings.allowed_vehicle_classes = json.dumps(["MCWG", "MCWOG"])
    session.commit()

    token = create_access_token(owner)
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    yield session, client, headers, owner, vehicle, priv_dir

    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(bind=test_engine)
    shutil.rmtree(temp_base, ignore_errors=True)


def test_settings_verification_and_allowed_classes(ver_env):
    _, client, headers, _, _, _ = ver_env
    res = client.get("/settings", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["verification_required"] is True
    assert data["deposit_amount"] == 2000.0
    assert data["allowed_vehicle_classes"] == ["MCWG", "MCWOG"]

    upd = client.put(
        "/settings",
        headers=headers,
        json={
            "shop_name": "Goa Rides Pro",
            "advance_percent": 25.0,
            "currency": "INR",
            "rate_limit_per_minute": 12,
            "daily_llm_call_cap": 600,
            "verification_required": True,
            "deposit_amount": 1500.0,
            "id_retention_days": 7,
            "rental_terms_text": "Updated terms.",
            "allowed_vehicle_classes": ["MCWG", "LMV"],
        },
    )
    assert upd.status_code == 200
    assert upd.json()["allowed_vehicle_classes"] == ["MCWG", "LMV"]


def test_hard_rejections_random_wrong_side_expired_minor_and_selfie_checks(ver_env):
    session, _, _, _, _, _ = ver_env
    jpg = _make_jpeg_bytes()

    # 1. Random photo rejected
    p1 = get_or_create_customer_profile(session, "telegram", "u_rand", full_name="Meera Nair")
    f1 = save_private_verification_file(p1.id, "front", jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": False,
            "side": "unknown",
            "readable": False,
            "glare_or_blur": True,
            "full_card_in_frame": False,
            "name": None,
            "licence_number": None,
            "dob": None,
            "expiry": None,
            "issue_state": None,
            "vehicle_classes": [],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.9,
            "reason": "Photo shows a coffee cup",
        }),
    ):
        r_rand = validate_verification_upload(session, p1, "front", f1)
    assert r_rand["passed"] is False
    assert any(code == "not_a_licence" for code, _ in r_rand["failures"])

    # 2. Back submitted as front rejected
    f2 = save_private_verification_file(p1.id, "front", jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "back",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Meera Nair",
            "licence_number": "GA0720220001234",
            "dob": "1995-05-10",
            "expiry": "2035-05-10",
            "issue_state": "Goa",
            "vehicle_classes": ["MCWG"],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.95,
            "reason": "Back table visible",
        }),
    ):
        r_side = validate_verification_upload(session, p1, "front", f2)
    assert r_side["passed"] is False
    assert any(code == "wrong_side" for code, _ in r_side["failures"])

    # 3. Expired licence rejected
    p2 = get_or_create_customer_profile(session, "telegram", "u_exp", full_name="Aarav Mehta")
    f3 = save_private_verification_file(p2.id, "front", jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "front",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Aarav Mehta",
            "licence_number": "GA0120200001122",
            "dob": "1996-01-10",
            "expiry": "2022-01-10",
            "issue_state": "Goa",
            "vehicle_classes": ["MCWG"],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.95,
            "reason": "Clear",
        }),
    ):
        r_exp = validate_verification_upload(
            session, p2, "front", f3, today=datetime.date(2026, 12, 2)
        )
    assert r_exp["passed"] is False
    assert any(code == "expired" for code, _ in r_exp["failures"])

    # 4. Minor (< 18 years old) rejected
    p3 = get_or_create_customer_profile(session, "telegram", "u_minor", full_name="Kabir Roy")
    f4 = save_private_verification_file(p3.id, "front", jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "front",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Kabir Roy",
            "licence_number": "GA0120250004455",
            "dob": "2012-06-15",
            "expiry": "2035-06-15",
            "issue_state": "Goa",
            "vehicle_classes": ["MCWOG"],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.95,
            "reason": "Clear",
        }),
    ):
        r_minor = validate_verification_upload(
            session, p3, "front", f4, today=datetime.date(2026, 12, 2)
        )
    assert r_minor["passed"] is False
    assert any(code == "minor" for code, _ in r_minor["failures"])

    # 5 & 6. Selfie wrong code rejected & selfie licence number mismatch rejected
    p4 = get_or_create_customer_profile(session, "telegram", "u_selfie", full_name="Priya Sharma")
    p4.licence_number_hash = "dummy_front_hash"
    from app.services.verification import hash_licence_number
    p4.licence_number_hash = hash_licence_number("GA0220210009999")
    p4.selfie_code = "XY78KP"
    session.commit()

    f_s1 = save_private_verification_file(p4.id, "selfie", jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "person_visible": True,
            "licence_card_visible": True,
            "licence_number_readable": True,
            "licence_number": "GA0220210009999",
            "code_on_paper_visible": True,
            "code_read": "BAD111",
            "confidence": 0.92,
            "reason": "Wrong code",
        }),
    ):
        r_bad_code = validate_verification_upload(session, p4, "selfie", f_s1)
    assert r_bad_code["passed"] is False
    assert any(code == "wrong_selfie_code" for code, _ in r_bad_code["failures"])

    f_s2 = save_private_verification_file(p4.id, "selfie", jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "person_visible": True,
            "licence_card_visible": True,
            "licence_number_readable": True,
            "licence_number": "MH0120190001111",
            "code_on_paper_visible": True,
            "code_read": "XY78KP",
            "confidence": 0.92,
            "reason": "Different DL number on selfie",
        }),
    ):
        r_num_mismatch = validate_verification_upload(session, p4, "selfie", f_s2)
    assert r_num_mismatch["passed"] is False
    assert any(code == "selfie_licence_mismatch" for code, _ in r_num_mismatch["failures"])


def test_name_mismatch_and_reused_image_flagged_without_auto_reject(ver_env):
    session, _, _, _, _, _ = ver_env
    same_jpg = _make_jpeg_bytes(seed_color=(10, 90, 180))

    # First customer uploads front image
    p1 = get_or_create_customer_profile(session, "telegram", "u_orig", full_name="Meera Nair")
    f1 = save_private_verification_file(p1.id, "front", same_jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "front",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Vikram Singh",  # name mismatch with "Meera Nair"
            "licence_number": "GA0720220007788",
            "dob": "1994-03-15",
            "expiry": "2034-03-15",
            "issue_state": "Goa",
            "vehicle_classes": ["MCWG"],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.94,
            "reason": "Clear",
        }),
    ):
        r1 = validate_verification_upload(
            session, p1, "front", f1, expected_name="Meera Nair", today=datetime.date(2026, 12, 2)
        )
    assert r1["passed"] is True
    assert "name_mismatch" in r1["flags"]
    assert p1.status == "flagged"
    # Verify plain full licence number is never stored in DB payload or profile
    assert p1.licence_last4 == "7788"
    assert "GA0720220007788" not in r1["doc"].extracted_json

    # Second customer uploads the SAME image -> reused_image flagged!
    p2 = get_or_create_customer_profile(session, "telegram", "u_reuse", full_name="Other Person")
    f2 = save_private_verification_file(p2.id, "front", same_jpg)
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "front",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Other Person",
            "licence_number": "KA0520230005544",
            "dob": "1993-07-20",
            "expiry": "2033-07-20",
            "issue_state": "Karnataka",
            "vehicle_classes": ["MCWG"],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.94,
            "reason": "Clear",
        }),
    ):
        r2 = validate_verification_upload(
            session, p2, "front", f2, expected_name="Other Person", today=datetime.date(2026, 12, 2)
        )
    assert r2["passed"] is True
    assert "reused_image" in r2["flags"]
    assert p2.status == "flagged"


def test_three_failures_escalate_to_needs_review_and_notify_owner_with_photos(ver_env):
    session, _, _, _, vehicle, _ = ver_env
    adapter = InMemoryChannelAdapter()
    chat_id = "tg_three_fail"
    jpg = _make_jpeg_bytes()

    tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Rohan",
        start_date="2026-12-10",
        end_date="2026-12-12",
        channel="telegram",
        chat_id=chat_id,
    )
    asyncio.run(handle_incoming("telegram", chat_id, contact_phone="+919999988888", adapter=adapter, db=session))

    bad_resp = json.dumps({
        "is_driving_licence": False,
        "side": "unknown",
        "readable": False,
        "glare_or_blur": True,
        "full_card_in_frame": False,
        "name": None,
        "licence_number": None,
        "dob": None,
        "expiry": None,
        "issue_state": None,
        "vehicle_classes": [],
        "looks_like_screen_or_photocopy": False,
        "signs_of_tampering": False,
        "confidence": 0.9,
        "reason": "Random unrelated image",
    })

    with patch("app.services.verification._call_gemini_json", return_value=bad_resp):
        r1 = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
        r2 = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
        r3 = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))

    assert r1["type"] == "verification_rejected"
    assert r2["type"] == "verification_rejected"
    assert r3["type"] == "verification_escalated"

    profile = session.query(CustomerProfile).filter_by(channel="telegram", chat_id=chat_id).one()
    assert profile.status == "needs_review"
    assert profile.verification_step == "needs_review"
    assert profile.step_attempts == 3

    notif = (
        session.query(OwnerNotification)
        .filter(OwnerNotification.kind == "verification_escalation")
        .order_by(OwnerNotification.id.desc())
        .first()
    )
    assert notif is not None
    # Owner received uploaded photos via adapter
    assert len(adapter.sent_photos) == 3


def test_full_flow_and_booking_cannot_confirm_without_owner_approved(ver_env, monkeypatch):
    session, client, headers, _, vehicle, priv_dir = ver_env
    adapter = InMemoryChannelAdapter()
    chat_id = "tg_full_ok"
    jpg = _make_jpeg_bytes()

    monkeypatch.setattr(settings, "razorpay_key_id", "rzp_test_abc123")
    monkeypatch.setattr(settings, "razorpay_key_secret", "sec_test_123")

    res_book = tool_create_booking(
        db=session,
        vehicle_id=vehicle.id,
        customer_name="Meera Nair",
        start_date="2026-12-10",
        end_date="2026-12-12",
        channel="telegram",
        chat_id=chat_id,
    )
    booking_id = res_book["booking_id"]
    booking = session.query(Booking).filter_by(id=booking_id).one()

    # Step 1: Contact phone
    r_phone = asyncio.run(handle_incoming("telegram", chat_id, contact_phone="+919876543210", adapter=adapter, db=session))
    assert r_phone["step"] == "awaiting_front"

    # Step 2: Front DL
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "front",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Meera Nair",
            "licence_number": "GA072022998877",
            "dob": "1995-04-12",
            "expiry": "2035-04-12",
            "issue_state": "Goa",
            "vehicle_classes": ["MCWG"],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.98,
            "reason": "Valid front",
        }),
    ):
        r_front = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
    assert r_front["step"] == "awaiting_back"

    # Step 3: Back DL -> issues selfie code
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "is_driving_licence": True,
            "side": "back",
            "readable": True,
            "glare_or_blur": False,
            "full_card_in_frame": True,
            "name": "Meera Nair",
            "licence_number": "GA072022998877",
            "dob": "1995-04-12",
            "expiry": "2035-04-12",
            "issue_state": "Goa",
            "vehicle_classes": ["MCWG"],
            "class_validity_table": [{"vehicle_class": "MCWG", "valid_from": "2022-04-12", "valid_till": "2035-04-12"}],
            "looks_like_screen_or_photocopy": False,
            "signs_of_tampering": False,
            "confidence": 0.96,
            "reason": "Valid back",
        }),
    ):
        r_back = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
    assert r_back["step"] == "awaiting_selfie"
    profile = session.query(CustomerProfile).filter_by(channel="telegram", chat_id=chat_id).one()
    issued_code = profile.selfie_code
    assert issued_code and issued_code in r_back["text"]

    # Step 4: Selfie with exact code and matching DL number -> shows terms
    with patch(
        "app.services.verification._call_gemini_json",
        return_value=json.dumps({
            "person_visible": True,
            "licence_card_visible": True,
            "licence_number_readable": True,
            "licence_number": "GA072022998877",
            "code_on_paper_visible": True,
            "code_read": issued_code,
            "confidence": 0.95,
            "reason": "All visible",
        }),
    ):
        r_selfie = asyncio.run(handle_incoming("telegram", chat_id, photo=jpg, adapter=adapter, db=session))
    assert r_selfie["step"] == "awaiting_terms"

    # Step 5: Accept terms -> status becomes screened_pending_review (NOT verified/owner_approved!)
    class FakeRzpClient:
        def __init__(self, auth):
            self.payment_link = self

        def create(self, data):
            return {"id": "plink_ok", "short_url": "https://rzp.io/i/plink_ok"}

    with patch("app.services.payments.razorpay.Client", side_effect=lambda auth: FakeRzpClient(auth)):
        r_terms = asyncio.run(handle_incoming("telegram", chat_id, text="/terms_accept", adapter=adapter, db=session))
    assert r_terms["type"] == "verification_completed"

    session.refresh(profile)
    assert profile.status == "screened_pending_review"
    assert profile.terms_accepted_at is not None

    # Webhook moves booking to advance_paid ONLY (cannot move to confirmed until owner_approved!)
    wh = process_razorpay_webhook(
        session,
        {"payload": {"payment_link": {"entity": {"notes": {"booking_id": str(booking_id)}}}}},
    )
    assert wh["status"] == "advance_paid"
    assert wh["awaiting_owner_approval"] is True
    session.refresh(booking)
    assert booking.status == "advance_paid"

    with pytest.raises(IllegalStatusTransitionError):
        move(booking, "confirmed", db=session)

    # Owner approves customer via dashboard endpoint -> status becomes owner_approved and advance_paid booking confirms!
    app_res = client.post(
        f"/customers/{profile.id}/status",
        headers=headers,
        json={"action": "approve", "notes": "IDs verified manually"},
    )
    assert app_res.status_code == 200
    assert app_res.json()["status"] == "owner_approved"

    session.expire_all()
    booking = session.query(Booking).filter_by(id=booking_id).one()
    assert booking.status == "confirmed"

    # Private docs never served via report token
    docs = session.query(VerificationDoc).filter_by(profile_id=profile.id).all()
    assert len(docs) == 3
    for d in docs:
        assert d.file_path.startswith(os.path.abspath(priv_dir))
        assert client.get(f"/customers/docs/{d.id}/file?token={booking.report_token}").status_code == 401
        assert client.get(f"/customers/docs/{d.id}/file", headers=headers).status_code == 200


def test_blocked_customer_cannot_create_bookings(ver_env):
    session, client, headers, _, vehicle, _ = ver_env
    chat_id = "tg_blocked_99"
    profile = get_or_create_customer_profile(session, "telegram", chat_id, full_name="Bad Actor")

    res = client.post(
        f"/customers/{profile.id}/status",
        headers=headers,
        json={"action": "block", "notes": "Repeated damage non-payment"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "blocked"
    session.expire_all()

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
    jpg = _make_jpeg_bytes()
    profile = get_or_create_customer_profile(session, "telegram", "tg_ret_1", full_name="Retention Test")

    now = datetime.datetime(2026, 12, 20, 12, 0, 0)
    old_path = save_private_verification_file(profile.id, "front", jpg)
    recent_path = save_private_verification_file(profile.id, "selfie", jpg)

    old_doc = VerificationDoc(
        profile_id=profile.id,
        kind="front",
        file_path=old_path,
        extracted_json="{}",
        created_at=now - datetime.timedelta(days=20),
    )
    recent_doc = VerificationDoc(
        profile_id=profile.id,
        kind="selfie",
        file_path=recent_path,
        extracted_json="{}",
        created_at=now - datetime.timedelta(days=3),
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
    assert client.get(f"/customers/docs/{old_doc.id}/file", headers=headers).status_code == 410
    assert client.get(f"/customers/docs/{recent_doc.id}/file", headers=headers).status_code == 200


def test_deposit_payment_link_settlement_and_invoice_totals(ver_env, monkeypatch):
    session, _, _, _, vehicle, _ = ver_env
    s = get_or_create_settings(session)
    s.verification_required = False
    s.deposit_amount = 2000.0
    session.commit()

    monkeypatch.setattr(settings, "razorpay_key_id", "rzp_test_abc123")
    monkeypatch.setattr(settings, "razorpay_key_secret", "sec_test_123")
    monkeypatch.setattr(settings, "razorpay_webhook_secret", "whsec_test_123")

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

    captured_rzp_payload = {}

    class FakeRzpClient:
        def __init__(self, auth):
            self.payment_link = self

        def create(self, data):
            captured_rzp_payload.update(data)
            return {"id": "plink_1", "short_url": "https://rzp.io/i/plink_1"}

    with patch("app.services.payments.razorpay.Client", side_effect=lambda auth: FakeRzpClient(auth)):
        pay = create_razorpay_payment_link(session, b1_id)

    assert captured_rzp_payload["amount"] == 230000
    assert captured_rzp_payload["notes"]["deposit_amount"] == "2000.00"
    assert pay["amount"] == 2300.0

    wh = process_razorpay_webhook(
        session,
        {"payload": {"payment_link": {"entity": {"notes": {"booking_id": str(b1_id)}}}}},
    )
    assert wh["status"] == "confirmed"
    assert wh["deposit_held"] == 2000.0

    b1 = session.query(Booking).filter_by(id=b1_id).one()
    b1.status = "under_review"
    rep1 = DamageReport(booking_id=b1.id, findings_json="[]", confidence=0.9, owner_decision="pending", damage_charge=0.0)
    session.add(rep1)
    session.commit()

    apply_owner_decision(session, rep1.id, decision="confirmed", damage_charge=750.0, deposit_action="deduct")
    session.refresh(b1)
    assert b1.deposit_deducted == 750.0
    assert b1.deposit_refunded == 1250.0

    totals1 = calculate_invoice_totals(b1)
    assert totals1["total_due"] == 1200.0
    pdf1 = generate_invoice_pdf(b1, session)
    assert os.path.exists(pdf1) and os.path.getsize(pdf1) > 1000
