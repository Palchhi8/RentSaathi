"""Tests for Inspections, Photo Uploads, Comparison Pipeline, and File Serving."""
import datetime
import io
import json
import os
import shutil
import tempfile
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from unittest.mock import patch

from app.db import Base, get_db, init_db
from app.main import app
from app.models import Booking, DamageReport, Inspection, InspectionPhoto, Owner, Vehicle
from app.services.auth import create_access_token, hash_password
from app.services.bookings import (
    IllegalStatusTransitionError,
    REQUIRED_INSPECTION_ANGLES,
    move,
)


@pytest.fixture
def test_setup(monkeypatch):
    temp_base = tempfile.mkdtemp()
    temp_upload_dir = os.path.join(temp_base, "uploads")
    os.makedirs(temp_upload_dir, exist_ok=True)
    monkeypatch.chdir(temp_base)
    monkeypatch.setattr("app.routers.inspections.UPLOAD_ROOT", temp_upload_dir)
    monkeypatch.setattr("app.services.conversation.UPLOAD_ROOT", temp_upload_dir)
    monkeypatch.setattr("app.services.invoice.UPLOAD_ROOT", temp_upload_dir)

    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    # Create owner and token
    db = TestingSessionLocal()
    owner = Owner(email="owner@rentsaathi.com", password_hash=hash_password("securepassword"))
    db.add(owner)

    # Create vehicle
    vehicle = Vehicle(name="Activa 6G", type="scooter", price_per_day=500.0, active=True)
    db.add(vehicle)
    db.commit()
    db.refresh(vehicle)
    vehicle_id = vehicle.id

    token = create_access_token(owner)
    owner_headers = {"Authorization": f"Bearer {token}"}

    db.close()

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client, TestingSessionLocal, owner_headers, vehicle_id

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)

    # Clean up isolated temporary uploads directory
    monkeypatch.undo()
    shutil.rmtree(temp_base, ignore_errors=True)


def _create_dummy_image_bytes(color=(100, 150, 200)) -> bytes:
    """Generate in-memory valid JPEG bytes for testing."""
    img = Image.new("RGB", (200, 200), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_inspection_photo_upload_and_replace(test_setup):
    client, SessionLocal, _, vehicle_id = test_setup

    # Create a booking
    b_payload = {
        "vehicle_id": vehicle_id,
        "customer_name": "Vijay",
        "customer_channel": "telegram",
        "customer_chat_id": "12345",
        "start_date": "2026-12-01",
        "end_date": "2026-12-04",
    }
    b_res = client.post("/bookings", json=b_payload)
    assert b_res.status_code == 201
    booking_id = b_res.json()["id"]

    # 1. Invalid angle returns 422
    img_data = _create_dummy_image_bytes()
    bad_angle_res = client.post(
        f"/bookings/{booking_id}/inspections/pickup/photos",
        data={"angle": "overhead"},
        files={"file": ("front.jpg", img_data, "image/jpeg")},
    )
    assert bad_angle_res.status_code == 422

    # 2. Invalid kind returns 400
    bad_kind_res = client.post(
        f"/bookings/{booking_id}/inspections/midterm/photos",
        data={"angle": "front"},
        files={"file": ("front.jpg", img_data, "image/jpeg")},
    )
    assert bad_kind_res.status_code == 400

    # 3. Valid upload succeeds
    up_res = client.post(
        f"/bookings/{booking_id}/inspections/pickup/photos",
        data={"angle": "front"},
        files={"file": ("front.jpg", img_data, "image/jpeg")},
    )
    assert up_res.status_code == 200
    data = up_res.json()
    assert data["angle"] == "front"
    assert data["kind"] == "pickup"
    photo_id = data["id"]
    first_taken_at = data["taken_at"]

    # 4. Re-upload with same angle replaces and updates taken_at
    new_img_data = _create_dummy_image_bytes(color=(255, 0, 0))
    re_up_res = client.post(
        f"/bookings/{booking_id}/inspections/pickup/photos",
        data={"angle": "front"},
        files={"file": ("front.jpg", new_img_data, "image/jpeg")},
    )
    assert re_up_res.status_code == 200
    re_data = re_up_res.json()
    assert re_data["id"] == photo_id  # same photo record replaced

    # 5. Inspection status reflects progress
    status_res = client.get(f"/bookings/{booking_id}/inspection-status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert "front" in status_data["pickup"]["uploaded"]
    assert "front" not in status_data["pickup"]["missing"]
    assert len(status_data["pickup"]["missing"]) == 4
    assert status_data["pickup"]["complete"] is False


def test_service_layer_photo_enforcement(test_setup):
    client, SessionLocal, _, vehicle_id = test_setup

    db = SessionLocal()
    booking = Booking(
        vehicle_id=vehicle_id,
        customer_name="Aarav",
        customer_channel="telegram",
        customer_chat_id="999",
        start_date=datetime.date(2026, 12, 1),
        end_date=datetime.date(2026, 12, 4),
        total_amount=1500.0,
        advance_amount=300.0,
        status="inquiry",
        report_token="token_aarav",
    )
    db.add(booking)
    db.commit()
    db.refresh(booking)

    move(booking, "quoted")
    move(booking, "advance_paid")
    move(booking, "confirmed")
    db.commit()

    # 1. Moving to picked_up without all 5 pickup photos raises error
    with pytest.raises(IllegalStatusTransitionError) as exc_pickup:
        move(booking, "picked_up", db=db)
    assert "missing pickup photos" in str(exc_pickup.value)

    # Add all 5 pickup photos
    insp_pickup = Inspection(booking_id=booking.id, kind="pickup")
    db.add(insp_pickup)
    db.commit()
    for angle in REQUIRED_INSPECTION_ANGLES:
        p = InspectionPhoto(
            inspection_id=insp_pickup.id,
            angle=angle,
            file_path=f"uploads/{booking.id}/pickup/{angle}.jpg",
        )
        db.add(p)
    db.commit()

    # Now moving to picked_up succeeds
    move(booking, "picked_up", db=db)
    assert booking.status == "picked_up"
    db.commit()

    # 2. Moving to returned without all 5 return photos raises error
    with pytest.raises(IllegalStatusTransitionError) as exc_return:
        move(booking, "returned", db=db)
    assert "missing return photos" in str(exc_return.value)

    # Add all 5 return photos
    insp_return = Inspection(booking_id=booking.id, kind="return")
    db.add(insp_return)
    db.commit()
    for angle in REQUIRED_INSPECTION_ANGLES:
        p = InspectionPhoto(
            inspection_id=insp_return.id,
            angle=angle,
            file_path=f"uploads/{booking.id}/return/{angle}.jpg",
        )
        db.add(p)
    db.commit()

    # Now moving to returned succeeds
    move(booking, "returned", db=db)
    assert booking.status == "returned"
    db.close()


def test_compare_endpoint_flow_and_retake(test_setup):
    client, SessionLocal, owner_headers, vehicle_id = test_setup

    # Create and advance booking
    b_res = client.post(
        "/bookings",
        json={
            "vehicle_id": vehicle_id,
            "customer_name": "Pooja",
            "customer_channel": "telegram",
            "customer_chat_id": "555",
            "start_date": "2026-12-01",
            "end_date": "2026-12-03",
        },
    )
    booking_id = b_res.json()["id"]

    # Upload all 5 pickup photos and 5 return photos
    for kind in ("pickup", "return"):
        for angle in REQUIRED_INSPECTION_ANGLES:
            img_bytes = _create_dummy_image_bytes()
            client.post(
                f"/bookings/{booking_id}/inspections/{kind}/photos",
                data={"angle": angle},
                files={"file": (f"{angle}.jpg", img_bytes, "image/jpeg")},
            )

    # Advance booking status to returned in DB
    db = SessionLocal()
    b = db.query(Booking).filter(Booking.id == booking_id).first()
    move(b, "advance_paid")
    move(b, "confirmed")
    move(b, "picked_up", db=db)
    move(b, "returned", db=db)
    db.commit()
    db.close()

    # 1. Test photo quality failure triggering retake requirement
    mock_quality_fail = {
        "overall_new_damage": False,
        "overall_confidence": 0.0,
        "angles": [
            {"angle": "front", "new_damage": False, "confidence": 0.9, "photo_quality_ok": True},
            {"angle": "back", "new_damage": False, "confidence": 0.0, "photo_quality_ok": False, "description": "Blurry"},
            {"angle": "left", "new_damage": False, "confidence": 0.9, "photo_quality_ok": True},
            {"angle": "right", "new_damage": False, "confidence": 0.9, "photo_quality_ok": True},
            {"angle": "closeup", "new_damage": False, "confidence": 0.9, "photo_quality_ok": True},
        ],
        "raw": [],
    }

    with patch("app.routers.inspections.compare_inspection", return_value=mock_quality_fail):
        comp_res = client.post(f"/bookings/{booking_id}/compare")
        assert comp_res.status_code == 200
        comp_data = comp_res.json()
        assert comp_data["status"] == "retake_required"
        assert comp_data["retake_angles"] == ["back"]

        # Booking should NOT have moved to under_review
        db = SessionLocal()
        b_check = db.query(Booking).filter(Booking.id == booking_id).first()
        assert b_check.status == "returned"
        db.close()

    # 2. Test successful comparison with damage detected
    mock_success = {
        "overall_new_damage": True,
        "overall_confidence": 0.88,
        "angles": [
            {"angle": "front", "new_damage": False, "confidence": 0.95, "photo_quality_ok": True},
            {"angle": "back", "new_damage": False, "confidence": 0.95, "photo_quality_ok": True},
            {"angle": "left", "new_damage": True, "confidence": 0.88, "photo_quality_ok": True, "description": "Scratch"},
            {"angle": "right", "new_damage": False, "confidence": 0.95, "photo_quality_ok": True},
            {"angle": "closeup", "new_damage": False, "confidence": 0.95, "photo_quality_ok": True},
        ],
        "raw": [],
    }

    with patch("app.routers.inspections.compare_inspection", return_value=mock_success):
        comp_res2 = client.post(f"/bookings/{booking_id}/compare")
        assert comp_res2.status_code == 200
        data2 = comp_res2.json()
        assert data2["status"] == "under_review"
        assert data2["overall_new_damage"] is True
        assert data2["overall_confidence"] == 0.88
        assert data2["damage_report_id"] is not None

        # Verify DB status moved to under_review and DamageReport created
        db = SessionLocal()
        b_final = db.query(Booking).filter(Booking.id == booking_id).first()
        assert b_final.status == "under_review"
        report = db.query(DamageReport).filter(DamageReport.booking_id == booking_id).first()
        assert report is not None
        assert report.owner_decision == "pending"
        db.close()


def test_file_serving_security_and_auth(test_setup):
    client, SessionLocal, owner_headers, vehicle_id = test_setup

    # Create booking and upload a photo
    b_res = client.post(
        "/bookings",
        json={
            "vehicle_id": vehicle_id,
            "customer_name": "Sanjay",
            "customer_channel": "telegram",
            "customer_chat_id": "777",
            "start_date": "2026-12-01",
            "end_date": "2026-12-03",
        },
    )
    booking = b_res.json()
    booking_id = booking["id"]
    report_token = booking["report_token"]

    up_res = client.post(
        f"/bookings/{booking_id}/inspections/pickup/photos",
        data={"angle": "front"},
        files={"file": ("front.jpg", _create_dummy_image_bytes(), "image/jpeg")},
    )
    rel_path = up_res.json()["file_path"]

    # 1. Anonymous request without token or owner auth returns 401
    anon_res = client.get(f"/files/{rel_path}")
    assert anon_res.status_code == 401

    # 2. Owner access with JWT succeeds (200)
    owner_file_res = client.get(f"/files/{rel_path}", headers=owner_headers)
    assert owner_file_res.status_code == 200
    assert owner_file_res.headers["content-type"].startswith("image/jpeg")

    # 3. Customer access with matching report token succeeds (200)
    token_file_res = client.get(f"/files/{rel_path}?token={report_token}")
    assert token_file_res.status_code == 200

    # 4. Customer access with wrong report token returns 401
    bad_token_res = client.get(f"/files/{rel_path}?token=wrong_token_123")
    assert bad_token_res.status_code == 401

    # 5. Path traversal attempt rejected (400, 403 or 404 by router / web server)
    traversal_res = client.get(f"/files/subdir/../../config.py?token={report_token}")
    assert traversal_res.status_code in (400, 403, 404)

    # 6. Non-existent file returns 404
    missing_res = client.get(f"/files/{booking_id}/pickup/nonexistent.jpg", headers=owner_headers)
    assert missing_res.status_code == 404
