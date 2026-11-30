"""Integration tests for Fleet, Settings, and Bookings API using FastAPI TestClient."""
import datetime
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base, get_db, init_db
from app.main import app
from app.models import Booking, Owner
from app.services.auth import create_access_token, hash_password
from app.services.bookings import move


@pytest.fixture
def client_and_db():
    """Create a fresh in-memory SQLite database, owner, and TestClient for each test using StaticPool."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    # Pre-seed owner for owner-protected API calls
    db = TestingSessionLocal()
    owner = Owner(email="owner@rentsaathi.com", password_hash=hash_password("ownerpassword123"))
    db.add(owner)
    db.commit()
    token = create_access_token(owner)
    db.close()

    auth_headers = {"Authorization": f"Bearer {token}"}

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client, TestingSessionLocal, auth_headers

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)


# -----------------------------------------------------------------------------
# 1. Settings API Tests
# -----------------------------------------------------------------------------

def test_settings_lazy_creation_and_update(client_and_db):
    client, _, headers = client_and_db

    # 1. First read creates lazily with neutral defaults (owner auth)
    res = client.get("/settings", headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["advance_percent"] == 20.0
    assert data["currency"] == "INR"
    assert data["rate_limit_per_minute"] == 10
    assert data["daily_llm_call_cap"] == 500
    assert data["shop_name"] == "RentSaathi Two-Wheeler Rentals"

    # 2. Update settings
    update_payload = {
        "shop_name": "Goa Beach Scooters",
        "advance_percent": 25.0,
        "currency": "INR",
        "rate_limit_per_minute": 15,
        "daily_llm_call_cap": 600,
    }
    put_res = client.put("/settings", json=update_payload, headers=headers)
    assert put_res.status_code == 200
    updated = put_res.json()
    assert updated["shop_name"] == "Goa Beach Scooters"
    assert updated["advance_percent"] == 25.0

    # 3. Read again to verify persistence
    get_again = client.get("/settings", headers=headers)
    assert get_again.json()["shop_name"] == "Goa Beach Scooters"


# -----------------------------------------------------------------------------
# 2. Vehicles API Tests
# -----------------------------------------------------------------------------

def test_vehicles_crud_and_types(client_and_db):
    client, _, headers = client_and_db

    # 1. Initially empty
    res = client.get("/vehicles")
    assert res.status_code == 200
    assert res.json() == []

    # 2. Create vehicle with type normalisation (e.g., "  Scooter  " -> "scooter")
    v_data = {
        "name": "Honda Activa 6G",
        "type": "  Scooter  ",
        "price_per_day": 500.0,
        "active": True,
    }
    create_res = client.post("/vehicles", json=v_data, headers=headers)
    assert create_res.status_code == 201
    created_v = create_res.json()
    assert created_v["id"] is not None
    assert created_v["name"] == "Honda Activa 6G"
    assert created_v["type"] == "scooter"
    assert created_v["price_per_day"] == 500.0

    # 3. Validation failure: price_per_day <= 0
    bad_res = client.post("/vehicles", json={"name": "Bike", "type": "bike", "price_per_day": -100}, headers=headers)
    assert bad_res.status_code == 422

    # 4. Create second vehicle of different type
    client.post("/vehicles", json={"name": "Royal Enfield Classic 350", "type": "BIKE", "price_per_day": 1200.0}, headers=headers)

    # 5. Distinct vehicle types
    types_res = client.get("/vehicle-types")
    assert types_res.status_code == 200
    assert types_res.json() == ["bike", "scooter"]

    # 6. Update vehicle details
    v_id = created_v["id"]
    put_res = client.put(f"/vehicles/{v_id}", json={"name": "Honda Activa 6G DLX", "type": "scooter", "price_per_day": 550.0}, headers=headers)
    assert put_res.status_code == 200
    assert put_res.json()["name"] == "Honda Activa 6G DLX"
    assert put_res.json()["price_per_day"] == 550.0

    # 7. PATCH active status
    patch_res = client.patch(f"/vehicles/{v_id}/active", json={"active": False}, headers=headers)
    assert patch_res.status_code == 200
    assert patch_res.json()["active"] is False

    # 404 for non-existent vehicle
    assert client.put("/vehicles/9999", json={"name": "None", "type": "bike", "price_per_day": 100}, headers=headers).status_code == 404
    assert client.patch("/vehicles/9999/active", json={"active": True}, headers=headers).status_code == 404


# -----------------------------------------------------------------------------
# 3. Bookings and Availability API Tests
# -----------------------------------------------------------------------------

def test_bookings_flow_and_double_booking_prevention(client_and_db):
    client, SessionLocal, headers = client_and_db

    # Create an active vehicle first
    v_res = client.post("/vehicles", json={"name": "Activa", "type": "scooter", "price_per_day": 500.0}, headers=headers)
    v_id = v_res.json()["id"]

    # Test wrong date order in availability check -> 422
    bad_avail = client.get("/availability?type=scooter&start=2026-12-10&end=2026-12-05")
    assert bad_avail.status_code == 422

    # Check availability -> should be available
    avail_res = client.get("/availability?type=scooter&start=2026-12-01&end=2026-12-05")
    assert avail_res.status_code == 200
    assert avail_res.json()["available"] is True
    assert avail_res.json()["count"] == 1

    # Wrong date order when creating booking -> 422
    bad_booking_payload = {
        "vehicle_id": v_id,
        "customer_name": "Rohan",
        "customer_channel": "telegram",
        "customer_chat_id": "12345",
        "start_date": "2026-12-10",
        "end_date": "2026-12-05",
    }
    assert client.post("/bookings", json=bad_booking_payload).status_code == 422

    # Create valid booking for 4 days: Dec 1 to Dec 5 (500/day * 4 days = 2000 total, 20% advance = 400)
    booking_payload = {
        "vehicle_id": v_id,
        "customer_name": "Rohan",
        "customer_channel": "telegram",
        "customer_chat_id": "12345",
        "start_date": "2026-12-01",
        "end_date": "2026-12-05",
    }
    b1_res = client.post("/bookings", json=booking_payload)
    assert b1_res.status_code == 201
    b1 = b1_res.json()
    assert b1["id"] is not None
    assert b1["total_amount"] == 2000.0
    assert b1["advance_amount"] == 400.0
    assert b1["status"] == "quoted"
    assert b1["report_token"] is not None

    # Advance b1 to confirmed (blocking status) in database
    db = SessionLocal()
    b_obj = db.query(Booking).filter(Booking.id == b1["id"]).first()
    move(b_obj, "advance_paid")
    move(b_obj, "confirmed")
    db.commit()
    db.close()

    # Attempt a double-booking (overlapping date Dec 2 to Dec 6) -> 409 CONFLICT
    overlap_payload = {
        "vehicle_id": v_id,
        "customer_name": "Second Customer",
        "customer_channel": "telegram",
        "customer_chat_id": "67890",
        "start_date": "2026-12-02",
        "end_date": "2026-12-06",
    }
    double_res = client.post("/bookings", json=overlap_payload)
    assert double_res.status_code == 409
    assert "not available" in double_res.json()["detail"]

    # Same-day handover booking (starts Dec 5) -> SUCCESS (201)
    handover_payload = {
        "vehicle_id": v_id,
        "customer_name": "Third Customer",
        "customer_channel": "telegram",
        "customer_chat_id": "99999",
        "start_date": "2026-12-05",
        "end_date": "2026-12-08",
    }
    handover_res = client.post("/bookings", json=handover_payload)
    assert handover_res.status_code == 201
    assert handover_res.json()["total_amount"] == 1500.0

    # Test GET /bookings and GET /bookings/{id} (protected by owner auth)
    all_bookings = client.get("/bookings", headers=headers).json()
    assert len(all_bookings) == 2
    get_one = client.get(f"/bookings/{b1['id']}", headers=headers)
    assert get_one.status_code == 200
    assert get_one.json()["id"] == b1["id"]
    assert client.get("/bookings/99999", headers=headers).status_code == 404

    # Cancel the handover booking (quoted -> cancelled)
    handover_id = handover_res.json()["id"]
    cancel_res = client.post(f"/bookings/{handover_id}/cancel", headers=headers)
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "cancelled"

    # Non-existent booking cancel -> 404
    assert client.post("/bookings/99999/cancel", headers=headers).status_code == 404
