"""Tests for Owner Authentication, First-run setup, Link Code, and Public Report Token."""
import datetime
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base, get_db, init_db
from app.main import app
from app.models import Booking, LinkCode, Owner, Vehicle
from app.services.owner_chat import _hash_code, generate_link_code, link_owner_chat


@pytest.fixture
def auth_client():
    """Create fresh isolated in-memory DB and TestClient."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)


def test_first_run_setup_works_once_then_409(auth_client):
    client, _ = auth_client

    # 1. Initially no owner exists
    status_res = client.get("/auth/status")
    assert status_res.status_code == 200
    assert status_res.json()["owner_exists"] is False

    # 2. Setup creates first owner
    setup_payload = {"email": "owner@rentsaathi.com", "password": "supersecurepassword123"}
    setup_res = client.post("/auth/setup", json=setup_payload)
    assert setup_res.status_code == 201
    token_data = setup_res.json()
    assert "access_token" in token_data
    assert token_data["owner"]["email"] == "owner@rentsaathi.com"
    assert token_data["owner"]["chat_linked"] is False

    # 3. Status now indicates owner exists
    status_res_after = client.get("/auth/status")
    assert status_res_after.json()["owner_exists"] is True

    # 4. Second setup attempt must return 409 Conflict
    second_setup = client.post(
        "/auth/setup",
        json={"email": "attacker@rentsaathi.com", "password": "anotherpassword"},
    )
    assert second_setup.status_code == 409
    assert "already exists" in second_setup.json()["detail"]


def test_login_and_wrong_password_401(auth_client):
    client, _ = auth_client

    # Setup owner
    client.post(
        "/auth/setup",
        json={"email": "owner@rentsaathi.com", "password": "correctpassword"},
    )

    # 1. Wrong password returns 401
    bad_login = client.post(
        "/auth/login",
        json={"email": "owner@rentsaathi.com", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401
    assert "Invalid email or password" in bad_login.json()["detail"]

    # 2. Non-existent email returns 401
    bad_email = client.post(
        "/auth/login",
        json={"email": "unknown@rentsaathi.com", "password": "correctpassword"},
    )
    assert bad_email.status_code == 401

    # 3. Valid credentials return 200 with JWT
    good_login = client.post(
        "/auth/login",
        json={"email": "owner@rentsaathi.com", "password": "correctpassword"},
    )
    assert good_login.status_code == 200
    assert "access_token" in good_login.json()


def test_owner_routes_refuse_anonymous_calls(auth_client):
    client, _ = auth_client

    # Anonymous calls to protected owner routes must be refused with 401
    assert client.get("/owner/me").status_code == 401
    assert client.post("/owner/link-code").status_code == 401
    assert client.get("/settings").status_code == 401
    assert client.put("/settings", json={"shop_name": "New", "advance_percent": 20}).status_code == 401
    assert client.post("/vehicles", json={"name": "Activa", "type": "scooter", "price_per_day": 500}).status_code == 401
    assert client.get("/bookings").status_code == 401

    # Call with fake or malformed token returns 401
    fake_header = {"Authorization": "Bearer not-a-valid-token"}
    assert client.get("/owner/me", headers=fake_header).status_code == 401

    # Setup owner and login
    setup_res = client.post(
        "/auth/setup",
        json={"email": "owner@rentsaathi.com", "password": "correctpassword"},
    )
    token = setup_res.json()["access_token"]
    valid_header = {"Authorization": f"Bearer {token}"}

    # Valid token succeeds
    me_res = client.get("/owner/me", headers=valid_header)
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "owner@rentsaathi.com"


def test_link_code_flow_and_rejection(auth_client):
    client, SessionLocal = auth_client

    setup_res = client.post(
        "/auth/setup",
        json={"email": "owner@rentsaathi.com", "password": "correctpassword"},
    )
    token = setup_res.json()["access_token"]
    header = {"Authorization": f"Bearer {token}"}

    # 1. Generate link code as owner
    code_res = client.post("/owner/link-code", headers=header)
    assert code_res.status_code == 200
    raw_code = code_res.json()["code"]
    assert len(raw_code) == 6

    # Verify link code is stored hashed, not plaintext in DB
    db = SessionLocal()
    record = db.query(LinkCode).first()
    assert record is not None
    assert record.code_hash == _hash_code(raw_code)
    assert record.used is False
    db.close()

    # 2. Successfully link owner chat
    success = link_owner_chat(raw_code, "telegram", "987654321", db=SessionLocal())
    assert success is True

    # Owner profile now shows chat linked
    me_res = client.get("/owner/me", headers=header)
    assert me_res.json()["chat_linked"] is True
    assert me_res.json()["telegram_chat_id"] == "987654321"

    # 3. Reused link code rejected
    with pytest.raises(ValueError) as exc_reused:
        link_owner_chat(raw_code, "telegram", "987654321", db=SessionLocal())
    assert "already been used" in str(exc_reused.value)

    # 4. Expired link code rejected
    db = SessionLocal()
    expired_code = "EXP123"
    expired_record = LinkCode(
        code_hash=_hash_code(expired_code),
        expires_at=datetime.datetime.utcnow() - datetime.timedelta(minutes=5),
        used=False,
    )
    db.add(expired_record)
    db.commit()
    db.close()

    with pytest.raises(ValueError) as exc_expired:
        link_owner_chat(expired_code, "telegram", "987654321", db=SessionLocal())
    assert "expired" in str(exc_expired.value)

    # 5. Non-existent link code rejected
    with pytest.raises(ValueError) as exc_invalid:
        link_owner_chat("FAKE99", "telegram", "987654321", db=SessionLocal())
    assert "Invalid link code" in str(exc_invalid.value)


def test_public_report_token_access(auth_client):
    client, SessionLocal = auth_client

    db = SessionLocal()
    # Create vehicle and booking with a random report token
    vehicle = Vehicle(name="Vespa Elegante", type="scooter", price_per_day=700.0, active=True)
    db.add(vehicle)
    db.commit()

    import secrets
    report_token = secrets.token_urlsafe(24)
    booking = Booking(
        vehicle_id=vehicle.id,
        customer_name="Secret Customer",
        customer_channel="telegram",
        customer_chat_id="private_chat_999",
        start_date=datetime.date(2026, 12, 1),
        end_date=datetime.date(2026, 12, 4),
        total_amount=2100.0,
        advance_amount=420.0,
        status="confirmed",
        report_token=report_token,
    )
    db.add(booking)
    db.commit()
    db.close()

    # 1. Public route succeeds with the right token
    pub_res = client.get(f"/public/report/{report_token}")
    assert pub_res.status_code == 200
    data = pub_res.json()
    assert data["vehicle_name"] == "Vespa Elegante"
    assert data["vehicle_type"] == "scooter"
    assert data["status"] == "confirmed"
    assert data["report_token"] == report_token
    # Sensitive fields must NOT be present
    assert "customer_chat_id" not in data
    assert "customer_name" not in data
    assert "owner" not in data

    # 2. Wrong token returns 404
    bad_res = client.get("/public/report/wrong_random_token_xyz")
    assert bad_res.status_code == 404
    assert "not found" in bad_res.json()["detail"].lower()
