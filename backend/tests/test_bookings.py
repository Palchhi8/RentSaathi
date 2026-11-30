"""Unit tests for models and booking service status lifecycle & availability.

Uses an in-memory SQLite database without any seed or default fixtures.
"""
import datetime
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db import Base, init_db
from app.models import (
    Booking,
    DamageReport,
    Inspection,
    InspectionPhoto,
    LinkCode,
    Owner,
    OwnerNotification,
    Setting,
    Vehicle,
)
from app.services.bookings import (
    ALLOWED_TRANSITIONS,
    IllegalStatusTransitionError,
    find_available,
    is_available,
    move,
)


@pytest.fixture
def db_session():
    """Create a pristine in-memory SQLite database for each test."""
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
    )
    init_db(engine_override=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=test_engine)


# -----------------------------------------------------------------------------
# 1. Models & Tables Creation Test
# -----------------------------------------------------------------------------

def test_models_table_creation(db_session):
    """Verify that all models can be persisted without default data."""
    # Vehicle
    v = Vehicle(type="scooter", name="Honda Activa 6G", price_per_day=500.0, active=True)
    db_session.add(v)
    db_session.commit()
    assert v.id is not None

    # Setting
    s = Setting(shop_name="Goa Rides", advance_percent=20.0, currency="INR", rate_limit_per_minute=10, daily_llm_call_cap=500)
    db_session.add(s)
    db_session.commit()
    assert s.id is not None

    # Booking
    b = Booking(
        vehicle_id=v.id,
        customer_name="Rohan",
        customer_channel="telegram",
        customer_chat_id="123456",
        start_date=datetime.date(2026, 12, 1),
        end_date=datetime.date(2026, 12, 4),
        total_amount=1500.0,
        advance_amount=300.0,
        status="inquiry",
        report_token="random_token_12345",
    )
    db_session.add(b)
    db_session.commit()
    assert b.id is not None

    # Inspection & Photo
    insp = Inspection(booking_id=b.id, kind="pickup")
    db_session.add(insp)
    db_session.commit()
    photo = InspectionPhoto(inspection_id=insp.id, angle="front", file_path="uploads/1/pickup/front.jpg")
    db_session.add(photo)

    # DamageReport
    dr = DamageReport(booking_id=b.id, findings_json="{}", confidence=0.9, owner_decision="pending")
    db_session.add(dr)

    # Owner, LinkCode, Notification
    owner = Owner(email="owner@example.com", password_hash="hashedpass", telegram_chat_id="999")
    code = LinkCode(code_hash="codehash", expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=10))
    notif = OwnerNotification(kind="damage_finding", payload_json="{}")
    db_session.add_all([owner, code, notif])
    db_session.commit()

    assert insp.id is not None
    assert photo.id is not None
    assert dr.id is not None
    assert owner.id is not None
    assert code.id is not None
    assert notif.id is not None


# -----------------------------------------------------------------------------
# 2. Status Flow & Transition Tests
# -----------------------------------------------------------------------------

def test_legal_full_transition_chain():
    """Test full happy path: inquiry -> quoted -> advance_paid -> confirmed -> picked_up -> returned -> under_review -> closed."""
    b = Booking(status="inquiry")

    move(b, "quoted")
    assert b.status == "quoted"

    move(b, "advance_paid")
    assert b.status == "advance_paid"

    move(b, "confirmed")
    assert b.status == "confirmed"

    move(b, "picked_up")
    assert b.status == "picked_up"

    move(b, "returned")
    assert b.status == "returned"

    move(b, "under_review")
    assert b.status == "under_review"

    move(b, "closed")
    assert b.status == "closed"


def test_legal_cancellations():
    """Cancellation is allowed from inquiry, quoted, and confirmed."""
    # From inquiry
    b1 = Booking(status="inquiry")
    move(b1, "cancelled")
    assert b1.status == "cancelled"

    # From quoted
    b2 = Booking(status="quoted")
    move(b2, "cancelled")
    assert b2.status == "cancelled"

    # From confirmed
    b3 = Booking(status="confirmed")
    move(b3, "cancelled")
    assert b3.status == "cancelled"


@pytest.mark.parametrize(
    "start_status, target_status",
    [
        ("inquiry", "confirmed"),       # Jump: skip quoted & advance_paid
        ("inquiry", "picked_up"),       # Jump
        ("inquiry", "under_review"),    # Jump
        ("quoted", "confirmed"),        # Jump: skip advance_paid
        ("quoted", "picked_up"),        # Jump
        ("advance_paid", "cancelled"),  # Cancelled not allowed from advance_paid
        ("advance_paid", "picked_up"),  # Jump: skip confirmed
        ("confirmed", "returned"),       # Jump: skip picked_up
        ("picked_up", "cancelled"),     # Cannot cancel after vehicle is picked up
        ("picked_up", "closed"),        # Jump
        ("returned", "closed"),         # Must go through under_review
        ("under_review", "cancelled"),  # Cannot cancel under review
        ("closed", "inquiry"),          # Terminal: no transitions from closed
        ("cancelled", "inquiry"),       # Terminal: no transitions from cancelled
        ("cancelled", "confirmed"),     # Terminal
    ],
)
def test_illegal_status_jumps_raise_error(start_status, target_status):
    b = Booking(status=start_status)
    with pytest.raises(IllegalStatusTransitionError) as exc_info:
        move(b, target_status)
    assert f"Cannot move booking" in str(exc_info.value) or f"Allowed transitions" in str(exc_info.value)


def test_invalid_current_status_raises_error():
    b = Booking(status="unknown_status")
    with pytest.raises(IllegalStatusTransitionError) as exc_info:
        move(b, "quoted")
    assert "is invalid" in str(exc_info.value)


# -----------------------------------------------------------------------------
# 3. Availability and Overlap Tests
# -----------------------------------------------------------------------------

def test_is_available_vehicle_not_found(db_session):
    assert is_available(db_session, 9999, "2026-12-01", "2026-12-05") is False


def test_is_available_vehicle_inactive(db_session):
    v = Vehicle(type="scooter", name="Inactive Activa", price_per_day=500.0, active=False)
    db_session.add(v)
    db_session.commit()
    assert is_available(db_session, v.id, "2026-12-01", "2026-12-05") is False


def test_is_available_invalid_date_order(db_session):
    v = Vehicle(type="scooter", name="Activa", price_per_day=500.0, active=True)
    db_session.add(v)
    db_session.commit()
    # End date before start date
    with pytest.raises(ValueError):
        is_available(db_session, v.id, "2026-12-10", "2026-12-05")
    # Same start and end date
    with pytest.raises(ValueError):
        is_available(db_session, v.id, "2026-12-05", "2026-12-05")


def test_cancelled_and_non_blocking_bookings_do_not_block(db_session):
    """Inquiry, quoted, cancelled, and closed do NOT block availability."""
    v = Vehicle(type="scooter", name="Activa 6G", price_per_day=500.0, active=True)
    db_session.add(v)
    db_session.commit()

    for status in ["inquiry", "quoted", "cancelled", "closed"]:
        b = Booking(
            vehicle_id=v.id,
            customer_name="Test",
            customer_channel="telegram",
            customer_chat_id="111",
            start_date=datetime.date(2026, 12, 5),
            end_date=datetime.date(2026, 12, 10),
            total_amount=2500.0,
            advance_amount=500.0,
            status=status,
            report_token=f"token_{status}",
        )
        db_session.add(b)
        db_session.commit()

        # Should remain available even with exact same date range
        assert is_available(db_session, v.id, "2026-12-05", "2026-12-10") is True


@pytest.mark.parametrize("blocking_status", ["advance_paid", "confirmed", "picked_up", "returned"])
def test_blocking_statuses_block_overlap(db_session, blocking_status):
    """advance_paid, confirmed, picked_up, and returned block overlaps."""
    v = Vehicle(type="scooter", name="Activa", price_per_day=500.0, active=True)
    db_session.add(v)
    db_session.commit()

    b = Booking(
        vehicle_id=v.id,
        customer_name="Existing Customer",
        customer_channel="telegram",
        customer_chat_id="222",
        start_date=datetime.date(2026, 12, 5),
        end_date=datetime.date(2026, 12, 10),
        total_amount=2500.0,
        advance_amount=500.0,
        status=blocking_status,
        report_token=f"token_{blocking_status}",
    )
    db_session.add(b)
    db_session.commit()

    # Exact same range -> Blocked
    assert is_available(db_session, v.id, "2026-12-05", "2026-12-10") is False

    # Partial overlap front (Dec 3 to Dec 7) -> Blocked
    assert is_available(db_session, v.id, "2026-12-03", "2026-12-07") is False

    # Partial overlap rear (Dec 8 to Dec 12) -> Blocked
    assert is_available(db_session, v.id, "2026-12-08", "2026-12-12") is False

    # Nested inside (Dec 6 to Dec 8) -> Blocked
    assert is_available(db_session, v.id, "2026-12-06", "2026-12-08") is False

    # Nested outside / enclosing (Dec 1 to Dec 15) -> Blocked
    assert is_available(db_session, v.id, "2026-12-01", "2026-12-15") is False

    # Back-to-back same-day handover (pickup same day as return) -> AVAILABLE
    # 1. Existing returns on Dec 5, new starts on Dec 5: [Dec 1, Dec 5]
    assert is_available(db_session, v.id, "2026-12-01", "2026-12-05") is True

    # 2. Existing returns on Dec 10, new starts on Dec 10: [Dec 10, Dec 15]
    assert is_available(db_session, v.id, "2026-12-10", "2026-12-15") is True

    # Completely non-overlapping before and after -> AVAILABLE
    assert is_available(db_session, v.id, "2026-12-01", "2026-12-04") is True
    assert is_available(db_session, v.id, "2026-12-11", "2026-12-15") is True


# -----------------------------------------------------------------------------
# 4. find_available Tests
# -----------------------------------------------------------------------------

def test_find_available(db_session):
    v1 = Vehicle(type="scooter", name="Activa A", price_per_day=500.0, active=True)
    v2 = Vehicle(type="scooter", name="Activa B", price_per_day=500.0, active=True)
    v3 = Vehicle(type="bike", name="Royal Enfield", price_per_day=1200.0, active=True)
    v4 = Vehicle(type="scooter", name="Inactive Activa", price_per_day=500.0, active=False)
    db_session.add_all([v1, v2, v3, v4])
    db_session.commit()

    # Block v1 for Dec 5 - Dec 10
    b = Booking(
        vehicle_id=v1.id,
        customer_name="Customer",
        customer_channel="telegram",
        customer_chat_id="333",
        start_date=datetime.date(2026, 12, 5),
        end_date=datetime.date(2026, 12, 10),
        total_amount=2500.0,
        advance_amount=500.0,
        status="confirmed",
        report_token="token_v1",
    )
    db_session.add(b)
    db_session.commit()

    # Query scooters for Dec 6 - Dec 8 (v1 blocked, v2 available, v4 inactive)
    avail_scooters = find_available(db_session, "Scooter", "2026-12-06", "2026-12-08")
    assert len(avail_scooters) == 1
    assert avail_scooters[0].id == v2.id

    # Query bikes for Dec 6 - Dec 8
    avail_bikes = find_available(db_session, "BIKE", "2026-12-06", "2026-12-08")
    assert len(avail_bikes) == 1
    assert avail_bikes[0].id == v3.id

    # Query scooters on Dec 10 - Dec 15 (same-day handover: v1 and v2 both available)
    handover_scooters = find_available(db_session, "scooter", "2026-12-10", "2026-12-15")
    assert len(handover_scooters) == 2
    ids = {v.id for v in handover_scooters}
    assert ids == {v1.id, v2.id}
