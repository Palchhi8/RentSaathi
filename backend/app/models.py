"""SQLAlchemy 2 declarative models for RentSaathi.

No default data or fixtures are created here, strictly adhering to the live-data rule.
"""
import datetime
from typing import List, Optional
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class Vehicle(Base):
    __tablename__ = "vehicles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    type: Mapped[str] = mapped_column(String(50), index=True)
    name: Mapped[str] = mapped_column(String(100))
    price_per_day: Mapped[float] = mapped_column(Float)
    active: Mapped[bool] = mapped_column(Boolean, default=True)

    bookings: Mapped[List["Booking"]] = relationship("Booking", back_populates="vehicle")


class Setting(Base):
    __tablename__ = "settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    shop_name: Mapped[str] = mapped_column(String(100))
    advance_percent: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(10), default="INR")
    rate_limit_per_minute: Mapped[int] = mapped_column(Integer, default=10)
    daily_llm_call_cap: Mapped[int] = mapped_column(Integer, default=500)
    verification_required: Mapped[bool] = mapped_column(Boolean, default=False)
    deposit_amount: Mapped[float] = mapped_column(Float, default=0.0)
    id_retention_days: Mapped[int] = mapped_column(Integer, default=30)
    rental_terms_text: Mapped[str] = mapped_column(Text, default="")
    allowed_vehicle_classes: Mapped[str] = mapped_column(Text, default="[]")


class Booking(Base):
    __tablename__ = "bookings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vehicle_id: Mapped[int] = mapped_column(ForeignKey("vehicles.id"), index=True)
    customer_name: Mapped[str] = mapped_column(String(100))
    customer_channel: Mapped[str] = mapped_column(String(20), index=True)
    customer_chat_id: Mapped[str] = mapped_column(String(100), index=True)
    start_date: Mapped[datetime.date] = mapped_column(Date, index=True)
    end_date: Mapped[datetime.date] = mapped_column(Date, index=True)
    total_amount: Mapped[float] = mapped_column(Float)
    advance_amount: Mapped[float] = mapped_column(Float)
    deposit_amount: Mapped[float] = mapped_column(Float, default=0.0)
    deposit_held: Mapped[float] = mapped_column(Float, default=0.0)
    deposit_resolution: Mapped[str] = mapped_column(String(20), default="none")  # none | held | refunded | deducted
    deposit_deducted: Mapped[float] = mapped_column(Float, default=0.0)
    deposit_refunded: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(30), default="inquiry", index=True)
    report_token: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )

    vehicle: Mapped["Vehicle"] = relationship("Vehicle", back_populates="bookings")
    inspections: Mapped[List["Inspection"]] = relationship(
        "Inspection", back_populates="booking", cascade="all, delete-orphan"
    )
    damage_report: Mapped[Optional["DamageReport"]] = relationship(
        "DamageReport", back_populates="booking", uselist=False, cascade="all, delete-orphan"
    )


class Inspection(Base):
    __tablename__ = "inspections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    booking_id: Mapped[int] = mapped_column(ForeignKey("bookings.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # 'pickup' | 'return'
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )

    booking: Mapped["Booking"] = relationship("Booking", back_populates="inspections")
    photos: Mapped[List["InspectionPhoto"]] = relationship(
        "InspectionPhoto", back_populates="inspection", cascade="all, delete-orphan"
    )


class InspectionPhoto(Base):
    __tablename__ = "inspection_photos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    inspection_id: Mapped[int] = mapped_column(ForeignKey("inspections.id"), index=True)
    angle: Mapped[str] = mapped_column(String(30))  # front, back, left, right, closeup
    file_path: Mapped[str] = mapped_column(String(255))
    taken_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )

    inspection: Mapped["Inspection"] = relationship("Inspection", back_populates="photos")


class DamageReport(Base):
    __tablename__ = "damage_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    booking_id: Mapped[int] = mapped_column(ForeignKey("bookings.id"), unique=True, index=True)
    findings_json: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float)
    owner_decision: Mapped[str] = mapped_column(
        String(30), default="pending"
    )  # pending | confirmed | dismissed
    damage_charge: Mapped[Optional[float]] = mapped_column(Float, nullable=True, default=0.0)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )

    booking: Mapped["Booking"] = relationship("Booking", back_populates="damage_report")


class Owner(Base):
    __tablename__ = "owners"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    telegram_chat_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)


class LinkCode(Base):
    __tablename__ = "link_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code_hash: Mapped[str] = mapped_column(String(255), index=True)
    expires_at: Mapped[datetime.datetime] = mapped_column(DateTime)
    used: Mapped[bool] = mapped_column(Boolean, default=False)


class OwnerNotification(Base):
    __tablename__ = "owner_notifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(50))
    payload_json: Mapped[str] = mapped_column(Text)
    delivered: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel: Mapped[str] = mapped_column(String(20), index=True)
    chat_id: Mapped[str] = mapped_column(String(100), index=True)
    role: Mapped[str] = mapped_column(String(20))  # user | assistant | system | tool
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )


class DailyLLMUsage(Base):
    __tablename__ = "daily_llm_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    usage_date: Mapped[datetime.date] = mapped_column(Date, unique=True, index=True)
    call_count: Mapped[int] = mapped_column(Integer, default=0)


class ToolExecution(Base):
    __tablename__ = "tool_executions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel: Mapped[str] = mapped_column(String(20), index=True)
    chat_id: Mapped[str] = mapped_column(String(100), index=True)
    tool_name: Mapped[str] = mapped_column(String(100))
    args_json: Mapped[str] = mapped_column(Text)
    result_json: Mapped[str] = mapped_column(Text)
    consumed_in_turn: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )


class ChatState(Base):
    __tablename__ = "chat_states"
    __table_args__ = (UniqueConstraint("channel", "chat_id", name="uq_chat_state_channel_chat"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel: Mapped[str] = mapped_column(String(20), index=True)
    chat_id: Mapped[str] = mapped_column(String(100), index=True)
    language_preference: Mapped[Optional[str]] = mapped_column(String(20), nullable=True, default=None)
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow
    )


class CustomerProfile(Base):
    __tablename__ = "customer_profiles"
    __table_args__ = (UniqueConstraint("channel", "chat_id", name="uq_customer_profile_channel_chat"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel: Mapped[str] = mapped_column(String(20), index=True)
    chat_id: Mapped[str] = mapped_column(String(100), index=True)
    phone: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    full_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    licence_number_hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    licence_last4: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    licence_expiry: Mapped[Optional[datetime.date]] = mapped_column(Date, nullable=True)
    dob: Mapped[Optional[datetime.date]] = mapped_column(Date, nullable=True)
    issue_state: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    vehicle_classes_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(
        String(30), default="needs_review", index=True
    )  # needs_review | screened_pending_review | flagged | owner_approved | blocked
    notes: Mapped[str] = mapped_column(Text, default="")
    flags_json: Mapped[str] = mapped_column(Text, default="[]")
    checks_json: Mapped[str] = mapped_column(Text, default="[]")
    verification_step: Mapped[Optional[str]] = mapped_column(
        String(30), nullable=True, default=None
    )  # awaiting_phone | awaiting_front | awaiting_back | awaiting_selfie | awaiting_terms | completed | needs_review
    selfie_code: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    step_attempts: Mapped[int] = mapped_column(Integer, default=0)
    terms_accepted_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, nullable=True)
    terms_accepted_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow
    )

    docs: Mapped[List["VerificationDoc"]] = relationship(
        "VerificationDoc", back_populates="profile", cascade="all, delete-orphan"
    )


class VerificationDoc(Base):
    __tablename__ = "verification_docs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    profile_id: Mapped[int] = mapped_column(ForeignKey("customer_profiles.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # front | back | selfie
    file_path: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    image_phash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    extracted_json: Mapped[str] = mapped_column(Text, default="{}")
    retention_deleted_at: Mapped[Optional[datetime.datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow, index=True
    )

    profile: Mapped["CustomerProfile"] = relationship("CustomerProfile", back_populates="docs")


class BookingDraft(Base):
    __tablename__ = "booking_drafts"
    __table_args__ = (UniqueConstraint("channel", "chat_id", name="uq_booking_draft_channel_chat"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel: Mapped[str] = mapped_column(String(20), index=True)
    chat_id: Mapped[str] = mapped_column(String(100), index=True)
    vehicle_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    vehicle_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    start_date: Mapped[Optional[datetime.date]] = mapped_column(Date, nullable=True)
    end_date: Mapped[Optional[datetime.date]] = mapped_column(Date, nullable=True)
    customer_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    candidate_vehicle_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow
    )
