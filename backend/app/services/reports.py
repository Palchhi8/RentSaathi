"""Service for owner damage decisions, approvals, and rental closure.

Per PROJECT_SPEC.md:
"The owner approves or dismisses findings from the chat app or the web dashboard."
"When the owner decision is saved and the invoice exists, move the booking to closed."
"""
import logging
import os
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.channels.base import ChannelAdapter
from app.logging_config import booking_log_context
from app.models import Booking, DamageReport
from app.services.bookings import move
from app.services.invoice import generate_invoice_pdf

logger = logging.getLogger(__name__)


def settle_deposit(
    booking: Booking,
    db: Session,
    deposit_action: Optional[str] = None,
    damage_charge: float = 0.0,
) -> Booking:
    """Resolve held security deposit as either 'refund' or 'deduct' when closing a booking."""
    held = float(getattr(booking, "deposit_held", 0.0) or 0.0)
    if held <= 0:
        return booking

    action = (
        deposit_action.strip().lower()
        if deposit_action
        else ("deduct" if damage_charge > 0 else "refund")
    )
    if action not in ("refund", "deduct"):
        raise ValueError("deposit_action must be either 'refund' or 'deduct'.")

    if action == "deduct":
        deduct_amt = float(damage_charge or 0.0)
        deducted = round(min(held, deduct_amt), 2) if deduct_amt > 0 else held
        refunded = round(max(0.0, held - deducted), 2)
        booking.deposit_resolution = "deducted"
        booking.deposit_deducted = deducted
        booking.deposit_refunded = refunded
    else:
        booking.deposit_resolution = "refunded"
        booking.deposit_deducted = 0.0
        booking.deposit_refunded = round(held, 2)

    return booking


def apply_owner_decision(
    db: Session,
    report_id: int,
    decision: str,
    damage_charge: float = 0.0,
    deposit_action: Optional[str] = None,
    adapter: Optional[ChannelAdapter] = None,
) -> DamageReport:
    """
    Apply owner's approval or dismissal of referee damage findings.
    Validates decision ('confirmed' | 'dismissed'), resolves held deposit if any,
    generates PDF invoice, and moves the booking to 'closed'.
    """
    clean_dec = decision.strip().lower()
    if clean_dec not in ("confirmed", "dismissed"):
        raise ValueError("Decision must be either 'confirmed' or 'dismissed'.")

    report = db.query(DamageReport).filter(DamageReport.id == report_id).first()
    if not report:
        raise ValueError(f"DamageReport #{report_id} not found.")

    booking = db.query(Booking).filter(Booking.id == report.booking_id).first()
    if not booking:
        raise ValueError(f"Booking #{report.booking_id} not found.")

    # Save decision & charge & deposit resolution
    with booking_log_context(booking.id):
        report.owner_decision = clean_dec
        report.damage_charge = max(0.0, float(damage_charge)) if clean_dec == "confirmed" else 0.0
        settle_deposit(
            booking=booking,
            db=db,
            deposit_action=deposit_action,
            damage_charge=report.damage_charge,
        )
        db.commit()
        db.refresh(report)
        db.refresh(booking)
        logger.info(
            "Owner decision applied (decision=%s, charge=%.2f, deposit_resolution=%s)",
            report.owner_decision,
            report.damage_charge,
            booking.deposit_resolution,
        )

        # Generate invoice PDF
        invoice_path = generate_invoice_pdf(booking, db)

        # When owner decision is saved and invoice exists, move booking to closed
        if os.path.exists(invoice_path) and booking.status == "under_review":
            move(booking, "closed", db=db)
            db.commit()
            db.refresh(booking)

    # Notify customer if channel details are present
    if adapter and booking.customer_chat_id:
        try:
            import asyncio
            msg = (
                f"📋 Your rental settlement for Booking #{booking.id} has been finalised.\n"
                f"Owner Decision: {clean_dec.capitalize()}.\n"
            )
            if clean_dec == "confirmed":
                msg += f"Approved damage charge: ₹{report.damage_charge:.2f}.\n"
            else:
                msg += "No damage charges applied.\n"

            msg += f"Your invoice is ready at: /public/report/{booking.report_token}"

            coro = adapter.send_text(booking.customer_chat_id, msg)
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(coro)
            except RuntimeError:
                asyncio.run(coro)
        except Exception as e:
            logger.warning("Failed to notify customer %s of owner decision: %s", booking.customer_chat_id, e)

    return report
