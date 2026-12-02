"""Owner-only customer verification & trust management router."""
import json
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies import get_current_owner
from app.models import Booking, CustomerProfile, Owner, VerificationDoc
from app.services.bookings import move
from app.services.verification import (
    PRIVATE_VERIFICATION_ROOT,
    get_profile_checks,
    get_profile_flags,
    mask_licence_display,
)

router = APIRouter(prefix="/customers", tags=["customers"])


class CustomerStatusUpdateRequest(BaseModel):
    action: str = Field(..., description="'approve', 'flag', or 'block'")
    notes: Optional[str] = Field(default=None, max_length=2000)


def _serialize_doc(doc: VerificationDoc) -> Dict[str, Any]:
    try:
        extracted = json.loads(doc.extracted_json or "{}")
    except Exception:
        extracted = {}
    # Never expose raw full licence_number even for legacy docs
    if isinstance(extracted, dict):
        extracted.pop("licence_number", None)
    file_available = bool(doc.file_path and os.path.exists(doc.file_path) and doc.retention_deleted_at is None)
    return {
        "id": doc.id,
        "kind": doc.kind,
        "image_phash": doc.image_phash,
        "extracted": extracted,
        "file_available": file_available,
        "retention_deleted_at": doc.retention_deleted_at,
        "created_at": doc.created_at,
    }


def _serialize_profile_summary(db: Session, profile: CustomerProfile) -> Dict[str, Any]:
    bookings = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == profile.channel,
            Booking.customer_chat_id == profile.chat_id,
        )
        .all()
    )
    disputes_count = sum(1 for b in bookings if b.damage_report is not None)
    try:
        vehicle_classes = json.loads(profile.vehicle_classes_json or "[]")
    except Exception:
        vehicle_classes = []

    return {
        "id": profile.id,
        "channel": profile.channel,
        "chat_id": profile.chat_id,
        "phone": profile.phone,
        "full_name": profile.full_name,
        "has_licence_hash": bool(profile.licence_number_hash),
        "licence_last4": profile.licence_last4,
        "licence_masked": mask_licence_display(profile.licence_last4),
        "licence_expiry": profile.licence_expiry,
        "dob": profile.dob,
        "issue_state": profile.issue_state,
        "vehicle_classes": vehicle_classes,
        "selfie_code": profile.selfie_code,
        "step_attempts": profile.step_attempts,
        "status": profile.status,
        "flags": get_profile_flags(profile),
        "checks": get_profile_checks(profile),
        "notes": profile.notes or "",
        "verification_step": profile.verification_step,
        "terms_accepted_at": profile.terms_accepted_at,
        "bookings_count": len(bookings),
        "disputes_count": disputes_count,
        "docs_count": len(profile.docs),
        "created_at": profile.created_at,
        "updated_at": profile.updated_at,
    }


@router.get("")
def list_customers(
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
) -> List[Dict[str, Any]]:
    """List all customer verification profiles (owner only)."""
    profiles = db.query(CustomerProfile).order_by(CustomerProfile.updated_at.desc(), CustomerProfile.id.desc()).all()
    return [_serialize_profile_summary(db, p) for p in profiles]


@router.get("/{profile_id}")
def get_customer_detail(
    profile_id: int,
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
) -> Dict[str, Any]:
    """Retrieve full customer profile, private verification docs, checks, bookings, and dispute history (owner only)."""
    profile = db.query(CustomerProfile).filter(CustomerProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Customer #{profile_id} not found.")

    bookings = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == profile.channel,
            Booking.customer_chat_id == profile.chat_id,
        )
        .order_by(Booking.id.desc())
        .all()
    )

    booking_history = []
    dispute_history = []
    for b in bookings:
        booking_history.append({
            "id": b.id,
            "vehicle_name": b.vehicle.name if b.vehicle else "Unknown Vehicle",
            "start_date": b.start_date,
            "end_date": b.end_date,
            "total_amount": b.total_amount,
            "deposit_amount": b.deposit_amount,
            "deposit_held": b.deposit_held,
            "deposit_resolution": b.deposit_resolution,
            "status": b.status,
            "created_at": b.created_at,
        })
        if b.damage_report:
            dispute_history.append({
                "report_id": b.damage_report.id,
                "booking_id": b.id,
                "confidence": b.damage_report.confidence,
                "owner_decision": b.damage_report.owner_decision,
                "damage_charge": b.damage_report.damage_charge,
                "created_at": b.damage_report.created_at,
            })

    summary = _serialize_profile_summary(db, profile)
    summary["terms_accepted_text"] = profile.terms_accepted_text or ""
    summary["docs"] = [_serialize_doc(d) for d in sorted(profile.docs, key=lambda x: x.id, reverse=True)]
    summary["bookings"] = booking_history
    summary["disputes"] = dispute_history
    return summary


@router.post("/{profile_id}/status")
def update_customer_status(
    profile_id: int,
    payload: CustomerStatusUpdateRequest,
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
) -> Dict[str, Any]:
    """Owner action: approve -> 'owner_approved', flag -> 'flagged', block -> 'blocked'."""
    profile = db.query(CustomerProfile).filter(CustomerProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Customer #{profile_id} not found.")

    action = payload.action.strip().lower()
    mapping = {
        "approve": "owner_approved",
        "owner_approved": "owner_approved",
        "flag": "flagged",
        "block": "blocked",
    }
    if action not in mapping:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Action must be 'approve', 'flag', or 'block'.",
        )

    profile.status = mapping[action]
    if profile.status == "owner_approved":
        profile.flags_json = "[]"
        if profile.verification_step == "needs_review":
            profile.verification_step = "completed"
    if payload.notes is not None:
        profile.notes = payload.notes.strip()

    db.commit()
    db.refresh(profile)

    # Confirm any advance_paid bookings once owner explicitly approves the customer
    if profile.status == "owner_approved":
        pending_bookings = (
            db.query(Booking)
            .filter(
                Booking.customer_channel == profile.channel,
                Booking.customer_chat_id == profile.chat_id,
                Booking.status == "advance_paid",
            )
            .all()
        )
        for b in pending_bookings:
            try:
                move(b, "confirmed", db=db)
            except Exception:
                pass
        if pending_bookings:
            db.commit()

    return _serialize_profile_summary(db, profile)


@router.get("/docs/{doc_id}/file")
def get_private_verification_file(
    doc_id: int,
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
):
    """Serve private customer verification images ONLY to the authenticated owner (never via report tokens)."""
    doc = db.query(VerificationDoc).filter(VerificationDoc.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Verification document not found.")
    if doc.retention_deleted_at is not None or not doc.file_path:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Verification document file was removed by retention policy.",
        )

    target_path = os.path.abspath(doc.file_path)
    root_dir = os.path.abspath(PRIVATE_VERIFICATION_ROOT)
    if not target_path.startswith(root_dir):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid verification file path.")
    if not os.path.exists(target_path) or not os.path.isfile(target_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Verification file not found on disk.")

    return FileResponse(target_path)
