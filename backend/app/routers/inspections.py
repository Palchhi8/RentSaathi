"""Inspections, photo uploads, and comparison pipeline router."""
import datetime
import json
import logging
import os
from typing import Dict, List, Optional
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
import jwt
from sqlalchemy.orm import Session

from app.config import settings
from app.db import get_db
from app.dependencies import get_current_owner, verify_bot_key
from app.logging_config import booking_log_context
from app.models import Booking, DamageReport, Inspection, InspectionPhoto, Owner
from app.schemas.reports import DecisionRequest, DecisionResponse
from app.services.auth import decode_access_token
from app.services.bookings import (
    REQUIRED_INSPECTION_ANGLES,
    get_inspection_status,
    is_report_token_valid,
    move,
    normalize_angle,
)
from app.services.conversation import notify_owner
from app.services.reports import apply_owner_decision
from app.vision.compare import compare_inspection

logger = logging.getLogger(__name__)
router = APIRouter(tags=["inspections"])

UPLOAD_ROOT = os.path.abspath("uploads")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


@router.post("/bookings/{booking_id}/inspections/{kind}/photos")
async def upload_inspection_photo(
    booking_id: int,
    kind: str,
    angle: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _bot: bool = Depends(verify_bot_key),
):
    """
    Upload a vehicle inspection photo for a specific angle (multipart: angle + file).
    Validates image type and size, saves to uploads/{booking_id}/{kind}/{angle}.jpg,
    and replaces on re-upload while updating taken_at.
    """
    kind_clean = kind.strip().lower()
    if kind_clean not in ("pickup", "return"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Inspection kind must be either 'pickup' or 'return'.",
        )

    angle_clean = normalize_angle(angle)
    if angle_clean not in REQUIRED_INSPECTION_ANGLES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid angle '{angle}'. Allowed angles: {REQUIRED_INSPECTION_ANGLES}",
        )

    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Booking #{booking_id} not found.",
        )

    # Validate file extension / MIME type
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS and not (file.content_type or "").startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image format. Allowed formats: {sorted(list(ALLOWED_EXTENSIONS))}",
        )

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File size exceeds maximum limit of 15MB.",
        )

    # Save to uploads/{booking_id}/{kind}/{angle}.jpg
    dest_dir = os.path.join(UPLOAD_ROOT, str(booking_id), kind_clean)
    os.makedirs(dest_dir, exist_ok=True)
    dest_path = os.path.join(dest_dir, f"{angle_clean}.jpg")

    with open(dest_path, "wb") as f:
        f.write(contents)

    # Database record: find or create Inspection
    inspection = (
        db.query(Inspection)
        .filter(Inspection.booking_id == booking_id, Inspection.kind == kind_clean)
        .first()
    )
    if not inspection:
        inspection = Inspection(booking_id=booking_id, kind=kind_clean)
        db.add(inspection)
        db.commit()
        db.refresh(inspection)

    # Replace on re-upload
    existing_photo = (
        db.query(InspectionPhoto)
        .filter(
            InspectionPhoto.inspection_id == inspection.id,
            InspectionPhoto.angle == angle_clean,
        )
        .first()
    )

    now = datetime.datetime.utcnow()
    rel_path = os.path.relpath(dest_path, os.getcwd()).replace("\\", "/")

    if existing_photo:
        existing_photo.file_path = rel_path
        existing_photo.taken_at = now
        photo = existing_photo
    else:
        photo = InspectionPhoto(
            inspection_id=inspection.id,
            angle=angle_clean,
            file_path=rel_path,
            taken_at=now,
        )
        db.add(photo)

    db.commit()
    db.refresh(photo)

    return {
        "id": photo.id,
        "inspection_id": inspection.id,
        "booking_id": booking_id,
        "kind": kind_clean,
        "angle": angle_clean,
        "file_path": photo.file_path,
        "taken_at": photo.taken_at,
    }


@router.get("/bookings/{booking_id}/inspection-status")
def get_booking_inspection_status(
    booking_id: int,
    db: Session = Depends(get_db),
    _bot: bool = Depends(verify_bot_key),
):
    """List uploaded and missing inspection angles per kind (pickup and return)."""
    booking = db.query(Booking).filter(Booking.id == booking_id).first()
    if not booking:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Booking #{booking_id} not found.",
        )

    status_data = get_inspection_status(db, booking_id)
    return {
        "booking_id": booking_id,
        "pickup": status_data["pickup"],
        "return": status_data["return"],
    }


@router.post("/bookings/{booking_id}/compare")
def compare_booking_inspections(
    booking_id: int,
    db: Session = Depends(get_db),
    _bot: bool = Depends(verify_bot_key),
):
    """
    Pairs pickup and return photos by angle, calls compare_inspection,
    saves highlighted images under uploads/{id}/report/, creates a DamageReport,
    and moves booking to under_review.
    
    If photo_quality_ok is false for any angle, returns which angle needs a retake
    instead of finalising.
    """
    with booking_log_context(booking_id):
        booking = db.query(Booking).filter(Booking.id == booking_id).first()
        if not booking:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Booking #{booking_id} not found.",
            )

        insp_status = get_inspection_status(db, booking_id)
        if not insp_status["pickup"]["complete"] or not insp_status["return"]["complete"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Both pickup and return inspections must be complete. "
                    f"Missing pickup: {insp_status['pickup']['missing']}, "
                    f"Missing return: {insp_status['return']['missing']}"
                ),
            )

        # Gather photo paths by angle
        pickup_insp = (
            db.query(Inspection)
            .filter(Inspection.booking_id == booking_id, Inspection.kind == "pickup")
            .first()
        )
        return_insp = (
            db.query(Inspection)
            .filter(Inspection.booking_id == booking_id, Inspection.kind == "return")
            .first()
        )

        pickup_map = {normalize_angle(p.angle): p.file_path for p in pickup_insp.photos}
        return_map = {normalize_angle(p.angle): p.file_path for p in return_insp.photos}

        pairs = []
        missing_files = []
        for angle in REQUIRED_INSPECTION_ANGLES:
            p_path = pickup_map[angle]
            r_path = return_map[angle]
            if not os.path.exists(p_path) or not os.path.exists(r_path):
                missing_files.append(angle)
            pairs.append((angle, p_path, r_path))

        if missing_files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Inspection photo files missing on disk for angles: {missing_files}",
            )

        report_dir = os.path.join(UPLOAD_ROOT, str(booking_id), "report")
        os.makedirs(report_dir, exist_ok=True)

        # Run vision comparison pipeline
        compare_res = compare_inspection(pairs, highlight_out_dir=report_dir)

        if any(a.get("llm_error") for a in compare_res["angles"]):
            logger.error("Vision LLM provider error or timeout during compare endpoint")
            notify_owner(
                db=db,
                kind="llm_error",
                payload={"booking_id": booking_id, "error": "Vision LLM provider error or timeout"},
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vision referee temporarily unavailable. Shop owner notified; please retry shortly.",
            )

        # Check photo quality
        retake_angles = [
            a["angle"]
            for a in compare_res["angles"]
            if not a.get("photo_quality_ok", True)
        ]
        if retake_angles:
            logger.info("Retake required for angles=%s", retake_angles)
            return {
                "status": "retake_required",
                "message": f"Photo quality insufficient for {len(retake_angles)} angle(s). Retake required.",
                "retake_angles": retake_angles,
                "angles": compare_res["angles"],
            }

        # If photo quality is ok, record DamageReport and move status
        existing_report = (
            db.query(DamageReport).filter(DamageReport.booking_id == booking_id).first()
        )
        findings_json = json.dumps(compare_res["angles"])

        if existing_report:
            existing_report.findings_json = findings_json
            existing_report.confidence = compare_res["overall_confidence"]
            existing_report.owner_decision = "pending"
            report = existing_report
        else:
            report = DamageReport(
                booking_id=booking_id,
                findings_json=findings_json,
                confidence=compare_res["overall_confidence"],
                owner_decision="pending",
                damage_charge=0.0,
            )
            db.add(report)

        # Move booking to under_review via move()
        move(booking, "under_review", db=db)
        db.commit()
        db.refresh(booking)
        db.refresh(report)
        logger.info("Comparison completed (damage=%s, confidence=%.2f)", compare_res["overall_new_damage"], compare_res["overall_confidence"])

        return {
            "status": "under_review",
            "booking_id": booking_id,
            "damage_report_id": report.id,
            "overall_new_damage": compare_res["overall_new_damage"],
            "overall_confidence": compare_res["overall_confidence"],
            "angles": compare_res["angles"],
        }


@router.post("/reports/{report_id}/decision", response_model=DecisionResponse)
def record_damage_decision(
    report_id: int,
    payload: DecisionRequest,
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
):
    """
    Owner approval or dismissal of referee damage findings.
    Confirm damage accepts an approved damage charge; Dismiss sets charge to 0.
    Generates final PDF invoice and moves booking to 'closed'.
    """
    try:
        report = apply_owner_decision(
            db=db,
            report_id=report_id,
            decision=payload.decision,
            damage_charge=payload.damage_charge or 0.0,
            deposit_action=payload.deposit_action,
        )
        booking = db.query(Booking).filter(Booking.id == report.booking_id).first()
        return DecisionResponse(
            status="success",
            report_id=report.id,
            booking_id=report.booking_id,
            decision=report.owner_decision,
            damage_charge=report.damage_charge or 0.0,
            booking_status=booking.status if booking else "closed",
            deposit_resolution=getattr(booking, "deposit_resolution", "none") if booking else "none",
            deposit_deducted=float(getattr(booking, "deposit_deducted", 0.0) or 0.0) if booking else 0.0,
            deposit_refunded=float(getattr(booking, "deposit_refunded", 0.0) or 0.0) if booking else 0.0,
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(ve),
        )


@router.get("/files/{file_path:path}")
def serve_upload_file(
    file_path: str,
    token: Optional[str] = Query(None, description="Public report token"),
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
):
    """
    Serve uploaded inspection and diff photos only to the owner or through a valid report token.
    Prevents path traversal attacks.
    """
    # 1. Normalize and resolve path
    norm_path = os.path.normpath(file_path).replace("\\", "/")
    # Prevent path traversal
    if ".." in norm_path or norm_path.startswith("/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file path.",
        )

    # Path can be "uploads/..." or "{booking_id}/..."
    if norm_path.startswith("uploads/"):
        target_path = os.path.abspath(norm_path)
    else:
        target_path = os.path.join(UPLOAD_ROOT, norm_path)

    # Check that target_path is within UPLOAD_ROOT
    if not target_path.startswith(UPLOAD_ROOT):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access forbidden outside uploads directory.",
        )

    if not os.path.exists(target_path) or not os.path.isfile(target_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested file not found.",
        )

    # 2. Authorization check: owner JWT OR valid report token
    is_authorized = False

    # Check owner authorization if header present
    if authorization and authorization.startswith("Bearer "):
        jwt_token = authorization[7:].strip()
        try:
            payload = decode_access_token(jwt_token)
            owner_id = int(payload.get("sub"))
            owner = db.query(Owner).filter(Owner.id == owner_id).first()
            if owner:
                is_authorized = True
        except Exception:
            is_authorized = False

    # Check report token if not authorized via owner
    if not is_authorized and token:
        booking = db.query(Booking).filter(Booking.report_token == token.strip()).first()
        if booking and is_report_token_valid(booking, token):
            # File must belong to this booking (e.g. uploads/{booking_id}/...)
            rel = os.path.relpath(target_path, UPLOAD_ROOT).replace("\\", "/")
            if rel.startswith(f"{booking.id}/"):
                is_authorized = True

    if not is_authorized:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access denied. Owner authentication or a valid report token for this booking is required.",
        )

    return FileResponse(target_path)
