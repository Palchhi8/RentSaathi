"""Customer verification service: private ID storage, Gemini extraction, flagging, and retention purge."""
import datetime
import hashlib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image
from sqlalchemy.orm import Session

from app.llm_client import LLMCallExhaustedError, generate_content_with_resilience
from app.models import Booking, CustomerProfile, VerificationDoc
from app.routers.settings import get_or_create_settings

logger = logging.getLogger(__name__)

PRIVATE_VERIFICATION_ROOT = os.path.abspath("private_verification")

LICENCE_EXTRACTION_PROMPT = (
    "You are extracting fields from a customer's driving licence photo for a rental shop verification check. "
    "Do NOT perform face matching or biometric comparison. "
    "Extract only visible text details and assess photo legibility. "
    "Output strictly valid JSON matching this schema:\n"
    '{"readable": bool, "photo_quality_ok": bool, "full_name": str or null, '
    '"licence_number": str or null, "expiry_date": "YYYY-MM-DD" or null, '
    '"vehicle_class": str or null, "notes": str}'
)


def hash_licence_number(licence_number: Optional[str]) -> Optional[str]:
    """Normalize and SHA-256 hash a driving licence number."""
    if not licence_number:
        return None
    normalized = re.sub(r"[^A-Z0-9]", "", str(licence_number).strip().upper())
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_expiry_date(raw_date: Optional[str]) -> Optional[datetime.date]:
    """Parse common date formats (YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY) cleanly."""
    if not raw_date:
        return None
    val = str(raw_date).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.datetime.strptime(val, fmt).date()
        except ValueError:
            continue
    return None


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def _parse_licence_json(raw_text: str) -> Dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    data: Optional[Dict[str, Any]] = None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            data = parsed
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None

    if not data:
        return {
            "readable": False,
            "photo_quality_ok": False,
            "full_name": None,
            "licence_number": None,
            "expiry_date": None,
            "vehicle_class": None,
            "notes": "Could not parse licence fields from image.",
        }

    return {
        "readable": bool(data.get("readable", True)),
        "photo_quality_ok": bool(data.get("photo_quality_ok", True)),
        "full_name": str(data["full_name"]).strip() if data.get("full_name") else None,
        "licence_number": str(data["licence_number"]).strip() if data.get("licence_number") else None,
        "expiry_date": str(data["expiry_date"]).strip() if data.get("expiry_date") else None,
        "vehicle_class": str(data["vehicle_class"]).strip() if data.get("vehicle_class") else None,
        "notes": str(data.get("notes") or "").strip(),
    }


def _call_licence_vision(image_path: str) -> str:
    """Invoke shared Gemini helper to extract licence fields (no face matching)."""
    with Image.open(image_path) as img:
        response = generate_content_with_resilience(
            contents=[LICENCE_EXTRACTION_PROMPT, img],
        )
    return response.text or ""


def extract_licence_details(image_path: str) -> Dict[str, Any]:
    """Read name, licence number, expiry, vehicle class, and photo quality via Gemini."""
    if not os.path.exists(image_path):
        return {
            "readable": False,
            "photo_quality_ok": False,
            "full_name": None,
            "licence_number": None,
            "expiry_date": None,
            "vehicle_class": None,
            "notes": "Verification file missing on disk.",
        }
    try:
        raw = _call_licence_vision(image_path)
        return _parse_licence_json(raw)
    except LLMCallExhaustedError as e:
        logger.warning("Gemini licence extraction exhausted retries: %s", e)
        return {
            "readable": False,
            "photo_quality_ok": False,
            "full_name": None,
            "licence_number": None,
            "expiry_date": None,
            "vehicle_class": None,
            "notes": f"LLM extraction failed: {e}",
        }
    except Exception as e:
        logger.warning("Unexpected licence extraction error: %s", e)
        return {
            "readable": False,
            "photo_quality_ok": False,
            "full_name": None,
            "licence_number": None,
            "expiry_date": None,
            "vehicle_class": None,
            "notes": f"Extraction error: {e}",
        }


def get_or_create_customer_profile(
    db: Session,
    channel: str,
    chat_id: str,
    full_name: Optional[str] = None,
) -> CustomerProfile:
    """Fetch or create a CustomerProfile keyed by (channel, chat_id)."""
    ch = channel.strip().lower()
    cid = str(chat_id).strip()
    profile = (
        db.query(CustomerProfile)
        .filter(CustomerProfile.channel == ch, CustomerProfile.chat_id == cid)
        .first()
    )
    if not profile:
        clean_name = full_name.strip() if full_name and full_name.strip() else None
        profile = CustomerProfile(
            channel=ch,
            chat_id=cid,
            full_name=clean_name,
            status="needs_review",
            notes="",
            flags_json="[]",
        )
        db.add(profile)
        db.commit()
        db.refresh(profile)
    elif full_name and full_name.strip() and not profile.full_name:
        profile.full_name = full_name.strip()
        db.commit()
        db.refresh(profile)
    return profile


def is_customer_blocked(db: Session, channel: str, chat_id: str) -> bool:
    """Return True if a CustomerProfile exists for (channel, chat_id) with status='blocked'."""
    profile = (
        db.query(CustomerProfile)
        .filter(
            CustomerProfile.channel == channel.strip().lower(),
            CustomerProfile.chat_id == str(chat_id).strip(),
        )
        .first()
    )
    return bool(profile and profile.status == "blocked")


def get_profile_flags(profile: CustomerProfile) -> List[str]:
    try:
        data = json.loads(profile.flags_json or "[]")
        return [str(x) for x in data] if isinstance(data, list) else []
    except Exception:
        return []


def is_verification_submitted(db: Session, profile: Optional[CustomerProfile]) -> bool:
    """Check whether phone, licence doc, selfie doc, and rental terms acceptance are all present."""
    if not profile or profile.status == "blocked":
        return False
    if not profile.phone or not profile.terms_accepted_at:
        return False
    if profile.status == "verified":
        return True
    has_licence = (
        db.query(VerificationDoc)
        .filter(VerificationDoc.profile_id == profile.id, VerificationDoc.kind == "licence")
        .first()
        is not None
    )
    has_selfie = (
        db.query(VerificationDoc)
        .filter(VerificationDoc.profile_id == profile.id, VerificationDoc.kind == "selfie")
        .first()
        is not None
    )
    return has_licence and has_selfie


def get_next_verification_step(db: Session, profile: CustomerProfile) -> Optional[str]:
    """Determine the next missing onboarding verification step for a customer."""
    if not profile.phone:
        return "awaiting_phone"
    has_licence = (
        db.query(VerificationDoc)
        .filter(VerificationDoc.profile_id == profile.id, VerificationDoc.kind == "licence")
        .first()
        is not None
    )
    if not has_licence:
        return "awaiting_licence"
    has_selfie = (
        db.query(VerificationDoc)
        .filter(VerificationDoc.profile_id == profile.id, VerificationDoc.kind == "selfie")
        .first()
        is not None
    )
    if not has_selfie:
        return "awaiting_selfie"
    if not profile.terms_accepted_at:
        return "awaiting_terms"
    return None


def save_private_verification_file(
    profile_id: int,
    kind: str,
    photo_data: Union[str, bytes],
) -> str:
    """Save a verification image inside PRIVATE_VERIFICATION_ROOT (never served via /files)."""
    kind_clean = kind.strip().lower()
    if kind_clean not in ("licence", "selfie"):
        raise ValueError(f"Unsupported verification doc kind: {kind}")

    dest_dir = os.path.join(PRIVATE_VERIFICATION_ROOT, str(profile_id))
    os.makedirs(dest_dir, exist_ok=True)
    ts = datetime.datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    dest_path = os.path.abspath(os.path.join(dest_dir, f"{kind_clean}_{ts}.jpg"))
    if not dest_path.startswith(os.path.abspath(PRIVATE_VERIFICATION_ROOT)):
        raise ValueError("Invalid verification storage path.")

    if isinstance(photo_data, bytes):
        with open(dest_path, "wb") as f:
            f.write(photo_data)
    elif isinstance(photo_data, str) and os.path.exists(photo_data):
        with open(photo_data, "rb") as src, open(dest_path, "wb") as dst:
            dst.write(src.read())
    else:
        raise ValueError("Invalid verification photo data.")

    return dest_path


def _names_conflict(expected_name: Optional[str], extracted_name: Optional[str]) -> bool:
    if not expected_name or not extracted_name:
        return False
    exp_clean = expected_name.strip().lower()
    if exp_clean in ("customer", "unknown", "guest"):
        return False
    exp_tokens = {t for t in re.findall(r"[a-z]+", exp_clean) if len(t) >= 2}
    ext_tokens = {t for t in re.findall(r"[a-z]+", extracted_name.strip().lower()) if len(t) >= 2}
    if not exp_tokens or not ext_tokens:
        return False
    return len(exp_tokens & ext_tokens) == 0


def evaluate_and_record_licence(
    db: Session,
    profile: CustomerProfile,
    file_path: str,
    expected_name: Optional[str] = None,
    today: Optional[datetime.date] = None,
) -> Tuple[VerificationDoc, Dict[str, Any], List[str]]:
    """
    Run Gemini extraction on a driving licence image, compute all verification flags
    (never auto-rejecting), update CustomerProfile, and persist VerificationDoc.
    """
    extracted = extract_licence_details(file_path)
    licence_hash = hash_licence_number(extracted.get("licence_number"))
    expiry_date = parse_expiry_date(extracted.get("expiry_date"))
    ref_today = today or datetime.date.today()

    # Use expected booking/profile name before updating full_name from extraction
    name_to_compare = expected_name or profile.full_name
    if not name_to_compare:
        latest_booking = (
            db.query(Booking)
            .filter(
                Booking.customer_channel == profile.channel,
                Booking.customer_chat_id == profile.chat_id,
            )
            .order_by(Booking.id.desc())
            .first()
        )
        if latest_booking:
            name_to_compare = latest_booking.customer_name

    flags: List[str] = []

    if (
        not extracted.get("readable", False)
        or not extracted.get("photo_quality_ok", False)
        or not extracted.get("licence_number")
    ):
        flags.append("unreadable")

    if expiry_date is not None and expiry_date < ref_today:
        flags.append("expired")

    if _names_conflict(name_to_compare, extracted.get("full_name")):
        flags.append("name_mismatch")

    other_profiles: List[CustomerProfile] = []
    if licence_hash:
        other_profiles = (
            db.query(CustomerProfile)
            .filter(
                CustomerProfile.licence_number_hash == licence_hash,
                CustomerProfile.id != profile.id,
            )
            .all()
        )
        if other_profiles:
            flags.append("duplicate_licence_hash")

    if profile.status == "blocked" or any(p.status == "blocked" for p in other_profiles):
        flags.append("blocked_profile")

    # Preserve order while deduplicating
    flags = list(dict.fromkeys(flags))

    if licence_hash:
        profile.licence_number_hash = licence_hash
    if expiry_date is not None:
        profile.licence_expiry = expiry_date
    if not profile.full_name and extracted.get("full_name"):
        profile.full_name = extracted["full_name"]

    existing_flags = get_profile_flags(profile)
    merged_flags = list(dict.fromkeys(existing_flags + flags))
    profile.flags_json = json.dumps(merged_flags)

    if profile.status != "blocked":
        if merged_flags:
            profile.status = "flagged"
        elif profile.status != "verified":
            profile.status = "needs_review"

    if flags:
        flag_note = f"[{ref_today.isoformat()}] Auto-flags: {', '.join(flags)}"
        profile.notes = f"{profile.notes}\n{flag_note}".strip() if profile.notes else flag_note

    payload = dict(extracted)
    payload["flags"] = flags
    payload["licence_number_hash"] = licence_hash

    doc = VerificationDoc(
        profile_id=profile.id,
        kind="licence",
        file_path=file_path,
        extracted_json=json.dumps(payload),
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    db.refresh(profile)

    return doc, payload, flags


def purge_expired_verification_docs(
    db: Session,
    now: Optional[datetime.datetime] = None,
) -> int:
    """
    Delete verification image files older than Settings.id_retention_days
    and mark their VerificationDoc rows cleanly.
    """
    shop_settings = get_or_create_settings(db)
    retention_days = max(1, int(shop_settings.id_retention_days or 30))
    current_time = now or datetime.datetime.utcnow()
    cutoff = current_time - datetime.timedelta(days=retention_days)

    expired_docs = (
        db.query(VerificationDoc)
        .filter(
            VerificationDoc.retention_deleted_at.is_(None),
            VerificationDoc.created_at < cutoff,
        )
        .all()
    )

    deleted_count = 0
    for doc in expired_docs:
        path = doc.file_path
        if path and os.path.exists(path) and os.path.isfile(path):
            try:
                os.remove(path)
            except Exception as e:
                logger.warning("Failed to delete expired verification file %s: %s", path, e)
        doc.file_path = None
        doc.retention_deleted_at = current_time
        deleted_count += 1

    if deleted_count > 0:
        db.commit()
        logger.info("Purged %d expired verification document(s) older than %d days.", deleted_count, retention_days)

    return deleted_count
