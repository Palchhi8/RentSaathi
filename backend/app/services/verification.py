"""Customer verification service: strict Gemini extraction, deterministic checks, pHash, and retention."""
import datetime
from difflib import SequenceMatcher
import hashlib
import json
import logging
import os
import re
import secrets
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image
from sqlalchemy.orm import Session

from app.llm_client import LLMCallExhaustedError, generate_content_with_resilience
from app.models import Booking, CustomerProfile, VerificationDoc
from app.routers.settings import get_or_create_settings

logger = logging.getLogger(__name__)

PRIVATE_VERIFICATION_ROOT = os.path.abspath("private_verification")
MAX_ATTEMPTS_PER_STEP = 3

FRONT_EXTRACTION_PROMPT = (
    "Inspect this uploaded image carefully for the FRONT side of a driving licence.\n"
    "Do NOT perform face matching or biometric identification.\n"
    "Return strictly valid JSON with this exact schema:\n"
    '{"is_driving_licence": bool, "side": "front|back|unknown", "readable": bool, '
    '"glare_or_blur": bool, "full_card_in_frame": bool, "name": str|null, '
    '"licence_number": str|null, "dob": "YYYY-MM-DD"|null, "expiry": "YYYY-MM-DD"|null, '
    '"issue_state": str|null, "vehicle_classes": [str], '
    '"looks_like_screen_or_photocopy": bool, "signs_of_tampering": bool, '
    '"confidence": float, "reason": str}'
)

BACK_EXTRACTION_PROMPT = (
    "Inspect this uploaded image carefully for the BACK side of a driving licence.\n"
    "Do NOT perform face matching or biometric identification.\n"
    "Return strictly valid JSON with the front schema plus class_validity_table rows visible on the back:\n"
    '{"is_driving_licence": bool, "side": "front|back|unknown", "readable": bool, '
    '"glare_or_blur": bool, "full_card_in_frame": bool, "name": str|null, '
    '"licence_number": str|null, "dob": "YYYY-MM-DD"|null, "expiry": "YYYY-MM-DD"|null, '
    '"issue_state": str|null, "vehicle_classes": [str], '
    '"class_validity_table": [{"vehicle_class": str, "valid_from": str|null, "valid_till": str|null}], '
    '"looks_like_screen_or_photocopy": bool, "signs_of_tampering": bool, '
    '"confidence": float, "reason": str}'
)

SELFIE_EXTRACTION_PROMPT = (
    "Inspect this selfie uploaded for rental KYC verification. "
    "The customer should be holding their driving licence card and a paper with a handwritten verification code.\n"
    "Do NOT perform biometric face matching.\n"
    "Return strictly valid JSON with this exact schema:\n"
    '{"person_visible": bool, "licence_card_visible": bool, '
    '"licence_number_readable": bool, "licence_number": str|null, '
    '"code_on_paper_visible": bool, "code_read": str|null, '
    '"confidence": float, "reason": str}'
)


def normalize_licence_alnum(licence_number: Optional[str]) -> str:
    if not licence_number:
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(licence_number).strip().upper())


def hash_licence_number(licence_number: Optional[str]) -> Optional[str]:
    """Normalize and SHA-256 hash a driving licence number (never store/log raw full number)."""
    norm = normalize_licence_alnum(licence_number)
    if not norm:
        return None
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_licence_last4(licence_number: Optional[str]) -> Optional[str]:
    norm = normalize_licence_alnum(licence_number)
    if not norm:
        return None
    return norm[-4:]


def mask_licence_display(last4: Optional[str]) -> Optional[str]:
    return f"****{last4}" if last4 else None


def parse_date_flexible(raw_date: Optional[str]) -> Optional[datetime.date]:
    """Parse common date formats (YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY) cleanly."""
    if not raw_date:
        return None
    val = str(raw_date).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y"):
        try:
            return datetime.datetime.strptime(val, fmt).date()
        except ValueError:
            continue
    return None


def compute_age(dob: datetime.date, today: datetime.date) -> int:
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))


def generate_selfie_code() -> str:
    """Generate a clear 6-character code avoiding confusing O/0/I/1 characters."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(alphabet) for _ in range(6))


def compute_perceptual_hash(image_path: str) -> Optional[str]:
    """Compute a 64-bit dHash hex string for duplicate/reused image detection."""
    try:
        with Image.open(image_path) as img:
            gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = list(gray.getdata())
        bits = 0
        for row in range(8):
            offset = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
        return f"{bits:016x}"
    except Exception as e:
        logger.warning("Failed to compute perceptual hash for %s: %s", image_path, e)
        return None


def phash_hamming_distance(hash_a: Optional[str], hash_b: Optional[str]) -> int:
    if not hash_a or not hash_b:
        return 64
    try:
        return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()
    except ValueError:
        return 64


def _strip_json_fences(raw_text: str) -> str:
    text = (raw_text or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def _parse_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
    return None


def _call_gemini_json(kind: str, image_path: str) -> str:
    """Call shared resilient Gemini helper for front, back, or selfie extraction."""
    prompts = {
        "front": FRONT_EXTRACTION_PROMPT,
        "back": BACK_EXTRACTION_PROMPT,
        "selfie": SELFIE_EXTRACTION_PROMPT,
    }
    prompt = prompts[kind]
    with Image.open(image_path) as img:
        response = generate_content_with_resilience(contents=[prompt, img])
    return response.text or ""


def extract_verification_json(kind: str, image_path: str) -> Dict[str, Any]:
    """Run Gemini vision extraction for front, back, or selfie and normalize schema."""
    if not os.path.exists(image_path):
        return {"error": "file_missing", "reason": "Uploaded verification file missing on disk."}

    try:
        raw = _call_gemini_json(kind, image_path)
        data = _parse_json_dict(raw) or {}
    except (LLMCallExhaustedError, Exception) as e:
        logger.warning("Gemini extraction failed for kind=%s: %s", kind, e)
        data = {"reason": "Vision extraction unavailable"}

    if kind in ("front", "back"):
        raw_classes = data.get("vehicle_classes") or []
        classes = [str(c).strip().upper() for c in raw_classes if str(c).strip()] if isinstance(raw_classes, list) else []
        norm: Dict[str, Any] = {
            "is_driving_licence": bool(data.get("is_driving_licence", False)),
            "side": str(data.get("side") or "unknown").strip().lower(),
            "readable": bool(data.get("readable", False)),
            "glare_or_blur": bool(data.get("glare_or_blur", True)),
            "full_card_in_frame": bool(data.get("full_card_in_frame", False)),
            "name": str(data["name"]).strip() if data.get("name") else None,
            "licence_number": str(data["licence_number"]).strip() if data.get("licence_number") else None,
            "dob": str(data["dob"]).strip() if data.get("dob") else None,
            "expiry": str(data["expiry"]).strip() if data.get("expiry") else None,
            "issue_state": str(data["issue_state"]).strip() if data.get("issue_state") else None,
            "vehicle_classes": classes,
            "looks_like_screen_or_photocopy": bool(data.get("looks_like_screen_or_photocopy", False)),
            "signs_of_tampering": bool(data.get("signs_of_tampering", False)),
            "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.0) or 0.0))),
            "reason": str(data.get("reason") or "").strip(),
        }
        if kind == "back":
            table = data.get("class_validity_table") or []
            cleaned_table = []
            if isinstance(table, list):
                for row in table:
                    if isinstance(row, dict):
                        vc = str(row.get("vehicle_class") or row.get("class") or "").strip().upper()
                        if vc:
                            cleaned_table.append({
                                "vehicle_class": vc,
                                "valid_from": str(row.get("valid_from") or "").strip() or None,
                                "valid_till": str(row.get("valid_till") or row.get("expiry") or "").strip() or None,
                            })
            norm["class_validity_table"] = cleaned_table
        return norm

    # selfie schema
    return {
        "person_visible": bool(data.get("person_visible", False)),
        "licence_card_visible": bool(data.get("licence_card_visible", False)),
        "licence_number_readable": bool(data.get("licence_number_readable", False)),
        "licence_number": str(data["licence_number"]).strip() if data.get("licence_number") else None,
        "code_on_paper_visible": bool(data.get("code_on_paper_visible", False)),
        "code_read": str(data["code_read"]).strip() if data.get("code_read") else None,
        "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.0) or 0.0))),
        "reason": str(data.get("reason") or "").strip(),
    }


def _sanitized_doc_payload(extracted: Dict[str, Any], raw_num: Optional[str]) -> Dict[str, Any]:
    """Strip plain licence_number before persisting or returning API JSON."""
    payload = dict(extracted)
    last4 = extract_licence_last4(raw_num)
    lhash = hash_licence_number(raw_num)
    payload.pop("licence_number", None)
    payload["licence_last4"] = last4
    payload["licence_masked"] = mask_licence_display(last4)
    if lhash:
        payload["licence_number_hash"] = lhash
    return payload


def _get_allowed_vehicle_classes(db: Session) -> List[str]:
    shop_settings = get_or_create_settings(db)
    raw = getattr(shop_settings, "allowed_vehicle_classes", "[]") or "[]"
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else list(raw)
        return [str(x).strip().upper() for x in parsed if str(x).strip()]
    except Exception:
        return []


def _fuzzy_name_matches(expected_name: Optional[str], extracted_name: Optional[str]) -> bool:
    if not expected_name or not extracted_name:
        return True
    exp_clean = expected_name.strip().lower()
    if exp_clean in ("customer", "unknown", "guest"):
        return True
    ext_clean = extracted_name.strip().lower()
    exp_tokens = {t for t in re.findall(r"[a-z]+", exp_clean) if len(t) >= 2}
    ext_tokens = {t for t in re.findall(r"[a-z]+", ext_clean) if len(t) >= 2}
    if not exp_tokens or not ext_tokens:
        return True
    if exp_tokens <= ext_tokens or ext_tokens <= exp_tokens:
        return True
    if len(exp_tokens & ext_tokens) >= min(len(exp_tokens), len(ext_tokens)):
        return True
    ratio = SequenceMatcher(None, " ".join(sorted(exp_tokens)), " ".join(sorted(ext_tokens))).ratio()
    return ratio >= 0.72


def _loose_licence_format_ok(licence_number: Optional[str]) -> bool:
    if not licence_number:
        return False
    cleaned = str(licence_number).strip().upper()
    # Loose format: 6 to 26 alphanumeric/separator characters containing both letters & digits
    return bool(
        re.match(r"^[A-Z0-9][A-Z0-9\-\s/]{4,24}[A-Z0-9]$", cleaned)
        and re.search(r"[A-Z]", cleaned)
        and re.search(r"[0-9]", cleaned)
    )


def _find_reused_image_profiles(db: Session, profile_id: int, phash: Optional[str]) -> List[int]:
    if not phash:
        return []
    others = (
        db.query(VerificationDoc)
        .filter(
            VerificationDoc.profile_id != profile_id,
            VerificationDoc.image_phash.is_not(None),
        )
        .all()
    )
    matched_profiles: List[int] = []
    for d in others:
        if phash_hamming_distance(phash, d.image_phash) <= 4:
            matched_profiles.append(d.profile_id)
    return sorted(set(matched_profiles))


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
            checks_json="[]",
            vehicle_classes_json="[]",
            step_attempts=0,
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


def get_profile_checks(profile: CustomerProfile) -> List[Dict[str, str]]:
    try:
        data = json.loads(profile.checks_json or "[]")
        return [x for x in data if isinstance(x, dict)] if isinstance(data, list) else []
    except Exception:
        return []


def _append_profile_checks(
    profile: CustomerProfile,
    step: str,
    checks: List[Dict[str, str]],
) -> None:
    existing = [c for c in get_profile_checks(profile) if c.get("step") != step]
    for c in checks:
        entry = dict(c)
        entry["step"] = step
        existing.append(entry)
    profile.checks_json = json.dumps(existing)


def _has_passed_doc(db: Session, profile_id: int, kind: str) -> bool:
    docs = (
        db.query(VerificationDoc)
        .filter(VerificationDoc.profile_id == profile_id, VerificationDoc.kind == kind)
        .order_by(VerificationDoc.id.desc())
        .all()
    )
    for d in docs:
        try:
            payload = json.loads(d.extracted_json or "{}")
            if payload.get("passed") is True:
                return True
        except Exception:
            continue
    return False


def is_verification_submitted(db: Session, profile: Optional[CustomerProfile]) -> bool:
    """Check whether phone, front DL, back DL, selfie with code, and terms acceptance are all completed."""
    if not profile or profile.status == "blocked":
        return False
    if profile.status == "owner_approved" and profile.terms_accepted_at:
        return True
    if not profile.phone or not profile.terms_accepted_at:
        return False
    return (
        _has_passed_doc(db, profile.id, "front")
        and _has_passed_doc(db, profile.id, "back")
        and _has_passed_doc(db, profile.id, "selfie")
    )


def get_next_verification_step(db: Session, profile: CustomerProfile) -> Optional[str]:
    """Determine the next missing onboarding verification step for a customer."""
    if profile.status == "blocked" or profile.verification_step == "needs_review":
        return profile.verification_step
    if not profile.phone:
        return "awaiting_phone"
    if not _has_passed_doc(db, profile.id, "front"):
        return "awaiting_front"
    if not _has_passed_doc(db, profile.id, "back"):
        return "awaiting_back"
    if not _has_passed_doc(db, profile.id, "selfie"):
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
    if kind_clean not in ("front", "back", "selfie"):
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


def _expected_customer_name(db: Session, profile: CustomerProfile, explicit_name: Optional[str]) -> Optional[str]:
    if explicit_name and explicit_name.strip():
        return explicit_name.strip()
    if profile.full_name and profile.full_name.strip():
        return profile.full_name.strip()
    latest = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == profile.channel,
            Booking.customer_chat_id == profile.chat_id,
        )
        .order_by(Booking.id.desc())
        .first()
    )
    return latest.customer_name if latest else None


def localize_rejection_message(
    lang: str,
    step: str,
    failures: List[Tuple[str, str]],
    attempt: int,
    max_attempts: int = MAX_ATTEMPTS_PER_STEP,
) -> str:
    """Format exact rejection reason(s) and fix instructions in customer's language."""
    reasons_text = "\n".join(f"• {msg}" for _, msg in failures)
    if lang == "hindi":
        return (
            f"यह फोटो स्वीकार नहीं की जा सकी (प्रयास {attempt}/{max_attempts}):\n"
            f"{reasons_text}\n\n"
            f"कृपया ऊपर बताए अनुसार स्पष्ट फोटो दोबारा भेजें।"
        )
    if lang == "hinglish":
        return (
            f"Yeh photo accept nahi ho saki (Attempt {attempt}/{max_attempts}):\n"
            f"{reasons_text}\n\n"
            f"Kripya upar bataye gaye tarike se clear photo dobara bhejein."
        )
    return (
        f"We couldn't accept that photo (Attempt {attempt}/{max_attempts}):\n"
        f"{reasons_text}\n\n"
        f"Please retake and send a clearer photo following the instructions above."
    )


def localize_escalation_message(lang: str) -> str:
    if lang == "hindi":
        return (
            "लगातार 3 बार सत्यापन फोटो असफल होने के कारण आपकी प्रोफ़ाइल को मैन्युअल समीक्षा के लिए "
            "चिह्नित कर दिया गया है और आपकी फ़ोटो दुकान के मालिक को भेज दी गई हैं।"
        )
    if lang == "hinglish":
        return (
            "3 failed attempts ke baad aapki verification manual owner review ke liye bhej di gayi hai. "
            "Shop owner ko aapki photos ke saath notify kar diya gaya hai."
        )
    return (
        "Verification could not be completed automatically after 3 attempts. "
        "Your profile has been marked for manual review and the shop owner has been notified with your photos."
    )


def _failure_message(code: str, step: str, allowed_classes: Optional[List[str]] = None) -> str:
    if code == "not_a_licence":
        return "The uploaded image does not appear to be a valid driving licence. Please photograph your actual driving licence card."
    if code == "wrong_side":
        expected = "front side" if step == "front" else "back side"
        return f"Wrong side uploaded: please upload the {expected} of your driving licence."
    if code == "unreadable":
        return "Text on the driving licence is unreadable. Hold the camera steady in bright, even light and try again."
    if code == "glare_or_blur":
        return "Glare or blur detected on the card. Turn off camera flash, avoid reflections, and take a sharp photo."
    if code == "cropped":
        return "The full driving licence card is not visible inside the frame. Place the card on a flat surface so all 4 corners are visible."
    if code == "expired":
        return "Your driving licence appears expired. Please provide a valid, non-expired driving licence."
    if code == "minor":
        return "Rider must be at least 18 years old based on the date of birth on the driving licence."
    if code == "vehicle_class_not_allowed":
        req = ", ".join(allowed_classes or [])
        return f"Your licence vehicle classes do not cover the required classes ({req}). Please upload a valid licence covering an eligible class."
    if code == "no_person":
        return "Your face/person is not clearly visible in the selfie. Stand in good light so you, the card, and the code are all visible."
    if code == "no_licence_card":
        return "Your driving licence card is not clearly visible in the selfie. Hold the card up next to you facing the camera."
    if code == "wrong_selfie_code":
        return "The handwritten paper code was missing or did not match the code issued for this check. Write the exact code clearly on paper and hold it in frame."
    if code == "selfie_licence_mismatch":
        return "The licence number visible in the selfie is unreadable or does not match the front driving licence photo."
    return "Photo check failed. Please retake and send a clearer image."


def validate_verification_upload(
    db: Session,
    profile: CustomerProfile,
    kind: str,
    file_path: str,
    lang: str = "english",
    expected_name: Optional[str] = None,
    today: Optional[datetime.date] = None,
) -> Dict[str, Any]:
    """
    Run strict Gemini extraction + deterministic Python validation for 'front', 'back', or 'selfie'.
    Returns dict with keys: passed (bool), escalated (bool), flags (list), checks (list),
    message (str), doc (VerificationDoc).
    Never logs or persists plain full licence numbers.
    """
    ref_today = today or datetime.date.today()
    phash = compute_perceptual_hash(file_path)
    extracted = extract_verification_json(kind, file_path)
    allowed_classes = _get_allowed_vehicle_classes(db)

    raw_num = extracted.get("licence_number")
    licence_hash = hash_licence_number(raw_num)
    last4 = extract_licence_last4(raw_num)

    checks: List[Dict[str, str]] = []
    failures: List[Tuple[str, str]] = []
    soft_flags: List[str] = []

    def add_check(name: str, status_val: str, reason: str, hard_code: Optional[str] = None, soft_flag: Optional[str] = None) -> None:
        checks.append({"check": name, "status": status_val, "reason": reason})
        if status_val == "fail" and hard_code:
            failures.append((hard_code, reason))
        elif status_val == "warn" and soft_flag:
            soft_flags.append(soft_flag)

    # Check image reuse across OTHER profiles on any upload step
    reused_ids = _find_reused_image_profiles(db, profile.id, phash)
    if reused_ids:
        add_check(
            "image_reuse",
            "warn",
            f"Perceptual image hash matches another customer profile ({reused_ids}).",
            soft_flag="reused_image",
        )
    else:
        add_check("image_reuse", "pass", "No cross-profile image reuse detected.")

    if kind in ("front", "back"):
        # Hard deterministic checks
        if not extracted.get("is_driving_licence"):
            add_check("is_driving_licence", "fail", _failure_message("not_a_licence", kind), hard_code="not_a_licence")
        else:
            add_check("is_driving_licence", "pass", "Image shows a driving licence.")

        expected_side = kind
        actual_side = extracted.get("side", "unknown")
        if actual_side != expected_side:
            add_check("card_side", "fail", _failure_message("wrong_side", kind), hard_code="wrong_side")
        else:
            add_check("card_side", "pass", f"Correct card side ({expected_side}).")

        if not extracted.get("readable"):
            add_check("readable", "fail", _failure_message("unreadable", kind), hard_code="unreadable")
        else:
            add_check("readable", "pass", "Licence details are readable.")

        if extracted.get("glare_or_blur"):
            add_check("glare_or_blur", "fail", _failure_message("glare_or_blur", kind), hard_code="glare_or_blur")
        else:
            add_check("glare_or_blur", "pass", "No significant glare or blur.")

        if not extracted.get("full_card_in_frame"):
            add_check("full_card_in_frame", "fail", _failure_message("cropped", kind), hard_code="cropped")
        else:
            add_check("full_card_in_frame", "pass", "Full card visible in frame.")

        # Expiry check (from expiry and/or back class_validity_table)
        parsed_expiries: List[datetime.date] = []
        direct_exp = parse_date_flexible(extracted.get("expiry"))
        if direct_exp:
            parsed_expiries.append(direct_exp)
        if kind == "back":
            for row in extracted.get("class_validity_table") or []:
                vt = parse_date_flexible(row.get("valid_till"))
                if vt:
                    parsed_expiries.append(vt)

        if parsed_expiries:
            max_expiry = max(parsed_expiries)
            if max_expiry <= ref_today:
                add_check("expiry", "fail", _failure_message("expired", kind), hard_code="expired")
            else:
                add_check("expiry", "pass", f"Valid expiry ({max_expiry.isoformat()}).")
        elif kind == "back" and not profile.licence_expiry:
            add_check("expiry", "warn", "Expiry date not visible on front or back; flagged for owner review.", soft_flag="missing_expiry")

        # Age >= 18 check
        parsed_dob = parse_date_flexible(extracted.get("dob")) or profile.dob
        if parsed_dob:
            age = compute_age(parsed_dob, ref_today)
            if age < 18:
                add_check("age_18_plus", "fail", _failure_message("minor", kind), hard_code="minor")
            else:
                add_check("age_18_plus", "pass", f"Age verified >= 18 ({age} years).")

        # Vehicle class check against Settings.allowed_vehicle_classes
        prior_classes: List[str] = []
        try:
            prior_classes = json.loads(profile.vehicle_classes_json or "[]")
        except Exception:
            prior_classes = []
        table_classes = [r["vehicle_class"] for r in (extracted.get("class_validity_table") or []) if r.get("vehicle_class")]
        combined_classes = list(dict.fromkeys(prior_classes + (extracted.get("vehicle_classes") or []) + table_classes))

        if not allowed_classes:
            add_check(
                "vehicle_classes",
                "warn",
                "Shop allowed_vehicle_classes setting is empty; flagged for owner review.",
                soft_flag="allowed_classes_unconfigured",
            )
        elif combined_classes:
            allowed_set = set(allowed_classes)
            if not (set(combined_classes) & allowed_set):
                add_check(
                    "vehicle_classes",
                    "fail",
                    _failure_message("vehicle_class_not_allowed", kind, allowed_classes),
                    hard_code="vehicle_class_not_allowed",
                )
            else:
                add_check("vehicle_classes", "pass", f"Matched allowed class ({', '.join(combined_classes)}).")
        elif kind == "back":
            add_check(
                "vehicle_classes",
                "warn",
                "No vehicle classes could be read from front or back; flagged for owner review.",
                soft_flag="vehicle_classes_unreadable",
            )

        # Soft flags (NEVER reject)
        if extracted.get("looks_like_screen_or_photocopy"):
            add_check("screen_or_photocopy", "warn", "Image looks like a screen photo or photocopy.", soft_flag="screen_or_photocopy")
        else:
            add_check("screen_or_photocopy", "pass", "Appears to be a physical card photo.")

        if extracted.get("signs_of_tampering"):
            add_check("tampering_signs", "warn", "Possible signs of tampering detected.", soft_flag="tampering_signs")
        else:
            add_check("tampering_signs", "pass", "No tampering signs reported.")

        if kind == "front":
            # Loose format flag (never reject)
            if raw_num and _loose_licence_format_ok(raw_num):
                add_check("licence_format", "pass", f"Licence format looks valid (****{last4}).")
            else:
                add_check("licence_format", "warn", "Licence number format irregular or missing; flagged only.", soft_flag="licence_format")

            # Name fuzzy match (soft flag)
            exp_name = _expected_customer_name(db, profile, expected_name)
            ext_name = extracted.get("name")
            if _fuzzy_name_matches(exp_name, ext_name):
                add_check("name_match", "pass", "Extracted name matches customer name.")
            else:
                add_check(
                    "name_match",
                    "warn",
                    f"Extracted name '{ext_name}' does not match '{exp_name}'.",
                    soft_flag="name_mismatch",
                )

            # Duplicate licence hash + blocked profile match
            if licence_hash:
                dup_profiles = (
                    db.query(CustomerProfile)
                    .filter(
                        CustomerProfile.licence_number_hash == licence_hash,
                        CustomerProfile.id != profile.id,
                    )
                    .all()
                )
                if dup_profiles:
                    add_check("duplicate_licence", "warn", "Same licence hash found on another profile.", soft_flag="duplicate_licence_hash")
                else:
                    add_check("duplicate_licence", "pass", "Licence hash is unique to this profile.")

                if profile.status == "blocked" or any(p.status == "blocked" for p in dup_profiles):
                    add_check("blocked_match", "warn", "Matches a blocked customer profile.", soft_flag="blocked_profile")
            elif profile.status == "blocked":
                add_check("blocked_match", "warn", "Current profile is blocked.", soft_flag="blocked_profile")

    else:
        # Selfie deterministic validation
        if not extracted.get("person_visible"):
            add_check("person_visible", "fail", _failure_message("no_person", kind), hard_code="no_person")
        else:
            add_check("person_visible", "pass", "Person visible in selfie.")

        if not extracted.get("licence_card_visible"):
            add_check("licence_card_visible", "fail", _failure_message("no_licence_card", kind), hard_code="no_licence_card")
        else:
            add_check("licence_card_visible", "pass", "Licence card visible in selfie.")

        expected_code = normalize_licence_alnum(profile.selfie_code)
        read_code = normalize_licence_alnum(extracted.get("code_read"))
        if not extracted.get("code_on_paper_visible") or not read_code or (expected_code and read_code != expected_code):
            add_check(
                "selfie_code_match",
                "fail",
                _failure_message("wrong_selfie_code", kind),
                hard_code="wrong_selfie_code",
            )
        else:
            add_check("selfie_code_match", "pass", f"Paper verification code '{expected_code}' matched.")

        if profile.licence_number_hash:
            if not extracted.get("licence_number_readable") or not licence_hash or licence_hash != profile.licence_number_hash:
                add_check(
                    "selfie_licence_match",
                    "fail",
                    _failure_message("selfie_licence_mismatch", kind),
                    hard_code="selfie_licence_mismatch",
                )
            else:
                add_check(
                    "selfie_licence_match",
                    "pass",
                    f"Selfie licence number matches front card (****{last4}).",
                )

    passed = len(failures) == 0

    # Sanitize payload so plain full licence number is NEVER stored or logged
    doc_payload = _sanitized_doc_payload(extracted, raw_num)
    doc_payload["passed"] = passed
    doc_payload["checks"] = checks
    doc_payload["flags"] = list(dict.fromkeys(soft_flags))
    if kind == "selfie":
        doc_payload["expected_code"] = profile.selfie_code
        doc_payload["code_read"] = extracted.get("code_read")

    doc = VerificationDoc(
        profile_id=profile.id,
        kind=kind,
        file_path=file_path,
        image_phash=phash,
        extracted_json=json.dumps(doc_payload),
    )
    db.add(doc)

    # Update profile fields & check history
    _append_profile_checks(profile, kind, checks)
    existing_flags = get_profile_flags(profile)
    merged_flags = list(dict.fromkeys(existing_flags + soft_flags))
    profile.flags_json = json.dumps(merged_flags)

    if kind in ("front", "back") and passed:
        if licence_hash and not profile.licence_number_hash:
            profile.licence_number_hash = licence_hash
            profile.licence_last4 = last4
        exp_d = parse_date_flexible(extracted.get("expiry"))
        if not exp_d and kind == "back":
            dates = [parse_date_flexible(r.get("valid_till")) for r in (extracted.get("class_validity_table") or [])]
            valid_dates = [d for d in dates if d is not None]
            exp_d = max(valid_dates) if valid_dates else None
        if exp_d:
            profile.licence_expiry = exp_d
        dob_d = parse_date_flexible(extracted.get("dob"))
        if dob_d:
            profile.dob = dob_d
        if extracted.get("issue_state"):
            profile.issue_state = extracted["issue_state"]
        if kind == "front" and extracted.get("name") and not profile.full_name:
            profile.full_name = extracted["name"]

        prior_cls = []
        try:
            prior_cls = json.loads(profile.vehicle_classes_json or "[]")
        except Exception:
            prior_cls = []
        tbl_cls = [r["vehicle_class"] for r in (extracted.get("class_validity_table") or []) if r.get("vehicle_class")]
        all_cls = list(dict.fromkeys(prior_cls + (extracted.get("vehicle_classes") or []) + tbl_cls))
        profile.vehicle_classes_json = json.dumps(all_cls)

    if soft_flags and profile.status not in ("blocked", "owner_approved"):
        profile.status = "flagged"

    escalated = False
    if passed:
        profile.step_attempts = 0
        message = ""
    else:
        profile.step_attempts = int(profile.step_attempts or 0) + 1
        if profile.step_attempts >= MAX_ATTEMPTS_PER_STEP:
            escalated = True
            profile.verification_step = "needs_review"
            if profile.status != "blocked":
                profile.status = "needs_review"
            message = localize_escalation_message(lang)
        else:
            message = localize_rejection_message(lang, kind, failures, profile.step_attempts)

    db.commit()
    db.refresh(doc)
    db.refresh(profile)

    return {
        "passed": passed,
        "escalated": escalated,
        "flags": soft_flags,
        "checks": checks,
        "failures": failures,
        "message": message,
        "doc": doc,
    }


def purge_expired_verification_docs(
    db: Session,
    now: Optional[datetime.datetime] = None,
) -> int:
    """Delete verification image files older than Settings.id_retention_days and mark records."""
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
