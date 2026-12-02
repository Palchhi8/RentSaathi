"""Agent conversational execution loop with BookingDraft slot-filling,
argument validation, tool-call leak output filter, deterministic HTML templates,
and structured turn debug logging.
"""
import asyncio
import datetime
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.templates import (
    render_availability_html,
    render_booking_summary_html,
    render_payment_link_html,
    sanitize_to_html,
)
from app.agent.tools import (
    TOOL_DEFINITIONS,
    tool_check_availability,
    tool_create_booking,
    tool_create_payment_link,
    tool_escalate_to_owner,
    tool_request_inspection,
)
from app.config import settings
from app.db import SessionLocal
from app.llm_client import LLMCallExhaustedError, generate_content_with_resilience
from app.logging_config import booking_log_context
from app.models import (
    Booking,
    BookingDraft,
    ChatState,
    CustomerProfile,
    DailyLLMUsage,
    Message,
    Setting,
    ToolExecution,
    Vehicle,
)
from app.routers.settings import get_or_create_settings
from app.services.bookings import find_available, get_inspection_status

logger = logging.getLogger(__name__)

MAX_STEPS = 5
HISTORY_LIMIT = 12

KNOWN_TOOL_NAMES = (
    "check_availability",
    "create_booking",
    "create_payment_link",
    "request_inspection",
    "escalate_to_owner",
)

HINGLISH_MARKERS = {
    "chahiye", "chaahiye", "kitne", "kitna", "kitni", "din", "tarikh", "kaunsi",
    "kaunsa", "kya", "hai", "hain", "karna", "karo", "karein", "batao", "bata",
    "bhai", "yaar", "aapka", "aapko", "mujhe", "mera", "meri", "milega", "milegi",
    "sasta", "kam", "theek", "accha", "zaroor", "nahi", "haan", "kab", "kahan",
    "kyun", "kaise", "tak", "tk", "liye", "lena", "dena", "kiraya", "bhejo",
    "dedo", "dejiye", "krna", "btao", "kro", "chahiye?",
}

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

# Patterns identifying transient/error/alert text that must NOT pollute assistant history
DISALLOWED_HISTORY_PREFIXES = (
    "[Tool Call:",
    "[Tool Result:",
    "[LLM_ERROR]",
    "Sorry, I am having trouble connecting right now.",
    "We have reached our daily conversation limit",
    "We have reached our daily message capacity",
    "Namaste! We have reached our daily conversation limit",
    "I encountered a temporary error:",
)


class ToolCallResult:
    def __init__(self, name: str, args: Dict[str, Any], call_id: Optional[str] = None):
        self.name = name
        self.args = args
        self.call_id = call_id or name


class LLMTurnResponse:
    def __init__(
        self,
        text: Optional[str] = None,
        tool_calls: Optional[List[ToolCallResult]] = None,
        is_error: bool = False,
        error_detail: Optional[str] = None,
        retry_count: int = 0,
        raw_model_content: Optional[Any] = None,
    ):
        self.text = text
        self.tool_calls = tool_calls or []
        self.is_error = is_error
        self.error_detail = error_detail
        self.retry_count = retry_count
        self.raw_model_content = raw_model_content


# --- Output Filter for Leaked Tool Calls / Raw JSON ---

def is_leaked_tool_or_json_text(text: str) -> bool:
    """
    Detect any leaked tool-call markers, function-call syntax, or raw JSON in assistant text
    so it is never sent to customers.
    """
    raw = (text or "").strip()
    if not raw:
        return False

    lower = raw.lower()
    if "[tool call" in lower or "tool_call" in lower or "[tool result" in lower:
        return True

    # Function-call-like patterns e.g. create_booking({...}) or tool_foo(...)
    for tname in KNOWN_TOOL_NAMES:
        if re.search(rf"\b{re.escape(tname)}\s*\(", lower):
            return True
    if re.search(r"\b[a-z_]{3,}\s*\(\s*\{", lower):
        return True

    # Raw JSON object or JSON array
    stripped = raw
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                return True
        except Exception:
            pass

    if re.search(r'"(?:vehicle_id|start_date|end_date|customer_name|booking_id)"\s*:', raw):
        return True

    return False


# --- Language Detection & ChatState Helpers ---

def detect_explicit_language_request(text: str) -> Optional[str]:
    """Detect if the user explicitly asked the bot to switch/use a specific language."""
    lower = (text or "").strip().lower()
    if not lower:
        return None

    for lang in ("english", "hindi", "hinglish"):
        patterns = (
            rf"\b(?:speak|reply|talk|chat|respond|answer|write|switch|use|only)\b.*\b{lang}\b",
            rf"\bin\s+{lang}\b",
            rf"\b{lang}\s+(?:please|pls|me|mein|only)\b",
        )
        if any(re.search(p, lower) for p in patterns):
            return lang
    return None


def detect_message_language(text: str) -> str:
    """Detect language of the customer's message: 'hindi', 'hinglish', or 'english'."""
    if not text:
        return "english"
    if re.search(r"[\u0900-\u097F]", text):
        return "hindi"

    tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if tokens & HINGLISH_MARKERS:
        return "hinglish"
    return "english"


def get_or_create_chat_state(db: Session, channel: str, chat_id: str) -> ChatState:
    """Retrieve or create ChatState row for (channel, chat_id)."""
    c_clean = channel.strip().lower()
    cid_clean = str(chat_id).strip()
    state = (
        db.query(ChatState)
        .filter(ChatState.channel == c_clean, ChatState.chat_id == cid_clean)
        .first()
    )
    if not state:
        state = ChatState(channel=c_clean, chat_id=cid_clean, language_preference=None)
        db.add(state)
        db.commit()
        db.refresh(state)
    return state


# --- BookingDraft Slot-Filling & Validation Helpers ---

def get_or_create_booking_draft(db: Session, channel: str, chat_id: str) -> BookingDraft:
    """Retrieve or create per-chat BookingDraft slot-filling state."""
    c_clean = channel.strip().lower()
    cid_clean = str(chat_id).strip()
    draft = (
        db.query(BookingDraft)
        .filter(BookingDraft.channel == c_clean, BookingDraft.chat_id == cid_clean)
        .first()
    )
    if not draft:
        draft = BookingDraft(
            channel=c_clean,
            chat_id=cid_clean,
            confirmed=False,
            candidate_vehicle_ids_json="[]",
        )
        db.add(draft)
        db.commit()
        db.refresh(draft)
    return draft


def clear_booking_draft(db: Session, draft: BookingDraft) -> None:
    """Reset booking slots after booking creation or /new."""
    draft.vehicle_type = None
    draft.vehicle_id = None
    draft.start_date = None
    draft.end_date = None
    draft.customer_name = None
    draft.confirmed = False
    draft.candidate_vehicle_ids_json = "[]"
    db.commit()


def _get_candidate_vehicle_ids(db: Session, draft: BookingDraft) -> List[int]:
    """Return all vehicle IDs offered by check_availability in this conversation."""
    ids: List[int] = []
    try:
        parsed = json.loads(draft.candidate_vehicle_ids_json or "[]")
        if isinstance(parsed, list):
            ids.extend(int(x) for x in parsed if str(x).isdigit())
    except Exception:
        pass

    # Also include any unconsumed/recent check_availability tool executions for this chat
    rows = (
        db.query(ToolExecution)
        .filter(
            ToolExecution.channel == draft.channel,
            ToolExecution.chat_id == draft.chat_id,
            ToolExecution.tool_name == "check_availability",
        )
        .order_by(ToolExecution.id.desc())
        .limit(5)
        .all()
    )
    for row in rows:
        try:
            res = json.loads(row.result_json or "{}")
            for v in res.get("vehicles") or []:
                vid = int(v.get("vehicle_id", 0))
                if vid > 0 and vid not in ids:
                    ids.append(vid)
        except Exception:
            continue
    return list(dict.fromkeys(ids))


def name_matches_customer_messages(customer_name: str, user_messages: List[str]) -> bool:
    """
    Validate that customer_name appears in the customer's own messages.
    Allows case-insensitive/punctuation differences, NEVER allows an altered spelling
    (e.g. 'Palchhi Jainok' when customer typed 'Palchhi Jain').
    """
    cleaned = (customer_name or "").strip()
    if not cleaned or cleaned.lower() in ("customer", "guest", "user", "unknown"):
        return False

    name_tokens = [t.lower() for t in re.findall(r"[^\W_]+", cleaned) if t]
    if not name_tokens:
        return False

    user_tokens: set = set()
    for msg in user_messages:
        for tok in re.findall(r"[^\W_]+", (msg or "").lower()):
            if tok:
                user_tokens.add(tok)

    return all(tok in user_tokens for tok in name_tokens)


def validate_booking_tool_args(
    db: Session,
    channel: str,
    chat_id: str,
    args: Dict[str, Any],
    draft: BookingDraft,
    today: Optional[datetime.date] = None,
) -> Optional[str]:
    """
    Strictly validate create_booking tool arguments before touching Booking table:
    - customer_name must appear accurately in customer's own messages
    - vehicle_id must have been returned by check_availability in this conversation
    - start_date and end_date must be valid YYYY-MM-DD and in the future (>= today)
    Returns None if valid, or a descriptive error reason string on failure.
    """
    ref_today = today or datetime.date.today()

    c_name = str(args.get("customer_name") or "").strip()
    user_rows = (
        db.query(Message)
        .filter(
            Message.channel == channel,
            Message.chat_id == chat_id,
            Message.role == "user",
        )
        .order_by(Message.id.asc())
        .all()
    )
    user_msgs = [r.content for r in user_rows if r.content]
    if not name_matches_customer_messages(c_name, user_msgs):
        return (
            f"Validation blocked: customer_name '{c_name}' was not provided with this exact spelling "
            "in the customer's own messages. Ask the customer for their exact name."
        )

    try:
        vid = int(args.get("vehicle_id", 0))
    except (ValueError, TypeError):
        vid = 0

    candidate_ids = _get_candidate_vehicle_ids(db, draft)
    if vid <= 0 or vid not in candidate_ids:
        return (
            f"Validation blocked: vehicle_id={vid} was not returned by check_availability in this conversation. "
            "Call check_availability first or ask the customer which vehicle they want."
        )

    try:
        start_d = datetime.date.fromisoformat(str(args.get("start_date", "")).strip())
        end_d = datetime.date.fromisoformat(str(args.get("end_date", "")).strip())
    except ValueError:
        return "Validation blocked: invalid start_date or end_date format. Ask customer for exact dates (YYYY-MM-DD)."

    if start_d < ref_today:
        return (
            f"Validation blocked: start_date ({start_d}) is in the past relative to {ref_today}. "
            "Ask customer for valid future dates."
        )
    if start_d >= end_d:
        return "Validation blocked: start_date must be strictly before end_date. Ask customer to clarify dates."

    return None


def _extract_date_range_hint(text: str) -> Optional[Tuple[datetime.date, datetime.date]]:
    """Best-effort extraction of dates explicitly mentioned in customer text."""
    today = datetime.date.today()
    lower = (text or "").lower()

    # 1. Explicit ISO dates (YYYY-MM-DD)
    iso_matches = re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", lower)
    if len(iso_matches) >= 2:
        try:
            d1 = datetime.date.fromisoformat(iso_matches[0])
            d2 = datetime.date.fromisoformat(iso_matches[1])
            if d1 < d2:
                return d1, d2
        except ValueError:
            pass

    # 2. Day + Month pairs (e.g. "3 dec to 6 dec")
    dm_matches = re.findall(
        r"\b(\d{1,2})\s+(jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)\b",
        lower,
    )
    if len(dm_matches) >= 2:
        try:
            d1_day, d1_mon = int(dm_matches[0][0]), MONTH_MAP[dm_matches[0][1]]
            d2_day, d2_mon = int(dm_matches[1][0]), MONTH_MAP[dm_matches[1][1]]
            y1 = today.year
            d1 = datetime.date(y1, d1_mon, d1_day)
            if d1 < today - datetime.timedelta(days=30):
                d1 = datetime.date(y1 + 1, d1_mon, d1_day)
            d2 = datetime.date(d1.year, d2_mon, d2_day)
            if d2 <= d1:
                d2 = datetime.date(d1.year + 1, d2_mon, d2_day)
            if d1 < d2:
                return d1, d2
        except ValueError:
            pass

    return None


def _update_draft_from_user_text(db: Session, draft: BookingDraft, user_text: str) -> None:
    """Fill draft slots ONLY from explicit mentions in customer's own message."""
    lower = (user_text or "").strip().lower()
    active_vehicles = db.query(Vehicle).filter(Vehicle.active.is_(True)).all()
    types = {v.type.lower() for v in active_vehicles if v.type}

    if "scooter" in types and any(w in lower for w in ("scooter", "scooty", "activa", "jupiter")):
        draft.vehicle_type = "scooter"
    elif "bike" in types and any(w in lower for w in ("bike", "motorcycle", "bullet", "java", "royal enfield")):
        draft.vehicle_type = "bike"

    # Match explicit vehicle model name if mentioned uniquely
    for v in active_vehicles:
        if v.name.lower() in lower:
            draft.vehicle_type = v.type
            if not draft.vehicle_id:
                draft.vehicle_id = v.id
            break

    date_hint = _extract_date_range_hint(user_text)
    if date_hint:
        s_d, e_d = date_hint
        if s_d >= datetime.date.today() and s_d < e_d:
            draft.start_date = s_d
            draft.end_date = e_d
            draft.confirmed = False

    db.commit()


def _record_availability_on_draft(
    db: Session,
    draft: BookingDraft,
    args: Dict[str, Any],
    result: Dict[str, Any],
) -> None:
    """Record availability candidates on BookingDraft (never inventing slots)."""
    if result.get("error"):
        return
    try:
        s_d = datetime.date.fromisoformat(str(result.get("start_date", "")))
        e_d = datetime.date.fromisoformat(str(result.get("end_date", "")))
        if s_d >= datetime.date.today() and s_d < e_d:
            draft.start_date = s_d
            draft.end_date = e_d
    except ValueError:
        pass

    if result.get("vehicle_type"):
        draft.vehicle_type = str(result["vehicle_type"]).strip().lower()

    vehicles = result.get("vehicles") or []
    candidate_ids = [int(v["vehicle_id"]) for v in vehicles if v.get("vehicle_id")]
    existing = _get_candidate_vehicle_ids(db, draft)
    merged = list(dict.fromkeys(candidate_ids + existing))
    draft.candidate_vehicle_ids_json = json.dumps(merged)

    if len(candidate_ids) == 1:
        draft.vehicle_id = candidate_ids[0]
    elif draft.vehicle_id and candidate_ids and draft.vehicle_id not in candidate_ids:
        draft.vehicle_id = None
        draft.confirmed = False

    db.commit()


def _next_step_for_booking(db: Session, booking: Booking) -> str:
    """Human-readable next required step for an active booking."""
    st = booking.status
    if st in ("inquiry", "quoted"):
        return "advance payment pending"
    if st == "advance_paid":
        return "owner verification approval / confirmation pending"
    if st == "confirmed":
        insp = get_inspection_status(db, booking.id)["pickup"]
        return f"pickup inspection photos pending ({len(insp['uploaded'])}/5 uploaded)"
    if st == "picked_up":
        insp = get_inspection_status(db, booking.id)["return"]
        return f"return inspection photos pending ({len(insp['uploaded'])}/5 uploaded)"
    if st == "returned":
        return "AI damage comparison pending"
    if st == "under_review":
        return "owner damage review pending"
    return st


def build_state_context_block(
    db: Session,
    channel: str,
    chat_id: str,
    user_text: str,
    detected_lang: str,
    explicit_preference: Optional[str],
) -> str:
    """Build live database state context block injected into the model prompt at start of turn."""
    effective_lang = explicit_preference or detected_lang
    lines: List[str] = [
        "=== LIVE DATABASE & CHAT STATE CONTEXT ===",
        f"Latest message language detected: {detected_lang}",
        f"Stored explicit language preference: {explicit_preference or 'none'}",
        f"MANDATORY REPLY LANGUAGE: {effective_lang}. NEVER use a language the customer has not used or requested.",
        "IMPORTANT: A request for a new rental is ALWAYS a NEW booking even if an older booking is active.",
        "IMPORTANT: Answer the actual question or request in the customer's LATEST message directly.",
        "IMPORTANT: If unsure what the customer wants, ask ONE short clarifying question. Never guess.",
    ]

    # BookingDraft slot state
    draft = get_or_create_booking_draft(db, channel, chat_id)
    candidate_ids = _get_candidate_vehicle_ids(db, draft)
    lines.append(
        "Current BookingDraft slots: "
        f"vehicle_type={draft.vehicle_type or 'MISSING'}, "
        f"vehicle_id={draft.vehicle_id or 'MISSING'}, "
        f"start_date={draft.start_date or 'MISSING'}, "
        f"end_date={draft.end_date or 'MISSING'}, "
        f"customer_name={draft.customer_name or 'MISSING'}, "
        f"confirmed={draft.confirmed}, "
        f"available_vehicle_ids_from_db={candidate_ids}"
    )

    active_bookings = (
        db.query(Booking)
        .filter(
            Booking.customer_channel == channel,
            Booking.customer_chat_id == chat_id,
            Booking.status.notin_(["closed", "cancelled"]),
        )
        .order_by(Booking.id.desc())
        .all()
    )
    if active_bookings:
        lines.append("Customer active bookings:")
        for b in active_bookings:
            v_name = b.vehicle.name if b.vehicle else f"Vehicle #{b.vehicle_id}"
            v_type = b.vehicle.type if b.vehicle else "two-wheeler"
            next_step = _next_step_for_booking(db, b)
            lines.append(
                f"  - Booking #{b.id}: {v_name} ({v_type}), {b.start_date} to {b.end_date}, "
                f"status={b.status}, next_required_step={next_step}"
            )
    else:
        lines.append("Customer active bookings: none")

    shop_settings = get_or_create_settings(db)
    profile = (
        db.query(CustomerProfile)
        .filter(CustomerProfile.channel == channel, CustomerProfile.chat_id == chat_id)
        .first()
    )
    if profile and profile.status == "blocked":
        lines.append("Customer verification status: BLOCKED (must NOT create bookings or confirm rentals).")
    elif getattr(shop_settings, "verification_required", False):
        lines.append(
            f"Customer verification required=True, profile_status={profile.status if profile else 'needs_review'}, "
            f"step={profile.verification_step if profile else 'awaiting_phone'}"
        )
    if getattr(shop_settings, "deposit_amount", 0.0) > 0:
        lines.append(f"Shop refundable security deposit per booking: ₹{float(shop_settings.deposit_amount):.2f}")

    active_vehicles = db.query(Vehicle).filter(Vehicle.active.is_(True)).all()
    distinct_types = sorted({v.type for v in active_vehicles if v.type})
    if distinct_types:
        lines.append(f"Fleet active vehicle types in DB: {', '.join(distinct_types)}")
    else:
        lines.append("Fleet active vehicle types in DB: none configured")

    date_hint = _extract_date_range_hint(user_text)
    if date_hint and distinct_types:
        s_date, e_date = date_hint
        avail_summary = []
        for vt in distinct_types:
            free = find_available(db, vt, s_date, e_date)
            if free:
                names = ", ".join(f"{v.name} (id={v.id}, ₹{v.price_per_day}/day)" for v in free)
                avail_summary.append(f"{vt}: {names}")
        if avail_summary:
            lines.append(f"Available vehicles for {s_date} to {e_date}: {'; '.join(avail_summary)}")
        else:
            lines.append(f"Available vehicles for {s_date} to {e_date}: NONE available across all types")

    return "\n".join(lines)


def _needs_tool_for_query(user_text: str) -> bool:
    """Return True when customer message asks about booking, availability, or pricing."""
    lower = (user_text or "").strip().lower()
    if detect_explicit_language_request(lower) and len(lower.split()) <= 6:
        return False
    query_keywords = (
        "available", "availability", "price", "rate", "cost", "rent", "kiraya",
        "kitne", "kitna", "book", "reserve", "scooter", "bike", "activa", "jupiter",
        "royal enfield", "java", "chahiye", "milega", "milegi", "dates", "tarikh",
    )
    return any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in query_keywords)


def _is_disallowed_history_message(content: str) -> bool:
    """Filter out raw tool outputs, leaked tool text, error messages, and alerts from assistant history."""
    stripped = (content or "").strip()
    if not stripped:
        return True
    if any(stripped.startswith(prefix) for prefix in DISALLOWED_HISTORY_PREFIXES):
        return True
    return is_leaked_tool_or_json_text(stripped)


def _load_sanitized_history(
    db: Session, channel: str, chat_id: str, limit: int = HISTORY_LIMIT
) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """Load up to the last `limit` plain-text user/assistant messages trimmed on message boundaries."""
    rows = (
        db.query(Message)
        .filter(
            Message.channel == channel,
            Message.chat_id == chat_id,
            Message.role.in_(("user", "assistant")),
        )
        .order_by(Message.id.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()

    sanitized: List[Dict[str, str]] = []
    prev_assistant_text: Optional[str] = None
    for idx, row in enumerate(rows):
        content = (row.content or "").strip()
        if not content or _is_disallowed_history_message(content):
            continue
        if row.role == "assistant":
            if sanitized and sanitized[-1]["role"] == "assistant" and sanitized[-1]["content"] == content:
                continue
            if idx < len(rows) - 1:
                prev_assistant_text = content
            sanitized.append({"role": "assistant", "content": content})
        elif row.role == "user":
            sanitized.append({"role": "user", "content": content})

    return sanitized, prev_assistant_text


def _get_daily_usage(db: Session) -> DailyLLMUsage:
    """Get or create today's usage row for rate limiting."""
    today = datetime.date.today()
    usage = db.query(DailyLLMUsage).filter(DailyLLMUsage.usage_date == today).first()
    if not usage:
        usage = DailyLLMUsage(usage_date=today, call_count=0)
        db.add(usage)
        db.commit()
        db.refresh(usage)
    return usage


def _execute_tool(
    name: str,
    args: Dict[str, Any],
    channel: str,
    chat_id: str,
    db: Session,
    adapter: Optional[Any] = None,
) -> Dict[str, Any]:
    """Execute a tool with defensive argument routing and error handling."""
    try:
        if name == "check_availability":
            return tool_check_availability(
                db=db,
                vehicle_type=str(args.get("vehicle_type", "scooter")),
                start_date=str(args.get("start_date", "")),
                end_date=str(args.get("end_date", "")),
            )
        elif name == "create_booking":
            return tool_create_booking(
                db=db,
                vehicle_id=int(args.get("vehicle_id", 0)),
                customer_name=str(args.get("customer_name", "")),
                start_date=str(args.get("start_date", "")),
                end_date=str(args.get("end_date", "")),
                channel=channel,
                chat_id=chat_id,
            )
        elif name == "create_payment_link":
            return tool_create_payment_link(
                db=db,
                booking_id=int(args.get("booking_id", 0)),
            )
        elif name == "request_inspection":
            return tool_request_inspection(
                db=db,
                booking_id=int(args.get("booking_id", 0)),
                kind=str(args.get("kind", "pickup")),
            )
        elif name == "escalate_to_owner":
            return tool_escalate_to_owner(
                db=db,
                channel=channel,
                chat_id=chat_id,
                reason=str(args.get("reason", "Customer inquiry")),
                suggested_reply=str(args.get("suggested_reply", "")),
                adapter=adapter,
            )
        else:
            return {"error": f"Unknown tool name '{name}'."}
    except Exception as e:
        logger.exception("Error executing tool %s: %s", name, str(e))
        return {"error": f"Tool execution failed: {str(e)}"}


def _extract_language_from_messages(messages: List[Dict[str, Any]]) -> str:
    """Resolve effective language from system state block or latest user message."""
    for m in messages:
        if m.get("role") == "system":
            match = re.search(
                r"MANDATORY REPLY LANGUAGE:\s*(english|hindi|hinglish)",
                str(m.get("content", "")),
                re.IGNORECASE,
            )
            if match:
                return match.group(1).lower()
    user_texts = [
        str(m.get("content", ""))
        for m in messages
        if m.get("role") == "user" and not str(m.get("content", "")).startswith(("[Tool Result:", "SYSTEM NOTE:"))
    ]
    return detect_message_language(user_texts[-1] if user_texts else "")


def _describe_sdk_part(part: Any) -> Dict[str, Any]:
    """Summarize an SDK Content part's type and metadata for diagnostic logging without secrets."""
    info: Dict[str, Any] = {}
    if getattr(part, "function_call", None) is not None:
        fc = part.function_call
        info["type"] = "function_call"
        info["name"] = getattr(fc, "name", None)
        info["has_thought_signature"] = bool(getattr(part, "thought_signature", None))
    elif getattr(part, "function_response", None) is not None:
        fr = part.function_response
        info["type"] = "function_response"
        info["name"] = getattr(fr, "name", None)
    elif getattr(part, "thought", False):
        info["type"] = "thought"
        info["has_thought_signature"] = bool(getattr(part, "thought_signature", None))
    elif getattr(part, "text", None) is not None:
        info["type"] = "text"
        info["length"] = len(str(part.text))
    else:
        info["type"] = type(part).__name__
    return info


def _summarize_contents_structure(gemini_contents: List[Any]) -> List[Dict[str, Any]]:
    """Return roles and part-type metadata across contents without logging secrets or user data."""
    summary: List[Dict[str, Any]] = []
    for idx, item in enumerate(gemini_contents):
        parts = getattr(item, "parts", None) or []
        summary.append(
            {
                "index": idx,
                "role": getattr(item, "role", None),
                "parts": [_describe_sdk_part(p) for p in parts],
            }
        )
    return summary


def _is_thought_signature_400_error(exc: Exception) -> bool:
    """Detect Gemini 400 errors caused by a missing thought_signature in functionCall parts."""
    msg = str(exc).lower()
    if "thought_signature" not in msg:
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return code == 400 or "400" in msg or "invalid_argument" in msg


def _build_text_only_gemini_contents(messages: List[Dict[str, Any]], types_mod: Any) -> List[Any]:
    """Build Gemini contents exclusively from sanitized plain-text user/assistant messages."""
    text_contents: List[Any] = []
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = str(m.get("content", "")).strip()
        if not content or _is_disallowed_history_message(content):
            continue
        gemini_role = "user" if role == "user" else "model"
        text_contents.append(
            types_mod.Content(
                role=gemini_role,
                parts=[types_mod.Part.from_text(text=content)],
            )
        )
    return text_contents


def _extract_llm_turn_response(response: Any) -> LLMTurnResponse:
    """Extract raw SDK Content, ordered tool calls, and text cleanly without modifying Content parts."""
    candidates = getattr(response, "candidates", None) or []
    raw_model_content = getattr(candidates[0], "content", None) if candidates else None

    tool_calls: List[ToolCallResult] = []
    fn_calls = getattr(response, "function_calls", None)
    if fn_calls:
        for fc in fn_calls:
            args_dict = dict(fc.args) if getattr(fc, "args", None) else {}
            tool_calls.append(ToolCallResult(name=fc.name, args=args_dict))
    elif raw_model_content and getattr(raw_model_content, "parts", None):
        for part in raw_model_content.parts:
            fc = getattr(part, "function_call", None)
            if fc is not None:
                args_dict = dict(fc.args) if getattr(fc, "args", None) else {}
                tool_calls.append(ToolCallResult(name=fc.name, args=args_dict))

    text = None if tool_calls else (getattr(response, "text", None) or None)
    return LLMTurnResponse(text=text, tool_calls=tool_calls, raw_model_content=raw_model_content)


def _call_llm_turn(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> LLMTurnResponse:
    """
    Call Gemini API with structured function declarations, AUTO calling mode, and temperature 0.2.
    Preserves SDK Content objects unchanged inside the current turn and builds cross-turn history
    exclusively from plain text.
    """
    if not settings.llm_api_key:
        target_lang = _extract_language_from_messages(messages)
        user_texts = [
            str(m["content"]).lower()
            for m in messages
            if m["role"] == "user" and not str(m.get("content", "")).startswith(("[Tool Result:", "SYSTEM NOTE:"))
        ]
        last_user = user_texts[-1] if user_texts else ""

        if detect_explicit_language_request(last_user) and len(last_user.split()) <= 6:
            if target_lang == "hindi":
                return LLMTurnResponse(text="ज़रूर! अब से मैं हिंदी में बात करूँगा। बताइए, आपको क्या मदद चाहिए?")
            elif target_lang == "hinglish":
                return LLMTurnResponse(text="Zaroor! Ab main Hinglish mein reply karunga. Batayein kya help chahiye?")
            return LLMTurnResponse(text="Sure! I will speak in English from now on. How can I help you with your rental?")

        if any(w in last_user for w in ("discount", "kam", "negotiat", "cheaper", "offer")):
            suggested = (
                "I have forwarded your discount request to the shop owner. They will get back to you shortly!"
                if target_lang == "english"
                else "Maine aapki discount request shop owner ko forward kar di hai. Woh jald hi aapse sampark karenge!"
            )
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="escalate_to_owner",
                        args={"reason": f"Customer requested discount: {last_user}", "suggested_reply": suggested},
                    )
                ]
            )

        if target_lang == "english":
            return LLMTurnResponse(
                text="Hello! Welcome to RentSaathi in Goa. Would you like to rent a scooter or a bike, and for which dates?"
            )
        return LLMTurnResponse(
            text="Namaste! RentSaathi mein aapka swagat hai. Aapko scooter ya bike chahiye aur kis dates ke liye?"
        )

    try:
        from google.genai import types

        function_declarations = [
            types.FunctionDeclaration(
                name=t["name"],
                description=t["description"],
                parameters=t["parameters"],
            )
            for t in tools
        ]
        gemini_tools = [types.Tool(function_declarations=function_declarations)]
        tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="AUTO")
        )

        gemini_contents: List[Any] = []
        extra_system_blocks: List[str] = []

        for m in messages:
            role = m.get("role")
            if role == "system":
                content = str(m.get("content", ""))
                if content.strip() and content.strip() != SYSTEM_PROMPT.strip():
                    extra_system_blocks.append(content.strip())
                continue

            if role == "raw_model_content":
                # Preserve exact SDK response.candidates[0].content unchanged (including thought_signature)
                raw_sdk_content = m.get("content")
                if raw_sdk_content is not None:
                    gemini_contents.append(raw_sdk_content)
                continue

            if role == "tool_responses":
                # Append all function responses after their calls in exact call order
                ordered_responses = m.get("responses") or []
                if ordered_responses:
                    resp_parts = [
                        types.Part.from_function_response(
                            name=str(resp_name),
                            response=resp_payload if isinstance(resp_payload, dict) else {"result": resp_payload},
                        )
                        for resp_name, resp_payload in ordered_responses
                    ]
                    gemini_contents.append(types.Content(role="user", parts=resp_parts))
                continue

            if role in ("user", "assistant"):
                content = str(m.get("content", "")).strip()
                if not content or _is_disallowed_history_message(content):
                    continue
                gemini_role = "user" if role == "user" else "model"
                gemini_contents.append(
                    types.Content(
                        role=gemini_role,
                        parts=[types.Part.from_text(text=content)],
                    )
                )

        state_suffix = ("\n\n" + "\n\n".join(extra_system_blocks)) if extra_system_blocks else ""
        system_with_date = (
            f"{SYSTEM_PROMPT}\n\n"
            f"CURRENT DATE: {datetime.date.today().isoformat()}. "
            f"Resolve relative dates (like 'today', 'tomorrow', '3 dec') against this date."
            f"{state_suffix}"
        )
        config = types.GenerateContentConfig(
            system_instruction=system_with_date,
            tools=gemini_tools,
            tool_config=tool_config,
            temperature=0.2,
        )

        try:
            response = generate_content_with_resilience(
                contents=gemini_contents,
                config=config,
            )
            return _extract_llm_turn_response(response)
        except Exception as call_exc:
            if _is_thought_signature_400_error(call_exc):
                structure = _summarize_contents_structure(gemini_contents)
                logger.error(
                    "Gemini 400 thought_signature error; contents structure=%s; rebuilding from text-only history for single retry",
                    json.dumps(structure),
                )
                text_only_contents = _build_text_only_gemini_contents(messages, types)
                retry_response = generate_content_with_resilience(
                    contents=text_only_contents,
                    config=config,
                )
                return _extract_llm_turn_response(retry_response)
            raise

    except LLMCallExhaustedError as e:
        logger.error("LLM provider exhausted retries (retry_count=%d): %s", e.retry_count, str(e))
        return LLMTurnResponse(
            text=None,
            is_error=True,
            error_detail=str(e),
            retry_count=e.retry_count,
        )
    except Exception as e:
        logger.exception("Unexpected LLM provider error: %s", str(e))
        return LLMTurnResponse(text=None, is_error=True, error_detail=str(e), retry_count=0)


def _language_fallback_reply(lang: str) -> str:
    """Return a clean HTML fallback clarifying question if step cap finishes without text."""
    if lang == "hindi":
        return "कृपया वाहन का प्रकार (<b>स्कूटर</b> या <b>बाइक</b>) और किराए की तारीखें बताएं ताकि मैं उपलब्धता जांच सकूं।"
    if lang == "hinglish":
        return "Kripya batayein aapko kaunsi vehicle (<b>scooter</b> ya <b>bike</b>) aur kis tarikh se kis tarikh tak chahiye?"
    return "Could you please share which vehicle type (<b>scooter</b> or <b>bike</b>) and dates you need so I can check availability for you?"


def run_turn(
    channel: str,
    chat_id: str,
    user_text: str,
    db: Optional[Session] = None,
    adapter: Optional[Any] = None,
    _meta_out: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Run one conversational turn for (channel, chat_id) with BookingDraft slot filling,
    argument validation, leaked tool-call filtering, Confirm/Change summary gating,
    deterministic HTML templates, and structured debug logging.
    """
    session = db or SessionLocal()
    close_session_at_end = db is None

    try:
        channel_clean = channel.strip().lower()
        chat_id_clean = str(chat_id).strip()
        user_text_clean = user_text.strip()

        # 1. Language detection & explicit preference persistence
        chat_state = get_or_create_chat_state(session, channel_clean, chat_id_clean)
        explicit_req = detect_explicit_language_request(user_text_clean)
        if explicit_req:
            chat_state.language_preference = explicit_req
            session.commit()
            session.refresh(chat_state)

        detected_lang = detect_message_language(user_text_clean)
        effective_lang = chat_state.language_preference or detected_lang

        # 2. Persist user message & update explicit slots on BookingDraft
        user_msg = Message(
            channel=channel_clean,
            chat_id=chat_id_clean,
            role="user",
            content=user_text_clean,
        )
        session.add(user_msg)
        session.commit()

        draft = get_or_create_booking_draft(session, channel_clean, chat_id_clean)
        _update_draft_from_user_text(session, draft, user_text_clean)

        # 3. Daily LLM cap enforcement
        shop_settings = get_or_create_settings(session)
        daily_cap = shop_settings.daily_llm_call_cap
        usage = _get_daily_usage(session)

        if usage.call_count >= daily_cap:
            cap_msg = (
                "We have reached our daily conversation limit for today. "
                "Our team has been notified and the shop owner will get back to you shortly."
                if effective_lang == "english"
                else "Namaste! We have reached our daily conversation limit for today. "
                     "Our team has been notified and the shop owner will get back to you shortly."
            )
            return cap_msg

        # 4. Build live DB state context & load clean last-12 history
        state_context = build_state_context_block(
            db=session,
            channel=channel_clean,
            chat_id=chat_id_clean,
            user_text=user_text_clean,
            detected_lang=detected_lang,
            explicit_preference=chat_state.language_preference,
        )
        sanitized_history, prev_assistant_text = _load_sanitized_history(
            session, channel_clean, chat_id_clean, limit=HISTORY_LIMIT
        )

        formatted_messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": state_context},
        ]
        formatted_messages.extend(sanitized_history)

        pending_tools = (
            session.query(ToolExecution)
            .filter(
                ToolExecution.channel == channel_clean,
                ToolExecution.chat_id == chat_id_clean,
                ToolExecution.consumed_in_turn.is_(False),
            )
            .order_by(ToolExecution.id.asc())
            .all()
        )
        prior_tool_cache: Dict[str, Dict[str, Any]] = {}
        for pt in pending_tools:
            cache_key = f"{pt.tool_name}:{pt.args_json}"
            try:
                parsed_res = json.loads(pt.result_json)
            except Exception:
                parsed_res = {"raw": pt.result_json}
            prior_tool_cache[cache_key] = parsed_res

        reply_text = ""
        turn_failed = False
        reprompted_for_tool = False
        reprompted_for_leak = False
        regenerated_duplicate = False
        confirmation_pending = False
        last_availability_result: Optional[Dict[str, Any]] = None
        last_payment_result: Optional[Dict[str, Any]] = None
        needs_tool = _needs_tool_for_query(user_text_clean)
        tools_called_log: List[Dict[str, Any]] = []
        step = 0

        # 5. Multi-step loop (capped at MAX_STEPS = 5)
        while step < MAX_STEPS:
            step += 1

            if usage.call_count >= daily_cap:
                reply_text = (
                    "We have reached our daily message capacity. "
                    "The shop owner will assist you directly. Thank you!"
                )
                turn_failed = True
                break

            usage.call_count += 1
            session.commit()

            llm_response = _call_llm_turn(formatted_messages, TOOL_DEFINITIONS)

            if getattr(llm_response, "is_error", False):
                turn_failed = True
                from app.services.conversation import notify_owner
                notify_owner(
                    db=session,
                    kind="llm_error",
                    payload={
                        "channel": channel_clean,
                        "chat_id": chat_id_clean,
                        "retry_count": getattr(llm_response, "retry_count", 0),
                        "error": getattr(llm_response, "error_detail", "Unknown LLM error"),
                    },
                    adapter=adapter,
                )
                reply_text = (
                    "Sorry, I am having trouble connecting right now. "
                    "Please try sending your message again in a moment — our shop owner has also been notified to help!"
                )
                break

            if llm_response.tool_calls:
                step_responses: List[Tuple[str, Dict[str, Any]]] = []
                legacy_tool_trace: List[Dict[str, str]] = []
                for tc in llm_response.tool_calls:
                    canonical_args = json.dumps(tc.args or {}, sort_keys=True)
                    cache_key = f"{tc.name}:{canonical_args}"

                    if tc.name == "create_booking":
                        val_err = validate_booking_tool_args(
                            db=session,
                            channel=channel_clean,
                            chat_id=chat_id_clean,
                            args=tc.args or {},
                            draft=draft,
                        )
                        if val_err:
                            logger.warning("Blocked invalid create_booking args: %s", val_err)
                            tool_res = {"error": val_err, "validation_failed": True}
                        else:
                            # Persist validated slots to draft and gate behind Confirm button!
                            vid = int(tc.args["vehicle_id"])
                            s_d = datetime.date.fromisoformat(str(tc.args["start_date"]).strip())
                            e_d = datetime.date.fromisoformat(str(tc.args["end_date"]).strip())
                            c_name = str(tc.args["customer_name"]).strip()
                            draft.vehicle_id = vid
                            draft.start_date = s_d
                            draft.end_date = e_d
                            draft.customer_name = c_name
                            session.commit()

                            if not draft.confirmed:
                                vehicle = session.query(Vehicle).filter(Vehicle.id == vid).first()
                                if not vehicle or not vehicle.active:
                                    tool_res = {"error": f"Vehicle #{vid} is not available."}
                                else:
                                    days = (e_d - s_d).days
                                    total_amt = round(days * vehicle.price_per_day, 2)
                                    adv_amt = round(total_amt * (shop_settings.advance_percent / 100.0), 2)
                                    dep_amt = float(getattr(shop_settings, "deposit_amount", 0.0) or 0.0)
                                    summary_html = render_booking_summary_html(
                                        lang=effective_lang,
                                        customer_name=c_name,
                                        vehicle_name=vehicle.name,
                                        start_date=str(s_d),
                                        end_date=str(e_d),
                                        days=days,
                                        daily_rate=vehicle.price_per_day,
                                        total=total_amt,
                                        advance=adv_amt,
                                        deposit=dep_amt,
                                        currency=shop_settings.currency,
                                    )
                                    buttons = [("✅ Confirm", "draft:confirm"), ("✏️ Change", "draft:change")]
                                    if _meta_out is not None:
                                        _meta_out["buttons"] = buttons
                                        _meta_out["summary_sent"] = True
                                    elif adapter is not None:
                                        try:
                                            asyncio.get_running_loop()
                                        except RuntimeError:
                                            asyncio.run(
                                                adapter.send_buttons(chat_id=chat_id_clean, text=summary_html, buttons=buttons)
                                            )
                                    confirmation_pending = True
                                    reply_text = summary_html
                                    tool_res = {
                                        "status": "awaiting_confirmation",
                                        "vehicle_id": vid,
                                        "start_date": str(s_d),
                                        "end_date": str(e_d),
                                    }
                                    tools_called_log.append({"tool": tc.name, "args": tc.args, "result": tool_res})
                                    step_responses.append((tc.name, tool_res))
                                    break
                            else:
                                # Already confirmed -> run idempotent booking tool
                                if cache_key in prior_tool_cache:
                                    tool_res = prior_tool_cache[cache_key]
                                else:
                                    tool_res = _execute_tool(
                                        name=tc.name,
                                        args=tc.args,
                                        channel=channel_clean,
                                        chat_id=chat_id_clean,
                                        db=session,
                                        adapter=adapter,
                                    )
                                    exec_row = ToolExecution(
                                        channel=channel_clean,
                                        chat_id=chat_id_clean,
                                        tool_name=tc.name,
                                        args_json=canonical_args,
                                        result_json=json.dumps(tool_res),
                                        consumed_in_turn=False,
                                    )
                                    session.add(exec_row)
                                    session.commit()
                                    pending_tools.append(exec_row)
                                    prior_tool_cache[cache_key] = tool_res
                    else:
                        if cache_key in prior_tool_cache:
                            logger.info("Reusing persisted tool result for %s without re-running", tc.name)
                            tool_res = prior_tool_cache[cache_key]
                        else:
                            bid = tc.args.get("booking_id") if isinstance(tc.args, dict) else None
                            with booking_log_context(int(bid) if isinstance(bid, (int, str)) and str(bid).isdigit() else None):
                                tool_res = _execute_tool(
                                    name=tc.name,
                                    args=tc.args,
                                    channel=channel_clean,
                                    chat_id=chat_id_clean,
                                    db=session,
                                    adapter=adapter,
                                )

                            exec_row = ToolExecution(
                                channel=channel_clean,
                                chat_id=chat_id_clean,
                                tool_name=tc.name,
                                args_json=canonical_args,
                                result_json=json.dumps(tool_res),
                                consumed_in_turn=False,
                            )
                            session.add(exec_row)
                            session.commit()
                            pending_tools.append(exec_row)
                            prior_tool_cache[cache_key] = tool_res

                    if tc.name == "check_availability" and not tool_res.get("error"):
                        _record_availability_on_draft(session, draft, tc.args or {}, tool_res)
                        last_availability_result = tool_res
                    elif tc.name == "create_payment_link" and tool_res.get("status") == "success":
                        last_payment_result = tool_res

                    tools_called_log.append({"tool": tc.name, "args": tc.args, "result": tool_res})
                    resp_dict = tool_res if isinstance(tool_res, dict) else {"result": tool_res}
                    step_responses.append((tc.name, resp_dict))
                    legacy_tool_trace.append({
                        "role": "assistant",
                        "content": f"[Tool Call: {tc.name}({canonical_args})]",
                    })
                    legacy_tool_trace.append({
                        "role": "user",
                        "content": f"[Tool Result: {json.dumps(resp_dict)}]",
                    })

                    if tc.name == "escalate_to_owner":
                        reply_text = sanitize_to_html(tool_res.get("reply_to_customer", ""))

                if reply_text or confirmation_pending:
                    break

                raw_model_content = getattr(llm_response, "raw_model_content", None)
                if raw_model_content is not None:
                    # Keep the exact SDK Content object first, followed by all responses in call order
                    formatted_messages.append({"role": "raw_model_content", "content": raw_model_content})
                    formatted_messages.append({"role": "tool_responses", "responses": step_responses})
                else:
                    # Headless/unit-test mock without SDK Content object
                    formatted_messages.extend(legacy_tool_trace)

            elif llm_response.text:
                candidate = llm_response.text.strip()

                # Output Filter: NEVER allow raw tool-call text, function calls, or raw JSON to reach customers
                if is_leaked_tool_or_json_text(candidate):
                    logger.warning("Dropped leaked tool-call/JSON assistant output for chat %s: %s", chat_id_clean, candidate[:120])
                    if not reprompted_for_leak and step < MAX_STEPS and usage.call_count < daily_cap:
                        reprompted_for_leak = True
                        formatted_messages.append({
                            "role": "user",
                            "content": (
                                "SYSTEM NOTE: Never write '[Tool Call: ...]', function names, or JSON objects as text. "
                                "Use the real structured function calling mechanism to call tools, or write a clean reply without Markdown or JSON."
                            ),
                        })
                        continue
                    # Exhausted leak retry -> render safe deterministic template or clarifying question
                    if last_availability_result:
                        reply_text = render_availability_html(effective_lang, last_availability_result)
                    else:
                        reply_text = _language_fallback_reply(effective_lang)
                    break

                # Guard 1: No filler text without calling a needed booking/availability/price tool
                booking_tool_called = any(
                    t["tool"] in ("check_availability", "create_booking", "create_payment_link", "escalate_to_owner")
                    for t in tools_called_log
                )
                if needs_tool and not booking_tool_called and not reprompted_for_tool and step < MAX_STEPS and usage.call_count < daily_cap:
                    reprompted_for_tool = True
                    formatted_messages.append({"role": "assistant", "content": candidate})
                    formatted_messages.append({
                        "role": "user",
                        "content": (
                            f"SYSTEM NOTE: The customer asked about booking, availability, or pricing, and you have not called a database tool yet. "
                            f"Use the real function-calling tool check_availability first, then answer strictly in {effective_lang}."
                        ),
                    })
                    continue

                # Guard 2: Duplicate-reply guard against previous assistant message
                clean_candidate = sanitize_to_html(candidate)
                if (
                    prev_assistant_text
                    and clean_candidate == prev_assistant_text.strip()
                    and not regenerated_duplicate
                    and step < MAX_STEPS
                    and usage.call_count < daily_cap
                ):
                    regenerated_duplicate = True
                    formatted_messages.append({"role": "assistant", "content": candidate})
                    formatted_messages.append({
                        "role": "user",
                        "content": (
                            f"SYSTEM NOTE: Do NOT repeat your previous message. "
                            f"Answer the customer's latest message directly in {effective_lang} without Markdown."
                        ),
                    })
                    continue

                # Deterministic template rendering when availability/payment tool just supplied DB data
                if last_payment_result:
                    reply_text = render_payment_link_html(
                        lang=effective_lang,
                        booking_id=int(last_payment_result["booking_id"]),
                        advance=float(last_payment_result.get("advance_amount", 0.0)),
                        deposit=float(last_payment_result.get("deposit_amount", 0.0)),
                        total_due_now=float(last_payment_result.get("amount", 0.0)),
                        payment_url=str(last_payment_result.get("payment_url", "")),
                        is_test_mode=(last_payment_result.get("mode") == "test"),
                    )
                elif last_availability_result and not any(t["tool"] == "create_booking" for t in tools_called_log):
                    reply_text = render_availability_html(effective_lang, last_availability_result)
                else:
                    reply_text = clean_candidate
                break
            else:
                break

        if not reply_text:
            if last_availability_result:
                reply_text = render_availability_html(effective_lang, last_availability_result)
            else:
                reply_text = _language_fallback_reply(effective_lang)

        if not turn_failed and pending_tools:
            for pt in pending_tools:
                pt.consumed_in_turn = True

        # History hygiene: never store error/alert text, leaked tool text, or consecutive duplicates
        if not turn_failed and not _is_disallowed_history_message(reply_text):
            last_saved_asst = (
                session.query(Message)
                .filter(Message.channel == channel_clean, Message.chat_id == chat_id_clean, Message.role == "assistant")
                .order_by(Message.id.desc())
                .first()
            )
            if not (last_saved_asst and last_saved_asst.content.strip() == reply_text.strip()):
                asst_msg = Message(
                    channel=channel_clean,
                    chat_id=chat_id_clean,
                    role="assistant",
                    content=reply_text,
                )
                session.add(asst_msg)

        session.commit()

        logger.info(
            "Agent turn debug | channel=%s | chat_id=%s | user_text=%r | detected_lang=%s | pref=%s | effective_lang=%s | tools_called=%s | final_reply=%r",
            channel_clean,
            chat_id_clean,
            user_text_clean,
            detected_lang,
            chat_state.language_preference,
            effective_lang,
            json.dumps(tools_called_log, default=str),
            reply_text,
        )
        return reply_text

    finally:
        if close_session_at_end:
            session.close()
