"""Agent conversational execution loop with language state, DB context injection,
history hygiene, duplicate/filler guards, tool persistence, and debug logging.
"""
import datetime
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.agent.prompts import SYSTEM_PROMPT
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
    ChatState,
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
    ):
        self.text = text
        self.tool_calls = tool_calls or []
        self.is_error = is_error
        self.error_detail = error_detail
        self.retry_count = retry_count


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
    # Devanagari Unicode range -> Hindi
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


# --- Date & Context State Injection Helpers ---

def _extract_date_range_hint(text: str) -> Optional[Tuple[datetime.date, datetime.date]]:
    """Best-effort extraction of dates mentioned in customer text for DB state injection."""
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

    # 2. Day + Month pairs (e.g. "3 dec to 6 dec", "3 dec s 6 dec tk")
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

    # 3. Relative "tomorrow" / "N days" / "N din"
    dur_match = re.search(r"\b(\d+)\s*(?:days?|din)\b", lower)
    if dur_match:
        days = max(1, min(30, int(dur_match.group(1))))
        start = today + datetime.timedelta(days=1) if "today" not in lower and "aaj" not in lower else today
        return start, start + datetime.timedelta(days=days)

    if "tomorrow" in lower or "kal" in lower:
        start = today + datetime.timedelta(days=1)
        return start, start + datetime.timedelta(days=1)

    return None


def _next_step_for_booking(db: Session, booking: Booking) -> str:
    """Human-readable next required step for an active booking."""
    st = booking.status
    if st in ("inquiry", "quoted"):
        return "advance payment pending"
    if st == "advance_paid":
        return "booking confirmation pending"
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
    ]

    # Active bookings for this (channel, chat_id)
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

    from app.models import CustomerProfile
    from app.routers.settings import get_or_create_settings
    from app.services.verification import is_verification_submitted

    shop_settings = get_or_create_settings(db)
    profile = (
        db.query(CustomerProfile)
        .filter(CustomerProfile.channel == channel, CustomerProfile.chat_id == chat_id)
        .first()
    )
    if profile and profile.status == "blocked":
        lines.append("Customer verification status: BLOCKED (must NOT create bookings or confirm rentals).")
    elif getattr(shop_settings, "verification_required", False):
        submitted = is_verification_submitted(db, profile)
        step = profile.verification_step if profile else "awaiting_phone"
        lines.append(
            f"Customer verification required=True, submitted={submitted}, "
            f"profile_status={profile.status if profile else 'needs_review'}, step={step or 'none'}"
        )
    if getattr(shop_settings, "deposit_amount", 0.0) > 0:
        lines.append(f"Shop refundable security deposit per booking: ₹{float(shop_settings.deposit_amount):.2f}")

    # Distinct active vehicle types and pricing summary from DB
    active_vehicles = db.query(Vehicle).filter(Vehicle.active.is_(True)).all()
    distinct_types = sorted({v.type for v in active_vehicles if v.type})
    if distinct_types:
        lines.append(f"Fleet active vehicle types in DB: {', '.join(distinct_types)}")
    else:
        lines.append("Fleet active vehicle types in DB: none configured")

    # Availability snapshot if dates were mentioned in latest message
    date_hint = _extract_date_range_hint(user_text)
    if date_hint and distinct_types:
        s_date, e_date = date_hint
        avail_summary = []
        for vt in distinct_types:
            free = find_available(db, vt, s_date, e_date)
            if free:
                names = ", ".join(f"{v.name} (₹{v.price_per_day}/day)" for v in free)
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
    """Filter out raw tool outputs, error messages, and alerts from assistant history."""
    stripped = (content or "").strip()
    if not stripped:
        return True
    return any(stripped.startswith(prefix) for prefix in DISALLOWED_HISTORY_PREFIXES)


def _load_sanitized_history(
    db: Session, channel: str, chat_id: str, limit: int = HISTORY_LIMIT
) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """
    Load the last `limit` messages cleanly:
    - Exclude raw tool errors / alert text from assistant turns
    - Drop consecutive duplicate assistant messages
    Returns (formatted_history, previous_assistant_reply).
    """
    rows = (
        db.query(Message)
        .filter(Message.channel == channel, Message.chat_id == chat_id)
        .order_by(Message.id.desc())
        .limit(limit)
        .all()
    )
    rows.reverse()

    sanitized: List[Dict[str, str]] = []
    prev_assistant_text: Optional[str] = None
    # Note: latest message already inserted is the last user message; track assistant before it
    for idx, row in enumerate(rows):
        content = (row.content or "").strip()
        if row.role == "assistant":
            if _is_disallowed_history_message(content):
                continue
            if sanitized and sanitized[-1]["role"] == "assistant" and sanitized[-1]["content"] == content:
                continue
            if idx < len(rows) - 1:
                prev_assistant_text = content
            sanitized.append({"role": "assistant", "content": content})
        elif row.role == "user":
            if not content:
                continue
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
                customer_name=str(args.get("customer_name", "Customer")),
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
            match = re.search(r"MANDATORY REPLY LANGUAGE:\s*(english|hindi|hinglish)", str(m.get("content", "")), re.IGNORECASE)
            if match:
                return match.group(1).lower()
    user_texts = [
        str(m.get("content", ""))
        for m in messages
        if m.get("role") == "user" and not str(m.get("content", "")).startswith(("[Tool Result:", "SYSTEM NOTE:"))
    ]
    return detect_message_language(user_texts[-1] if user_texts else "")


def _call_llm_turn(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> LLMTurnResponse:
    """
    Call Gemini API with tool definitions.
    Falls back to intelligent local test referee when API key is not configured in environment.
    """
    if not settings.llm_api_key:
        target_lang = _extract_language_from_messages(messages)
        user_texts = [
            str(m["content"]).lower()
            for m in messages
            if m["role"] == "user" and not str(m["content"]).startswith(("[Tool Result:", "SYSTEM NOTE:"))
        ]
        last_user = user_texts[-1] if user_texts else ""

        if detect_explicit_language_request(last_user) and len(last_user.split()) <= 6:
            if target_lang == "hindi":
                return LLMTurnResponse(text="ज़रूर! अब से मैं हिंदी में बात करूँगा। बताइए, आपको क्या मदद चाहिए?")
            elif target_lang == "hinglish":
                return LLMTurnResponse(text="Zaroor! Ab main Hinglish mein reply karunga. Batayein kya help chahiye?")
            return LLMTurnResponse(text="Sure! I will speak in English from now on. How can I help you with your rental?")

        # Escalation trigger: discount, complaint, dispute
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

        # Booking flow trigger: scooter/bike rental
        if any(w in last_user for w in ("scooter", "bike", "din", "rent", "book")):
            tool_results = [m["content"] for m in messages if "[Tool Result:" in m.get("content", "")]
            tool_calls_made = [m["content"] for m in messages if "[Tool Call:" in m.get("content", "")]
            has_avail = any("check_availability" in c for c in tool_calls_made)
            has_booking = any("create_booking" in c for c in tool_calls_made)
            has_payment = any("create_payment_link" in c for c in tool_calls_made)

            today = datetime.date.today()
            start_str = str(today + datetime.timedelta(days=1))
            end_str = str(today + datetime.timedelta(days=4))

            if not has_avail:
                return LLMTurnResponse(
                    tool_calls=[
                        ToolCallResult(
                            name="check_availability",
                            args={"vehicle_type": "scooter", "start_date": start_str, "end_date": end_str},
                        )
                    ]
                )
            elif not has_booking:
                vid = 1
                for r in tool_results:
                    if "vehicles" in r:
                        try:
                            parsed = json.loads(r.replace("[Tool Result:", "").rstrip("]"))
                            if parsed.get("vehicles"):
                                vid = parsed["vehicles"][0]["vehicle_id"]
                        except Exception:
                            pass
                return LLMTurnResponse(
                    tool_calls=[
                        ToolCallResult(
                            name="create_booking",
                            args={
                                "vehicle_id": vid,
                                "customer_name": "Customer",
                                "start_date": start_str,
                                "end_date": end_str,
                            },
                        )
                    ]
                )
            elif not has_payment:
                bid = 1
                for r in tool_results:
                    if "booking_id" in r:
                        try:
                            parsed = json.loads(r.replace("[Tool Result:", "").rstrip("]"))
                            bid = parsed.get("booking_id", 1)
                        except Exception:
                            pass
                return LLMTurnResponse(
                    tool_calls=[
                        ToolCallResult(name="create_payment_link", args={"booking_id": bid})
                    ]
                )
            else:
                if target_lang == "english":
                    return LLMTurnResponse(
                        text=(
                            "Yes! A scooter is available for 3 days and your booking quote has been created. "
                            "Please use this advance payment link to confirm: https://rzp.io/i/test_booking"
                        )
                    )
                return LLMTurnResponse(
                    text=(
                        "Ji haan! Scooter 3 din ke liye available hai. "
                        "Aapka booking quote create ho gaya hai. "
                        "Kripya booking confirm karne ke liye advance payment link use karein: https://rzp.io/i/test_booking"
                    )
                )

        if target_lang == "english":
            return LLMTurnResponse(
                text="Hello! Welcome to RentSaathi in Goa. Would you like to rent a scooter or a bike?"
            )
        return LLMTurnResponse(
            text="Namaste! RentSaathi mein aapka swagat hai. Aapko Goa mein scooter ya bike chahiye?"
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

        gemini_contents = []
        extra_system_blocks: List[str] = []
        for m in messages:
            role = m["role"]
            content = str(m["content"])
            if role == "system":
                if content.strip() and content.strip() != SYSTEM_PROMPT.strip():
                    extra_system_blocks.append(content.strip())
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
            temperature=0.2,
        )

        response = generate_content_with_resilience(
            contents=gemini_contents,
            config=config,
        )

        tool_calls = []
        if response.function_calls:
            for fc in response.function_calls:
                args_dict = dict(fc.args) if fc.args else {}
                tool_calls.append(ToolCallResult(name=fc.name, args=args_dict))

        text = None if tool_calls else (response.text if response.text else None)
        return LLMTurnResponse(text=text, tool_calls=tool_calls)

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
    """Return a non-filler language-appropriate fallback if step cap finishes without text."""
    if lang == "hindi":
        return "कृपया वाहन का प्रकार (स्कूटर या बाइक) और किराए की तारीखें बताएं ताकि मैं उपलब्धता जांच सकूं।"
    if lang == "hinglish":
        return "Kripya batayein aapko kaunsi vehicle (scooter ya bike) aur kis tarikh se kis tarikh tak chahiye?"
    return "Could you please share which vehicle type (scooter or bike) and dates you need so I can check availability for you?"


def run_turn(
    channel: str,
    chat_id: str,
    user_text: str,
    db: Optional[Session] = None,
    adapter: Optional[Any] = None,
) -> str:
    """
    Run one conversational turn for (channel, chat_id).
    Detects/persists language preference, injects DB state context, cleans history,
    enforces daily cap, executes tools safely (up to 5 steps), guards against filler/duplicate replies,
    and logs structured turn telemetry.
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

        # 2. Persist user message
        user_msg = Message(
            channel=channel_clean,
            chat_id=chat_id_clean,
            role="user",
            content=user_text_clean,
        )
        session.add(user_msg)
        session.commit()

        # 3. Daily LLM cap enforcement (do not save alert text into assistant history)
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
            logger.info(
                "Agent turn debug | channel=%s | chat_id=%s | user_text=%r | detected_lang=%s | pref=%s | tools_called=[] | final_reply=%r",
                channel_clean, chat_id_clean, user_text_clean, detected_lang, chat_state.language_preference, cap_msg,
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

        # Restore unconsumed ToolExecution rows from any failed prior turn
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
            formatted_messages.append({
                "role": "assistant",
                "content": f"[Tool Call: {pt.tool_name}({pt.args_json})]",
            })
            formatted_messages.append({
                "role": "user",
                "content": f"[Tool Result: {pt.result_json}]",
            })

        reply_text = ""
        turn_failed = False
        reprompted_for_tool = False
        regenerated_duplicate = False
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

            # Handle exhausted LLM provider errors cleanly (never persist alert text to history)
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
                for tc in llm_response.tool_calls:
                    canonical_args = json.dumps(tc.args or {}, sort_keys=True)
                    cache_key = f"{tc.name}:{canonical_args}"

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

                    tools_called_log.append({"tool": tc.name, "args": tc.args, "result": tool_res})
                    formatted_messages.append({
                        "role": "assistant",
                        "content": f"[Tool Call: {tc.name}({canonical_args})]",
                    })
                    formatted_messages.append({
                        "role": "user",
                        "content": f"[Tool Result: {json.dumps(tool_res)}]",
                    })

                    if tc.name == "escalate_to_owner":
                        reply_text = tool_res.get("reply_to_customer", "")

                if reply_text:
                    break

            elif llm_response.text:
                candidate = llm_response.text.strip()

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
                            f"Call check_availability (or create_booking / create_payment_link) first, then reply strictly in {effective_lang}."
                        ),
                    })
                    continue

                # Guard 2: Duplicate-reply guard against previous assistant message
                if (
                    prev_assistant_text
                    and candidate == prev_assistant_text.strip()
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
                            f"Answer the customer's latest message directly in {effective_lang}."
                        ),
                    })
                    continue

                reply_text = candidate
                break
            else:
                break

        if not reply_text:
            reply_text = _language_fallback_reply(effective_lang)

        # Mark persisted tool executions consumed only when turn finished without error
        if not turn_failed and pending_tools:
            for pt in pending_tools:
                pt.consumed_in_turn = True

        # History hygiene: never store error/alert text or consecutive duplicate assistant messages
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
            json.dumps(tools_called_log),
            reply_text,
        )

        return reply_text

    finally:
        if close_session_at_end:
            session.close()
