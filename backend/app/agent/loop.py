"""Agent conversational execution loop with multi-step tool calling and daily cap control."""
import datetime
import json
import logging
from typing import Any, Dict, List, Optional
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
from app.models import DailyLLMUsage, Message, Setting, ToolExecution
from app.routers.settings import get_or_create_settings

logger = logging.getLogger(__name__)

MAX_STEPS = 5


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


def _call_llm_turn(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> LLMTurnResponse:
    """
    Call Gemini API with tool definitions.
    Falls back to intelligent local test referee when API key is not configured in environment.
    """
    if not settings.llm_api_key:
        # Developer/test mode simulation when no API key is present
        user_texts = [
            m["content"].lower()
            for m in messages
            if m["role"] == "user" and not str(m["content"]).startswith("[Tool Result:")
        ]
        last_user = user_texts[-1] if user_texts else ""

        # Escalation trigger: discount, complaint, dispute
        if any(w in last_user for w in ("discount", "kam", "negotiat", "cheaper", "offer")):
            return LLMTurnResponse(
                tool_calls=[
                    ToolCallResult(
                        name="escalate_to_owner",
                        args={
                            "reason": f"Customer requested discount: {last_user}",
                            "suggested_reply": "Maine aapki discount request shop owner ko forward kar di hai. Woh jald hi aapse sampark karenge!",
                        },
                    )
                ]
            )

        # Booking flow trigger: scooter/bike rental
        if any(w in last_user for w in ("scooter", "bike", "din", "rent", "book")):
            tool_results = [m["content"] for m in messages if "[Tool Result:" in m.get("content", "")]
            tool_calls_made = [m["content"] for m in messages if "[Tool Call:" in m.get("content", "")]
            # Check how far in the chain we are based on tool calls actually executed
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
                # Extract first vehicle id from availability result if possible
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
                        ToolCallResult(
                            name="create_payment_link",
                            args={"booking_id": bid},
                        )
                    ]
                )
            else:
                return LLMTurnResponse(
                    text=(
                        f"Ji haan! Scooter 3 din ke liye available hai. "
                        f"Aapka booking quote create ho gaya hai. "
                        f"Kripya booking confirm karne ke liye advance payment link use karein: https://rzp.io/i/test_booking"
                    )
                )

        return LLMTurnResponse(
            text="Namaste! RentSaathi mein aapka swagat hai. Aapko Goa mein scooter ya bike chahiye?"
        )

    try:
        from google.genai import types

        # Convert tool definitions to Gemini types
        function_declarations = []
        for t in tools:
            function_declarations.append(
                types.FunctionDeclaration(
                    name=t["name"],
                    description=t["description"],
                    parameters=t["parameters"],
                )
            )

        gemini_tools = [types.Tool(function_declarations=function_declarations)]
        
        # Format message history
        gemini_contents = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system":
                continue  # Passed via config
            gemini_role = "user" if role == "user" else "model"
            gemini_contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=str(content))],
                )
            )

        system_with_date = (
            f"{SYSTEM_PROMPT}\n\n"
            f"CURRENT DATE: {datetime.date.today().isoformat()}. "
            f"Resolve relative dates (like 'today', 'tomorrow', '3 dec') against this date."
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

        # Check for function calls
        tool_calls = []
        if response.function_calls:
            for fc in response.function_calls:
                args_dict = dict(fc.args) if fc.args else {}
                tool_calls.append(ToolCallResult(name=fc.name, args=args_dict))

        text = response.text if response.text else None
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


def run_turn(
    channel: str,
    chat_id: str,
    user_text: str,
    db: Optional[Session] = None,
    adapter: Optional[Any] = None,
) -> str:
    """
    Run one conversational turn for (channel, chat_id).
    Loads history, enforces daily cap, executes tools (up to 5 steps),
    and persists message history.
    """
    session = db or SessionLocal()
    close_session_at_end = db is None

    try:
        channel_clean = channel.strip().lower()
        chat_id_clean = str(chat_id).strip()

        # 1. Save user message to Message table
        user_msg = Message(
            channel=channel_clean,
            chat_id=chat_id_clean,
            role="user",
            content=user_text.strip(),
        )
        session.add(user_msg)
        session.commit()

        # 2. Daily LLM cap enforcement
        shop_settings = get_or_create_settings(session)
        daily_cap = shop_settings.daily_llm_call_cap
        usage = _get_daily_usage(session)

        if usage.call_count >= daily_cap:
            polite_cap_msg = (
                "Namaste! We have reached our daily conversation limit for today. "
                "Our team has been notified and the shop owner will get back to you shortly. "
                "Thank you for your patience!"
            )
            asst_msg = Message(
                channel=channel_clean,
                chat_id=chat_id_clean,
                role="assistant",
                content=polite_cap_msg,
            )
            session.add(asst_msg)
            session.commit()
            return polite_cap_msg

        # 3. Load conversation history
        history = (
            session.query(Message)
            .filter(
                Message.channel == channel_clean,
                Message.chat_id == chat_id_clean,
            )
            .order_by(Message.created_at.asc())
            .limit(20)
            .all()
        )

        formatted_messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        for h in history:
            formatted_messages.append({"role": h.role, "content": h.content})

        # Restore any already-executed tool results from an interrupted/failed previous turn
        # so retries never re-run tools that already succeeded.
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
        step = 0

        # 4. Multi-step loop (capped at MAX_STEPS = 5)
        while step < MAX_STEPS:
            step += 1

            # Check daily cap before every LLM call
            if usage.call_count >= daily_cap:
                reply_text = (
                    "We have reached our daily message capacity. "
                    "The shop owner will assist you directly. Thank you!"
                )
                break

            # Count LLM call
            usage.call_count += 1
            session.commit()

            llm_response = _call_llm_turn(formatted_messages, TOOL_DEFINITIONS)

            # Handle LLM provider errors or timeouts gracefully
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

            # If model produced tool call(s)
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

                        # Persist executed tool result immediately as soon as it runs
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

                    # Add tool interaction to message list for the next turn in the loop
                    formatted_messages.append({
                        "role": "assistant",
                        "content": f"[Tool Call: {tc.name}({canonical_args})]",
                    })
                    formatted_messages.append({
                        "role": "user",
                        "content": f"[Tool Result: {json.dumps(tool_res)}]",
                    })

                    # If tool was escalation, extract suggested reply if present
                    if tc.name == "escalate_to_owner":
                        reply_text = tool_res.get("reply_to_customer", "")

                if reply_text:
                    # Escalation provided direct customer reply
                    break

            elif llm_response.text:
                reply_text = llm_response.text
                break
            else:
                break

        if not reply_text:
            reply_text = (
                "Aapki query check kar li hai. Kripya batayein kya booking aage process karein?"
            )

        # Mark persisted tool executions as consumed only if turn completed without LLM error
        if not turn_failed and pending_tools:
            for pt in pending_tools:
                pt.consumed_in_turn = True

        # 5. Persist assistant reply
        asst_msg = Message(
            channel=channel_clean,
            chat_id=chat_id_clean,
            role="assistant",
            content=reply_text,
        )
        session.add(asst_msg)
        session.commit()

        return reply_text

    finally:
        if close_session_at_end:
            session.close()
