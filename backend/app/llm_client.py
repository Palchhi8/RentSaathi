"""Shared resilient Gemini LLM client with retry, exponential backoff + jitter, timeout, and fallback."""
import logging
import random
import re
import time
from typing import Any, Optional, Tuple

from app.config import settings

logger = logging.getLogger(__name__)

GEMINI_TIMEOUT_MS = 45_000  # 45 seconds explicit request timeout
RETRY_BACKOFF_SECONDS: Tuple[float, ...] = (1.0, 3.0, 7.0)  # Up to 3 retries (~1s, ~3s, ~7s)

NON_RETRYABLE_CODES = {400, 401, 403}
RETRYABLE_CODES = {429, 500, 503, 504}


class LLMCallExhaustedError(RuntimeError):
    """Raised when Gemini calls fail after retries and optional fallback model."""

    def __init__(
        self,
        message: str,
        *,
        retry_count: int,
        model_used: str,
        fallback_attempted: bool = False,
        original_error: Optional[Exception] = None,
    ) -> None:
        super().__init__(message)
        self.retry_count = retry_count
        self.model_used = model_used
        self.fallback_attempted = fallback_attempted
        self.original_error = original_error


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Extract numeric HTTP status code from google-genai / httpx exceptions if present."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        sc = getattr(resp, "status_code", None)
        if isinstance(sc, int):
            return sc
    msg = str(exc)
    m = re.search(r"\b(400|401|403|429|500|503|504)\b", msg)
    if m:
        return int(m.group(1))
    return None


def is_retryable_error(exc: Exception) -> bool:
    """
    Determine whether an LLM exception should be retried.
    Retries on 429, 500, 503, 504, and network timeouts/connection errors.
    Never retries on 400, 401, or 403.
    """
    code = _extract_status_code(exc)
    if code in NON_RETRYABLE_CODES:
        return False
    if code in RETRYABLE_CODES:
        return True

    err_lower = str(exc).lower()
    if any(tok in err_lower for tok in ("invalid_argument", "unauthenticated", "permission_denied")):
        return False

    retryable_text = (
        "resource_exhausted",
        "internal",
        "unavailable",
        "deadline_exceeded",
        "timeout",
        "timed out",
        "readtimeout",
        "connecttimeout",
        "connecterror",
        "connection",
        "remoteprotocolerror",
    )
    if isinstance(exc, (TimeoutError, ConnectionError)) or any(t in err_lower for t in retryable_text):
        return True

    # Check common httpx timeout/network exceptions if installed
    exc_name = type(exc).__name__.lower()
    if "timeout" in exc_name or "connect" in exc_name or "network" in exc_name:
        return True

    return False


def create_gemini_client(api_key: Optional[str] = None) -> Any:
    """Create a Google GenAI client configured with a 45s timeout and v1beta API version."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key or settings.llm_api_key,
        http_options=types.HttpOptions(
            timeout=GEMINI_TIMEOUT_MS,
            api_version="v1beta",
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def generate_content_with_resilience(
    *,
    contents: Any,
    config: Any = None,
    model: Optional[str] = None,
    fallback_model: Optional[str] = None,
    client: Optional[Any] = None,
) -> Any:
    """
    Execute client.models.generate_content with:
    - 45s request timeout (on created client)
    - Up to 3 retries with exponential backoff + jitter (~1s, ~3s, ~7s) on 429/500/503/504/timeouts
    - No retries on 400/401/403
    - Single attempt on optional LLM_FALLBACK_MODEL if primary model exhausts retries
    """
    active_client = client or create_gemini_client()
    primary_model = (model or settings.llm_model or "gemini-2.5-flash").strip()
    resolved_fallback = (
        fallback_model if fallback_model is not None else settings.llm_fallback_model
    ).strip()

    def _invoke(target_model: str) -> Any:
        kwargs: dict[str, Any] = {"model": target_model, "contents": contents}
        if config is not None:
            kwargs["config"] = config
        return active_client.models.generate_content(**kwargs)

    retry_count = 0
    last_error: Optional[Exception] = None

    # Primary model: initial call + up to 3 retries
    max_attempts = 1 + len(RETRY_BACKOFF_SECONDS)
    for attempt in range(max_attempts):
        try:
            response = _invoke(primary_model)
            if attempt > 0:
                logger.info(
                    "Gemini call recovered after %d retry attempt(s) on model=%s",
                    retry_count,
                    primary_model,
                )
            return response
        except Exception as exc:
            last_error = exc
            if not is_retryable_error(exc):
                logger.error(
                    "Non-retryable Gemini error on model=%s: %s",
                    primary_model,
                    str(exc),
                )
                raise LLMCallExhaustedError(
                    str(exc),
                    retry_count=retry_count,
                    model_used=primary_model,
                    fallback_attempted=False,
                    original_error=exc,
                ) from exc

            if attempt < len(RETRY_BACKOFF_SECONDS):
                base_wait = RETRY_BACKOFF_SECONDS[attempt]
                jittered_wait = round(base_wait * random.uniform(0.8, 1.2), 2)
                retry_count += 1
                logger.warning(
                    "Gemini transient error on model=%s (attempt %d/%d, retry_count=%d): %s. Waiting %.2fs before retry.",
                    primary_model,
                    attempt + 1,
                    max_attempts,
                    retry_count,
                    str(exc)[:180],
                    jittered_wait,
                )
                time.sleep(jittered_wait)

    # Optional fallback model: 1 attempt if configured and distinct from primary
    fallback_attempted = False
    if resolved_fallback and resolved_fallback != primary_model:
        fallback_attempted = True
        retry_count += 1
        logger.warning(
            "Primary model %s exhausted %d retries; making fallback attempt with model=%s",
            primary_model,
            len(RETRY_BACKOFF_SECONDS),
            resolved_fallback,
        )
        try:
            response = _invoke(resolved_fallback)
            logger.info(
                "Gemini fallback model=%s succeeded after %d total attempts",
                resolved_fallback,
                retry_count,
            )
            return response
        except Exception as fb_exc:
            last_error = fb_exc
            logger.error(
                "Gemini fallback model=%s also failed: %s",
                resolved_fallback,
                str(fb_exc),
            )

    raise LLMCallExhaustedError(
        str(last_error) if last_error else "Gemini call failed",
        retry_count=retry_count,
        model_used=resolved_fallback if fallback_attempted else primary_model,
        fallback_attempted=fallback_attempted,
        original_error=last_error,
    ) from last_error
