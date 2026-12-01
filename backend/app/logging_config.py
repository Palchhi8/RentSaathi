"""Structured logging configuration with booking_id context on every log line."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Iterator, Optional

# ContextVar holding the active booking ID for the current execution/request flow
booking_id_ctx: ContextVar[Optional[int]] = ContextVar("booking_id", default=None)


class BookingContextFilter(logging.Filter):
    """Ensure every LogRecord includes booking_id from record extra or ContextVar."""

    def filter(self, record: logging.LogRecord) -> bool:
        explicit_id = getattr(record, "booking_id", None)
        ctx_id = booking_id_ctx.get()
        resolved = explicit_id if explicit_id is not None else ctx_id
        record.booking_id = str(resolved) if resolved is not None else "-"
        return True


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger with structured format including booking_id on every line."""
    root = logging.getLogger()
    root.setLevel(level)

    fmt = "%(asctime)s | %(levelname)s | %(name)s | booking_id=%(booking_id)s | %(message)s"
    formatter = logging.Formatter(fmt)
    ctx_filter = BookingContextFilter()

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        handler.addFilter(ctx_filter)
        root.addHandler(handler)
    else:
        for handler in root.handlers:
            handler.setFormatter(formatter)
            if not any(isinstance(f, BookingContextFilter) for f in handler.filters):
                handler.addFilter(ctx_filter)


@contextmanager
def booking_log_context(booking_id: Optional[int]) -> Iterator[None]:
    """Bind a booking_id into the logging context for the scope of the block."""
    token = booking_id_ctx.set(booking_id)
    try:
        yield
    finally:
        booking_id_ctx.reset(token)
