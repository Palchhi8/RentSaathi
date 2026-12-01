"""Main FastAPI application entry point for RentSaathi."""
import asyncio
import contextlib
from contextlib import asynccontextmanager
import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import SessionLocal, init_db
from app.logging_config import configure_logging
from app.routers import (
    auth,
    bookings,
    customers,
    inspections,
    integrations,
    owner,
    public,
    settings as settings_router,
    vehicles,
    webhooks,
)
from app.services.payments import razorpay_mode
from app.services.verification import purge_expired_verification_docs

configure_logging()
logger = logging.getLogger("rentsaathi_api")

RETENTION_CHECK_INTERVAL_SECONDS = 6 * 60 * 60


async def _retention_scheduler_loop() -> None:
    """Periodically purge expired verification files older than Settings.id_retention_days."""
    while True:
        try:
            db = SessionLocal()
            try:
                purge_expired_verification_docs(db)
            finally:
                db.close()
        except Exception as e:
            logger.warning("Scheduled verification retention purge failed: %s", e)
        await asyncio.sleep(RETENTION_CHECK_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database tables on startup
    init_db()

    # Log configured integrations without printing secrets (PROJECT_SPEC.md requirement)
    llm_status = f"configured ({settings.llm_model})" if settings.llm_api_key else "not_configured"
    bot_status = "configured" if settings.telegram_bot_token else "not_configured"
    rzp_status = razorpay_mode()

    logger.info("=" * 60)
    logger.info("RentSaathi Integrations Status:")
    logger.info("  - LLM Vision/Agent: %s", llm_status)
    logger.info("  - Telegram Bot:     %s", bot_status)
    logger.info("  - Razorpay:         %s", rzp_status)
    logger.info("=" * 60)

    retention_task = asyncio.create_task(_retention_scheduler_loop())
    try:
        yield
    finally:
        retention_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await retention_task


app = FastAPI(
    title="RentSaathi API",
    description="Backend API for two-wheeler rental shops in Goa",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for local frontend / dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router)
app.include_router(owner.router)
app.include_router(customers.router)
app.include_router(public.router)
app.include_router(settings_router.router)
app.include_router(vehicles.router)
app.include_router(bookings.router)
app.include_router(inspections.router)
app.include_router(webhooks.router)
app.include_router(integrations.router)


@app.get("/health", tags=["health"])
def health_check():
    """Health check endpoint verifying uploads folder and reporting integration modes."""
    uploads_dir = os.path.abspath("uploads")
    uploads_ok = False
    uploads_error = None
    try:
        os.makedirs(uploads_dir, exist_ok=True)
        probe_path = os.path.join(uploads_dir, ".healthcheck")
        with open(probe_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe_path)
        uploads_ok = True
    except Exception as e:
        uploads_error = str(e)

    llm_mode = "live" if settings.llm_api_key else "not_configured"
    tg_mode = "live" if settings.telegram_bot_token else "not_configured"
    rzp_mode = razorpay_mode()

    return {
        "status": "ok" if uploads_ok else "degraded",
        "app": "RentSaathi",
        "uploads": {
            "ok": uploads_ok,
            "path": uploads_dir,
            "error": uploads_error,
        },
        "integrations": {
            "llm": llm_mode,
            "telegram": tg_mode,
            "razorpay": rzp_mode,
            "whatsapp": "not_configured",
        },
    }
