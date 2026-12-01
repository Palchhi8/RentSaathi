"""Main FastAPI application entry point for RentSaathi."""
from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import init_db
from app.routers import (
    auth,
    bookings,
    inspections,
    integrations,
    owner,
    public,
    settings as settings_router,
    vehicles,
    webhooks,
)
from app.services.payments import razorpay_mode

logger = logging.getLogger("rentsaathi_api")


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

    yield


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
app.include_router(public.router)
app.include_router(settings_router.router)
app.include_router(vehicles.router)
app.include_router(bookings.router)
app.include_router(inspections.router)
app.include_router(webhooks.router)
app.include_router(integrations.router)


@app.get("/health", tags=["health"])
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "app": "RentSaathi"}
