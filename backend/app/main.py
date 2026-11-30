"""Main FastAPI application entry point for RentSaathi."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db import init_db
from app.routers import auth, bookings, inspections, owner, public, settings, vehicles


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database tables on startup
    init_db()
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
app.include_router(settings.router)
app.include_router(vehicles.router)
app.include_router(bookings.router)
app.include_router(inspections.router)


@app.get("/health", tags=["health"])
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "app": "RentSaathi"}
