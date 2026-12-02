"""Database connection and session management with SQLite WAL concurrency."""
import os
from typing import Generator, Optional
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session


DEFAULT_DB_URL = "sqlite:///./rentsaathi.db"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False, "timeout": 30}
    if DATABASE_URL.startswith("sqlite")
    else {},
)


@event.listens_for(Engine, "connect")
def _configure_sqlite_pragma(dbapi_connection, connection_record) -> None:
    """Enable WAL journal mode and generous busy_timeout for concurrent bot + API access."""
    module_name = getattr(type(dbapi_connection), "__module__", "")
    if "sqlite" in module_name:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA busy_timeout=30000;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
        finally:
            cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy declarative models."""
    pass


def _ensure_sqlite_columns(target_engine: Engine) -> None:
    """Safely add newly introduced columns to existing SQLite tables if absent."""
    if not str(target_engine.url).startswith("sqlite"):
        return

    expected_additions = {
        "settings": {
            "verification_required": "BOOLEAN NOT NULL DEFAULT 0",
            "deposit_amount": "FLOAT NOT NULL DEFAULT 0.0",
            "id_retention_days": "INTEGER NOT NULL DEFAULT 30",
            "rental_terms_text": "TEXT NOT NULL DEFAULT ''",
            "allowed_vehicle_classes": "TEXT NOT NULL DEFAULT '[]'",
        },
        "bookings": {
            "deposit_amount": "FLOAT NOT NULL DEFAULT 0.0",
            "deposit_held": "FLOAT NOT NULL DEFAULT 0.0",
            "deposit_resolution": "VARCHAR(20) NOT NULL DEFAULT 'none'",
            "deposit_deducted": "FLOAT NOT NULL DEFAULT 0.0",
            "deposit_refunded": "FLOAT NOT NULL DEFAULT 0.0",
        },
        "customer_profiles": {
            "licence_last4": "VARCHAR(8)",
            "dob": "DATE",
            "issue_state": "VARCHAR(80)",
            "vehicle_classes_json": "TEXT NOT NULL DEFAULT '[]'",
            "checks_json": "TEXT NOT NULL DEFAULT '[]'",
            "selfie_code": "VARCHAR(20)",
            "step_attempts": "INTEGER NOT NULL DEFAULT 0",
        },
        "verification_docs": {
            "image_phash": "VARCHAR(64)",
        },
        "booking_drafts": {
            "candidate_vehicle_ids_json": "TEXT NOT NULL DEFAULT '[]'",
        },
    }

    insp = inspect(target_engine)
    with target_engine.begin() as conn:
        for table_name, cols in expected_additions.items():
            if not insp.has_table(table_name):
                continue
            existing = {c["name"] for c in insp.get_columns(table_name)}
            for col_name, ddl in cols.items():
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {ddl}"))


def init_db(engine_override: Optional[Engine] = None) -> None:
    """
    Initialize database schema.
    Imports models inside init_db() so tables get created as required by spec.
    """
    from app import models  # noqa: F401
    
    target_engine = engine_override or engine
    Base.metadata.create_all(bind=target_engine)
    _ensure_sqlite_columns(target_engine)


def get_db() -> Generator[Session, None, None]:
    """Dependency yielding a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
