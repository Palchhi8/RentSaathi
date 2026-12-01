"""Database connection and session management with SQLite WAL concurrency."""
import os
from typing import Generator, Optional
from sqlalchemy import create_engine, event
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


def init_db(engine_override: Optional[Engine] = None) -> None:
    """
    Initialize database schema.
    Imports models inside init_db() so tables get created as required by spec.
    """
    from app import models  # noqa: F401
    
    target_engine = engine_override or engine
    Base.metadata.create_all(bind=target_engine)


def get_db() -> Generator[Session, None, None]:
    """Dependency yielding a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
