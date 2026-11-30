"""Owner chat linking service using single-use 10-minute expiring hashed link codes."""
import datetime
import hashlib
import secrets
from typing import Optional, Union
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import LinkCode, Owner


LINK_CODE_EXPIRY_MINUTES = 10


def _hash_code(code: str) -> str:
    """Hash the link code using SHA-256 for secure storage."""
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def generate_link_code(db: Session) -> str:
    """Generate and store a hashed, single-use link code that expires in 10 minutes."""
    # 6-character uppercase alphanumeric code
    raw_code = secrets.token_hex(3).upper()
    hashed = _hash_code(raw_code)
    expires_at = datetime.datetime.utcnow() + datetime.timedelta(minutes=LINK_CODE_EXPIRY_MINUTES)

    link_entry = LinkCode(
        code_hash=hashed,
        expires_at=expires_at,
        used=False,
    )
    db.add(link_entry)
    db.commit()
    db.refresh(link_entry)
    return raw_code


def link_owner_chat(
    arg1: Optional[Union[Session, str]] = None,
    arg2: Optional[str] = None,
    arg3: Optional[str] = None,
    arg4: Optional[Union[str, int]] = None,
    code: Optional[str] = None,
    channel: Optional[str] = None,
    chat_id: Optional[Union[str, int]] = None,
    db: Optional[Session] = None,
) -> bool:
    """
    Verify single-use link code and bind telegram chat ID to the owner account.
    Supports both signatures:
    - link_owner_chat(code, channel, chat_id, db=None)
    - link_owner_chat(db, code, channel, chat_id)
    - link_owner_chat(code=code, channel=channel, chat_id=chat_id, db=db)
    """
    if isinstance(arg1, Session):
        session = arg1
        resolved_code = str(arg2)
        resolved_channel = str(arg3)
        resolved_chat_id = str(arg4)
    elif arg1 is not None:
        session = db or SessionLocal()
        resolved_code = str(arg1)
        resolved_channel = str(arg2) if arg2 is not None else str(channel or "")
        resolved_chat_id = str(arg3) if arg3 is not None else str(chat_id or "")
    else:
        session = db or SessionLocal()
        resolved_code = str(code or "")
        resolved_channel = str(channel or "")
        resolved_chat_id = str(chat_id or "")

    code_clean = resolved_code.strip().upper()
    hashed = _hash_code(code_clean)

    now = datetime.datetime.utcnow()
    link_record = (
        session.query(LinkCode)
        .filter(LinkCode.code_hash == hashed)
        .first()
    )

    if not link_record:
        raise ValueError("Invalid link code.")

    if link_record.used:
        raise ValueError("This link code has already been used.")

    if link_record.expires_at < now:
        raise ValueError("This link code has expired.")

    owner = session.query(Owner).first()
    if not owner:
        raise ValueError("No owner account found. Please perform first-run setup first.")

    # Mark as used and update owner chat ID
    link_record.used = True
    owner.telegram_chat_id = str(resolved_chat_id)
    session.commit()
    session.refresh(owner)
    return True
