"""Authentication routes for owner account setup and login."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Owner
from app.schemas.auth import (
    OwnerInfo,
    OwnerLoginRequest,
    OwnerSetupRequest,
    OwnerStatusResponse,
    TokenResponse,
)
from app.services.auth import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/status", response_model=OwnerStatusResponse)
def get_auth_status(db: Session = Depends(get_db)):
    """Check whether an owner account already exists."""
    owner_exists = db.query(Owner).first() is not None
    return {"owner_exists": owner_exists}


@router.post("/setup", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def first_run_setup(payload: OwnerSetupRequest, db: Session = Depends(get_db)):
    """
    First-run setup that creates the initial owner account.
    Returns 409 Conflict if any owner already exists.
    """
    existing_owner = db.query(Owner).first()
    if existing_owner is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An owner account already exists. First-run setup is only available once.",
        )

    # Create new owner
    owner = Owner(
        email=payload.email.lower().strip(),
        password_hash=hash_password(payload.password),
        telegram_chat_id=None,
    )
    db.add(owner)
    db.commit()
    db.refresh(owner)

    token = create_access_token(owner)
    return {
        "access_token": token,
        "token_type": "bearer",
        "owner": {
            "id": owner.id,
            "email": owner.email,
            "telegram_chat_id": owner.telegram_chat_id,
            "chat_linked": bool(owner.telegram_chat_id),
        },
    }


@router.post("/login", response_model=TokenResponse)
def login(payload: OwnerLoginRequest, db: Session = Depends(get_db)):
    """Authenticate owner with email and password and return a JWT access token."""
    owner = db.query(Owner).filter(Owner.email == payload.email.lower().strip()).first()
    if not owner or not verify_password(payload.password, owner.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(owner)
    return {
        "access_token": token,
        "token_type": "bearer",
        "owner": {
            "id": owner.id,
            "email": owner.email,
            "telegram_chat_id": owner.telegram_chat_id,
            "chat_linked": bool(owner.telegram_chat_id),
        },
    }
