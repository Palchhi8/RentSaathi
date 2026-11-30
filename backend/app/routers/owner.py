"""Owner-specific router for chat linking and profile."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies import get_current_owner
from app.models import Owner
from app.schemas.auth import LinkCodeResponse, OwnerInfo
from app.services.owner_chat import generate_link_code

router = APIRouter(prefix="/owner", tags=["owner"])


@router.post("/link-code", response_model=LinkCodeResponse)
def create_link_code(
    db: Session = Depends(get_db),
    _owner: Owner = Depends(get_current_owner),
):
    """
    Generate a single-use 6-character linking code that expires in 10 minutes.
    Stored hashed in the database.
    """
    code = generate_link_code(db)
    return {
        "code": code,
        "expires_in_seconds": 600,
        "message": f"Send '/link {code}' to the RentSaathi Telegram bot within 10 minutes.",
    }


@router.get("/me", response_model=OwnerInfo)
def get_owner_profile(
    owner: Owner = Depends(get_current_owner),
):
    """Show owner details and whether a Telegram chat is linked."""
    return {
        "id": owner.id,
        "email": owner.email,
        "telegram_chat_id": owner.telegram_chat_id,
        "chat_linked": bool(owner.telegram_chat_id),
    }
