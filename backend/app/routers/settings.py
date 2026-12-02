"""Settings router."""
import json
from typing import List
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import get_db
from app.dependencies import get_current_owner
from app.models import Setting
from app.schemas.settings import SettingResponse, SettingUpdate

router = APIRouter(prefix="/settings", tags=["settings"])


def get_or_create_settings(db: Session) -> Setting:
    """Retrieve settings or lazily create the single row with neutral defaults."""
    setting = db.query(Setting).first()
    if not setting:
        setting = Setting(
            shop_name="RentSaathi Two-Wheeler Rentals",
            advance_percent=20.0,
            currency="INR",
            rate_limit_per_minute=10,
            daily_llm_call_cap=500,
            verification_required=False,
            deposit_amount=0.0,
            id_retention_days=30,
            rental_terms_text="",
            allowed_vehicle_classes="[]",
        )
        db.add(setting)
        db.commit()
        db.refresh(setting)
    return setting


@router.get("", response_model=SettingResponse)
def get_settings(
    db: Session = Depends(get_db),
    _owner: dict = Depends(get_current_owner),
):
    """Get shop settings. Created lazily on first read with neutral defaults."""
    return get_or_create_settings(db)


@router.put("", response_model=SettingResponse)
def update_settings(
    payload: SettingUpdate,
    db: Session = Depends(get_db),
    _owner: dict = Depends(get_current_owner),
):
    """Update shop settings (owner only)."""
    setting = get_or_create_settings(db)
    setting.shop_name = payload.shop_name.strip()
    setting.advance_percent = payload.advance_percent
    setting.currency = payload.currency.strip().upper()
    setting.rate_limit_per_minute = payload.rate_limit_per_minute
    setting.daily_llm_call_cap = payload.daily_llm_call_cap
    setting.verification_required = payload.verification_required
    setting.deposit_amount = float(payload.deposit_amount)
    setting.id_retention_days = payload.id_retention_days
    setting.rental_terms_text = (payload.rental_terms_text or "").strip()
    cleaned_classes: List[str] = list(
        dict.fromkeys(c.strip().upper() for c in (payload.allowed_vehicle_classes or []) if c.strip())
    )
    setting.allowed_vehicle_classes = json.dumps(cleaned_classes)
    db.commit()
    db.refresh(setting)
    return setting
