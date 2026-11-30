"""Authentication and password hashing utilities using bcrypt and PyJWT."""
import datetime
from typing import Optional
import bcrypt
import jwt

from app.config import settings
from app.models import Owner

ALGORITHM = "HS256"
DEFAULT_EXPIRATION_DAYS = 7


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            hashed_password.encode("utf-8"),
        )
    except Exception:
        return False


def create_access_token(owner: Owner, expires_delta: Optional[datetime.timedelta] = None) -> str:
    """Create a signed JWT token for the owner."""
    if expires_delta:
        expire = datetime.datetime.utcnow() + expires_delta
    else:
        expire = datetime.datetime.utcnow() + datetime.timedelta(days=DEFAULT_EXPIRATION_DAYS)

    payload = {
        "sub": str(owner.id),
        "email": owner.email,
        "exp": expire,
        "iat": datetime.datetime.utcnow(),
    }
    encoded_jwt = jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)
    return encoded_jwt


def decode_access_token(token: str) -> dict:
    """Decode and validate a signed JWT token."""
    return jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM])
