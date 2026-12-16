"""Authentication, password hashing, signed sessions, and CSRF protection."""

import hashlib
import hmac
import secrets
from typing import Optional
from fastapi import Depends, HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy.orm import Session

from app.config import settings
from app.database.database import get_db
from app.models.user import User


_serializer = URLSafeTimedSerializer(settings.SECRET_KEY, salt="lumen-auth-v1")
SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32
    )
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash."""
    try:
        scheme, salt_hex, hash_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        derived = hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def create_session_token(user_id: int) -> str:
    """Create a signed session cookie token."""
    return _serializer.dumps({"uid": user_id, "nonce": secrets.token_hex(8)})


def decode_session_token(token: str) -> Optional[int]:
    """Verify and decode a signed session cookie token."""
    try:
        data = _serializer.loads(token, max_age=SESSION_MAX_AGE_SECONDS)
        uid = data.get("uid")
        return int(uid) if uid is not None else None
    except (BadSignature, SignatureExpired, ValueError, TypeError):
        return None


def generate_csrf_token(session_token: str = "") -> str:
    """Generate a CSRF token bound to the current session."""
    return _serializer.dumps({"csrf": secrets.token_hex(16), "s": session_token[:16]})


def get_current_user_optional(
    request: Request, db: Session = Depends(get_db)
) -> Optional[User]:
    """Return the authenticated User if a valid session cookie is present, else None."""
    token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not token:
        return None
    user_id = decode_session_token(token)
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_current_user(
    user: Optional[User] = Depends(get_current_user_optional),
) -> User:
    """FastAPI dependency requiring an authenticated user for API routes."""
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to continue.",
        )
    return user
