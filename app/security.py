import hashlib, hmac, os, secrets, time
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import jwt
from fastapi import Depends, HTTPException, Header
from sqlalchemy.orm import Session
from .config import (SECRET_KEY, ACCESS_TOKEN_MINUTES, REFRESH_TOKEN_DAYS,
                     JWT_ISSUER, JWT_AUDIENCE)
from .db import get_db
from .models import User


def hash_password(pw: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000)
    return salt.hex() + "$" + dk.hex()


def verify_password(pw: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split("$")
        dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt_hex), 200_000)
        return hmac.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


_login_failures: dict[str, list[float]] = defaultdict(list)


def make_token(user_id: int) -> str:
    now = int(time.time())
    return jwt.encode({
        "sub": str(user_id),
        "iat": now,
        "nbf": now,
        "exp": now + ACCESS_TOKEN_MINUTES * 60,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "jti": secrets.token_urlsafe(16),
        "typ": "access",
    }, SECRET_KEY, algorithm="HS256")


def make_refresh_token() -> tuple[str, str]:
    raw = secrets.token_urlsafe(48)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    return raw, digest


def refresh_expiry() -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=REFRESH_TOKEN_DAYS)


def record_login_failure(key: str) -> int:
    now = time.time()
    items = [x for x in _login_failures[key] if now - x < 15 * 60]
    items.append(now)
    _login_failures[key] = items
    return len(items)


def clear_login_failures(key: str) -> None:
    _login_failures.pop(key, None)


def login_delay(key: str) -> int:
    failures = len([x for x in _login_failures[key] if time.time() - x < 15 * 60])
    if failures >= 10:
        return 900
    if failures >= 5:
        return 60
    if failures >= 3:
        return 5
    return 0


def current_user(authorization: str = Header(default=""), db: Session = Depends(get_db)) -> User:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Sign in required.")
    try:
        data = jwt.decode(
            authorization[7:], SECRET_KEY, algorithms=["HS256"],
            issuer=JWT_ISSUER, audience=JWT_AUDIENCE,
            options={"require": ["sub", "exp", "iat", "iss", "aud", "jti"]},
        )
        user = db.get(User, int(data["sub"]))
    except Exception:
        raise HTTPException(401, "Session expired. Sign in again.")
    if not user:
        raise HTTPException(401, "Account not found.")
    return user
