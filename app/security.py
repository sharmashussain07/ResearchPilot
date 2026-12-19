import hashlib, hmac, os, secrets, time
from datetime import datetime, timezone, timedelta
import jwt
from fastapi import Depends, HTTPException, Header
from sqlalchemy.orm import Session
from sqlalchemy import select, delete, text
from sqlalchemy.exc import IntegrityError
from .config import (SECRET_KEY, ACCESS_TOKEN_MINUTES, REFRESH_TOKEN_DAYS,
                     JWT_ISSUER, JWT_AUDIENCE, AUTH_LIMIT_WINDOW_SECONDS,
                     AUTH_IP_LIMIT, AUTH_ACCOUNT_LIMIT)
from .db import get_db
from .models import User, RateLimitCounter, RevokedAccessToken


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


def increment_limited(db: Session, scope: str, key: str, limit: int,
                      window_seconds: int = AUTH_LIMIT_WINDOW_SECONDS) -> tuple[bool, int]:
    import time as sleep_time
    now = datetime.now(timezone.utc)
    db.execute(delete(RateLimitCounter).where(RateLimitCounter.expires_at <= now))
    db.commit()
    sqlite = str(db.get_bind().url).startswith("sqlite")
    for attempt in range(30):
        if sqlite:
            try:
                connection = db.connection()
                connection.exec_driver_sql("PRAGMA busy_timeout=5000")
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            except Exception:
                db.rollback()
                sleep_time.sleep(0.02)
                continue
        row = db.scalar(
            select(RateLimitCounter).where(
                RateLimitCounter.scope == scope,
                RateLimitCounter.key == key,
            ).with_for_update()
        )
        if not row:
            row = RateLimitCounter(
                scope=scope,
                key=key,
                count=1,
                expires_at=now + timedelta(seconds=window_seconds),
            )
            db.add(row)
            try:
                db.commit()
                return True, 1
            except IntegrityError:
                db.rollback()
                sleep_time.sleep(0.02)
                continue
        expires = row.expires_at.replace(tzinfo=timezone.utc) if row.expires_at.tzinfo is None else row.expires_at
        if expires <= now:
            row.count = 1
            row.expires_at = now + timedelta(seconds=window_seconds)
            row.updated_at = now
            db.commit()
            return True, 1
        try:
            db.execute(text(
                "UPDATE rate_limit_counters "
                "SET count = count + 1, updated_at = :now "
                "WHERE scope = :scope AND key = :key"
            ), {"now": now, "scope": scope, "key": key})
            db.commit()
            count = db.scalar(text(
                "SELECT count FROM rate_limit_counters "
                "WHERE scope = :scope AND key = :key"
            ), {"scope": scope, "key": key}) or 0
            return count <= limit, count
        except IntegrityError:
            db.rollback()
            continue
    return False, limit + 1


def clear_limit(db: Session, scope: str, key: str) -> None:
    db.execute(
        delete(RateLimitCounter).where(
            RateLimitCounter.scope == scope,
            RateLimitCounter.key == key,
        )
    )
    db.commit()


def cleanup_expired_limits(db: Session) -> None:
    now = datetime.now(timezone.utc)
    db.execute(delete(RateLimitCounter).where(RateLimitCounter.expires_at <= now))
    db.commit()


def current_user(authorization: str = Header(default=""), db: Session = Depends(get_db)) -> User:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Sign in required.")
    try:
        data = jwt.decode(
            authorization[7:], SECRET_KEY, algorithms=["HS256"],
            issuer=JWT_ISSUER, audience=JWT_AUDIENCE,
            options={"require": ["sub", "exp", "iat", "iss", "aud", "jti"]},
        )
        user_id = int(data["sub"])
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        raise HTTPException(401, "Session expired. Sign in again.")
    revoked = db.scalar(select(RevokedAccessToken).where(
        RevokedAccessToken.jti == data["jti"],
    ))
    if revoked:
        raise HTTPException(401, "Session expired. Sign in again.")
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(401, "Account not found.")
    return user
