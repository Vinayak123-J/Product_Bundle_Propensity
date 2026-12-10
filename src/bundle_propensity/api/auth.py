"""Authentication, HMAC bearer tokens, X-API-Key verification, and role guards."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, Header, HTTPException, status

from bundle_propensity.api.dependencies import get_app_settings, get_user_repository
from bundle_propensity.config import Settings
from bundle_propensity.db import DuplicateUserError, UserRepository


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: str
    auth_method: str


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def create_access_token(
    *,
    username: str,
    role: str,
    secret: str,
    ttl_seconds: int = 28800,
) -> str:
    """Create a signed stateless bearer token."""
    now = int(time.time())
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload_dict = {"sub": username, "role": role, "iat": now, "exp": now + ttl_seconds}
    payload = _b64url_encode(json.dumps(payload_dict, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(signature)}"


def decode_access_token(token: str, secret: str) -> dict[str, Any]:
    """Validate token signature and expiry, returning decoded claims."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid token format.")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
        payload_bytes = _b64url_decode(payload_b64)
        claims = json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed bearer token.") from exc

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid token signature.")
    if int(claims.get("exp", 0)) < int(time.time()):
        raise ValueError("Token has expired. Please sign in again.")
    if not claims.get("sub") or claims.get("role") not in {"admin", "viewer"}:
        raise ValueError("Token claims are incomplete.")
    return claims


def require_current_user(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_app_settings),
) -> AuthenticatedUser:
    """Authenticate requests via Bearer token or configured X-API-Key header."""
    if x_api_key and settings.api_key:
        if hmac.compare_digest(x_api_key, settings.api_key):
            return AuthenticatedUser(username="api_key", role="admin", auth_method="api_key")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authorization header must use Bearer token format.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            claims = decode_access_token(token.strip(), settings.auth_secret)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        return AuthenticatedUser(
            username=str(claims["sub"]),
            role=str(claims["role"]),
            auth_method="bearer",
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Provide a Bearer token or valid X-API-Key.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_admin(
    current_user: AuthenticatedUser = Depends(require_current_user),
) -> AuthenticatedUser:
    """Restrict route access to users with the admin role."""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role is required for this operation.",
        )
    return current_user


def bootstrap_users_from_settings(user_repo: UserRepository, settings: Settings) -> None:
    """Seed optional bootstrap accounts from environment variables if missing."""
    if not user_repo.store.is_connected:
        return
    pairs = [
        (settings.bootstrap_admin_user, settings.bootstrap_admin_password, "admin"),
        (settings.bootstrap_viewer_user, settings.bootstrap_viewer_password, "viewer"),
    ]
    for username, password, role in pairs:
        if username.strip() and password:
            try:
                if user_repo.get_user(username) is None:
                    user_repo.create_user(username=username, password=password, role=role)
            except (DuplicateUserError, Exception):
                continue
