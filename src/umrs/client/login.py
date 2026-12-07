"""Login helpers for JWT-provided client connection hints.

Claims are unverified display/configuration input. The gateway remains the
authentication and authority boundary; these helpers only avoid asking a user
for values already supplied by the operator in the token.
"""

from __future__ import annotations

import re
from typing import Any

_PROFILE_NAME_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_profile_name(name: str) -> str:
    """Return a non-empty profile filename component with safe characters."""
    sanitized = _PROFILE_NAME_SAFE_CHARS.sub("", name.strip())
    return sanitized or "default"


def _claim_text(claims: dict[str, Any], name: str) -> str | None:
    value = claims.get(name)
    if not isinstance(value, str):
        return None
    return value.strip() or None


def apply_jwt_connection_hints(args: Any, claims: dict[str, Any] | None) -> None:
    """Backfill absent login flags from a decoded JWT, never override flags."""
    if not claims:
        return
    if not getattr(args, "gateway_url", None):
        args.gateway_url = _claim_text(claims, "gateway_url")
    if not getattr(args, "profile_name", None):
        profile = _claim_text(claims, "profile")
        args.profile_name = sanitize_profile_name(profile) if profile else None
    if not getattr(args, "username", None):
        args.username = _claim_text(claims, "sub")
