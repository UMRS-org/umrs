"""Login helpers for JWT-provided client connection hints.

Claims are unverified display/configuration input. The gateway remains the
authentication and authority boundary; these helpers only avoid asking a user
for values already supplied by the operator in the token.
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from umrs.shared.connection_profiles import is_this_machine, local_store_url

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


def _advertised_services(gateway_url: str, api_key: str) -> dict[str, Any]:
    """The ``services`` of the server's connect-info; ``{}`` when it gives none."""
    url = f"{gateway_url.rstrip('/')}/gw/ops/connect-info"
    try:
        request = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(request, timeout=10) as resp:
            services = json.loads(resp.read().decode("utf-8")).get("services")
    except Exception:  # noqa: BLE001 — login goes on without a store address
        return {}
    return services if isinstance(services, dict) else {}


def _url_host(url: Any) -> str:
    """The host of an http(s) URL, or ``""``."""
    try:
        parts = urlsplit(str(url or ""))
        return (parts.hostname or "") if parts.scheme in ("http", "https") else ""
    except ValueError:
        return ""


def login_store_url(
    host: str, tunnel_mode: bool, gateway_url: str | None, api_key: str
) -> str | None:
    """The store address login writes: the one the server advertises, else the
    one of a development server on this machine, else None.

    An advertised loopback address is the server's own; it counts only when
    the server runs on this machine.
    """
    local = local_store_url(host, tunnel_mode)
    if not gateway_url:
        return local
    advertised = _advertised_services(gateway_url, api_key).get("s3_url")
    store_host = _url_host(advertised)
    if store_host and (local or not is_this_machine(store_host)):
        return str(advertised)
    return local
