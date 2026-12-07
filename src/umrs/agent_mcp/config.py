"""UMRS-native connection configuration for the agent MCP adapter."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from umrs.shared.connection_profiles import resolve_connection


@dataclass(frozen=True)
class MCPConfig:
    gateway_url: str
    api_key: str | None
    timeout: float = 30.0
    api_prefix: str = "/gw"


def _profile_token(profile_path: str | None) -> str | None:
    if not profile_path:
        return None
    token_path = Path(profile_path).with_suffix(".token")
    if not token_path.is_file():
        return None
    return token_path.read_text(encoding="utf-8").strip() or None


def _validate_gateway_url(value: str) -> str:
    url = value.rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("UMRS gateway URL must be an absolute http(s) URL")
    if parsed.query or parsed.fragment:
        raise ValueError("UMRS gateway URL must not contain a query or fragment")
    return url


def _first_value(*values: Any) -> Any:
    for value in values:
        if value:
            return value
    return None


def _needs_profile(
    profile_name: str | None, url: str | None, token: str | None
) -> bool:
    if profile_name:
        return True
    return not url or not token


def resolve_config(
    *,
    gateway_url: str | None = None,
    api_key: str | None = None,
    profile_name: str | None = None,
    timeout: float | None = None,
) -> MCPConfig:
    """Resolve flags/env first, then only the selected UMRS profile/token."""
    url = _first_value(gateway_url, os.environ.get("UMRS_GATEWAY_URL"))
    token = _first_value(
        api_key, os.environ.get("UMRS_API_KEY"), os.environ.get("UMRS_JWT")
    )
    connection = (
        resolve_connection(explicit_profile_name=profile_name)
        if _needs_profile(profile_name, url, token)
        else None
    )
    url = _first_value(url, connection.gateway_url if connection else None)
    if not url:
        raise ValueError(
            "No UMRS gateway configured. Run `umrs login <JWT>` or set UMRS_GATEWAY_URL."
        )
    token = _first_value(
        token, _profile_token(connection.profile_path if connection else None)
    )
    prefix = os.environ.get("UMRS_API_PREFIX", "/gw")
    if prefix not in ("/gw", "/umrs"):
        raise ValueError("UMRS_API_PREFIX must be /gw (edge) or /umrs (direct sidecar)")
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.environ.get("UMRS_MCP_TIMEOUT", "30"))
    )
    if resolved_timeout <= 0:
        raise ValueError("UMRS MCP timeout must be positive")
    return MCPConfig(
        gateway_url=_validate_gateway_url(url),
        api_key=token,
        timeout=resolved_timeout,
        api_prefix=prefix,
    )
