"""Environment-only credentials and bounded standalone-server configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import SplitResult, urlparse

RISK_LEVELS = frozenset({"safe", "elevated"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_OUTPUT_BUDGET = 32_000


def _valid_gateway_parts(parsed: SplitResult) -> bool:
    has_bad_parts = parsed.query or parsed.fragment or parsed.username or parsed.password
    return parsed.scheme in {"http", "https"} and bool(parsed.hostname) and not has_bad_parts


def validate_gateway_url(value: str) -> str:
    """Return a normalized gateway root, requiring HTTPS off loopback."""
    url = value.strip().rstrip("/")
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if not _valid_gateway_parts(parsed):
        raise ValueError("UMRS_GATEWAY_URL must be an HTTP(S) gateway root without credentials")
    if parsed.scheme != "https" and host not in _LOOPBACK_HOSTS:
        raise ValueError("UMRS_GATEWAY_URL must use HTTPS except on loopback")
    return url


def _bounded_int(name: str, value: str, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


@dataclass(frozen=True)
class MCPConfig:
    """One per-user, per-site MCP process; the token is hidden from repr."""

    gateway_url: str
    gateway_token: str = field(repr=False)
    max_risk: str = "safe"
    timeout_seconds: int = 30
    output_char_budget: int = _DEFAULT_OUTPUT_BUDGET

    def __post_init__(self) -> None:
        object.__setattr__(self, "gateway_url", validate_gateway_url(self.gateway_url))
        if not self.gateway_token.strip():
            raise ValueError("UMRS_GATEWAY_TOKEN is required")
        if self.max_risk not in RISK_LEVELS:
            raise ValueError("UMRS_MCP_MAX_RISK must be safe or elevated")
        _bounded_int("UMRS_MCP_TIMEOUT_SECONDS", str(self.timeout_seconds), 1, 600)
        _bounded_int("UMRS_MCP_OUTPUT_CHAR_BUDGET", str(self.output_char_budget), 1000, 200_000)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "MCPConfig":
        """Build configuration from UMRS-owned environment names only."""
        values = os.environ if env is None else env
        timeout = values.get("UMRS_MCP_TIMEOUT_SECONDS", "30")
        budget = values.get("UMRS_MCP_OUTPUT_CHAR_BUDGET", str(_DEFAULT_OUTPUT_BUDGET))
        return cls(
            gateway_url=values.get("UMRS_GATEWAY_URL", ""),
            gateway_token=values.get("UMRS_GATEWAY_TOKEN", ""),
            max_risk=values.get("UMRS_MCP_MAX_RISK", "safe"),
            timeout_seconds=_bounded_int("UMRS_MCP_TIMEOUT_SECONDS", timeout, 1, 600),
            output_char_budget=_bounded_int("UMRS_MCP_OUTPUT_CHAR_BUDGET", budget, 1000, 200_000),
        )
