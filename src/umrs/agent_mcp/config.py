"""UMRS-native connection configuration for the agent MCP adapter."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from umrs.client.settings import api_prefix_from_environment, resolve_gateway
from umrs.client.transport import validate_gateway_url


@dataclass(frozen=True)
class MCPConfig:
    gateway_url: str
    api_key: str | None = field(repr=False)
    timeout: float = 30.0
    api_prefix: str = "/gw"
    max_risk: str = "safe"
    output_char_budget: int = 32_000

    def __post_init__(self) -> None:
        object.__setattr__(self, "gateway_url", validate_gateway_url(self.gateway_url))
        if self.max_risk not in {"safe", "elevated"}:
            raise ValueError("UMRS_MCP_MAX_RISK must be safe or elevated")
        if not 1000 <= self.output_char_budget <= 200_000:
            raise ValueError(
                "UMRS_MCP_OUTPUT_CHAR_BUDGET must be between 1000 and 200000"
            )
        if not 0 < self.timeout <= 600:
            raise ValueError("UMRS MCP timeout must be between 0 and 600 seconds")


def resolve_config(
    *,
    gateway_url: str | None = None,
    api_key: str | None = None,
    profile_name: str | None = None,
    timeout: float | None = None,
) -> MCPConfig:
    """Resolve flags/env first, then only the selected UMRS profile/token."""
    access = resolve_gateway(
        gateway_url=gateway_url,
        token=api_key,
        profile_name=profile_name,
        token_env=("UMRS_API_KEY", "UMRS_JWT"),
    )
    if access.token_is_for_another_address:
        raise ValueError(
            f"The saved token is not for {access.url}. "
            "Run `umrs login` for that address."
        )
    prefix = api_prefix_from_environment()
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.environ.get("UMRS_MCP_TIMEOUT", "30"))
    )
    if resolved_timeout <= 0:
        raise ValueError("UMRS MCP timeout must be positive")
    return MCPConfig(
        gateway_url=validate_gateway_url(access.url),
        api_key=access.token,
        timeout=resolved_timeout,
        api_prefix=prefix,
        max_risk=os.environ.get("UMRS_MCP_MAX_RISK", "safe"),
        output_char_budget=int(os.environ.get("UMRS_MCP_OUTPUT_CHAR_BUDGET", "32000")),
    )
