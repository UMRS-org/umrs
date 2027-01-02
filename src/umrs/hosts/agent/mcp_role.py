"""Validate MCP offers and delegate their two instance lifecycle operations.

Credential opening, secret storage, network policy, and agent-loop dispatch
belong to the caller.  This primitive receives an already-opened-credentials
provider and an :class:`InlineMcpRuntime`-compatible object.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from umrs.hosts.agent.guard import OfferRefused, read_mcp_offer
from umrs.hosts.mcp_launch import InlineMcpRuntime, McpInstanceConfig
from umrs.mcp.credential_seal import InstanceCredentials

CredentialProvider = Callable[[tuple[str, ...]], InstanceCredentials | None]


class McpRole:
    """The standalone agent-side MCP role, with policy supplied by its caller."""

    def __init__(
        self,
        runtime: InlineMcpRuntime,
        credential_provider: CredentialProvider | None = None,
        allowed_images: frozenset[str] = frozenset(),
    ) -> None:
        self._runtime = runtime
        self._credential_provider = credential_provider
        self._allowed_images = frozenset(allowed_images)

    def launch(self, document: Any) -> str:
        """Launch only the instance and attempt named by a valid MCP offer."""
        offer = read_mcp_offer(document, self._allowed_images)
        credentials = self._credentials(offer.cfg)
        return self._runtime.launch_mcp(offer.cfg, credentials)

    def teardown(self, document: Any) -> None:
        """Tear down only the instance and attempt named by a valid MCP offer."""
        offer = read_mcp_offer(document, self._allowed_images)
        self._runtime.teardown_attempt(offer.instance_id, offer.attempt_id)

    def _credentials(self, cfg: McpInstanceConfig) -> InstanceCredentials | None:
        if not cfg.credentials:
            return None
        if self._credential_provider is None:
            raise OfferRefused("credential_provider_unavailable")
        try:
            opened = self._credential_provider(cfg.credentials)
        except Exception:  # noqa: BLE001 - the injected provider is a trust boundary
            raise OfferRefused("credential_provider_failed") from None
        if opened is None:
            raise OfferRefused("credentials_unavailable")
        if not isinstance(opened, InstanceCredentials):
            raise OfferRefused("credentials_invalid")
        if set(opened.keys) != set(cfg.credentials):
            raise OfferRefused("credentials_invalid")
        return opened


__all__ = ["CredentialProvider", "McpRole"]
