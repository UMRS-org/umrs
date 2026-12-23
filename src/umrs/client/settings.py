"""Where the gateway is and which token to send: one look-up for every client.

Order: an argument, then the environment, then the selected ``umrs`` profile
and the ``.token`` file beside it. Without a token there, the login that R4
stored on this computer for the same address is used (``r4_login``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from umrs.client.r4_login import r4_login_token
from umrs.shared.connection_profiles import ResolvedConnection, resolve_connection

GATEWAY_URL_ENV = "UMRS_GATEWAY_URL"
# The first two are the order of the ``umrs`` command.
TOKEN_ENV = ("UMRS_JWT_TOKEN", "UMRS_API_KEY", "UMRS_JWT")


@dataclass(frozen=True)
class GatewayAccess:
    """An address and a token, and where they come from."""

    url: str
    token: str | None = field(default=None, repr=False)
    profile_url: str | None = None
    token_from_profile: bool = False

    @property
    def token_is_for_another_address(self) -> bool:
        """A saved token next to an address that its profile does not name."""
        if not self.token or not self.token_from_profile:
            return False
        return self.url.rstrip("/") != (self.profile_url or "").rstrip("/")


def _from_environment(names: tuple[str, ...]) -> str | None:
    return next((os.environ[name] for name in names if os.environ.get(name)), None)


def profile_token(profile_path: str | None) -> str | None:
    """The token saved beside a profile by ``umrs login``."""
    if not profile_path:
        return None
    token_path = Path(profile_path).with_suffix(".token")
    if not token_path.is_file():
        return None
    return token_path.read_text(encoding="utf-8").strip() or None


def api_prefix_from_environment() -> str:
    """``/gw`` behind the gateway; ``/umrs`` for a server without one."""
    prefix = os.environ.get("UMRS_API_PREFIX", "/gw")
    if prefix not in ("/gw", "/umrs"):
        raise ValueError("UMRS_API_PREFIX must be /gw (edge) or /umrs (direct sidecar)")
    return prefix


def _connection(
    profile_name: str | None, *, complete: bool
) -> ResolvedConnection | None:
    if complete and not profile_name:
        return None
    return resolve_connection(explicit_profile_name=profile_name)


def resolve_gateway(
    *,
    gateway_url: str | None = None,
    token: str | None = None,
    profile_name: str | None = None,
    url_env: tuple[str, ...] = (GATEWAY_URL_ENV,),
    token_env: tuple[str, ...] = TOKEN_ENV,
) -> GatewayAccess:
    """Find the address and the token. The profile is read only when needed."""
    url = gateway_url or _from_environment(url_env)
    token = token or _from_environment(token_env)
    connection = _connection(profile_name, complete=bool(url and token))
    profile_url = getattr(connection, "gateway_url", None)
    url = url or profile_url
    if not url:
        raise ValueError(
            "No UMRS gateway configured. Run `umrs login <JWT>` or set UMRS_GATEWAY_URL."
        )
    if token:
        return GatewayAccess(url, token, profile_url)
    saved = profile_token(getattr(connection, "profile_path", None))
    if saved:
        return GatewayAccess(url, saved, profile_url, token_from_profile=True)
    login = r4_login_token(url, getattr(connection, "profile_name", None))
    return GatewayAccess(url, login, profile_url)
