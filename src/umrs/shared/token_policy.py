"""Which older token classes this server still accepts (ADR-137 D-17).

``JWT_LEGACY_HS256`` (shared-secret tokens) and ``JWT_IDP_DIRECT`` (tokens of
the identity provider) each take ``accept`` (default), ``report`` (accept, and
log who still uses one) or ``refuse``. ``JWT_IDP_CLIENT_CHECK`` (``off``,
``report``, ``enforce``) compares the application a provider token was issued
to with ``JWT_IDP_CLIENT_IDS``. A log line holds the user, never the token.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .site_tokens import JWTSettingsError, comma_list

logger = logging.getLogger(__name__)

CLASS_MODES = ("accept", "report", "refuse")
CHECK_MODES = ("off", "report", "enforce")

_LOG_WINDOW_SEC = 60.0
_LOG_MAX_KEYS = 4096
_logged_at: dict[tuple[str, str], float] = {}
_log_lock = threading.Lock()


def _mode(env: Mapping[str, str], name: str, modes: tuple[str, ...]) -> str:
    mode = env.get(name, "").strip().lower() or modes[0]
    if mode not in modes:
        raise JWTSettingsError(f"{name} must be one of {', '.join(modes)}")
    return mode


@dataclass(frozen=True)
class TokenPolicy:
    legacy_hs256: str = "accept"
    idp_direct: str = "accept"
    idp_client_check: str = "off"
    idp_client_ids: frozenset[str] = frozenset()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> TokenPolicy:
        env = os.environ if env is None else env
        policy = cls(
            _mode(env, "JWT_LEGACY_HS256", CLASS_MODES),
            _mode(env, "JWT_IDP_DIRECT", CLASS_MODES),
            _mode(env, "JWT_IDP_CLIENT_CHECK", CHECK_MODES),
            comma_list(env.get("JWT_IDP_CLIENT_IDS", "")),
        )
        if policy.idp_client_check != "off" and not policy.idp_client_ids:
            raise JWTSettingsError("JWT_IDP_CLIENT_CHECK needs JWT_IDP_CLIENT_IDS")
        return policy

    def client_allowed(self, claims: dict[str, Any]) -> bool:
        """``cid`` names the application; without one ``aud`` does. Every
        audience must be ours: a token also meant for another is not."""
        client = claims["cid"] if "cid" in claims else claims.get("aud")
        clients = client if isinstance(client, list) else [client]
        return bool(clients) and all(
            isinstance(item, str) and item in self.idp_client_ids for item in clients
        )


def report_use(what: str, user: object) -> None:
    """One line per user per minute for a token that will be refused later."""
    key, now = (what, str(user)), time.monotonic()
    with _log_lock:
        if now - _logged_at.get(key, float("-inf")) < _LOG_WINDOW_SEC:
            return
        if len(_logged_at) >= _LOG_MAX_KEYS:
            _logged_at.clear()
        _logged_at[key] = now
    logger.warning("token accepted in report mode: %s user=%r", what, str(user))


__all__ = ["TokenPolicy", "report_use"]
