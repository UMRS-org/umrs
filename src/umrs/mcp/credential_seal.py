"""Sealing of stored MCP server credentials (``mcp_servers.auth_config``).

The JSONB column holds an envelope instead of the credential:
``{"umrs_sealed": "v1:<key id>:<b64>", "keys": ["token"]}``. ``keys`` are the
key names, which the API lists without needing the key; the values exist only
inside the sealed text. The seal is bound to the row's registry key, project
and name (migration 0140), so a sealed text copied to another row does not
open. The key is the one project storage bindings use
(``UMRS_PROJECT_STORAGE_KEY``, else ``JWT_SECRET``).

``open_required`` opens the keys an instance start needs (a site manifest's
``requires: ["credential:<key>"]``) and hands them over in a holder that
prints key names only.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from umrs.shared.storage.project_storage import (
    KEY_ENV,
    StorageBindingError,
    seal_bound,
    unseal_bound,
)

SEALED = "umrs_sealed"
_KEYS = "keys"
KEY_UNAVAILABLE = "sealing_key_unavailable"
KEY_CHANGED = "sealing_key_changed"
NOT_SEALED = "credential_set_not_sealed"
MISSING = "credential_missing"
KEY_HELP = f"set {KEY_ENV} (or JWT_SECRET) in the server's environment"


class MCPCredentialError(Exception):
    """A credential could not be sealed or opened; ``reason`` is a stable code.

    The message never carries credential material.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _aad(project_id: str | None, name: str) -> bytes:
    """The registry key as JSON: no two (project, name) pairs read the same,
    and none reads like a project storage binding's."""
    project = (project_id or "").strip(" ")  # as the index: NULL, '' and padding
    return json.dumps(["mcp-auth-config", project, name]).encode()


def is_sealed(stored: Any) -> bool:
    """True for an envelope, False for a config written before sealing."""
    return isinstance(stored, dict) and SEALED in stored


def key_names(stored: dict[str, Any] | None) -> list[str]:
    """Which keys a config has, sealed or not."""
    if stored and is_sealed(stored):
        return [str(key) for key in stored.get(_KEYS) or []]
    return list(stored or {})


def seal_auth_config(
    auth_config: dict[str, Any] | None, *, project_id: str | None, name: str
) -> dict[str, Any]:
    """The envelope to store; ``{}`` (no key needed) without credentials."""
    if not auth_config:
        return {}
    try:
        token = seal_bound(json.dumps(auth_config), aad=_aad(project_id, name))
    except StorageBindingError as exc:
        raise MCPCredentialError(exc.reason) from None
    return {SEALED: token, _KEYS: list(auth_config)}


def sealed_view(
    stored: dict[str, Any] | None, *, project_id: str | None, name: str
) -> dict[str, Any]:
    """A stored config as the store hands it out: never a plaintext value.

    A row from before sealing is sealed on the way out. Without a key it keeps
    its key names and an empty sealed text, which ``open_auth_config`` refuses.
    """
    if not stored or is_sealed(stored):
        return stored or {}
    try:
        return seal_auth_config(stored, project_id=project_id, name=name)
    except MCPCredentialError:
        return {SEALED: "", _KEYS: list(stored)}


def open_auth_config(
    stored: dict[str, Any] | None, *, project_id: str | None, name: str
) -> dict[str, Any]:
    """The credential itself, for the upstream call only.

    A config that is not an envelope never came from the store (see
    ``sealed_view``) and is returned as it is.
    """
    if not stored or not is_sealed(stored):
        return stored or {}
    token = stored[SEALED]
    if token == "":
        raise MCPCredentialError(KEY_UNAVAILABLE)
    try:
        return json.loads(unseal_bound(str(token), aad=_aad(project_id, name)))
    except StorageBindingError as exc:
        raise MCPCredentialError(exc.reason) from None


class InstanceCredentials:
    """Opened values for one instance start.

    ``repr`` and ``str`` name the keys, never a value, so a log line, a
    traceback or an error text built from one shows no credential. The only
    way out is ``payload``, which the launcher writes to podman's stdin."""

    __slots__ = ("_values",)

    def __init__(self, values: dict[str, Any]) -> None:
        self._values = dict(values)

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._values)

    def payload(self) -> str:
        """The JSON object ``{key: value}`` the instance reads."""
        return json.dumps(self._values)

    def __repr__(self) -> str:
        return f"InstanceCredentials(keys={sorted(self._values)})"


def open_required(
    stored: dict[str, Any] | None,
    *,
    project_id: str | None,
    name: str,
    keys: Iterable[str],
) -> InstanceCredentials:
    """Exactly ``keys`` of the sealed set of the row ``(project_id, name)``.

    Refused by reason, never by value: a set that is not sealed
    (``NOT_SEALED``), a key the set does not hold (``MISSING``), or a sealed
    text that does not open for this row (it was sealed for another project
    or name, or under another key). Keys the set holds beyond ``keys`` are
    not returned."""
    wanted = list(keys)
    if not is_sealed(stored):
        raise MCPCredentialError(NOT_SEALED if stored else MISSING)
    if set(wanted) - set(key_names(stored)):
        raise MCPCredentialError(MISSING)
    opened = open_auth_config(stored, project_id=project_id, name=name)
    if not isinstance(opened, dict) or set(wanted) - set(opened):
        raise MCPCredentialError(MISSING)
    return InstanceCredentials({key: opened[key] for key in wanted})
