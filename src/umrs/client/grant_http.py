"""Version-pinned asset grants over HTTPS."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport

_GRANTS = "/umrs/grants"


def create_grant(
    transport: GatewayTransport,
    *,
    asset_kind: str,
    asset_id: str,
    grantee_kind: str,
    grantee_id: str,
    version_pin: str | None = None,
    expires_at: str | None = None,
) -> dict[str, Any]:
    """Create one grant, leaving optional pins and expiry to the server default."""
    body = {
        "asset_kind": asset_kind,
        "asset_id": asset_id,
        "grantee_kind": grantee_kind,
        "grantee_id": grantee_id,
    }
    if version_pin is not None:
        body["version_pin"] = version_pin
    if expires_at is not None:
        body["expires_at"] = expires_at
    result = transport.request("POST", _GRANTS, json_body=body)
    return data_reply(result, "grant")


def list_grants(
    transport: GatewayTransport, asset_kind: str, asset_id: str
) -> dict[str, Any]:
    """List the grants on one asset visible to its writer."""
    params = {"asset_kind": asset_kind, "asset_id": asset_id}
    result = transport.request("GET", _GRANTS, params=params)
    return data_reply(result, "grants")


def my_grants(transport: GatewayTransport) -> dict[str, Any]:
    """List the grants received by the caller, its project, and its circles."""
    result = transport.request("GET", f"{_GRANTS}/mine")
    return data_reply(result, "grants")


def revoke_grant(transport: GatewayTransport, grant_id: str) -> dict[str, Any]:
    """Tombstone one grant without deleting its audit history."""
    path = f"{_GRANTS}/{quote(grant_id, safe='')}/revoke"
    result = transport.request("POST", path)
    return data_reply(result, "revoked")
