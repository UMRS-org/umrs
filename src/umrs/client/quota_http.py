"""The caller's quota units over HTTPS."""

from __future__ import annotations

from typing import Any

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport


def units(transport: GatewayTransport) -> dict[str, Any]:
    """Read the authenticated caller's quota from the units route."""
    result = transport.request("GET", "/umrs/quota/units")
    return data_reply(result, "cpu_process")
