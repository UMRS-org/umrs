"""Bucket state and sharing over HTTPS."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport


def bucket_status(transport: GatewayTransport, bucket: str) -> dict[str, Any]:
    """The state of ``bucket``, under ``bucket_status``.

    The state has its own ``status`` field, so it is not merged into the reply.
    """
    result = transport.request("GET", f"/umrs/buckets/{quote(bucket, safe='')}/status")
    reply = data_reply(result, "pipeline_configured")
    if "pipeline_configured" not in reply:
        return reply
    return {"status": "ok", "bucket_status": result.body}


def get_bucket_access(transport: GatewayTransport, bucket: str) -> dict[str, Any]:
    """Read the bucket's ADR-080 access list."""
    path = f"/umrs/buckets/{quote(bucket, safe='')}/access"
    return data_reply(transport.request("GET", path), "access")


def set_bucket_access(
    transport: GatewayTransport, bucket: str, access: list[str]
) -> dict[str, Any]:
    """Replace the bucket's ADR-080 access list; ``[]`` means owner only."""
    path = f"/umrs/buckets/{quote(bucket, safe='')}/access"
    result = transport.request("PUT", path, json_body={"access": list(access)})
    return data_reply(result, "access")
