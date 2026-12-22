"""Vision inference tasks over the UMRS HTTPS gateway.

The input is already an S3 URI or a project-scoped object key.  Local image
uploads and local result files belong to other commands; these functions only
forward the inference request and return its JSON reply.
"""

from __future__ import annotations

from typing import Any

from umrs.client.http_reply import error_reply
from umrs.client.transport import GatewayTransport, HTTPResult

_VISION = "/umrs/vision/infer"


def _json_reply(result: HTTPResult) -> dict[str, Any]:
    """Keep the route's JSON object intact inside the command reply shape."""
    if not result.ok:
        return error_reply(result)
    if not isinstance(result.body, dict):
        return {
            "status": "error",
            "message": "The gateway answered, but not with a vision JSON reply.",
            "code": "unexpected_reply",
            "http_status": result.status,
            "request_id": result.request_id,
        }
    return {"status": "ok", "reply": result.body}


def submit(
    transport: GatewayTransport,
    image_uri: str,
    *,
    model: str | None = None,
    endpoint_id: str | None = None,
    adapter: str | None = None,
    inference_config: dict[str, Any] | None = None,
    output_bucket: str | None = None,
    ttl_sec: int | None = None,
) -> dict[str, Any]:
    """Submit an image already addressable by the vision service."""
    body: dict[str, Any] = {
        "image_uri": image_uri,
        "inference_config": inference_config or {},
    }
    optional = {
        "model": model,
        "endpoint_id": endpoint_id,
        "adapter": adapter,
        "output_bucket": output_bucket,
        "ttl_sec": ttl_sec,
    }
    body.update({key: value for key, value in optional.items() if value is not None})
    return _json_reply(transport.request("POST", f"{_VISION}/submit", json_body=body))


def _task(
    transport: GatewayTransport,
    action: str,
    task_id: str,
    model: str | None,
    endpoint_id: str | None,
) -> dict[str, Any]:
    params = {"task_id": task_id}
    if model:
        params["model"] = model
    if endpoint_id:
        params["endpoint_id"] = endpoint_id
    method = "POST" if action == "cancel" else "GET"
    return _json_reply(transport.request(method, f"{_VISION}/{action}", params=params))


def status(
    transport: GatewayTransport,
    task_id: str,
    *,
    model: str | None = None,
    endpoint_id: str | None = None,
) -> dict[str, Any]:
    """Read one vision task's status."""
    return _task(transport, "status", task_id, model, endpoint_id)


def get(
    transport: GatewayTransport,
    task_id: str,
    *,
    model: str | None = None,
    endpoint_id: str | None = None,
) -> dict[str, Any]:
    """Read one vision task's result metadata or JSON result."""
    return _task(transport, "get", task_id, model, endpoint_id)


def cancel(
    transport: GatewayTransport,
    task_id: str,
    *,
    model: str | None = None,
    endpoint_id: str | None = None,
) -> dict[str, Any]:
    """Request cancellation of one vision task."""
    return _task(transport, "cancel", task_id, model, endpoint_id)
