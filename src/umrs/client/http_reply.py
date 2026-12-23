"""HTTPS results in the reply shape of the ``umrs`` command.

The command printers read ``status: ok`` plus the data, or ``status: error``
plus a message. ZeroMQ replies have that shape already; these two functions
give it to an :class:`~umrs.client.transport.HTTPResult`.
"""

from __future__ import annotations

from typing import Any

from umrs.client.transport import HTTPResult


def _text(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _validation_text(detail: Any) -> str | None:
    """The refused fields of a FastAPI 422: ``limit: Input should be ...``."""
    rows = detail if isinstance(detail, list) else []
    parts = []
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("msg")):
            continue
        field = (row.get("loc") or ["request"])[-1]
        parts.append(f"{field}: {row['msg']}")
    return "; ".join(parts) or None


def _error_fields(body: Any) -> tuple[str | None, str | None]:
    """``(message, code)`` of an error body: the UMRS envelope or a FastAPI detail."""
    fields = body if isinstance(body, dict) else {}
    detail = fields.get("details") or fields.get("detail")
    nested = detail if isinstance(detail, dict) else {}
    message = _text(fields.get("message"), nested.get("message"), detail)
    message = message or _validation_text(detail)
    code = _text(nested.get("code"), fields.get("error_id"), fields.get("error"))
    return message, code


def error_reply(result: HTTPResult) -> dict[str, Any]:
    """The failed request: what the server said, its code and its request id."""
    message, code = _error_fields(result.body)
    if message is None or message.startswith("<"):  # an HTML page of a proxy
        message = f"The gateway answered HTTP {result.status} without a message."
    if result.status == 0:
        message = f"Could not reach the gateway: {message}"
    return {
        "status": "error",
        "message": message,
        "code": result.platform_error_code or code,
        "http_status": result.status,
        "request_id": result.request_id,
    }


def data_reply(result: HTTPResult, key: str) -> dict[str, Any]:
    """The body of a good answer, which must hold ``key``; else an error reply."""
    if not result.ok:
        return error_reply(result)
    if not isinstance(result.body, dict) or key not in result.body:
        return {
            "status": "error",
            "message": "The gateway answered, but not with UMRS data. "
            "Check the gateway address of the profile.",
            "code": "unexpected_reply",
            "http_status": result.status,
            "request_id": result.request_id,
        }
    return {"status": "ok", **result.body}
