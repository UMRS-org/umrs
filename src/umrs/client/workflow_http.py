"""Workflow calls over HTTPS: one function per route, and their command reply."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport, HTTPResult

_WORKFLOWS = "/umrs/workflows"
_EXECUTIONS = f"{_WORKFLOWS}/executions"

# The field that shows the answer is the one of this command.
_REPLY_KEY = {
    "run": "execution_id",
    "status": "execution",
    "results": "execution_status",
    "cancel": "execution",
}


def _execution_path(execution_id: str) -> str:
    return f"{_EXECUTIONS}/{quote(execution_id, safe='')}"


def run(
    transport: GatewayTransport, name: str, params: dict[str, Any] | None = None
) -> HTTPResult:
    """Start a run of a registered workflow."""
    return transport.request(
        "POST",
        f"{_WORKFLOWS}/{quote(name, safe='')}/trigger",
        json_body={"parameters": dict(params or {})},
    )


def status(transport: GatewayTransport, execution_id: str) -> HTTPResult:
    """Read the state of one run."""
    return transport.request("GET", _execution_path(execution_id))


def results(transport: GatewayTransport, execution_id: str) -> HTTPResult:
    """Read the results and the artifact list of one run."""
    return transport.request("GET", f"{_execution_path(execution_id)}/results")


def cancel(transport: GatewayTransport, execution_id: str) -> HTTPResult:
    """Ask the server to stop one run."""
    return transport.request("POST", f"{_execution_path(execution_id)}/cancel")


def _with_execution(reply: dict[str, Any]) -> dict[str, Any]:
    """The results route has no ``execution`` object; the command output has one.

    The step rows, the workflow name and the times are not in this answer, so
    they are not in the object either. ``status`` has them.
    """
    execution = {
        "execution_id": reply.get("execution_id"),
        "status": reply.get("execution_status"),
        "progress": reply.get("progress"),
        "error": reply.get("error"),
        "results": reply.get("results") or {},
        "artifacts": reply.get("artifacts") or [],
    }
    return {**reply, "execution": execution}


def cli_reply(action: str, result: HTTPResult) -> dict[str, Any]:
    """``result`` of ``action`` as the reply the ``umrs`` printers read."""
    reply = data_reply(result, _REPLY_KEY[action])
    if reply["status"] != "ok":
        return reply
    if action == "results":
        return _with_execution(reply)
    if action == "cancel":
        execution_id = (reply["execution"] or {}).get("execution_id", "?")
        reply.setdefault("message", f"Execution '{execution_id}' cancelled")
    return reply
