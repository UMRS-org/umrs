"""Workflow calls over HTTPS: one function per route, and their command reply."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from umrs.client.errors import UMRSError
from umrs.client.http_reply import data_reply
from umrs.client.manifest_download import download_manifest_outputs
from umrs.client.transport import GatewayTransport, HTTPResult

_WORKFLOWS = "/umrs/workflows"
_EXECUTIONS = f"{_WORKFLOWS}/executions"

# The field that shows the answer is the one of this command.
_REPLY_KEY = {
    "run": "execution_id",
    "status": "execution",
    "results": "execution_status",
    "outputs": "outputs",
    "manifest": "manifest",
    "cancel": "execution",
    "list": "workflows",
    "show": "workflow_name",
    "triggers": "triggers",
    "versions": "versions",
    "executions": "executions",
    "errors": "execution",
    "logs": "execution",
}

_MAX_EXECUTIONS = 500
_DEFAULT_EXECUTIONS = 50

_MAYBE_STARTED = (
    " The run may have started. Check `umrs workflow executions` before you try again."
)


def _execution_path(execution_id: str) -> str:
    return f"{_EXECUTIONS}/{quote(execution_id, safe='')}"


def describe(
    transport: GatewayTransport, name: str, version: str | None = None
) -> HTTPResult:
    """Read one workflow version and the versions available for its name."""
    path = f"{_WORKFLOWS}/{quote(name, safe='')}"
    params = {"version": version} if version is not None else None
    return transport.request("GET", path, params=params)


def triggers(
    transport: GatewayTransport, name: str, version: str | None = None
) -> HTTPResult:
    """Read the trigger subscriptions of one workflow version."""
    path = f"{_WORKFLOWS}/{quote(name, safe='')}/triggers"
    params = {"version": version} if version is not None else None
    return transport.request("GET", path, params=params)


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


def outputs(transport: GatewayTransport, execution_id: str) -> HTTPResult:
    """Read the bounded declared outputs of one run."""
    return transport.request("GET", f"{_execution_path(execution_id)}/outputs")


def errors(transport: GatewayTransport, execution_id: str, *, tail: int = 50) -> HTTPResult:
    """Read the bounded workflow and failed-step errors of one run."""
    return transport.request(
        "GET", f"{_execution_path(execution_id)}/errors", params={"tail": tail}
    )


def logs(transport: GatewayTransport, execution_id: str, *, tail: int = 200) -> HTTPResult:
    """Read the bounded lifecycle and step logs of one run."""
    return transport.request(
        "GET", f"{_execution_path(execution_id)}/logs", params={"tail": tail}
    )


def manifest(
    transport: GatewayTransport,
    execution_id: str,
    *,
    limit: int | None = None,
    cursor: str | None = None,
    all_pages: bool = False,
) -> HTTPResult:
    """Read one manifest page, or every output page when requested."""
    result = transport.request(
        "GET",
        f"{_execution_path(execution_id)}/manifest",
        params={"limit": limit, "cursor": cursor},
    )
    if not all_pages or not result.ok:
        return result
    return _remaining_manifest_pages(transport, execution_id, limit, result)


def _remaining_manifest_pages(
    transport: GatewayTransport,
    execution_id: str,
    limit: int | None,
    first: HTTPResult,
) -> HTTPResult:
    """Append later output pages to the first page's manifest metadata."""
    if not isinstance(first.body, dict):
        return first
    manifest = dict(first.body)
    outputs = list(manifest.get("outputs") or [])
    cursor = manifest.get("next_cursor")
    while cursor is not None:
        page = transport.request(
            "GET",
            f"{_execution_path(execution_id)}/manifest",
            params={"limit": limit, "cursor": cursor},
        )
        if not page.ok or not isinstance(page.body, dict):
            return page
        outputs.extend(page.body.get("outputs") or [])
        cursor = page.body.get("next_cursor")
    return replace(first, body={**manifest, "outputs": outputs, "next_cursor": None})


def download_manifest(
    transport: GatewayTransport,
    execution_id: str,
    dest: str | Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Read every manifest page and download its native object-store outputs."""
    reply = cli_reply(
        "manifest",
        manifest(transport, execution_id, limit=limit, all_pages=True),
    )
    if reply["status"] != "ok":
        return reply
    native = reply["manifest"]
    try:
        _require_finished_object_manifest(native)
        files = download_manifest_outputs(transport, native, dest)
    except UMRSError as exc:
        return {
            "status": "error",
            "message": exc.message,
            "code": exc.code,
            "http_status": exc.http_status,
            "request_id": exc.request_id,
            "execution_id": execution_id,
        }
    return {
        "status": "ok",
        "execution_id": execution_id,
        "manifest": native,
        "download_dir": str(Path(dest).expanduser()),
        "files": [str(path) for path in files],
    }


def _require_finished_object_manifest(native: Any) -> None:
    """Fail before the downloader plans or writes an incomplete native result."""
    if not isinstance(native, dict):
        raise UMRSError("The result manifest is not an object", code="unexpected_reply")
    if native.get("partial") or native.get("status") != "succeeded":
        raise UMRSError(
            "The workflow manifest is unfinished; nothing was downloaded",
            code="manifest_unfinished",
        )
    outputs = native.get("outputs") or []
    if not isinstance(outputs, list) or any(
        not isinstance(output, dict) or output.get("storage") != "object_store"
        for output in outputs
    ):
        raise UMRSError(
            "The workflow manifest contains unsupported storage entries; "
            "nothing was downloaded",
            code="unsupported_storage",
        )


def cancel(transport: GatewayTransport, execution_id: str) -> HTTPResult:
    """Ask the server to stop one run."""
    return transport.request("POST", f"{_execution_path(execution_id)}/cancel")


def list_workflows(
    transport: GatewayTransport,
    *,
    scope: str | None = None,
    user: str | None = None,
    name: str | None = None,
) -> HTTPResult:
    """Read the workflows the caller may run, or those of one owner."""
    params = {
        "scope": scope,
        "name": name,
        # Read for administrators only; another caller keeps the own view.
        "all_users": "true" if user else None,
    }
    result = transport.request("GET", _WORKFLOWS, params=params)
    return _only_owner(result, user) if user else result


def _only_owner(result: HTTPResult, user: str) -> HTTPResult:
    """Keep the rows of ``user``: the route puts the caller in place of the filter."""
    rows = result.body.get("workflows") if isinstance(result.body, dict) else None
    if not result.ok or not isinstance(rows, list):
        return result
    kept = [row for row in rows if row.get("user_id") == user]
    return replace(result, body={**result.body, "workflows": kept, "count": len(kept)})


def executions(
    transport: GatewayTransport,
    *,
    user: str | None = None,
    status: str | None = None,
    limit: int = _DEFAULT_EXECUTIONS,
) -> HTTPResult:
    """Read the caller's runs, newest first.

    A limit out of range gives the default, as over ZeroMQ.
    """
    rows = limit if 1 <= limit <= _MAX_EXECUTIONS else _DEFAULT_EXECUTIONS
    params = {"user_id": user, "status": status, "limit": rows}
    return transport.request("GET", _EXECUTIONS, params=params)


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


def _manifest_http_result(result: HTTPResult) -> HTTPResult:
    """Wrap a native manifest without confusing its run status with the reply."""
    if result.ok and isinstance(result.body, dict):
        return replace(result, body={"manifest": result.body})
    return result


def cli_reply(action: str, result: HTTPResult) -> dict[str, Any]:
    """``result`` of ``action`` as the reply the ``umrs`` printers read."""
    if action == "manifest":
        result = _manifest_http_result(result)
    reply = data_reply(result, _REPLY_KEY[action])
    if action == "run" and result.status == 0:
        reply["message"] += _MAYBE_STARTED
    if reply["status"] != "ok":
        return reply
    if action == "results":
        return _with_execution(reply)
    if action == "cancel":
        execution_id = (reply["execution"] or {}).get("execution_id", "?")
        reply.setdefault("message", f"Execution '{execution_id}' cancelled")
    return reply
