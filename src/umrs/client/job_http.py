"""Job and endpoint HTTPS calls, in the reply shape of the command.

``umrs endpoint list`` shows the jobs that provision endpoints, with the
filters of ``umrs job list``. So both read the jobs route.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from umrs.client.http_reply import data_reply
from umrs.client.transport import GatewayTransport

_JOBS = "/umrs/jobs"
_ENDPOINT_JOB = "endpoint_provision"
_MAX_ROWS = 1000  # more is refused by the route; the ZeroMQ handler caps it too


def _only_project(reply: dict[str, Any], project: str | None) -> dict[str, Any]:
    """Drop rows of another project.

    The server ignores the project filter of a caller who is not an
    administrator and answers with the token's project.
    """
    rows = reply["jobs"]
    kept = [row for row in rows if not project or row.get("project_id") == project]
    if len(kept) == len(rows):
        return reply
    return {**reply, "jobs": kept, "total": len(kept)}


def list_jobs(
    transport: GatewayTransport,
    *,
    project: str | None = None,
    status: str | None = None,
    job_type: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> dict[str, Any]:
    """The caller's jobs, newest first."""
    params = {
        "project_id": project,
        "status": status,
        "job_type": job_type,
        "limit": min(limit, _MAX_ROWS),
        "offset": max(offset, 0),
    }
    reply = data_reply(transport.request("GET", _JOBS, params=params), "jobs")
    return _only_project(reply, project) if reply["status"] == "ok" else reply


def get_job(transport: GatewayTransport, job_id: str) -> dict[str, Any]:
    """One job with its attempts."""
    result = transport.request("GET", f"{_JOBS}/{quote(job_id, safe='')}")
    reply = data_reply(result, "job_id")
    # The body is the job itself, and its "status" is the state of the job.
    return {"status": "ok", "job": result.body} if "job_id" in reply else reply


def get_job_receipt(transport: GatewayTransport, job_id: str) -> dict[str, Any]:
    """The stored output references and native result manifest of one job."""
    result = transport.request(
        "GET", f"{_JOBS}/{quote(job_id, safe='')}/receipt"
    )
    reply = data_reply(result, "job_id")
    # Keep the receipt's own job status separate from the command reply status.
    return {"status": "ok", "receipt": result.body} if "job_id" in reply else reply


def get_job_result_manifest(transport: GatewayTransport, job_id: str) -> dict[str, Any]:
    """Read the native result manifest already carried by the job receipt."""
    reply = get_job_receipt(transport, job_id)
    if reply.get("status") != "ok":
        return reply
    manifest = reply["receipt"].get("result_manifest")
    if manifest is None:
        return {
            "status": "error",
            "code": "result_manifest_missing",
            "message": f"Job {job_id} has no result manifest.",
        }
    return {"status": "ok", "result_manifest": manifest}


def cancel_job(transport: GatewayTransport, job_id: str) -> dict[str, Any]:
    """Cancel one owned job, without repeating an uncertain request."""
    result = transport.request(
        "POST", f"{_JOBS}/{quote(job_id, safe='')}/cancel"
    )
    reply = data_reply(result, "job_id")
    if result.status == 0:
        reply["message"] += (
            " The cancellation request may have been carried out. "
            f"Check `umrs job status {job_id}` before trying again."
        )
    return reply


def get_endpoint(transport: GatewayTransport, job_id: str) -> dict[str, Any]:
    """One endpoint provision job, under the key the command printer reads."""
    reply = get_job(transport, job_id)
    if reply["status"] == "ok":
        reply["endpoint"] = reply["job"]
    return reply


def list_endpoints(transport: GatewayTransport, **filters: Any) -> dict[str, Any]:
    """The jobs that provision endpoints, also under ``endpoints``."""
    reply = list_jobs(transport, job_type=_ENDPOINT_JOB, **filters)
    if reply["status"] == "ok":
        reply["endpoints"] = reply["jobs"]
    return reply
