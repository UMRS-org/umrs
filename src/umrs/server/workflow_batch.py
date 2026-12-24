"""Chunked selections: one fan-out parent and one run per chunk (ADR-115
D-7, slice S8).

The run handler has frozen the selection, passed the plan gate and the
admission once for the whole selection when it comes here. The server then
writes, in one transaction, a parent job and K ``workflow_run`` children
(:meth:`umrs.jobs.store.JobStore.create_fan_out_graph`): no client fans out,
and there is no other table.

* The **parent** carries the whole selection's manifest and has no run of its
  own. Its execution id is what the trigger answers; its status follows its
  chunks. Its idempotency key is the plan's id, so a repeated commit answers
  the same parent.
* Each **chunk** is an ordinary durable run with its own execution id, on its
  own objects and manifest: staging checks them, the budget ledger charges
  its steps and the scheduler retries it as for any run. The site's
  per-owner cap decides when it starts (:mod:`umrs.jobs.batch_slots`).

Not for a run under the person's own HPC account: their signature, or their
standing grant, covers one exact run (``selection.chunked_unavailable``).
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from umrs.server import workflow_selection as selection

UNAVAILABLE = "selection.chunked_unavailable"


def _refusal(params: dict[str, Any], message: str) -> str | None:
    if not selection.chunk_count(params):
        return None
    return json.dumps({"status": "error", "code": UNAVAILABLE, "message": message})


def refuse_own_account(params: dict[str, Any]) -> str | None:
    """The refusal (error JSON) of a chunked selection under the caller's
    own HPC account; None for any other run."""
    return _refusal(
        params,
        "a chunked selection does not run under your own HPC account: a "
        "signature or grant covers one run; use a workflow with mode 'one_run'",
    )


def refuse_for_identity(identity: Any, params: dict[str, Any]) -> str | None:
    """:func:`refuse_own_account` when *identity* is a person's own HPC
    account; None for the service account."""
    from umrs.server.hpc_user_work import is_user_account

    return refuse_own_account(params) if is_user_account(identity) else None


def refuse_without_store(params: dict[str, Any]) -> str | None:
    """The refusal of a chunked selection on a server without the durable
    job store; None for any other run."""
    return _refusal(params, "a chunked selection needs the durable job store")


def _chunk_jobs(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """One ``workflow_run`` child per chunk, from the parent's spec."""
    limit = (selection.manifest_of(spec["params"]) or {}).get("max_concurrent")
    chunks = selection.chunk_params(spec["params"])
    children = []
    for index, params in enumerate(chunks):
        child = {
            **spec,
            "params": params,
            "execution_id": f"wf-{uuid.uuid4().hex[:12]}",
            "batch": {"index": index, "count": len(chunks), "max_concurrent": limit},
        }
        children.append(
            {"name": f"chunk-{index}", "job_type": "workflow_run", "spec": child}
        )
    return children


def submit_run(job_backend: Any, client_id: str, payload: str) -> str:
    """The internal submit of a run (*payload* as ``submit_workflow_run``
    takes it): one durable job, or for a chunked selection the parent and
    its chunks. The answer has one shape: ``{status, message, job}`` with the
    job, or the parent."""
    body = json.loads(payload)
    if not selection.chunk_count(body["spec"].get("params")):
        return job_backend.submit_workflow_run(client_id, payload)
    return _submit_chunks(job_backend._job_store, client_id, body)


def _submit_chunks(store: Any, client_id: str, body: dict[str, Any]) -> str:
    from umrs.jobs.models import JobType, RestartPolicy
    from umrs.jobs.store import DuplicateJobError

    try:
        job_id = store.create_fan_out_graph(
            project_id=body["project_id"],
            user_id=client_id,
            parent_job_type=JobType.WORKFLOW_RUN,
            parent_spec=body["spec"],
            children=_chunk_jobs(body["spec"]),
            max_attempts=body["max_attempts"],
            restart_policy=RestartPolicy(body["restart_policy"]),
            idempotency_key=body.get("idempotency_key"),
        )
        message = f"Job submitted: {job_id}"
    except DuplicateJobError as exc:
        job_id = exc.existing_job_id
        message = f"Job already exists: {job_id}"
    job = store.get_job(job_id)
    if job.user_id != client_id:  # as DurableJobCommandBackend._submit
        return json.dumps(
            {"status": "error", "message": "idempotency_key already in use"}
        )
    shown = {**job.to_dict(), "attempts": []}
    return json.dumps({"status": "ok", "message": message, "job": shown}, default=str)


def chunk_rows(store: Any, child_ids: list[str]) -> list[dict[str, Any]]:
    """What each chunk of a parent is and does now, in chunk order."""
    from umrs.api.workflow_auth import workflow_job_status

    jobs = store.get_jobs_batch(list(child_ids))
    rows = []
    for job in (jobs[job_id] for job_id in child_ids if job_id in jobs):
        manifest = selection.manifest_of(job.spec.get("params")) or {}
        rows.append(
            {
                "index": job.spec["batch"]["index"],
                "execution_id": job.spec["execution_id"],
                "durable_job_id": job.job_id,
                "status": workflow_job_status(job.status),
                "items": len(manifest.get("items") or []),
                "input_manifest_digest": manifest.get("digest"),
            }
        )
    return rows


def answer_chunks(job_backend: Any, job: dict[str, Any]) -> dict[str, Any]:
    """``{"chunks": [...]}`` of a just submitted (or already existing)
    chunked run; {} for any other."""
    child_ids = job.get("fan_out_child_job_ids")
    if not child_ids:
        return {}
    return {"chunks": chunk_rows(job_backend._job_store, child_ids)}


def with_chunks(execution: dict[str, Any], store: Any, job: Any) -> dict[str, Any]:
    """The status payload of a chunked selection's parent with its chunks,
    the share that succeeded and which failed; any other payload unchanged."""
    child_ids = getattr(job, "fan_out_child_job_ids", None)
    if store is None or not child_ids:
        return execution
    rows = chunk_rows(store, child_ids)
    failed = [row["execution_id"] for row in rows if row["status"] == "failed"]
    done = sum(row["status"] == "succeeded" for row in rows)
    shown = {**execution, "chunks": rows, "progress": done / len(child_ids)}
    if failed:
        shown["error"] = (
            f"{len(failed)} of {len(child_ids)} chunks failed: {', '.join(failed)}"
        )
    return shown


__all__ = [
    "answer_chunks",
    "chunk_rows",
    "refuse_for_identity",
    "refuse_own_account",
    "refuse_without_store",
    "submit_run",
    "with_chunks",
]
