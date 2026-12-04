"""Who may submit a ``cleanup`` job for an endpoint (ADR-122 D-4).

``CleanupBackend.submit_job`` tears down and unregisters whatever endpoint
``spec.job_id`` resolves to; it has a job, not a caller, so the decision is
taken where a client submits one. Both submit seams call
:func:`cleanup_target_refusal` (JOB_SUBMIT in ``job_tracking_handler``, POST
/umrs/jobs for the parent and every fan-out child), never two rules.

A cleanup job is admitted for:

- an admin;
- the endpoint's owner (``metadata.owner_id``);
- on a project-base row, a caller of the owning project: ``may_manage`` plus
  the project rule, as the deprovision route applies them. On an owner-base
  row ``may_manage`` leaves only the owner.

Every other target gets one refusal, whether the endpoint exists, belongs to
someone else, or cannot be looked up: the answer says nothing about which job
ids exist or who owns them.

The server's own cleanup does not pass here and needs no caller: the janitor
calls the orchestration backend directly (``orchestrator/janitor.py``), and
JOB_CANCEL of a completed provision job creates its cleanup job in process
(``DurableJobCommandBackend._submit_endpoint_cleanup``) after the ownership
check on that job.
"""

from __future__ import annotations

import logging
from typing import Any

from .models import JobType

logger = logging.getLogger(__name__)

#: The one answer for a target the caller may not clean up, existing or not.
CLEANUP_REFUSAL = "cleanup spec.job_id is not an endpoint you may manage"


def _latest_backend_ref(attempts: Any) -> str:
    for attempt in reversed(list(attempts or [])):
        ref = str(getattr(attempt, "backend_ref", "") or "")
        if ref:
            return ref
    return ""


def _provision_backend_ref(job_store: Any, target_job_id: str) -> str:
    """The endpoint job id behind a durable ``endpoint_provision`` job, as
    ``CleanupBackend._resolve_endpoint_job_id`` reads it ("" when the id is
    no such job or it has no backend reference yet)."""
    job = job_store.get_job(target_job_id)
    if job.job_type != JobType.ENDPOINT_PROVISION:
        return ""
    return _latest_backend_ref(job_store.get_attempts_for_job(target_job_id))


def _target_endpoint(job_store: Any, target_job_id: str) -> Any:
    """The registry row the backend would remove for this id, or None.

    Any failure to look it up (no such job, a store or registry error) is
    "no row": the caller is refused, never told why.
    """
    from ..orchestrator import endpoint_registry

    try:
        registry = endpoint_registry.get_registry()
        endpoint = registry.get_by_job_id(target_job_id)
        if endpoint is not None:
            return endpoint
        ref = _provision_backend_ref(job_store, target_job_id)
        return registry.get_by_job_id(ref) if ref else None
    except Exception as exc:  # noqa: BLE001 — fail closed, reported not raised
        logger.debug("cleanup admission: target lookup failed (%s)", type(exc).__name__)
        return None


def _may_clean_up(endpoint: Any, user_id: str, project_id: Any) -> bool:
    from ..orchestrator.endpoint_access import endpoint_owner_id, may_manage

    user = str(user_id or "").strip()
    if not may_manage(endpoint, user_id=user, is_admin=False):
        return False  # an owner-base row, and the caller is not its owner
    if user and endpoint_owner_id(endpoint) == user:
        return True
    project = str(project_id or "").strip()
    return bool(project) and str(endpoint.project_id or "") == project


def cleanup_target_refusal(
    job_type: JobType,
    spec: Any,
    *,
    caller: tuple[str, Any, bool],
    job_store: Any,
) -> str | None:
    """Why this caller may not submit the cleanup job, or None.

    ``caller`` is the verified ``(user_id, project_id, is_admin)``. A spec
    that names no ``job_id`` removes nothing (the backend rejects it), so it
    is not decided here.
    """
    user_id, project_id, is_admin = caller
    if job_type != JobType.CLEANUP or is_admin is True or not isinstance(spec, dict):
        return None
    target_job_id = str(spec.get("job_id") or "").strip()
    if not target_job_id:
        return None
    endpoint = _target_endpoint(job_store, target_job_id)
    if endpoint is not None and _may_clean_up(endpoint, user_id, project_id):
        return None
    return CLEANUP_REFUSAL
