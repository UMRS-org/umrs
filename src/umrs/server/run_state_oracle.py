"""Run-state oracle and release hook of the janitor's run release (ADR-123).

The janitor (orchestrator code) never imports the server: at sidecar boot
:func:`wire_run_release` hands it

* :func:`run_state` -- is the run dispatch behind a lease still running?
  ``(execution_id, dispatch_token)`` ->

  - the record's live dispatch (after any re-dispatch) has another token:
    TERMINAL for this lease (the dispatch that took it was replaced);
  - the record ended: TERMINAL;
  - the record runs under a durable job the job store says ended (the run
    was abandoned, e.g. by a restart): TERMINAL; a job the store does not
    know: UNKNOWN; otherwise ACTIVE;
  - the record runs with no durable job: ACTIVE (its finite serving window
    is the backstop);
  - no record, or the lookup fails: UNKNOWN (pruned only after a grace).

* :func:`audit_release` -- the audit event (``endpoint.released_with_run``,
  or ``endpoint.release_unachieved``) and, for a released row, the
  governance bookkeeping the deprovision route does.
"""

from __future__ import annotations

import logging
from typing import Any

from umrs.orchestrator.run_release_pass import RELEASED, RunState

logger = logging.getLogger(__name__)

#: Durable job states after which the run cannot come back.
_ENDED_JOB_STATES = frozenset({"cancelled", "failed", "completed", "all_complete"})


def _live(record: Any) -> Any:
    """The record a re-dispatch of the same execution id put in its place."""
    seen = 0
    while getattr(record, "superseded_by", None) is not None and seen < 100:
        record = record.superseded_by
        seen += 1
    return record


def _durable_state(job_id: str) -> RunState:
    from umrs.server.step_reaper import _stored_job, durable_job_store

    store = durable_job_store()
    if store is None:
        return RunState.ACTIVE
    job = _stored_job(store, job_id)
    if job is None:
        return RunState.UNKNOWN
    status = getattr(job, "status", None)
    state = str(getattr(status, "value", status) or "").lower()
    return RunState.TERMINAL if state in _ENDED_JOB_STATES else RunState.ACTIVE


def _state_of(record: Any, token: str) -> RunState:
    if str(getattr(record, "dispatch_token", "") or "") != token:
        return RunState.TERMINAL
    if record.is_terminal():
        return RunState.TERMINAL
    if record.durable_job_id:
        return _durable_state(str(record.durable_job_id))
    return RunState.ACTIVE


def run_state(execution_id: str, token: str) -> RunState:
    """What this server knows about the run dispatch behind a lease."""
    from umrs.server.workflow_execution_registry import get_execution_registry

    try:
        record = get_execution_registry().get(execution_id)
        if record is None:
            return RunState.UNKNOWN
        return _state_of(_live(record), token)
    except Exception as exc:  # noqa: BLE001 - unknown, never "ended"
        logger.warning("run state of %s unreadable: %s", execution_id, exc)
        return RunState.UNKNOWN


def audit_release(row: Any, outcome: str) -> None:
    """Audit a run release; a released row also leaves governance."""
    from umrs.api.audit_events import emit_audit

    released = outcome == RELEASED
    emit_audit(
        "endpoint.released_with_run" if released else "endpoint.release_unachieved",
        project_id=row.project_id,
        details={
            "execution_id": row.started_by_run,
            "job_id": row.job_id,
            "owner_id": row.owner_id,
            "project_id": row.project_id,
            "outcome": outcome,
        },
    )
    if released:
        from umrs.api.governance import record_resource_deleted

        record_resource_deleted("endpoints", row.job_id, project_id=row.project_id)


def wire_run_release(janitor: Any) -> None:
    """Give the janitor the oracle and the hook (called at sidecar boot)."""
    janitor.set_run_state(run_state)
    janitor.set_release_hook(audit_release)
