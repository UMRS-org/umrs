"""In-process workflow execution registry.

Provides a thread-safe registry for tracking the status of workflow
executions launched via ``POST /umrs/workflows/{name}/trigger``.

The registry is intentionally light-weight (in-memory, single-process)
to unblock the perception → reasoning end-to-end story without
prematurely committing to a specific durable-job schema.  When the
durable Job/Attempt machinery is wired in, a thin adapter can replace
this module without changing callers.

Lifecycle:
    submitted -> running -> succeeded | failed | cancelled

Cancelling a submitted-but-not-yet-running execution marks it as
cancelled before the worker thread starts; cancelling a running
execution sets the cancel flag (cooperatively checked by the runner).
"""

from __future__ import annotations

import builtins
import json
import logging
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from umrs.server.workflow_selection import digest_of as input_manifest_digest

logger = logging.getLogger(__name__)


#: ``{"b64", "signature", "id"}``: a run's signed intent as the trigger and
#: the durable job spec carry it (ADR-112 B2).
RunIntentFields = dict[str, str]


#: Wave C (plan §6 C/D.0 C4): a grant run's fields (migration 0137).
GRANT_FIELDS = ("grant_id", "run_spec_b64", "run_spec_id", "workflow_steps_b64")


def intent_fields(intent: RunIntentFields | None) -> dict[str, str | None]:
    """The record's gated-run fields from a spec's ``intent`` mapping: the
    three intent fields (B2), or the four grant-run fields (wave C)."""
    fields_: dict[str, str | None] = {
        "intent_b64": None,
        "intent_signature": None,
        "intent_id": None,
        **dict.fromkeys(GRANT_FIELDS),
    }
    if not isinstance(intent, dict):
        return fields_
    if intent.get("grant_id"):
        fields_.update({k: str(intent.get(k) or "") for k in GRANT_FIELDS})
    elif intent.get("id"):
        fields_.update(
            intent_b64=str(intent.get("b64") or ""),
            intent_signature=str(intent.get("signature") or ""),
            intent_id=str(intent["id"]),
        )
    return fields_


def _new_dispatch_token() -> str:
    return uuid.uuid4().hex


# Terminal statuses (no further updates expected).
_TERMINAL = {"succeeded", "failed", "cancelled"}

#: ``StepProgress.extra`` keys a wholesale ``set_step(extra=...)`` (a retry's
#: attempt counter, a result) keeps: the connected-HPC lane's job facts are
#: the reaper's only way to find a step's Slurm jobs and workdirs; the
#: step's endpoint wait facts (``endpoint_wait``) feed the run's serving
#: status and its logs ("waited 3m") after the step's result lands.
STICKY_STEP_EXTRA = ("slurm_jobs", "endpoint_wait")


@dataclass
class StepProgress:
    """Per-step progress entry recorded during execution."""

    name: str
    status: str = "pending"  # pending | running | succeeded | failed | skipped
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    progress: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "progress": self.progress,
            "extra": self.extra,
        }


@dataclass
class ExecutionRecord:
    """One workflow execution tracked in memory."""

    execution_id: str
    workflow_name: str
    user_id: str
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "submitted"
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    progress: float = 0.0
    steps: dict[str, StepProgress] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    durable_job_id: str | None = None
    cancel_requested: bool = False
    identity_provenance: str = "unverified"
    #: The registered version the run executes and the digest of its files
    #: (ADR-113 D-4); None on runs started before ADR-113.
    workflow_version: str | None = None
    source_sha256: str | None = None
    #: ADR-112 B2 (plan §5 B2.0 §10.4): the signed intent of a run under the
    #: person's own HPC account: the payload (base64 of the exact bytes),
    #: its armored signature and ``sha256(payload)``; None on other runs.
    #: The status shows ``intent_id`` only; the executor hands the payload
    #: and signature to the person's gate at each step's submit.
    intent_b64: str | None = None
    intent_signature: str | None = None
    intent_id: str | None = None
    #: Wave C (plan §6 C/D.0 C4, migration 0137): a run under a standing
    #: grant: the grant, the server-composed run spec (base64 of its
    #: canonical bytes, and their sha256) and the step skeleton the grant
    #: pins. The status shows ``grant_id`` and ``run_spec_id`` only.
    grant_id: str | None = None
    run_spec_b64: str | None = None
    run_spec_id: str | None = None
    workflow_steps_b64: str | None = None
    # Manual approval gates (W5). Decisions are serializable audit data;
    # the wait events are transient threading primitives (never serialized).
    gate_decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: ADR-123 slice 2: this dispatch of the execution (a durable
    #: re-dispatch reuses the execution id, never the token). The run's
    #: endpoint leases carry it, so a superseded dispatch's run end drops
    #: only its own leases; persisted in ``record_json``, not in the status.
    dispatch_token: str = field(default_factory=_new_dispatch_token, compare=False)
    _gate_events: dict[str, threading.Event] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    #: The record a durable re-dispatch of this execution id put in its place
    #: (never serialized): threads the earlier run left behind (a step job's
    #: settle, the reaper) write there, never this stale snapshot over the
    #: live row.
    superseded_by: ExecutionRecord | None = field(
        default=None, repr=False, compare=False
    )
    #: The first cancel request of the run, as a cancel route kept it
    #: (``jobs.cancel_record.opened``, ADR-139 D-5): the step lane's cancel
    #: records take the requester from it. Never serialized: the status shows
    #: ``cancel_requested`` only.
    cancel_request: dict[str, Any] | None = field(
        default=None, repr=False, compare=False
    )
    #: ADR-139 D-3: the step images the run's committed plan signed, by step
    #: name (``{"ref", "digest"}``); None on a run no plan commit started.
    #: Set at each dispatch from the durable job's spec, which only the
    #: server writes. Never serialized: the plan and the job hold it.
    signed_step_images: dict[str, Any] | None = field(
        default=None, repr=False, compare=False
    )

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "execution_id": self.execution_id,
                "workflow_name": self.workflow_name,
                "user_id": self.user_id,
                "status": self.status,
                "submitted_at": self.submitted_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "progress": self.progress,
                "params": dict(self.params),
                "steps": [step.to_dict() for step in self.steps.values()],
                "artifacts": list(self.artifacts),
                "durable_job_id": self.durable_job_id,
                "cancel_requested": self.cancel_requested,
                "identity_provenance": self.identity_provenance,
                "workflow_version": self.workflow_version,
                "source_sha256": self.source_sha256,
                # ADR-115 D-7: the digest of the frozen input manifest the
                # run's parameters carry (None: the run selected nothing).
                "input_manifest_digest": input_manifest_digest(self.params),
                "intent_id": self.intent_id,
                "grant_id": self.grant_id,
                "run_spec_id": self.run_spec_id,
                "gates": {k: dict(v) for k, v in self.gate_decisions.items()},
            }

    def is_terminal(self) -> bool:
        return self.status in _TERMINAL

    def update(self, **fields_: Any) -> None:
        with self._lock:
            for key, value in fields_.items():
                setattr(self, key, value)

    def set_step(self, name: str, **fields_: Any) -> None:
        with self._lock:
            step = self.steps.setdefault(name, StepProgress(name=name))
            if "extra" in fields_:
                kept = {k: step.extra[k] for k in STICKY_STEP_EXTRA if k in step.extra}
                fields_["extra"] = {**kept, **dict(fields_["extra"] or {})}
            for key, value in fields_.items():
                setattr(step, key, value)

    def update_step_entry(
        self, name: str, key: str, entry: str, facts: dict[str, Any]
    ) -> None:
        """Merge *facts* into ``extra[key][entry]`` of step *name* in one
        locked step: the step lane's settle threads record their jobs while
        the step's own thread records the next attempt's."""
        with self._lock:
            step = self.steps.setdefault(name, StepProgress(name=name))
            entries = dict(step.extra.get(key) or {})
            entries[entry] = {**dict(entries.get(entry) or {}), **facts}
            step.extra = {**step.extra, key: entries}

    def add_artifact(self, key: str) -> None:
        with self._lock:
            if key not in self.artifacts:
                self.artifacts.append(key)

    def set_durable_job_id(self, job_id: str) -> None:
        self.update(durable_job_id=job_id)

    # ------------------------------------------------------------------
    # Manual approval gates (W5)
    # ------------------------------------------------------------------

    def prepare_gate(self, step_name: str) -> threading.Event:
        """Create (or fetch) the wait event for a manual gate step."""
        with self._lock:
            return self._gate_events.setdefault(step_name, threading.Event())

    def resolve_gate(
        self,
        step_name: str,
        *,
        approved: bool,
        approver: str | None,
        comment: str | None,
    ) -> None:
        """Store an approval decision and release the waiting gate thread.

        The decision is appended to ``results["gate_audit"]`` so gate
        outcomes live in the durable record's audit trail. ``update()``
        is invoked with no fields purely so durable subclasses fire
        their persist hook. First decision wins — late duplicate calls
        are no-ops.
        """
        decision = {
            "step": step_name,
            "approved": bool(approved),
            "approver": approver,
            "comment": comment,
            "decided_at": time.time(),
        }
        with self._lock:
            if step_name in self.gate_decisions:
                return
            self.gate_decisions[step_name] = decision
            self.results.setdefault("gate_audit", []).append(dict(decision))
        self.update()  # persist hook (see DurableExecutionRecord)
        event = self._gate_events.get(step_name)
        if event is not None:
            event.set()


def _reap_cancelled(record: ExecutionRecord) -> None:
    """End for real the step-lane jobs a cancelled run's record names: left
    for a durable retry by a run that ended, or carried over by a
    re-dispatch that will now run nothing."""
    try:
        from umrs.server.step_reaper import reap_run_jobs, unreaped_steps

        if unreaped_steps(record):
            reap_run_jobs(record, for_retry=False)
    except Exception:
        logger.warning(
            "step lane: reaping the jobs of cancelled run %s failed",
            record.execution_id,
            exc_info=True,
        )


def _cancel_record(record: ExecutionRecord) -> None:
    """Flag *record* cancelled: a submitted run ends here, a running one at
    its runner's next check. An ended run keeps its status, but the step jobs
    it left for a durable retry end (peer review F2)."""
    with record._lock:
        ended = record.status in _TERMINAL
        if not ended:
            record.cancel_requested = True
            if record.status == "submitted":
                record.status = "cancelled"
                record.finished_at = time.time()
    if ended:
        _reap_cancelled(record)


class WorkflowExecutionRegistry:
    """Thread-safe in-memory registry of workflow executions."""

    def __init__(self, max_records: int = 1000) -> None:
        self._records: dict[str, ExecutionRecord] = {}
        self._max = max_records
        self._lock = threading.Lock()
        self._workers: dict[str, threading.Thread] = {}

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        workflow_name: str,
        user_id: str,
        params: dict[str, Any] | None = None,
        execution_id: str | None = None,
        durable_job_id: str | None = None,
        identity_provenance: str = "unverified",
        workflow_version: str | None = None,
        source_sha256: str | None = None,
        intent: RunIntentFields | None = None,
    ) -> ExecutionRecord:
        record = ExecutionRecord(
            execution_id=execution_id or f"wf-{uuid.uuid4().hex[:12]}",
            workflow_name=workflow_name,
            user_id=user_id,
            params=dict(params or {}),
            durable_job_id=durable_job_id,
            identity_provenance=identity_provenance,
            workflow_version=workflow_version,
            source_sha256=source_sha256,
            **intent_fields(intent),
        )
        with self._lock:
            self._put_locked(record)
        return record

    def _put_locked(self, record: ExecutionRecord) -> None:
        """Register *record*; a record it replaces (a durable re-dispatch
        reuses the execution id) is marked :attr:`superseded_by` it."""
        prior = self._records.get(record.execution_id)
        if prior is not None and prior is not record:
            prior.superseded_by = record
        self._records[record.execution_id] = record
        self._gc_locked()

    def get(self, execution_id: str) -> ExecutionRecord | None:
        with self._lock:
            return self._records.get(execution_id)

    def list(self, *, user_id: str | None = None) -> builtins.list[ExecutionRecord]:
        with self._lock:
            records = list(self._records.values())
        if user_id is not None:
            records = [r for r in records if r.user_id == user_id]
        records.sort(key=lambda r: r.submitted_at, reverse=True)
        return records

    def cancel(self, execution_id: str) -> ExecutionRecord | None:
        record = self.get(execution_id)
        if record is None:
            return None
        _cancel_record(record)
        # A durable re-dispatch that replaced the record meanwhile found its
        # durable job not yet cancelled (the cancel handlers cancel it before
        # this record): that run must not resume the step jobs the user just
        # cancelled (peer review F2).
        live = self.get(execution_id)
        if live is not None and live is not record:
            _cancel_record(live)
            return live
        return record

    def resolve_approval(
        self,
        execution_id: str,
        step_name: str,
        *,
        approved: bool,
        approver: str | None,
        comment: str | None,
    ) -> ExecutionRecord | None:
        """Forward a manual-gate decision to a tracked execution (W5)."""
        record = self.get(execution_id)
        if record is None:
            return None
        record.resolve_gate(
            step_name,
            approved=approved,
            approver=approver,
            comment=comment,
        )
        return record

    # ------------------------------------------------------------------
    # Worker dispatch
    # ------------------------------------------------------------------

    def launch(
        self,
        record: ExecutionRecord,
        runner: Callable[[ExecutionRecord], None],
    ) -> None:
        """Launch ``runner(record)`` in a background daemon thread.

        ``runner`` should respect ``record.cancel_requested`` and is
        responsible for transitioning the record into a terminal state.
        Exceptions raised by ``runner`` are converted into a ``failed``
        terminal state with the traceback stored in ``record.error``.
        """

        def _wrapped() -> None:
            try:
                if record.cancel_requested:
                    record.update(
                        status="cancelled",
                        finished_at=time.time(),
                    )
                    # A re-dispatch carried the earlier run's step jobs
                    # over; nothing reconciles them now (peer review F2).
                    _reap_cancelled(record)
                    return
                runner(record)
            except Exception as exc:
                logger.exception("Workflow execution %s crashed", record.execution_id)
                record.update(
                    status="failed",
                    error=f"{exc.__class__.__name__}: {exc}\n{traceback.format_exc()}",
                    finished_at=time.time(),
                )
            finally:
                with self._lock:
                    # A newer launch of the same id owns the entry by now.
                    if (
                        self._workers.get(record.execution_id)
                        is threading.current_thread()
                    ):
                        del self._workers[record.execution_id]

        thread = threading.Thread(
            target=_wrapped,
            name=f"workflow-runner-{record.execution_id}",
            daemon=True,
        )
        with self._lock:
            self._workers[record.execution_id] = thread
        thread.start()

    def running_here(self, execution_id: str) -> ExecutionRecord | None:
        """The record of *execution_id* whose runner thread is still alive in
        this process, else None (after a restart the old thread is gone)."""
        with self._lock:
            thread = self._workers.get(execution_id)
        if thread is None or not thread.is_alive():
            return None
        record = self.get(execution_id)
        return record if record is not None and not record.is_terminal() else None

    def join(self, execution_id: str, timeout: float | None = None) -> bool:
        """Wait for ``execution_id`` to leave the running state.

        Returns ``True`` if it reached a terminal state within the
        timeout, ``False`` otherwise.
        """
        deadline = None if timeout is None else time.time() + timeout
        while True:
            record = self.get(execution_id)
            if record is None:
                return False
            if record.is_terminal():
                return True
            if deadline is not None and time.time() >= deadline:
                return False
            time.sleep(0.05)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _gc_locked(self) -> None:
        if len(self._records) <= self._max:
            return
        # Drop the oldest terminal records first, then oldest overall.
        terminals = sorted(
            (r for r in self._records.values() if r.is_terminal()),
            key=lambda r: r.finished_at or r.submitted_at,
        )
        to_remove = max(0, len(self._records) - self._max)
        for record in terminals[:to_remove]:
            self._records.pop(record.execution_id, None)


# ----------------------------------------------------------------------
# Module-level singleton
# ----------------------------------------------------------------------

_registry: WorkflowExecutionRegistry | None = None
_registry_lock = threading.Lock()


def get_execution_registry() -> WorkflowExecutionRegistry:
    """Return the process-wide execution registry (W1: durable when available).

    On first build, resolves through ``umrs.workflow.pg_registry``
    ``build_execution_registry`` -- Postgres-backed when the environment
    provides a database, otherwise the classic in-memory registry.
    """
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                from ..workflow.pg_registry import build_execution_registry

                _registry = build_execution_registry()
    return _registry


def reset_execution_registry_for_tests() -> None:
    """Start with an empty in-memory registry, even when CI provides Postgres.

    Building through ``get_execution_registry`` would select the CI DSN again
    on the next call. These unit fixtures need empty process-local state; live
    database tests construct ``PgWorkflowExecutionRegistry`` explicitly.
    """
    global _registry
    with _registry_lock:
        _registry = WorkflowExecutionRegistry()


def serialise_record(record: ExecutionRecord) -> str:
    """JSON-encode an execution record (used by ZMQ handlers)."""
    return json.dumps(record.to_dict(), default=str)


# ADR-053 (1.1/1.2): register as the factory behind shared.workflow_execution_access
# so foundation modules (jobs/workflow_run) never import umrs.server again.
# The factory resolves the module-global name at every CALL (lambdas), so a
# test patching `umrs.server.workflow_execution_registry.get_execution_registry`
# is honored the same way a lazy `from umrs.server... import` at call time was.
from ..shared.workflow_execution_access import (
    register_execution_registry_provider,
)


def _workflow_execution_registry_factory():
    return get_execution_registry()


register_execution_registry_provider(_workflow_execution_registry_factory)
