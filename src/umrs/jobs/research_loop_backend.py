"""``research_loop_job`` durable backend + status checker (ADR-036 D1/D2).

One job per server-hosted research loop; an attempt is one hosted run. The
backend does not execute anything itself: ``submit_job`` hands the loop to
``umrs.knowledge.loop_hosting.host`` (which spawns the engine/agent driver
against the loop store, resuming at the stored iteration) and returns a
typed backend_ref. The checker reads the loop record:

    running / paused              → running (iteration n/m)
    running + driver not alive    → failed  (the scheduler re-hosts = resume)
    stopped (completed/cancelled) → succeeded (metrics: iterations, findings)
    error                         → failed (the loop's own error text)
    record missing                → failed

LOST attempts (UMRS restart) never reach the checker: the reconciler marks
them LOST and requeues the job; the next attempt resumes the campaign.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any

from umrs.jobs.models import Job, JobAttempt, JobType

from .backend_refs import parse_backend_ref
from .execution_trace_store import ExecutionTraceStore
from .hosted_elsewhere import (
    HOSTED_ELSEWHERE_REFUSAL,
    is_externally_hosted,
    is_venue_hosted,
)
from .monitor import AttemptCheckResult, BackendStatusChecker
from .scheduler import OrchestratorBackend
from .venue_names import CLUSTER_VENUE_PREFIX, split_cluster_venue_name

logger = logging.getLogger(__name__)

REF_PREFIX = "research_loop_job|"
DRIVERS = frozenset({"engine", "agent"})
CLIENT_HOSTED_DETAIL = "client-hosted plan run: its client reports the outcome"
VENUE_HOSTED_DETAIL = "venue-hosted plan run: its venue worker reports the outcome"
CLIENT_LEASE_SECONDS = 24 * 60 * 60
CLIENT_LEASE_EXPIRED = "client_lease_expired"
_AWAITING_GATE_STATUSES = frozenset(
    {"awaiting_decision", "awaiting_user", "awaiting_approval"}
)


CLUSTER_VENUE_PATTERN = (
    CLUSTER_VENUE_PREFIX  # re-export; the parser lives in core (U3 S1)
)

# ADR-092 slice 6 / 8b: a server-hosted loop whose iteration is a team plan
# carries the plan on its LOOP RECORD (``metadata.iteration_plan``) and runs
# each round as one venue-hosted plan run (``umrs_r4.knowledge.plan_iteration``),
# only where this site has the frontend venue (the start route refuses
# otherwise). A job spec never carries the plan: one that does is refused by
# name here, never run as a plain engine loop with the plan silently dropped.
PLAN_ITERATION_REFUSAL = (
    "plan_iteration_needs_server_venue: a loop whose iteration is a team plan "
    "runs each round on this site's server venue (ADR-092 slice 8b); the plan "
    "rides the loop record, never a research_loop_job spec, and a site without "
    "the frontend venue refuses it. Run the loop on the local runtime "
    "(R4_RUNTIME_MODE=local), or start it without a plan."
)


def validate_research_loop_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise TypeError("research_loop_job spec must be an object")
    if is_externally_hosted(spec):
        # ADR-092 slice 7: a team plan run's durable record. Its client
        # (or, slice 8, its frontend-venue worker) hosts it; an admin retry
        # or a reproduce that requeued it is refused here by name, never
        # hosted as a loop.
        raise ValueError(HOSTED_ELSEWHERE_REFUSAL)
    loop_id = str(spec.get("loop_id") or "").strip()
    if not loop_id:
        raise ValueError("research_loop_job spec requires loop_id")
    if str(spec.get("iteration_plan") or "").strip():
        raise ValueError(PLAN_ITERATION_REFUSAL)
    driver = str(spec.get("driver") or "engine").strip()
    if driver not in DRIVERS:
        raise ValueError(f"research_loop_job driver must be one of {sorted(DRIVERS)}")
    return {"loop_id": loop_id, "driver": driver, **_venue_fields(spec, driver)}


def _venue_fields(spec: dict, driver: str) -> dict:
    """The spec's venue: none, ``frontend``, or ``cluster:<site>`` (engine only)."""
    venue = str(spec.get("venue") or "").strip()
    if not venue:
        return {}
    if venue == "frontend":
        return {"venue": venue}
    if not venue.startswith(CLUSTER_VENUE_PATTERN):
        raise ValueError(
            f"research_loop_job venue must be 'frontend' or 'cluster:<name>' (got {venue!r})"
        )
    if driver != "engine":
        raise ValueError(
            "research_loop_job on a cluster venue accepts driver 'engine' only "
            "(the companion agent driver needs cluster-side wiring — follow-on)"
        )
    return {"cluster_site": split_cluster_venue_name(venue), "venue": venue}


class ResearchLoopBackend(OrchestratorBackend):
    """Hosts the loop driver inside the UMRS process (frontend venue)."""

    @property
    def backend_name(self) -> str:
        return "research_loop"

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        spec = validate_research_loop_spec(job.spec or {})

        # Cluster venue: submit the driver inside a mini-RiVault/Slurm sandbox
        # instead of the server process (WP-05 round 2). Front-end rows take the
        # in-process path below.
        venue = str(spec.get("venue") or "")
        if venue.startswith(CLUSTER_VENUE_PATTERN):
            from .cluster_venue import ClusterSlurmSubmitter

            return await ClusterSlurmSubmitter().submit(
                job=job, attempt=attempt, spec=spec
            )

        from umrs.knowledge import loop_hosting

        kind = loop_hosting.host(
            spec["loop_id"], job_id=job.job_id, attempt_id=attempt.attempt_id
        )
        logger.info(
            "research_loop_job attached: job=%s attempt=%s loop=%s driver=%s",
            job.job_id,
            attempt.attempt_id,
            spec["loop_id"],
            kind,
        )
        return f"{REF_PREFIX}loop_id={spec['loop_id']}|driver={kind}"


class ResearchLoopStatusChecker(BackendStatusChecker):
    """Loop-record-driven attempt status.

    ``instance_id`` scopes in-process liveness: server-hosted loop drivers
    live only in the claiming server's runner registry, so every other
    server's monitor would always read them as "not alive" and kill foreign
    attempts (live 2026-09-10: bdrt/ai4s/octopus checkers failed a parked
    rccs-hosted loop's attempts in a 3-way cascade). Foreign attempts still
    honor terminal loop-record states; death detection stays with the
    host's LOST-attempt reconciler.
    """

    def __init__(
        self,
        instance_id: str | None = None,
        *,
        cluster_ssh_factory: Any = None,
        trace_store: Any = None,
        clock: Any = None,
    ) -> None:
        self._instance_id = instance_id
        self._cluster_ssh_factory = cluster_ssh_factory
        self._trace_store = trace_store
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @property
    def job_type(self) -> JobType:
        return JobType.RESEARCH_LOOP

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        # Feeble investigator's note: `job` (Job) is the caller's handle; only the attempt
        # records ref drives this checker. Keeping the interface signature.
        spec = getattr(job, "spec", None)
        if is_externally_hosted(spec):
            return self._externally_hosted_result(attempt, job, spec)
        backend_ref = attempt.backend_ref or ""
        if not backend_ref.startswith(REF_PREFIX):
            return AttemptCheckResult.failed("Unexpected backend reference")
        loop_id = parse_backend_ref(backend_ref).get("loop_id")
        if not loop_id:
            return AttemptCheckResult.failed("Missing loop_id in backend reference")
        from umrs.knowledge import loop_hosting

        snap = loop_hosting.snapshot(loop_id)
        if snap is None:
            return AttemptCheckResult.failed(f"research loop record missing: {loop_id}")
        remote = parse_backend_ref(backend_ref).get("driver") == "slurm"
        foreign = not remote and self._foreign(attempt)
        result = _result_for(
            snap, remote_driver=remote, attempt=attempt, foreign=foreign
        )
        if remote and result.status in ("succeeded", "failed"):
            from .cluster_venue import settle_cluster_loop

            await settle_cluster_loop(
                attempt, job, backend_ref, self._cluster_ssh_factory
            )
        return result

    def _externally_hosted_result(
        self, attempt: JobAttempt, job: Job, spec: dict[str, Any]
    ) -> AttemptCheckResult:
        if spec.get("hosting") == "client":
            return self._client_hosted_result(attempt, job)
        return _plan_run_result(spec)

    def _client_hosted_result(
        self, attempt: JobAttempt, job: Job
    ) -> AttemptCheckResult:
        """Fail a client only after a day without its current attempt reporting."""
        running = _plan_run_result(job.spec)
        job_id = getattr(job, "job_id", None) or getattr(attempt, "job_id", None)
        if not job_id:
            return running
        try:
            traces = _read_traces(self._get_trace_store(), job_id)
        except Exception:
            logger.warning("client-hosted loop activity lookup failed", exc_info=True)
            return running

        latest = _latest_attempt_trace(traces, attempt.attempt_id)
        if _is_awaiting_gate(latest):
            return running
        last_report = _lease_baseline(latest, attempt)
        now = _as_utc(self._clock())
        if last_report is None or now is None:
            return running
        if _lease_expired(now, last_report):
            return AttemptCheckResult.failed(CLIENT_LEASE_EXPIRED)
        return running

    def _get_trace_store(self) -> ExecutionTraceStore:
        if self._trace_store is None:
            from .knowledge_adapters import _resolve_knowledge_dsn

            dsn = os.environ.get("UMRS_DB_URL") or _resolve_knowledge_dsn() or None
            self._trace_store = ExecutionTraceStore(db_url=dsn)
        return self._trace_store

    def _foreign(self, attempt: JobAttempt) -> bool:
        """Another server claimed this attempt (its in-process driver lives there)."""
        return bool(
            self._instance_id
            and attempt.umrs_instance_id
            and attempt.umrs_instance_id != self._instance_id
        )


_EPOCH = datetime.min.replace(tzinfo=timezone.utc)


def _latest_attempt_trace(traces: list[Any], attempt_id: str) -> Any | None:
    current = [trace for trace in traces if trace.attempt_id == attempt_id]
    if not current:
        return None
    return max(current, key=_trace_order)


def _read_traces(store: Any, job_id: str) -> list[Any]:
    """Do not let the durable store's legacy fallback hide a read failure."""
    if isinstance(store, ExecutionTraceStore):
        return store.get_traces_for_job(job_id, strict=True)
    return store.get_traces_for_job(job_id)


def _trace_order(trace: Any) -> tuple[datetime, str]:
    created_at = _as_utc(getattr(trace, "created_at", None))
    return created_at or _EPOCH, str(getattr(trace, "trace_id", ""))


def _lease_baseline(latest: Any, attempt: JobAttempt) -> datetime | None:
    if latest is not None:
        return _as_utc(latest.created_at)
    started_at = getattr(attempt, "started_at", None)
    created_at = getattr(attempt, "created_at", None)
    return _as_utc(started_at) or _as_utc(created_at)


def _lease_expired(now: datetime, baseline: datetime) -> bool:
    return (now - baseline).total_seconds() > CLIENT_LEASE_SECONDS


def _as_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _is_awaiting_gate(trace: Any) -> bool:
    if trace is None or trace.step_type != "plan_gate":
        return False
    snapshot = trace.outputs_snapshot or {}
    raw_record = snapshot.get("record", "")
    if isinstance(raw_record, dict):
        record = raw_record
    else:
        try:
            record = json.loads(raw_record)
        except (TypeError, ValueError):
            return False
    if not isinstance(record, dict):
        return False
    output = record.get("output")
    if isinstance(output, dict):
        return output.get("status") in _AWAITING_GATE_STATUSES
    if isinstance(output, str):
        return output in _AWAITING_GATE_STATUSES
    return record.get("status") in _AWAITING_GATE_STATUSES


def _plan_run_result(spec: dict) -> AttemptCheckResult:
    """ADR-092 slice 7: its client opens and closes the attempt over HTTP
    (the request-driven tier); no loop record or in-process driver exists to
    read, and none must fail it. A UMRS restart still marks it LOST
    (reconciler); a resume supersedes it. Slice 8: a venue-hosted run's
    worker does the same over its rail."""
    return AttemptCheckResult.running(
        VENUE_HOSTED_DETAIL if is_venue_hosted(spec) else CLIENT_HOSTED_DETAIL
    )


# Grace for cluster (slurm) drivers: queue wait + image pull + pod start on
# the compute node can take many minutes before the remote driver first
# writes the loop record back through the gateway. Until that grace passes,
# an untouched record means the driver has not started YET — not crashed.
REMOTE_DRIVER_GRACE_SEC = 15 * 60


def _result_for(
    snap: dict,
    *,
    remote_driver: bool = False,
    attempt: JobAttempt | None = None,
    foreign: bool = False,
) -> AttemptCheckResult:
    status = snap["status"]
    detail = f"iteration {snap['current_iteration']}/{snap['max_iterations']}"
    if status == "error":
        return AttemptCheckResult.failed(snap.get("error") or "research loop error")
    if status == "stopped":
        return AttemptCheckResult.succeeded(
            metrics={
                "loop_phase": snap["phase"],
                "iterations": snap["current_iteration"],
                "findings": snap["total_findings"],
            }
        )
    if foreign:
        # Not our attempt: the in-process registry can never see its driver.
        # Terminal records above are record-truth; everything else defers to
        # the host's own checker + LOST reconciliation.
        return AttemptCheckResult.running(f"{detail} (hosted by another instance)")
    if not snap.get("driver_alive", False):
        # A parked ask-mode loop is human-paced: the engine thread sits in
        # the approval gate, but multi-host races (claim requeue) or a brief
        # registry window can make the in-process registry miss it. Failing
        # the attempt re-hosts the loop — which overwrites the registry,
        # makes the ORIGINAL thread invisible, and cascades duplicate
        # hosts/rewinds (live: three engines on one parked loop, 2026-09-10).
        # Parked = a decision-pending state, check as running; the restart
        # path (attempt LOST on server restart) is the genuine recovery.
        if snap.get("awaiting_approval"):
            return AttemptCheckResult.running(f"{detail} (parked awaiting approval)")
        if remote_driver and _remote_driver_fresh(snap, attempt):
            return AttemptCheckResult.running(f"{detail} (remote driver pending)")
        return AttemptCheckResult.failed(f"loop driver not alive ({detail})")
    return AttemptCheckResult.running(detail)


def _remote_driver_fresh(snap: dict, attempt: JobAttempt | None) -> bool:
    """Liveness for cluster drivers: record touched recently, or attempt young.

    The remote driver (Slurm venue) is never visible to the in-process runner
    registry; it proves life by writing the loop record through the gateway,
    which bumps ``research_loops.updated_at``. Before its first write, the
    attempt's own age is the only signal: a freshly submitted attempt inside
    the grace window is assumed queued/pulling, not dead.
    """
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)

    def _age(raw: object) -> float | None:
        if raw is None:
            return None
        if isinstance(raw, datetime):
            ts = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
            return (now - ts).total_seconds()
        text = str(raw or "").strip()
        if not text:
            return None
        try:
            ts = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (now - ts).total_seconds()

    record_age = _age(snap.get("updated_at"))
    if record_age is not None and record_age < REMOTE_DRIVER_GRACE_SEC:
        return True
    attempt_age = _age(getattr(attempt, "started_at", None)) if attempt else None
    if attempt_age is not None and attempt_age < REMOTE_DRIVER_GRACE_SEC:
        return True
    return False
