"""
JobStore - Single source of truth for job state transitions (U-711).

All status transitions go through this class - no raw SQL updates elsewhere.
This ensures consistent state machine behavior and audit logging.

Key methods:
- create_job(spec, idempotency_key) -> job_id
- enqueue_job(job_id, when=now)
- claim_next_jobs(limit) -> [job_id]
- create_attempt(job_id) -> attempt_id
- mark_attempt_submitted/running/succeeded/failed/lost()
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import psycopg2
from psycopg2.extras import RealDictCursor

from umrs.metrics import METRICS

from . import fan_out
from .batch_slots import (
    CLAIM_SLOT_CTE,
    CLAIM_SLOT_SQL,
    SLOT_COLUMNS,
    claim_slot_params,
    take_slot,
)
from .cancel_record import ACKNOWLEDGED, CANCEL_KEY, at_cancel
from .models import (
    ACTIVE_ATTEMPT_STATUSES,
    INFLIGHT_DEDUPE_JOB_TYPES,
    TERMINAL_JOB_STATUSES,
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
    VerifyJobs,
    compute_idempotency_key,
    default_idempotency_key,
    generate_attempt_id,
    generate_job_id,
)
from .read_query import JobKeysetPosition, JobReadFilters, page_sql, summary_sql
from .read_summary import SummaryGroup
from .schema import ensure_schema
from .tries import renew_tries, tries_used
from .venue_names import (
    CLUSTER_VENUE_PREFIX,
    is_cluster_venue,
    split_cluster_venue_name,
)

logger = logging.getLogger(__name__)


def _manifest_identity(spec: dict[str, Any]) -> dict[str, str]:
    """A job spec's manifest identity: trigger, workflow name and the
    workflow version the run pinned (ADR-113 D-4; empty when none)."""
    return {
        "trigger": str(spec.get("trigger") or "api"),
        "pipeline_name": str(spec.get("workflow_name") or ""),
        "pipeline_version": str(spec.get("workflow_version") or ""),
    }


class JobStoreError(Exception):
    """Base exception for JobStore errors."""


class DuplicateJobError(JobStoreError):
    """Raised when idempotency key already exists."""

    def __init__(self, existing_job_id: str):
        self.existing_job_id = existing_job_id
        super().__init__(f"Job already exists: {existing_job_id}")


class JobNotFoundError(JobStoreError):
    """Raised when job is not found."""


class AttemptNotFoundError(JobStoreError):
    """Raised when attempt is not found."""


class InvalidTransitionError(JobStoreError):
    """Raised when state transition is invalid."""


class BatchSlotsFullError(JobStoreError):
    """A chunk's owner already runs as many chunks as the site allows; the
    job stays QUEUED (ADR-115 S8)."""


class SiteConfigUnreadableError(JobStoreError, RuntimeError):
    """``site.yaml`` exists but cannot be loaded: fail closed, never unscoped."""


class UnknownVenueError(JobStoreError, ValueError):
    """A bare spec venue names no site this store can resolve (N-3).

    A ValueError too, so the ZMQ submit and the fan-out route map it to
    their existing client-error answers.
    """


#: Spec venues meaning "this site" (S1a): the default and the research-loop
#: in-process ``frontend`` venue (``research_loop_backend._venue_fields``).
OWN_SITE_VENUE_ALIASES = frozenset({"", "frontend"})


def cross_site_venue_refusal(venue: Any, site_name: str) -> str | None:
    """Why a submitted spec venue may not enter this site's door, or None (Y-1).

    Allowed: empty, ``frontend``, this site's name and ``cluster:<this site>``.
    Any other venue would be claimed by another site's server off the shared
    jobs table without that site's gateway or user gate being consulted.
    With no site name configured (no site.yaml: the pre-venue shared lane,
    dev/mvp) nothing changes, matching ``JobStore._resolve_venue``.
    """
    name = str(venue or "").strip()
    own = (site_name or "").strip()
    if (
        not own
        or name in OWN_SITE_VENUE_ALIASES
        or name in (own, f"{CLUSTER_VENUE_PREFIX}{own}")
    ):
        return None
    return (
        f"cross_site_venue_refused: venue {name!r} is not this site ({own!r}); "
        "submit work for another site through that site's own gateway"
    )


#: A cancel waits out another lifecycle call's hold on the job's advisory
#: lock (create_attempt, enqueue_job and retry_job commit in milliseconds)
#: for at most this many tries, instead of failing the user's cancel.
_CANCEL_LOCK_TRIES = 20
_LOCK_RETRY_DELAY_S = 0.05


#: Advisory-lock class (two-key form, its own key space) serialising the
#: in-flight check + insert of INFLIGHT_DEDUPE_JOB_TYPES submits.
_INFLIGHT_LOCK_CLASS = 0x4E33


def _refuse_inflight_duplicate(
    conn: Any, cur: Any, project_id: str, base_key: str
) -> None:
    """Raise DuplicateJobError naming a live job of the same spec hash.

    The check and the caller's INSERT run in one transaction under an
    advisory lock on (project, spec hash), so two identical submits racing
    each other still yield one job. A terminal job of the same spec does not
    count: the new submit is a fresh pass (N3, 2026-10-21). Keys are the
    bare hash (rows before the fresh-pass key) or ``<hash>:<nonce>``.
    """
    digest = hashlib.sha256(f"{project_id}:{base_key}".encode()).digest()
    lock_key = int.from_bytes(digest[:4], byteorder="big") & 0x7FFFFFFF
    cur.execute(
        "SELECT pg_advisory_xact_lock(%s, %s)", (_INFLIGHT_LOCK_CLASS, lock_key)
    )
    cur.execute(
        """
            SELECT job_id FROM jobs
            WHERE project_id = %s
              AND (idempotency_key = %s OR idempotency_key LIKE %s)
              AND NOT (status = ANY(%s))
            ORDER BY created_at
            LIMIT 1
        """,
        (
            project_id,
            base_key,
            f"{base_key}:%",
            sorted(s.value for s in TERMINAL_JOB_STATUSES),
        ),
    )
    row = cur.fetchone()
    if row is not None:
        conn.rollback()  # ends the transaction: releases the advisory lock
        raise DuplicateJobError(row[0])


def _try_advisory_lock(cur: Any, lock_key: int, tries: int) -> bool:
    """Take advisory lock *lock_key* on *cur*'s session, trying up to *tries*
    times a short delay apart; False when it stayed held."""
    for attempt in range(max(tries, 1)):
        if attempt:
            time.sleep(_LOCK_RETRY_DELAY_S)
        cur.execute("SELECT pg_try_advisory_lock(%s)", (lock_key,))
        if cur.fetchone()[0]:
            return True
    return False


def _research_loop_trace_id(job: Any) -> str:
    """D-52 stitching: the research-loop job's trace id on its span.

    The loop stamps ``metadata.trace_id`` (= loop id) at start; the durable
    job's spec carries ``loop_id``. Non-loop jobs return "" (the attribute
    stays absent — honest, never fabricated).
    """
    try:
        if getattr(job, "job_type", None) != JobType.RESEARCH_LOOP:
            return ""
        spec = getattr(job, "spec", None) or {}
        loop_id = spec.get("loop_id") if isinstance(spec, dict) else None
        return str(loop_id or "")
    except (AttributeError, TypeError):
        return ""


def _budget_exhausted_marker(attempt_id: str, exit_reason: str | None) -> bool:
    """ADR-048 D-3 terminal boundary: an exit_reason carrying "budget_exhausted"
    is the wrapper's engine-respawn budget marker (job lineage ledger per
    attempt_budget.sh) — the durable retry chain must never requeue from that
    class: another attempt staging on the same node would race for the very
    resources the budget just declared exhausted. Terminal-failed, one way —
    the jobs row still lands FAILED (marker must never leave a stale running row).
    """
    if "budget_exhausted" not in (exit_reason or ""):
        return False
    logger.warning(
        f"Attempt {attempt_id} hit budget_exhausted — terminal, no requeue (ADR-048)"
    )
    return True


def _policy_refusal_marker(attempt_id: str, exit_reason: str | None) -> bool:
    """ADR-112: an exit reason that starts with an ``hpcaccess.*`` code is the
    scheduler's record of a site-policy refusal at submit
    (``HpcAccessRefused``). The same job would be refused again, so it is
    terminal like the budget marker: never requeued. Only a refusal starts
    with the code; a generic submit failure starts with
    ``backend_submission_failed:``."""
    if not (exit_reason or "").startswith("hpcaccess."):
        return False
    logger.warning(f"Attempt {attempt_id} refused by hpc_access — terminal, no requeue")
    return True


#: The exit-reason prefix of a workflow run that ended failed on its own
#: verdict (``WorkflowRunStatusChecker``): its steps already used their
#: per-step retries, so a requeue reran the whole DAG up to 4 times and the
#: status flapped failed/submitted (tutorial dry run 2026-11-23). A
#: submission failure (``backend_submission_failed:``) or a lost record is
#: infrastructure and still retries under the job's ``max_attempts``.
WORKFLOW_RUN_FAILED_PREFIX = "workflow_run_failed: "


def _run_verdict_marker(attempt_id: str, exit_reason: str | None) -> bool:
    if not (exit_reason or "").startswith(WORKFLOW_RUN_FAILED_PREFIX):
        return False
    logger.warning(f"Attempt {attempt_id}: workflow run failed — terminal, no requeue")
    return True


def _terminal_exit_reason(attempt_id: str, exit_reason: str | None) -> bool:
    """Whether *exit_reason* forbids a requeue (budget, policy or run-verdict
    marker)."""
    return (
        _budget_exhausted_marker(attempt_id, exit_reason)
        or _policy_refusal_marker(attempt_id, exit_reason)
        or _run_verdict_marker(attempt_id, exit_reason)
    )


# ADR-105 D-5: job-terminal listeners. One process holds several JobStore
# instances (the scheduler's, the HTTP sidecar's, the ZMQ durable backend's,
# the vision route's); a listener registered process-wide fires for every
# one of them, so a cancel through the REST route and a success seen by the
# scheduler's monitor reach the same emitter. Per-store listeners
# (``JobStore.add_job_terminal_listener``) fire too.
JOB_TERMINAL_STATES = ("succeeded", "failed", "cancelled", "lost")
_PROCESS_TERMINAL_LISTENERS: list[Any] = []


def register_process_job_terminal_listener(fn: Any) -> None:
    """Fire ``fn(job, state, attempt_or_none, exit_reason)`` on every terminal
    transition of every JobStore in this process (idempotent)."""
    if fn not in _PROCESS_TERMINAL_LISTENERS:
        _PROCESS_TERMINAL_LISTENERS.append(fn)


def unregister_process_job_terminal_listener(fn: Any) -> None:
    """Drop a process-wide listener (tests; a no-op when absent)."""
    if fn in _PROCESS_TERMINAL_LISTENERS:
        _PROCESS_TERMINAL_LISTENERS.remove(fn)


def configured_site_name() -> str:
    """This process's site name (``site.yaml`` ``name``), "" without one.

    Mirrors what the scheduler claims with: a store that creates and a store
    that claims must agree, so no env-only fallback name is invented here.
    No site.yaml at all is the pre-venue shared lane (""). A site.yaml that
    exists but cannot be read or parsed raises (2026-10-24, multi-HPC review):
    it used to read as "no site", which silently switched off the own-site
    venue guard (``cross_site_venue_refusal``) and stored venues as given.
    """
    from umrs.orchestrator.site_config import load_site_config

    try:
        site = load_site_config()
    except FileNotFoundError:
        return ""
    except Exception as exc:
        logger.error("site.yaml is present but unreadable: %s", exc)
        raise SiteConfigUnreadableError(
            f"site.yaml is present but unreadable ({exc}); refusing to run as "
            "an unscoped site"
        ) from exc
    return str(getattr(site, "name", "") or "").strip()


def claim_venue_scope(
    site_name: str, column: str = "venue", *, parenthesized: bool = True
) -> str:
    """Return the SQL predicate for jobs this server may claim.

    Empty-venue rows are the legacy shared lane.  A named site can opt out of
    that lane with ``UMRS_CLAIM_EMPTY_VENUE=0``; unnamed servers retain it so
    a standalone deployment can still drain old rows.  ``column`` is supplied
    only by the queries in this module and the reconciler.  ``parenthesized``
    is false when the caller already supplies the surrounding OR group.
    """
    if site_name and os.getenv("UMRS_CLAIM_EMPTY_VENUE", "1") == "0":
        scope = f"{column} = %s"
    else:
        scope = f"{column} = '' OR {column} = %s"
    return f"({scope})" if parenthesized else scope


#: Parent spec keys a fan-out child inherits when it does not set them.
_FAN_OUT_INHERITED_KEYS = ("data_source", "source", "source_uri", "input_uri", "inputs")


def _fan_out_names(children: list[dict[str, Any]]) -> list[str]:
    """Each child's name (its index when unnamed); names must be unique."""
    names = [str(child.get("name") or index) for index, child in enumerate(children)]
    if len(set(names)) != len(names):
        raise ValueError("fan_out_jobs child names must be unique")
    return names


def _fan_out_dependency_graph(
    names: list[str], children: list[dict[str, Any]]
) -> dict[str, list[str]]:
    """``name -> [dependency names]``; unknown names and cycles raise."""
    graph = {
        name: [str(value) for value in child.get("depends_on", [])]
        for name, child in zip(names, children, strict=True)
    }
    for name, dependencies in graph.items():
        unknown = [dependency for dependency in dependencies if dependency not in graph]
        if unknown:
            raise ValueError(f"Unknown fan-out dependencies for {name}: {unknown}")
    _refuse_fan_out_cycle(graph)
    return graph


def _refuse_fan_out_cycle(graph: dict[str, list[str]]) -> None:
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visiting:
            raise ValueError("fan_out_jobs dependencies contain a cycle")
        if name in visited:
            return
        visiting.add(name)
        for dependency in graph[name]:
            visit(dependency)
        visiting.remove(name)
        visited.add(name)

    for name in graph:
        visit(name)


def _fan_out_child_spec(
    child: dict[str, Any], parent_spec: dict[str, Any], fan_out: dict[str, Any]
) -> dict[str, Any]:
    """The child's spec, with the parent's data keys it leaves unset."""
    spec = dict(child.get("spec") or {})
    for key in _FAN_OUT_INHERITED_KEYS:
        if key in parent_spec and key not in spec:
            spec[key] = parent_spec[key]
    spec["_fan_out"] = fan_out
    return spec


class JobStore:
    """
    Durable job store with state machine enforcement.

    All state transitions go through this class to ensure consistency.
    Supports Postgres advisory locks for Invariant C (no concurrent attempts).
    """

    def __init__(
        self,
        db_pool,
        umrs_instance_id: str | None = None,
        site_name: str | None = None,
    ):
        """
        Initialize JobStore.

        Args:
            db_pool: psycopg2 connection pool
            umrs_instance_id: Unique ID for this UMRS instance (for crash detection)
            site_name: Venue for this store; defaults to the configured site name
        """
        self.db_pool = db_pool
        self.umrs_instance_id = umrs_instance_id or str(uuid.uuid4())
        # WP-14: claim-site scoping (venue). Every store takes the site's
        # name, not only the scheduler's: the ZMQ durable backend, the HTTP
        # sidecar and the vision route create jobs through their own stores,
        # and an unscoped one wrote venue '' — claimable by every umrs-front
        # server sharing umrs_db (rccs runs refused by ai4s/octopus, R3
        # 2026-10-02). "" (no site.yaml) keeps the pre-venue ANY-claim lane.
        self.site_name: str = configured_site_name() if site_name is None else site_name
        # WP-10 r2: optional venue-side VectorVersionStore for manifest
        # model-pin enrichment. Boot code may set this on a real venue; it
        # stays None anywhere the venue store is not wired and the manifest
        # builder then records spec pins ONLY (never fabricated availability).
        self.vector_version_store: Any | None = None
        # U3 S3b (D8): extension job types with no lane on this process; the
        # claim query skips them (JobService sets this at startup).
        self.unclaimable_job_types: frozenset[str] = frozenset()
        # (2026-09-23 repair: these three lines had been stranded after
        # _resolve_venue's return by a bad merge — the store never
        # bootstrapped its schema and the post-completion hooks were
        # unset attributes until the adapters wired them.)
        self._ensure_schema()

        # Post-completion callbacks (set by adapters module).
        # Called after mark_attempt_succeeded / mark_attempt_failed.
        self._post_success_callback: Any = None
        self._post_failure_callback: Any = None
        # ADR-105 D-5: fan-out terminal listeners (beside the auto-ingest pair).
        self._terminal_listeners: list[Any] = []

    def _resolve_venue(self, spec: dict[str, Any]) -> str:
        """Cluster-set venue resolution (WP-14).

        ``cluster:<site-name>`` declares a site-bound job — the column stores
        the site name (byte-exact with site.name) so claims land where the spec
        declared. Otherwise this scheduler's site owns creation ("" stays the
        global/shared lane when the site itself has no name).
        """
        venue = str(spec.get("venue") or "").strip()
        if is_cluster_venue(venue):
            return split_cluster_venue_name(venue)
        return self._resolve_bare_venue(venue)

    def _resolve_bare_venue(self, venue: str) -> str:
        """A bare venue (no ``cluster:`` prefix) → the stored venue (N-3).

        With a site name configured only this site resolves: ``""`` and
        ``frontend`` mean this site, its own name stays; anything else (a
        typo such as ``bdrt`` for ``bdrt-front``) would be stored as written
        and never claimed, so it raises ``unknown_venue``. With no site name
        the venue is stored as written (pre-S1a behaviour).
        """
        if not self.site_name:
            return venue
        if venue in OWN_SITE_VENUE_ALIASES or venue == self.site_name:
            return self.site_name
        raise UnknownVenueError(
            f"unknown_venue: {venue!r} is not this site ({self.site_name!r}); "
            f"use '' or '{CLUSTER_VENUE_PREFIX}{self.site_name}'"
        )

    def set_post_completion_callbacks(
        self,
        on_succeeded: Any = None,
        on_failed: Any = None,
    ) -> None:
        """Register post-completion callbacks.

        Args:
            on_succeeded: Callable with signature (job: Job, attempt: JobAttempt) -> None
            on_failed: Callable with signature (job: Job, attempt: JobAttempt, exit_reason: str) -> None
        """
        self._post_success_callback = on_succeeded
        self._post_failure_callback = on_failed

    def add_job_terminal_listener(self, fn: Any) -> None:
        """Register a terminal-transition listener on this store (ADR-105 D-5).

        ``fn(job, state, attempt_or_none, exit_reason)`` is called best-effort
        (an exception is logged, never raised) once per terminal transition:
        ``succeeded``, ``failed`` (only when not requeued), ``cancelled``, and
        ``lost`` (a lost attempt whose job then fails without a retry). The
        auto-ingest pair (``set_post_completion_callbacks``) is unchanged.
        """
        if fn not in self._terminal_listeners:
            self._terminal_listeners.append(fn)

    def fire_job_terminal(
        self,
        job_id: str,
        state: str,
        attempt_id: str | None = None,
        exit_reason: str = "",
    ) -> None:
        """Call every terminal listener (store + process) for one transition.

        Best-effort by contract: a listener, or loading the job for it, never
        blocks or fails the transition that already committed.
        """
        if not self._all_terminal_listeners():
            return
        try:
            job = self.get_job(job_id)
        except Exception as exc:  # noqa: BLE001 — listeners never block a terminal state
            logger.warning("terminal listeners skipped for job %s: %s", job_id, exc)
            return
        self._tell_listeners(job, state, self._attempt_or_none(attempt_id), exit_reason)

    def _all_terminal_listeners(self) -> list[Any]:
        # getattr: harnesses build stores without __init__ (object.__new__).
        return [*getattr(self, "_terminal_listeners", ()), *_PROCESS_TERMINAL_LISTENERS]

    def _tell_listeners(
        self, job: Job, state: str, attempt: Any, exit_reason: str
    ) -> None:
        for fn in self._all_terminal_listeners():
            try:
                fn(job, state, attempt, exit_reason)
            except Exception as exc:  # noqa: BLE001 — best-effort by contract
                logger.warning(
                    "terminal listener failed for job %s (%s): %s",
                    job.job_id,
                    state,
                    exc,
                )

    def announce_cancelled(
        self,
        jobs: list[Job],
        reason: str = "",
        *,
        attempts: dict[str, JobAttempt] | None = None,
    ) -> None:
        """Count and report jobs a committed transaction cancelled. A member
        of a fan-out is reported with its own reason. *attempts*: by job id,
        the attempt whose work may still run (:meth:`_attempts_at_cancel`); a
        listener gets it, so it can tell such a job from one that never
        started (ADR-139 D-5)."""
        for job in jobs:
            why = fan_out.cancel_reason(job.spec) or reason
            logger.info(f"Cancelled job {job.job_id}: {why}")
            METRICS.job_cancelled("durable")
            self._tell_listeners(
                job, "cancelled", (attempts or {}).get(job.job_id), why
            )

    def get_attempts_for_jobs(self, job_ids: list[str]) -> dict[str, list[JobAttempt]]:
        """The attempts of each of *job_ids* that has any, with one query."""
        found: dict[str, list[JobAttempt]] = {}
        if not job_ids:
            return found
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                """
                    SELECT * FROM job_attempts
                    WHERE job_id = ANY(%s)
                    ORDER BY job_id ASC, attempt_no ASC
                """,
                (list(job_ids),),
            )
            for row in cur.fetchall():
                attempt = self._row_to_attempt(row)
                found.setdefault(attempt.job_id, []).append(attempt)
        return found

    def get_cancel_acknowledged_attempts(
        self, since: datetime, limit: int
    ) -> list[JobAttempt]:
        """The attempts whose cancel record (``cancel_record``) is still
        ``cancel_acknowledged`` without a witness, of the script jobs this
        site claims that were cancelled since *since*: the newest cancel
        first, at most *limit*. For the follow-up that asks accounting again
        (``hpc_script_cancel.follow_up``).

        No index covers the record: ``idx_jobs_type`` (job type, status)
        finds the cancelled scripts, the time and the venue are filtered on
        those rows, and ``idx_attempts_job`` joins their attempts, whose
        metrics are then read. That is one scan of every cancelled script
        job, not of the table.
        """
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            venue_scope = claim_venue_scope(self.site_name, "j.venue")
            cur.execute(
                f"""
                    SELECT a.* FROM job_attempts a
                    JOIN jobs j ON j.job_id = a.job_id
                    WHERE j.job_type = %s AND j.status = %s
                      AND j.last_state_change_at >= %s
                      AND {venue_scope}
                      AND a.metrics->%s->>'state' = %s
                      AND a.metrics->%s->>'witness' IS NULL
                    ORDER BY j.last_state_change_at DESC, a.attempt_no DESC
                    LIMIT %s
                """,
                (
                    JobType.HPC_SCRIPT.value,
                    JobStatus.CANCELLED.value,
                    since,
                    self.site_name,
                    CANCEL_KEY,
                    ACKNOWLEDGED,
                    CANCEL_KEY,
                    limit,
                ),
            )
            return [self._row_to_attempt(row) for row in cur.fetchall()]

    def _attempts_at_cancel(self, jobs: list[Job]) -> dict[str, JobAttempt]:
        """By job id, the attempt of each just cancelled job whose work may
        still run (``cancel_record.at_cancel``), for the listeners. Read
        after the cancel committed and best-effort: it only serves the event,
        so a failure names no attempt and never fails the cancel."""
        try:
            attempts = self.get_attempts_for_jobs([job.job_id for job in jobs])
        except Exception:  # the cancel is committed already
            logger.warning("attempts of cancelled jobs not read", exc_info=True)
            return {}
        may_run: dict[str, JobAttempt] = {}
        for job in jobs:
            attempt = at_cancel(job, attempts.get(job.job_id, ())).attempt
            if attempt is not None:
                may_run[job.job_id] = attempt
        return may_run

    def _attempt_or_none(self, attempt_id: str | None) -> Any:
        if not attempt_id:
            return None
        try:
            return self.get_attempt(attempt_id)
        except Exception:  # noqa: BLE001 — the attempt is optional context
            return None

    def _ensure_schema(self) -> None:
        """Ensure database schema exists."""
        conn = self.db_pool.getconn()
        try:
            ensure_schema(conn)
        finally:
            self.db_pool.putconn(conn)

    @staticmethod
    def _advisory_lock_key(job_id: str) -> int:
        """Return a stable int32 advisory-lock key for ``job_id``."""
        digest = hashlib.sha256(job_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], byteorder="big", signed=False) & 0x7FFFFFFF

    @contextmanager
    def _get_conn(self):
        """Get a connection from the pool."""
        conn = self.db_pool.getconn()
        try:
            yield conn
        finally:
            self.db_pool.putconn(conn)

    @contextmanager
    def _advisory_lock(self, conn, job_id: str, *, tries: int = 1):
        """
        Acquire advisory lock for a job (Invariant C).

        This prevents concurrent attempts on the same job,
        even across multiple UMRS instances. Non-blocking; with *tries* > 1
        it waits out a short hold before raising.
        """
        lock_key = self._advisory_lock_key(job_id)

        with conn.cursor() as cur:
            if not _try_advisory_lock(cur, lock_key, tries):
                raise JobStoreError(f"Could not acquire lock for job {job_id}")

            try:
                yield
            except psycopg2.Error:
                # An aborted transaction refuses the unlock too, and the
                # pooled session would keep the lock.
                conn.rollback()
                raise
            finally:
                cur.execute("SELECT pg_advisory_unlock(%s)", (lock_key,))

    # =========================================================================
    # Job Lifecycle Methods
    # =========================================================================

    def create_job(
        self,
        project_id: str,
        user_id: str,
        job_type: JobType,
        spec: dict[str, Any],
        idempotency_key: str | None = None,
        priority: int = 0,
        max_attempts: int = 3,
        restart_policy: RestartPolicy = RestartPolicy.ON_CRASH,
        ttl_seconds: int | None = None,
    ) -> str:
        """
        Create a new job.

        Args:
            project_id: Project/tenant identifier
            user_id: User who created the job
            job_type: Type of job
            spec: Job-specific parameters
            idempotency_key: Optional; computed if not provided
            priority: Higher = more urgent (default 0)
            max_attempts: Maximum retry attempts
            restart_policy: When to retry
            ttl_seconds: Seconds to keep container alive after completion
                        (None=immediate, >0=N seconds, -1=partition walltime)

        Returns:
            job_id of created job

        Raises:
            DuplicateJobError: If idempotency_key already exists for this project
        """
        job_id = generate_job_id()

        inflight_base: str | None = None
        if idempotency_key is None:
            idempotency_key = default_idempotency_key(
                project_id, user_id, job_type, spec
            )
            if job_type in INFLIGHT_DEDUPE_JOB_TYPES:
                inflight_base = compute_idempotency_key(
                    project_id, user_id, job_type, spec
                )

        # WP-14 venue resolution: cluster-set venue wins with prefix stripped
        # (`cluster:rccs-front` → the site-bound label 'rccs-front' so claims
        # map onto site.name exactly); plain empty venue stays site-default
        # (or shared when site_name itself is empty).
        venue = self._resolve_venue(spec)

        now = datetime.now(timezone.utc).replace(tzinfo=None)

        now = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._get_conn() as conn, conn.cursor() as cur:
            if inflight_base is not None:
                _refuse_inflight_duplicate(conn, cur, project_id, inflight_base)
            # ON CONFLICT (not try/UniqueViolation): a plain INSERT that loses
            # the idempotency race logs an ERROR server-side for a fully
            # handled path — it surfaced as ops-watch noise (2026-10-17).
            cur.execute(
                """
                    INSERT INTO jobs (
                        job_id, project_id, user_id, job_type, spec,
                        idempotency_key, status, priority,
                        desired_max_attempts, restart_policy, ttl_seconds,
                        venue, created_at, updated_at
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s
                    )
                    ON CONFLICT (project_id, idempotency_key) DO NOTHING
                    RETURNING job_id
                """,
                (
                    job_id,
                    project_id,
                    user_id,
                    job_type.value,
                    json.dumps(spec),
                    idempotency_key,
                    JobStatus.PLANNED.value,
                    priority,
                    max_attempts,
                    restart_policy.value,
                    ttl_seconds,
                    venue,
                    now,
                    now,
                ),
            )
            if cur.fetchone() is None:
                # Lost the idempotency race: no row inserted above.
                cur.execute(
                    """
                        SELECT job_id FROM jobs
                        WHERE project_id = %s AND idempotency_key = %s
                    """,
                    (project_id, idempotency_key),
                )
                row = cur.fetchone()
                existing_id = row[0] if row else "unknown"
                raise DuplicateJobError(existing_id)

            conn.commit()
            logger.info(f"Created job {job_id} (type={job_type.value})")
            METRICS.job_submitted(job_type.value)
            METRICS.jobs_created(job_type.value)
            return job_id

    def create_fan_out_graph(
        self,
        project_id: str,
        user_id: str,
        parent_job_type: JobType,
        parent_spec: dict[str, Any],
        children: list[dict[str, Any]],
        priority: int = 0,
        max_attempts: int = 3,
        restart_policy: RestartPolicy = RestartPolicy.ON_CRASH,
        ttl_seconds: int | None = None,
        idempotency_key: str | None = None,
    ) -> str:
        """Create a durable parent and dependency-aware child jobs.

        The parent and every child are one transaction. With an
        ``idempotency_key`` (the parent's), a second call raises
        DuplicateJobError and creates nothing.

        Every row carries its venue (N-1, 2026-10-24): before, the parent and
        child rows were inserted without one, so they defaulted to ``''`` and
        any umrs-front sharing the jobs table could claim a QUEUED child and
        run it with no ``--account`` under its own service connection. Each
        row now resolves its venue like ``create_job`` (``_resolve_venue``):
        this site unless the spec names ``cluster:<site>``.
        """
        parent_id = generate_job_id()
        names = _fan_out_names(children)
        graph = _fan_out_dependency_graph(names, children)
        child_ids = [generate_job_id() for _ in children]
        name_to_id = dict(zip(names, child_ids, strict=True))
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        opts = (priority, max_attempts, restart_policy.value, ttl_seconds)
        child_rows = [
            self._fan_out_child_row(
                (project_id, user_id, child_id, now, opts),
                child,
                _fan_out_child_spec(
                    child,
                    parent_spec,
                    {
                        "parent_job_id": parent_id,
                        "name": name,
                        "depends_on": [name_to_id[dep] for dep in graph[name]],
                    },
                ),
            )
            for name, child, child_id in zip(names, children, child_ids, strict=True)
        ]
        parent_graph_spec = dict(parent_spec)
        parent_graph_spec["_fan_out"] = {"children": child_ids}
        parent_row = (
            parent_id,
            project_id,
            user_id,
            parent_job_type.value,
            json.dumps(parent_graph_spec),
            idempotency_key
            or compute_idempotency_key(
                project_id, user_id, parent_job_type, parent_graph_spec
            ),
            JobStatus.RUNNING.value,
            *opts,
            child_ids,
            self._resolve_venue(parent_spec),
            now,
            now,
            now,
        )
        self._insert_fan_out_rows(parent_row, child_rows)
        return parent_id

    def _fan_out_child_row(
        self, ctx: tuple[Any, ...], child: dict[str, Any], child_spec: dict[str, Any]
    ) -> tuple[Any, ...]:
        """One child row; QUEUED now unless it waits on siblings (PLANNED)."""
        project_id, user_id, child_id, now, opts = ctx
        child_type = JobType(child["job_type"])
        waits = bool(child_spec["_fan_out"]["depends_on"])
        return (
            child_id,
            project_id,
            user_id,
            child_type.value,
            json.dumps(child_spec),
            compute_idempotency_key(project_id, user_id, child_type, child_spec),
            JobStatus.PLANNED.value if waits else JobStatus.QUEUED.value,
            *opts,
            None if waits else now,
            self._resolve_venue(child_spec),
            now,
            now,
        )

    def _insert_fan_out_rows(
        self, parent_row: tuple[Any, ...], child_rows: list[tuple[Any, ...]]
    ) -> None:
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO jobs (
                    job_id, project_id, user_id, job_type, spec, idempotency_key,
                    status, priority, desired_max_attempts, restart_policy,
                    ttl_seconds, fan_out_child_job_ids, venue, created_at,
                    updated_at, last_state_change_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (project_id, idempotency_key) DO NOTHING
                RETURNING job_id
                """,
                parent_row,
            )
            if cur.fetchone() is None:
                cur.execute(
                    """
                        SELECT job_id FROM jobs
                        WHERE project_id = %s AND idempotency_key = %s
                    """,
                    (parent_row[1], parent_row[5]),
                )
                existing = cur.fetchone()
                conn.rollback()
                raise DuplicateJobError(existing[0] if existing else "unknown")
            cur.executemany(
                """
                INSERT INTO jobs (
                    job_id, project_id, user_id, job_type, spec, idempotency_key,
                    status, priority, desired_max_attempts, restart_policy,
                    ttl_seconds, next_run_at, venue, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                child_rows,
            )
            conn.commit()

    def _reconcile_fan_out_parent(self, conn: Any, child_job_id: str) -> list[Job]:
        """Settle the fan-out parent of a job that ended, in the transaction
        that ended it (``fan_out.settle_parent``). Returns the children this
        cancelled, for :meth:`announce_cancelled` after the commit."""
        rows = fan_out.settle_parent_of(conn, child_job_id)
        return [self._row_to_job(row) for row in rows]

    def get_job(self, job_id: str) -> Job:
        """Get job by ID."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute("SELECT * FROM jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            if not row:
                raise JobNotFoundError(f"Job not found: {job_id}")
            return self._row_to_job(row)

    def get_jobs_batch(self, job_ids: list[str]) -> dict[str, Job]:
        """Get multiple jobs by ID in a single query.

        Returns a dict mapping job_id -> Job. Missing IDs are silently omitted.
        """
        if not job_ids:
            return {}
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                "SELECT * FROM jobs WHERE job_id = ANY(%s)",
                (job_ids,),
            )
            return {row["job_id"]: self._row_to_job(row) for row in cur.fetchall()}

    def get_job_by_idempotency_key(
        self, project_id: str, idempotency_key: str
    ) -> Job | None:
        """Get job by idempotency key (for duplicate detection)."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                """
                    SELECT * FROM jobs
                    WHERE project_id = %s AND idempotency_key = %s
                """,
                (project_id, idempotency_key),
            )
            row = cur.fetchone()
            return self._row_to_job(row) if row else None

    def enqueue_job(self, job_id: str, when: datetime | None = None) -> None:
        """
        Enqueue a job for scheduling.

        Transitions: PLANNED → QUEUED
        Holds advisory lock to prevent races with create_attempt.
        """
        when = when or datetime.now(timezone.utc).replace(tzinfo=None)
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._get_conn() as conn, self._advisory_lock(conn, job_id):
            with conn.cursor() as cur:
                cur.execute(
                    """
                        UPDATE jobs SET
                            status = %s,
                            next_run_at = %s,
                            last_state_change_at = %s
                        WHERE job_id = %s AND status = %s
                        RETURNING job_id
                    """,
                    (
                        JobStatus.QUEUED.value,
                        when,
                        now,
                        job_id,
                        JobStatus.PLANNED.value,
                    ),
                )

                if cur.fetchone() is None:
                    conn.rollback()
                    raise InvalidTransitionError(
                        f"Cannot enqueue job {job_id} (not in PLANNED status)"
                    )
                conn.commit()
                logger.debug(f"Enqueued job {job_id} for {when}")

    def claim_next_jobs(self, limit: int = 10) -> list[str]:
        """
        Claim QUEUED jobs ready to run (WP-14 venue-scoped).

        Returns job_ids of jobs that are:
        - status = QUEUED AND next_run_at <= now
        - venue = '' (shared, unless disabled) OR venue = this scheduler's site_name
        - not an extension job type this process has no lane for (U3 S3b, D8:
          the row stays QUEUED for a front with the extension)
        - not a chunk of a chunked selection whose owner already has the
          site's cap of chunks running (ADR-115 S8, ``batch_slots``)
        - ordered by priority DESC, next_run_at ASC
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        skip = sorted(self.unclaimable_job_types)

        with self._get_conn() as conn, conn.cursor() as cur:
            # Use FOR UPDATE SKIP LOCKED for concurrent schedulers
            venue_scope = claim_venue_scope(self.site_name)
            cur.execute(
                f"""
                    {CLAIM_SLOT_CTE}
                    SELECT job_id FROM jobs
                    WHERE status = %s
                      AND next_run_at <= %s
                      AND {venue_scope}
                      AND NOT (job_type = ANY(%s::text[]))
                      AND {CLAIM_SLOT_SQL}
                    ORDER BY priority DESC, next_run_at ASC
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                """,
                (
                    JobStatus.QUEUED.value,
                    now,
                    self.site_name,
                    skip,
                    *claim_slot_params(),
                    limit,
                ),
            )

            return [row[0] for row in cur.fetchall()]

    def list_jobs(
        self,
        project_id: str | None = None,
        status: JobStatus | None = None,
        job_type: JobType | None = None,
        limit: int = 100,
        offset: int = 0,
        user_id: str | None = None,
    ) -> list[Job]:
        """List jobs with optional filters (``user_id``: the owner's jobs only)."""
        conditions = []
        params = []

        if user_id is not None:
            conditions.append("user_id = %s")
            params.append(user_id)
        if project_id:
            conditions.append("project_id = %s")
            params.append(project_id)
        if status:
            conditions.append("status = %s")
            params.append(status.value)
        if job_type:
            conditions.append("job_type = %s")
            params.append(job_type.value)

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""

        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                f"""
                    SELECT * FROM jobs
                    {where_clause}
                    ORDER BY created_at DESC, job_id DESC
                    LIMIT %s OFFSET %s
                """,
                params + [limit, offset],
            )

            return [self._row_to_job(row) for row in cur.fetchall()]

    def list_jobs_page(
        self,
        filters: JobReadFilters,
        *,
        after: JobKeysetPosition | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Job]:
        """One shaped page of jobs (ADR-105 D-6, slice S6a).

        Same order as ``list_jobs`` (``created_at DESC, job_id DESC``); with
        ``after``, only rows strictly after that keyset position. The
        caller's scope is in ``filters`` (the route builds it from the
        verified identity), never in the cursor.
        """
        sql, params = page_sql(filters, after=after, limit=limit, offset=offset)
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(sql, params)
            return [self._row_to_job(row) for row in cur.fetchall()]

    def summarize_jobs(self, filters: JobReadFilters) -> list[SummaryGroup]:
        """``summary=true``: one group per (status, job_type) under ``filters``."""
        sql, params = summary_sql(filters)
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(sql, params)
            return [
                SummaryGroup(
                    status=str(row["status"]),
                    kind=str(row["job_type"]),
                    n=int(row["n"]),
                    oldest=row["oldest"],
                    newest=row["newest"],
                )
                for row in cur.fetchall()
            ]

    def count_jobs(
        self,
        project_id: str | None = None,
        user_id: str | None = None,
        status: JobStatus | str | None = None,
        job_type: JobType | None = None,
    ) -> int:
        """Count jobs under ``list_jobs``'s filters (same WHERE clause).

        H-1 (2026-10-18): the web dashboard's overview and job-list totals
        call this with the caller's owner filter (admins: no filter).
        ``status`` may be a JobStatus or its string value.
        """
        conditions = []
        params: list[Any] = []
        if user_id is not None:
            conditions.append("user_id = %s")
            params.append(user_id)
        if project_id:
            conditions.append("project_id = %s")
            params.append(project_id)
        if status:
            conditions.append("status = %s")
            params.append(getattr(status, "value", status))
        if job_type:
            conditions.append("job_type = %s")
            params.append(job_type.value)
        where_clause = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM jobs{where_clause}", params)
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def import_owners(self, statuses: Iterable[str]) -> set[tuple[str, str]]:
        """``(user_id, project_id)`` of this site's source imports in one of
        *statuses* (the account sweep's work list)."""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT user_id, project_id FROM jobs"
                " WHERE job_type = %s AND status = ANY(%s) AND venue IN (%s, '')",
                (JobType.SOURCE_IMPORT.value, list(statuses), self.site_name),
            )
            return {(str(user), str(pid or "")) for user, pid in cur.fetchall()}

    def newest_verify_jobs(
        self, project_id: str, user_id: str, objects: list[tuple[str, str, str]]
    ) -> dict[tuple[str, str], VerifyJobs]:
        """The user's ``OBJECT_VERIFY`` jobs at this site for each
        ``(bucket, key, etag)``: the newest one (one that has not ended wins)
        and the failed ones. A job that names no ETag reads the object as it
        is now, so it can be the newest, but its failure may be another
        version's and is not counted. One that was never queued is left out."""
        buckets, keys, etags = zip(*objects, strict=True) if objects else ((), (), ())
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                WITH found AS (
                    SELECT o.bucket, o.key, j.job_id, j.created_at,
                           NOT (j.status = ANY(%s)) AS open,
                           j.status = %s
                             AND trim(both '"' from j.spec->>'etag') = o.etag AS failed
                    FROM unnest(%s::text[], %s::text[], %s::text[])
                         AS o(bucket, key, etag)
                    JOIN jobs j
                      ON j.spec->>'bucket' = o.bucket AND j.spec->>'key' = o.key
                     AND COALESCE(trim(both '"' from j.spec->>'etag'), '')
                         IN ('', o.etag)
                    WHERE j.project_id = %s AND j.user_id = %s AND j.job_type = %s
                      AND j.status <> %s AND j.venue IN (%s, '')
                ), per_object AS (
                    SELECT bucket, key, bool_or(open) AS open,
                           (array_agg(job_id ORDER BY open DESC, created_at DESC,
                                      job_id DESC))[1] AS newest,
                           COUNT(*) FILTER (WHERE failed) AS failures,
                           (array_agg(job_id ORDER BY created_at DESC, job_id DESC)
                              FILTER (WHERE failed))[1] AS last_failed
                    FROM found GROUP BY bucket, key
                )
                SELECT bucket, key, newest, open, failures, COALESCE(last_failed, ''),
                       COALESCE((SELECT a.exit_reason FROM job_attempts a
                                 WHERE a.job_id = last_failed
                                 ORDER BY a.attempt_no DESC LIMIT 1), '')
                FROM per_object
                """,
                (
                    sorted(status.value for status in TERMINAL_JOB_STATUSES),
                    JobStatus.FAILED.value,
                    list(buckets),
                    list(keys),
                    list(etags),
                    project_id,
                    user_id,
                    JobType.OBJECT_VERIFY.value,
                    JobStatus.PLANNED.value,
                    self.site_name,
                ),
            )
            return {(row[0], row[1]): VerifyJobs(*row[2:]) for row in cur.fetchall()}

    def live_extension_jobs(self, job_type: JobType) -> list[Job]:
        """Every live row of an extension lane, including terminal jobs with
        an active attempt (whose sandbox can still exist)."""
        terminal = sorted(status.value for status in TERMINAL_JOB_STATUSES)
        active = sorted(status.value for status in ACTIVE_ATTEMPT_STATUSES)
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            venue_scope = claim_venue_scope(self.site_name, "j.venue")
            cur.execute(
                f"""
                SELECT j.* FROM jobs j
                WHERE j.job_type = %s
                  AND {venue_scope}
                  AND (
                      NOT (j.status = ANY(%s))
                      OR EXISTS (
                          SELECT 1 FROM job_attempts a
                          WHERE a.job_id = j.job_id AND a.status = ANY(%s)
                      )
                  )
                ORDER BY j.created_at ASC
                """,
                (job_type.value, self.site_name, terminal, active),
            )
            return [self._row_to_job(row) for row in cur.fetchall()]

    def live_venue_session_ids(self) -> list[str]:
        """Live sessions this site can own, including NULL/terminal job rows.

        Linked rows follow their job's venue exactly like ``live_extension_jobs``.
        Unlinked and dangling legacy rows carry no reliable site scope, so every
        front keeps refusing to boot until an operator has drained them.
        """
        states = ["provisioning", "running", "paused"]
        with self._get_conn() as conn, conn.cursor() as cur:
            venue_scope = claim_venue_scope(
                self.site_name, "j.venue", parenthesized=False
            )
            cur.execute(
                f"""
                SELECT s.session_id FROM companion_venue_sessions s
                LEFT JOIN jobs j ON j.job_id = s.job_id
                WHERE s.state = ANY(%s)
                  AND (
                      s.job_id = '' OR j.job_id IS NULL OR {venue_scope}
                  )
                ORDER BY s.started_at ASC
                """,
                (states, self.site_name),
            )
            return [str(row[0]) for row in cur.fetchall()]

    # =========================================================================
    # Attempt Lifecycle Methods
    # =========================================================================

    def create_attempt(self, job_id: str, backend: str) -> str:
        """
        Create a new attempt for a job.

        Must hold advisory lock for the job.
        Transitions job: QUEUED (or PLANNED, an attempt admitted at
        creation) → RUNNING. Any other status raises InvalidTransitionError
        and creates no attempt: a cancel that landed after the scheduler
        claimed the job stays a cancel (peer review F2, 2026-09-26). A chunk
        of a chunked selection without a free slot raises BatchSlotsFullError
        and stays QUEUED (ADR-115 S8).
        """
        attempt_id = generate_attempt_id()
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._get_conn() as conn, self._advisory_lock(conn, job_id):
            with conn.cursor() as cur:
                # Get current attempt count
                cur.execute(
                    """
                        SELECT COALESCE(MAX(attempt_no), 0) FROM job_attempts
                        WHERE job_id = %s
                    """,
                    (job_id,),
                )
                max_attempt = cur.fetchone()[0]
                attempt_no = max_attempt + 1

                # Create attempt
                cur.execute(
                    """
                        INSERT INTO job_attempts (
                            attempt_id, job_id, attempt_no, backend, status,
                            umrs_instance_id, scheduler_claimed_at, created_at
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s
                        )
                    """,
                    (
                        attempt_id,
                        job_id,
                        attempt_no,
                        backend,
                        AttemptStatus.CREATED.value,
                        self.umrs_instance_id,
                        now,
                        now,
                    ),
                )

                # Update job state
                cur.execute(
                    f"""
                        UPDATE jobs SET
                            status = %s,
                            active_attempt_id = %s,
                            last_state_change_at = %s
                        WHERE job_id = %s AND status IN (%s, %s)
                        RETURNING job_id, {SLOT_COLUMNS}
                    """,
                    (
                        JobStatus.RUNNING.value,
                        attempt_id,
                        now,
                        job_id,
                        JobStatus.PLANNED.value,
                        JobStatus.QUEUED.value,
                    ),
                )
                started = cur.fetchone()
                if started is None:
                    conn.rollback()
                    raise InvalidTransitionError(
                        f"Cannot start an attempt of job {job_id} "
                        "(not PLANNED or QUEUED)"
                    )
                if not take_slot(cur, started[1:]):
                    conn.rollback()
                    raise BatchSlotsFullError(
                        f"job {job_id} waits: its owner's chunk slots are taken"
                    )

                conn.commit()
                logger.info(
                    f"Created attempt {attempt_id} (job={job_id}, no={attempt_no})"
                )
                return attempt_id

    def get_attempt(self, attempt_id: str) -> JobAttempt:
        """Get attempt by ID."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                "SELECT * FROM job_attempts WHERE attempt_id = %s", (attempt_id,)
            )
            row = cur.fetchone()
            if not row:
                raise AttemptNotFoundError(f"Attempt not found: {attempt_id}")
            return self._row_to_attempt(row)

    def get_attempts_for_job(self, job_id: str) -> list[JobAttempt]:
        """Get all attempts for a job, ordered by attempt_no."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                """
                    SELECT * FROM job_attempts
                    WHERE job_id = %s
                    ORDER BY attempt_no ASC
                """,
                (job_id,),
            )
            return [self._row_to_attempt(row) for row in cur.fetchall()]

    def get_active_attempts(self) -> list[JobAttempt]:
        """SUBMITTED/RUNNING attempts of the jobs this site claims.

        Same venue predicate as ``claim_next_jobs``: the four umrs-front
        servers share umrs_db, and an unscoped read made every front's
        monitor poll and transition the other fronts' attempts (ops-watch
        #587/#588, 2026-10-27; 7afb44c1 scoped the claim only).
        """
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            venue_scope = claim_venue_scope(self.site_name, "j.venue")
            cur.execute(
                f"""
                    SELECT a.* FROM job_attempts a
                    JOIN jobs j ON j.job_id = a.job_id
                    WHERE a.status IN (%s, %s)
                      AND {venue_scope}
                    ORDER BY a.created_at ASC
                """,
                (
                    AttemptStatus.SUBMITTED.value,
                    AttemptStatus.RUNNING.value,
                    self.site_name,
                ),
            )
            return [self._row_to_attempt(row) for row in cur.fetchall()]

    def mark_attempt_submitted(self, attempt_id: str, backend_ref: str) -> None:
        """
        Mark attempt as submitted to backend.

        Transitions: CREATED → SUBMITTED
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE job_attempts SET
                        status = %s,
                        backend_ref = %s,
                        started_at = %s,
                        status_detail = 'submitted to backend'
                    WHERE attempt_id = %s AND status = %s
                    RETURNING attempt_id
                """,
                (
                    AttemptStatus.SUBMITTED.value,
                    backend_ref,
                    now,
                    attempt_id,
                    AttemptStatus.CREATED.value,
                ),
            )

            if cur.fetchone() is None:
                conn.rollback()
                raise InvalidTransitionError(
                    f"Cannot mark attempt {attempt_id} as submitted"
                )
            conn.commit()
            logger.debug(f"Attempt {attempt_id} submitted (ref={backend_ref})")

    def mark_attempt_running(
        self, attempt_id: str, status_detail: str | None = None
    ) -> None:
        """
        Mark attempt as running.

        Transitions: SUBMITTED → RUNNING
        """
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE job_attempts SET
                        status = %s,
                        status_detail = COALESCE(%s, 'running')
                    WHERE attempt_id = %s AND status = %s
                    RETURNING attempt_id
                """,
                (
                    AttemptStatus.RUNNING.value,
                    status_detail,
                    attempt_id,
                    AttemptStatus.SUBMITTED.value,
                ),
            )

            if cur.fetchone() is None:
                conn.rollback()
                raise InvalidTransitionError(
                    f"Cannot mark attempt {attempt_id} as running"
                )
            conn.commit()

        # WP-12: record the queue_wait phase span (best-effort)
        self._record_attempt_timing(
            attempt_id, "running", datetime.now(timezone.utc).replace(tzinfo=None)
        )

    def mark_attempt_succeeded(
        self,
        attempt_id: str,
        commit: bool = True,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        """
        Mark attempt as succeeded.

        Transitions: SUBMITTED/RUNNING → SUCCEEDED
        If commit=True, also sets commit_attempt_id on parent job.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._get_conn() as conn, conn.cursor() as cur:
            fan_out.lock_family_of_attempt(conn, attempt_id)
            # Update attempt
            cur.execute(
                """
                    UPDATE job_attempts SET
                        status = %s,
                        ended_at = %s,
                        exit_reason = 'success',
                        status_detail = 'completed successfully',
                        metrics = COALESCE(metrics, '{}')::jsonb || %s::jsonb
                    WHERE attempt_id = %s AND status IN (%s, %s)
                    RETURNING job_id
                """,
                (
                    AttemptStatus.SUCCEEDED.value,
                    now,
                    json.dumps(metrics or {}),
                    attempt_id,
                    AttemptStatus.SUBMITTED.value,
                    AttemptStatus.RUNNING.value,
                ),
            )

            row = cur.fetchone()
            if row is None:
                conn.rollback()
                raise InvalidTransitionError(
                    f"Cannot mark attempt {attempt_id} as succeeded"
                )

            job_id = row[0]

            # Update job
            update_fields = [
                "status = %s",
                "active_attempt_id = NULL",
                "last_state_change_at = %s",
            ]
            update_values = [JobStatus.COMPLETED.value, now]

            if commit:
                update_fields.append("commit_attempt_id = %s")
                update_values.append(attempt_id)

            update_values.append(job_id)

            cur.execute(
                f"""
                    UPDATE jobs SET {", ".join(update_fields)}
                    WHERE job_id = %s
                """,
                update_values,
            )

            blocked = self._reconcile_fan_out_parent(conn, job_id)

            conn.commit()
            logger.info(f"Attempt {attempt_id} succeeded (commit={commit})")
            METRICS.job_completed("durable")

            # P7a: persist this attempt's execution manifest (best-effort)
            self._persist_attempt_manifest(attempt_id, job_id)

            # WP-12: record the wall phase span (best-effort)
            self._record_attempt_timing(attempt_id, "ended", now)

            # Invoke post-success hook (best-effort, non-blocking)
            self._invoke_post_success(attempt_id, job_id)
        self.fire_job_terminal(job_id, "succeeded", attempt_id, "success")
        if blocked:
            self.announce_cancelled(blocked)

    def _record_attempt_timing(
        self, attempt_id: str, phase: str, when: datetime
    ) -> None:
        """WP-12: record one attempt phase span (best-effort; never blocks).

        Computes the phase milliseconds from the attempt row's started_at,
        observes the histogram (authority-bounded labels), and persists the
        phase record under attempts.metrics['timing'] — surfaced through
        GET /umrs/jobs/{id} attempts.
        """
        try:
            from .timing import attempt_phases

            attempt = self.get_attempt(attempt_id)
            fields = attempt_phases(
                started_at=attempt.started_at, transitioned_at=when, phase=phase
            )
            fields = {k: v for k, v in fields.items() if v is not None}
            if not fields:
                return
            for field_name, ms in fields.items():
                METRICS.attempt_phase_seconds(
                    attempt.backend, field_name.removesuffix("_ms"), ms / 1000
                )
            with self._get_conn() as conn, conn.cursor() as cur:
                cur.execute(
                    """UPDATE job_attempts
                       SET metrics = COALESCE(metrics, '{}')::jsonb || %s::jsonb
                       WHERE attempt_id = %s""",
                    (json.dumps({"timing": fields}), attempt_id),
                )
            # WP-12 r2: same phase window → OTel span (no-op without OTel).
            from .timing import maybe_emit_attempt_span

            job_type = ""
            trace_id = ""
            try:
                job = self.get_job(attempt.job_id)
                job_type = str(getattr(job, "job_type", "") or "")
                trace_id = _research_loop_trace_id(job)
            except (AttributeError, RuntimeError):
                # span attribute enrichment only; missing job row must not block
                job_type = ""
            maybe_emit_attempt_span(
                job_id=str(getattr(attempt, "job_id", "")),
                attempt_id=attempt_id,
                attempt_no=int(getattr(attempt, "attempt_no", 0)),
                backend=str(getattr(attempt, "backend", "")),
                job_type=job_type,
                trace_id=trace_id,
                started_at=attempt.started_at,
                transitioned_at=when,
                fields=fields,
            )
        except Exception:
            logger.exception(
                "attempt timing persistence failed for %s (phase=%s)", attempt_id, phase
            )

    def _persist_attempt_manifest(self, attempt_id: str, job_id: str) -> None:
        """P7a: assemble + persist this attempt's ExecutionManifest (G-P7-1).

        Merged under attempts.metrics['manifest'] (no schema change);
        best-effort by design — a manifest failure never blocks the
        attempt's terminal state.
        """
        try:
            job = self.get_job(job_id)
            attempts = self.get_attempts_for_job(job_id)
            from .manifest import build_model_pins, execution_manifest
            from .provenance import build_provenance

            spec = job.spec or {}
            pins = build_model_pins(spec)
            # WP-10 r2: venue enrichment — only when a real, vendor-side
            # VectorVersionStore is wired at boot. An absent store must not
            # "discover" anything.
            vvs = self.vector_version_store
            if vvs is not None:
                for pin in pins:
                    try:
                        version = vvs.get_active_version(pin["name"])
                    except (AttributeError, RuntimeError):
                        # venue lookup failure must never block a manifest
                        version = None
                    if version is not None:
                        pin["venue_active_version"] = str(
                            getattr(version, "model_version", "")
                        )
            manifest = execution_manifest(
                provenance=build_provenance(job, attempts).to_dict(),
                model_pins=pins,
                **_manifest_identity(spec),
            )
            with self._get_conn() as conn, conn.cursor() as cur:
                cur.execute(
                    """UPDATE job_attempts
                       SET metrics = COALESCE(metrics, '{}')::jsonb || %s::jsonb
                       WHERE attempt_id = %s""",
                    (json.dumps({"manifest": manifest}), attempt_id),
                )
        except Exception:
            logger.exception("manifest persistence failed for attempt %s", attempt_id)

    def get_attempt_manifest(self, attempt_id: str) -> dict[str, Any] | None:
        """Persisted ExecutionManifest for one attempt (None when unset)."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                "SELECT metrics ->> 'manifest' AS manifest FROM job_attempts WHERE attempt_id = %s",
                (attempt_id,),
            )
            row = cur.fetchone()
        if not row or row["manifest"] is None:
            return None
        from .manifest import without_host_name

        manifest = row["manifest"]
        # Rows stored before the host name was dropped still hold one.
        return without_host_name(
            manifest if isinstance(manifest, dict) else json.loads(manifest)
        )

    def get_latest_attempt_manifest(self, job_id: str) -> dict[str, Any] | None:
        """Persisted manifest for one job (commit attempt preferred, else newest)."""
        job = self.get_job(job_id)
        attempts = self.get_attempts_for_job(job_id)
        ordered = sorted(
            attempts,
            key=lambda a: (a.attempt_id != job.commit_attempt_id, a.attempt_no),
            reverse=True,
        )
        for attempt in ordered:
            manifest = self.get_attempt_manifest(attempt.attempt_id)
            if manifest:
                return manifest
        return None

    def record_attempt_credentials(
        self, attempt_id: str, credentials: dict[str, Any]
    ) -> None:
        """WP-11: persist an attempt-scoped credential record (metrics slot).

        Never stores secret material — only scope, TTL and expiry.
        """
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """UPDATE job_attempts
                   SET metrics = COALESCE(metrics, '{}')::jsonb || %s::jsonb
                   WHERE attempt_id = %s""",
                (json.dumps({"credentials": credentials}), attempt_id),
            )

    def get_attempt_credentials(self, attempt_id: str) -> dict[str, Any] | None:
        """The persisted credential record for one attempt (None when unset)."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                "SELECT metrics ->> 'credentials' AS credentials FROM job_attempts WHERE attempt_id = %s",
                (attempt_id,),
            )
            row = cur.fetchone()
        if not row or row["credentials"] is None:
            return None
        creds = row["credentials"]
        return creds if isinstance(creds, dict) else json.loads(creds)

    def _invoke_post_success(self, attempt_id: str, job_id: str) -> None:
        """Best-effort post-success hook dispatch."""
        if self._post_success_callback is None:
            return
        try:
            attempt = self.get_attempt(attempt_id)
            job = self.get_job(job_id)
            self._post_success_callback(job, attempt)
        except Exception as exc:  # noqa: BLE001 — post-success hook must never block the terminal state
            logger.warning(
                "Post-success hook failed for attempt %s job %s: %s",
                attempt_id,
                job_id,
                exc,
            )

    def mark_attempt_failed(
        self,
        attempt_id: str,
        exit_reason: str,
        retry_delay: int | None = None,
    ) -> bool:
        """
        Mark attempt as failed.

        Transitions: CREATED/SUBMITTED/RUNNING → FAILED

        Args:
            attempt_id: Attempt to mark failed
            exit_reason: Reason for failure
            retry_delay: If provided and retries available, requeue job

        Returns:
            True if job was requeued for retry
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        requeued = False
        blocked: list[Job] = []

        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            fan_out.lock_family_of_attempt(conn, attempt_id)
            # Update attempt
            cur.execute(
                """
                    UPDATE job_attempts SET
                        status = %s,
                        ended_at = %s,
                        exit_reason = %s,
                        status_detail = 'failed'
                    WHERE attempt_id = %s AND status IN (%s, %s, %s)
                    RETURNING job_id, attempt_no
                """,
                (
                    AttemptStatus.FAILED.value,
                    now,
                    exit_reason,
                    attempt_id,
                    AttemptStatus.CREATED.value,
                    AttemptStatus.SUBMITTED.value,
                    AttemptStatus.RUNNING.value,
                ),
            )

            row = cur.fetchone()
            if row is None:
                conn.rollback()
                raise InvalidTransitionError(
                    f"Cannot mark attempt {attempt_id} as failed"
                )

            job_id = row["job_id"]
            attempt_no = row["attempt_no"]

            # Get job to check retry policy
            cur.execute("SELECT * FROM jobs WHERE job_id = %s", (job_id,))
            job_row = cur.fetchone()
            job = self._row_to_job(job_row)

            budget_exhausted = _terminal_exit_reason(attempt_id, exit_reason)
            tries = tries_used(cur, job_id)

            # Check if we should retry (the D-3 marker forces the failed branch
            # regardless of remaining retry budget).
            if (not budget_exhausted) and job.can_retry(tries):
                delay = retry_delay or job.get_backoff_delay(tries)
                next_run = now + timedelta(seconds=delay)

                cur.execute(
                    """
                        UPDATE jobs SET
                            status = %s,
                            active_attempt_id = NULL,
                            next_run_at = %s,
                            last_state_change_at = %s
                        WHERE job_id = %s
                    """,
                    (JobStatus.QUEUED.value, next_run, now, job_id),
                )

                requeued = True
                logger.info(
                    f"Attempt {attempt_id} failed, job {job_id} requeued for {next_run}"
                )
                METRICS.retry_attempt("durable")
            else:
                # No more retries
                cur.execute(
                    """
                        UPDATE jobs SET
                            status = %s,
                            active_attempt_id = NULL,
                            last_state_change_at = %s
                        WHERE job_id = %s
                    """,
                    (JobStatus.FAILED.value, now, job_id),
                )

                logger.warning(
                    f"Attempt {attempt_id} failed, job {job_id} exhausted retries"
                )
                METRICS.job_failed("durable")

                blocked = self._reconcile_fan_out_parent(conn, job_id)

            conn.commit()

            # WP-12: record the wall phase span (best-effort)
            self._record_attempt_timing(attempt_id, "ended", now)

            # P7a: persist manifest for the failed attempt (best-effort)
            self._persist_attempt_manifest(attempt_id, job_id)

            # Invoke post-failure hook when job itself failed (no retry).
            if not requeued:
                self._invoke_post_failure(job_id, attempt_no, exit_reason)
        # ADR-105 D-5: listeners run after the pooled connection is returned
        # (inside the block, an exhausted pool would drop the event).
        if not requeued:
            self.fire_job_terminal(job_id, "failed", attempt_id, exit_reason)
        if blocked:
            self.announce_cancelled(blocked)
        return requeued

    def _invoke_post_failure(
        self, job_id: str, attempt_no: int, exit_reason: str
    ) -> None:
        """Best-effort post-failure hook dispatch (the auto-ingest pair)."""
        if not self._post_failure_callback:
            return
        try:
            job = self.get_job(job_id)
            self._post_failure_callback(job, attempt_no, exit_reason)
        except Exception as exc:  # noqa: BLE001 — post-failure hook must never block the terminal state
            logger.warning("Post-failure hook failed for job %s: %s", job_id, exc)

    def mark_attempt_lost(
        self,
        attempt_id: str,
        ignore_reason: str = "umrs_restart",
    ) -> bool:
        """
        Mark attempt as LOST (UMRS crash recovery).

        Transitions: CREATED/SUBMITTED/RUNNING → LOST
        Does NOT automatically requeue - caller must handle that. The job's
        own terminal transition (and so the ``lost`` terminal listener call)
        belongs to that caller: the reconciler fires it when the job then
        fails without a retry (ADR-105 D-5).

        Returns:
            True if this call marked it, False if the attempt had ended.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE job_attempts SET
                        status = %s,
                        ended_at = %s,
                        exit_reason = 'lost on umrs restart',
                        ignored_at = %s,
                        ignore_reason = %s,
                        status_detail = 'marked lost during reconciliation'
                    WHERE attempt_id = %s AND status IN (%s, %s, %s)
                    RETURNING job_id
                """,
                (
                    AttemptStatus.LOST.value,
                    now,
                    now,
                    ignore_reason,
                    attempt_id,
                    AttemptStatus.CREATED.value,
                    AttemptStatus.SUBMITTED.value,
                    AttemptStatus.RUNNING.value,
                ),
            )

            if cur.fetchone() is None:
                conn.rollback()
                # May have already been marked - not an error
                logger.debug(f"Attempt {attempt_id} already processed")
                return False

            conn.commit()
            logger.info(f"Marked attempt {attempt_id} as LOST ({ignore_reason})")
            METRICS.job_lost("durable")
            return True

    def update_attempt_status_detail(self, attempt_id: str, status_detail: str) -> None:
        """Update status_detail for progress tracking."""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE job_attempts SET status_detail = %s
                    WHERE attempt_id = %s
                """,
                (status_detail, attempt_id),
            )
            conn.commit()

    def update_attempt_metrics(self, attempt_id: str, metrics: dict[str, Any]) -> None:
        """Merge metrics into attempt record."""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE job_attempts SET
                        metrics = COALESCE(metrics, '{}')::jsonb || %s::jsonb
                    WHERE attempt_id = %s
                """,
                (json.dumps(metrics), attempt_id),
            )
            conn.commit()

    # ── origin lineage (ADR-046 A2: jobs spawned from a session) ────────────

    def stamp_spec_origin(self, job_id: str, origin: dict[str, Any]) -> bool:
        """Merge ``spec.origin`` onto one job (session lineage; additive, never
        rewrites other spec keys). Returns True when a row was updated."""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE jobs SET
                        spec = COALESCE(spec, '{}')::jsonb || %s::jsonb,
                        updated_at = NOW()
                    WHERE job_id = %s
                """,
                (json.dumps({"origin": dict(origin)}), job_id),
            )
            updated = cur.rowcount > 0
            conn.commit()
        return updated

    def find_job_id_by_spec_value(
        self, job_type: JobType, key: str, value: str
    ) -> str | None:
        """Newest job of ``job_type`` whose top-level ``spec[key]`` equals value."""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    SELECT job_id FROM jobs
                    WHERE job_type = %s AND spec->>%s = %s
                    ORDER BY created_at DESC LIMIT 1
                """,
                (job_type.value, key, value),
            )
            row = cur.fetchone()
        return str(row[0]) if row else None

    def workflow_sources(
        self, statuses: Iterable[str], ignore: Iterable[str] = ()
    ) -> list[dict[str, Any]]:
        """The distinct ``source_path``, ``workflow_name`` and
        ``workflow_version`` of every workflow run in one of *statuses*, on
        any site and without a limit; the jobs in *ignore* are left out."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                """
                    SELECT DISTINCT spec->>'source_path' AS source_path,
                           spec->>'workflow_name' AS workflow_name,
                           spec->>'workflow_version' AS workflow_version
                    FROM jobs
                    WHERE job_type = %s AND status = ANY(%s)
                      AND NOT (job_id = ANY(%s))
                """,
                (JobType.WORKFLOW_RUN.value, list(statuses), list(ignore)),
            )
            return [dict(row) for row in cur.fetchall()]

    def list_jobs_by_origin_session(
        self, session_id: str, limit: int = 100
    ) -> list[Job]:
        """Jobs whose ``spec.origin.session_id`` is this session (any venue)."""
        with (
            self._get_conn() as conn,
            conn.cursor(cursor_factory=RealDictCursor) as cur,
        ):
            cur.execute(
                """
                    SELECT * FROM jobs
                    WHERE spec->'origin'->>'session_id' = %s
                    ORDER BY created_at DESC LIMIT %s
                """,
                (session_id, limit),
            )
            return [self._row_to_job(row) for row in cur.fetchall()]

    # =========================================================================
    # Job Control Methods
    # =========================================================================

    def fail_pending_job(self, job_id: str, *, reason: str) -> bool:
        """Fail a queued/planned row without manufacturing a backend attempt.

        The scheduler decides when the persisted grace expired.  This atomic
        transition leaves a racing cancel or successful claim as the winner.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        blocked: list[Job] = []
        with self._get_conn() as conn, self._advisory_lock(conn, job_id):
            fan_out.lock_family(conn, job_id)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE jobs SET
                        status = %s,
                        active_attempt_id = NULL,
                        next_run_at = NULL,
                        last_state_change_at = %s
                    WHERE job_id = %s AND status IN (%s, %s)
                    RETURNING job_id
                    """,
                    (
                        JobStatus.FAILED.value,
                        now,
                        job_id,
                        JobStatus.PLANNED.value,
                        JobStatus.QUEUED.value,
                    ),
                )
                failed = cur.fetchone() is not None
            if failed:
                blocked = self._reconcile_fan_out_parent(conn, job_id)
            conn.commit()
        if failed:
            METRICS.job_failed("extension_not_enabled")
            self.fire_job_terminal(job_id, "failed", None, reason)
            self.announce_cancelled(blocked)
        return failed

    def settle_terminal_job_attempts_for_drain(
        self, job_id: str, *, reason: str = "extension drain"
    ) -> list[str]:
        """LOST-settle active attempts of an already-terminal job only.

        This deliberately does not touch the job's outcome, active/commit
        pointers or next_run_at, and fires no additional terminal event.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        active = sorted(status.value for status in ACTIVE_ATTEMPT_STATUSES)
        terminal = sorted(status.value for status in TERMINAL_JOB_STATUSES)
        with (
            self._get_conn() as conn,
            self._advisory_lock(conn, job_id, tries=_CANCEL_LOCK_TRIES),
            conn.cursor() as cur,
        ):
            cur.execute(
                """
                    UPDATE job_attempts AS a SET
                        status = %s,
                        ended_at = %s,
                        exit_reason = %s,
                        ignored_at = %s,
                        ignore_reason = 'extension_drain',
                        status_detail = 'settled after terminal job during extension drain'
                    WHERE a.job_id = %s AND a.status = ANY(%s)
                      AND EXISTS (
                          SELECT 1 FROM jobs j
                          WHERE j.job_id = a.job_id AND j.status = ANY(%s)
                      )
                    RETURNING a.attempt_id
                """,
                (
                    AttemptStatus.LOST.value,
                    now,
                    f"extension drain: {reason}"[:400],
                    now,
                    job_id,
                    active,
                    terminal,
                ),
            )
            settled = [str(row[0]) for row in cur.fetchall()]
            conn.commit()
        for _attempt_id in settled:
            METRICS.job_lost("durable")
        if settled:
            logger.info("Settled terminal job %s drain attempts %s", job_id, settled)
        return settled

    def cancel_job(
        self,
        job_id: str,
        reason: str = "user_cancelled",
        *,
        attempt_id: str | None = None,
    ) -> list[Job]:
        """
        Cancel a job (stop scheduling further attempts).

        Does NOT kill running backend jobs (a script job on Slurm is its
        caller's to stop: ``hpc_script_cancel.stop_scripts``). A fan-out parent takes the
        children that have not ended with it; a cancelled child takes those
        that waited for it, and settles its parent (``jobs.fan_out``). All of
        it is one transaction.
        Holds advisory lock to prevent races with create_attempt, and waits
        out a short hold of it (``_CANCEL_LOCK_TRIES``): the scheduler's
        create_attempt holds it exactly while a run is being dispatched.

        With *attempt_id* it cancels only while the job runs on that attempt:
        what a backend says about one attempt never ends a newer one.

        Returns:
            Every job this cancelled, *job_id* first. Work of theirs that
            runs in this process is the caller's to stop
            (``workflow_run.notify_cancelled``).
        """
        with (
            self._get_conn() as conn,
            self._advisory_lock(conn, job_id, tries=_CANCEL_LOCK_TRIES),
        ):
            if attempt_id and not fan_out.lock_running_on(conn, job_id, attempt_id):
                raise InvalidTransitionError(
                    f"Cannot cancel job {job_id} (not running on {attempt_id})"
                )
            rows = fan_out.cancel_family(conn, job_id, reason)
            if not rows:
                raise InvalidTransitionError(
                    f"Cannot cancel job {job_id} (already terminal)"
                )
            conn.commit()
        cancelled = [self._row_to_job(row) for row in rows]
        self.announce_cancelled(
            cancelled, reason, attempts=self._attempts_at_cancel(cancelled)
        )
        return cancelled

    def reopen_client_job(self, job_id: str) -> list[str]:
        """Make a client-hosted job ready for its client's next attempt.

        ADR-092 slice 7: a team plan run is a ``research_loop_job`` its
        client hosts (``spec.hosting = 'client'``); a resume is attempt N+1.
        Under the job's advisory lock: an attempt still active is marked
        LOST (its client is gone or moved: at most one attempt is active,
        INV-04), and the job goes back to PLANNED from any status but
        CANCELLED, never to QUEUED, so no scheduler claims it. The commit
        pointer is kept. Returns the superseded attempt ids. Only
        client-hosted jobs match (slice 8: and venue-hosted ones, whose
        worker opens the attempt); any other job raises.
        """
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        reopenable = (
            JobStatus.PLANNED.value,
            JobStatus.QUEUED.value,
            JobStatus.RUNNING.value,
            JobStatus.COMPLETED.value,
            JobStatus.FAILED.value,
        )
        with (
            self._get_conn() as conn,
            self._advisory_lock(conn, job_id),
            conn.cursor() as cur,
        ):
            cur.execute(
                """
                    UPDATE jobs SET
                        status = %s,
                        active_attempt_id = NULL,
                        next_run_at = NULL,
                        last_state_change_at = %s
                    WHERE job_id = %s
                      AND spec->>'hosting' IN ('client', 'venue')
                      AND status IN (%s, %s, %s, %s, %s)
                    RETURNING job_id
                """,
                (JobStatus.PLANNED.value, now, job_id, *reopenable),
            )
            if cur.fetchone() is None:
                conn.rollback()
                raise InvalidTransitionError(
                    f"Cannot reopen job {job_id} (not a client-hosted job, or cancelled)"
                )
            cur.execute(
                """
                    UPDATE job_attempts SET
                        status = %s,
                        ended_at = %s,
                        exit_reason = 'superseded by a new attempt of its client',
                        ignored_at = %s,
                        ignore_reason = 'client_resume',
                        status_detail = 'superseded'
                    WHERE job_id = %s AND status IN (%s, %s, %s)
                    RETURNING attempt_id
                """,
                (
                    AttemptStatus.LOST.value,
                    now,
                    now,
                    job_id,
                    AttemptStatus.CREATED.value,
                    AttemptStatus.SUBMITTED.value,
                    AttemptStatus.RUNNING.value,
                ),
            )
            superseded = [row[0] for row in cur.fetchall()]
            conn.commit()
        if superseded:
            logger.info(f"Reopened job {job_id}; superseded attempts {superseded}")
        return superseded

    def retry_job(self, job_id: str) -> None:
        """
        Force requeue a job (admin operation).

        Gives the job its whole budget of tries again (``jobs.tries``) and
        requeues immediately. A fan-out parent requeues its failed and
        cancelled children instead; a child also requeues the children that
        were cancelled for want of it. Every requeued row that carries a plan
        commit's approval is marked as started again in the same transaction
        (``fan_out.RESTARTED_AT_KEY``): the approval covered its first start.
        Holds advisory lock to prevent races with create_attempt.
        """
        self.get_job(job_id)  # JobNotFoundError
        with self._get_conn() as conn, self._advisory_lock(conn, job_id):
            refusal = fan_out.retry_family(conn, job_id)
            if refusal:
                raise InvalidTransitionError(f"Cannot retry job {job_id} ({refusal})")
            conn.commit()
        logger.info(f"Force-requeued job {job_id}")
        METRICS.retry_attempt("admin_force")

    def restart_mcp_job(self, job_id: str) -> None:
        """Atomically supersede an MCP instance's attempts and requeue its job.

        The job keeps its identity and spec. The MCP executor starts the next
        attempt, and its reaper stops containers left by the superseded ones.
        """
        with (
            self._get_conn() as conn,
            self._advisory_lock(conn, job_id, tries=_CANCEL_LOCK_TRIES),
        ):
            parent, job = fan_out.lock_family(conn, job_id)
            if job is None:
                conn.rollback()
                raise JobNotFoundError(f"Job not found: {job_id}")
            fan_out_block = job["fan_out"] if isinstance(job["fan_out"], dict) else {}
            if (
                parent
                or job["fan_out_child_job_ids"] is not None
                or fan_out_block.get("parent_job_id")
            ):
                conn.rollback()
                raise InvalidTransitionError(
                    f"Cannot restart fan-out job {job_id} as an MCP instance"
                )
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT job_type FROM jobs WHERE job_id = %s", (job_id,))
                if cur.fetchone()["job_type"] != JobType.MCP_SERVER.value:
                    conn.rollback()
                    raise InvalidTransitionError(
                        f"Cannot restart non-MCP job {job_id} as an MCP instance"
                    )

                now = datetime.now(timezone.utc).replace(tzinfo=None)
                fan_out._end_attempts(cur, [job], "mcp_restart")
                cur.execute(
                    """
                        UPDATE jobs SET
                            status = %s,
                            active_attempt_id = NULL,
                            next_run_at = %s,
                            last_state_change_at = %s
                        WHERE job_id = %s
                    """,
                    (JobStatus.QUEUED.value, now, now, job_id),
                )
                renew_tries(cur, [job_id])
            conn.commit()
            logger.info("Restarting MCP instance job %s", job_id)

    def update_heartbeat(self, job_id: str) -> None:
        """Update job heartbeat timestamp (for HA detection)."""
        with self._get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                    UPDATE jobs SET last_heartbeat_at = NOW()
                    WHERE job_id = %s
                """,
                (job_id,),
            )
            conn.commit()

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _row_to_job(self, row: dict) -> Job:
        """Convert database row to Job object."""
        return Job(
            job_id=row["job_id"],
            project_id=row["project_id"],
            user_id=row["user_id"],
            job_type=JobType(row["job_type"]),
            spec=row["spec"]
            if isinstance(row["spec"], dict)
            else json.loads(row["spec"]),
            idempotency_key=row["idempotency_key"],
            status=JobStatus(row["status"]),
            priority=row["priority"],
            desired_max_attempts=row["desired_max_attempts"],
            restart_policy=RestartPolicy(row["restart_policy"]),
            ttl_seconds=row.get("ttl_seconds"),
            fan_out_child_job_ids=row.get("fan_out_child_job_ids") or [],
            next_run_at=row["next_run_at"],
            active_attempt_id=row["active_attempt_id"],
            commit_attempt_id=row["commit_attempt_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_state_change_at=row.get("last_state_change_at"),
            last_heartbeat_at=row.get("last_heartbeat_at"),
            venue=str(row.get("venue") or ""),
        )

    def _row_to_attempt(self, row: dict) -> JobAttempt:
        """Convert database row to JobAttempt object."""
        metrics = row.get("metrics", {})
        if isinstance(metrics, str):
            metrics = json.loads(metrics)

        return JobAttempt(
            attempt_id=row["attempt_id"],
            job_id=row["job_id"],
            attempt_no=row["attempt_no"],
            backend=row["backend"],
            backend_ref=row.get("backend_ref"),
            status=AttemptStatus(row["status"]),
            started_at=row.get("started_at"),
            ended_at=row.get("ended_at"),
            exit_reason=row.get("exit_reason"),
            log_uri=row.get("log_uri"),
            metrics=metrics,
            umrs_instance_id=row.get("umrs_instance_id"),
            scheduler_claimed_at=row.get("scheduler_claimed_at"),
            status_detail=row.get("status_detail"),
            ignored_at=row.get("ignored_at"),
            ignore_reason=row.get("ignore_reason"),
            created_at=row["created_at"],
        )
