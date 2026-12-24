"""
Janitor: Background cleanup task.

Responsibilities:
- U-111: Idle timeout teardown (TTL enforcement)
- U-112: Orphan job cleanup (stale/stuck jobs)
- Ended-row retention: FAILED / TERMINATED / EXPIRED rows leave the
  registry after ``failed_retention_sec`` (2026-11-03)
- Blank-partition moves: a pending provision moves to another of its
  candidate partitions once that one is blank (2026-11-04)
- Run release (ADR-123 slice 2): an endpoint a workflow run started with
  ``keep: run`` stops once no run of its project leases it
  (``run_release_pass``)

This runs as a background task in the UMRS service.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from .base import OrchestratorBackend
from .co_serve import is_co_served
from .detection import detect_backend
from .endpoint_registry import (
    ENDED_STATUSES,
    EndpointRegistry,
    EndpointStatus,
    ended_since,
    get_registry,
)
from .factory import get_orchestrator, resolve_configured_backend_name
from .provision_failure_cap import (
    REAPED_STUCK_MARK,
    current_venue,
    record_reaped_stuck,
)
from .role_probes import is_configuration_error
from .run_release_pass import ReleaseHook, RunStateFn
from .serve_window import is_hard_deadline

logger = logging.getLogger(__name__)


def _has_idle_ttl(endpoint: Any) -> bool:
    try:
        return int((endpoint.metadata or {}).get("idle_ttl_sec") or 0) > 0
    except (TypeError, ValueError):
        return False


def _never_auto_extended(endpoint: Any) -> bool:
    """Rows whose deadline is theirs to keep: an idle TTL (``mark_used``
    slides it) or a hard deadline (ADR-122 amendment: only an explicit
    extend moves it, up to its ceiling)."""
    return _has_idle_ttl(endpoint) or is_hard_deadline(endpoint)


def _expiry_reason(endpoint: Any) -> str:
    return "deadline" if is_hard_deadline(endpoint) else "ttl"


def _stamp(endpoint: Any, name: str) -> datetime | None:
    value = getattr(endpoint, name, None)
    return value if isinstance(value, datetime) else None


def _stuck_since(endpoint: Any) -> datetime:
    """Where the stuck clock of a PROVISIONING/STARTING row starts.

    Re-review N4 (2026-10-23): queue time is not stuck time. A STARTING row
    ages from when it turned STARTING, a PROVISIONING row whose job left the
    queue (remote Slurm's bring-up, location not yet published) from when it
    left, so a job that queued past the stuck timeout gets its full window
    (it used to be reaped within seconds, and counted as the model's
    failure). A row without the stamps (older ones) ages from ``created_at``.
    """
    starting_at = _stamp(endpoint, "starting_at")
    if endpoint.status == EndpointStatus.STARTING and starting_at is not None:
        return starting_at
    return _stamp(endpoint, "left_queue_at") or endpoint.created_at


#: Slurm reasons that mean "legitimately waiting in the queue". These are
#: not failures, so a stuck endpoint reporting one is preserved.
_BENIGN_QUEUE_REASONS = (
    "Resources",
    "Priority",
    "BeginTime",
    "Dependency",
    "JobArrayTaskLimit",
)


def _benign_queue_wait(job_status: Any, reason: str | None) -> bool:
    """The job still waits in the queue for a benign reason."""
    from .base import JobStatus

    return (
        job_status == JobStatus.PENDING
        and bool(reason)
        and any(b in str(reason) for b in _BENIGN_QUEUE_REASONS)
    )


def _service_hold_digests() -> set[str] | None:
    """Recipe digests of this front's ADR-106 ``service`` entries; None if unreadable."""
    from .endpoint_relay import keep_alive_policies
    from .provision_roster import roster_entries

    try:
        policies = keep_alive_policies(roster_entries())
    except Exception as exc:  # noqa: BLE001 - fail safe: keep every hold
        logger.warning("Ended-row retention: roster unreadable, holds kept: %s", exc)
        return None
    return {policy.digest for policy in policies if policy.service and policy.digest}


def _is_service_hold(endpoint: Any, digests: set[str] | None) -> bool:
    """A FAILED replica of a service's current recipe: it holds the upgrade.

    ADR-106 D-4: while a canary of the new recipe is FAILED the controller
    stops the roll and the old replicas keep serving, so the row stays until
    the recipe changes. Unknown digests (roster unreadable) keep every row
    that carries one.
    """
    from .service_controller import DIGEST_KEY

    digest = (endpoint.metadata or {}).get(DIGEST_KEY)
    if endpoint.status != EndpointStatus.FAILED or not digest:
        return False
    return digests is None or digest in digests


def _cancel_durable_lineage(endpoint: Any) -> None:
    """ADR-058 D-4: tombstone the durable lineage behind a reaped row.

    Best-effort — the janitor's verdict is the registry row, never the
    cancel's success; failures are explicitly logged with both identities
    (evidence line shape pinned by fixture tests)."""
    durable_job_id = (getattr(endpoint, "metadata", None) or {}).get("durable_job_id")
    if not durable_job_id:
        return
    from umrs.jobs.cancel_gateway import cancel_job_best_effort

    cancelled = cancel_job_best_effort(
        durable_job_id, reason=f"janitor_stuck_reaper:{endpoint.job_id}"
    )
    if cancelled:
        logger.info(
            "janitor reaper lineage cancel: endpoint=%s durable_job=%s "
            "cancelled (reason=janitor_stuck_reaper)",
            endpoint.job_id,
            durable_job_id,
        )


def _cancel_release_lineage(endpoint: Any) -> None:
    """A run release whose deprovision was unachieved ends the durable
    lineage too (ADR-058 D-2), as the deprovision route does."""
    durable_job_id = (getattr(endpoint, "metadata", None) or {}).get("durable_job_id")
    if not durable_job_id:
        return
    from umrs.jobs.cancel_gateway import cancel_job_best_effort

    cancel_job_best_effort(
        durable_job_id, reason=f"endpoint_run_release:{endpoint.job_id}"
    )


def _degraded_metadata(
    endpoint: Any, failures: int, error: str | None, models: list[str], now: datetime
) -> dict[str, Any]:
    """Registry metadata for a failing engine probe on a DEGRADED endpoint.

    ``degraded_since`` marks the first failing probe after the degrade: the
    walltime relay stops counting a long-degraded endpoint as live
    (``endpoint_relay.DEGRADED_GRACE_SEC``, 2026-10-07). Rows degraded before
    the field existed get it on their next failing probe.
    """
    update: dict[str, Any] = {
        "detail": (
            f"degraded: engine probe failed ({failures} consecutive; {error or 'unreachable'})"
        ),
        "readiness_error": str(error or "unreachable")[:200],
        "readiness_models": models,
    }
    if not (endpoint.metadata or {}).get("degraded_since"):
        update["degraded_since"] = now.isoformat()
    return update


@dataclass
class JanitorConfig:
    """Configuration for janitor task."""

    # How often to run cleanup (seconds)
    interval_sec: int = 60

    # Grace period before removing expired endpoints
    ttl_grace_sec: int = 30

    # How long an endpoint can be stuck in provisioning/starting
    stuck_timeout_sec: int = 600  # 10 minutes

    # Maximum cleanup batch size
    batch_size: int = 10

    # Enable/disable specific cleanup tasks
    enable_ttl_cleanup: bool = True
    enable_orphan_cleanup: bool = True
    enable_stuck_cleanup: bool = True
    enable_liveness_cleanup: bool = True

    # Ended-row retention (2026-11-03). Nothing removed FAILED / TERMINATED
    # rows, so every failed provision stayed in the registry for good and
    # kept the front's /umrs/endpoints/health "degraded" (rccs and bdrt on
    # the README status since 2026-11-02). The audit trail keeps the
    # attempt (provision failure cap); the row goes after this long.
    enable_failed_retention: bool = True
    failed_retention_sec: int = 21600

    # Blank-partition moves (2026-11-04; maintainer: every ng-dgx-s /
    # ng-dgx-m* partition is equivalent, start service models on a blank
    # one). A provision queued at least ``partition_move_after_sec`` is
    # offered to the backend's ``move_if_blank``; a job is retried at most
    # every ``partition_move_cooldown_sec`` (a probe cannot see other
    # users' pending jobs, so a move may still wait).
    enable_partition_move: bool = True
    partition_move_after_sec: int = 120
    partition_move_cooldown_sec: int = 300

    # R-HC1: READY-side engine probe. The backend job-status check (ghost
    # pruning) only sees Slurm allocation state; a rivault allocation can
    # outlive its own engine stack (vllm/litellm exits) for days while the
    # registry keeps the endpoint listed as READY and every chat via its
    # gateway 502s. Each janitor cycle probes READY/DEGRADED endpoints'
    # engine readiness at host:port and flips READY → DEGRADED after
    # ``engine_probe_degrade_after`` consecutive failures (and back on
    # recovery), so list surfaces carry ground truth.
    enable_engine_probe: bool = True
    engine_probe_degrade_after: int = 3
    engine_probe_timeout_sec: int = 8
    # Warm-up grace: skip probing READY endpoints younger than this. Without
    # it the 3-cycles-under-5-min window wins over the 12-20 min rivault
    # bring-up (loading model over NFS), and the probe flips READY → DEGRADED
    # *on healthy warming engines* — a false positive that scares the same
    # surfaces the probe was meant to protect. Recovery for DEGRADED rows is
    # ALWAYS allowed regardless of age (probe success flips them back to true).
    engine_probe_grace_sec: int = 1200

    # Auto-extend TTL for endpoints whose backend jobs are still alive.
    # When enabled, each janitor cycle checks READY endpoints near expiry
    # and extends their expires_at by ttl_auto_extend_sec if the backend
    # (Slurm/K8s/Compose) job is still running. This prevents the registry
    # from killing endpoints whose Slurm allocation is still valid.
    enable_ttl_auto_extend: bool = True
    ttl_auto_extend_sec: int = 600  # extend by 10 minutes each cycle
    ttl_auto_extend_threshold_sec: int = 120  # extend when <2 min remain

    # ADR-123 slice 2: stop an endpoint a workflow run started with
    # ``endpoint.keep: run`` once no run of its project still leases it
    # (``run_release_pass``). A row stays ``run_release_linger_sec`` after
    # its last request; a lease whose run cannot be found is pruned after
    # ``run_lease_unknown_grace_sec`` (at least the durable requeue window).
    enable_run_release: bool = True
    run_release_linger_sec: int = 300
    run_lease_unknown_grace_sec: int = 1800

    @classmethod
    def from_env(cls) -> JanitorConfig:
        """Create config from environment variables."""
        import os

        return cls(
            interval_sec=int(os.getenv("JANITOR_INTERVAL_SEC", "60")),
            ttl_grace_sec=int(os.getenv("JANITOR_TTL_GRACE_SEC", "30")),
            stuck_timeout_sec=int(os.getenv("JANITOR_STUCK_TIMEOUT_SEC", "600")),
            batch_size=int(os.getenv("JANITOR_BATCH_SIZE", "10")),
            enable_ttl_cleanup=os.getenv("JANITOR_ENABLE_TTL", "true").lower()
            == "true",
            enable_orphan_cleanup=os.getenv("JANITOR_ENABLE_ORPHAN", "true").lower()
            == "true",
            enable_stuck_cleanup=os.getenv("JANITOR_ENABLE_STUCK", "true").lower()
            == "true",
            enable_liveness_cleanup=os.getenv("JANITOR_ENABLE_LIVENESS", "true").lower()
            == "true",
            enable_failed_retention=os.getenv(
                "JANITOR_ENABLE_FAILED_RETENTION", "true"
            ).lower()
            == "true",
            failed_retention_sec=int(
                os.getenv("JANITOR_FAILED_RETENTION_SEC", "21600")
            ),
            enable_partition_move=os.getenv(
                "JANITOR_ENABLE_PARTITION_MOVE", "true"
            ).lower()
            == "true",
            partition_move_after_sec=int(
                os.getenv("JANITOR_PARTITION_MOVE_AFTER_SEC", "120")
            ),
            partition_move_cooldown_sec=int(
                os.getenv("JANITOR_PARTITION_MOVE_COOLDOWN_SEC", "300")
            ),
            enable_engine_probe=os.getenv("JANITOR_ENABLE_ENGINE_PROBE", "true").lower()
            == "true",
            engine_probe_degrade_after=max(
                1, int(os.getenv("JANITOR_PROBE_DEGRADE_AFTER", "3"))
            ),
            engine_probe_timeout_sec=int(os.getenv("JANITOR_PROBE_TIMEOUT_SEC", "8")),
            engine_probe_grace_sec=int(os.getenv("JANITOR_PROBE_GRACE_SEC", "1200")),
            enable_ttl_auto_extend=os.getenv(
                "JANITOR_ENABLE_TTL_AUTO_EXTEND", "true"
            ).lower()
            == "true",
            ttl_auto_extend_sec=int(os.getenv("JANITOR_TTL_AUTO_EXTEND_SEC", "600")),
            ttl_auto_extend_threshold_sec=int(
                os.getenv("JANITOR_TTL_AUTO_EXTEND_THRESHOLD_SEC", "120")
            ),
            enable_run_release=os.getenv("JANITOR_ENABLE_RUN_RELEASE", "true").lower()
            == "true",
            run_release_linger_sec=int(
                os.getenv("JANITOR_RUN_RELEASE_LINGER_SEC", "300")
            ),
            run_lease_unknown_grace_sec=int(
                os.getenv("JANITOR_RUN_LEASE_UNKNOWN_GRACE_SEC", "1800")
            ),
        )


@dataclass
class CleanupResult:
    """Result of a cleanup run."""

    ttl_expired: int = 0
    ttl_extended: int = 0
    stuck_cleaned: int = 0
    orphans_cleaned: int = 0
    ghosts_pruned: int = 0
    ended_pruned: int = 0
    queued_moved: int = 0
    engines_degraded: int = 0
    engines_recovered: int = 0
    runs_released: int = 0
    errors: list[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []

    @property
    def total_cleaned(self) -> int:
        """Total endpoints cleaned."""
        return (
            self.ttl_expired
            + self.stuck_cleaned
            + self.orphans_cleaned
            + self.ghosts_pruned
            + self.ended_pruned
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ttl_expired": self.ttl_expired,
            "ttl_extended": self.ttl_extended,
            "stuck_cleaned": self.stuck_cleaned,
            "orphans_cleaned": self.orphans_cleaned,
            "ghosts_pruned": self.ghosts_pruned,
            "ended_pruned": self.ended_pruned,
            "queued_moved": self.queued_moved,
            "engines_degraded": self.engines_degraded,
            "engines_recovered": self.engines_recovered,
            "runs_released": self.runs_released,
            "total_cleaned": self.total_cleaned,
            "errors": self.errors,
        }


class Janitor:
    """
    Background janitor for endpoint cleanup.

    Handles:
    - TTL expiration (idle timeout)
    - Stuck job cleanup
    - Orphan detection
    """

    def __init__(
        self,
        config: JanitorConfig | None = None,
        registry: EndpointRegistry | None = None,
        backend: OrchestratorBackend | None = None,
        venue: str | None = None,
    ):
        self.config = config or JanitorConfig.from_env()
        # The venue whose failed attempts this janitor records (H-3a); None:
        # this server's own, resolved at each reap as before.
        self._venue = venue
        self._registry = registry
        self._backend = backend
        self._task: asyncio.Task | None = None
        self._running = False
        self._cleanup_callbacks: list[Callable[[str], None]] = []
        self._known_jobs: set[str] = set()  # For orphan detection
        # R-HC1: in-memory consecutive engine-probe failure counter per job.
        # Persistence is intentionally in-memory: a missed restart resets to
        # READY-trust, and the boot reconciler owns start-of-process truth.
        self._probe_failures: dict[str, int] = {}
        # Blank-partition moves: when each job was last offered (monotonic).
        self._move_offered: dict[str, float] = {}
        # ADR-123 slice 2: the run-state oracle and the release hook (both
        # server code, injected at sidecar boot), the stop path (None: the
        # orchestration service's deprovision) and the jobs whose last
        # release deprovision was unachieved.
        self._run_state: RunStateFn | None = None
        self._release_hook: ReleaseHook | None = None
        self.deprovision_fn: Callable[[str], Awaitable[Any]] | None = None
        self._release_retry: set[str] = set()
        # Wave I-3 (alpha plan 2026-12-20): passes of other subsystems run on
        # every cycle, injected at sidecar boot like the run-state oracle
        # (the orchestrator never imports the API): the intake upload TTL and
        # verify reconciler (``umrs.api._intake_janitor``), and the purge of old
        # declined proposals (``umrs.knowledge.proposal_retention``).
        self._periodic_passes: dict[str, Callable[[], Any]] = {}

    @property
    def registry(self) -> EndpointRegistry:
        """Get endpoint registry (lazy init)."""
        if self._registry is None:
            self._registry = get_registry()
        return self._registry

    @property
    def backend(self) -> OrchestratorBackend:
        """Get orchestrator backend (lazy init).

        Prefer the explicitly configured backend (env or site.yaml
        ``scheduler.kind``) over environment auto-detection. On front-end
        deployments (e.g. umrs-front containers driving a remote Slurm
        cluster) no local sbatch/kubectl/docker exists, so detection
        returns UNKNOWN and every backend-dependent cleanup silently
        no-ops while orphan cleanup errors every cycle.
        """
        if self._backend is None:
            configured = resolve_configured_backend_name()
            if configured:
                self._backend = get_orchestrator(configured)
                logger.info(
                    "Janitor using configured orchestrator backend: %s", configured
                )
            else:
                detection = detect_backend()
                self._backend = get_orchestrator(detection.backend.value)
        return self._backend

    def set_run_state(self, fn: RunStateFn | None) -> None:
        """The run-state oracle of run-release leases (ADR-123 slice 2)."""
        self._run_state = fn

    def set_release_hook(self, fn: ReleaseHook | None) -> None:
        """Called with ``(release row, outcome)`` when a run-started row is
        released or its release is unachieved (audit, governance)."""
        self._release_hook = fn

    async def _deprovision(self, job_id: str) -> Any:
        if self.deprovision_fn is not None:
            return await self.deprovision_fn(job_id)
        from .service import get_orchestration_service

        return await get_orchestration_service().deprovision(job_id)

    async def _job_status(self, job_id: str) -> Any:
        return await self.backend.get_job_status(job_id)

    async def _release_run_scoped(self) -> int:
        """Stop the run-started rows no run needs any more (ADR-123 slice 2).

        A read-only registry (a reader front) releases nothing: the owner
        front's janitor does. A store failure skips the pass; the next one
        tries again (rows stay bounded by their serving window)."""
        from .run_release_pass import ReleaseSettings, RunReleasePass

        if getattr(self.registry, "_read_only", False) is True:
            return 0
        release = RunReleasePass(
            self.registry,
            self.registry.run_release,
            deprovision=self._deprovision,
            job_status=self._job_status,
            run_state=self._run_state,
            on_release=self._release_hook,
            cancel_lineage=_cancel_release_lineage,
            settings=ReleaseSettings(
                linger_sec=self.config.run_release_linger_sec,
                unknown_grace_sec=self.config.run_lease_unknown_grace_sec,
            ),
            retry=self._release_retry,
        )
        try:
            return await release.run()
        except Exception as exc:  # noqa: BLE001 - never break the other passes
            logger.warning("run release pass failed: %s", exc)
            return 0

    async def _expiry_passes(self, result: CleanupResult) -> None:
        """The TTL and stuck passes (grouped to keep ``_cleanup`` small)."""
        if self.config.enable_ttl_cleanup:
            result.ttl_expired = await self._cleanup_ttl_expired()
        if self.config.enable_stuck_cleanup:
            result.stuck_cleaned = await self._cleanup_stuck()

    def add_periodic_pass(self, name: str, work: Callable[[], Any]) -> None:
        """Run *work* (blocking; in a worker thread) on every cycle; a second
        pass of the same name replaces the first."""
        self._periodic_passes[name] = work

    async def _run_periodic_passes(self) -> None:
        """Each injected pass in turn; a failing one never stops the others."""
        for name, work in list(self._periodic_passes.items()):
            try:
                await asyncio.to_thread(work)
            except Exception as exc:  # noqa: BLE001 - never break the other passes
                logger.warning("janitor pass %s failed: %s", name, exc)

    def add_cleanup_callback(self, callback: Callable[[str], None]):
        """Add callback to be called when an endpoint is cleaned up."""
        self._cleanup_callbacks.append(callback)

    def start(self):
        """Start the background janitor task."""
        if self._running:
            logger.warning("Janitor already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info(f"Janitor started (interval={self.config.interval_sec}s)")

    def stop(self):
        """Stop the background janitor task."""
        self._running = False
        if self._task:
            self._task.cancel()
            self._task = None
        logger.info("Janitor stopped")

    async def run_once(self) -> CleanupResult:
        """Run cleanup once (for testing or manual trigger)."""
        return await self._cleanup()

    async def _run_loop(self):
        """Main janitor loop."""
        while self._running:
            try:
                result = await self._cleanup()
                if result.total_cleaned > 0:
                    logger.info(f"Janitor cleanup: {result.to_dict()}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.exception(f"Janitor error: {e}")

            await asyncio.sleep(self.config.interval_sec)

    async def _cleanup(self) -> CleanupResult:
        """Run all cleanup tasks."""
        result = CleanupResult()
        # First, so an endpoint pass that raises never starves them.
        await self._run_periodic_passes()

        if self.config.enable_engine_probe:
            probe_result = await self._probe_ready_engines()
            result.engines_degraded = probe_result[0]
            result.engines_recovered = probe_result[1]

        if self.config.enable_liveness_cleanup:
            liveness_result = await self._cleanup_ghost_ready()
            result.ghosts_pruned = liveness_result

        # Auto-extend TTL before checking expiry — ensures we don't kill
        # endpoints whose backend Slurm/K8s jobs are still alive.
        if self.config.enable_ttl_auto_extend:
            extend_result = await self._auto_extend_ttl()
            result.ttl_extended = extend_result

        await self._expiry_passes(result)

        if self.config.enable_orphan_cleanup:
            orphan_result = await self._cleanup_orphans()
            result.orphans_cleaned = orphan_result

        if self.config.enable_failed_retention:
            result.ended_pruned = self._cleanup_ended()

        result.queued_moved = await self._move_queued()

        if self.config.enable_run_release:
            result.runs_released = await self._release_run_scoped()

        return result

    async def _move_queued(self) -> int:
        """Move pending provisions to a blank candidate partition.

        Only a backend with ``move_if_blank`` (remote Slurm) takes part. The
        backend checks the job is still pending, probes the row's other
        candidates and moves it with ``scontrol update``; a failure is logged
        and the row is left as it was.
        """
        mover = getattr(self.backend, "move_if_blank", None)
        if not self.config.enable_partition_move or mover is None:
            return 0
        offered = [row for row in self._queued_rows() if self._may_offer_move(row)]
        moves = [await self._offer_move(mover, row) for row in offered]
        return sum(moves)

    def _queued_rows(self) -> list[Any]:
        """PROVISIONING rows; cooldown entries of rows gone from the list are dropped."""
        rows = self.registry.list_all(status_filter=[EndpointStatus.PROVISIONING])
        queued = {row.job_id for row in rows}
        self._move_offered = {
            job: at for job, at in self._move_offered.items() if job in queued
        }
        return rows

    async def _offer_move(self, mover: Any, endpoint: Any) -> bool:
        """One row offered to the backend's mover; True when it moved."""
        self._move_offered[endpoint.job_id] = time.monotonic()
        try:
            return bool(await mover(endpoint.job_id, endpoint.metadata or {}))
        except Exception as exc:  # noqa: BLE001 - one row must not stop the sweep
            logger.warning("Partition move of %s skipped: %s", endpoint.job_id, exc)
            return False

    def _may_offer_move(self, endpoint: Any) -> bool:
        """A queued row with several candidates, past the wait and the cooldown."""
        metadata = endpoint.metadata or {}
        candidates = str(metadata.get("partition_override") or "")
        if "," not in candidates or metadata.get("nodelist_hint"):
            return False
        now = datetime.now(timezone.utc).replace(tzinfo=None)  # rows are naive UTC
        queued_sec = (now - endpoint.created_at).total_seconds()
        if queued_sec < self.config.partition_move_after_sec:
            return False
        last = self._move_offered.get(endpoint.job_id)
        return last is None or (
            time.monotonic() - last >= self.config.partition_move_cooldown_sec
        )

    def _cleanup_ended(self) -> int:
        """Remove FAILED / TERMINATED / EXPIRED rows past the retention.

        The attempt already ended (its job was cleaned up when it failed),
        so only the row goes. A FAILED canary that holds an ADR-106 upgrade
        stays (:func:`_is_service_hold`).
        """
        endpoints = self.registry.list_all(status_filter=list(ENDED_STATUSES))
        if not endpoints:
            return 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)  # rows are naive UTC
        cutoff = now - timedelta(seconds=self.config.failed_retention_sec)
        digests = _service_hold_digests()
        pruned = 0
        for endpoint in endpoints:
            if ended_since(endpoint) > cutoff or _is_service_hold(endpoint, digests):
                continue
            logger.info(
                "Removing ended endpoint %s/%s (job_id=%s, status=%s) after retention",
                endpoint.project_id,
                endpoint.model,
                endpoint.job_id,
                endpoint.status.value,
            )
            self.registry.remove(endpoint.job_id)
            pruned += 1
            if pruned >= self.config.batch_size:
                break
        return pruned

    async def _cleanup_ghost_ready(self) -> int:
        """Remove READY/DEGRADED endpoints whose backend jobs are no longer alive.

        F-012: Ghost endpoint pruning.  Stale "ready" entries in the registry
        make ``r4 endpoint list`` untrustworthy.  This task runs every janitor
        cycle and verifies each READY/DEGRADED endpoint against the backend.
        Endpoints whose backing job has terminated are removed from the
        registry so users never see them.

        Uses the same liveness semantics as the request-time filter in
        ``_filter_live_ready_endpoints``: when the backend cannot be reached
        or returns an inconclusive answer, the endpoint is preserved (fail-safe).
        """
        from .base import JobStatus

        pruned = 0
        endpoints = self._job_rows([EndpointStatus.READY, EndpointStatus.DEGRADED])
        if not endpoints:
            return 0

        for endpoint in endpoints:
            try:
                info = await self.backend.get_job_status(endpoint.job_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Liveness check for %s skipped (backend error): %s",
                    endpoint.job_id,
                    exc,
                )
                continue  # Inconclusive — preserve the endpoint

            status_value = getattr(info, "status", None)
            if status_value in (
                JobStatus.PENDING,
                JobStatus.STARTING,
                JobStatus.READY,
                JobStatus.RUNNING,
            ):
                continue  # Job is alive

            # Backend reports job as terminal — remove ghost endpoint.
            logger.warning(
                "Pruning ghost endpoint %s/%s (job_id=%s, backend_status=%s): "
                "backend job is no longer alive",
                endpoint.project_id,
                endpoint.model,
                endpoint.job_id,
                status_value,
            )
            self.registry.remove(endpoint.job_id)
            pruned += 1

            if pruned >= self.config.batch_size:
                break

        return pruned

    async def _probe_ready_engines(self) -> tuple[int, int]:
        """Probe READY/DEGRADED endpoint engines for ground-truth health (R-HC1).

        Slurm job-status liveness (ghost pruning above) cannot see a rivault
        allocation whose vllm/litellm stack exited underneath it — the
        registry would list READY for days while every chat 502s. Each cycle
        this probes ``http://{endpoint.host}:{endpoint.port}`` once per
        READY/DEGRADED endpoint with the deployment's readiness semantics:

        - ``is_ready``           → READY (or READY recovery from DEGRADED),
          failure counter reset.
        - ``is_degraded``        → weak signal: reachable but unhealthy;
          counted as a failure with the probe detail kept in metadata.
        - unreachable/any error  → counted as a failure (best-effort).

        READY flips to DEGRADED only after ``engine_probe_degrade_after``
        consecutive failures (avoids flakiness on one-off probe faults);
        DEGRADED flips back to READY immediately on any successful probe.
        Rows reporting ``host="pending"`` are skipped (no engine yet).

        Returns:
            ``(degraded_count, recovered_count)`` for this cycle.
        """
        endpoints = self.registry.list_all(
            status_filter=[EndpointStatus.READY, EndpointStatus.DEGRADED],
        )
        degraded = 0
        recovered = 0
        now = datetime.utcnow()
        for endpoint in endpoints:
            if not self._engine_probe_due(endpoint, now):
                continue
            is_ready, models, error = await self._probe_engine(endpoint)
            if is_ready:
                recovered += self._record_probe_pass(endpoint, models)
            else:
                degraded += self._record_probe_failure(endpoint, models, error, now)
        return (degraded, recovered)

    def _engine_probe_due(self, endpoint: Any, now: datetime) -> bool:
        """Whether the row has an address and is past its warm-up grace.

        A READY row that is still older than the probe is structurally blind
        to loading-model time. Never degrade it here: the boot-time reconciler
        owns warmup truth; this loop owns the long-tail drift after grace.
        """
        host = str(getattr(endpoint, "host", "") or "")
        if not host or host == "pending" or not getattr(endpoint, "port", None):
            return False
        created = getattr(endpoint, "created_at", None)
        if endpoint.status != EndpointStatus.READY or created is None:
            return True
        return (now - created) >= timedelta(seconds=self.config.engine_probe_grace_sec)

    async def _probe_engine(self, endpoint: Any) -> tuple[bool, list[str], str]:
        """One probe with the row's own kind: (is_ready, models, error)."""
        from .readiness import get_readiness_poller

        metadata = endpoint.metadata or {}
        probe_path = metadata.get("readiness_path")
        try:
            is_ready, _, models, error = await asyncio.wait_for(
                get_readiness_poller().check_ready_detail(
                    str(endpoint.host),
                    int(endpoint.port),
                    probe_model=endpoint.model,
                    probe_kind=str(metadata.get("readiness_probe") or "models"),
                    probe_path=str(probe_path) if probe_path else None,
                ),
                timeout=max(1, self.config.engine_probe_timeout_sec),
            )
        except Exception as exc:  # noqa: BLE001 - probe must never kill the loop
            return False, [], f"probe_error: {type(exc).__name__}: {exc}"
        return is_ready, models, error

    def _record_probe_pass(self, endpoint: Any, models: list[str]) -> bool:
        """Reset the failure count; True when a DEGRADED row turned READY."""
        self._probe_failures.pop(endpoint.job_id, None)
        if endpoint.status != EndpointStatus.DEGRADED:
            return False
        self.registry.mark_ready(endpoint.job_id)
        self.registry.update_metadata(
            endpoint.job_id,
            {
                "detail": "probe: recovered — engine healthy",
                "readiness_error": None,
                "readiness_models": models,
                "degraded_since": None,
            },
        )
        logger.warning(
            "Engine probe recovery: %s/%s (job_id=%s) DEGRADED → READY",
            endpoint.project_id,
            endpoint.model,
            endpoint.job_id,
        )
        return True

    def _record_probe_failure(
        self, endpoint: Any, models: list[str], error: str, now: datetime
    ) -> bool:
        """Count one failure; True when it turned a READY row DEGRADED.

        A fixture error of a role probe (D-67) is this server's fault, not the
        engine's: it is logged, and the row and its count stay as they are.
        """
        if is_configuration_error(error):
            logger.warning(
                "Engine probe of %s/%s (job_id=%s) could not check the engine: %s",
                endpoint.project_id,
                endpoint.model,
                endpoint.job_id,
                error,
            )
            return False
        failures = self._probe_failures.get(endpoint.job_id, 0) + 1
        self._probe_failures[endpoint.job_id] = failures
        if failures < self.config.engine_probe_degrade_after:
            return False

        newly_degraded = endpoint.status != EndpointStatus.DEGRADED
        if newly_degraded:
            self.registry.mark_degraded(endpoint.job_id)
            logger.warning(
                "Engine probe degradation: %s/%s (job_id=%s) READY → DEGRADED "
                "after %d consecutive failures (%s)",
                endpoint.project_id,
                endpoint.model,
                endpoint.job_id,
                failures,
                error or "unreachable",
            )
        self.registry.update_metadata(
            endpoint.job_id,
            _degraded_metadata(endpoint, failures, error, models, now),
        )
        return newly_degraded

    async def _auto_extend_ttl(self) -> int:
        """Extend TTL for READY endpoints whose backend jobs are still alive.

        When an endpoint's TTL is about to expire but the backend
        Slurm/K8s/Compose job is still running, the registry TTL should
        not kill it prematurely.  This task checks each near-expiry endpoint
        against the backend and extends ``expires_at`` when the job is alive.
        """
        from .base import JobStatus

        extended = 0
        now = datetime.utcnow()
        threshold = timedelta(seconds=self.config.ttl_auto_extend_threshold_sec)

        # Co-served rows renew with their primary (extend_ttl follows the job).
        endpoints = self._job_rows([EndpointStatus.READY, EndpointStatus.DEGRADED])
        for endpoint in endpoints:
            if _never_auto_extended(endpoint):
                continue
            if not endpoint.expires_at:
                continue

            remaining = endpoint.expires_at - now
            if remaining > threshold:
                continue  # Not near expiry yet

            # Near expiry — check backend liveness
            try:
                info = await self.backend.get_job_status(endpoint.job_id)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "TTL auto-extend check for %s skipped (backend error): %s",
                    endpoint.job_id,
                    exc,
                )
                continue  # Inconclusive — don't extend, but don't kill either

            status_value = getattr(info, "status", None)
            if status_value not in (
                JobStatus.PENDING,
                JobStatus.STARTING,
                JobStatus.READY,
                JobStatus.RUNNING,
            ):
                continue  # Job is terminal — let TTL cleanup handle it

            # Backend job is alive — extend TTL
            new_expires = now + timedelta(seconds=self.config.ttl_auto_extend_sec)
            self.registry.extend_ttl(endpoint.job_id, new_expires)
            extended += 1
            logger.info(
                "Auto-extended TTL for %s/%s (job_id=%s) by %ds",
                endpoint.project_id,
                endpoint.model,
                endpoint.job_id,
                self.config.ttl_auto_extend_sec,
            )

        return extended

    async def _cleanup_ttl_expired(self) -> int:
        """
        Clean up endpoints that have exceeded their TTL.

        U-111: Idle timeout teardown.
        """
        cleaned = 0
        now = datetime.utcnow()
        grace = timedelta(seconds=self.config.ttl_grace_sec)

        endpoints = self._job_rows()
        for endpoint in endpoints:
            if endpoint.status not in (EndpointStatus.READY, EndpointStatus.DEGRADED):
                continue

            # Check if TTL has expired (with grace period)
            if not endpoint.expires_at:
                continue
            if now > endpoint.expires_at + grace:
                logger.info(
                    "TTL expired for endpoint %s (reason=%s), cleaning up",
                    endpoint.job_id,
                    _expiry_reason(endpoint),
                )
                success = await self._cleanup_endpoint(endpoint.job_id)
                if success:
                    cleaned += 1

                if cleaned >= self.config.batch_size:
                    break

        return cleaned

    async def _cleanup_stuck(self) -> int:
        """
        Annotate and clean up endpoints stuck in provisioning/starting state.

        For every PROVISIONING/STARTING endpoint this records the scheduler's
        current reason (e.g. Slurm ``MaxMemPerLimit``, ``Resources``,
        ``Priority``) into the endpoint ``detail`` so users can see *why* a
        provision is still pending instead of it failing silently.

        A job that is still legitimately queued (benign reason such as
        ``Resources`` or ``Priority``) is left alone even past the stuck
        timeout — large multi-node, infinite-TTL endpoints can sit in the queue
        for a long time before nodes free up. Endpoints whose job is held for an
        unsatisfiable allocation, or that never reached ready for any other
        reason, are cleaned up once they exceed ``stuck_timeout_sec``.

        Co-served rows (ADR-109 D-2) are not checked: their job is their
        primary's, and its reap removes them with it.
        """
        cleaned = 0
        now = datetime.utcnow()
        stuck = [EndpointStatus.PROVISIONING, EndpointStatus.STARTING]
        for endpoint in self._job_rows(stuck):
            if await self._reap_if_stuck(endpoint, now):
                cleaned += 1
            if cleaned >= self.config.batch_size:
                break
        return cleaned

    async def _reap_if_stuck(self, endpoint: Any, now: datetime) -> bool:
        """Annotate one PROVISIONING/STARTING row; reap it when stuck."""
        # Best-effort: query the backend for the live state + reason so we
        # can surface it and make an informed cleanup decision.
        try:
            info = await self.backend.get_job_status(endpoint.job_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug(
                "Stuck-check for %s skipped (backend error): %s",
                endpoint.job_id,
                exc,
            )
            return False  # Inconclusive — preserve the endpoint
        reason: str | None = getattr(info, "state_reason", None)
        # Surface the reason to users via the endpoint detail field.
        if reason:
            self.registry.update_metadata(
                endpoint.job_id, {"detail": f"queued: {reason}"}
            )
        age = now - _stuck_since(endpoint)
        if age <= timedelta(seconds=self.config.stuck_timeout_sec):
            return False  # Not stuck yet — leave it to keep provisioning
        # Past the stuck timeout. Preserve jobs that are simply waiting in
        # the queue for resources; only reap unsatisfiable / failed ones.
        if _benign_queue_wait(getattr(info, "status", None), reason):
            logger.info(
                "Endpoint %s still queued after %ds (reason=%s); preserving",
                endpoint.job_id,
                int(age.total_seconds()),
                reason,
            )
            return False
        logger.warning(
            "Endpoint %s stuck in %s for >%ds (reason=%s), cleaning up",
            endpoint.job_id,
            endpoint.status.value,
            self.config.stuck_timeout_sec,
            reason or "unknown",
        )
        return await self._reap_stuck(endpoint, reason)

    def _job_rows(self, status_filter: list[EndpointStatus] | None = None) -> list[Any]:
        """Registry rows that own a backend job.

        ADR-109 D-2: a co-served row shares its primary's job. The job-level
        passes (liveness, TTL renewal and expiry, stuck reaping) act on the
        primary, and the registry moves the co-served rows with it.
        """
        return [
            ep
            for ep in self.registry.list_all(status_filter=status_filter)
            if not is_co_served(ep)
        ]

    async def _reap_stuck(self, endpoint: Any, reason: str | None) -> bool:
        """Remove a stuck endpoint; a STARTING one counts as a failed attempt.

        Re-review N2b (2026-10-23): the row used to go without a mark, and the
        failing re-provision cap treats a missing row as not the model's
        failure, so a hanging engine was reaped and re-provisioned every
        ``stuck_timeout_sec``, uncapped. The row is now marked and the attempt
        recorded before the removal.
        """
        error = (
            f"stuck in {endpoint.status.value} for more than "
            f"{self.config.stuck_timeout_sec} s (reason: {reason or 'unknown'}); "
            "reaped by the janitor"
        )
        self.registry.update_metadata(
            endpoint.job_id, {REAPED_STUCK_MARK: datetime.now(timezone.utc).isoformat()}
        )
        record_reaped_stuck(
            endpoint,
            error,
            venue=current_venue() if self._venue is None else self._venue,
            min_starting_sec=self.config.stuck_timeout_sec,
        )
        # ADR-058 D-4: a reaped provisioning row must also tombstone its
        # durable lineage, else a still-QUEUED durable attempt can fire
        # against a row the registry already declared dead (the exact
        # 5434-descendant class).
        _cancel_durable_lineage(endpoint)
        return await self._cleanup_endpoint(endpoint.job_id)

    async def _cleanup_orphans(self) -> int:
        """
        Clean up orphan jobs (jobs in backend but not in registry).

        U-112: Janitor orphan detection.
        """
        cleaned = 0

        try:
            # Get jobs from backend
            backend_jobs = await self.backend.list_jobs()
            backend_job_ids = {job.job_id for job in backend_jobs}

            # Get jobs from registry
            registry_endpoints = self.registry.list_all()
            registry_job_ids = {ep.job_id for ep in registry_endpoints}

            # Find orphans (in backend but not in registry)
            orphan_ids = backend_job_ids - registry_job_ids

            # Filter out newly created jobs (not yet registered)
            # Use known_jobs to track what we've seen before
            old_orphans = orphan_ids & self._known_jobs
            self._known_jobs = backend_job_ids  # Update for next run

            for job_id in old_orphans:
                logger.warning(f"Cleaning up orphan job: {job_id}")
                try:
                    await self.backend.cleanup(job_id)
                    cleaned += 1
                except Exception as e:
                    logger.error(f"Failed to cleanup orphan {job_id}: {e}")

                if cleaned >= self.config.batch_size:
                    break

            self._orphan_failures_record_success()
        except Exception as e:
            self._orphan_failures_record_failure(e)

        return cleaned

    # ── Consecutive-failure backoff (2026-09-18, venue health class) ────
    #
    # A wedged or intentionally-offline venue hits the SAME exception every
    # janitor tick (60s: "Orphan cleanup failed: Connection closed..." on
    # ai4s today). Log the first failures, enter backoff, re-elevate every
    # ``_FAIL_SUMMARY_EVERY`` consecutive failures, and emit an info-level
    # recovery line when the venue comes back. The shape deliberately never
    # advertises a venue-health class (can't fabricate).
    #
    # 2026-10-30 (ops-watch #639): one SSH banner timeout to a login node
    # logged ERROR at streak=1 and the next tick recovered. Failures below
    # ``_FAIL_ESCALATE_AT`` are WARNING; the streak that reaches it is ERROR.
    # The message text is the same at every level, so Ops Watch's fingerprint
    # (numbers normalized) still matches the escalated line to its issue.
    # The old quiet-debug branch (``n % 128 == 32``) was unreachable behind
    # the ``n % 32 == 0`` branch and is gone.
    _FAIL_ESCALATE_AT = 3
    _FAIL_SUMMARY_EVERY = 32

    def _orphan_failures_record_failure(self, exc: Exception) -> None:
        backend_name = getattr(self.backend, "backend_name", "unknown")
        streak_map = getattr(self, "_orphan_fail_streak", None)
        if streak_map is None:
            streak_map = {}
            self._orphan_fail_streak = streak_map
        next_n = streak_map.get(backend_name, 0) + 1
        streak_map[backend_name] = next_n
        if next_n <= self._FAIL_ESCALATE_AT:
            level = (
                logging.ERROR if next_n == self._FAIL_ESCALATE_AT else logging.WARNING
            )
            logger.log(
                level,
                "Orphan cleanup failed (backend=%s, streak=%d): %s",
                backend_name,
                next_n,
                exc,
            )
        elif next_n % self._FAIL_SUMMARY_EVERY == 0:
            logger.error(
                "Orphan cleanup STILL failing (backend=%s, streak=%d consecutive): %s",
                backend_name,
                next_n,
                exc,
            )

    def _orphan_failures_record_success(self) -> None:
        backend_name = getattr(self.backend, "backend_name", "unknown")
        streak_map = getattr(self, "_orphan_fail_streak", None)
        if not streak_map:
            return
        prev = streak_map.pop(backend_name, 0)
        if prev >= 1:
            logger.info(
                "orphan cleanup recovered (backend=%s after %d consecutive failures)",
                backend_name,
                prev,
            )

    async def _cleanup_endpoint(self, job_id: str) -> bool:
        """
        Clean up a specific endpoint.

        Args:
            job_id: Job identifier.

        Returns:
            True if cleanup was successful.
        """
        endpoint = self.registry.get_by_job_id(job_id)
        if not endpoint:
            return True  # Already gone

        try:
            # Stop backend job
            await self.backend.cleanup(job_id)
        except Exception as e:
            logger.error(f"Backend cleanup failed for {job_id}: {e}")
            # Continue with registry cleanup anyway

        # Remove from registry
        self.registry.remove(job_id)

        # Notify callbacks
        for callback in self._cleanup_callbacks:
            try:
                callback(job_id)
            except Exception as e:
                logger.error(f"Cleanup callback error: {e}")

        return True


# Global singleton
_janitor: Janitor | None = None


def get_janitor() -> Janitor:
    """Get the global janitor singleton."""
    global _janitor
    if _janitor is None:
        _janitor = Janitor()
    return _janitor


def start_janitor():
    """Start the global janitor."""
    janitor = get_janitor()
    janitor.start()


def stop_janitor():
    """Stop the global janitor."""
    janitor = get_janitor()
    janitor.stop()
