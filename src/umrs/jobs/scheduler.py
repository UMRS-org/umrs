"""
Scheduler - Job scheduling loop (U-712).

Pulls QUEUED jobs ready to run, acquires advisory lock, creates attempt,
and submits to the appropriate backend (Slurm/K8s/Compose).

The scheduler runs as an async background task.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Protocol

from umrs.metrics import METRICS

from .lanes import ExtensionJobUnavailableError
from .models import Job, JobAttempt, JobType
from .store import (
    BatchSlotsFullError,
    InvalidTransitionError,
    JobStore,
    JobStoreError,
)

logger = logging.getLogger(__name__)


def _persist_backend_metrics(job_store: Any, attempt_id: str, attempt: Any) -> None:
    """Save what a synchronous backend wrote into ``attempt.metrics``.

    The knowledge backends write their result (counts, per-item failure
    reasons, degraded notes) there; it never left memory, so `r4 job
    describe` could only say "all 1 artifact(s) failed" (2026-10-09).

    Best effort (ADR-112 wave A review, 2026-11-08): it runs after the
    backend accepted the job, and every hpc_script, endpoint and cluster-loop
    submit now records its identity here. A store error must neither fail an
    attempt the cluster already runs (a retry would submit it twice) nor
    leave it unmarked, so it is logged and dropped.
    """
    metrics = getattr(attempt, "metrics", None)
    if not metrics:
        return
    try:
        job_store.update_attempt_metrics(attempt_id, metrics)
    except Exception:
        logger.warning(
            "attempt %s: backend metrics not persisted", attempt_id, exc_info=True
        )


def _record_scheduling_delay(job: Job) -> None:
    """Record ready-to-schedule delay when the row has a next-run timestamp."""
    if not hasattr(job, "next_run_at") or not job.next_run_at:
        return
    next_run = job.next_run_at
    if next_run.tzinfo is None:
        next_run = next_run.replace(tzinfo=timezone.utc)
    delay = (datetime.now(timezone.utc) - next_run).total_seconds()
    if delay >= 0:
        METRICS.scheduler_delay(delay)


class OrchestratorBackend(Protocol):
    """Protocol for orchestrator backends."""

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        """
        Submit a job to the backend.

        Returns backend_ref (Slurm job ID, K8s Job name, etc.)
        """
        ...

    @property
    def backend_name(self) -> str:
        """Name of this backend (slurm, kubernetes, compose)."""
        ...


class Scheduler:
    """
    Job scheduler loop.

    Polls for QUEUED jobs and submits them to the appropriate backend.
    Uses advisory locks to prevent concurrent scheduling of the same job.
    """

    def __init__(
        self,
        job_store: JobStore,
        backend_factory: Callable[[JobType], OrchestratorBackend],
        poll_interval: float = 1.0,
        batch_size: int = 10,
    ):
        """
        Initialize Scheduler.

        Args:
            job_store: JobStore for state management
            backend_factory: Factory function to get backend for job type
            poll_interval: Seconds between poll cycles
            batch_size: Max jobs to claim per cycle
        """
        self.job_store = job_store
        self.backend_factory = backend_factory
        self.poll_interval = poll_interval
        self.batch_size = batch_size

        self._running = False
        self._task: asyncio.Task | None = None
        self._stats = {
            "cycles": 0,
            "jobs_scheduled": 0,
            "jobs_failed": 0,
            "last_cycle_at": None,
        }

    async def start(self) -> None:
        """Start the scheduler loop."""
        if self._running:
            logger.warning("Scheduler already running")
            return

        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Scheduler started")

    async def stop(self, timeout: float = 10.0) -> None:
        """Stop the scheduler loop."""
        if not self._running:
            return

        self._running = False

        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=timeout)
            except asyncio.TimeoutError:
                logger.warning("Scheduler stop timeout, cancelling")
                self._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._task

        logger.info("Scheduler stopped")

    async def _run_loop(self) -> None:
        """Main scheduler loop."""
        logger.info("Scheduler loop starting")

        while self._running:
            try:
                t0 = time.monotonic()
                await self._poll_cycle()
                METRICS.scheduler_cycle_duration(time.monotonic() - t0)
            except Exception:
                logger.exception("Scheduler cycle error")

            await asyncio.sleep(self.poll_interval)

        logger.info("Scheduler loop exited")

    async def _poll_cycle(self) -> None:
        """
        One poll cycle.

        1. Claim ready QUEUED jobs
        2. For each job:
           a. Acquire advisory lock
           b. Create attempt
           c. Submit to backend
           d. Mark attempt submitted
        """
        self._stats["cycles"] += 1
        self._stats["last_cycle_at"] = datetime.now(timezone.utc).isoformat()

        # Claim jobs ready to run
        job_ids = await asyncio.to_thread(
            self.job_store.claim_next_jobs, limit=self.batch_size
        )

        if not job_ids:
            return

        METRICS.scheduler_jobs_claimed(len(job_ids))
        logger.debug(f"Claimed {len(job_ids)} jobs for scheduling")

        # Batch-fetch job details to avoid N+1 queries.
        jobs_by_id = await asyncio.to_thread(self.job_store.get_jobs_batch, job_ids)

        # Process each job (sequential to respect advisory locks)
        for job_id in job_ids:
            job = jobs_by_id.get(job_id)
            if job is None:
                logger.warning(
                    f"Skipping claimed job {job_id}: not found in batch fetch"
                )
                continue
            await self._schedule_job(job_id, job)

    async def _schedule_job(self, job_id: str, job: Job | None = None) -> None:
        """
        Schedule a single job.

        Creates an attempt and submits to backend.
        When ``job`` is provided the N+1 lookup to get_job() is skipped.
        """
        try:
            prepared = await asyncio.to_thread(self._prepare_attempt, job_id, job)
            if prepared is None:
                return
            job, attempt, backend = prepared

            # Submit to backend on the event loop.
            await self._submit_attempt(job_id, job, attempt, backend)

        except BatchSlotsFullError as e:
            # Not a failure: the chunk is claimed again once a slot is free.
            logger.debug("%s", e)
            METRICS.scheduler_cycle("batch_slots_full")
        except JobStoreError as e:
            logger.error(f"JobStore error scheduling {job_id}: {e}")
            self._stats["jobs_failed"] += 1
            METRICS.scheduler_cycle("store_error")
        except Exception:
            logger.exception(f"Unexpected error scheduling {job_id}")
            self._stats["jobs_failed"] += 1
            METRICS.scheduler_cycle("unexpected_error")

    def _prepare_attempt(
        self, job_id: str, job: Job | None
    ) -> tuple[Job, tuple[str, JobAttempt], OrchestratorBackend] | None:
        """Prepare one claimed job without occupying the event-loop thread."""
        # Get job details (avoid N+1 when already provided by caller).
        if job is None:
            job = self.job_store.get_job(job_id)

        # Record scheduling delay (time from ready to actual schedule).
        _record_scheduling_delay(job)

        # Get appropriate backend.
        try:
            backend = self.backend_factory(job.job_type)
        except (JobStoreError, OSError, RuntimeError) as e:
            if isinstance(e, ExtensionJobUnavailableError):
                self._skip_unavailable_job_type(job, e)
                return None
            logger.error(
                f"backend_factory failed for job {job_id} "
                f"(type={job.job_type.value}): {e}"
            )
            self._stats["jobs_failed"] += 1
            METRICS.scheduler_cycle("backend_factory_error")
            return None

        getattr(self, "_unavailable_jobs", set()).discard(job_id)

        # Create attempt (this acquires advisory lock).
        attempt_id = self.job_store.create_attempt(
            job_id=job_id,
            backend=backend.backend_name,
        )

        # Get attempt details.
        attempt = self.job_store.get_attempt(attempt_id)

        logger.info(
            f"Scheduling job {job_id} (type={job.job_type.value}, "
            f"attempt={attempt_id}, backend={backend.backend_name})"
        )

        # Update status detail.
        self.job_store.update_attempt_status_detail(
            attempt_id, "submitting to backend"
        )
        return job, (attempt_id, attempt), backend

    def _skip_unavailable_job_type(
        self, job: Job, unavailable: ExtensionJobUnavailableError
    ) -> None:
        """Wait out the persisted grace, then fail once with one log/no attempt."""
        from .lanes import extension_pending_expired

        terminal = getattr(self, "_terminal_unavailable_jobs", set())
        if job.job_id in terminal:
            return
        if extension_pending_expired(job):
            self._fail_expired_unavailable(job, unavailable, terminal)
            return
        self._log_unavailable_once(job, unavailable, terminal=False)

    def _fail_expired_unavailable(
        self, job: Job, unavailable: Exception, terminal: set[str]
    ) -> None:
        reason = f"extension_not_enabled: {unavailable}"
        if not self.job_store.fail_pending_job(job.job_id, reason=reason):
            return
        terminal.add(job.job_id)
        self._terminal_unavailable_jobs = terminal
        self._stats["jobs_failed"] += 1
        METRICS.scheduler_cycle("extension_not_enabled_terminal")
        self._log_unavailable_once(job, unavailable, terminal=True)

    def _log_unavailable_once(
        self, job: Job, unavailable: Exception, *, terminal: bool
    ) -> None:
        warned = getattr(self, "_unavailable_jobs", set())
        if job.job_id not in warned:
            warned.add(job.job_id)
            self._unavailable_jobs = warned
            outcome = "failed after the pending timeout" if terminal else "waiting"
            logger.warning(
                "Job %s (%s: extension_not_enabled) %s: %s; no attempt created",
                job.job_id,
                job.job_type.value,
                outcome,
                unavailable,
            )
        METRICS.scheduler_cycle("extension_not_enabled")

    async def _submit_attempt(
        self, job_id: str, job: Job, attempt_pair: tuple[str, Any], backend: Any
    ) -> None:
        """Submit one attempt; record the outcome (split out of
        :meth:`_schedule_job` for its complexity budget)."""
        from umrs.hpc_accounts.usage_ledger import LedgerRefused
        from umrs.knowledge.run_graph import RunGraphRefused
        from umrs.orchestrator.hpc_identity import HpcAccessRefused

        attempt_id, attempt = attempt_pair
        try:
            backend_ref = await backend.submit_job(job, attempt)
        except (HpcAccessRefused, LedgerRefused, RunGraphRefused) as e:
            self._fail_refused_attempt(job_id, attempt_id, e)
            return
        except Exception as e:  # noqa: BLE001 — settle every ordinary submit failure
            self._fail_submitted_attempt(job_id, attempt_id, backend, e)
            return
        # Mark submitted
        try:
            self.job_store.mark_attempt_submitted(attempt_id, backend_ref)
        except InvalidTransitionError:  # the job was cancelled meanwhile
            await self._withdraw(attempt_id, backend, backend_ref)
            raise
        _persist_backend_metrics(self.job_store, attempt_id, attempt)

        self._stats["jobs_scheduled"] += 1
        METRICS.job_submitted(backend.backend_name)
        METRICS.jobs_created(backend.backend_name)
        self._consecutive_failures = 0
        METRICS.degradation_level("scheduler", 0)
        logger.info(
            f"Job {job_id} submitted (attempt={attempt_id}, backend_ref={backend_ref})"
        )

    async def _withdraw(self, attempt_id: str, backend: Any, backend_ref: str) -> None:
        """Take back what *backend* accepted for an attempt that has ended,
        when it can; the attempt says how that went."""
        withdraw = getattr(backend, "withdraw_job", None)
        if withdraw is None:
            return
        try:
            await withdraw(backend_ref)
            detail = f"cancelled while it was submitted ({backend_ref})"
        except Exception as e:  # noqa: BLE001 — recorded on the attempt
            detail = f"cancelled while it was submitted; not withdrawn: {e}"
            logger.warning("attempt %s (%s): %s", attempt_id, backend_ref, detail)
        self.job_store.update_attempt_status_detail(attempt_id, detail)

    def _fail_refused_attempt(
        self, job_id: str, attempt_id: str, refused: Exception
    ) -> None:
        """A policy refusal: never counted as backend degradation. The exit
        reason starts with its code; the store treats ``hpcaccess.*`` (ADR-112)
        as terminal and tries a run graph's refusal again after its delay."""
        logger.warning(f"Job {job_id} refused: {refused}")
        self.job_store.mark_attempt_failed(attempt_id, exit_reason=str(refused))
        self._stats["jobs_failed"] += 1
        METRICS.scheduler_cycle("submission_refused")

    def _fail_submitted_attempt(
        self, job_id: str, attempt_id: str, backend: Any, e: Exception
    ) -> None:
        """Backend submission failed: mark the attempt failed (retry in 30 s)
        and count it toward the retry burst / degradation signal."""
        logger.error(f"Backend submission failed for {job_id}: {e}")
        self.job_store.mark_attempt_failed(
            attempt_id,
            exit_reason=f"backend_submission_failed: {e}",
            retry_delay=30,  # Retry in 30 seconds
        )
        self._stats["jobs_failed"] += 1
        self._consecutive_failures = getattr(self, "_consecutive_failures", 0) + 1
        if self._consecutive_failures >= 3:
            METRICS.retry_burst(backend.backend_name)
            METRICS.degradation_level("scheduler", 1)
            self._consecutive_failures = 0
        METRICS.scheduler_cycle("submission_error")

    @property
    def stats(self) -> dict[str, Any]:
        """Get scheduler statistics."""
        return self._stats.copy()

    @property
    def is_running(self) -> bool:
        """Check if scheduler is running."""
        return self._running


class SimpleBackendAdapter:
    """
    Adapter to wrap existing orchestrator backends.

    Bridges the gap between the new job tracking system and
    the existing orchestrator infrastructure.
    """

    def __init__(self, orchestrator, backend_name: str):
        """
        Initialize adapter.

        Args:
            orchestrator: Existing orchestrator backend instance
            backend_name: Name of this backend
        """
        self._orchestrator = orchestrator
        self._backend_name = backend_name
        self._embedding_backend = None

    def register_backend(self, job_type: JobType, backend: Any) -> None:
        """Register a durable executor on this legacy adapter as well."""
        if job_type != JobType.EMBEDDING_BATCH:
            raise ValueError(f"Unsupported adapter backend registration: {job_type}")
        self._embedding_backend = backend

    async def _submit_embedding_batch(self, job: Job, attempt: JobAttempt) -> str:
        if self._embedding_backend is None:
            from .adapters import EmbeddingBatchBackend

            self._embedding_backend = EmbeddingBatchBackend()
        return await self._embedding_backend.submit_job(job, attempt)

    @property
    def backend_name(self) -> str:
        return self._backend_name

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        """
        Submit job to backend.

        Adapts job spec to orchestrator's submit_job interface.
        """
        # Extract relevant spec fields based on job type
        if job.job_type == JobType.ENDPOINT_PROVISION:
            # Endpoint provisioning uses existing orchestrator
            model_path = job.spec.get("model_path", "/models/default")
            project_id = job.project_id

            # The orchestrator returns a JobInfo with job_id
            extra_kwargs = {}
            if job.spec.get("partition_override"):
                extra_kwargs["partition_override"] = job.spec["partition_override"]
            if job.spec.get("nodelist_hint"):
                extra_kwargs["nodelist_hint"] = job.spec["nodelist_hint"]
            if job.spec.get("slurm_reservation"):
                extra_kwargs["slurm_reservation"] = job.spec["slurm_reservation"]
            if job.spec.get("node_count") and int(job.spec["node_count"]) > 1:
                extra_kwargs["node_count"] = int(job.spec["node_count"])
            if job.spec.get("gpu_count"):
                extra_kwargs["gpu_count"] = int(job.spec["gpu_count"])
            extra_kwargs["ttl_seconds"] = job.ttl_seconds

            job_info = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: self._orchestrator.submit_job(
                    model_path=model_path,
                    project_id=project_id,
                    env_vars={
                        **job.spec.get("env_vars", {}),
                        "UMRS_JOB_TTL_SECONDS": str(job.ttl_seconds or 0),
                    },
                    **extra_kwargs,
                ),
            )

            return job_info.job_id

        elif job.job_type == JobType.INDEX_BUILD:
            # Index build - placeholder for future implementation
            raise NotImplementedError("index_build not yet implemented")

        elif job.job_type == JobType.EMBEDDING_BATCH:
            return await self._submit_embedding_batch(job, attempt)

        else:
            raise ValueError(f"Unknown job type: {job.job_type}")
