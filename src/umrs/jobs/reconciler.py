"""
Reconciler - Boot-time crash recovery (U-713, U-721-U-723).

On UMRS startup:
1. Generate new umrs_instance_id
2. Find all attempts with status IN ('CREATED', 'SUBMITTED', 'RUNNING')
   where umrs_instance_id != current (stale from previous instance), and the
   LOST attempt a RUNNING job still has: an earlier boot broke off between
   steps 3 and 4
3. Mark them LOST
4. Requeue parent jobs (if retries remain and policy allows)

Two passes may find the same attempt. Step 4 moves a job only while it still
runs on that LOST attempt, so one pass moves it, once, and a job that has
started a newer attempt is left alone.

NO backend cleanup (scancel/delete) - rely on attempt-scoped isolation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from umrs.metrics import METRICS

from .fan_out import lock_family
from .models import AttemptStatus, Job, JobStatus, JobType
from .store import JobStore, JobStoreError, claim_venue_scope
from .tries import NEVER_BEGAN, NOT_COUNTED, never_began, tries_of

logger = logging.getLogger(__name__)

#: Whether attempt ``a`` is the one job ``j`` runs on. A RUNNING row without an
#: active attempt runs on its newest one; a fan-out parent has none.
_RUNS_ON = """
    (j.active_attempt_id = a.attempt_id
     OR (j.active_attempt_id IS NULL AND j.fan_out_child_job_ids IS NULL
         AND NOT EXISTS (SELECT 1 FROM job_attempts n
                         WHERE n.job_id = j.job_id
                           AND n.attempt_no > a.attempt_no)))
"""

#: The guard of both moves: RUNNING on this attempt, and the attempt LOST.
#: Parameters: :func:`_lost_on`.
_LOST_ON = f"""
    j.job_id = %s AND j.status = %s
    AND a.job_id = j.job_id AND a.attempt_id = %s AND a.status = %s
    AND {_RUNS_ON}
"""


def _lost_on(job_id: str, attempt_id: str) -> tuple[str, str, str, str]:
    """The parameters of :data:`_LOST_ON`."""
    return job_id, JobStatus.RUNNING.value, attempt_id, AttemptStatus.LOST.value


class ReconcileResult:
    """Result of reconciliation process."""

    def __init__(self):
        self.lost_attempts: list[str] = []
        self.requeued_jobs: list[str] = []
        self.failed_jobs: list[str] = []  # No more retries
        self.model_download_recoveries: list[str] = []
        self.errors: list[tuple[str, str]] = []  # (id, error_message)

    @property
    def total_processed(self) -> int:
        return len(self.lost_attempts)

    def __str__(self) -> str:
        return (
            f"ReconcileResult(lost={len(self.lost_attempts)}, "
            f"requeued={len(self.requeued_jobs)}, "
            f"failed={len(self.failed_jobs)}, "
            f"model_download_recoveries={len(self.model_download_recoveries)}, "
            f"errors={len(self.errors)})"
        )


class Reconciler:
    """
    Boot-time crash recovery.

    Marks in-flight attempts as LOST and requeues their parent jobs
    if retries remain. Does NOT perform any backend cleanup.
    """

    def __init__(self, job_store: JobStore):
        """
        Initialize Reconciler.

        Args:
            job_store: JobStore instance (provides umrs_instance_id)
        """
        self.job_store = job_store
        self.umrs_instance_id = job_store.umrs_instance_id

    def reconcile_on_boot(self) -> ReconcileResult:
        """
        Perform boot-time reconciliation.

        This should be called once at UMRS startup, before the scheduler
        starts processing new jobs.

        Returns:
            ReconcileResult with details of what was processed
        """
        import time as _time

        _start = _time.monotonic()
        result = ReconcileResult()

        logger.info(f"Starting boot reconciliation (instance={self.umrs_instance_id})")

        # A disabled frontend venue needs its real sandbox teardown before
        # core recovery may touch ANY durable row (including unrelated jobs).
        self._require_extension_drains()

        # Find stale attempts (from previous UMRS instance or crashed state)
        stale_attempts = self._find_stale_attempts()

        if not stale_attempts:
            logger.info("No stale attempts found - clean startup")
            METRICS.reconciler_run("ok")
            dur = _time.monotonic() - _start
            METRICS.reconciler_duration(dur, "ok")
            METRICS.reconciler_latency(dur, "ok")
            METRICS.set_reconciler_queue_depth(0)
            return result

        logger.warning(f"Found {len(stale_attempts)} stale attempts to reconcile")
        METRICS.reconciler_backlog(len(stale_attempts))
        METRICS.set_reconciler_queue_depth(len(stale_attempts))

        # Process each stale attempt
        for attempt_id, job_id, attempt_no, old_instance_id in stale_attempts:
            try:
                self._process_stale_attempt(
                    attempt_id, job_id, attempt_no, old_instance_id, result
                )
            except (JobStoreError, OSError, RuntimeError) as e:
                logger.error(f"Error reconciling attempt {attempt_id}: {e}")
                result.errors.append((attempt_id, str(e)))

        logger.info(f"Boot reconciliation complete: {result}")
        outcome = "error" if result.errors else "ok"
        METRICS.reconciler_run(outcome)
        dur = _time.monotonic() - _start
        METRICS.reconciler_duration(dur, outcome)
        METRICS.reconciler_latency(dur, outcome)
        return result

    def _find_stale_attempts(self) -> list[tuple[str, str, int, str | None]]:
        """
        Find attempts that are stale (from previous UMRS instance).

        Returns list of (attempt_id, job_id, attempt_no, umrs_instance_id)
        """
        conn = self.job_store.db_pool.getconn()
        try:
            with conn.cursor() as cur:
                # Find all in-flight attempts that either:
                # - Have a different umrs_instance_id (from previous instance)
                # - Have NULL umrs_instance_id (legacy or failed to set)
                # CREATED counts too: an attempt whose submission died with its
                # process or the database stayed CREATED, and its job RUNNING,
                # for good (2026-10-09). Safe because a process runs one durable
                # runtime (durable_job_runtime._start_lock): nothing live waits
                # in CREATED under another instance id at boot.
                # LOST counts while its job still runs on it: marking it and
                # requeueing the job are two transactions, and a boot that
                # ended between them left the job RUNNING, with its chunk
                # slot (jobs.batch_slots) taken, for good.
                # Venue-scoped like claim_next_jobs: the fronts share umrs_db,
                # and another front's live attempts carry another instance id
                # too (ops-watch #587/#588, 2026-10-27).
                venue_scope = claim_venue_scope(
                    getattr(self.job_store, "site_name", ""), "j.venue"
                )
                cur.execute(
                    f"""
                    SELECT
                        a.attempt_id,
                        a.job_id,
                        a.attempt_no,
                        a.umrs_instance_id
                    FROM job_attempts a
                    JOIN jobs j ON j.job_id = a.job_id
                    WHERE (a.status IN (%s, %s, %s)
                           OR (a.status = %s AND j.status = %s
                               AND {_RUNS_ON}))
                      AND {venue_scope}
                      AND (a.umrs_instance_id IS NULL OR a.umrs_instance_id != %s)
                    ORDER BY a.created_at ASC
                """,
                    (
                        AttemptStatus.CREATED.value,
                        AttemptStatus.SUBMITTED.value,
                        AttemptStatus.RUNNING.value,
                        AttemptStatus.LOST.value,
                        JobStatus.RUNNING.value,
                        getattr(self.job_store, "site_name", ""),
                        self.umrs_instance_id,
                    ),
                )

                return cur.fetchall()
        finally:
            self.job_store.db_pool.putconn(conn)

    def _require_extension_drains(self) -> None:
        """Refuse unavailable-lane boot before the first recovery mutation."""
        from umrs.jobs.extension_job_types import constructed_job_type_lane

        from .lanes import ExtensionDrainRequired

        live = list(self.job_store.live_extension_jobs(JobType.FRONTEND_SESSION))
        session_ids = list(self.job_store.live_venue_session_ids())
        if not live and not session_ids:
            return
        lane = constructed_job_type_lane(
            JobType.FRONTEND_SESSION.value,
            self.job_store.db_pool,
        )
        if lane is None:
            raise ExtensionDrainRequired(
                [job.job_id for job in live], session_ids=session_ids
            )

    def _may_reconcile_job(self, job: Job) -> bool:
        """Protect an extension attempt whose own backend is unavailable."""
        from umrs.jobs.extension_job_types import constructed_job_type_lane

        from .lanes import ExtensionDrainRequired, is_extension_job_type

        if not is_extension_job_type(job.job_type):
            return True
        lane = constructed_job_type_lane(job.job_type.value, self.job_store.db_pool)
        if lane is not None:
            return True
        if job.job_type == JobType.FRONTEND_SESSION:
            session_id = str((job.spec or {}).get("session_id") or "")
            raise ExtensionDrainRequired(
                [job.job_id], session_ids=[session_id] if session_id else []
            )
        self._log_skipped_extension_once(job)
        return False

    def _log_skipped_extension_once(self, job: Job) -> None:
        skipped = getattr(self, "_unreconciled_extension_types", set())
        if job.job_type in skipped:
            return
        skipped.add(job.job_type)
        self._unreconciled_extension_types = skipped
        logger.warning(
            "Leaving job %s untouched: extension_not_enabled before drain",
            job.job_id,
        )

    def _process_stale_attempt(
        self,
        attempt_id: str,
        job_id: str,
        attempt_no: int,
        old_instance_id: str | None,
        result: ReconcileResult,
    ) -> None:
        """
        Process a single stale attempt.

        1. Mark attempt as LOST
        2. Check if job can be retried (an attempt whose work never began
           does not count as a try: ``jobs.tries``)
        3. Requeue job if allowed
        """
        logger.info(
            f"Processing stale attempt {attempt_id} "
            f"(job={job_id}, no={attempt_no}, old_instance={old_instance_id})"
        )

        # Per-attempt guard as well as the whole-boot guard above: a directly
        # presented stale extension row is never generically LOST/requeued.
        job = self.job_store.get_job(job_id)
        if not self._may_reconcile_job(job):
            return

        tries = self._tries_after_loss(job, attempt_id)

        # Mark attempt as LOST
        ignore_reason = f"umrs_restart_no_cleanup (prev={old_instance_id})"
        if self.job_store.mark_attempt_lost(attempt_id, ignore_reason):
            self._record_lost(job, attempt_id, result)
        # Else it had ended: a finished attempt moved its job itself, and one
        # another pass marked may have lost that pass. The guard of the move
        # tells them apart, so go on.

        # Only process if job is still in RUNNING status
        # (could have been cancelled or completed by other means)
        if job.status != JobStatus.RUNNING:
            logger.debug(f"Job {job_id} not in RUNNING state, skipping requeue")
            return

        # Check if we should retry
        if job.can_retry(tries):
            self._requeue_lost_job(job_id, attempt_id, attempt_no, result)
        else:
            self._fail_lost_job(job_id, attempt_id, attempt_no, result)

    def _record_lost(self, job: Job, attempt_id: str, result: ReconcileResult) -> None:
        """Count an attempt this pass marked LOST."""
        result.lost_attempts.append(attempt_id)
        METRICS.job_lost("reconciler")
        METRICS.reconciler_items("lost")
        if job.job_type == JobType.MODEL_DOWNLOAD:
            self._record_model_download_recovery(job, attempt_id, result)

    def _tries_after_loss(self, job: Job, attempt_id: str) -> int:
        """The tries *job* has used once this attempt is lost. Marks the
        attempt when it does not count, while it is still found stale."""
        attempts = self.job_store.get_attempts_for_job(job.job_id)
        lost = next((a for a in attempts if a.attempt_id == attempt_id), None)
        if lost is None or not never_began(job, lost, attempts):
            return tries_of(attempts)
        self.job_store.update_attempt_metrics(attempt_id, {NOT_COUNTED: NEVER_BEGAN})
        return tries_of(a for a in attempts if a is not lost)

    def _requeue_lost_job(
        self, job_id: str, attempt_id: str, attempt_no: int, result: ReconcileResult
    ) -> None:
        """Retries left: RUNNING → QUEUED, guarded like :meth:`_fail_lost_job`.

        A cancel (or completion) that committed after this job was read wins:
        the job is not requeued, so a cancelled job never runs again.
        """
        # Calculate backoff delay
        next_run = datetime.now(timezone.utc)  # Run immediately on crash recovery

        # Requeue the job
        if not self._requeue_job(job_id, attempt_id, next_run):
            logger.info(f"Job {job_id} left attempt {attempt_id}; not requeued")
            return
        result.requeued_jobs.append(job_id)
        METRICS.retry_attempt("reconciler")
        METRICS.reconciler_items("requeued")
        logger.info(f"Requeued job {job_id} (attempt {attempt_no} was lost)")

    def _fail_lost_job(
        self, job_id: str, attempt_id: str, attempt_no: int, result: ReconcileResult
    ) -> None:
        """No more retries: RUNNING → FAILED, then the ``lost`` event.

        The transition is guarded: a cancel (or completion) that committed
        after this job was read wins, and then nothing is overwritten and no
        ``lost`` event fires (ADR-105 D-5 review U3).
        """
        reason = f"exhausted retries after crash (last attempt: {attempt_no})"
        if not self._fail_job(job_id, attempt_id):
            logger.info(f"Job {job_id} left attempt {attempt_id}; not failed")
            return
        # ADR-105 D-5: the lost attempt ended the job — tell the listeners.
        self.job_store.fire_job_terminal(job_id, "lost", attempt_id, reason)
        result.failed_jobs.append(job_id)
        METRICS.job_failed("reconciler")
        METRICS.reconciler_items("failed_exhausted")
        logger.warning(f"Job {job_id} failed - no more retries after crash")

    def _record_model_download_recovery(
        self,
        job: Job,
        attempt_id: str,
        result: ReconcileResult,
    ) -> None:
        """Record explicit restart policy for partial model downloads."""
        source = job.spec.get("source", "huggingface").lower()
        recovery_mode = (
            "resume_on_retry" if source == "huggingface" else "retry_in_place"
        )
        result.model_download_recoveries.append(f"{attempt_id}:{recovery_mode}")
        logger.info(
            "Model download attempt %s lost; recovery=%s source=%s target=%s",
            attempt_id,
            recovery_mode,
            source,
            job.spec.get("target_path", "<missing>"),
        )

    def _requeue_job(self, job_id: str, attempt_id: str, next_run: datetime) -> bool:
        """
        Requeue a job whose attempt was lost.

        Transitions: RUNNING → QUEUED, guarded: True only when the row was
        still RUNNING on that attempt (a concurrent cancel is never
        resurrected, a newer attempt never doubled).
        """
        conn = self.job_store.db_pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    UPDATE jobs AS j SET
                        status = %s,
                        active_attempt_id = NULL,
                        next_run_at = %s,
                        last_state_change_at = NOW()
                    FROM job_attempts a
                    WHERE {_LOST_ON}
                    RETURNING j.job_id
                """,
                    (JobStatus.QUEUED.value, next_run, *_lost_on(job_id, attempt_id)),
                )
                updated = cur.fetchone() is not None
                conn.commit()
                return updated
        except Exception:
            conn.rollback()
            raise
        finally:
            self.job_store.db_pool.putconn(conn)

    def _fail_job(self, job_id: str, attempt_id: str) -> bool:
        """
        Mark a job whose attempt was lost as failed (no more retries).

        Transitions: RUNNING → FAILED, guarded: True only when the row was
        still RUNNING on that attempt (a concurrent cancel/complete is never
        overwritten, a newer attempt never ended).
        Its fan-out parent is settled in the same transaction.
        """
        blocked: list[Job] = []
        conn = self.job_store.db_pool.getconn()
        try:
            lock_family(conn, job_id)
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    UPDATE jobs AS j SET
                        status = %s,
                        active_attempt_id = NULL,
                        last_state_change_at = NOW()
                    FROM job_attempts a
                    WHERE {_LOST_ON}
                    RETURNING j.job_id
                """,
                    (JobStatus.FAILED.value, *_lost_on(job_id, attempt_id)),
                )
                updated = cur.fetchone() is not None
            if updated:
                blocked = self.job_store._reconcile_fan_out_parent(conn, job_id)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            self.job_store.db_pool.putconn(conn)
        self.job_store.announce_cancelled(blocked)
        return updated


def reconcile_on_startup(job_store: JobStore) -> ReconcileResult:
    """
    Convenience function for boot-time reconciliation.

    Call this once at UMRS startup before starting the scheduler.

    Example:
        job_store = JobStore(db_pool)
        result = reconcile_on_startup(job_store)
        logger.info(f"Reconciled: {result}")
        # Now safe to start scheduler
    """
    reconciler = Reconciler(job_store)
    return reconciler.reconcile_on_boot()
