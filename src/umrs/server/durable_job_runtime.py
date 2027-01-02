"""Process-owned durable jobs runtime for the synchronous UMRS server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeoutError

from umrs.config.venues import venue_map
from umrs.jobs.models import JobType
from umrs.jobs.store import JobStore
from umrs.metrics import METRICS
from umrs.orchestrator.durable import DurableOrchestrationService
from umrs.orchestrator.site_config import this_site_name
from umrs.server.job_tracking_handler import (
    DurableJobCommandBackend,
    build_durable_job_db_pool_from_env,
)

logger = logging.getLogger(__name__)

_BRIDGE_NAME = "gen1_gen2_runtime"

# Module-level reference for sidecar access (Task 2-delta)
_global_runtime: DurableJobRuntime | None = None
# One runtime per process: server_umrs.py and the HTTP sidecar's lifespan both
# start it, and each call used to build a second runtime — two schedulers on
# one database, and a boot reconciliation that took the other's live attempts
# for stale ones (STATE JOBS-20261009-001).
_start_lock = threading.Lock()


def _set_runtime(runtime: DurableJobRuntime | None) -> None:
    """Store or clear the module-level runtime reference."""
    global _global_runtime
    _global_runtime = runtime


def _clear_runtime_if(runtime: DurableJobRuntime) -> None:
    """Unregister *runtime* if it is the process runtime (never another).

    A shut-down runtime stayed registered: ``get_runtime()`` kept returning
    it, so a loop start in the same process was job-hosted on a runtime
    whose scheduler had stopped (2026-11-24, UMRS-org main run 45280814153).
    """
    global _global_runtime
    if _global_runtime is runtime:
        _global_runtime = None


def get_runtime() -> DurableJobRuntime | None:
    """Return the running DurableJobRuntime instance, or None."""
    return _global_runtime


def get_runtime_job_store():
    """The running runtime's job store (the one its scheduler dispatches
    from), or None when this process runs no durable runtime."""
    runtime = _global_runtime
    return runtime.job_store if runtime is not None else None


class DurableJobRuntimeError(RuntimeError):
    """Raised when the process-owned durable jobs runtime cannot start or stop."""


class DurableJobRuntime:
    """Own a DurableOrchestrationService on a dedicated asyncio loop thread."""

    def __init__(
        self,
        db_pool,
        service: DurableOrchestrationService | None = None,
        job_store: JobStore | None = None,
        venue_names: list[str] | None = None,
    ):
        self._db_pool = db_pool
        self._service = service or DurableOrchestrationService(
            db_pool=db_pool,
            job_store=job_store,
            venue_names=(
                list(venue_map(this_site_name()))
                if venue_names is None
                else venue_names
            ),
        )
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._command_backend: DurableJobCommandBackend | None = None
        self._startup_complete = threading.Event()
        self._startup_error: BaseException | None = None
        self._lock = threading.Lock()
        self._started = False
        self._shutdown_called = False
        # Task 2-delta: liveness heartbeat (updated by background task)
        self._heartbeat_ts: float = 0.0
        self._heartbeat_interval: float = 10.0  # seconds
        self._heartbeat_task: asyncio.Task | None = None

    @property
    def command_backend(self) -> DurableJobCommandBackend:
        if self._command_backend is None:
            raise RuntimeError("DurableJobRuntime not started")
        return self._command_backend

    @property
    def job_store(self):
        """The job store the runtime's scheduler dispatches from."""
        return self._service.job_service.job_store

    def job_status(self, job_id: str) -> str | None:
        """The durable job's status value, None when there is no such job
        (the step lane's boot reaper: ``step_reaper.orphaned_runs``)."""
        from umrs.jobs.store import JobNotFoundError

        try:
            job = self.job_store.get_job(job_id)
        except JobNotFoundError:
            return None
        return job.status.value

    async def submit_job_sync(
        self,
        *,
        job_type: JobType,
        project_id: str,
        spec: dict,
        user_id: str = "",
    ) -> str:
        """Submit a durable job from async HTTP handlers (compatibility shim).

        The knowledge ingest/export routes call this exact signature. The
        orchestration service is synchronous, so the submission runs in the
        default executor to keep the event loop unblocked.
        """
        return await asyncio.to_thread(
            self._service.submit_job,
            job_type=job_type,
            project_id=project_id,
            user_id=user_id,
            spec=spec,
        )

    def start(self, timeout: float = 30.0) -> DurableJobCommandBackend:
        with self._lock:
            if self._started:
                return self.command_backend

            self._startup_complete.clear()
            self._startup_error = None
            self._thread = threading.Thread(
                target=self._run_loop,
                name="umrs-durable-jobs",
                daemon=True,
            )
            self._thread.start()

        if not self._startup_complete.wait(timeout):
            self.shutdown()
            raise DurableJobRuntimeError(
                f"Timed out starting durable job runtime after {timeout:.1f}s"
            )

        if self._startup_error is not None:
            if self._thread is not None:
                self._thread.join(timeout=5.0)
            self._close_pool()
            raise DurableJobRuntimeError(
                "Failed to start durable job runtime"
            ) from self._startup_error

        self._started = True
        METRICS.bridge_event(_BRIDGE_NAME, "start")
        return self.command_backend

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._lock:
            if self._shutdown_called:
                logger.debug("DurableJobRuntime.shutdown() already called; skipping")
                return
            self._shutdown_called = True
            _clear_runtime_if(self)
            thread = self._thread
            loop = self._loop
            startup_error = self._startup_error
            started = self._started
            self._started = False

        try:
            if started and loop is not None and startup_error is None:
                future = asyncio.run_coroutine_threadsafe(
                    self._service.shutdown(timeout),
                    loop,
                )
                future.result(timeout + 5.0)
        except FutureTimeoutError as exc:
            METRICS.bridge_event(_BRIDGE_NAME, "shutdown_timeout")
            raise DurableJobRuntimeError(
                "Timed out shutting down durable job runtime"
            ) from exc
        finally:
            METRICS.bridge_event(_BRIDGE_NAME, "stop")
            if loop is not None:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout + 5.0)
            self._thread = None
            self._command_backend = None
            self._close_pool()

    async def _startup(self) -> None:
        await self._service.startup()
        self._command_backend = DurableJobCommandBackend(
            self._service.job_service.job_store,
        )
        # Task 2-delta: start liveness heartbeat
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def _heartbeat_loop(self) -> None:
        """Update heartbeat timestamp at a fixed interval."""
        while True:
            self._heartbeat_ts = time.monotonic()
            await asyncio.sleep(self._heartbeat_interval)

    def thread_status(self) -> dict:
        """Return liveness status for sidecar probes.

        Returns dict with thread_alive, loop_alive, heartbeat_age, error.
        """
        thread_alive = self._thread is not None and self._thread.is_alive()
        loop_alive = self._loop is not None and self._loop.is_running()
        heartbeat_age = (
            round(time.monotonic() - self._heartbeat_ts, 2)
            if self._heartbeat_ts > 0
            else -1.0
        )
        return {
            "thread_alive": thread_alive,
            "loop_alive": loop_alive,
            "heartbeat_age": heartbeat_age,
            "error": str(self._startup_error) if self._startup_error else None,
        }

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)

        try:
            try:
                loop.run_until_complete(self._startup())
            except (asyncio.CancelledError, KeyboardInterrupt, SystemExit) as exc:
                self._startup_error = exc
                self._startup_complete.set()
                return
            except Exception as exc:  # noqa: BLE001 — always wake start()
                self._startup_error = exc
                self._startup_complete.set()
                return

            self._startup_complete.set()
            loop.run_forever()
        finally:
            pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True),
                )
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            self._loop = None

    def _close_pool(self) -> None:
        if self._db_pool is None:
            return
        try:
            self._db_pool.closeall()
        except Exception:
            logger.exception("Failed to close durable jobs database pool")
        finally:
            self._db_pool = None


def start_durable_job_runtime_from_env(
    timeout: float = 30.0,
    venue_names: list[str] | None = None,
) -> DurableJobRuntime | None:
    """Bootstrap the process-owned durable jobs runtime.

    The runtime hosts the durable-job dispatch scheduler for ALL job types
    (workflow_run, data_ingestion, knowledge_*, endpoint provision, model
    download) — not just LLM endpoint management. The backend factory
    registers process-local backends regardless of the detected execution
    target, so backend detection is ADvisory-only here: an UNKNOWN result
    must NOT disable the runtime (umrs-front containers detect no local
    Slurm/K8s/Docker yet still must dispatch workflow_run jobs).
    Set ``UMRS_DISABLE_DURABLE_RUNTIME=1`` to explicitly opt out.
    """
    if os.environ.get("UMRS_DISABLE_DURABLE_RUNTIME", "").lower() in (
        "1",
        "true",
        "yes",
    ):
        logger.info("Durable job runtime disabled via UMRS_DISABLE_DURABLE_RUNTIME")
        return None

    with _start_lock:
        running = _global_runtime
        if running is not None and not getattr(running, "_shutdown_called", False):
            logger.info(
                "Durable job runtime already running in this process; reusing it"
            )
            return running
        if venue_names is None:
            return _start_new_runtime(timeout)
        return _start_new_runtime(timeout, venue_names=venue_names)


def _lane_stop_event() -> threading.Event:
    """Make the supervisor's termination signals release the lane wait."""
    stop_event = threading.Event()

    def request_stop(_signum, _frame) -> None:
        stop_event.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)
    return stop_event


def run_venue_lane_from_env(
    *,
    runtime_factory: Callable[..., DurableJobRuntime | None] | None = None,
    stop_event: threading.Event | None = None,
) -> None:
    """Run the one venue injected by ``VenueLaneSupervisor`` until stopped."""
    venue = os.environ["UMRS_VENUE"]
    stop = stop_event if stop_event is not None else _lane_stop_event()
    factory = (
        runtime_factory
        if runtime_factory is not None
        else start_durable_job_runtime_from_env
    )
    runtime = factory(venue_names=[venue])
    if runtime is None:
        return
    try:
        runtime.start()
        stop.wait()
    finally:
        runtime.shutdown()


def _upgrade_direct_loop_store() -> None:
    """Give a direct server the sidecar's durable sync-loop upgrade.

    A combined boot must not replace the sidecar's live store. Without a DSN,
    direct startup keeps the same best-effort in-memory behavior as the sidecar.
    """
    try:
        from umrs.api._asyncpg_pool import _resolve_knowledge_dsn

        dsn_sync, _ = _resolve_knowledge_dsn()
        if dsn_sync:
            from umrs.api.loop import configure_loop_store_sync, get_loop_store

            if get_loop_store().is_memory:
                configure_loop_store_sync(dsn_sync)
    except Exception:
        logger.warning("loop store upgrade failed for direct server", exc_info=True)


def _ensure_direct_job_store(db_pool) -> JobStore:
    """Bind the API facade to one pool store, preserving an HTTP identity."""
    from umrs.api.jobs import get_optional_job_store, set_job_store

    existing = get_optional_job_store()
    if existing is not None:
        return existing
    store = JobStore(db_pool)
    set_job_store(store)
    return store


def _initialize_direct_stores(db_pool) -> JobStore:
    """Finish shared storage setup before extension hosts and reconciliation."""
    _upgrade_direct_loop_store()
    return _ensure_direct_job_store(db_pool)


def _start_new_runtime(
    timeout: float, *, venue_names: list[str] | None = None
) -> DurableJobRuntime | None:
    from umrs.extensions import get_extension_context
    from umrs.orchestrator.detection import detect_backend

    # Registration/import errors name the enabled extension and escape this
    # best-effort runtime initializer; they must not become a warning-and-skip.
    extension_context = get_extension_context()
    detection = detect_backend()
    logger.info("Orchestrator backend detection: %s", detection.backend)

    try:
        db_pool = build_durable_job_db_pool_from_env()
        from umrs.api.catalog_store import init_catalog_meta_store

        init_catalog_meta_store(db_pool)
        from umrs.data_catalog.provenance import set_provenance_pool

        # ADR-115 D-2 (MB-S2a): step outputs this runtime collects get
        # provenance rows through the runtime's own pool.
        set_provenance_pool(db_pool)
        # Direct servers have no HTTP-sidecar initializer. The API and every
        # plan-host closure share this store before reconciliation can re-host
        # a persisted plan; this adds no scheduler or second state location.
        job_store = _initialize_direct_stores(db_pool)
        from umrs.extensions.seams import run_extension_startups

        run_extension_startups(extension_context, db_pool)
        runtime_kwargs = {"db_pool": db_pool, "job_store": job_store}
        if venue_names is not None:
            runtime_kwargs["venue_names"] = venue_names
        runtime = DurableJobRuntime(**runtime_kwargs)
        runtime.start(timeout=timeout)
        _set_runtime(runtime)
        logger.info("Durable job runtime started")
        return runtime
    except ModuleNotFoundError as e:
        logger.warning(
            "Durable job runtime disabled — optional dependency not installed: %s", e
        )
        _set_runtime(None)
        return None
    except Exception:
        logger.exception("Failed to start durable job runtime")
        METRICS.bridge_event(_BRIDGE_NAME, "start_failure")
        _set_runtime(None)
        return None
