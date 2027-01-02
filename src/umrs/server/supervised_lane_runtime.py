"""Scheduler-free runtime view for supervised venue lanes (D-47.1).

The command backend owns the job store and its database pool.  The supervisor
owns the lane processes.  This adapter only exposes those existing objects
through the runtime contract consumed by the HTTP sidecar; construction and
lifecycle remain with the future multi-venue launcher.
"""

from __future__ import annotations

import asyncio
from typing import Any

from umrs.jobs.models import JobType
from umrs.jobs.service import JobService
from umrs.jobs.store import JobNotFoundError, JobStore
from umrs.server.job_tracking_handler import DurableJobCommandBackend
from umrs.server.venue_lane_supervisor import VenueLaneSupervisor


class SupervisedLaneRuntime:
    """Expose supervised lanes and one existing store without starting either."""

    def __init__(
        self,
        command_backend: DurableJobCommandBackend,
        supervisor: VenueLaneSupervisor,
    ) -> None:
        self._command_backend = command_backend
        self._supervisor = supervisor
        self._job_service = JobService(
            db_pool=command_backend.store_pool,
            job_store=command_backend.job_store,
        )

    @property
    def command_backend(self) -> DurableJobCommandBackend:
        return self._command_backend

    @property
    def job_store(self) -> JobStore:
        """Return the command backend's store, never a second store."""
        return self._command_backend.job_store

    @property
    def store_pool(self) -> Any:
        """Return the pool already associated with the command backend's store."""
        return self._command_backend.store_pool

    def thread_status(self) -> dict[str, Any]:
        """Translate a fresh supervisor health snapshot to the sidecar shape."""
        lanes = self._supervisor.health()
        healthy = bool(lanes) and all(lane.healthy for lane in lanes.values())
        if not lanes:
            error = "no supervised venue lanes are running"
        elif healthy:
            error = None
        else:
            error = "one or more supervised venue lanes are unhealthy"
        return {
            "thread_alive": healthy,
            "loop_alive": healthy,
            "heartbeat_age": 0.0 if healthy else -1.0,
            "error": error,
            "lanes": {
                venue: {
                    "state": lane.state,
                    "alive": lane.alive,
                    "exit_code": lane.exit_code,
                    "error": lane.error,
                }
                for venue, lane in lanes.items()
            },
        }

    def job_status(self, job_id: str) -> str | None:
        """Read a stored status, returning None when the id is unknown."""
        try:
            return self.job_store.get_job(job_id).status.value
        except JobNotFoundError:
            return None

    async def submit_job_sync(
        self,
        *,
        job_type: JobType,
        project_id: str,
        spec: dict,
        user_id: str = "",
    ) -> str:
        """Submit through the shared store without blocking the event loop."""
        return await asyncio.to_thread(
            self._job_service.submit_job,
            job_type=job_type,
            project_id=project_id,
            user_id=user_id,
            spec=spec,
            enqueue=True,
        )
