"""The supervised parent view reuses its backend and fails closed on lane health."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from umrs.jobs.models import JobStatus, JobType
from umrs.jobs.service import JobService, get_job_service
from umrs.jobs.store import JobNotFoundError
from umrs.server import durable_job_runtime, http_sidecar
from umrs.server.job_tracking_handler import DurableJobCommandBackend
from umrs.server.supervised_lane_runtime import SupervisedLaneRuntime
from umrs.server.venue_lane_supervisor import LaneHealth


class _Store:
    """Small JobStore test double with the public operations the service uses."""

    def __init__(self, pool: object) -> None:
        self.db_pool = pool
        self.umrs_instance_id = "supervised-lane-test"
        self.jobs = {
            "stored-job": SimpleNamespace(status=JobStatus.RUNNING),
        }
        self.created: list[dict] = []
        self.enqueued: list[str] = []

    def get_job(self, job_id: str):
        try:
            return self.jobs[job_id]
        except KeyError as exc:
            raise JobNotFoundError(job_id) from exc

    def create_job(self, **kwargs) -> str:
        self.created.append(kwargs)
        job_id = "submitted-job"
        self.jobs[job_id] = SimpleNamespace(status=JobStatus.QUEUED)
        return job_id

    def enqueue_job(self, job_id: str) -> None:
        self.enqueued.append(job_id)


class _Supervisor:
    def __init__(self, lanes: dict[str, LaneHealth]) -> None:
        self.lanes = lanes
        self.health_calls = 0
        self.start_calls = 0

    def start(self):
        self.start_calls += 1
        raise AssertionError("the runtime adapter must not start lanes")

    def health(self) -> dict[str, LaneHealth]:
        self.health_calls += 1
        return self.lanes


class _LifecycleSupervisor(_Supervisor):
    def __init__(
        self,
        lanes: dict[str, LaneHealth],
        events: list[str],
        *,
        start_error: Exception | None = None,
        shutdown_error: Exception | None = None,
    ) -> None:
        super().__init__(lanes)
        self.events = events
        self.shutdown_calls = 0
        self.start_error = start_error
        self.shutdown_error = shutdown_error

    def start(self):
        self.start_calls += 1
        self.events.append("lanes-start")
        if self.start_error is not None:
            raise self.start_error
        return self.lanes

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.events.append("lanes-shutdown")
        if self.shutdown_error is not None:
            raise self.shutdown_error


def _lane(venue: str, *, healthy: bool = True) -> LaneHealth:
    return LaneHealth(
        venue=venue,
        pid=123,
        state="running" if healthy else "exited",
        alive=healthy,
        exit_code=None if healthy else 1,
        error=None if healthy else "child exited",
    )


def _forbidden_start(*_args, **_kwargs):
    raise AssertionError("the supervised parent must not start a scheduler")


def _lifecycle_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    start_error: Exception | None = None,
    shutdown_error: Exception | None = None,
):
    events: list[str] = []
    pool = SimpleNamespace(closeall=lambda: events.append("backend-close"))
    backend = DurableJobCommandBackend(_Store(pool), db_pool=pool)
    supervisor = _LifecycleSupervisor(
        {"venue-a": _lane("venue-a"), "venue-b": _lane("venue-b")},
        events,
        start_error=start_error,
        shutdown_error=shutdown_error,
    )
    runtime = SupervisedLaneRuntime(command_backend=backend, supervisor=supervisor)
    monkeypatch.setattr(durable_job_runtime, "_global_runtime", None)
    monkeypatch.setattr("umrs.jobs.service._job_service_instance", None)
    return runtime, supervisor, events


def test_supervised_runtime_shutdown_cleans_up_lanes_and_registrations(
    monkeypatch,
) -> None:
    runtime, supervisor, events = _lifecycle_runtime(monkeypatch)

    assert runtime.start() == supervisor.lanes
    assert (
        durable_job_runtime.get_runtime() is runtime,
        get_job_service() is runtime.job_service,
        runtime.job_service._started,
        runtime._shutdown_called,
        supervisor.start_calls,
        events,
    ) == (True, True, True, False, 1, ["lanes-start"])

    runtime.shutdown()

    assert events == ["lanes-start", "lanes-shutdown", "backend-close"]
    assert (
        runtime._shutdown_called,
        runtime.job_service._started,
        durable_job_runtime.get_runtime(),
        get_job_service(),
        supervisor.shutdown_calls,
        backend_close_count(events),
    ) == (True, False, None, None, 1, 1)

    runtime.shutdown()
    assert (supervisor.shutdown_calls, backend_close_count(events)) == (1, 1)


def backend_close_count(events: list[str]) -> int:
    return events.count("backend-close")


def test_supervised_runtime_start_failure_cleans_up_without_registering(
    monkeypatch,
) -> None:
    unrelated_runtime = object()
    unrelated_service = JobService(db_pool=None)
    runtime, supervisor, events = _lifecycle_runtime(
        monkeypatch, start_error=RuntimeError("lane startup failed")
    )
    monkeypatch.setattr(durable_job_runtime, "_global_runtime", unrelated_runtime)
    monkeypatch.setattr("umrs.jobs.service._job_service_instance", unrelated_service)

    with pytest.raises(RuntimeError, match="lane startup failed"):
        runtime.start()

    assert events == ["lanes-start", "lanes-shutdown", "backend-close"]
    assert supervisor.shutdown_calls == 1
    assert runtime._shutdown_called is True
    assert durable_job_runtime.get_runtime() is unrelated_runtime
    assert get_job_service() is unrelated_service

    runtime.shutdown()
    assert (supervisor.shutdown_calls, backend_close_count(events)) == (1, 1)


def test_supervised_runtime_lane_shutdown_failure_still_cleans_up(
    monkeypatch,
) -> None:
    runtime, supervisor, events = _lifecycle_runtime(
        monkeypatch, shutdown_error=RuntimeError("lane shutdown failed")
    )
    runtime.start()

    with pytest.raises(RuntimeError, match="lane shutdown failed"):
        runtime.shutdown()

    assert events == ["lanes-start", "lanes-shutdown", "backend-close"]
    assert durable_job_runtime.get_runtime() is None
    assert get_job_service() is None

    runtime.shutdown()
    assert (supervisor.shutdown_calls, backend_close_count(events)) == (1, 1)


def test_supervised_runtime_clears_only_its_own_registrations(monkeypatch) -> None:
    runtime, _supervisor, _events = _lifecycle_runtime(monkeypatch)
    runtime.start()
    unrelated_runtime = object()
    unrelated_service = JobService(db_pool=None)
    monkeypatch.setattr(durable_job_runtime, "_global_runtime", unrelated_runtime)
    monkeypatch.setattr("umrs.jobs.service._job_service_instance", unrelated_service)

    runtime.shutdown()

    assert durable_job_runtime.get_runtime() is unrelated_runtime
    assert get_job_service() is unrelated_service


def test_durable_runtime_starter_reuses_supervised_runtime(monkeypatch) -> None:
    monkeypatch.delenv("UMRS_DISABLE_DURABLE_RUNTIME", raising=False)
    runtime, _supervisor, _events = _lifecycle_runtime(monkeypatch)
    runtime.start()
    monkeypatch.setattr(durable_job_runtime, "_start_new_runtime", _forbidden_start)

    assert durable_job_runtime.start_durable_job_runtime_from_env() is runtime

    runtime.shutdown()


def test_supervised_runtime_reuses_store_and_reports_lane_health(monkeypatch) -> None:
    monkeypatch.setattr(JobService, "startup", _forbidden_start)
    monkeypatch.setattr("umrs.jobs.service.Scheduler", _forbidden_start)
    monkeypatch.setattr("umrs.jobs.service.AttemptMonitor", _forbidden_start)
    monkeypatch.setattr("umrs.jobs.service.JobStore", _forbidden_start)
    monkeypatch.setattr(durable_job_runtime, "_set_runtime", _forbidden_start)
    monkeypatch.setattr("umrs.jobs.service.set_job_service", _forbidden_start)

    pool = object()
    store = _Store(pool)
    backend = DurableJobCommandBackend(store)
    lanes = {"venue-a": _lane("venue-a"), "venue-b": _lane("venue-b")}
    supervisor = _Supervisor(lanes)

    runtime = SupervisedLaneRuntime(
        command_backend=backend,
        supervisor=supervisor,
    )

    assert runtime.command_backend is backend
    assert runtime.job_store is backend.job_store is store
    assert runtime.store_pool is backend.store_pool is pool
    assert (supervisor.start_calls, supervisor.health_calls) == (0, 0)

    status = runtime.thread_status()
    assert (status["thread_alive"], status["loop_alive"]) == (True, True)
    assert status["error"] is None
    assert status["lanes"] == {
        "venue-a": {
            "state": "running",
            "alive": True,
            "exit_code": None,
            "error": None,
        },
        "venue-b": {
            "state": "running",
            "alive": True,
            "exit_code": None,
            "error": None,
        },
    }
    assert supervisor.health_calls == 1


def test_supervised_runtime_reports_failed_and_empty_lane_sets() -> None:
    lanes = {"venue-a": _lane("venue-a"), "venue-b": _lane("venue-b")}
    runtime = SupervisedLaneRuntime(
        command_backend=DurableJobCommandBackend(_Store(object())),
        supervisor=_Supervisor(lanes),
    )

    lanes["venue-b"] = _lane("venue-b", healthy=False)
    status = runtime.thread_status()
    assert status["thread_alive"] is False
    assert status["loop_alive"] is False
    assert status["error"] == "one or more supervised venue lanes are unhealthy"
    assert status["lanes"]["venue-b"] == {
        "state": "exited",
        "alive": False,
        "exit_code": 1,
        "error": "child exited",
    }

    lanes.clear()
    empty_status = runtime.thread_status()
    assert empty_status["thread_alive"] is False
    assert empty_status["error"] == "no supervised venue lanes are running"


def test_supervised_runtime_reads_and_submits_through_the_same_store() -> None:
    store = _Store(object())
    runtime = SupervisedLaneRuntime(
        command_backend=DurableJobCommandBackend(store),
        supervisor=_Supervisor({"venue-a": _lane("venue-a")}),
    )

    assert runtime.job_status("stored-job") == JobStatus.RUNNING.value
    assert runtime.job_status("unknown-job") is None
    job_id = asyncio.run(
        runtime.submit_job_sync(
            job_type=JobType.KNOWLEDGE_INGEST,
            project_id="project-a",
            user_id="user-a",
            spec={"source": "input"},
        )
    )
    assert job_id == "submitted-job"
    assert store.enqueued == [job_id]
    assert store.created[0]["job_type"] is JobType.KNOWLEDGE_INGEST
    assert store.created[0]["project_id"] == "project-a"


def test_supervised_runtime_drives_existing_readiness_fail_closed(monkeypatch) -> None:
    lanes = {"venue-a": _lane("venue-a"), "venue-b": _lane("venue-b")}
    runtime = SupervisedLaneRuntime(
        command_backend=DurableJobCommandBackend(_Store(object())),
        supervisor=_Supervisor(lanes),
    )
    monkeypatch.setattr(durable_job_runtime, "get_runtime", lambda: runtime)
    monkeypatch.setattr(
        "umrs.jobs.service.get_job_service",
        lambda: SimpleNamespace(_started=True),
    )

    component, failed = http_sidecar._check_durable_jobs_readiness()
    assert failed is False
    assert component["status"] == "ok"

    lanes["venue-b"] = _lane("venue-b", healthy=False)
    component, failed = http_sidecar._check_durable_jobs_readiness()
    assert failed is True
    assert component["status"] == "error"
    assert component["liveness"]["lanes"]["venue-b"]["exit_code"] == 1

    lanes.clear()
    component, failed = http_sidecar._check_durable_jobs_readiness()
    assert failed is True
    assert component["status"] == "error"
    assert component["liveness"]["thread_alive"] is False
