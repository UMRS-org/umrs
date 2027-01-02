"""The supervised parent view reuses its backend and fails closed on lane health."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from umrs.jobs.models import JobStatus, JobType
from umrs.jobs.service import JobService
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
