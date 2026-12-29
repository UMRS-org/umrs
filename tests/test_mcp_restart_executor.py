"""D-22: running MCP restart waits for the captured attempt's teardown."""

from __future__ import annotations

import asyncio
import threading
import uuid

import pytest
from _mcp_instance_fakes import FakeJobStore
from umrs.hosts.mcp_launch import (
    McpHostSettings,
    McpInstanceState,
    McpLaunchError,
)
from umrs.jobs.mcp_executor import McpFrontExecutor, McpRestartError
from umrs.jobs.models import AttemptStatus, JobStatus, JobType
from umrs.jobs.store import InvalidTransitionError
from umrs.mcp import instances


class _EndedPool:
    """Only the reaper's ended-attempt query; no database is needed here."""

    def __init__(self, store: RestartStore) -> None:
        self.store = store

    def getconn(self):
        return _EndedConnection(self.store)

    def putconn(self, _conn) -> None:
        pass


class _EndedConnection:
    def __init__(self, store: RestartStore) -> None:
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        pass

    def cursor(self):
        return _EndedCursor(self.store)


class _EndedCursor:
    def __init__(self, store: RestartStore) -> None:
        self.store = store
        self.rows = []

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        pass

    def execute(self, _sql, params) -> None:
        attempt_ids = set(params[0])
        self.rows = [
            (attempt.job_id, attempt.attempt_id)
            for attempt in self.store.attempts.values()
            if attempt.attempt_id in attempt_ids
            and (
                attempt.status
                not in (AttemptStatus.CREATED, AttemptStatus.SUBMITTED, AttemptStatus.RUNNING)
                or self.store.jobs[attempt.job_id].status != JobStatus.RUNNING
            )
        ]

    def fetchall(self):
        return self.rows


class RestartStore(FakeJobStore):
    """The store's cancellation and retry transitions, with an event trace."""

    def __init__(self) -> None:
        super().__init__()
        self.db_pool = _EndedPool(self)
        self.events: list[tuple] = []
        self.runtime = None
        self.cancel_error: Exception | None = None
        self.retry_lock = threading.Lock()

    def get_attempts(self, job_id: str):
        return [a for a in self.attempts.values() if a.job_id == job_id]

    def get_attempts_for_job(self, job_id: str):
        return self.get_attempts(job_id)

    def cancel_job(self, job_id: str, reason: str = "user_cancelled", *, attempt_id=None):
        assert reason == "mcp_instance_restarting"
        self.events.append(("cancel", job_id, attempt_id))
        if self.cancel_error is not None:
            raise self.cancel_error
        job = self.get_job(job_id)
        job.status = JobStatus.CANCELLED
        attempt = self.get_attempt(attempt_id or job.active_attempt_id)
        attempt.status = AttemptStatus.FAILED
        self.cancelled.append((job_id, reason))
        return [job]

    def retry_job(self, job_id: str) -> None:
        with self.retry_lock:
            if self.runtime is not None:
                old_attempts = self.runtime.containers
                assert self.runtime.old_attempt_id not in old_attempts, (
                    "retry launched while the captured old container exists"
                )
            self.events.append(("retry", job_id))
            super().retry_job(job_id)


class RestartRuntime:
    """A container set whose old-attempt removal can be held by the test."""

    def __init__(self, store: RestartStore, job_id: str, attempt_id: str) -> None:
        self.store = store
        self.job_id = job_id
        self.old_attempt_id = attempt_id
        self.containers = {attempt_id}
        self.events = store.events
        self.started = threading.Event()
        self.release = threading.Event()
        self.block = True
        self.fail = False
        self.keep_containers = False
        self.visible_attempt_id = attempt_id
        store.runtime = self

    def mcp_attempts(self) -> set[str]:
        return set(self.containers)

    def teardown_attempt(self, job_id: str, attempt_id: str) -> None:
        self.events.append(("teardown", job_id, attempt_id))
        if self.fail:
            raise McpLaunchError("mcp.teardown_failed", "fake teardown failure")
        if self.block:
            self.started.set()
            assert self.release.wait(5), "test did not release teardown"
        if not self.keep_containers:
            self.containers.discard(attempt_id)
            self.events.append(("removed", job_id, attempt_id))

    def mcp_state(self, job_id: str, attempt_id: str) -> McpInstanceState:
        self.events.append(("state", job_id, attempt_id))
        if self.visible_attempt_id != attempt_id:
            return McpInstanceState("absent", detail="container of another attempt")
        if attempt_id in self.containers:
            return McpInstanceState("running", address="127.0.0.1:41231")
        return McpInstanceState("absent")


def _executor(store: RestartStore, runtime: RestartRuntime) -> McpFrontExecutor:
    return McpFrontExecutor(store, McpHostSettings(), runtime)


def _assert_restart_order(store: RestartStore, job_id: str, attempt_id: str) -> None:
    events = store.events
    cancel = events.index(("cancel", job_id, attempt_id))
    teardown = events.index(("teardown", job_id, attempt_id))
    removed = events.index(("removed", job_id, attempt_id))
    retry = events.index(("retry", job_id))
    assert cancel < teardown < removed < retry
    assert [event[2] for event in events if event[0] == "removed"] == [attempt_id]


def _assert_new_attempt(store: RestartStore, job, old_id: str, newer_id: str) -> None:
    next_attempt_id = store.create_attempt(job.job_id, "mcp_server")
    assert next_attempt_id not in (old_id, newer_id)
    assert store.get_job(job.job_id).active_attempt_id == next_attempt_id


def _assert_requeued(restarted, store: RestartStore, job_id: str) -> None:
    assert restarted.instance_id == job_id
    assert restarted.state == "starting"
    assert store.retried == [job_id]


@pytest.mark.asyncio
async def test_running_restart_waits_for_old_attempt_teardown() -> None:
    store = RestartStore()
    job = store.add("proj-a")
    old_attempt_id = job.active_attempt_id
    runtime = RestartRuntime(store, job.job_id, old_attempt_id)
    executor = _executor(store, runtime)

    restart = asyncio.create_task(executor.restart("proj-a", job.job_id))
    assert await asyncio.to_thread(runtime.started.wait, 2)
    assert store.retried == []
    assert old_attempt_id in runtime.containers

    # A successor appearing while cleanup is held must not satisfy the wait.
    newer = store.attempt(job, 41232, "mcp-1", AttemptStatus.RUNNING, 2)
    assert job.active_attempt_id == newer.attempt_id
    await asyncio.sleep(0)
    assert store.retried == []
    assert old_attempt_id in runtime.containers

    runtime.release.set()
    restarted = await asyncio.wait_for(restart, 2)
    _assert_requeued(restarted, store, job.job_id)
    _assert_restart_order(store, job.job_id, old_attempt_id)

    # The ordinary scheduler path creates the next attempt only after requeue.
    _assert_new_attempt(store, job, old_attempt_id, newer.attempt_id)


@pytest.mark.asyncio
async def test_concurrent_restart_waits_for_cancelled_attempt_teardown() -> None:
    store = RestartStore()
    job = store.add("proj-a")
    old_attempt_id = job.active_attempt_id
    runtime = RestartRuntime(store, job.job_id, old_attempt_id)
    executor = _executor(store, runtime)
    first = asyncio.create_task(executor.restart("proj-a", job.job_id))
    assert await asyncio.to_thread(runtime.started.wait, 2)

    # The real cancellation clears the active pointer before cleanup finishes.
    job.active_attempt_id = None
    runtime.started.clear()
    second = asyncio.create_task(executor.restart("proj-a", job.job_id))
    try:
        assert await asyncio.to_thread(runtime.started.wait, 2), (
            "the concurrent restart did not wait for old-attempt teardown"
        )
        assert store.retried == []
    finally:
        runtime.release.set()
        results = await asyncio.gather(first, second, return_exceptions=True)

    assert sum(isinstance(result, instances.Instance) for result in results) == 1
    assert sum(isinstance(result, instances.InstanceRestartPending) for result in results) == 1
    assert store.retried == [job.job_id]


@pytest.mark.asyncio
async def test_restart_does_not_confuse_newer_attempt_with_old(monkeypatch) -> None:
    monkeypatch.setattr("umrs.jobs.mcp_executor.RESTART_TEARDOWN_TIMEOUT", 0)
    store = RestartStore()
    job = store.add("proj-a")
    old_attempt_id = job.active_attempt_id
    newer = store.attempt(job, 41232, "mcp-1", AttemptStatus.RUNNING, 2)
    job.active_attempt_id = old_attempt_id
    runtime = RestartRuntime(store, job.job_id, old_attempt_id)
    runtime.block = False
    runtime.keep_containers = True
    runtime.containers.add(newer.attempt_id)
    runtime.visible_attempt_id = newer.attempt_id
    executor = _executor(store, runtime)

    with pytest.raises(McpRestartError, match="^teardown_timeout$"):
        await executor.restart("proj-a", job.job_id)
    assert store.retried == []
    assert old_attempt_id in runtime.containers


@pytest.mark.asyncio
async def test_restart_refusals_do_not_cancel_or_retry() -> None:
    store = RestartStore()
    own = store.add("proj-a")
    foreign = store.add("proj-b")
    wrong_site = store.add("proj-a", venue="another-site")
    non_mcp = store.add("proj-a", job_type=JobType.SOURCE_IMPORT)
    runtime = RestartRuntime(store, own.job_id, own.active_attempt_id)
    executor = _executor(store, runtime)

    for project, instance_id in (
        ("proj-a", foreign.job_id),
        ("proj-a", wrong_site.job_id),
        ("proj-a", non_mcp.job_id),
        ("proj-a", str(uuid.uuid4())),
    ):
        with pytest.raises(instances.InstanceNotFound):
            await executor.restart(project, instance_id)
    assert store.cancelled == []
    assert store.retried == []
    assert not any(event[0] in {"cancel", "teardown", "retry"} for event in store.events)


@pytest.mark.asyncio
async def test_restart_cancel_failure_is_a_typed_refusal() -> None:
    store = RestartStore()
    job = store.add("proj-a")
    runtime = RestartRuntime(store, job.job_id, job.active_attempt_id)
    store.cancel_error = InvalidTransitionError("cannot cancel")
    executor = _executor(store, runtime)

    with pytest.raises(McpRestartError, match="^cancel_failed$") as raised:
        await executor.restart("proj-a", job.job_id)
    assert raised.value.reason == "cancel_failed"
    assert store.retried == []
    assert not any(event[0] == "teardown" for event in store.events)


@pytest.mark.asyncio
async def test_restart_teardown_failure_is_a_typed_refusal() -> None:
    store = RestartStore()
    job = store.add("proj-a")
    runtime = RestartRuntime(store, job.job_id, job.active_attempt_id)
    runtime.block = False
    runtime.fail = True
    executor = _executor(store, runtime)

    with pytest.raises(McpRestartError, match="^teardown_failed$") as raised:
        await executor.restart("proj-a", job.job_id)
    assert raised.value.reason == "teardown_failed"
    assert store.retried == []
    assert job.active_attempt_id in runtime.containers
