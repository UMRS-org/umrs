import asyncio
import threading
from types import SimpleNamespace

import psycopg2
import pytest
from umrs.server.durable_job_runtime import DurableJobRuntime, DurableJobRuntimeError


class FakePool:
    def __init__(self):
        self.closed = False

    def closeall(self):
        self.closed = True


class FakeService:
    def __init__(self):
        self.job_service = SimpleNamespace(job_store=object())
        self.startup_calls = 0
        self.shutdown_calls = 0

    async def startup(self):
        self.startup_calls += 1

    async def shutdown(self, timeout: float = 10.0):
        self.shutdown_calls += 1


class FailingService(FakeService):
    def __init__(self, error=None):
        super().__init__()
        self.error = error or RuntimeError("boom")
        self.scheduler_task = None

    async def startup(self):
        self.scheduler_task = asyncio.create_task(asyncio.sleep(60))
        raise self.error


class CountingEvent(threading.Event):
    def __init__(self):
        super().__init__()
        self.set_calls = 0

    def set(self):
        self.set_calls += 1
        super().set()


def test_runtime_start_and_shutdown_owns_async_service():
    pool = FakePool()
    service = FakeService()
    runtime = DurableJobRuntime(db_pool=pool, service=service)

    backend = runtime.start(timeout=5.0)

    assert backend is runtime.command_backend
    assert service.startup_calls == 1

    runtime.shutdown(timeout=5.0)

    assert service.shutdown_calls == 1
    assert pool.closed is True


def test_runtime_start_surfaces_startup_failure_and_closes_pool():
    pool = FakePool()
    runtime = DurableJobRuntime(db_pool=pool, service=FailingService())

    with pytest.raises(DurableJobRuntimeError, match="Failed to start durable job runtime"):
        runtime.start(timeout=5.0)

    assert pool.closed is True


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(ValueError("bad startup payload"), id="value-error"),
        pytest.param(psycopg2.Error("startup database unavailable"), id="db-api-error"),
    ],
)
def test_runtime_start_preserves_ordinary_error_and_cleans_up(error):
    pool = FakePool()
    service = FailingService(error)
    runtime = DurableJobRuntime(db_pool=pool, service=service)
    completion = CountingEvent()
    runtime._startup_complete = completion

    with pytest.raises(DurableJobRuntimeError) as caught:
        runtime.start(timeout=1.0)

    assert (type(caught.value.__cause__), str(caught.value.__cause__)) == (
        type(error),
        str(error),
    )
    assert "Timed out" not in str(caught.value)
    assert (
        completion.set_calls,
        service.scheduler_task.cancelled(),
        runtime._thread.is_alive(),
        runtime._loop,
        pool.closed,
    ) == (1, True, False, None, True)
