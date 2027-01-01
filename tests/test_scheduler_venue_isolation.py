"""Regression coverage for independent scheduler venue lanes (D-47.1)."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.jobs.models import JobType
from umrs.jobs.scheduler import Scheduler


class _ClaimStore:
    """Small JobStore seam: one claimable job, then an empty queue."""

    def __init__(
        self,
        job_id: str,
        *,
        claim_entered: threading.Event | None = None,
        claim_release: threading.Event | None = None,
        claim_exited: threading.Event | None = None,
    ) -> None:
        self.job = SimpleNamespace(
            job_id=job_id, job_type=JobType.CLEANUP, next_run_at=None
        )
        self.attempt = SimpleNamespace(attempt_id=f"attempt-{job_id}")
        self.claim_entered = claim_entered
        self.claim_release = claim_release
        self.claim_exited = claim_exited
        self.claim_limits: list[int] = []
        self.submitted: list[tuple[str, str]] = []
        self.failed: list[tuple[str, str]] = []
        self.created_attempts: list[tuple[str, str]] = []

    def claim_next_jobs(self, *, limit: int) -> list[str]:
        self.claim_limits.append(limit)
        if len(self.claim_limits) > 1:
            return []
        if self.claim_entered is not None:
            self.claim_entered.set()
            self.claim_release.wait()
            self.claim_exited.set()
        return [self.job.job_id]

    def get_job(self, job_id: str) -> Any:
        return self.job if job_id == self.job.job_id else None

    def get_jobs_batch(self, job_ids: list[str]) -> dict[str, Any]:
        return {job_id: self.job for job_id in job_ids if job_id == self.job.job_id}

    def create_attempt(self, job_id: str, backend: str) -> str:
        self.created_attempts.append((job_id, backend))
        return self.attempt.attempt_id

    def get_attempt(self, attempt_id: str) -> Any:
        return self.attempt if attempt_id == self.attempt.attempt_id else None

    def update_attempt_status_detail(self, attempt_id: str, detail: str) -> None:
        pass

    def mark_attempt_submitted(self, attempt_id: str, backend_ref: str) -> None:
        self.submitted.append((attempt_id, backend_ref))

    def mark_attempt_failed(self, attempt_id: str, error: str) -> None:
        self.failed.append((attempt_id, error))


class _PreparationBlocker:
    """Block one synchronous preparation seam until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.exited = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        try:
            if not self.release.wait(10.0):
                raise TimeoutError("preparation blocker was not released")
        finally:
            self.exited.set()


class _PreparationStore(_ClaimStore):
    """Claim store with one optionally blocking preparation query."""

    def __init__(
        self, job_id: str, blocked_seam: str, blocker: _PreparationBlocker
    ) -> None:
        super().__init__(job_id)
        self.blocked_seam = blocked_seam
        self.blocker = blocker

    def get_jobs_batch(self, job_ids: list[str]) -> dict[str, Any]:
        if self.blocked_seam == "get_jobs_batch":
            self.blocker.wait()
        return super().get_jobs_batch(job_ids)

    def create_attempt(self, job_id: str, backend: str) -> str:
        if self.blocked_seam == "create_attempt":
            self.blocker.wait()
        return super().create_attempt(job_id, backend)


class _Backend:
    backend_name = "fake"

    def __init__(self) -> None:
        self.job_ids: list[str] = []
        self.attempt_ids: list[str] = []

    async def submit_job(self, job: Any, attempt: Any) -> str:
        self.job_ids.append(job.job_id)
        self.attempt_ids.append(attempt.attempt_id)
        return f"backend-{job.job_id}"


async def _wait_until(predicate: Any) -> None:
    while not predicate():
        await asyncio.sleep(0.001)


def _assert_fast_lane_result(store: _ClaimStore, backend: _Backend) -> None:
    assert backend.job_ids == ["fast-job"]
    assert backend.attempt_ids == ["attempt-fast-job"]
    assert store.created_attempts == [("fast-job", "fake")]
    assert store.submitted == [("attempt-fast-job", "backend-fast-job")]
    assert store.claim_limits
    assert set(store.claim_limits) == {2}
    assert store.failed == []


def _assert_blocked_lane_result(store: _ClaimStore, backend: _Backend) -> None:
    assert store.created_attempts == [("blocked-job", "fake")]
    assert store.submitted == [("attempt-blocked-job", "backend-blocked-job")]
    assert backend.job_ids == ["blocked-job"]
    assert backend.attempt_ids == ["attempt-blocked-job"]
    assert store.failed == []


def _assert_stopped(scheduler: Scheduler) -> None:
    assert scheduler._task is not None
    assert scheduler._task.done()
    assert scheduler._running is False


@pytest.mark.asyncio
async def test_blocked_claim_does_not_block_another_venue() -> None:
    claim_entered = threading.Event()
    claim_release = threading.Event()
    claim_exited = threading.Event()
    # The old synchronous implementation must fail, not hang this test forever.
    watchdog = threading.Timer(5.0, claim_release.set)
    watchdog.start()

    blocked_store = _ClaimStore(
        "blocked-job",
        claim_entered=claim_entered,
        claim_release=claim_release,
        claim_exited=claim_exited,
    )
    fast_store = _ClaimStore("fast-job")
    blocked_backend = _Backend()
    fast_backend = _Backend()
    blocked = Scheduler(
        job_store=blocked_store,
        backend_factory=lambda _job: blocked_backend,
        poll_interval=0.01,
        batch_size=2,
    )
    fast = Scheduler(
        job_store=fast_store,
        backend_factory=lambda _job: fast_backend,
        poll_interval=0.01,
        batch_size=2,
    )

    try:
        await blocked.start()
        await asyncio.wait_for(_wait_until(claim_entered.is_set), timeout=1.0)

        await fast.start()
        await asyncio.wait_for(
            _wait_until(lambda: bool(fast_store.submitted)), timeout=1.0
        )

        assert not claim_release.is_set(), "the fast lane waited for the blocked claim"
        _assert_fast_lane_result(fast_store, fast_backend)

        await blocked.stop(timeout=0.01)
        _assert_stopped(blocked)
        await fast.stop()
        _assert_stopped(fast)
    finally:
        claim_release.set()
        watchdog.cancel()
        watchdog.join()
        await asyncio.gather(blocked.stop(), fast.stop())
        if claim_entered.is_set():
            released = await asyncio.wait_for(
                asyncio.to_thread(claim_exited.wait, 1.0), timeout=1.1
            )
            assert released, "the fake claim worker did not exit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_seam", ["get_jobs_batch", "backend_factory", "create_attempt"]
)
async def test_hung_job_preparation_does_not_block_other_venue(
    blocked_seam: str,
) -> None:
    blocker = _PreparationBlocker()
    blocked_store = _PreparationStore("blocked-job", blocked_seam, blocker)
    fast_store = _ClaimStore("fast-job")
    blocked_backend = _Backend()
    fast_backend = _Backend()

    def blocked_factory(_job_type: JobType) -> _Backend:
        if blocked_seam == "backend_factory":
            blocker.wait()
        return blocked_backend

    blocked = Scheduler(
        blocked_store,
        backend_factory=blocked_factory,
        poll_interval=0.01,
        batch_size=2,
    )
    fast = Scheduler(
        fast_store,
        backend_factory=lambda _job: fast_backend,
        poll_interval=0.01,
        batch_size=2,
    )
    watchdog = threading.Timer(5.0, blocker.release.set)
    watchdog.start()

    try:
        await blocked.start()
        await asyncio.wait_for(_wait_until(blocker.entered.is_set), timeout=1.0)

        await fast.start()
        await asyncio.wait_for(
            _wait_until(lambda: bool(fast_store.submitted)), timeout=1.0
        )

        assert not blocker.release.is_set(), "the fast lane waited for preparation"
        assert blocked_store.created_attempts == []
        assert blocked_store.submitted == []
        _assert_fast_lane_result(fast_store, fast_backend)

        blocker.release.set()
        await asyncio.wait_for(
            _wait_until(lambda: bool(blocked_store.submitted)), timeout=1.0
        )
        _assert_blocked_lane_result(blocked_store, blocked_backend)

        await blocked.stop()
        await fast.stop()
        _assert_stopped(blocked)
        _assert_stopped(fast)
    finally:
        blocker.release.set()
        watchdog.cancel()
        watchdog.join()
        await asyncio.gather(blocked.stop(), fast.stop())
        if blocker.entered.is_set():
            released = await asyncio.wait_for(
                asyncio.to_thread(blocker.exited.wait, 1.0), timeout=1.1
            )
            assert released, "the fake preparation worker did not exit"
