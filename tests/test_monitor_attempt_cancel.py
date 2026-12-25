"""A backend's "cancelled" ends a job only while it runs on that attempt; a
person's cancel ends everything. On a real PostgreSQL (skipped without one).
"""

from __future__ import annotations

import asyncio

import pytest
import test_fan_out
from test_fan_out import _start
from test_reconciler_attempt_guard import _forget_active, _job, _row, _state
from umrs.jobs.models import JobStatus
from umrs.jobs.monitor import AttemptCheckResult, AttemptMonitor

pytestmark = test_fan_out.pytestmark
database_url = test_fan_out.database_url
pool = test_fan_out.pool
store = test_fan_out.store


def _answer_cancelled(store, attempt_id: str, meanwhile=lambda: None) -> None:
    """One check of *attempt_id*; *meanwhile* runs while the backend answers."""

    class Checker:
        async def check_status(self, _attempt, _job):
            meanwhile()
            return AttemptCheckResult(
                status="cancelled", exit_reason="cancelled: stop", metrics={"rows": 1}
            )

    monitor = AttemptMonitor(job_store=store, status_checker=Checker())
    asyncio.run(monitor._check_attempt(store.get_attempt(attempt_id)))


def _cancel_and_retry(store, job: str) -> None:
    store.cancel_job(job)
    store.retry_job(job)


def _lose_and_requeue(store, job: str, attempt: str) -> None:
    store.mark_attempt_failed(attempt, "node failed", retry_delay=0)
    assert store.get_job(job).status is JobStatus.QUEUED


@pytest.mark.parametrize("how", ["retried by a person", "requeued"])
@pytest.mark.parametrize("started", [False, True])
def test_a_late_answer_leaves_the_next_attempt_alone(store, how, started):
    job, first = _job(store)
    seen = []

    def meanwhile():
        if how == "requeued":
            _lose_and_requeue(store, job, first)
        else:
            _cancel_and_retry(store, job)
        if started:
            seen.append(_start(store, job))
        seen.append(_row(store, job))

    _answer_cancelled(store, first, meanwhile)
    assert _row(store, job) == seen[-1]
    assert _state(store, first) == "failed"
    if started:
        assert _state(store, seen[0]) == "submitted"
    assert store.get_attempt(first).metrics["rows"] == 1  # its own results are kept


@pytest.mark.parametrize("active_known", [True, False])
def test_the_answer_about_the_running_attempt_cancels_the_job(store, database_url, active_known):
    job, attempt = _job(store)
    if not active_known:
        _forget_active(database_url, job)
    _answer_cancelled(store, attempt)
    assert _row(store, job) == ("cancelled", None)
    assert store.get_attempt(attempt).exit_reason == "cancelled: stop"


def test_a_persons_cancel_ends_the_job_on_any_attempt(store):
    job, first = _job(store)
    _lose_and_requeue(store, job, first)
    second = _start(store, job)
    store.cancel_job(job)
    assert _row(store, job) == ("cancelled", None)
    assert _state(store, second) == "failed"
    assert store.claim_next_jobs() == []
