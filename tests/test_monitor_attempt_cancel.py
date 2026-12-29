"""A backend's "cancelled" ends a job only while it runs on that attempt; a
person's cancel ends everything. On a real PostgreSQL (skipped without one).
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone

import psycopg2
import pytest
import test_fan_out
from test_fan_out import _graph, _start
from test_reconciler_attempt_guard import _forget_active, _job, _row, _state
from umrs.jobs import fan_out
from umrs.jobs.models import JobStatus, JobType
from umrs.jobs.monitor import AttemptCheckResult, AttemptMonitor
from umrs.jobs.store import InvalidTransitionError, JobNotFoundError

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


def _mcp_job(store) -> tuple[str, str]:
    """A running MCP instance with one live attempt."""
    job = store.create_job(
        "proj-a",
        "alice",
        JobType.MCP_SERVER,
        {
            "server_id": uuid.uuid4().hex,
            "server_name": "restart-test",
            "project_id": "proj-a",
        },
        max_attempts=1,
    )
    attempt = _start(store, job)
    store.mark_attempt_running(attempt)
    return job, attempt


def _snapshot(database_url, job_id: str):
    """The durable job and attempt rows, including the derived try budget."""
    with closing(psycopg2.connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM jobs WHERE job_id = %s", (job_id,))
        job = cur.fetchone()
        cur.execute(
            "SELECT * FROM job_attempts WHERE job_id = %s ORDER BY attempt_no",
            (job_id,),
        )
        return job, cur.fetchall()


def test_restart_mcp_job_requeues_and_supersedes_the_live_attempt(store):
    job, first = _mcp_job(store)
    before = store.get_job(job)

    store.restart_mcp_job(job)

    restarted = store.get_job(job)
    assert (restarted.job_id, restarted.spec) == (before.job_id, before.spec)
    assert (
        restarted.status,
        restarted.active_attempt_id,
        restarted.next_run_at <= datetime.now(timezone.utc),
    ) == (JobStatus.QUEUED, None, True)
    superseded = store.get_attempt(first)
    assert (
        superseded.status.value,
        superseded.exit_reason,
        superseded.ended_at is not None,
    ) == ("failed", "cancelled: mcp_restart", True)

    assert store.claim_next_jobs() == [job]
    second = store.create_attempt(job, "backend")
    later = store.get_attempt(second)
    assert (second != first, later.job_id, later.attempt_no > superseded.attempt_no) == (
        True,
        job,
        True,
    )


def test_restart_mcp_job_is_atomic_to_a_concurrent_claim(store, monkeypatch):
    job, first = _mcp_job(store)
    ended, resume = threading.Event(), threading.Event()
    end_attempts = fan_out._end_attempts

    def pause_after_ending(cur, rows, reason):
        end_attempts(cur, rows, reason)
        ended.set()
        assert resume.wait(20)

    monkeypatch.setattr(fan_out, "_end_attempts", pause_after_ending)
    with ThreadPoolExecutor(max_workers=1) as threads:
        restarting = threads.submit(store.restart_mcp_job, job)
        assert ended.wait(20)
        try:
            # The attempt update above is uncommitted: a claimant still sees
            # the old running generation, never it together with a queued job.
            assert store.claim_next_jobs() == []
            assert _row(store, job) == ("running", first)
            assert _state(store, first) == "running"
        finally:
            resume.set()
        restarting.result(20)

    assert _row(store, job) == ("queued", None)
    assert _state(store, first) == "failed"
    assert store.claim_next_jobs() == [job]


@pytest.mark.parametrize("rejected", ["ordinary", "parent", "child", "unknown"])
def test_restart_mcp_job_rejects_without_changing_rows(store, database_url, rejected):
    if rejected == "ordinary":
        job, _ = _job(store)
        ids = [job]
    elif rejected in ("parent", "child"):
        parent, children = _graph(store, {"a": []}, kind="mcp_server")
        child = children["a"]
        attempt = _start(store, child)
        store.mark_attempt_running(attempt)
        job = parent if rejected == "parent" else child
        ids = [parent, child]
    else:
        job = f"job-{uuid.uuid4().hex}"
        ids = [job]

    before = {job_id: _snapshot(database_url, job_id) for job_id in ids}
    error = JobNotFoundError if rejected == "unknown" else InvalidTransitionError
    with pytest.raises(error):
        store.restart_mcp_job(job)
    assert {job_id: _snapshot(database_url, job_id) for job_id in ids} == before


def test_restart_mcp_job_accepts_terminal_and_never_reuses_an_attempt(store):
    job, first = _mcp_job(store)
    store.mark_attempt_succeeded(first)

    store.restart_mcp_job(job)
    store.restart_mcp_job(job)  # restarting an already queued job adds no attempt
    assert _row(store, job) == ("queued", None)
    assert (len(store.get_attempts_for_job(job)), store.get_attempt(first).status.value) == (
        1,
        "succeeded",
    )

    assert store.claim_next_jobs() == [job]
    second = store.create_attempt(job, "backend")
    store.restart_mcp_job(job)
    assert store.get_attempt(second).exit_reason == "cancelled: mcp_restart"

    assert store.claim_next_jobs() == [job]
    third = store.create_attempt(job, "backend")
    attempts = store.get_attempts_for_job(job)
    assert (
        len(attempts),
        len({first, second, third}),
        {attempt.attempt_id for attempt in attempts},
        {attempt.job_id for attempt in attempts},
    ) == (3, 3, {first, second, third}, {job})
