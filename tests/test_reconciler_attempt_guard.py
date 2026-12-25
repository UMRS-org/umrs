"""The boot reconciler moves a job only for the attempt it is about.

Two servers, or two passes, can find one stale attempt. On a real PostgreSQL
(skipped without one).
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone

import psycopg2
import pytest
import test_fan_out
from test_fan_out import _admin, _start
from umrs.jobs.models import AttemptStatus, JobType
from umrs.jobs.reconciler import Reconciler, ReconcileResult
from umrs.jobs.store import JobStore

pytestmark = test_fan_out.pytestmark
database_url = test_fan_out.database_url
pool = test_fan_out.pool
store = test_fan_out.store

WAIT_S = 20


def _job(store, max_attempts: int = 3) -> tuple[str, str]:
    """A RUNNING job and its attempt."""
    spec = {"n": uuid.uuid4().hex}
    job = store.create_job(
        "proj-a", "alice", JobType.DATA_INGESTION, spec, max_attempts=max_attempts
    )
    return job, _start(store, job)


def _pass(pool, boot: str) -> Reconciler:
    return Reconciler(JobStore(pool, boot, site_name="site-a"))


def _row(store, job_id: str) -> tuple[str, str | None]:
    job = store.get_job(job_id)
    return job.status.value, job.active_attempt_id


def _state(store, attempt_id: str) -> str:
    return store.get_attempt(attempt_id).status.value


def _while_it_marks(boot: Reconciler, meanwhile: Callable[[], None]) -> ReconcileResult:
    """Run *boot* in a thread; *meanwhile* runs here once it has read the job
    and the attempt, and before it marks the attempt."""
    read, resume = threading.Event(), threading.Event()
    mark = boot.job_store.mark_attempt_lost

    def paused(*args):
        read.set()
        assert resume.wait(WAIT_S)
        return mark(*args)

    boot.job_store.mark_attempt_lost = paused
    with ThreadPoolExecutor(1) as thread:
        slow = thread.submit(boot.reconcile_on_boot)
        try:
            assert read.wait(WAIT_S)
            meanwhile()
        finally:
            resume.set()
        return slow.result(WAIT_S)


@pytest.mark.parametrize("max_attempts", [3, 1])
def test_a_second_pass_leaves_the_next_attempt_alone(pool, store, max_attempts):
    """The slow pass would requeue the job, or fail it when it had one try."""
    job, lost = _job(store, max_attempts)
    started = []

    def first_pass_and_scheduler():
        first = _pass(pool, "boot-1").reconcile_on_boot()
        assert first.lost_attempts == [lost]
        if max_attempts == 1:
            assert first.failed_jobs == [job]
            store.retry_job(job)
        started.append(_start(store, job))

    second = _while_it_marks(_pass(pool, "boot-2"), first_pass_and_scheduler)
    assert _row(store, job) == ("running", started[0])
    assert (second.lost_attempts, second.requeued_jobs, second.failed_jobs) == ([], [], [])
    assert second.errors == []
    assert _state(store, started[0]) == "submitted"
    assert store.claim_next_jobs() == []


def test_two_passes_at_once_move_each_job_once(pool, store):
    jobs = [_job(store, 1 + i % 2) for i in range(12)]
    ready = threading.Barrier(2)

    def boot(name: str) -> ReconcileResult:
        reconciler = _pass(pool, name)
        find = reconciler._find_stale_attempts

        def found_together():
            found = find()
            ready.wait(WAIT_S)
            return found

        reconciler._find_stale_attempts = found_together
        return reconciler.reconcile_on_boot()

    with ThreadPoolExecutor(2) as threads:
        one, two = threads.map(boot, ["boot-1", "boot-2"])
    assert one.errors + two.errors == []
    assert sorted(one.lost_attempts + two.lost_attempts) == sorted(a for _j, a in jobs)
    moved = one.requeued_jobs + two.requeued_jobs + one.failed_jobs + two.failed_jobs
    assert sorted(moved) == sorted(j for j, _a in jobs)


def _wait_for_a_blocked_statement(url: str) -> None:
    end = time.monotonic() + WAIT_S
    with closing(psycopg2.connect(url)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        while time.monotonic() < end:
            cur.execute(
                "SELECT 1 FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'"
            )
            if cur.fetchone():
                return
            time.sleep(0.01)
    raise AssertionError("no statement waits for a lock")


@pytest.mark.parametrize("move", ["requeue", "fail"])
def test_a_move_that_waited_for_the_row_reads_it_again(pool, store, database_url, move):
    """The job gets its next attempt while the move waits for the job's row."""
    job, lost = _job(store)
    assert store.mark_attempt_lost(lost)
    boot = _pass(pool, "boot-2")
    moves = {
        "requeue": lambda: boot._requeue_job(job, lost, datetime.now(timezone.utc)),
        "fail": lambda: boot._fail_job(job, lost),
    }
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("UPDATE jobs SET active_attempt_id = 'att-next' WHERE job_id = %s", (job,))
        with ThreadPoolExecutor(1) as thread:
            waiting = thread.submit(moves[move])
            try:
                _wait_for_a_blocked_statement(database_url)
            finally:
                conn.commit()
            assert waiting.result(WAIT_S) is False
    finally:
        pool.putconn(conn)
    assert _row(store, job) == ("running", "att-next")


@pytest.mark.parametrize("ended", ["succeeded", "live"])
def test_only_a_lost_attempt_moves_its_job(pool, store, ended):
    job, attempt = _job(store)
    if ended == "succeeded":
        store.mark_attempt_succeeded(attempt)
        assert store.mark_attempt_lost(attempt) is False
    before = _row(store, job)
    boot = _pass(pool, "boot-1")
    assert boot._requeue_job(job, attempt, datetime.now(timezone.utc)) is False
    assert boot._fail_job(job, attempt) is False
    assert _row(store, job) == before


def _forget_active(database_url, job_id: str) -> None:
    _admin(database_url, f"UPDATE jobs SET active_attempt_id = NULL WHERE job_id = '{job_id}'")


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("max_attempts, ended", [(1, "failed"), (2, "queued")])
def test_a_job_without_an_active_attempt_is_recovered(
    pool, store, database_url, marked, max_attempts, ended
):
    """It runs on its newest attempt; *marked*: by a boot that then died."""
    job, attempt = _job(store, max_attempts)
    _forget_active(database_url, job)
    if marked:
        store.mark_attempt_lost(attempt)
    result = _pass(pool, "boot-1").reconcile_on_boot()
    assert result.requeued_jobs + result.failed_jobs == [job]
    assert _row(store, job) == (ended, None)
    assert _state(store, attempt) == AttemptStatus.LOST.value


def test_an_older_attempt_does_not_move_a_job_without_an_active_one(pool, store, database_url):
    job, first = _job(store)
    assert _pass(pool, "boot-1").reconcile_on_boot().requeued_jobs == [job]
    _start(store, job)
    _forget_active(database_url, job)
    boot = _pass(pool, "boot-2")
    assert boot._requeue_job(job, first, datetime.now(timezone.utc)) is False
    assert _row(store, job) == ("running", None)
