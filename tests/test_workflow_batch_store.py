"""ADR-115 D-7 (slice S8): the job store's half of a chunked selection, on a
real PostgreSQL (skipped without one): the per-owner cap over every parent,
one failed chunk retried alone, cancel, and a server restart.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from test_store_venue import _env_pool_or_skip
from umrs.jobs import workflow_run
from umrs.jobs.models import JobStatus, JobType
from umrs.jobs.store import (
    DuplicateJobError,
    InvalidTransitionError,
    JobStore,
    JobStoreError,
)
from umrs.orchestrator import site_config

CAP = 2


@pytest.fixture
def pool(request, monkeypatch):
    config = SimpleNamespace(
        batch_runs=site_config.BatchRunsConfig(max_concurrent_children_per_owner=CAP)
    )
    monkeypatch.setattr(site_config, "get_site_config", lambda: config)
    _env_pool_or_skip().closeall()  # empties the jobs table
    from umrs.shared.pg import build_sync_pool_from_env

    p = build_sync_pool_from_env(min_conn=1, max_conn=8)
    request.addfinalizer(p.closeall)
    return p


@pytest.fixture
def cancelled_runs(monkeypatch):
    """Execution ids whose run in this process was cancelled."""
    seen: list[str] = []
    monkeypatch.setattr(
        workflow_run,
        "cancel_workflow_execution_for_job",
        lambda job: seen.append(job.spec["execution_id"]),
    )
    return seen


def _server(pool: Any, site: str = "site-a") -> JobStore:
    """A server process's store: a second one is a restart, or another front."""
    return JobStore(pool, "test-instance", site_name=site)


def _batch(store: JobStore, name: str, chunks: int = 3, **options: Any) -> str:
    limit = options.pop("max_concurrent", None)
    children = [
        {
            "name": f"chunk-{i}",
            "job_type": "workflow_run",
            "spec": {
                "execution_id": f"wf-{name}-{i}",
                "batch": {"index": i, "count": chunks, "max_concurrent": limit},
            },
        }
        for i in range(chunks)
    ]
    return store.create_fan_out_graph(
        project_id=options.pop("project", "proj-a"),
        user_id=options.pop("user", "alice"),
        parent_job_type=JobType.WORKFLOW_RUN,
        parent_spec={"execution_id": f"wf-{name}", "workflow_name": "w"},
        children=children,
        max_attempts=1,
        **options,
    )


def _start(store: JobStore) -> list[str]:
    """One scheduler pass: claim, then an attempt for each job that may start."""
    started = []
    for job_id in store.claim_next_jobs(limit=50):
        if _try_start(store, job_id):
            started.append(job_id)
    return started


def _try_start(store: JobStore, job_id: str) -> str | None:
    from umrs.jobs.store import BatchSlotsFullError

    try:
        return store.create_attempt(job_id, backend="workflow-run")
    except BatchSlotsFullError:
        return None


def _attempt(store: JobStore, job_id: str) -> str:
    return store.get_job(job_id).active_attempt_id


def _finish(store: JobStore, job_id: str, ok: bool = True) -> None:
    store.mark_attempt_submitted(_attempt(store, job_id), "ref")
    if ok:
        store.mark_attempt_succeeded(_attempt(store, job_id))
    else:
        store.mark_attempt_failed(_attempt(store, job_id), "boom")


def _states(store: JobStore, parent: str) -> list[str]:
    return [store.get_job(c).status.value for c in store.get_job(parent).fan_out_child_job_ids]


def _drain(store: JobStore, fail: tuple[str, ...] = ()) -> list[str]:
    """Run until nothing starts; the chunks named in *fail* fail."""
    ran: list[str] = []
    while started := _start(store):
        for job_id in started:
            name = store.get_job(job_id).spec["execution_id"]
            ran.append(name)
            _finish(store, job_id, ok=name not in fail)
    return ran


# ── the cap ────────────────────────────────────────────────────────────────


def test_the_cap_bounds_one_owners_chunks_over_all_parents(pool):
    store = _server(pool)
    _batch(store, "a", project="proj-a")
    _batch(store, "b", project="proj-b")
    _batch(store, "c", user="bob")
    started = [store.get_job(j) for j in _start(store)]
    assert sorted(j.user_id for j in started) == ["alice"] * CAP + ["bob"] * CAP
    assert _start(store) == []
    _finish(store, next(j.job_id for j in started if j.user_id == "alice"))
    (following,) = _start(store)
    assert store.get_job(following).user_id == "alice"


def test_a_batchs_own_limit_is_lower_than_the_owners(pool):
    store = _server(pool)
    a = _batch(store, "a", max_concurrent=1)
    b = _batch(store, "b", max_concurrent=100)
    _start(store)
    assert _states(store, a).count("running") == 1
    assert _states(store, b).count("running") == CAP - 1


def test_the_cap_does_not_hold_other_jobs(pool):
    store = _server(pool)
    _batch(store, "a")
    _start(store)
    job = store.create_job(
        project_id="proj-a",
        user_id="alice",
        job_type=JobType.WORKFLOW_RUN,
        spec={"execution_id": "wf-single"},
        idempotency_key=None,
    )
    store.enqueue_job(job)
    assert _start(store) == [job]


def test_schedulers_that_claimed_the_same_free_slots_never_exceed_the_cap(pool):
    """Every start was claimed while no chunk ran; only the count under the
    owner's lock stops the third."""
    store = _server(pool)
    _batch(store, "a", chunks=4)
    claimed = store.claim_next_jobs(limit=50)
    assert len(claimed) == 4
    with ThreadPoolExecutor(4) as threads:
        attempts = list(threads.map(lambda j: _try_start(store, j), claimed))
    assert sum(a is not None for a in attempts) == CAP


def test_the_scheduler_leaves_a_chunk_without_a_slot_queued(pool):
    from umrs.jobs.scheduler import Scheduler

    store = _server(pool)
    parent = _batch(store, "a")
    submitted: list[str] = []

    async def submit_job(job, _attempt):
        submitted.append(job.job_id)
        return "ref"

    backend = SimpleNamespace(backend_name="workflow-run", submit_job=submit_job)
    scheduler = Scheduler(store, backend_factory=lambda _t: backend)

    async def run():
        for job_id in store.claim_next_jobs(limit=50):
            await scheduler._schedule_job(job_id, store.get_job(job_id))

    asyncio.run(run())
    assert len(submitted) == CAP
    assert sorted(_states(store, parent)) == ["queued", "running", "running"]


def test_a_restarted_server_keeps_the_cap_and_finishes_the_batch(pool):
    before = _server(pool)
    parent = _batch(before, "a", chunks=5)
    running = _start(before)
    after = _server(pool)
    assert _start(after) == []  # the running chunks still hold the slots
    for job_id in running:
        _finish(after, job_id)
    assert len(_drain(after)) == 3
    assert after.get_job(parent).status == JobStatus.ALL_COMPLETE


# ── the parent ─────────────────────────────────────────────────────────────


def test_the_parent_is_never_claimed_and_waits_for_every_chunk(pool):
    store = _server(pool)
    parent = _batch(store, "a")
    first, second = _start(store)
    assert parent not in (first, second)
    _finish(store, first, ok=False)
    assert store.get_job(parent).status == JobStatus.RUNNING  # the others go on
    _finish(store, second)
    _drain(store)
    assert store.get_job(parent).status == JobStatus.FAILED


def test_one_key_makes_one_batch(pool):
    store = _server(pool)
    parent = _batch(store, "a", idempotency_key="plan-1")
    with pytest.raises(DuplicateJobError) as again:
        _batch(store, "again", idempotency_key="plan-1")
    assert again.value.existing_job_id == parent
    assert len(store.claim_next_jobs(limit=50)) == 3


def test_chunks_that_end_together_leave_an_ended_parent(pool):
    store = _server(pool)
    for name in range(5):
        parent = _batch(store, f"r{name}", chunks=2)
        started = _start(store)
        with ThreadPoolExecutor(2) as threads:
            list(threads.map(lambda j: _finish(store, j), started))
        assert store.get_job(parent).status == JobStatus.ALL_COMPLETE


def test_a_lost_chunk_ends_its_parent(pool):
    from umrs.jobs.reconciler import Reconciler

    store = _server(pool)
    parent = _batch(store, "a", chunks=1)
    (chunk,) = _start(store)
    assert Reconciler(store)._fail_job(chunk, "lost") is True
    assert store.get_job(parent).status == JobStatus.FAILED


# ── retry ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("through_parent", [False, True])
def test_only_the_failed_chunk_runs_again(pool, through_parent):
    store = _server(pool)
    parent = _batch(store, "a")
    assert len(_drain(store, fail=("wf-a-1",))) == 3
    failed = store.get_job(parent).fan_out_child_job_ids[1]
    store.retry_job(parent if through_parent else failed)
    assert store.get_job(parent).status == JobStatus.RUNNING
    assert _drain(store) == ["wf-a-1"]
    assert store.get_job(parent).status == JobStatus.ALL_COMPLETE


# ── cancel ─────────────────────────────────────────────────────────────────


def test_cancelling_the_parent_cancels_every_chunk_and_its_run(pool, cancelled_runs):
    store = _server(pool)
    parent = _batch(store, "a")
    _start(store)
    workflow_run.cancel_job_and_run(store, store.get_job(parent), reason="user")
    assert _states(store, parent) == ["cancelled"] * 3
    assert store.get_job(parent).status == JobStatus.CANCELLED
    assert {"wf-a-0", "wf-a-1", "wf-a-2"} <= set(cancelled_runs)
    assert _start(store) == []


@pytest.fixture
def busy(pool, monkeypatch):
    """Hold a job's advisory lock from another session, as a dispatch does."""
    from umrs.jobs import store as store_module

    monkeypatch.setattr(store_module, "_CANCEL_LOCK_TRIES", 1)
    conn = pool.getconn()

    def lock(function: str, job_id: str) -> None:
        with conn, conn.cursor() as cur:
            cur.execute(f"SELECT {function}(%s)", (JobStore._advisory_lock_key(job_id),))

    yield lock
    with conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_unlock_all()")
    pool.putconn(conn)


def test_a_busy_chunk_does_not_keep_the_others_running(pool, cancelled_runs, busy):
    store = _server(pool)
    parent = _batch(store, "a", chunks=4)
    _start(store)
    first = store.get_job(parent).fan_out_child_job_ids[0]
    before = store.get_job(first).status.value
    busy("pg_advisory_lock", first)
    with pytest.raises(JobStoreError) as refused:
        workflow_run.cancel_job_and_run(store, store.get_job(parent), reason="user")
    assert not isinstance(refused.value, InvalidTransitionError)
    assert _states(store, parent) == [before, "cancelled", "cancelled", "cancelled"]
    assert {"wf-a-1", "wf-a-2", "wf-a-3"} <= set(cancelled_runs)
    assert "wf-a-0" not in cancelled_runs  # its row is live: a cancelled run would be rerun
    busy("pg_advisory_unlock", first)
    with pytest.raises(InvalidTransitionError):  # the parent itself has ended
        workflow_run.cancel_job_and_run(store, store.get_job(parent), reason="user")
    assert _states(store, parent) == ["cancelled"] * 4 and "wf-a-0" in cancelled_runs


def test_a_chunk_that_was_busy_for_a_moment_is_cancelled_in_one_call(
    pool, cancelled_runs, monkeypatch
):
    store = _server(pool)
    parent = _batch(store, "a")
    first = store.get_job(parent).fan_out_child_job_ids[0]
    cancel, failures = store.cancel_job, [RuntimeError("connection lost")]

    def flaky(job_id: str, reason: str = "") -> None:
        if job_id == first and failures:
            raise failures.pop()
        cancel(job_id, reason)

    monkeypatch.setattr(store, "cancel_job", flaky)
    workflow_run.cancel_job_and_run(store, store.get_job(parent), reason="user")
    assert _states(store, parent) == ["cancelled"] * 3
    assert {"wf-a-0", "wf-a-1", "wf-a-2"} <= set(cancelled_runs)


def test_a_removed_account_ends_every_running_chunk(pool, cancelled_runs, monkeypatch):
    """The parent listed first cancels its chunks' rows before the sweep
    comes to them; their runs are told all the same."""
    from umrs.admin.account_cascade import cancel_owner_jobs

    store = _server(pool)
    parent = _batch(store, "a")
    running = [store.get_job(j).spec["execution_id"] for j in _start(store)]
    listed = store.list_jobs
    monkeypatch.setattr(
        store, "list_jobs", lambda **kw: sorted(listed(**kw), key=lambda j: j.job_id != parent)
    )
    told = cancel_owner_jobs(store, "alice", None, reason="disabled", broadcast=True)
    assert set(running) <= set(cancelled_runs) and len(running) == CAP
    assert _states(store, parent) == ["cancelled"] * 3
    assert told == 4


def test_a_batch_that_succeeded_cannot_be_cancelled(pool, cancelled_runs):
    store = _server(pool)
    parent = _batch(store, "a")
    _drain(store)
    with pytest.raises(InvalidTransitionError):
        workflow_run.cancel_job_and_run(store, store.get_job(parent), reason="user")
    assert store.get_job(parent).status == JobStatus.ALL_COMPLETE


def test_the_parent_itself_is_never_submitted_as_a_run(pool):
    store = _server(pool)
    parent = store.get_job(_batch(store, "a"))
    with pytest.raises(ValueError, match="through its chunks"):
        asyncio.run(
            workflow_run.WorkflowRunBackend().submit_job(parent, SimpleNamespace(attempt_id="a"))
        )
