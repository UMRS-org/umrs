"""A fan-out parent and its children on PostgreSQL (``umrs.jobs.fan_out``):
cancel, retry, dependencies, tries, and the lock order under threads."""

from __future__ import annotations

import asyncio
import os
import random
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import urlsplit, urlunsplit

import psycopg2
import pytest
from umrs.jobs import download_safety, source_import
from umrs.jobs.models import JobStatus, JobType, RestartPolicy
from umrs.jobs.reconciler import Reconciler, reconcile_on_startup
from umrs.jobs.store import InvalidTransitionError, JobStore, JobStoreError
from umrs.migrations import apply_migrations
from umrs.shared.pg import BlockingThreadedConnectionPool

pytestmark = pytest.mark.skipif(
    os.environ.get("UMRS_TEST_DB_URL") is None, reason="UMRS_TEST_DB_URL is not set"
)
ACTIVE = ("created", "submitted", "running")


def _admin(url: str, statement: str) -> None:
    with closing(psycopg2.connect(url)) as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(statement)


@pytest.fixture(scope="module")
def database_url():
    server = os.environ["UMRS_TEST_DB_URL"]
    name = f"fan_out_{uuid.uuid4().hex[:10]}"
    _admin(server, f"CREATE DATABASE {name}")
    url = urlunsplit(urlsplit(server)._replace(path=f"/{name}"))
    with closing(psycopg2.connect(url)) as conn:
        apply_migrations(conn)
    yield url
    _admin(server, f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def pool(database_url):
    _admin(database_url, "TRUNCATE jobs CASCADE")
    pool = BlockingThreadedConnectionPool(1, 12, dsn=database_url)
    yield pool
    pool.closeall()


@pytest.fixture
def store(pool):
    return JobStore(pool, site_name="site-a")


@pytest.fixture
def heard():
    """The job ids the cancel bus announces."""
    ids: list[str] = []
    download_safety.register_cancel_listener(ids.append)
    yield ids
    download_safety._listeners.remove(ids.append)


def _graph(store, deps: dict[str, list[str]], *, kind="data_ingestion", max_attempts=1, spec=None):
    """A parent with one child per name; ``{"c": ["a"]}`` makes c wait for a."""
    parent = store.create_fan_out_graph(
        project_id="proj-a",
        user_id="alice",
        parent_job_type=JobType(kind),
        parent_spec={"n": len(deps)},
        children=[
            {
                "name": name,
                "job_type": kind,
                "depends_on": wait,
                "spec": {"it": name, **(spec or {})},
            }
            for name, wait in deps.items()
        ],
        max_attempts=max_attempts,
    )
    ids = store.get_job(parent).fan_out_child_job_ids
    return parent, dict(zip(deps, ids, strict=True))


def _status(store, job_id: str) -> str:
    return store.get_job(job_id).status.value


def _states(store, parent: str, children: dict[str, str]) -> dict[str, str]:
    return {
        "parent": _status(store, parent),
        **{name: _status(store, job_id) for name, job_id in children.items()},
    }


def _start(store, job_id: str) -> str:
    attempt = store.create_attempt(job_id, "backend")
    store.mark_attempt_submitted(attempt, "ref")
    return attempt


def _fail(store, job_id: str) -> bool:
    return store.mark_attempt_failed(_start(store, job_id), exit_reason="x")


def _succeed(store, job_id: str) -> None:
    store.mark_attempt_succeeded(_start(store, job_id))


def _why(store, job_id: str) -> dict:
    return store.get_job(job_id).spec["_fan_out"]["cancelled"]


# ── the parent's status ─────────────────────────────────────────────────────


def test_a_parent_runs_until_its_last_child_has_ended(store):
    parent, ids = _graph(store, {"a": [], "b": [], "c": []})
    _fail(store, ids["a"])
    assert _status(store, parent) == "running"
    store.cancel_job(ids["b"])
    assert _status(store, parent) == "running"
    _succeed(store, ids["c"])
    assert _status(store, parent) == "failed"  # before cancelled, before complete


def test_a_cancel_after_a_failed_child_ends_the_rest(store):
    parent, ids = _graph(store, {"a": [], "b": [], "c": []})
    _fail(store, ids["a"])
    attempt = _start(store, ids["b"])
    cancelled = store.cancel_job(parent, reason="stop")
    assert {job.job_id for job in cancelled} == {parent, ids["b"], ids["c"]}
    assert cancelled[0].job_id == parent
    expected = {"parent": "cancelled", "a": "failed", "b": "cancelled", "c": "cancelled"}
    assert _states(store, parent, ids) == expected
    ended = store.get_attempt(attempt)
    assert (ended.status.value, ended.exit_reason) == ("failed", "cancelled: stop")
    assert store.claim_next_jobs() == []


def test_a_complete_or_cancelled_parent_is_not_cancelled(store):
    parent, ids = _graph(store, {"a": []})
    _succeed(store, ids["a"])
    with pytest.raises(InvalidTransitionError):
        store.cancel_job(parent)
    assert _status(store, parent) == "all_complete"
    parent, _ids = _graph(store, {"b": []})
    store.cancel_job(parent)
    with pytest.raises(InvalidTransitionError):
        store.cancel_job(parent)


@pytest.mark.parametrize("ended", ["cancelled", "failed"])
def test_cancelling_an_ended_parent_again_ends_what_still_runs(store, database_url, ended):
    parent, ids = _graph(store, {"a": [], "b": []})
    _start(store, ids["a"])
    _admin(database_url, f"UPDATE jobs SET status = '{ended}' WHERE job_id = '{parent}'")
    assert len(store.cancel_job(parent)) == 3
    assert set(_states(store, parent, ids).values()) == {"cancelled"}


def test_a_cancel_that_breaks_off_changes_nothing(store, database_url):
    parent, ids = _graph(store, {"a": [], "b": []})
    _start(store, ids["a"])
    before = _states(store, parent, ids)
    _admin(
        database_url,
        "CREATE FUNCTION refuse() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RAISE EXCEPTION 'broken off'; END $$; "
        "CREATE TRIGGER refuse BEFORE UPDATE ON job_attempts EXECUTE FUNCTION refuse()",
    )
    try:
        with pytest.raises(psycopg2.Error):
            store.cancel_job(parent)
    finally:
        _admin(database_url, "DROP FUNCTION refuse() CASCADE")
    assert _states(store, parent, ids) == before
    with closing(psycopg2.connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s)", (store._advisory_lock_key(parent),))
        assert cur.fetchone() == (True,)  # the failed call gave its lock back
    assert len(store.cancel_job(parent)) == 3


def test_a_childs_busy_lock_does_not_stop_its_parents_cancel(store, database_url):
    parent, ids = _graph(store, {"a": [], "b": []})
    with closing(psycopg2.connect(database_url)) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_lock(%s)", (store._advisory_lock_key(ids["a"]),))
        store.cancel_job(parent)
    assert set(_states(store, parent, ids).values()) == {"cancelled"}


def _statements(store, monkeypatch, children: int) -> int:
    """How many statements the cancel of a parent sends."""
    from umrs.jobs import fan_out

    parent, _ids = _graph(store, {str(n): [] for n in range(children)})
    sent = []

    class Counting(psycopg2.extras.RealDictCursor):
        def execute(self, *args):
            sent.append(args[0])
            return super().execute(*args)

    monkeypatch.setattr(fan_out, "RealDictCursor", Counting)
    store.cancel_job(parent)
    return len(sent)


def test_the_cost_of_a_cancel_does_not_grow_with_the_children(store, monkeypatch):
    assert _statements(store, monkeypatch, 3) == _statements(store, monkeypatch, 300)


# ── dependencies ────────────────────────────────────────────────────────────


CHAIN = {"a": [], "b": ["a"], "c": ["b"], "d": []}


def _end_the_first(store, ids, ending: str) -> None:
    if ending == "failed":
        _fail(store, ids["a"])
    else:
        store.cancel_job(ids["a"])


@pytest.mark.parametrize("ending", ["failed", "cancelled"])
def test_children_that_can_never_run_are_cancelled(store, ending):
    parent, ids = _graph(store, CHAIN)
    _end_the_first(store, ids, ending)
    states = {"a": ending, "b": "cancelled", "c": "cancelled", "d": "queued"}
    assert _states(store, parent, ids) == {"parent": "running", **states}
    _succeed(store, ids["d"])
    assert _status(store, parent) == ending


@pytest.mark.parametrize(
    ("ending", "words"), [("failed", "failed"), ("cancelled", "was cancelled")]
)
def test_a_child_that_can_never_run_says_why(store, ending, words):
    _parent, ids = _graph(store, CHAIN)
    seen = {}
    store.add_job_terminal_listener(
        lambda job, state, _a, why: seen.update({job.job_id: (state, why)})
    )
    _end_the_first(store, ids, ending)
    because_a = f"dependency a ({ids['a']}) {words}"
    because_b = f"dependency b ({ids['b']}) was cancelled"
    assert _why(store, ids["b"]) == {"by": "dependency", "reason": because_a}
    assert seen[ids["b"]] == ("cancelled", because_a)
    assert seen[ids["c"]] == ("cancelled", because_b)
    assert len(seen) == 3


def test_a_cancel_reports_the_children_that_waited(store):
    _parent, ids = _graph(store, CHAIN)
    assert [job.job_id for job in store.cancel_job(ids["a"])] == [ids[n] for n in "abc"]


@pytest.mark.parametrize("whom", ["dependency", "parent"])
def test_a_retry_plans_the_dependants_again(store, whom):
    parent, ids = _graph(store, CHAIN)
    _fail(store, ids["a"])
    _succeed(store, ids["d"])
    assert _status(store, parent) == "failed"
    store.retry_job(ids["a"] if whom == "dependency" else parent)
    assert _states(store, parent, ids) == {
        "parent": "running", "a": "queued", "b": "planned", "c": "planned", "d": "completed"
    }  # fmt: skip
    for name in "abc":
        _succeed(store, ids[name])
    assert _status(store, parent) == "all_complete"


def test_a_dependant_waits_for_each_of_its_stopped_dependencies(store):
    _parent, ids = _graph(store, {"a": [], "b": [], "c": ["a", "b"]})
    _fail(store, ids["a"])
    _fail(store, ids["b"])
    with pytest.raises(InvalidTransitionError, match="dependency a"):
        store.retry_job(ids["c"])
    store.retry_job(ids["a"])
    assert _status(store, ids["c"]) == "cancelled"
    store.retry_job(ids["b"])
    assert _status(store, ids["c"]) == "planned"


def test_a_dependant_the_user_cancelled_stays_cancelled(store):
    _parent, ids = _graph(store, {"a": [], "b": ["a"]})
    store.cancel_job(ids["b"])
    _fail(store, ids["a"])
    store.retry_job(ids["a"])
    assert _status(store, ids["b"]) == "cancelled"


# ── retry ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ending", ["failed", "cancelled"])
def test_a_retried_child_takes_its_parent_back(store, ending):
    parent, ids = _graph(store, {"a": []})
    _fail(store, ids["a"]) if ending == "failed" else store.cancel_job(ids["a"])
    assert _status(store, parent) == ending
    store.retry_job(ids["a"])
    assert _states(store, parent, ids) == {"parent": "running", "a": "queued"}
    _succeed(store, ids["a"])
    assert _status(store, parent) == "all_complete"


def test_a_cancel_asked_of_the_parent_stays_until_the_parent_is_retried(store):
    parent, ids = _graph(store, {"a": [], "b": []})
    store.cancel_job(parent)
    for name in "ab":
        store.retry_job(ids[name])
        _succeed(store, ids[name])
        assert _status(store, parent) == "cancelled"
    store.retry_job(parent)  # nothing to run: its status is its children's again
    assert _status(store, parent) == "all_complete"
    with pytest.raises(InvalidTransitionError):
        store.retry_job(parent)


@pytest.mark.parametrize("whom", ["job", "child", "parent"])
def test_a_retry_gives_every_try_again(store, whom):
    opts = {"max_attempts": 2, "kind": "source_import"}
    if whom == "job":
        job = store.create_job(
            "proj-a", "alice", JobType.DATA_INGESTION, {}, max_attempts=2,
            restart_policy=RestartPolicy.ON_FAILURE,
        )  # fmt: skip
        target = job
    else:
        parent, ids = _graph(store, {"a": []}, **opts)
        job, target = ids["a"], ids["a"] if whom == "child" else parent
    for _round in range(3):
        assert [_fail(store, job), _fail(store, job)] == [True, False]
        store.retry_job(target)
    assert [a.attempt_no for a in store.get_attempts_for_job(job)] == [1, 2, 3, 4, 5, 6]


def test_the_step_reaper_counts_the_tries_of_the_new_budget(store, monkeypatch):
    from umrs.server import step_reaper

    job = store.create_job("proj-a", "alice", JobType.WORKFLOW_RUN, {}, max_attempts=2)
    _fail(store, job)
    _fail(store, job)
    store.retry_job(job)
    _start(store, job)
    monkeypatch.setattr(step_reaper, "durable_job_store", lambda: store)
    assert step_reaper._durable_attempts_left(job)


# ── what ends a child settles its parent ────────────────────────────────────


def test_the_boot_reconciler_settles_the_parent(pool, store):
    parent, ids = _graph(store, {"a": [], "b": ["a"]})
    _start(store, ids["a"])
    seen = []
    booted = JobStore(pool, site_name="site-a")
    booted.add_job_terminal_listener(lambda job, state, *_a: seen.append((job.job_id, state)))
    reconcile_on_startup(booted)
    assert _states(store, parent, ids) == {"parent": "failed", "a": "failed", "b": "cancelled"}
    assert sorted(seen) == sorted([(ids["a"], "lost"), (ids["b"], "cancelled")])


def test_a_pending_child_that_is_failed_settles_the_parent(store):
    parent, ids = _graph(store, {"a": [], "b": ["a"]})
    assert store.fail_pending_job(ids["a"], reason="no lane")
    assert _states(store, parent, ids) == {"parent": "failed", "a": "failed", "b": "cancelled"}


# ── restarts ────────────────────────────────────────────────────────────────


def _restart(pool) -> JobStore:
    store = JobStore(pool, site_name="site-a")
    reconcile_on_startup(store)
    return store


def _waiting_detail(monkeypatch) -> str:
    """What the lane reports for a file the worker has no slot for."""
    client = SimpleNamespace(attempts=lambda: ({}, 0))
    monkeypatch.setattr(source_import, "configured_client", lambda: client)
    return source_import._WorkerView().state("att-x", None)["detail"]


@pytest.mark.parametrize("last_seen", ["created", "submitted", "waiting"])
def test_a_restart_costs_a_waiting_import_no_try(pool, store, monkeypatch, last_seen):
    parent, ids = _graph(store, {"a": []}, kind="source_import", max_attempts=2)
    detail = _waiting_detail(monkeypatch)
    for _ in range(6):
        attempt = store.create_attempt(ids["a"], "source_import")
        if last_seen != "created":
            store.mark_attempt_submitted(attempt, "ref")
        if last_seen == "waiting":
            store.mark_attempt_running(attempt, status_detail=detail)
        store = _restart(pool)
        assert _states(store, parent, ids) == {"parent": "running", "a": "queued"}
    assert [_fail(store, ids["a"]), _fail(store, ids["a"])] == [True, False]


def test_a_restart_costs_an_import_that_was_copying_a_try(pool, store):
    parent, ids = _graph(store, {"a": []}, kind="source_import", max_attempts=2)
    for expected in ("queued", "failed"):
        attempt = _start(store, ids["a"])
        store.mark_attempt_running(attempt, status_detail="copying")
        store = _restart(pool)
        assert _status(store, ids["a"]) == expected
    assert _status(store, parent) == "failed"


@pytest.mark.parametrize(
    ("detail", "ends"), [("waiting for its re-read", "queued"), ("re-reading the object", "failed")]
)
def test_a_restart_costs_a_verify_a_try_only_once_its_re_read_began(pool, store, detail, ends):
    _parent, ids = _graph(store, {"a": []}, kind="object_verify", max_attempts=3)
    for _ in range(3):
        store.mark_attempt_running(_start(store, ids["a"]), status_detail=detail)
        store = _restart(pool)
    assert _status(store, ids["a"]) == ends


def test_the_free_restarts_run_out(pool, store, monkeypatch):
    from umrs.jobs import tries

    monkeypatch.setattr(tries, "FREE_RESTARTS", 3)
    _parent, ids = _graph(store, {"a": []}, kind="source_import", max_attempts=2)
    seen = []
    while _status(store, ids["a"]) == "queued":
        _start(store, ids["a"])
        store = _restart(pool)
        seen.append(_status(store, ids["a"]))
    assert seen == ["queued"] * 4 + ["failed"]


def _hand_over(store, job_id: str) -> None:
    store.mark_attempt_running(_start(store, job_id), status_detail="copying")


def _rows(store, job_id: str) -> list[tuple]:
    return [(a.status.value, a.ended_at) for a in store.get_attempts_for_job(job_id)]


@pytest.mark.parametrize("kind", ["source_import", "data_ingestion"])
def test_a_restart_ends_an_attempt_that_was_never_submitted_once(pool, store, kind):
    _parent, ids = _graph(store, {"a": []}, kind=kind, max_attempts=2)
    store.create_attempt(ids["a"], "backend")
    store = _restart(pool)
    ended = _rows(store, ids["a"])
    assert ended[0][0] == "lost" and ended[0][1] is not None
    again = reconcile_on_startup(JobStore(pool, site_name="site-a"))
    assert again.lost_attempts == []
    assert _rows(store, ids["a"]) == ended


def test_a_file_that_was_never_submitted_does_not_add_a_try(pool, store):
    _parent, ids = _graph(store, {"a": []}, kind="source_import", max_attempts=2)
    store.create_attempt(ids["a"], "source_import")
    store = _restart(pool)
    for expected in ("queued", "failed"):
        _hand_over(store, ids["a"])
        store = _restart(pool)
        assert _status(store, ids["a"]) == expected


def test_an_attempt_that_is_already_left_out_is_not_subtracted_again(pool, store):
    """An open attempt that carries the mark, beside two that were handed over."""
    _parent, ids = _graph(store, {"a": []}, kind="source_import", max_attempts=2)
    marked = store.create_attempt(ids["a"], "source_import")
    store.update_attempt_metrics(marked, {"not_counted": "never_began"})
    for _ in range(2):
        lost = store.get_job(ids["a"]).active_attempt_id
        assert store.mark_attempt_lost(lost)
        assert Reconciler(store)._requeue_job(ids["a"], lost, datetime.now(timezone.utc))
        _hand_over(store, ids["a"])
    assert _status(_restart(pool), ids["a"]) == "failed"


def test_a_restart_costs_any_other_job_a_try(pool, store):
    _parent, ids = _graph(store, {"a": []}, max_attempts=1)
    _start(store, ids["a"])
    assert _status(_restart(pool), ids["a"]) == "failed"


# ── who is told ─────────────────────────────────────────────────────────────


def _alice():
    from umrs.api.jobs import CallerIdentity

    return CallerIdentity(user_id="alice", project_id="proj-a")


def test_the_cancel_route_tells_every_job_off_the_event_loop(store, heard, monkeypatch):
    from umrs.api import jobs as api_jobs
    from umrs.shared import workflow_execution_access as access

    runs = []
    registry = SimpleNamespace(cancel=runs.append)
    monkeypatch.setattr(access, "get_execution_registry", lambda: registry)
    parent, ids = _graph(
        store, {"a": [], "b": []}, kind="workflow_run", spec={"execution_id": "wf-1"}
    )
    _start(store, ids["a"])
    threads = []
    cancel = store.cancel_job
    monkeypatch.setattr(
        store,
        "cancel_job",
        lambda *a, **k: threads.append(threading.current_thread()) or cancel(*a, **k),
    )
    asyncio.run(api_jobs.cancel_job(parent, reason="r", caller=_alice(), store=store))
    assert sorted(heard) == sorted([parent, *ids.values()])
    assert runs == ["wf-1", "wf-1"]
    assert threads != [threading.main_thread()]


def test_cancelling_a_workflow_execution_tells_its_dependants(store, heard, monkeypatch):
    from umrs.jobs.workflow_run import cancel_workflow_execution
    from umrs.shared import workflow_execution_access as access

    registry = SimpleNamespace(cancel=lambda execution_id: execution_id)
    monkeypatch.setattr(access, "get_execution_registry", lambda: registry)
    parent, ids = _graph(store, {"a": []}, kind="workflow_run", spec={"execution_id": "wf-1"})
    job = store.get_job(parent)
    assert cancel_workflow_execution("wf-0", store=store, job=job) == "wf-0"
    assert heard == [ids["a"]]


def test_one_run_that_cannot_be_stopped_does_not_keep_the_others(heard, monkeypatch):
    from umrs.jobs import workflow_run

    def broken(job):
        raise RuntimeError(job.job_id)

    monkeypatch.setattr(workflow_run, "cancel_workflow_execution_for_job", broken)
    jobs = [SimpleNamespace(job_id=n, job_type=JobType.WORKFLOW_RUN) for n in ("one", "two")]
    with pytest.raises(RuntimeError, match="one"):
        workflow_run.notify_cancelled(jobs)
    assert heard == ["one", "two"]


def test_the_account_cascade_tells_every_job_once(store, heard):
    from umrs.admin.account_cascade import cancel_owner_jobs

    everything = []
    for _ in range(6):  # the ids decide the order of the list
        parent, ids = _graph(store, {"a": [], "b": ["a"]})
        _start(store, ids["a"])
        everything += [parent, *ids.values()]
    ended, left = cancel_owner_jobs(store, "alice", None, reason="gone", broadcast=True)
    assert (sorted(job.job_id for job in ended), left) == (sorted(everything), False)
    assert sorted(heard) == sorted(everything)


# ── threads ─────────────────────────────────────────────────────────────────


def _together(*calls) -> list[BaseException]:
    """Run the calls at once; what they raised."""
    barrier = threading.Barrier(len(calls))
    raised: list[BaseException] = []

    def run(call):
        barrier.wait(timeout=10)
        try:
            call()
        except Exception as exc:  # noqa: BLE001 — the test reads it
            raised.append(exc)

    threads = [threading.Thread(target=run, args=(call,), daemon=True) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "a thread hangs"
    return raised


def test_children_that_end_at_once_settle_the_parent(store):
    for _ in range(12):
        parent, ids = _graph(store, {"a": [], "b": [], "c": ["a", "b"]})
        attempts = [_start(store, ids[name]) for name in "ab"]
        calls = [lambda a=a: store.mark_attempt_succeeded(a) for a in attempts]
        assert _together(*calls) == []
        assert _status(store, ids["c"]) == "queued"
        _succeed(store, ids["c"])
        assert _status(store, parent) == "all_complete"


def test_a_child_cancelled_while_its_dependency_completes_stays_cancelled(store, monkeypatch):
    from umrs.jobs import fan_out

    parent, ids = _graph(store, {"a": [], "c": ["a"]})
    attempt = _start(store, ids["a"])
    canceller = threading.Thread(target=store.cancel_job, args=(ids["c"],), daemon=True)
    ready = fan_out.ready_children

    def between_read_and_write(*args):
        if canceller.ident is None:
            canceller.start()
            canceller.join(timeout=0.4)
        return ready(*args)

    monkeypatch.setattr(fan_out, "ready_children", between_read_and_write)
    store.mark_attempt_succeeded(attempt)
    canceller.join(timeout=10)
    assert _states(store, parent, ids) == {
        "parent": "cancelled",
        "a": "completed",
        "c": "cancelled",
    }
    assert store.claim_next_jobs() == []


def _active(pool, job_ids) -> list[str]:
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT job_id FROM job_attempts WHERE job_id = ANY(%s) AND status = ANY(%s)",
                (list(job_ids), list(ACTIVE)),
            )
            return [row[0] for row in cur.fetchall()]
    finally:
        pool.putconn(conn)


def test_no_attempt_outlives_the_cancel_of_its_parent(pool, store):
    """create_attempt holds the child's advisory lock; the cancel of the
    parent does not take it, and the child's row decides instead."""
    for _ in range(12):
        parent, ids = _graph(store, {name: [] for name in "abcd"})
        starts = [lambda j=j: store.create_attempt(j, "backend") for j in ids.values()]
        raised = _together(lambda p=parent: store.cancel_job(p), *starts)
        assert all(isinstance(exc, InvalidTransitionError) for exc in raised), raised
        assert set(_states(store, parent, ids).values()) == {"cancelled"}
        assert _active(pool, ids.values()) == []


class _Storm:
    """Threads that end, cancel and retry the members of one graph."""

    def __init__(self, store, parent, ids, seconds):
        self.store, self.parent, self.ids = store, parent, list(ids.values())
        self.until = time.monotonic() + seconds
        self.done: dict[str, int] = {}

    def _loop(self, act, seed):
        rng = random.Random(seed)
        while time.monotonic() < self.until:
            try:
                act(rng)
                self.done[act.__name__] = self.done.get(act.__name__, 0) + 1
            except psycopg2.Error:
                raise  # a deadlock above all
            except JobStoreError:
                pass  # lost to another thread: a refusal, or a busy lock

    def end(self, rng):
        for job_id in self.store.claim_next_jobs(3):
            attempt = _start(self.store, job_id)
            if rng.random() < 0.6:
                self.store.mark_attempt_succeeded(attempt)
            else:
                self.store.mark_attempt_failed(attempt, "x")

    def cancel(self, rng):
        self.store.cancel_job(self.parent if rng.random() < 0.3 else rng.choice(self.ids))
        time.sleep(0.005)

    def retry(self, rng):
        self.store.retry_job(self.parent if rng.random() < 0.5 else rng.choice(self.ids))

    def calls(self):
        acts = [self.end, self.end, self.end, self.cancel, self.cancel, self.retry, self.retry]
        return [lambda a=act, n=n: self._loop(a, n) for n, act in enumerate(acts)]


def test_ends_cancels_and_retries_at_once_never_deadlock(pool, store):
    graph = {"a": [], "b": [], "c": ["a"], "d": ["a", "b"], "e": ["c", "d"], "f": []}
    parent, ids = _graph(store, graph)
    storm = _Storm(store, parent, ids, seconds=6)
    assert _together(*storm.calls()) == []
    assert min(storm.done[act] for act in ("end", "cancel", "retry")) > 10, storm.done
    while claimed := store.claim_next_jobs():
        for job_id in claimed:
            _succeed(store, job_id)
    states = _states(store, parent, ids)
    live = {JobStatus.PLANNED.value, JobStatus.QUEUED.value, JobStatus.RUNNING.value}
    assert not live & set(states.values()), states
    assert _active(pool, ids.values()) == []
