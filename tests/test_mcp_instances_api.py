"""SH-M2, second half: ``GET /umrs/mcp/instances`` and
``DELETE /umrs/mcp/instances/{id}``.

An instance is an ``mcp_server`` job of the caller's project at this site.
The listing never carries an address; a stop is a cancel through the job
store; another project's instance reads exactly like an unknown id.
"""

from __future__ import annotations

import os
import uuid

import pytest
from _mcp_instance_fakes import (
    SECRET,
    FakeJobStore,
    FakeRegistry,
    code,
    headers,
    server_row,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import jobs as jobs_api
from umrs.api import mcp as mcp_api
from umrs.jobs.models import AttemptStatus, JobStatus, JobType
from umrs.mcp import instances

ALICE = headers("alice", "proj-a")
BOB = headers("bob", "proj-b")


@pytest.fixture(autouse=True)
def _strict(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)


@pytest.fixture
def store(monkeypatch) -> FakeJobStore:
    found = FakeJobStore()
    monkeypatch.setattr(jobs_api, "_job_store", found)
    monkeypatch.setattr(mcp_api, "_store", FakeRegistry(server_row()))
    return found


@pytest.fixture
def client(store) -> TestClient:
    app = FastAPI()
    app.include_router(mcp_api.router)
    return TestClient(app)


# ── listing ────────────────────────────────────────────────────────────────


def test_the_listing_shows_the_projects_instances_without_an_address(client, store) -> None:
    job = store.add("proj-a", port=41231, attempt_no=2)
    answer = client.get("/umrs/mcp/instances", headers=ALICE)
    assert answer.status_code == 200
    assert answer.json() == [
        {
            "instance_id": job.job_id,
            "server_id": "mcp-1",
            "server": "docs",  # from the registry: the job named the server by id
            "state": "running",
            "attempt": 2,
            "started_at": "2026-12-25T09:00:00+00:00",
            "last_check": "instance healthy (http 200)",
        }
    ]
    assert "41231" not in answer.text and "127.0.0.1" not in answer.text
    assert job.active_attempt_id not in answer.text


def test_an_instance_that_is_not_launched_yet_is_starting(client, store) -> None:
    store.add("proj-a", port=None, job_status=JobStatus.QUEUED, spec={"server_name": "docs"})
    store.add("proj-a", attempt_status=AttemptStatus.CREATED)
    states = [row["state"] for row in client.get("/umrs/mcp/instances", headers=ALICE).json()]
    assert states == ["starting", "starting"]


def test_only_the_callers_project_and_this_site_are_listed(client, store) -> None:
    own = store.add("proj-a")
    store.add("proj-b")
    store.add("proj-a", venue="site-b")  # listens on another site's host
    store.add("proj-a", job_status=JobStatus.CANCELLED)
    store.add("proj-a", job_type=JobType.CLEANUP)
    listed = client.get("/umrs/mcp/instances", headers=ALICE).json()
    assert [row["instance_id"] for row in listed] == [own.job_id]
    # An admin lists a project too, never every project.
    admin = client.get("/umrs/mcp/instances", headers=headers("root", "proj-c", admin=True))
    assert admin.json() == []


def test_list_instances_can_include_terminal_jobs(client, store) -> None:
    live = store.add("proj-a", port=41231)
    failed = store.add(
        "proj-a",
        port=41232,
        job_status=JobStatus.FAILED,
        attempt_status=AttemptStatus.FAILED,
    )
    cancelled = store.add(
        "proj-a",
        port=None,
        job_status=JobStatus.CANCELLED,
    )
    foreign = store.add(
        "proj-b",
        port=41234,
        job_status=JobStatus.FAILED,
        attempt_status=AttemptStatus.FAILED,
    )
    non_mcp = store.add(
        "proj-a",
        port=41235,
        job_type=JobType.SOURCE_IMPORT,
        job_status=JobStatus.CANCELLED,
        attempt_status=AttemptStatus.FAILED,
    )
    other_site = store.add(
        "proj-a",
        venue="site-b",
        port=41236,
        job_status=JobStatus.FAILED,
        attempt_status=AttemptStatus.FAILED,
    )

    default = client.get("/umrs/mcp/instances", headers=ALICE)
    assert (
        default.status_code,
        [row["instance_id"] for row in default.json()],
    ) == (200, [live.job_id])

    answer = client.get("/umrs/mcp/instances?include_terminal=true", headers=ALICE)
    rows = {row["instance_id"]: row for row in answer.json()}
    assert (
        answer.status_code,
        set(rows),
        rows[failed.job_id]["state"],
        rows[cancelled.job_id]["state"],
        {foreign.job_id, non_mcp.job_id, other_site.job_id}.intersection(rows),
    ) == (
        200,
        {live.job_id, failed.job_id, cancelled.job_id},
        "failed",
        "cancelled",
        set(),
    )
    assert all(
        row.keys().isdisjoint(("address", "attempt_id", "backend_ref"))
        for row in rows.values()
    )
    assert "127.0.0.1" not in answer.text


def _assert_failed_pages(reads) -> None:
    assert [(call["limit"], call.get("offset", 0)) for call in reads] == [
        (100, 0),
        (100, 100),
        (100, 200),
    ]


def test_terminal_instance_listing_reads_all_result_pages(
    client, store, monkeypatch
) -> None:
    terminal = [
        store.add("proj-a", port=None, job_status=JobStatus.FAILED)
        for _ in range(205)
    ]
    foreign = store.add("proj-b", port=None, job_status=JobStatus.FAILED)
    non_mcp = store.add(
        "proj-a",
        port=None,
        job_type=JobType.SOURCE_IMPORT,
        job_status=JobStatus.FAILED,
    )
    failed_reads = []
    list_jobs = store.list_jobs

    def record_list_jobs(**kwargs):
        if kwargs["status"] == JobStatus.FAILED:
            failed_reads.append(kwargs)
        return list_jobs(**kwargs)

    monkeypatch.setattr(store, "list_jobs", record_list_jobs)

    answer = client.get("/umrs/mcp/instances?include_terminal=true", headers=ALICE)

    assert answer.status_code == 200
    instance_ids = [row["instance_id"] for row in answer.json()]
    assert len(instance_ids) == len(set(instance_ids)) == len(terminal)
    assert set(instance_ids) == {job.job_id for job in terminal}
    assert {foreign.job_id, non_mcp.job_id}.isdisjoint(instance_ids)
    _assert_failed_pages(failed_reads)


def test_a_check_detail_that_names_an_address_is_scrubbed(client, store) -> None:
    job = store.add("proj-a")
    store.attempts[job.active_attempt_id].status_detail = "refused by 127.0.0.1:41231"
    assert client.get("/umrs/mcp/instances", headers=ALICE).json()[0]["last_check"] == (
        "refused by <address>"
    )


@pytest.mark.parametrize("method", ["get", "delete"])
def test_a_caller_without_a_verified_identity_is_refused(client, store, method) -> None:
    job = store.add("proj-a")
    path = "/umrs/mcp/instances" + ("" if method == "get" else f"/{job.job_id}")
    assert getattr(client, method)(path).status_code == 401
    forged = {**ALICE, "X-Verified-Project-ID": "proj-b"}
    assert getattr(client, method)(path, headers=forged).status_code == 401
    assert job.status == JobStatus.RUNNING


def test_without_a_job_store_the_routes_are_unavailable(client, monkeypatch) -> None:
    monkeypatch.setattr(jobs_api, "_job_store", None)
    assert code(client.get("/umrs/mcp/instances", headers=ALICE)) == (503, "mcp.unavailable")


@pytest.mark.parametrize("failure", ["live", "terminal", "active_attempt"])
def test_instance_listing_store_failure_is_unavailable(
    client, store, monkeypatch, failure
) -> None:
    job = store.add("proj-a")
    if failure == "active_attempt":

        def fail_attempt(_attempt_id):
            raise RuntimeError("private store failure")

        monkeypatch.setattr(store, "get_attempt", fail_attempt)
    else:
        list_jobs = store.list_jobs
        failed_status = JobStatus.FAILED if failure == "terminal" else JobStatus.RUNNING

        def fail_list_jobs(**kwargs):
            if kwargs.get("status") == failed_status:
                raise RuntimeError("private store failure")
            return list_jobs(**kwargs)

        monkeypatch.setattr(store, "list_jobs", fail_list_jobs)

    answer = client.get(
        "/umrs/mcp/instances",
        params={"include_terminal": failure == "terminal"},
        headers=ALICE,
    )
    assert code(answer) == (503, "mcp.unavailable")
    assert answer.json() == {"detail": "Job store not available"}
    assert job.job_id not in answer.text
    assert "private store failure" not in answer.text


# ── stop ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("failure", ["lookup", "cancel"])
def test_stop_store_failure_is_typed_unavailable(client, store, monkeypatch, failure) -> None:
    job = store.add("proj-a")

    def fail(*_args, **_kwargs):
        raise RuntimeError("private stop store failure")

    if failure == "lookup":
        monkeypatch.setattr(mcp_api.mcp_instances, "project_instance", fail)
    else:
        monkeypatch.setattr(store, "cancel_job", fail)

    answer = client.delete(f"/umrs/mcp/instances/{job.job_id}", headers=ALICE)

    assert code(answer) == (503, "mcp.unavailable")
    assert answer.json() == {"detail": "Job store not available"}
    assert job.job_id not in answer.text
    assert "private stop store failure" not in answer.text
    assert (store.cancelled, store.restarted, store.retried) == ([], [], [])


def test_stop_returns_typed_unavailable_when_instance_lookup_fails(
    client, store, monkeypatch
) -> None:
    job = store.add("proj-a")
    cancel_calls = []

    def fail_get_job(_job_id):
        raise RuntimeError("private instance lookup failure")

    def record_cancel(*args, **kwargs):
        cancel_calls.append((args, kwargs))
        raise AssertionError("cancel_job must not be called")

    monkeypatch.setattr(store, "get_job", fail_get_job)
    monkeypatch.setattr(store, "cancel_job", record_cancel)

    answer = client.delete(f"/umrs/mcp/instances/{job.job_id}", headers=ALICE)

    assert code(answer) == (503, "mcp.unavailable")
    assert answer.json() == {"detail": "Job store not available"}
    assert cancel_calls == []
    assert "private instance lookup failure" not in answer.text


def test_a_stop_cancels_the_job_through_the_store(client, store) -> None:
    job = store.add("proj-a", user="carol")  # any member of the project may stop it
    answer = client.delete(f"/umrs/mcp/instances/{job.job_id}", headers=ALICE)
    assert answer.status_code == 200
    assert answer.json() == {"status": "stopped", "instance_id": job.job_id}
    assert store.cancelled == [(job.job_id, "mcp_instance_stopped")]
    assert client.get("/umrs/mcp/instances", headers=ALICE).json() == []
    # Stopping it again is the same answer, and no second cancel.
    assert client.delete(f"/umrs/mcp/instances/{job.job_id}", headers=ALICE).status_code == 200
    assert len(store.cancelled) == 1


def test_another_projects_instance_reads_like_an_unknown_id(client, store) -> None:
    foreign = store.add("proj-b")
    refused = client.delete(f"/umrs/mcp/instances/{foreign.job_id}", headers=ALICE)
    unknown = client.delete("/umrs/mcp/instances/job-0000000000", headers=ALICE)
    assert code(refused) == code(unknown) == (404, "mcp.not_found")
    assert refused.text.replace(foreign.job_id, "X") == unknown.text.replace("job-0000000000", "X")
    assert foreign.status == JobStatus.RUNNING and store.cancelled == []


def test_the_route_stops_instances_only(client, store) -> None:
    """Not a second door to cancel any job of the project, or one of this
    project that another site runs."""
    other_kind = store.add("proj-a", job_type=JobType.CLEANUP)
    elsewhere = store.add("proj-a", venue="site-b")
    for job in (other_kind, elsewhere):
        assert client.delete(f"/umrs/mcp/instances/{job.job_id}", headers=ALICE).status_code == 404
    assert store.cancelled == []


def test_an_admin_may_stop_an_instance_of_any_project(client, store) -> None:
    job = store.add("proj-b")
    root = headers("root", "proj-c", admin=True)
    assert client.delete(f"/umrs/mcp/instances/{job.job_id}", headers=root).status_code == 200
    assert job.status == JobStatus.CANCELLED


# ── restart ────────────────────────────────────────────────────────────────


def test_restart_requeues_the_same_project_instance(client, store) -> None:
    job = store.add("proj-a")
    old_attempt = job.active_attempt_id

    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=ALICE)

    assert answer.status_code == 200
    assert answer.json() == {"status": "restarting", "instance_id": job.job_id}
    assert store.restarted == [job.job_id]
    assert (store.cancelled, store.retried) == ([], [])
    assert job.status == JobStatus.QUEUED
    assert job.active_attempt_id is None
    assert store.get_attempt(old_attempt).exit_reason == "cancelled: mcp_restart"
    assert set(answer.json()) == {"status", "instance_id"}


@pytest.mark.parametrize(
    ("job_status", "attempt_status"),
    [
        (JobStatus.RUNNING, AttemptStatus.RUNNING),
        (JobStatus.PLANNED, AttemptStatus.CREATED),
        (JobStatus.QUEUED, AttemptStatus.CREATED),
        (JobStatus.COMPLETED, AttemptStatus.SUCCEEDED),
        (JobStatus.FAILED, AttemptStatus.FAILED),
        (JobStatus.CANCELLED, AttemptStatus.FAILED),
    ],
)
def test_restart_accepts_active_starting_and_terminal_instances(
    client, store, job_status, attempt_status
) -> None:
    job = store.add("proj-a", job_status=job_status, attempt_status=attempt_status)

    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=ALICE)

    assert answer.status_code == 200
    assert answer.json()["status"] == "restarting"
    assert store.restarted == [job.job_id]


def test_repeated_restart_uses_the_store_contract_without_a_duplicate_attempt(
    client, store
) -> None:
    job = store.add("proj-a")
    path = f"/umrs/mcp/instances/{job.job_id}/restart"

    first = client.post(path, headers=ALICE)
    second = client.post(path, headers=ALICE)

    assert first.status_code == second.status_code == 200
    assert store.restarted == [job.job_id, job.job_id]
    assert len(store.attempts) == 1
    assert store.cancelled == []
    assert store.retried == []


@pytest.mark.parametrize(
    ("job_status", "reason", "old_attempt_is_detached"),
    [
        (JobStatus.RUNNING, "running", False),
        (JobStatus.FAILED, "restart_pending", True),
    ],
    ids=("active", "teardown-pending"),
)
def test_restart_pending_returns_typed_conflict_without_requeue(
    client,
    store,
    monkeypatch,
    job_status,
    reason,
    old_attempt_is_detached,
) -> None:
    job = store.add("proj-a", user="alice")
    attempt_id = job.active_attempt_id
    old_attempt = store.get_attempt(attempt_id)
    job.status = job_status
    if old_attempt_is_detached:
        job.active_attempt_id = None
    active_attempt_id = job.active_attempt_id

    def refuse_restart(job_id: str) -> None:
        raise instances.InstanceRestartPending(reason)

    monkeypatch.setattr(store, "restart_mcp_job", refuse_restart)
    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=ALICE)

    assert (code(answer), answer.json()) == (
        (409, "mcp.restart_pending"),
        {
            "detail": "MCP instance restart is already pending; wait for the current "
            "restart to finish before retrying."
        },
    )
    assert all(
        value not in answer.text for value in (reason, job.job_id, attempt_id)
    )
    assert (store.restarted, store.retried, store.cancelled) == ([], [], [])
    assert (job.status, job.active_attempt_id) == (job_status, active_attempt_id)
    assert (old_attempt.status, old_attempt.exit_reason) == (AttemptStatus.RUNNING, None)


def test_restart_hides_unknown_foreign_site_and_non_mcp_ids(client, store) -> None:
    other_project = store.add("proj-b")
    other_site = store.add("proj-a", venue="site-b", port=None)
    non_mcp = store.add("proj-a", job_type=JobType.SOURCE_IMPORT, port=None)

    for instance_id in (
        str(uuid.uuid4()),
        other_project.job_id,
        other_site.job_id,
        non_mcp.job_id,
    ):
        answer = client.post(f"/umrs/mcp/instances/{instance_id}/restart", headers=ALICE)
        assert code(answer) == (404, "mcp.not_found")
    assert store.restarted == []
    assert store.cancelled == []
    assert store.retried == []


def test_restart_requires_verified_identity_and_ignores_a_forged_admin_flag(
    client, store
) -> None:
    job = store.add("proj-a")
    path = f"/umrs/mcp/instances/{job.job_id}/restart"

    assert client.post(path).status_code == 401
    forged = {**ALICE, "X-Verified-Is-Admin": "true"}
    assert client.post(path, headers=forged).status_code == 401
    assert store.restarted == []
    assert job.status == JobStatus.RUNNING


def test_restart_without_a_job_store_is_typed_unavailable(client, monkeypatch) -> None:
    monkeypatch.setattr(jobs_api, "_job_store", None)
    answer = client.post("/umrs/mcp/instances/job-unknown/restart", headers=ALICE)
    assert code(answer) == (503, "mcp.unavailable")


@pytest.mark.parametrize("failure", ["lookup", "restart"])
def test_restart_store_failure_is_typed_unavailable(client, store, monkeypatch, failure) -> None:
    job = store.add("proj-a")

    def fail(*_args, **_kwargs):
        raise RuntimeError("private restart store failure")

    if failure == "lookup":
        monkeypatch.setattr(mcp_api.mcp_instances, "project_instance", fail)
    else:
        monkeypatch.setattr(store, "restart_mcp_job", fail)

    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=ALICE)

    assert code(answer) == (503, "mcp.unavailable")
    assert answer.json() == {"detail": "Job store not available"}
    assert job.job_id not in answer.text
    assert "private restart store failure" not in answer.text
    assert (store.restarted, store.retried, store.cancelled) == ([], [], [])


def test_restart_returns_typed_unavailable_when_instance_lookup_fails(
    client, store, monkeypatch
) -> None:
    job = store.add("proj-a")
    restart_calls = []

    def fail_get_job(_job_id):
        raise RuntimeError("private instance lookup failure")

    def record_restart(*args, **kwargs):
        restart_calls.append((args, kwargs))
        raise AssertionError("restart_mcp_job must not be called")

    monkeypatch.setattr(store, "get_job", fail_get_job)
    monkeypatch.setattr(store, "restart_mcp_job", record_restart)

    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=ALICE)

    assert code(answer) == (503, "mcp.unavailable")
    assert answer.json() == {"detail": "Job store not available"}
    assert restart_calls == []
    assert "private instance lookup failure" not in answer.text


def test_an_admin_restarts_an_instance_of_any_project_at_this_site(client, store) -> None:
    job = store.add("proj-b")
    root = headers("root", "proj-c", admin=True)

    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=root)

    assert answer.status_code == 200
    assert store.restarted == [job.job_id]


def test_admin_restart_audit_names_the_target_project(client, store, monkeypatch) -> None:
    events = []
    monkeypatch.setattr(
        "umrs.api.audit_events.emit_audit",
        lambda event, **kwargs: events.append((event, kwargs)),
    )
    job = store.add("proj-b")
    root = headers("root", "proj-c", admin=True)

    answer = client.post(f"/umrs/mcp/instances/{job.job_id}/restart", headers=root)

    assert answer.status_code == 200
    assert events == [
        (
            "mcp.instance_restarted",
            {
                "actor": "root",
                "project_id": "proj-b",
                "details": {"instance_id": job.job_id},
            },
        )
    ]


# ── the same reads over the real job store (CI's Postgres) ─────────────────


def _db_url() -> str | None:
    env = os.environ
    if env.get("UMRS_TEST_DB_URL") or not env.get("POSTGRES_HOST"):
        return env.get("UMRS_TEST_DB_URL")
    login = f"{env.get('POSTGRES_USER', 'test')}:{env.get('POSTGRES_PASSWORD', 'test')}"
    where = f"{env['POSTGRES_HOST']}:{env.get('POSTGRES_PORT', '5432')}"
    return f"postgresql://{login}@{where}/{env.get('POSTGRES_DB', 'umrs_test')}"


@pytest.fixture
def pg_store():
    from psycopg2.pool import ThreadedConnectionPool
    from umrs.jobs.store import JobStore

    pool = ThreadedConnectionPool(1, 4, _db_url())
    yield JobStore(pool, f"inst-{uuid.uuid4().hex[:8]}", site_name="site-a")
    pool.closeall()


def _started(pg_store, project: str, port: int) -> tuple[str, str]:
    job_id = pg_store.create_job(
        project_id=project,
        user_id="u",
        job_type=JobType.MCP_SERVER,
        spec={"server_id": "mcp-1", "project_id": project, "n": uuid.uuid4().hex},
        max_attempts=2,
    )
    pg_store.enqueue_job(job_id)
    attempt_id = pg_store.create_attempt(job_id, "mcp_server")
    pg_store.mark_attempt_submitted(attempt_id, f"mcp_server|id=mcp-1|instance=127.0.0.1:{port}")
    return job_id, attempt_id


@pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")
def test_the_real_job_store_gives_the_live_attempts_address_until_it_ends(pg_store) -> None:
    project = f"proj-{uuid.uuid4().hex[:8]}"
    job_id, attempt_id = _started(pg_store, project, 41231)
    _started(pg_store, f"proj-{uuid.uuid4().hex[:8]}", 41999)  # another project's

    [listed] = instances.project_instances(pg_store, project)
    assert (listed.instance_id, listed.state, listed.attempt) == (job_id, "running", 1)
    live = instances.live_instance(pg_store, project, "mcp-1")
    assert (live.attempt_id, live.address) == (attempt_id, "127.0.0.1:41231")
    assert instances.still_live(pg_store, live)

    pg_store.cancel_job(instances.project_instance(pg_store, project, job_id).job_id)
    assert not instances.still_live(pg_store, live)
    assert instances.project_instances(pg_store, project) == []
    with pytest.raises(instances.InstanceNotRunning):
        instances.live_instance(pg_store, project, "mcp-1")
