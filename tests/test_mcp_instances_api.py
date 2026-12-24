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


# ── stop ───────────────────────────────────────────────────────────────────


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
