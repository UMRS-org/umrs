"""A cleanup job removes an endpoint only for someone who may manage it.

``CleanupBackend.submit_job`` tears down whatever endpoint ``spec.job_id``
resolves to and has no caller to check. Before this guard both submit seams
(JOB_SUBMIT over ZMQ, POST /umrs/jobs) queued a cleanup job for any
authenticated caller, so one user removed another's endpoint by naming its
job id: an owner-base one (ADR-122 D-4) as well as a project's.

Admission now allows it for an admin, for the endpoint's owner, and on a
project-base row for a caller of the owning project (``may_manage`` plus the
project rule the deprovision route applies). Every other target reads the
same, whether it exists or not. The server's own cleanup after a cancelled
provision job does not pass admission and keeps working.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.jobs.adapters import CleanupBackend
from umrs.jobs.models import (
    AttemptStatus,
    Job,
    JobAttempt,
    JobStatus,
    JobType,
    RestartPolicy,
)
from umrs.jobs.store import InvalidTransitionError, JobNotFoundError
from umrs.orchestrator import endpoint_registry
from umrs.orchestrator.endpoint_registry import EndpointRegistry
from umrs.server.job_tracking_handler import DurableJobCommandBackend

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "cleanup-ownership-secret"
OWNER_ROW = "ep-owner-base"
PROJECT_ROW = "ep-project-base"
UNKNOWN = "ep-no-such"
NOW = datetime.now(timezone.utc)


class _Store:
    """The slice of JobStore both submit seams and the cancel path use."""

    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.attempts: dict[str, list[JobAttempt]] = {}
        self.enqueued: list[str] = []

    def create_job(self, project_id, user_id, job_type, spec, **_kwargs):
        job_id = f"job-{len(self.jobs) + 1:03d}"
        self.jobs[job_id] = Job(
            job_id=job_id,
            project_id=project_id,
            user_id=user_id,
            job_type=job_type,
            spec=spec,
            idempotency_key=job_id,
            status=JobStatus.PLANNED,
            restart_policy=RestartPolicy.NEVER,
            created_at=NOW,
            updated_at=NOW,
        )
        self.attempts[job_id] = []
        return job_id

    def create_fan_out_graph(self, parent_job_type, parent_spec, children, **kwargs):
        for child in children:
            self.create_job(job_type=JobType(child["job_type"]), spec=child["spec"], **kwargs)
        return self.create_job(job_type=parent_job_type, spec=parent_spec, **kwargs)

    def enqueue_job(self, job_id):
        self.enqueued.append(job_id)

    def get_job(self, job_id):
        if job_id not in self.jobs:
            raise JobNotFoundError(f"Job not found: {job_id}")
        return self.jobs[job_id]

    def get_attempts_for_job(self, job_id):
        return self.attempts[job_id]

    def cancel_job(self, job_id, **_kwargs):
        if self.jobs[job_id].status == JobStatus.COMPLETED:
            raise InvalidTransitionError(f"Cannot cancel job {job_id}")
        self.jobs[job_id].status = JobStatus.CANCELLED

    def cleanup_specs(self) -> list[dict]:
        """(target, job_id) of every queued cleanup job, as a spec dict."""
        return [
            {key: job.spec[key] for key in ("target", "job_id") if key in job.spec}
            for job in self.jobs.values()
            if job.job_type == JobType.CLEANUP
        ]

    def add_provision_job(self, user: str, backend_ref: str) -> str:
        """A completed endpoint_provision job whose endpoint is *backend_ref*."""
        job_id = self.create_job("proj-a", user, JobType.ENDPOINT_PROVISION, {})
        self.jobs[job_id].status = JobStatus.COMPLETED
        self.attempts[job_id].append(
            JobAttempt(
                attempt_id=f"att-{job_id}",
                job_id=job_id,
                attempt_no=1,
                backend="slurm",
                backend_ref=backend_ref,
                status=AttemptStatus.SUCCEEDED,
                created_at=NOW,
            )
        )
        return job_id


def _add_row(registry: EndpointRegistry, job_id: str, **metadata: str) -> None:
    registry.register(
        project_id="proj-a",
        model="own-model",
        job_id=job_id,
        host="node-1",
        port=4000,
        backend="slurm-remote",
        metadata={"owner_id": "alice", **metadata},
    )


@pytest.fixture
def registry(monkeypatch):
    """alice's two endpoints in proj-a: one owner-base, one project-base."""
    reg = EndpointRegistry()
    _add_row(reg, OWNER_ROW, access_base="owner")
    _add_row(reg, PROJECT_ROW)
    monkeypatch.setattr(endpoint_registry, "get_registry", lambda: reg)
    return reg


@pytest.fixture
def store():
    return _Store()


def _zmq_submit(store, user, project, target, *, admin=False) -> dict:
    payload = {
        "project_id": project,
        "job_type": "cleanup",
        "spec": {"target": "endpoint", "job_id": target},
    }
    backend = DurableJobCommandBackend(store)
    return json.loads(backend.submit(user, json.dumps(payload), is_admin=admin))


REFUSED = [
    pytest.param("bob", "proj-a", OWNER_ROW, id="owner-base-same-project"),
    pytest.param("mallory", "proj-b", OWNER_ROW, id="owner-base-other-project"),
    pytest.param("mallory", "proj-b", PROJECT_ROW, id="project-base-other-project"),
    pytest.param("mallory", "proj-b", UNKNOWN, id="unknown-target"),
    pytest.param("alice", "proj-a", UNKNOWN, id="unknown-target-owner"),
]
ALLOWED = [
    pytest.param("alice", "proj-a", OWNER_ROW, False, id="owner-of-owner-base"),
    pytest.param("alice", "proj-a", PROJECT_ROW, False, id="owner-of-project-base"),
    pytest.param("alice", "proj-z", PROJECT_ROW, False, id="owner-from-other-project"),
    pytest.param("bob", "proj-a", PROJECT_ROW, False, id="project-manager"),
    pytest.param("ops", "proj-z", OWNER_ROW, True, id="admin"),
    pytest.param("ops", "proj-z", UNKNOWN, True, id="admin-unknown-target"),
]


@pytest.mark.parametrize(("user", "project", "target"), REFUSED)
def test_zmq_refuses_a_cleanup_of_an_endpoint_the_caller_may_not_manage(
    registry, store, user, project, target
):
    out = _zmq_submit(store, user, project, target)

    assert out["status"] == "error"
    assert store.jobs == {} and store.enqueued == []
    assert registry.get_by_job_id(OWNER_ROW) and registry.get_by_job_id(PROJECT_ROW)


@pytest.mark.parametrize(("user", "project", "target", "admin"), ALLOWED)
def test_zmq_queues_a_cleanup_for_a_manager(registry, store, user, project, target, admin):
    out = _zmq_submit(store, user, project, target, admin=admin)

    assert out["status"] == "ok", out
    assert store.cleanup_specs() == [{"target": "endpoint", "job_id": target}]


def test_the_refusal_is_the_same_for_a_foreign_and_a_missing_endpoint(registry, store):
    """No probe for which job ids exist, and nothing about the owner."""
    foreign = _zmq_submit(store, "mallory", "proj-b", OWNER_ROW)["message"]
    project_row = _zmq_submit(store, "mallory", "proj-b", PROJECT_ROW)["message"]
    missing = _zmq_submit(store, "mallory", "proj-b", UNKNOWN)["message"]

    assert foreign == project_row == missing
    assert "alice" not in foreign and "proj-a" not in foreign
    assert OWNER_ROW not in foreign and "owner" not in foreign


@pytest.mark.parametrize(
    ("user", "status"), [("bob", "error"), ("alice", "ok")], ids=["other", "owner"]
)
def test_a_provision_job_id_is_judged_by_the_endpoint_it_resolves_to(registry, store, user, status):
    """``spec.job_id`` may name the durable provision job (the backend then
    removes its latest backend reference): the same rule, on that row."""
    provision_job = store.add_provision_job("alice", OWNER_ROW)

    out = _zmq_submit(store, user, "proj-a", provision_job)

    assert out["status"] == status
    assert len(store.cleanup_specs()) == (1 if status == "ok" else 0)


def test_a_registry_that_cannot_be_read_refuses_like_a_missing_endpoint(
    registry, store, monkeypatch
):
    missing = _zmq_submit(store, "alice", "proj-a", UNKNOWN)

    def _broken():
        raise RuntimeError("registry backend down: dsn=postgres://secret")

    monkeypatch.setattr(endpoint_registry, "get_registry", _broken)
    out = _zmq_submit(store, "alice", "proj-a", OWNER_ROW)

    assert out == missing
    assert store.jobs == {}


# ── POST /umrs/jobs ─────────────────────────────────────────────────────


def _signed(user: str, project: str, admin: bool = False) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, admin),
    }


@pytest.fixture
def rest(monkeypatch, store):
    from umrs.api.jobs import get_job_store
    from umrs.api.jobs import router as jobs_router

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setattr(store, "_get_conn", None, raising=False)  # no catalog autopin
    app = FastAPI()
    app.include_router(jobs_router)
    app.dependency_overrides[get_job_store] = lambda: store
    return TestClient(app)


def _body(user: str, project: str, target: str, fan_out: bool) -> dict:
    cleanup = {"target": "endpoint", "job_id": target}
    body = {
        "project_id": project,
        "user_id": user,
        "job_type": "cleanup",
        "spec": {} if fan_out else cleanup,
        "enqueue_immediately": False,
    }
    if fan_out:  # a parent that names nothing; the child names the endpoint
        body["fan_out_jobs"] = [{"name": "c", "job_type": "cleanup", "spec": cleanup}]
    return body


@pytest.mark.parametrize("fan_out", [False, True], ids=["parent", "fan-out-child"])
@pytest.mark.parametrize("target", [OWNER_ROW, PROJECT_ROW, UNKNOWN])
def test_rest_refuses_a_cleanup_from_outside_the_project(registry, store, rest, target, fan_out):
    r = rest.post(
        "/umrs/jobs",
        json=_body("mallory", "proj-b", target, fan_out),
        headers=_signed("mallory", "proj-b"),
    )

    assert r.status_code == 403, r.text
    assert "alice" not in r.text and "proj-a" not in r.text
    assert store.jobs == {}


def test_rest_refuses_a_project_member_on_an_owner_base_endpoint(registry, store, rest):
    r = rest.post(
        "/umrs/jobs",
        json=_body("bob", "proj-a", OWNER_ROW, False),
        headers=_signed("bob", "proj-a"),
    )

    assert r.status_code == 403, r.text
    assert store.jobs == {}


@pytest.mark.parametrize("fan_out", [False, True], ids=["parent", "fan-out-child"])
@pytest.mark.parametrize(
    ("user", "project", "target", "admin"),
    [
        pytest.param("alice", "proj-a", OWNER_ROW, False, id="owner"),
        pytest.param("bob", "proj-a", PROJECT_ROW, False, id="project-manager"),
        pytest.param("ops", "proj-z", OWNER_ROW, True, id="admin"),
    ],
)
def test_rest_accepts_a_cleanup_from_a_manager(
    registry, store, rest, user, project, target, admin, fan_out
):
    r = rest.post(
        "/umrs/jobs",
        json=_body(user, project, target, fan_out),
        headers=_signed(user, project, admin),
    )

    assert r.status_code == 201, r.text
    assert {"target": "endpoint", "job_id": target} in store.cleanup_specs()
    assert len(store.jobs) == (2 if fan_out else 1)


# ── the server's own cleanup ────────────────────────────────────────────


def test_cancelling_an_own_completed_provision_job_still_queues_its_cleanup(store, monkeypatch):
    """JOB_CANCEL of a completed provision job creates the cleanup job in
    process (``_submit_endpoint_cleanup``), after the ownership check on the
    job itself: it never reads the registry and is not a client submit."""

    def _unread():
        raise AssertionError("the internal cleanup path does not pass admission")

    monkeypatch.setattr(endpoint_registry, "get_registry", _unread)
    provision_job = store.add_provision_job("alice", OWNER_ROW)
    backend = DurableJobCommandBackend(store)

    out = json.loads(backend.cancel("alice", json.dumps({"job_id": provision_job})))

    assert out["status"] == "ok", out
    assert store.cleanup_specs() == [{"target": "endpoint", "job_id": provision_job}]
    assert store.enqueued == [out["job"]["job_id"]]


def test_cancelling_another_users_provision_job_queues_no_cleanup(store):
    provision_job = store.add_provision_job("alice", OWNER_ROW)
    backend = DurableJobCommandBackend(store)

    out = json.loads(backend.cancel("mallory", json.dumps({"job_id": provision_job})))

    assert out["status"] == "error"
    assert store.cleanup_specs() == []


def test_a_queued_cleanup_job_is_run_without_a_caller_check(registry, store):
    """The backend runs what admission (or the server) queued: a system
    cleanup job needs no caller identity to remove its endpoint."""
    provision_job = store.add_provision_job("alice", OWNER_ROW)
    job_id = store.create_job(
        "proj-a",
        "alice",
        JobType.CLEANUP,
        {"target": "endpoint", "job_id": provision_job},
    )
    attempt = JobAttempt(
        attempt_id="att-cleanup",
        job_id=job_id,
        attempt_no=1,
        backend="cleanup",
        status=AttemptStatus.CREATED,
        created_at=NOW,
    )
    orchestrator = AsyncMock()
    backend = CleanupBackend(
        orchestrator,
        registry,
        get_job_with_attempts=lambda j: (store.jobs[j], store.attempts[j]),
    )

    asyncio.run(backend.submit_job(store.jobs[job_id], attempt))

    orchestrator.cleanup.assert_awaited_once_with(OWNER_ROW, force=False)
    assert registry.get_by_job_id(OWNER_ROW) is None
    assert registry.get_by_job_id(PROJECT_ROW) is not None
