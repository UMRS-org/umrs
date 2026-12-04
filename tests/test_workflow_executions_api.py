"""Tests for the new workflow execution status / cancel HTTP routes."""

from __future__ import annotations

import importlib
from datetime import datetime
from datetime import timezone as _tz

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.workflows import router
from umrs.jobs.models import Job, JobStatus, JobType, RestartPolicy
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)

jobs_api = importlib.import_module("umrs.api.jobs")


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def _registry():
    reset_execution_registry_for_tests()
    yield
    reset_execution_registry_for_tests()


class FakeJobStore:
    def __init__(self, job):
        self.job = job
        self.cancelled = False

    def get_job(self, job_id):
        if job_id != self.job.job_id:
            raise KeyError(job_id)
        return self.job

    def list_jobs(self, project_id=None, status=None, job_type=None, limit=1000, offset=0):
        jobs = [self.job]
        if project_id is not None:
            jobs = [job for job in jobs if job.project_id == project_id]
        if status is not None:
            jobs = [job for job in jobs if job.status == status]
        if job_type is not None:
            jobs = [job for job in jobs if job.job_type == job_type]
        return jobs[offset : offset + limit]

    def cancel_job(self, job_id, reason="user_cancelled"):
        self.cancelled = True
        self.job.status = JobStatus.CANCELLED


def _workflow_job(status=JobStatus.QUEUED):
    return Job(
        job_id="job-001",
        project_id="project-a",
        user_id="alice",
        job_type=JobType.WORKFLOW_RUN,
        spec={
            "workflow_name": "wf",
            "execution_id": "wf-durable",
            "params": {"project_id": "project-a"},
        },
        idempotency_key="idem",
        status=status,
        restart_policy=RestartPolicy.ON_CRASH,
        created_at=datetime.now(_tz.utc),
        updated_at=datetime.now(_tz.utc),
        last_state_change_at=datetime.now(_tz.utc),
    )


def _auth_headers(user: str = "alice", project: str = "project-a") -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
    }


def test_executions_status_404_for_unknown(client):
    response = client.get(
        "/umrs/workflows/executions/does-not-exist",
        headers=_auth_headers(),
    )
    assert response.status_code == 404


def test_executions_status_returns_record(client):
    registry = get_execution_registry()
    record = registry.create(
        workflow_name="wf",
        user_id="alice",
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )

    response = client.get(
        f"/umrs/workflows/executions/{record.execution_id}",
        headers=_auth_headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["execution"]["execution_id"] == record.execution_id
    assert body["execution"]["status"] == "submitted"


def test_executions_results_includes_artifacts(client):
    registry = get_execution_registry()
    record = registry.create(
        workflow_name="wf",
        user_id="alice",
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )
    # Pretend a step produced an artifact.
    record.results.setdefault("blobs", {})["wf-runner/foo.json"] = b"{}"
    record.add_artifact("wf-runner/foo.json")
    record.update(status="succeeded", progress=1.0)

    response = client.get(
        f"/umrs/workflows/executions/{record.execution_id}/results",
        headers=_auth_headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["execution_status"] == "succeeded"
    assert body["artifacts"][0]["key"] == "wf-runner/foo.json"
    assert body["artifacts"][0]["size_bytes"] == 2


def test_cancel_marks_submitted_record_as_cancelled(client):
    registry = get_execution_registry()
    record = registry.create(
        workflow_name="wf",
        user_id="alice",
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )
    response = client.post(
        f"/umrs/workflows/executions/{record.execution_id}/cancel",
        headers=_auth_headers(),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["execution"]["status"] == "cancelled"


def test_cancel_unknown_returns_404(client):
    response = client.post(
        "/umrs/workflows/executions/does-not-exist/cancel",
        headers=_auth_headers(),
    )
    assert response.status_code == 404


def test_status_falls_back_to_durable_workflow_job(client, monkeypatch):
    store = FakeJobStore(_workflow_job())
    monkeypatch.setattr(jobs_api, "_job_store", store)

    response = client.get(
        "/umrs/workflows/executions/wf-durable",
        headers=_auth_headers(),
    )

    assert response.status_code == 200
    execution = response.json()["execution"]
    assert execution["execution_id"] == "wf-durable"
    assert execution["status"] == "submitted"
    assert execution["durable_job_id"] == "job-001"


def test_cancel_falls_back_to_durable_workflow_job(client, monkeypatch):
    store = FakeJobStore(_workflow_job())
    monkeypatch.setattr(jobs_api, "_job_store", store)

    response = client.post(
        "/umrs/workflows/executions/wf-durable/cancel",
        headers=_auth_headers(),
    )

    assert response.status_code == 200
    assert store.cancelled is True
    assert response.json()["execution"]["status"] == "cancelled"


# ── slice 5a: the run's serving status ────────────────────────────────────


@pytest.fixture
def endpoints(monkeypatch):
    from umrs.orchestrator.endpoint_registry import EndpointRegistry

    reg = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: reg)
    return reg


def _serving_record(endpoints):
    from umrs.orchestrator.endpoint_registry import EndpointStatus

    record = get_execution_registry().create(
        workflow_name="wf",
        user_id="alice",
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )
    endpoints.register(
        project_id="project-a",
        model="sam3.1",
        job_id="ep-7f3a",
        host="node-7.internal",
        port=4111,
        backend="slurm",
        ttl_sec=0,
        metadata={"owner_id": "alice", "started_by_run": record.execution_id},
    )
    endpoints.get_by_job_id("ep-7f3a").status = EndpointStatus.READY
    record.results.update(
        {
            "_serving_plan": {"seg": {"model": "sam3.1", "requires": ["vision"]}},
            "_routing": {
                "seg": {
                    "resolved_via": "registry_capability",
                    "endpoint_id": "ep-7f3a",
                    "api_base": "http://node-7.internal:4111/v1",
                }
            },
        }
    )
    return record


def test_status_carries_serving(client, endpoints):
    record = _serving_record(endpoints)

    response = client.get(
        f"/umrs/workflows/executions/{record.execution_id}", headers=_auth_headers()
    )

    assert response.status_code == 200
    serving = response.json()["execution"]["serving"]
    assert serving["v"] == 1 and serving["run_terminal"] is False
    (row,) = serving["endpoints"]
    assert (row["key"], row["job_id"], row["origin"], row["visibility"], row["status"]) == (
        "e1",
        "ep-7f3a",
        "started",
        "full",
        "ready",
    )
    assert serving["steps"] == {"seg": {"endpoint": "e1", "phase": "routed"}}
    assert "node-7" not in response.text


def test_job_only_payload_serving_unavailable(client, monkeypatch):
    monkeypatch.setattr(jobs_api, "_job_store", FakeJobStore(_workflow_job()))

    response = client.get("/umrs/workflows/executions/wf-durable", headers=_auth_headers())

    assert response.status_code == 200
    assert response.json()["execution"]["serving"] == {
        "v": 1,
        "unavailable": "record_not_in_memory",
    }


def test_cancel_payload_has_no_serving(client, endpoints, monkeypatch):
    """Guard: only the status routes carry ``serving``."""
    record = _serving_record(endpoints)
    response = client.post(
        f"/umrs/workflows/executions/{record.execution_id}/cancel", headers=_auth_headers()
    )
    assert response.status_code == 200 and "serving" not in response.json()["execution"]

    monkeypatch.setattr(jobs_api, "_job_store", FakeJobStore(_workflow_job()))
    response = client.post("/umrs/workflows/executions/wf-durable/cancel", headers=_auth_headers())
    assert response.status_code == 200 and "serving" not in response.json()["execution"]
