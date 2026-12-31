"""Tests for the new workflow execution status / cancel HTTP routes."""

from __future__ import annotations

import importlib
from dataclasses import replace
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
    def __init__(self, job, children=()):
        self.job = job
        self.children = {child.job_id: child for child in children}
        self.cancelled = False

    def get_job(self, job_id):
        if job_id != self.job.job_id:
            raise KeyError(job_id)
        return self.job

    def get_jobs_batch(self, job_ids):
        return {
            job_id: self.children[job_id] for job_id in job_ids if job_id in self.children
        }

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

    #: Set by a test whose job has attempts: the cancel record is kept there.
    attempts: list | None = None

    def get_attempts_for_jobs(self, job_ids):
        if self.attempts is None:
            raise NotImplementedError("this store has no attempts")
        return dict.fromkeys(job_ids, self.attempts)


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


def test_recorded_chunked_parent_status_includes_chunks(client, monkeypatch):
    parent = replace(
        _workflow_job(JobStatus.RUNNING),
        fan_out_child_job_ids=["job-chunk-0", "job-chunk-1"],
    )
    children = [
        replace(
            parent,
            job_id=f"job-chunk-{index}",
            status=status,
            spec={
                "execution_id": f"wf-chunk-{index}",
                "batch": {"index": index},
                "params": {
                    "_input_manifest": {
                        "items": list(range(index + 1)),
                        "digest": f"digest-{index}",
                    }
                },
            },
            fan_out_child_job_ids=[],
        )
        for index, status in enumerate((JobStatus.COMPLETED, JobStatus.FAILED))
    ]
    monkeypatch.setattr(jobs_api, "_job_store", FakeJobStore(parent, children))
    get_execution_registry().create(
        "wf",
        "alice",
        execution_id="wf-durable",
        durable_job_id=parent.job_id,
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )

    response = client.get(
        "/umrs/workflows/executions/wf-durable",
        headers=_auth_headers(),
    )

    assert response.status_code == 200
    execution = response.json()["execution"]
    assert execution["chunks"] == [
        {
            "index": 0,
            "execution_id": "wf-chunk-0",
            "durable_job_id": "job-chunk-0",
            "status": "succeeded",
            "items": 1,
            "input_manifest_digest": "digest-0",
        },
        {
            "index": 1,
            "execution_id": "wf-chunk-1",
            "durable_job_id": "job-chunk-1",
            "status": "failed",
            "items": 2,
            "input_manifest_digest": "digest-1",
        },
    ]
    assert execution["progress"] == 0.5
    assert execution["error"] == "1 of 2 chunks failed: wf-chunk-1"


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


# ── the cancel answer says how far the cancel is (ADR-139 D-5) ─────────────


def _cancel(client, execution_id: str, **headers: str) -> dict:
    response = client.post(
        f"/umrs/workflows/executions/{execution_id}/cancel",
        headers={**_auth_headers(), **headers},
    )
    assert response.status_code == 200, response.text
    return response.json()["execution"]


def _run_record(status: str = "running"):
    record = get_execution_registry().create(
        workflow_name="wf",
        user_id="alice",
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )
    if status != "submitted":
        record.update(status=status, started_at=1.0)
    return record


def test_a_run_that_never_started_is_cancelled_at_once(client):
    record = _run_record("submitted")
    execution = _cancel(client, record.execution_id)
    assert (execution["status"], execution["cancel_state"]) == ("cancelled", "cancelled")


def test_the_cancel_of_a_running_run_is_only_requested(client):
    record = _run_record()
    execution = _cancel(client, record.execution_id, **{"x-umrs-actor": "agent"})
    asked = record.cancel_request
    assert (execution["cancel_requested"], execution["cancel_state"]) == (
        True,
        "cancel_requested",
    )
    assert (asked["requested_by"], asked["actor"], asked["state"]) == (
        "alice",
        "agent",
        "cancel_requested",
    )


def test_a_run_that_had_ended_has_no_cancel_state(client):
    record = _run_record("succeeded")
    execution = _cancel(client, record.execution_id)
    assert (execution["status"], "cancel_state" in execution) == ("succeeded", False)
    assert getattr(record, "cancel_request", None) is None


@pytest.mark.parametrize(
    ("job", "cancel_state"),
    [
        ({"job_id": "41", "state": "CANCEL_PENDING"}, "cancel_requested"),
        (
            {"job_id": "41", "cancel": {"state": "cancel_acknowledged"}},
            "cancel_acknowledged",
        ),
        ({"job_id": "41", "cancel": {"state": "cancelled"}}, "cancelled"),
        ({"job_id": "41", "state": "COMPLETED"}, "cancelled"),
        ({"job_id": "", "state": "", "cleaned": True}, "cancelled"),
        ({"job_id": "", "state": ""}, "cancel_requested"),
    ],
    ids=[
        "left running",
        "acknowledged",
        "confirmed",
        "ended before",
        "not submitted",
        "sbatch outcome unknown",
    ],
)
def test_a_stopped_run_is_as_far_as_its_least_advanced_step_job(
    client, job, cancel_state
):
    """The runner marks the run cancelled without waiting for Slurm: the
    answer follows what is recorded of the step jobs."""
    record = _run_record()
    _cancel(client, record.execution_id)
    record.update_step_entry("s1", "slurm_jobs", "/w/a", job)
    record.update_step_entry("s1", "slurm_jobs", "/w/b", {"job_id": "40", "state": "FAILED"})
    record.update(status="cancelled")
    assert _cancel(client, record.execution_id)["cancel_state"] == cancel_state


def _status(client, execution_id: str) -> dict:
    response = client.get(
        f"/umrs/workflows/executions/{execution_id}", headers=_auth_headers()
    )
    assert response.status_code == 200, response.text
    return response.json()["execution"]


def test_the_status_of_a_run_says_how_far_its_cancel_got(client):
    """The status read follows the same records as the cancel answer, so a
    step job confirmed after the answer shows there."""
    record = _run_record()
    before = "cancel_state" in _status(client, record.execution_id)
    _cancel(client, record.execution_id)
    states = [_status(client, record.execution_id)["cancel_state"]]
    for state in ("cancel_acknowledged", "cancelled"):
        job = {"job_id": "41", "cancel": {"state": state}}
        record.update_step_entry("s1", "slurm_jobs", "/w/a", job)
        record.update(status="cancelled")
        states.append(_status(client, record.execution_id)["cancel_state"])
    assert (before, states) == (
        False,
        ["cancel_requested", "cancel_acknowledged", "cancelled"],
    )


def test_the_status_of_a_run_that_ended_on_its_own_has_no_cancel_state(client):
    record = _run_record("succeeded")
    assert "cancel_state" not in _status(client, record.execution_id)


@pytest.mark.parametrize(
    ("attempts", "cancel_state"),
    [([], "cancelled"), (None, "cancel_requested")],
    ids=["no attempt", "unreadable"],
)
def test_a_run_known_only_by_its_durable_job(client, monkeypatch, attempts, cancel_state):
    store = FakeJobStore(_workflow_job())
    store.attempts = attempts
    monkeypatch.setattr(jobs_api, "_job_store", store)
    assert _cancel(client, "wf-durable")["cancel_state"] == cancel_state
    assert "cancel_state" not in _cancel(client, "wf-durable")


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


def _diagnostic_record():
    record = get_execution_registry().create(
        workflow_name="wf",
        user_id="alice",
        params={"project_id": "project-a"},
        identity_provenance="gateway_verified",
    )
    record.submitted_at = 1_700_000_000.0
    record.started_at = 1_700_000_001.0
    record.finished_at = 1_700_000_005.0
    record.status = "failed"
    record.error = "workflow failed"
    record.set_step(
        "extract",
        status="failed",
        started_at=1_700_000_002.0,
        finished_at=1_700_000_004.0,
        error="extract failed",
    )
    record.set_step(
        "publish",
        status="succeeded",
        started_at=1_700_000_003.0,
        finished_at=1_700_000_006.0,
    )
    return record


def test_execution_errors_route_returns_workflow_and_step_errors(client):
    record = _diagnostic_record()

    response = client.get(
        f"/umrs/workflows/executions/{record.execution_id}/errors",
        headers=_auth_headers(),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["execution"]["execution_id"] == record.execution_id
    assert body["error_logs"] == [
        {
            "timestamp": "2023-11-14T22:13:25",
            "level": "ERROR",
            "source": "workflow",
            "message": "workflow failed",
        },
        {
            "timestamp": "2023-11-14T22:13:24",
            "level": "ERROR",
            "source": "step:extract",
            "message": "extract failed",
        },
    ]
    assert body["count"] == 2


def test_execution_logs_route_returns_bounded_logs(client):
    record = _diagnostic_record()
    url = f"/umrs/workflows/executions/{record.execution_id}/logs"

    response = client.get(url, params={"tail": 3}, headers=_auth_headers())

    assert response.status_code == 200
    body = response.json()
    assert body["execution"]["execution_id"] == record.execution_id
    assert body["logs"] == [
        {
            "timestamp": "2023-11-14T22:13:24",
            "level": "ERROR",
            "source": "step:extract",
            "message": "Step 'extract' failed: extract failed",
        },
        {
            "timestamp": "2023-11-14T22:13:25",
            "level": "ERROR",
            "source": "workflow",
            "message": "Workflow finished with status 'failed'",
        },
        {
            "timestamp": "2023-11-14T22:13:26",
            "level": "INFO",
            "source": "step:publish",
            "message": "Step 'publish' succeeded",
        },
    ]
    assert body["count"] == 3
    assert client.get(url, params={"tail": 0}, headers=_auth_headers()).status_code == 422


@pytest.mark.parametrize("diagnostic", ["errors", "logs"])
def test_execution_diagnostics_preserve_status_authorization(client, diagnostic):
    missing = client.get(
        f"/umrs/workflows/executions/wf-missing/{diagnostic}", headers=_auth_headers()
    )
    assert missing.status_code == 404

    record = _diagnostic_record()
    url = f"/umrs/workflows/executions/{record.execution_id}/{diagnostic}"
    foreign = client.get(url, headers=_auth_headers(user="bob", project="project-b"))
    assert foreign.status_code == 403

    shared = client.get(url, headers=_auth_headers(user="bob", project="project-a"))
    status = client.get(
        f"/umrs/workflows/executions/{record.execution_id}",
        headers=_auth_headers(user="bob", project="project-a"),
    )
    assert shared.status_code == status.status_code == 403

    member = client.get(url, headers=_auth_headers())
    assert member.status_code == 200


@pytest.mark.parametrize(
    ("diagnostic", "collection"), [("errors", "error_logs"), ("logs", "logs")]
)
def test_execution_diagnostics_job_only_return_empty_collections(
    client, monkeypatch, diagnostic, collection
):
    monkeypatch.setattr(jobs_api, "_job_store", FakeJobStore(_workflow_job()))

    response = client.get(
        f"/umrs/workflows/executions/wf-durable/{diagnostic}", headers=_auth_headers()
    )

    assert response.status_code == 200
    body = response.json()
    assert body["execution"]["execution_id"] == "wf-durable"
    assert body[collection] == []
    assert body["count"] == 0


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
