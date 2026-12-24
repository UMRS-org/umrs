"""HTTPS reads of bounded workflow execution-registry error records."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.workflows import router
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)

from umrs_protocol.handshake_hmac import sign_claims


@pytest.fixture(autouse=True)
def _registry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", "test-secret")
    reset_execution_registry_for_tests()
    yield
    reset_execution_registry_for_tests()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _auth_headers(
    user: str = "alice", project: str = "project-a", admin: bool = False
) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims("test-secret", user, project, admin),
    }


def _record(*, user: str = "alice", provenance: str = "gateway_verified"):
    return get_execution_registry().create(
        workflow_name="wf",
        user_id=user,
        params={"project_id": "project-a"},
        identity_provenance=provenance,
    )


def _errors_url(execution_id: str) -> str:
    return f"/umrs/workflows/executions/{execution_id}/errors"


def test_workflow_errors_route_returns_bounded_error_records(client):
    record = _record()
    record.status = "failed"
    record.error = "workflow failed"
    record.finished_at = 1_700_000_000.0
    record.set_step(
        "extract", status="failed", error="extract failed", finished_at=1_700_000_001.0
    )

    response = client.get(_errors_url(record.execution_id), headers=_auth_headers())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["execution"] == record.to_dict()
    assert body["count"] == 2
    assert body["error_logs"] == [
        {
            "timestamp": "2023-11-14T22:13:20",
            "level": "ERROR",
            "source": "workflow",
            "message": "workflow failed",
        },
        {
            "timestamp": "2023-11-14T22:13:21",
            "level": "ERROR",
            "source": "step:extract",
            "message": "extract failed",
        },
    ]


def test_workflow_errors_route_uses_zmq_timestamp_fallbacks(client):
    record = _record()
    record.submitted_at = 1_600_000_000.0
    record.error = "workflow failed"
    record.set_step(
        "started",
        status="failed",
        error="started step failed",
        started_at=1_650_000_000.0,
    )
    record.set_step("unstarted", status="failed", error="unstarted step failed")

    response = client.get(_errors_url(record.execution_id), headers=_auth_headers())

    assert response.status_code == 200, response.text
    assert [
        (entry["source"], entry["timestamp"]) for entry in response.json()["error_logs"]
    ] == [
        (
            "workflow",
            datetime.fromtimestamp(1_600_000_000.0, timezone.utc)
            .replace(tzinfo=None)
            .isoformat(),
        ),
        (
            "step:started",
            datetime.fromtimestamp(1_650_000_000.0, timezone.utc)
            .replace(tzinfo=None)
            .isoformat(),
        ),
        (
            "step:unstarted",
            datetime.fromtimestamp(1_600_000_000.0, timezone.utc)
            .replace(tzinfo=None)
            .isoformat(),
        ),
    ]


def _record_with_55_step_errors():
    record = _record()
    record.status = "failed"
    for index in range(55):
        record.set_step(
            f"step-{index}", status="failed", error=f"step {index} failed"
        )
    return record


def test_workflow_errors_route_preserves_default_tail(client):
    record = _record_with_55_step_errors()

    response = client.get(_errors_url(record.execution_id), headers=_auth_headers())

    assert response.status_code == 200, response.text
    assert response.json()["count"] == 50
    assert [entry["message"] for entry in response.json()["error_logs"]] == [
        f"step {index} failed" for index in range(5, 55)
    ]


def test_workflow_errors_route_accepts_positive_tail_override(client):
    record = _record_with_55_step_errors()

    response = client.get(
        _errors_url(record.execution_id), params={"tail": 2}, headers=_auth_headers()
    )

    assert response.status_code == 200, response.text
    assert response.json()["count"] == 2
    assert [entry["message"] for entry in response.json()["error_logs"]] == [
        "step 53 failed",
        "step 54 failed",
    ]


def test_workflow_errors_route_rejects_non_positive_tail(client):
    record = _record()

    response = client.get(
        _errors_url(record.execution_id), params={"tail": 0}, headers=_auth_headers()
    )

    assert response.status_code == 422


def test_workflow_errors_route_returns_404_for_absent_execution(client):
    response = client.get(_errors_url("wf-missing"), headers=_auth_headers())

    assert response.status_code == 404
    assert response.headers["x-platform-error-code"] == "workflowauth.not_found"


def test_workflow_errors_route_returns_403_for_foreign_execution(client):
    record = _record()

    response = client.get(
        _errors_url(record.execution_id),
        headers=_auth_headers(user="bob", project="project-b"),
    )

    assert response.status_code == 403
    assert response.headers["x-platform-error-code"] == "workflowauth.forbidden"


def test_workflow_errors_route_fails_closed_for_unverified_provenance(client):
    record = _record(provenance="unverified")

    response = client.get(_errors_url(record.execution_id), headers=_auth_headers())

    assert response.status_code == 403
    assert response.headers["x-platform-error-code"] == "workflowauth.forbidden"
