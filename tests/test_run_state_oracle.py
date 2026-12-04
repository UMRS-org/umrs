"""The run-state oracle and release hook the janitor gets at boot (ADR-123 slice 2).

The orchestrator never imports server code: the sidecar hands the janitor
:func:`run_state_oracle.run_state` (is the run dispatch behind a lease still
running?) and :func:`run_state_oracle.audit_release`.
"""

from __future__ import annotations

import types
from typing import Any

import pytest
from umrs.orchestrator.run_release_pass import RunState
from umrs.orchestrator.run_release_store import ReleaseRow
from umrs.server import run_state_oracle as oracle
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)


@pytest.fixture(autouse=True)
def fresh_registry():
    reset_execution_registry_for_tests()
    yield
    reset_execution_registry_for_tests()


def _record(execution_id: str = "wf-1", **fields: Any) -> Any:
    record = get_execution_registry().create(
        workflow_name="w", user_id="u", execution_id=execution_id
    )
    record.update(**fields)
    return record


class _JobStore:
    def __init__(self, jobs: dict[str, str]) -> None:
        self.jobs = jobs

    def get_job(self, job_id: str) -> Any:
        from umrs.jobs.store import JobNotFoundError

        if job_id not in self.jobs:
            raise JobNotFoundError(job_id)
        return types.SimpleNamespace(status=self.jobs[job_id])


def test_unknown_run_is_unknown():
    assert oracle.run_state("wf-missing", "t") is RunState.UNKNOWN


def test_running_record_without_durable_job_is_active():
    record = _record(status="running")
    assert oracle.run_state("wf-1", record.dispatch_token) is RunState.ACTIVE


def test_ended_record_is_terminal():
    record = _record(status="failed")
    assert oracle.run_state("wf-1", record.dispatch_token) is RunState.TERMINAL


def test_a_replaced_dispatch_lease_is_terminal():
    old = _record(status="running")
    new = _record(status="running")  # a durable re-dispatch of the same id

    assert oracle.run_state("wf-1", old.dispatch_token) is RunState.TERMINAL
    assert oracle.run_state("wf-1", new.dispatch_token) is RunState.ACTIVE


def test_the_live_dispatch_is_followed_from_a_superseded_record(monkeypatch):
    old = _record(status="running")
    new = _record(status="running")
    monkeypatch.setattr(get_execution_registry(), "get", lambda _eid: old)

    assert old.superseded_by is new
    assert oracle.run_state("wf-1", new.dispatch_token) is RunState.ACTIVE


@pytest.mark.parametrize(
    ("jobs", "expected"),
    [
        ({"dj-1": "failed"}, RunState.TERMINAL),  # abandoned: the job ended
        ({"dj-1": "cancelled"}, RunState.TERMINAL),
        ({"dj-1": "running"}, RunState.ACTIVE),
        ({}, RunState.UNKNOWN),  # the store does not know the job
    ],
)
def test_running_record_follows_its_durable_job(jobs, expected, monkeypatch):
    monkeypatch.setattr("umrs.server.step_reaper.durable_job_store", lambda: _JobStore(jobs))
    record = _record(status="running", durable_job_id="dj-1")

    assert oracle.run_state("wf-1", record.dispatch_token) is expected


def test_no_job_store_counts_the_run_active(monkeypatch):
    monkeypatch.setattr("umrs.server.step_reaper.durable_job_store", lambda: None)
    record = _record(status="running", durable_job_id="dj-1")

    assert oracle.run_state("wf-1", record.dispatch_token) is RunState.ACTIVE


def test_a_lookup_error_is_unknown(monkeypatch):
    def broken(_eid: str) -> Any:
        raise RuntimeError("db down")

    monkeypatch.setattr(get_execution_registry(), "get", broken)

    assert oracle.run_state("wf-1", "t") is RunState.UNKNOWN


def _release_row() -> ReleaseRow:
    return ReleaseRow("j1", "wf-1", "t", "alice", "proj-a", "releasing")


def test_audit_release_records_the_release_and_governance(monkeypatch):
    audits: list[tuple[str, dict[str, Any]]] = []
    deleted: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        "umrs.api.audit_events.emit_audit", lambda event, **kw: audits.append((event, kw))
    )
    monkeypatch.setattr(
        "umrs.api.governance.record_resource_deleted",
        lambda kind, rid, project_id="": deleted.append((kind, rid, project_id)),
    )

    oracle.audit_release(_release_row(), "gone")
    oracle.audit_release(_release_row(), "cancellation-unachieved")

    assert [event for event, _ in audits] == [
        "endpoint.released_with_run",
        "endpoint.release_unachieved",
    ]
    assert audits[0][1]["details"] == {
        "execution_id": "wf-1",
        "job_id": "j1",
        "owner_id": "alice",
        "project_id": "proj-a",
        "outcome": "gone",
    }
    assert deleted == [("endpoints", "j1", "proj-a")]


def test_sidecar_wires_the_oracle_into_the_janitor(monkeypatch):
    from fastapi.testclient import TestClient
    from umrs.orchestrator.janitor import Janitor
    from umrs.server.http_sidecar import _create_app

    janitor = Janitor(registry=object(), backend=object())  # type: ignore[arg-type]
    monkeypatch.setattr("umrs.orchestrator.janitor.get_janitor", lambda: janitor)
    monkeypatch.setattr("umrs.orchestrator.janitor.start_janitor", lambda: None)
    monkeypatch.setattr("umrs.orchestrator.janitor.stop_janitor", lambda: None)
    monkeypatch.setattr("umrs.server.http_sidecar._start_durable_runtime", lambda: None)

    with TestClient(_create_app()):
        pass

    assert janitor._run_state is oracle.run_state
    assert janitor._release_hook is oracle.audit_release
