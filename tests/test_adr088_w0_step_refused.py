"""ADR-088 W0 second tranche: ``step.refused`` telemetry.

Only policy refusals are audited; normal step runtime errors are not converted
into security incidents. Identifiers and reason codes are allowlisted; raw
images, error messages and source paths stay out of the audit stream.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from umrs.api import audit_events
from umrs.api import workflows as workflow_api
from umrs.orchestrator.hpc_identity import HpcAccessRefused
from umrs.security_watch import load_rule_pack
from umrs.server import workflow_runner as wr
from umrs.server.slurm_step_executor import SlurmStepExecutor
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_router import RoutingDecision
from umrs.server.workflow_execution_registry import ExecutionRecord


class _AuditSink:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def write(self, record: dict[str, Any]) -> None:
        self.rows.append(record)

    def events(self, name: str = "step.refused") -> list[dict[str, Any]]:
        return [row for row in self.rows if row["event"] == name]


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> _AuditSink:
    sink = _AuditSink()
    monkeypatch.setattr(audit_events, "_audit_store", sink)
    return sink


def _record() -> ExecutionRecord:
    return ExecutionRecord(
        execution_id="wf-run1",
        workflow_name="research-flow",
        user_id="alice",
        params={"project_id": "opossum"},
        durable_job_id="job-run1",
        intent_id="intent-1",
    )


def test_schema_redacts_content_and_default_rule_exists(audit: _AuditSink) -> None:
    from umrs.audit.security_events import emit_security

    emit_security(
        "step.refused",
        actor="alice",
        project_id="opossum",
        execution_id="wf-run1",
        job_id="job-run1",
        workflow_name="research-flow",
        step="extract",
        stage="run",
        reason="lane_unavailable",
        raw_error="private raw error and prompt",
        image="not-secret.invalid/image",
    )
    (row,) = audit.events()
    assert row["outcome"] == "denied"
    assert row["actor"] == "alice"
    assert row["project_id"] == "opossum"
    assert row["details"]["reason"] == "lane_unavailable"
    assert row["details"]["step"] == "extract"
    assert "private raw error" not in json.dumps(row)
    assert "not-secret.invalid/image" not in json.dumps(row)


def test_default_rule_detects_step_refusals() -> None:
    pack = load_rule_pack()
    assert pack.rules_version == "2026.12.02-scanner-zap"
    rule = pack.get("step-refusal-burst")
    assert rule is not None
    assert rule.events == ("step.refused",)
    assert rule.group_by == "details.workflow_name"


def test_settle_before_run_emits_one_lane_refusal(
    audit: _AuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        wr, "_workflow_executor_name", lambda *_args, **_kwargs: (None, wr._NO_HPC_LANE)
    )
    monkeypatch.setattr(wr, "_emit_workflow_metric", lambda *_args: None)
    monkeypatch.setattr(wr, "_reap_step_jobs", lambda *_args, **_kwargs: None)
    settled, worker = wr._settle_before_run(
        _record(), {"steps": [{"name": "s1"}]}, [{}], None, None
    )
    assert settled is True and worker is None
    (event,) = audit.events()
    assert event["details"] | {"security_schema": "1", "dropped_keys": 0} == {
        "execution_id": "wf-run1",
        "job_id": "job-run1",
        "workflow_name": "research-flow",
        "stage": "run",
        "reason": "lane_unavailable",
        "security_schema": "1",
        "dropped_keys": 0,
    }


def test_disallowed_step_image_emits_only_reason_code(
    audit: _AuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _record()
    monkeypatch.setattr(wr, "_lane_for", lambda executor, _spec: executor)
    monkeypatch.setattr(wr, "_validate_step_entrypoint", lambda _spec, _source_path: None)
    monkeypatch.setattr(
        wr,
        "_resolve_step_decision",
        lambda **_kwargs: (RoutingDecision(resolved_via="routing_error"), None),
    )
    monkeypatch.setattr(
        wr,
        "_apply_routing_overrides",
        lambda _spec, _decision: ("not-secret.invalid/image", None),
    )
    monkeypatch.setenv("UMRS_STEP_ALLOWED_IMAGES", "")
    monkeypatch.setenv("UMRS_STEP_IMAGE", "")
    result = wr._execute_step(
        {"name": "s1", "entrypoint": "steps.extract:Extract", "config": {}},
        wave_index=0,
        record=record,
        router=SimpleNamespace(),
        project_id=None,
        user_id=None,
        parent_results_snapshot={},
        parent_results={},
        routing_log={},
        affinity_state={},
        s3_client=wr._InMemoryS3Client(record),
        bucket="unit-test",
        state_lock=threading.Lock(),
        executor=SimpleNamespace(name="slurm"),
        source_path=None,
        verified_project="opossum",
    )
    assert result[1] is None
    (event,) = audit.events()
    assert (event["details"]["reason"], event["details"]["stage"]) == ("image_not_allowed", "run")
    assert event["details"]["step"] == "s1"
    assert "not-secret.invalid/image" not in json.dumps(event)


def test_plan_lane_refusal_uses_canonical_name_for_aggregation(
    audit: _AuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        workflow_api,
        "_workflow_run_context",
        lambda *_args, **_kwargs: (None, {"execution_mode": "in_process"}, None),
    )
    monkeypatch.setattr(
        "umrs.workflow_plans.quote_workflow",
        lambda *_args, **_kwargs: SimpleNamespace(refusal="lane closed", steps=()),
    )
    resolved = workflow_api._ResolvedTrigger(
        user_id="alice",
        params={"project_id": "opossum"},
        entry={"name": "research-flow", "version": "1.0"},
        is_admin=False,
        identity_verified=True,
    )
    for requested_name in ("research-flow@1.0", "research-flow"):
        with pytest.raises(HTTPException):
            workflow_api._quote_resolved(requested_name, resolved)
    events = audit.events()
    assert len(events) == 2
    for event in events:
        assert event["details"]["workflow_name"] == "research-flow"
        assert "execution_id" not in event["details"]
        assert event["details"]["stage"] == "plan"
        assert event["details"]["reason"] == "lane_unavailable"


def test_unknown_internal_reason_is_explicit_other_without_free_text(
    audit: _AuditSink,
) -> None:
    from umrs.audit.step_events import emit_step_refusal

    private_reason = "private implementation detail that is not a reason code"
    emit_step_refusal(
        reason=private_reason,
        stage="run",
        actor="alice",
        workflow_name="research-flow",
    )
    (event,) = audit.events()
    assert event["details"]["reason"] == "other"
    assert private_reason not in json.dumps(event)


def test_central_admission_does_not_audit_operational_errors(
    audit: _AuditSink,
) -> None:
    from umrs.server.workflow_registry_handler import _audit_run_refusal

    refused = json.dumps(
        {
            "status": "error",
            "code": "hpcaccess.ledger_unavailable",
            "message": "private database detail",
        }
    )
    _audit_run_refusal(
        refused,
        target=SimpleNamespace(entry={"name": "research-flow"}),
        client_id="alice",
        verified_project="opossum",
    )
    assert audit.events() == []


def test_hpc_identity_refusal_keeps_stable_reason_code(
    audit: _AuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*args: Any, **kwargs: Any) -> Any:
        raise HpcAccessRefused("project_not_allowed", "rccs", "private detail")

    monkeypatch.setattr("umrs.server.hpc_user_work.workflow_user_work_identity", refused)
    resolved = workflow_api._ResolvedTrigger(
        user_id="alice",
        params={"project_id": "opossum"},
        entry={"name": "research-flow"},
        is_admin=False,
        identity_verified=True,
    )
    with pytest.raises(HTTPException):
        workflow_api._refuse_hpc_user_work({}, "source", resolved)
    (event,) = audit.events()
    assert event["details"]["reason"] == "project_not_allowed"
    assert event["details"]["workflow_name"] == "research-flow"
    assert "private detail" not in json.dumps(event)


def test_audit_store_failure_does_not_change_refusal(
    audit: _AuditSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingStore:
        def write(self, _record: dict[str, Any]) -> None:
            raise RuntimeError("synthetic audit outage")

    monkeypatch.setattr(audit_events, "_audit_store", FailingStore())
    monkeypatch.setattr(
        wr, "_workflow_executor_name", lambda *_args, **_kwargs: (None, wr._NO_HPC_LANE)
    )
    monkeypatch.setattr(wr, "_emit_workflow_metric", lambda *_args: None)
    monkeypatch.setattr(wr, "_reap_step_jobs", lambda *_args, **_kwargs: None)
    record = _record()
    settled, worker = wr._settle_before_run(record, {"steps": [{}]}, [{}], None, None)
    assert settled is True and worker is None
    assert record.status == "failed"
    assert audit.events() == []


def test_lane_without_gated_path_refuses_once_and_audits_once(audit: _AuditSink) -> None:
    record = _record()
    executor = object.__new__(SlurmStepExecutor)
    with pytest.raises(StepExecutionError):
        wr._require_gated_lane(executor, record)
    (event,) = audit.events()
    assert event["details"]["reason"] == "lane_not_gated"
    assert event["details"]["stage"] == "run"
    assert event["details"]["workflow_name"] == "research-flow"
