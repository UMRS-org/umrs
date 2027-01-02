"""Client-hosted plan runs expire only after a silent current-attempt lease."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from umrs.jobs.execution_trace_store import ExecutionTraceStore, TraceRecord
from umrs.jobs.research_loop_backend import (
    CLIENT_HOSTED_DETAIL,
    CLIENT_LEASE_EXPIRED,
    ResearchLoopStatusChecker,
)

START = datetime(2027, 1, 2, tzinfo=timezone.utc)
EXPIRED = START + timedelta(days=1, seconds=1)


class _TraceStore:
    def __init__(self, traces=(), error=None):
        self.traces = traces
        self.error = error

    def get_traces_for_job(self, job_id):
        assert job_id == "job-1"
        if self.error is not None:
            raise self.error
        return self.traces


def _attempt(*, started_at=START, created_at=START, status_detail=None):
    return SimpleNamespace(
        attempt_id="attempt-1",
        job_id="job-1",
        started_at=started_at,
        created_at=created_at,
        status_detail=status_detail,
    )


def _trace(
    attempt_id,
    created_at,
    *,
    step_type="plan_agent",
    output=None,
    status="succeeded",
):
    # This is the journal envelope written by plan_run_records.append_record.
    kind = {"plan_agent": "agent", "plan_gate": "gate"}[step_type]
    record = {
        "call_key": "call-1",
        "kind": kind,
        "ok": True,
        "output": {"status": "completed"} if output is None else output,
    }
    return TraceRecord(
        trace_id=f"trace-{attempt_id}-{step_type}",
        job_id="job-1",
        step_name="step",
        step_type=step_type,
        attempt_id=attempt_id,
        status=status,
        outputs_snapshot={"format": "r4.plan.journal/1", "record": json.dumps(record)},
        created_at=created_at,
    )


def _check(attempt, *, traces=(), now=EXPIRED, hosting="client", store=None):
    checker = ResearchLoopStatusChecker(trace_store=store or _TraceStore(traces), clock=lambda: now)
    job = SimpleNamespace(spec={"hosting": hosting})
    return asyncio.run(checker.check_status(attempt, job))


def test_silent_client_fails_after_24_hours():
    result = _check(_attempt())

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED == "client_lease_expired"


def test_recent_journal_report_keeps_the_legacy_running_result():
    report = _trace("attempt-1", EXPIRED - timedelta(seconds=1))

    result = _check(_attempt(), traces=[report])

    assert result.status == "running"
    assert result.status_detail == CLIENT_HOSTED_DETAIL


@pytest.mark.parametrize("gate_status", ["awaiting_decision", "awaiting_user", "awaiting_approval"])
def test_latest_current_attempt_awaiting_gate_never_expires(gate_status):
    gate = _trace("attempt-1", START, step_type="plan_gate", output={"status": gate_status})

    result = _check(_attempt(), traces=[gate])

    assert result.status == "running"


@pytest.mark.parametrize(
    ("later_type", "later_output"),
    [("plan_gate", {"status": "completed"}), ("plan_agent", {"status": "succeeded"})],
)
def test_a_later_report_removes_the_gate_exemption(later_type, later_output):
    waiting = _trace(
        "attempt-1",
        START - timedelta(hours=1),
        step_type="plan_gate",
        output={"status": "awaiting_decision"},
    )
    later = _trace(
        "attempt-1",
        START,
        step_type=later_type,
        output=later_output,
    )

    result = _check(_attempt(), traces=[waiting, later])

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_stale_status_detail_does_not_preserve_a_completed_gate():
    completed = _trace("attempt-1", START, step_type="plan_gate", output={"status": "completed"})
    attempt = _attempt(status_detail="client-hosted plan run: awaiting_decision at gate")

    result = _check(attempt, traces=[completed])

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_other_attempts_can_neither_extend_nor_suppress_the_lease():
    current = _trace("attempt-1", START)
    recent_other = _trace("attempt-2", EXPIRED)
    waiting_other = _trace(
        "attempt-2",
        EXPIRED,
        step_type="plan_gate",
        output={"status": "awaiting_user"},
    )

    result = _check(_attempt(), traces=[recent_other, waiting_other, current])

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_no_trace_uses_started_at_instead_of_a_later_created_at():
    attempt = _attempt(started_at=START, created_at=EXPIRED)

    result = _check(attempt)

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_no_trace_falls_back_to_created_at():
    attempt = _attempt(started_at=None, created_at=START)

    result = _check(attempt)

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_no_trace_and_no_usable_attempt_timestamp_preserves_running():
    result = _check(_attempt(started_at=None, created_at=None))

    assert result.status == "running"
    assert result.status_detail == CLIENT_HOSTED_DETAIL


def test_trace_lookup_failure_degrades_to_running():
    store = _TraceStore(error=RuntimeError("trace lookup unavailable"))

    result = _check(_attempt(), store=store)

    assert result.status == "running"
    assert result.status_detail == CLIENT_HOSTED_DETAIL


def test_durable_store_lookup_failure_degrades_to_running(monkeypatch):
    store = ExecutionTraceStore(db_url="postgresql://example.invalid/umrs")
    assert store.db_enabled

    def fail_lookup(_job_id):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(store, "_db_get_traces_for_job", fail_lookup)

    result = _check(_attempt(), store=store)

    assert result.status == "running"
    assert result.status_detail == CLIENT_HOSTED_DETAIL


def test_durable_store_without_a_driver_degrades_to_running():
    store = ExecutionTraceStore(db_url="postgresql://example.invalid/umrs")
    store._psycopg2 = None

    result = _check(_attempt(), store=store)

    assert result.status == "running"
    assert result.status_detail == CLIENT_HOSTED_DETAIL


def test_equal_timestamp_trace_id_breaks_the_latest_record_tie():
    waiting = _trace(
        "attempt-1",
        START,
        step_type="plan_gate",
        output={"status": "awaiting_decision"},
    )
    completed = _trace(
        "attempt-1",
        START,
        step_type="plan_gate",
        output={"status": "completed"},
    )
    waiting.trace_id = "trace-a"
    completed.trace_id = "trace-z"

    result = _check(_attempt(), traces=[waiting, completed])

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_completed_gate_output_overrides_a_stale_record_status():
    trace = _trace(
        "attempt-1",
        START,
        step_type="plan_gate",
        output={"status": "completed"},
    )
    record = json.loads(trace.outputs_snapshot["record"])
    record["status"] = "awaiting_decision"
    trace.outputs_snapshot["record"] = json.dumps(record)

    result = _check(_attempt(), traces=[trace])

    assert result.status == "failed"
    assert result.exit_reason == CLIENT_LEASE_EXPIRED


def test_venue_hosted_run_does_not_read_client_traces():
    store = _TraceStore(error=AssertionError("venue run must not read client traces"))

    result = _check(_attempt(), hosting="venue", store=store)

    assert result.status == "running"
