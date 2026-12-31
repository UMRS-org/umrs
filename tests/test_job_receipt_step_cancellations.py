"""The receipt of a cancelled workflow run shows the cancel record of each
Slurm job of its steps (ADR-139 D-5, D-6).

Before this slice the receipt showed the run's own record only: whether the
scheduler took the cancel of a step's job, and what ended that job, was in
the run's execution record and in no receipt. The records are read from that
execution record; these tests put it into a registry of their own and take
it away again.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_job_receipt import BOB, _client
from test_job_receipt_attribution import (
    CANCELLED_AT,
    FORBIDDEN,
    _ended,
    _leaks,
    _notes,
    _record,
    _row,
    _Rows,
    _shown,
)
from umrs.api import job_receipt as receipt_api
from umrs.jobs import cancel_record
from umrs.jobs.models import Job, JobStatus, JobType
from umrs.server import workflow_execution_registry as registry_module
from umrs.server.step_reaper import record_step_job
from umrs.server.workflow_execution_registry import (
    ExecutionRecord,
    WorkflowExecutionRegistry,
)

RUN = "wf-0123456789ab"
HOST, NODE, LOGIN, _TOKEN = FORBIDDEN
WORKDIR = f"/lustre/{LOGIN}/steps"


def _run_job(status: JobStatus = JobStatus.CANCELLED, **spec: Any) -> Job:
    job = _row(JobType.WORKFLOW_RUN, {"execution_id": RUN, **spec}, key="idem-1")
    job.status, job.last_state_change_at = status, CANCELLED_AT
    return job


def _step_record(job_id: str, state: str) -> dict[str, Any]:
    """The record the lane keeps for a job it sent a scancel for."""
    sent = cancel_record.opened(scheduler_job_id=job_id, requested_at=CANCELLED_AT)
    if state == cancel_record.REQUESTED:
        return sent
    sent = cancel_record.advance(sent, acknowledged=True, at=CANCELLED_AT)
    witness = "CANCELLED" if state == cancel_record.CANCELLED else None
    return cancel_record.advance(sent, witness=witness, at=CANCELLED_AT)


def _facts(job_id: str, state: str | None, cause: str = "run_cancelled") -> dict[str, Any]:
    """A step job's recorded facts, with everything of the cluster the lane
    keeps beside the cancel record."""
    facts = {
        "job_id": job_id,
        "workdir": f"{WORKDIR}/{job_id}",
        "job_name": f"umrs-step-{job_id}",
        "state": "CANCELLED",
        "site_login": LOGIN,
        "transport": f"gated:{HOST}:{LOGIN}",
        "allocation": {"nodes": [NODE], "host": HOST},
    }
    if state is not None:
        facts.update(cancel=_step_record(job_id, state), cancel_cause=cause)
    return facts


def _run_record(*jobs: tuple[str, dict[str, Any]], durable: str | None = None):
    record = ExecutionRecord(
        execution_id=RUN, workflow_name="wf", user_id="alice", status="cancelled"
    )
    record.durable_job_id = durable
    for step, facts in jobs:
        record_step_job(record, step, facts)
    return record


@pytest.fixture
def registry(monkeypatch):
    """The process's execution registry, empty."""
    held = WorkflowExecutionRegistry()
    monkeypatch.setattr(registry_module, "get_execution_registry", lambda: held)
    return held


def _keep(registry, record) -> None:
    with registry._lock:
        registry._put_locked(record)


def _body(job: Job | None = None) -> dict[str, Any]:
    attempt = _ended({"cancel": _record(cancel_record.REQUESTED)})
    return _shown(job or _run_job(), attempt)


def _listed(body: dict[str, Any]) -> list[tuple]:
    rows = body["step_cancellations"]
    return [(r["step"], r["scheduler_job_id"], r["state"], r["cause"]) for r in rows]


def test_a_cancelled_run_lists_each_step_job_once(registry):
    """Two attempts of one step, a job of another the lane cancelled on its
    own, and a job nobody had to cancel, which has no record to show."""
    record = _run_record(
        ("fit", _facts("41", "cancelled")),
        ("fit", _facts("42", "cancel_acknowledged")),
        ("score", _facts("43", "cancel_requested", cause="lane")),
        ("report", _facts("44", None)),
        durable="job-row000000001",
    )
    _keep(registry, record)
    body = _body()
    assert _listed(body) == [
        ("fit", "41", "cancelled", "run_cancelled"),
        ("fit", "42", "cancel_acknowledged", "run_cancelled"),
        ("score", "43", "cancel_requested", "lane"),
    ]
    assert (body["cancellation"]["state"], _notes(body, "cancellation")) == (
        "cancel_requested",
        [],
    )


def test_a_step_job_shows_its_witness_and_its_three_times(registry):
    _keep(registry, _run_record(("fit", _facts("41", "cancelled"))))
    (shown,) = _body()["step_cancellations"]
    at = CANCELLED_AT.isoformat()
    assert shown == {
        "step": "fit",
        "scheduler_job_id": "41",
        "state": "cancelled",
        "witness": "CANCELLED",
        "requested_at": at,
        "acknowledged_at": at,
        "confirmed_at": at,
        "cause": "run_cancelled",
    }


def test_a_run_with_no_step_jobs_lists_none(registry):
    _keep(registry, _run_record())
    body = _body()
    assert (body["step_cancellations"], _notes(body, "cancellation")) == ([], [])


def test_a_record_lost_at_a_restart_is_named_and_the_receipt_still_served(registry):
    """The registry holds nothing under the run's id any more."""
    body = _body()
    (note,) = _notes(body, "cancellation")
    assert (body["step_cancellations"], body["cancellation"]["state"]) == (
        [],
        "cancel_requested",
    )
    assert "not found or could not be read" in note and "restart" in note


class _Broken:
    def get(self, _execution_id: str) -> None:
        raise RuntimeError(f"connection to {HOST} refused")


def _no_registry():
    raise RuntimeError("no provider")


@pytest.mark.parametrize("broken", [lambda: _Broken(), _no_registry], ids=["get", "registry"])
def test_a_registry_that_cannot_be_read_costs_only_the_step_records(monkeypatch, broken):
    monkeypatch.setattr(registry_module, "get_execution_registry", broken)
    body = _body()
    assert (body["step_cancellations"], _notes(body, "cancellation")) == ([], ["RuntimeError"])
    assert (body["cancellation"]["state"], _leaks(body)) == ("cancel_requested", ([], set()))


@pytest.mark.parametrize(
    "job",
    [
        lambda: _run_job(JobStatus.COMPLETED),
        lambda: _run_job(JobStatus.FAILED),
        lambda: _row(JobType.HPC_SCRIPT, {"execution_id": RUN}, key="idem-1"),
    ],
    ids=["completed-run", "failed-run", "a-script"],
)
def test_a_job_that_is_no_cancelled_run_shows_nothing_new(monkeypatch, job):
    """The registry is not even asked: it would raise here."""
    monkeypatch.setattr(registry_module, "get_execution_registry", _no_registry)
    body = _shown(job())
    assert (body["step_cancellations"], _notes(body, "cancellation")) == ([], [])


def test_a_cancelled_script_is_not_looked_up_as_a_run(monkeypatch):
    monkeypatch.setattr(registry_module, "get_execution_registry", _no_registry)
    job = _row(JobType.HPC_SCRIPT, {"execution_id": RUN}, key="idem-1")
    job.status, job.last_state_change_at = JobStatus.CANCELLED, CANCELLED_AT
    body = _shown(job, _ended({"cancel": _record(cancel_record.CANCELLED)}))
    assert (body["step_cancellations"], body["cancellation"]["state"]) == ([], "cancelled")


def test_a_run_that_names_no_execution_says_so(registry):
    job = _run_job()
    job.spec = {}
    body = _body(job)
    (note,) = _notes(body, "cancellation")
    assert (body["step_cancellations"], "names no execution" in note) == ([], True)


def test_the_record_of_another_job_is_not_shown(registry):
    _keep(registry, _run_record(("fit", _facts("41", "cancelled")), durable="job-other"))
    body = _body()
    (note,) = _notes(body, "cancellation")
    assert (body["step_cancellations"], "belongs to another job" in note) == ([], True)


def test_another_users_receipt_of_a_cancelled_run_stays_a_404(registry):
    _keep(registry, _run_record(("fit", _facts("41", "cancelled"))))
    job = _run_job()
    answer = _client(_Rows(job), BOB).get(f"/umrs/jobs/{job.job_id}/receipt")
    assert (answer.status_code, "step_cancellations" in answer.text) == (404, False)


def test_no_workdir_host_login_or_node_reaches_the_receipt(registry):
    """The stored facts hold all of them, and a record whose fields were
    filled with them: only fields of the form the lane writes are served."""
    odd = _facts("42", "cancelled")
    odd["cancel"].update(
        witness=f"CANCELLED on {NODE}",
        scheduler_job_id=f"42@{HOST}",
        requested_at=WORKDIR,
        acknowledged_at={"host": HOST},
        nodelist=NODE,
    )
    odd["cancel_cause"] = f"asked by {LOGIN}"
    _keep(registry, _run_record(("fit", _facts("41", "cancelled")), ("fit", odd)))
    body = _body()
    plain, hidden = body["step_cancellations"]
    assert (_leaks(body), WORKDIR in json.dumps(body)) == (([], set()), False)
    assert (plain["scheduler_job_id"], plain["witness"]) == ("41", "CANCELLED")
    assert hidden == {
        "step": "fit",
        "scheduler_job_id": None,
        "state": "cancelled",
        "witness": None,
        "requested_at": None,
        "acknowledged_at": None,
        "confirmed_at": CANCELLED_AT.isoformat(),
        "cause": None,
    }


@pytest.mark.parametrize("state", [None, 7, "done", ["cancelled"]])
def test_a_step_record_without_a_known_state_is_not_listed(registry, state):
    odd = _facts("42", "cancelled")
    odd["cancel"]["state"] = state
    _keep(registry, _run_record(("fit", odd), ("fit", {**_facts("43", None), "cancel": "x"})))
    assert _body()["step_cancellations"] == []


def test_the_list_is_capped_and_says_how_many_there_are(registry):
    jobs = [("fit", _facts(str(100 + n), "cancelled")) for n in range(53)]
    _keep(registry, _run_record(*jobs))
    body = _body()
    ids = [row["scheduler_job_id"] for row in body["step_cancellations"]]
    said = ["53 step jobs have a cancel record; the first 50 are shown"]
    assert (ids, _notes(body, "cancellation")) == ([str(100 + n) for n in range(50)], said)


def test_a_long_step_name_is_cut(registry):
    _keep(registry, _run_record(("s" * 300, _facts("41", "cancelled"))))
    assert _body()["step_cancellations"][0]["step"] == "s" * receipt_api.STEP_NAME_LIMIT


def test_a_record_kept_in_the_database_is_read_after_a_restart(monkeypatch):
    """A registry that starts empty, as after a restart, reads the row the
    earlier process wrote."""
    from umrs.workflow.pg_registry import PgWorkflowExecutionRegistry, _record_json

    row = json.loads(_record_json(_run_record(("fit", _facts("41", "cancelled")))))

    class Restarted(PgWorkflowExecutionRegistry):
        def _fetch(self, execution_id: str) -> dict[str, Any] | None:
            return {"record_json": row} if execution_id == RUN else None

    held = Restarted(db_pool=None)
    monkeypatch.setattr(registry_module, "get_execution_registry", lambda: held)
    body = _body()
    assert (_listed(body), _notes(body, "cancellation")) == (
        [("fit", "41", "cancelled", "run_cancelled")],
        [],
    )
