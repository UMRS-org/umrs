"""The step lane keeps a cancel record of each job it had to scancel (ADR-139
D-5): when the scancel was sent, whether Slurm took it, and the state Slurm
reported for the end. The cluster is the fake of ``step_lane_harness``."""

from __future__ import annotations

import pytest
from step_lane_harness import make_cluster, write_step_tree
from test_slurm_step_lifecycle import RUN, _join, _run
from umrs.jobs.cancel_record import Requester, opened
from umrs.server.remote_slurm_step_executor import (
    CANCEL_PENDING,
    STEP_TIMEOUT_METADATA_KEY,
)
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_reaper import JOBS_KEY
from umrs.server.workflow_execution_registry import ExecutionRecord
from umrs.server.workflow_runner import _record_step_job


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return make_cluster(tmp_path, monkeypatch)


@pytest.fixture
def tree(tmp_path):
    return write_step_tree(tmp_path / "bundle")


def _cancelled_run(cluster, tree, **executor) -> list[dict]:
    """Run one step whose job is still running when the run is cancelled;
    the job records the lane wrote that carry a cancel record, in order."""
    seen: list[dict] = []
    polls: list[int] = []
    ex = cluster.executor(**executor)
    ex.bind_run(
        RUN,
        cancelled=lambda: polls.append(1) or len(polls) > 2,
        on_job=lambda _step, facts: seen.append(facts),
    )
    with pytest.raises(StepExecutionError, match="workflow run was cancelled"):
        _run(cluster, tree, ex)
    _join(ex)
    return [facts for facts in seen if facts.get("cancel")]


def _progress(facts: dict) -> tuple:
    cancel = facts["cancel"]
    times = (bool(cancel["acknowledged_at"]), bool(cancel["confirmed_at"]))
    return (cancel["state"], *times, cancel["witness"])


def test_a_cancel_slurm_took_is_acknowledged_until_slurm_reports_the_end(cluster, tree):
    cluster.behave(
        run=False, states=["RUNNING"], cancel_to=["COMPLETING", "COMPLETING", "CANCELLED"]
    )
    first, *_, last = _cancelled_run(cluster, tree)
    assert (first["state"], _progress(first)) == (
        CANCEL_PENDING,
        ("cancel_acknowledged", True, False, None),
    )
    assert (last["state"], _progress(last)) == (
        "CANCELLED",
        ("cancelled", True, True, "CANCELLED"),
    )
    assert last["cancel"]["scheduler_job_id"] == last["job_id"] != ""
    assert last["cancel"]["requested_at"] == first["cancel"]["requested_at"]


def test_a_scancel_slurm_refused_leaves_the_cancel_requested(cluster, tree):
    cluster.behave(run=False, states=["RUNNING"], scancel_rc=1)
    records = _cancelled_run(cluster, tree, cancel_patience=0.3)
    assert {_progress(facts) for facts in records} == {("cancel_requested", False, False, None)}
    assert records[-1]["state"] == CANCEL_PENDING


def test_a_job_that_never_ends_stays_acknowledged(cluster, tree):
    cluster.behave(run=False, states=["RUNNING"], cancel_to=["COMPLETING"])
    records = _cancelled_run(cluster, tree, settle_seconds=0.3)
    assert _progress(records[-1]) == ("cancel_acknowledged", True, False, None)


def test_a_job_that_completed_on_its_own_is_not_recorded_as_cancelled(cluster, tree):
    """It ended between the last poll and the scancel: Slurm reports
    COMPLETED, and that is kept as the witness."""
    cluster.behave(run=False, states=["RUNNING"], cancel_to=["COMPLETED"])
    records = _cancelled_run(cluster, tree)
    assert _progress(records[-1]) == ("cancel_acknowledged", True, True, "COMPLETED")


def test_a_job_nobody_had_to_cancel_has_no_cancel_record(cluster, tree):
    seen: list[dict] = []
    ex = cluster.executor()
    ex.bind_run(RUN, on_job=lambda _step, facts: seen.append(facts))
    _run(cluster, tree, ex, **{STEP_TIMEOUT_METADATA_KEY: 60})
    assert seen and not [facts for facts in seen if "cancel" in facts]


def test_the_reapers_chase_of_a_job_it_knows_only_by_id_records_nothing(cluster):
    """The settle thread then has no job object: no cancel record is made
    up for it."""
    ex = cluster.executor()
    seen: list[dict] = []
    ex.bind_run(RUN, on_job=lambda _step, facts: seen.append(facts))
    ex._settled(None, "CANCELLED", True, True)
    assert seen == []


def test_the_lane_marks_why_it_sent_the_scancel(cluster, tree):
    cluster.behave(run=False, states=["RUNNING"])
    for_run = _cancelled_run(cluster, tree)
    seen: list[dict] = []
    ex = cluster.executor()
    ex.bind_run(RUN, on_job=lambda _step, facts: seen.append(facts))
    with pytest.raises(StepExecutionError, match="deadline"):
        _run(cluster, tree, ex, **{STEP_TIMEOUT_METADATA_KEY: 0.3})
    _join(ex)
    causes = {facts["cancel_cause"] for facts in for_run}
    own = {facts["cancel_cause"] for facts in seen if facts.get("cancel")}
    assert (causes, own) == ({"run_cancelled"}, {"lane"})


def _record() -> ExecutionRecord:
    """A run somebody cancelled; the cancel route kept the request."""
    record = ExecutionRecord(execution_id=RUN, workflow_name="wf", user_id="alice")
    record.cancel_requested = True
    record.cancel_request = opened(Requester("alice", "agent"))
    return record


def _job_facts(cause: str) -> dict:
    sent = opened(scheduler_job_id="41")
    return {"job_id": "41", "workdir": "/w/a", "cancel": sent, "cancel_cause": cause}


def _kept(record: ExecutionRecord) -> dict:
    (job,) = record.steps["s1"].extra[JOBS_KEY].values()
    return job.get("cancel") or {}


def test_the_runner_names_who_asked_for_the_runs_cancel():
    """The time stays the one the lane sent the scancel at."""
    record, facts = _record(), _job_facts("run_cancelled")
    _record_step_job(record, "s1", facts)
    kept = _kept(record)
    assert (kept["requested_by"], kept["actor"], kept["scheduler_job_id"]) == (
        "alice",
        "agent",
        "41",
    )
    assert kept["requested_at"] == facts["cancel"]["requested_at"]


def test_a_scancel_the_lane_sent_on_its_own_names_nobody_after_a_run_cancel():
    """The lane's scancel (a deadline), then somebody cancels the run, then
    the settle thread records the job again: the person did not ask for it."""
    record, facts = _record(), _job_facts("lane")
    _record_step_job(record, "s1", facts)
    _record_step_job(record, "s2", {"job_id": "42", "workdir": "/w/b"})
    assert _kept(record) == facts["cancel"]
    assert "cancel" not in record.steps["s2"].extra[JOBS_KEY]["/w/b"]
