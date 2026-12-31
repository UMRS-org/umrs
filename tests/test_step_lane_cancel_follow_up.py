"""A step job's cancel record still gets its witness when the settle thread
that should have recorded the end is gone (ADR-139 D-5).

The lane's settle thread records the end of a job it cancelled, but only
while it lives: it gives up after ``settle_seconds`` and it dies with the
process. The next pass that sees the job is the reaper's (at boot, and when
an ended run is cancelled again). It read the job's final state and dropped
it, so the record stayed ``cancel_acknowledged`` for good. Through the fake
cluster of ``step_lane_harness``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from step_lane_harness import make_cluster
from test_step_lane_reaper import JOB_NAME, RUN, _facts, _off, _record, _workdir
from umrs.jobs import cancel_record
from umrs.server import remote_slurm_step_executor as rse
from umrs.server import step_reaper
from umrs.server.slurm_step_executor import UNREACHABLE

NOW = datetime.now(timezone.utc)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return make_cluster(tmp_path, monkeypatch)


def _sent(*, accepted: bool = True, ago: timedelta = timedelta(minutes=10)) -> dict:
    """The record the lane left when its scancel was *accepted* or refused."""
    sent = cancel_record.opened(scheduler_job_id="900", requested_at=NOW - ago)
    return cancel_record.advance(sent, acknowledged=accepted, at=NOW - ago)


def _left(cluster, states: list[str], cancel: dict | None, **job: Any):
    """A run whose step left job 900 in *states* with *cancel* as its
    record, as a process that died (or a settle that gave up) leaves it."""
    wd = _workdir(cluster)
    cluster.add_job("900", JOB_NAME, str(wd), states, **job)
    facts = {**_facts(wd, state=rse.CANCEL_PENDING), "cancel_cause": "run_cancelled"}
    if cancel is not None:
        facts["cancel"] = cancel
    return _record(status="cancelled", durable=None, s1=facts), str(wd)


def _kept(record, wd: str) -> tuple:
    """(job state, record state, witness, confirmed) as the run record holds."""
    facts = step_reaper.step_jobs(record.steps["s1"])[wd]
    cancel = facts.get("cancel") or {}
    confirmed = bool(cancel.get("confirmed_at"))
    return (facts["state"], cancel.get("state"), cancel.get("witness"), confirmed)


def _reap(cluster, record) -> None:
    step_reaper.reap_record(_off(cluster), record, for_retry=False)


def test_the_reap_after_a_restart_confirms_a_cancel_slurm_accepted(cluster):
    record, wd = _left(cluster, ["CANCELLED"], _sent())
    _reap(cluster, record)
    assert _kept(record, wd) == ("CANCELLED", "cancelled", "CANCELLED", True)
    assert cluster.calls("scancel") == []


def test_a_job_the_reap_had_to_chase_is_confirmed_when_it_ends(cluster):
    """Still running at the listing: the reap cancels it again and reads its
    state once more after the chase."""
    record, wd = _left(cluster, ["RUNNING"], _sent())
    _reap(cluster, record)
    assert _kept(record, wd) == ("CANCELLED", "cancelled", "CANCELLED", True)


def test_a_job_that_completed_on_its_own_gets_the_witness_and_keeps_its_state(cluster):
    record, wd = _left(cluster, ["COMPLETED"], _sent())
    _reap(cluster, record)
    assert _kept(record, wd) == ("COMPLETED", "cancel_acknowledged", "COMPLETED", True)


def test_a_job_the_scheduler_still_shows_running_stays_acknowledged(cluster):
    """It never leaves COMPLETING: the reap's chase gives up too."""
    record, wd = _left(cluster, ["RUNNING"], _sent(), cancel_to=["COMPLETING"])
    step_reaper.reap_record(
        cluster.executor(enabled=False, image="", settle_seconds=0.3), record, for_retry=False
    )
    assert _kept(record, wd) == (rse.CANCEL_PENDING, "cancel_acknowledged", None, False)


def test_a_refused_scancel_is_never_promoted(cluster):
    """The record is only requested: the reap's own scancel ends the job,
    but nothing says that the recorded cancel did."""
    record, wd = _left(cluster, ["CANCELLED"], _sent(accepted=False))
    _reap(cluster, record)
    assert _kept(record, wd)[1:] == ("cancel_requested", None, False)


def test_a_record_acknowledged_more_than_a_day_ago_is_left_as_it_is(cluster):
    record, wd = _left(cluster, ["CANCELLED"], _sent(ago=timedelta(hours=25)))
    _reap(cluster, record)
    assert _kept(record, wd)[1:] == ("cancel_acknowledged", None, False)


def test_a_job_without_a_cancel_record_gets_none(cluster):
    record, wd = _left(cluster, ["CANCELLED"], None)
    _reap(cluster, record)
    assert "cancel" not in step_reaper.step_jobs(record.steps["s1"])[wd]


def test_a_scheduler_that_does_not_answer_changes_nothing(cluster, monkeypatch):
    """The listing fails and the job's state cannot be read."""
    record, wd = _left(cluster, ["CANCELLED"], _sent())
    cluster.behave(find_rc=1)
    ex = _off(cluster)
    monkeypatch.setattr(ex, "_job_state", lambda _job_id: UNREACHABLE)
    monkeypatch.setattr(ex, "_settle", lambda *_a: False)
    step_reaper.reap_record(ex, record, for_retry=False)
    assert _kept(record, wd) == (rse.CANCEL_PENDING, "cancel_acknowledged", None, False)


def test_a_record_that_cannot_be_written_does_not_stop_the_reap(cluster, monkeypatch):
    record, wd = _left(cluster, ["CANCELLED"], _sent())
    update = record.update_step_entry

    def refuse(step, key, entry, facts):
        if "cancel" in facts:
            raise RuntimeError("store down")
        update(step, key, entry, facts)

    monkeypatch.setattr(record, "update_step_entry", refuse)
    _reap(cluster, record)
    facts = step_reaper.step_jobs(record.steps["s1"])[wd]
    assert (facts["cleaned"], facts["cancel"]["state"]) == (True, "cancel_acknowledged")


def test_a_job_this_process_still_chases_is_left_to_its_settle_thread(cluster):
    record, wd = _left(cluster, ["CANCELLED"], _sent())
    with rse._SETTLING_LOCK:
        rse._SETTLING.add("900")
    try:
        _reap(cluster, record)
    finally:
        with rse._SETTLING_LOCK:
            rse._SETTLING.discard("900")
    assert _kept(record, wd)[1:] == ("cancel_acknowledged", None, False)


def test_the_witness_is_written_to_the_durable_record(cluster):
    """The record a restart reads back holds the confirmed cancel."""
    import json

    from umrs.workflow.pg_registry import (
        DurableExecutionRecord,
        _record_from_payload,
        _record_json,
    )

    plain, wd = _left(cluster, ["CANCELLED"], _sent())
    record = DurableExecutionRecord(execution_id=RUN, workflow_name="w", user_id="alice")
    record.status, record.steps = "cancelled", plain.steps
    stored: list[str] = []
    record._persist_hook = lambda rec: stored.append(_record_json(rec))
    _reap(cluster, record)
    back = _record_from_payload(json.loads(stored[-1]))
    assert _kept(back, wd) == ("CANCELLED", "cancelled", "CANCELLED", True)


def test_a_reaper_that_reports_no_ends_changes_no_record(cluster):
    """A reaper double (and the gated lane) fills nothing in."""
    record, wd = _left(cluster, ["CANCELLED"], _sent())

    class Reaper:
        workdir_root = None

        def reap_step(self, _run, _step, *_facts, **_kw):
            return True

    step_reaper.reap_record(Reaper(), record, for_retry=False)
    assert _kept(record, wd)[1:] == ("cancel_acknowledged", None, False)


@pytest.mark.parametrize(
    ("record", "waits"),
    [
        (_sent(), True),
        (_sent(accepted=False), False),
        (_sent(ago=timedelta(hours=25)), False),
        (cancel_record.advance(_sent(), witness="COMPLETED"), False),
        ({**_sent(), "acknowledged_at": "yesterday"}, False),
        ({**_sent(), "acknowledged_at": (NOW - timedelta(minutes=5)).isoformat()[:19]}, True),
        (None, False),
        (["cancel_acknowledged"], False),
    ],
    ids=["accepted", "refused", "old", "witnessed", "no-time", "naive-time", "none", "a-list"],
)
def test_only_an_accepted_cancel_without_a_witness_waits_for_one(record, waits):
    since = NOW - timedelta(hours=24)
    assert cancel_record.awaits_witness(record, since) is waits
