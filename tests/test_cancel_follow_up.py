"""A cancel that Slurm accepted is confirmed later (ADR-139 D-5): the monitor
asks accounting again about the records that stayed acknowledged, and the
read of a job says how far its cancel got. Slurm and the store are fakes."""

from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_cancel_record import ALICE, AT, _attempt, _earlier, _job, _progress, _Store
from test_hpc_script_cancel_pg import _Slurm
from umrs.jobs import hpc_script, hpc_script_cancel
from umrs.jobs.cancel_record import advance, opened
from umrs.jobs.hpc_script_cancel import FOLLOW_UP_MAX_AGE, follow_up
from umrs.jobs.models import Job, JobAttempt, JobStatus, JobType
from umrs.jobs.monitor import AttemptMonitor

jobs_api = importlib.import_module("umrs.api.jobs")

NOW = AT.replace(tzinfo=timezone.utc) + timedelta(hours=1)


class _Later(_Store):
    """A store that hands every attempt it has to the follow-up, whatever
    its record says: what must not be asked about is left out by the
    follow-up itself."""

    def __init__(self, *attempts: JobAttempt) -> None:
        super().__init__(*attempts)
        self.selected: list[tuple[datetime, int]] = []
        self.jobs = {a.job_id: _job(job_id=a.job_id) for a in attempts}

    def get_cancel_acknowledged_attempts(self, since: datetime, limit: int) -> list:
        self.selected.append((since, limit))
        return list(self.attempts)

    def get_jobs_batch(self, job_ids: list[str]) -> dict[str, Job]:
        return {job_id: self.jobs[job_id] for job_id in job_ids if job_id in self.jobs}

    def get_attempts_for_job(self, job_id: str) -> list[JobAttempt]:
        return [a for a in self.attempts if a.job_id == job_id]

    def progress(self, job_id: str = "job-1") -> tuple | None:
        """How far the record the follow-up wrote is; None: it wrote none."""
        written = self.metrics.get(f"att-{job_id}")
        return _progress(written["cancel"]) if written else None


def _recorded(
    slurm_id: str = "41",
    *,
    job_id: str = "job-1",
    acknowledged: bool = True,
    at: datetime = AT,
    cluster: str = "",
) -> JobAttempt:
    """An attempt a cancel ended, with the record the cancel answer left."""
    where = f"|cluster={cluster}" if cluster else ""
    attempt = _attempt(job_id, f"slurm={slurm_id}{where}")
    record = opened(ALICE, requested_at=at, scheduler_job_id=slurm_id)
    attempt.metrics = {"cancel": advance(record, acknowledged=acknowledged, at=at)}
    return attempt


@pytest.fixture
def slurm(monkeypatch):
    slurm = _Slurm()
    monkeypatch.setattr(hpc_script, "_default_ssh_factory", slurm.factory)
    return slurm


def _follow(store: _Later) -> int:
    return asyncio.run(follow_up(store, now=NOW))


def _sacct(slurm: _Slurm) -> list[str]:
    return [command for command in slurm.commands if command.startswith("sacct")]


# ── the follow-up ───────────────────────────────────────────────────────────


def test_accounting_reporting_cancelled_later_confirms_the_cancel(slurm):
    store = _Later(_recorded())
    slurm.accounting["41"] = "CANCELLED by 1000"
    assert (_follow(store), store.progress(), store.details["att-job-1"]) == (
        1,
        ("cancelled", True, True, "CANCELLED"),
        "Slurm job 41 ended: accounting reports CANCELLED",
    )
    kept = store.kept()
    assert (kept["confirmed_at"], kept["requested_by"]) == (NOW.isoformat(), "alice")


def test_a_job_accounting_still_shows_running_stays_acknowledged(slurm):
    store = _Later(_recorded())
    slurm.accounting["41"] = "RUNNING"
    assert (_follow(store), store.progress(), len(_sacct(slurm))) == (0, None, 1)


@pytest.mark.parametrize("state", ["COMPLETED", "FAILED", "TIMEOUT"])
def test_a_job_that_ended_on_its_own_gets_the_witness_and_keeps_its_state(slurm, state):
    store = _Later(_recorded())
    slurm.accounting["41"] = state
    assert (_follow(store), store.progress()) == (
        1,
        ("cancel_acknowledged", True, True, state),
    )


def test_a_record_that_has_its_witness_is_not_asked_about_again(slurm):
    store = _Later(_recorded())
    store.attempts[0].metrics["cancel"]["witness"] = "COMPLETED"
    assert (_follow(store), store.progress(), _sacct(slurm)) == (0, None, [])


def _fails(slurm: _Slurm, monkeypatch, fault: str) -> None:
    if fault == "sacct fails":
        slurm.accounting = None
    elif fault == "no login":
        slurm.down = True
    else:
        slurm.accounting_hangs = True
        bound = "_ACCOUNTING_TIMEOUT_S" if fault == "sacct hangs" else "_FOLLOW_UP_TIMEOUT_S"
        monkeypatch.setattr(hpc_script_cancel, bound, 0.05)


@pytest.mark.parametrize("fault", ["sacct fails", "no login", "sacct hangs", "all hangs"])
def test_accounting_that_fails_or_hangs_changes_nothing(slurm, monkeypatch, fault):
    store = _Later(_recorded())
    slurm.accounting["41"] = "CANCELLED"
    _fails(slurm, monkeypatch, fault)
    assert (_follow(store), store.progress(), store.details) == (0, None, {})


def test_a_store_that_fails_does_not_fail_the_follow_up(slurm):
    store = _Later(_recorded())
    store.get_cancel_acknowledged_attempts = MagicMock(side_effect=ConnectionError)
    assert (_follow(store), slurm.commands) == (0, [])


def test_a_record_older_than_the_bound_is_not_asked_about(slurm):
    old = NOW - FOLLOW_UP_MAX_AGE - timedelta(minutes=1)
    store = _Later(_recorded(at=old), _recorded("42", job_id="job-2"))
    slurm.accounting = {"41": "CANCELLED", "42": "CANCELLED"}
    assert (_follow(store), store.progress(), store.progress("job-2")) == (
        1,
        None,
        ("cancelled", True, True, "CANCELLED"),
    )
    assert _sacct(slurm) == ["sacct -n -X -P -j 42 -o JobID,State"]
    assert store.selected == [(NOW - FOLLOW_UP_MAX_AGE, hpc_script_cancel.FOLLOW_UP_BATCH)]


def test_a_record_whose_scancel_was_refused_is_never_promoted(slurm):
    store = _Later(_recorded(acknowledged=False))
    slurm.accounting["41"] = "CANCELLED by 0"
    assert (_follow(store), store.progress(), _sacct(slurm)) == (0, None, [])


def _not_ours(store: _Later, how: str) -> None:
    attempt = store.attempts[0]
    if how == "another site":
        store.jobs["job-1"].venue = "site-b"
    elif how == "another slurm id":
        attempt.metrics["cancel"]["scheduler_job_id"] = "40"
    elif how == "no slurm id":
        attempt.backend_ref = "hpc_script|script=/work/run.sh"
    elif how == "no job":
        store.jobs.clear()
    else:
        attempt.metrics["cancel"]["acknowledged_at"] = "yesterday"


@pytest.mark.parametrize(
    "how", ["another site", "another slurm id", "no slurm id", "no job", "no time"]
)
def test_a_record_that_does_not_name_this_sites_slurm_job_is_not_asked_about(slurm, how):
    store = _Later(_recorded())
    slurm.accounting["41"] = "CANCELLED"
    _not_ours(store, how)
    assert (_follow(store), store.progress(), _sacct(slurm)) == (0, None, [])


def test_the_batch_cap_holds_and_one_sacct_asks_for_the_whole_batch(slurm, monkeypatch):
    monkeypatch.setattr(hpc_script_cancel, "FOLLOW_UP_BATCH", 3)
    ids = [str(41 + n) for n in range(7)]
    store = _Later(*[_recorded(sid, job_id=f"job-{sid}") for sid in ids])
    slurm.accounting = dict.fromkeys(ids, "CANCELLED")
    assert (_follow(store), sorted(store.metrics), store.selected[0][1]) == (
        3,
        ["att-job-41", "att-job-42", "att-job-43"],
        3,
    )
    assert _sacct(slurm) == ["sacct -n -X -P -j 41,42,43 -o JobID,State"]


def test_each_cluster_is_asked_once(slurm):
    there = [_recorded(sid, job_id=f"job-{sid}", cluster="alps") for sid in ("51", "52")]
    store = _Later(_recorded(), *there)
    slurm.accounting = {"41": "CANCELLED", "51@alps": "CANCELLED", "52@alps": "RUNNING"}
    assert (_follow(store), store.progress("job-51"), store.progress("job-52")) == (
        2,
        ("cancelled", True, True, "CANCELLED"),
        None,
    )
    assert _sacct(slurm) == [
        "sacct -n -X -P -j 41 -o JobID,State",
        "sacct -M alps -n -X -P -j 51,52 -o JobID,State",
    ]
    assert store.details["att-job-51"] == (
        "Slurm job 51 on cluster alps ended: accounting reports CANCELLED"
    )


# ── the monitor's pass carries it ───────────────────────────────────────────


def _just_cancelled() -> _Later:
    """A store with one record acknowledged now: the monitor reads the clock."""
    return _Later(_recorded(at=datetime.now(timezone.utc)))


def _monitor(store, *, due: bool) -> AttemptMonitor:
    store.get_active_attempts = lambda: []
    monitor = AttemptMonitor(job_store=store, status_checker=MagicMock())
    if due:
        monitor._cancels_followed_at -= monitor.CANCEL_FOLLOW_UP_INTERVAL
    return monitor


def test_a_poll_cycle_without_active_attempts_follows_up_the_cancels(slurm):
    store = _just_cancelled()
    slurm.accounting["41"] = "CANCELLED"
    monitor = _monitor(store, due=True)
    asyncio.run(monitor._poll_cycle())
    asyncio.run(monitor._poll_cycle())
    assert (store.kept()["state"], len(store.selected)) == ("cancelled", 1)


def test_the_cancels_are_not_followed_up_before_the_interval(slurm):
    store = _just_cancelled()
    slurm.accounting["41"] = "CANCELLED"
    asyncio.run(_monitor(store, due=False)._poll_cycle())
    assert (store.selected, store.metrics, slurm.commands) == ([], {}, [])


def test_a_follow_up_that_fails_does_not_fail_the_cycle(slurm):
    store = _just_cancelled()
    slurm.down = True
    monitor = _monitor(store, due=True)
    asyncio.run(monitor._poll_cycle())
    assert (monitor.stats["cycles"], store.metrics) == (1, {})


# ── the read of a job ───────────────────────────────────────────────────────


@pytest.fixture
def read_job():
    """The job routes over a fake store; reads as alice, returns the body."""
    store = _Later()
    app = FastAPI()
    app.include_router(jobs_api.router)
    caller = jobs_api.CallerIdentity(user_id="alice", project_id="proj-a")
    app.dependency_overrides[jobs_api.get_caller_identity] = lambda: caller
    app.dependency_overrides[jobs_api.get_job_store] = lambda: store
    client = TestClient(app)

    def get(job: Job, *attempts: JobAttempt, query: str = "") -> dict:
        store.jobs[job.job_id] = job
        store.attempts = list(attempts)
        response = client.get(f"{jobs_api.router.prefix}/{job.job_id}{query}")
        assert response.status_code == 200, response.text
        return response.json()

    return get


def _in_state(state: str) -> JobAttempt:
    attempt = _recorded(acknowledged=state != "cancel_requested")
    if state == "cancelled":
        record = attempt.metrics["cancel"]
        attempt.metrics["cancel"] = advance(record, witness="CANCELLED", at=AT)
    return attempt


@pytest.mark.parametrize("state", ["cancel_requested", "cancel_acknowledged", "cancelled"])
def test_the_read_of_a_cancelled_job_says_how_far_the_cancel_got(read_job, state):
    body = read_job(_job(), _earlier(), _in_state(state))
    assert (body["status"], body["cancel_state"], len(body["attempts"])) == (
        "cancelled",
        state,
        2,
    )


def test_the_state_is_read_also_when_the_attempts_are_not_asked_for(read_job):
    body = read_job(_job(), _in_state("cancelled"), query="?include_attempts=false")
    assert (body["cancel_state"], body["attempts"]) == ("cancelled", None)


def _never_cancelled() -> Job:
    job = _job()
    job.status = JobStatus.RUNNING
    return job


def test_a_job_that_was_never_cancelled_has_no_cancel_state(read_job):
    """Also when an attempt of it holds a record of an earlier cancel."""
    body = read_job(_never_cancelled(), _in_state("cancelled"))
    assert (body["status"], body["cancel_state"]) == ("running", None)


@pytest.mark.parametrize(
    ("job_type", "attempts", "state"),
    [
        (JobType.HPC_SCRIPT, [], "cancelled"),
        (JobType.HPC_SCRIPT, [_earlier()], "cancel_requested"),
        (JobType.HPC_SCRIPT, [_attempt()], None),
    ],
    ids=["never submitted", "an earlier attempt may run", "no record kept"],
)
def test_a_cancelled_job_without_a_stored_record(read_job, job_type, attempts, state):
    assert read_job(_job(job_type), *attempts)["cancel_state"] == state


def test_a_record_with_an_unknown_state_is_not_served(read_job):
    attempt = _in_state("cancelled")
    attempt.metrics["cancel"] = {"state": "done"}
    assert read_job(_job(), attempt)["cancel_state"] is None


def test_a_job_list_cannot_be_asked_for_the_cancel_state():
    """The list reads no attempts, so it would only ever answer null."""
    assert "cancel_state" not in jobs_api.JOB_LIST_FIELDS
    assert "cancel_state" in jobs_api.JobResponse.model_fields
