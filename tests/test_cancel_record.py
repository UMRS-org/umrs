"""A cancel is recorded as far as it is known (ADR-139 D-5): requested,
acknowledged by the scheduler, and cancelled only when the scheduler's
accounting says so or the work never reached a scheduler. Slurm is a fake."""

from __future__ import annotations

import importlib
import threading
from datetime import datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_hpc_script_cancel_pg import _Slurm
from umrs.jobs import hpc_script, hpc_script_cancel, job_events
from umrs.jobs.cancel_record import (
    AtCancel,
    Requester,
    advance,
    at_cancel,
    cancel_requester,
    for_job,
    least_advanced,
    opened,
    with_requester,
)
from umrs.jobs.hpc_script_cancel import (
    THREAD_NAME,
    _ended_states,
    stop_and_record,
    stop_scripts,
)
from umrs.jobs.models import Job, JobAttempt, JobStatus, JobType, RestartPolicy

jobs_api = importlib.import_module("umrs.api.jobs")

AT = datetime(2026, 11, 2, 12, 0, 0)
ALICE = Requester("alice", "agent", "stop")


def _job(job_type: JobType = JobType.HPC_SCRIPT, job_id: str = "job-1") -> Job:
    return Job(
        job_id=job_id,
        project_id="proj-a",
        user_id="alice",
        job_type=job_type,
        spec={},
        idempotency_key=job_id,
        status=JobStatus.CANCELLED,
        restart_policy=RestartPolicy.NEVER,
        created_at=AT,
        updated_at=AT,
        last_state_change_at=AT,
        venue="site-a",
    )


def _attempt(job_id: str = "job-1", ref: str | None = "slurm=41", no: int = 1) -> JobAttempt:
    """The attempt a cancel at ``AT`` ended; *ref* ends its backend reference."""
    return JobAttempt(
        attempt_id=f"att-{job_id}" if no == 1 else f"att-{job_id}-{no}",
        job_id=job_id,
        attempt_no=no,
        backend="hpc_script",
        backend_ref=f"hpc_script|script=/work/run.sh|{ref}" if ref else None,
        exit_reason="cancelled: stop",
        ended_at=AT + timedelta(milliseconds=1),
    )


def _earlier(job_id: str = "job-1", ref: str | None = "slurm=40") -> JobAttempt:
    """An attempt that ended before the cancel at ``AT`` (a retry waits)."""
    attempt = _attempt(job_id, ref)
    attempt.exit_reason, attempt.ended_at = "node died", AT - timedelta(hours=1)
    return attempt


class _Store:
    """The four calls a cancel makes on the job store."""

    site_name = "site-a"

    def __init__(self, *attempts: JobAttempt) -> None:
        self.attempts = list(attempts)
        self.metrics: dict[str, dict] = {}
        self.details: dict[str, str] = {}
        self.jobs: dict[str, Job] = {}

    def get_job(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def cancel_job(self, job_id: str, **_kwargs) -> list[Job]:
        self.jobs[job_id].status = JobStatus.CANCELLED
        return [self.jobs[job_id]]

    def get_attempts_for_jobs(self, job_ids: list[str]) -> dict[str, list[JobAttempt]]:
        found: dict[str, list[JobAttempt]] = {}
        for attempt in self.attempts:
            if attempt.job_id in job_ids:
                found.setdefault(attempt.job_id, []).append(attempt)
        return found

    def update_attempt_status_detail(self, attempt_id: str, note: str) -> None:
        self.details[attempt_id] = note

    #: Attempts whose record write fails, for a test of the others.
    broken: tuple[str, ...] = ()

    def update_attempt_metrics(self, attempt_id: str, metrics: dict) -> None:
        if attempt_id in self.broken:
            raise ConnectionError("no database")
        self.metrics.setdefault(attempt_id, {}).update(metrics)

    def kept(self, job_id: str = "job-1") -> dict:
        return self.metrics[f"att-{job_id}"]["cancel"]


@pytest.fixture
def slurm(monkeypatch):
    slurm = _Slurm()
    slurm.queue["41"] = "RUNNING"
    monkeypatch.setattr(hpc_script, "_default_ssh_factory", slurm.factory)
    return slurm


def _progress(record: dict) -> tuple:
    """How far *record* is: its state, whether each time is set, the witness."""
    times = (bool(record["acknowledged_at"]), bool(record["confirmed_at"]))
    return (record["state"], *times, record["witness"])


# ── the record ──────────────────────────────────────────────────────────────


def test_a_new_record_names_the_requester_and_nothing_else():
    assert opened(ALICE, requested_at=AT, scheduler_job_id="41") == {
        "state": "cancel_requested",
        "requested_at": "2026-11-02T12:00:00+00:00",
        "requested_by": "alice",
        "actor": "agent",
        "reason": "stop",
        "scheduler_job_id": "41",
        "acknowledged_at": None,
        "confirmed_at": None,
        "witness": None,
    }


@pytest.mark.parametrize(
    ("known", "progress"),
    [
        ({}, ("cancel_requested", False, False, None)),
        ({"acknowledged": True}, ("cancel_acknowledged", True, False, None)),
        ({"witness": "RUNNING"}, ("cancel_requested", False, False, None)),
        ({"witness": "CANCELLED"}, ("cancel_requested", False, True, "CANCELLED")),
        (
            {"acknowledged": True, "witness": "CANCELLED"},
            ("cancelled", True, True, "CANCELLED"),
        ),
        (
            {"witness": "CANCELLED,COMPLETED"},
            ("cancel_requested", False, True, "CANCELLED,COMPLETED"),
        ),
        ({"witness": "not_submitted"}, ("cancelled", False, True, "not_submitted")),
        ({"witness": "COMPLETED"}, ("cancel_requested", False, True, "COMPLETED")),
        (
            {"acknowledged": True, "witness": "TIMEOUT"},
            ("cancel_acknowledged", True, True, "TIMEOUT"),
        ),
        (
            {"acknowledged": True, "witness": "CANCELLED,COMPLETED"},
            ("cancelled", True, True, "CANCELLED,COMPLETED"),
        ),
    ],
)
def test_a_record_moves_only_as_far_as_is_known(known, progress):
    assert _progress(advance(opened(), **known)) == progress


def test_a_record_never_moves_back_and_keeps_its_first_witness():
    done = advance(opened(), acknowledged=True, witness="CANCELLED", at=AT)
    again = advance(done, witness="COMPLETED", at=AT + timedelta(hours=1))
    assert again == done


def test_the_least_advanced_state_speaks_for_several():
    states = ["cancelled", "cancel_requested", "cancel_acknowledged", None]
    assert (
        least_advanced(states),
        least_advanced(states[::2]),
        least_advanced([]),
    ) == ("cancel_requested", "cancel_acknowledged", None)


def test_a_lane_that_does_not_know_the_caller_takes_it_from_the_request():
    """The time stays the one the lane sent its cancel at."""
    sent = advance(opened(scheduler_job_id="41", requested_at=AT), acknowledged=True)
    named = with_requester(sent, opened(ALICE))
    kept = with_requester(named, opened(Requester("bob")))
    assert (named["requested_by"], named["actor"], named["reason"]) == (
        "alice",
        "agent",
        "stop",
    )
    assert (named["requested_at"], named["state"], named["scheduler_job_id"], kept) == (
        sent["requested_at"],
        "cancel_acknowledged",
        "41",
        named,
    )


@pytest.mark.parametrize(
    ("headers", "actor"),
    [
        ({}, None),
        (None, None),
        ({"x-umrs-actor": "user"}, "user"),
        ({"X-R4-Actor": "agent"}, "agent"),
        ({"x-umrs-actor": "Robot-7"}, "agent"),
        ({"x-umrs-actor": "user", "x-r4-actor": "agent"}, "agent"),
    ],
)
def test_the_actor_is_kept_by_the_one_actor_rule(headers, actor):
    assert cancel_requester("alice", headers, "stop") == Requester("alice", actor, "stop")


def test_the_attempt_a_cancel_ended_is_the_one_with_the_highest_number():
    first, second = _attempt(), _attempt(no=2)
    seen = at_cancel(_job(), [second, _earlier(), first])
    waiting = at_cancel(_job(), [_earlier(ref=None), _earlier()])
    assert (seen, waiting.ended, waiting.earlier.backend_ref.endswith("slurm=40")) == (
        AtCancel(second, None),
        None,
        True,
    )
    assert (at_cancel(_job(), []), at_cancel(_job(), [_earlier(ref=None)])) == (
        AtCancel(),
        AtCancel(),
    )


@pytest.mark.parametrize(
    ("job_type", "seen", "progress"),
    [
        (JobType.HPC_SCRIPT, AtCancel(), ("cancelled", False, True, "not_submitted")),
        (JobType.MODEL_DOWNLOAD, AtCancel(), ("cancelled", False, True, "in_process")),
        (JobType.CLEANUP, AtCancel(earlier=1), ("cancelled", False, True, "in_process")),
        (JobType.MODEL_DOWNLOAD, AtCancel(ended=1), ("cancel_requested", False, False, None)),
        (JobType.CLEANUP, AtCancel(ended=1), ("cancel_requested", False, False, None)),
        (JobType.HPC_SCRIPT, AtCancel(ended=1), ("cancel_requested", False, False, None)),
        (JobType.HPC_SCRIPT, AtCancel(earlier=1), ("cancel_requested", False, False, None)),
        (JobType.WORKFLOW_RUN, AtCancel(ended=1), ("cancel_requested", False, False, None)),
    ],
)
def test_only_work_that_cannot_still_run_is_cancelled_at_once(job_type, seen, progress):
    assert _progress(for_job(_job(job_type), ALICE, seen)) == progress


# ── a script on Slurm ───────────────────────────────────────────────────────


def test_a_refused_scancel_leaves_the_cancel_requested(slurm):
    store = _Store(_attempt())
    slurm.refuses = "Access denied"
    stopped = stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_requested", False, False, None)
    assert (store.kept()["requested_by"], store.kept()["actor"]) == ("alice", "agent")
    assert (store.kept()["reason"], store.kept()["scheduler_job_id"]) == ("stop", "41")
    assert stopped.records == [store.kept()]


def test_a_cluster_that_does_not_answer_leaves_the_cancel_requested(slurm):
    store = _Store(_attempt())
    slurm.down = True
    stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_requested", False, False, None)


@pytest.mark.parametrize("listed", [True, False], ids=["completing", "not listed"])
def test_an_accepted_scancel_is_not_a_confirmed_end(slurm, listed):
    """Also when squeue no longer lists the job: it may have ended on its
    own, and an unknown id lists nothing either."""
    store = _Store(_attempt())
    if not listed:
        del slurm.queue["41"]
    note = stop_scripts(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_acknowledged", True, False, None)
    assert store.details["att-job-1"] == note


def test_accounting_that_fails_leaves_the_cancel_acknowledged(slurm):
    store = _Store(_attempt())
    slurm.accounting = None
    stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_acknowledged", True, False, None)


def test_accounting_reporting_the_job_cancelled_confirms_the_cancel(slurm):
    store = _Store(_attempt())
    slurm.accounting["41"] = "CANCELLED by 1000"
    stopped = stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancelled", True, True, "CANCELLED")
    assert [record["state"] for record in stopped.records] == ["cancelled"]


@pytest.mark.parametrize("state", ["COMPLETED", "FAILED", "TIMEOUT"])
def test_a_job_that_ended_on_its_own_is_not_recorded_as_cancelled(slurm, state):
    store = _Store(_attempt())
    del slurm.queue["41"]
    slurm.accounting["41"] = state
    stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_acknowledged", True, True, state)


def test_accounting_that_hangs_costs_only_the_witness(slurm, monkeypatch):
    """A slow slurmdbd must not throw away the scancel Slurm accepted."""
    store = _Store(_attempt())
    monkeypatch.setattr(hpc_script_cancel, "_ACCOUNTING_TIMEOUT_S", 0.05)
    slurm.accounting_hangs = True
    stopped = stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_acknowledged", True, False, None)
    assert stopped.note == "Slurm job 41 is being cancelled (COMPLETING)"


def test_a_job_cancelled_while_slurm_refused_our_cancel_is_not_claimed(slurm):
    """Somebody else ended it: the witness is kept, the state is not."""
    store = _Store(_attempt())
    slurm.refuses = "Access denied"
    slurm.accounting["41"] = "CANCELLED by 0"
    stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_requested", False, True, "CANCELLED")


def test_a_record_that_cannot_be_written_does_not_keep_a_script_running(slurm):
    """The scancel goes first, and each record write fails on its own."""
    slurm.queue["42"] = "RUNNING"
    download, first, second = _job(JobType.MODEL_DOWNLOAD, "dl"), _job(), _job(job_id="job-2")
    store = _Store(_attempt("dl", None), _attempt(), _attempt("job-2", "slurm=42"))
    store.broken = ("att-dl", "att-job-1")
    stopped = stop_and_record(store, [download, first, second], requester=ALICE)
    assert (slurm.cancelled, sorted(store.metrics)) == (["41", "42"], ["att-job-2"])
    assert [record["state"] for record in stopped.records] == [
        "cancel_requested",
        "cancel_acknowledged",
        "cancel_acknowledged",
    ]


@pytest.mark.parametrize(
    ("earlier", "state"),
    [(_earlier(), "cancel_requested"), (_earlier(ref=None), "cancelled")],
    ids=["reached a backend", "never did"],
)
def test_a_job_waiting_for_a_retry_may_still_run_where_it_was_sent(slurm, earlier, state):
    """Also a job cancelled again: no attempt was ended by this cancel, but
    an earlier one has a scheduler id."""
    stopped = stop_and_record(_Store(earlier), [_job()], requester=ALICE)
    assert ([record["state"] for record in stopped.records], slurm.commands) == ([state], [])


def test_a_queued_job_is_cancelled_at_once_and_slurm_is_not_asked(slurm):
    store = _Store()
    stopped = stop_and_record(store, [_job()], requester=ALICE)
    (record,) = stopped.records
    assert _progress(record) == ("cancelled", False, True, "not_submitted")
    assert (stopped.note, store.metrics, slurm.commands) == ("", {}, [])


@pytest.mark.parametrize(
    ("ref", "progress"),
    [
        ("degraded=no_ssh", ("cancelled", False, True, "not_submitted")),
        (None, ("cancel_requested", False, False, None)),
    ],
    ids=["never reached Slurm", "sbatch still runs"],
)
def test_a_script_without_a_slurm_id(slurm, ref, progress):
    store = _Store(_attempt(ref=ref))
    stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == progress
    assert slurm.commands == []


def test_a_script_of_another_site_is_only_requested(slurm):
    store = _Store(_attempt())
    store.site_name = "site-b"
    stop_and_record(store, [_job()], requester=ALICE)
    assert _progress(store.kept()) == ("cancel_requested", False, False, None)
    assert store.kept()["scheduler_job_id"] == "41"


def test_jobs_of_other_types_get_a_record_and_no_sentence(slurm):
    download, run = _job(JobType.MODEL_DOWNLOAD, "dl"), _job(JobType.WORKFLOW_RUN, "wf")
    store = _Store(_attempt("dl", None), _attempt("wf", None))
    stopped = stop_and_record(store, [download, run], requester=ALICE)
    states = (store.kept("dl")["state"], store.kept("wf")["state"])
    assert states == ("cancel_requested", "cancel_requested")
    assert (stopped.note, store.details, slurm.commands) == ("", {}, [])


def test_a_store_that_fails_counts_every_job_as_only_requested(slurm):
    stopped = stop_and_record(object(), [_job(), _job(JobType.CLEANUP, "c")])
    assert [record["state"] for record in stopped.records] == ["cancel_requested"] * 2
    assert stopped.note == "it is not known whether the script still runs on Slurm"


def test_without_waiting_the_answer_is_requested_and_the_record_follows(slurm):
    store = _Store(_attempt())
    slurm.accounting["41"] = "CANCELLED"
    stopped = stop_and_record(store, [_job()], wait=False, requester=ALICE)
    for thread in threading.enumerate():
        if thread.name == THREAD_NAME:
            thread.join(10)
    assert [record["state"] for record in stopped.records] == ["cancel_requested"]
    assert _progress(store.kept()) == ("cancelled", True, True, "CANCELLED")
    assert store.kept()["requested_by"] == "alice"


def test_accounting_rows_are_read_by_job_and_only_when_every_task_ended():
    listing = "41|CANCELLED by 1000\n42_1|COMPLETED\n42_2|CANCELLED+\n43_1|RUNNING\n"
    listing += "43_2|COMPLETED\n44|PENDING\n\n|\n"
    assert _ended_states(listing) == {"41": "CANCELLED", "42": "CANCELLED,COMPLETED"}


# ── the event ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("job_type", "attempt", "title", "cancel_state"),
    [
        (JobType.HPC_SCRIPT, None, "hpc_script job-1 finished: cancelled", "cancelled"),
        (JobType.HPC_SCRIPT, _attempt(), "hpc_script job-1 cancel requested", "cancel_requested"),
        (JobType.HPC_SCRIPT, _earlier(), "hpc_script job-1 cancel requested", "cancel_requested"),
        (JobType.CLEANUP, _attempt(), "cleanup job-1 cancel requested", "cancel_requested"),
        (JobType.CLEANUP, None, "cleanup job-1 finished: cancelled", "cancelled"),
    ],
    ids=["queued", "on a scheduler", "waits for a retry", "in process", "in process, idle"],
)
def test_the_cancel_event_says_finished_only_when_nothing_can_still_run(
    job_type, attempt, title, cancel_state
):
    job = _job(job_type)
    detail = job_events.job_event_detail(job, "cancelled", "stop", attempt)
    assert job_events.job_event_title(job, "cancelled", attempt) == title
    assert (detail["status"], detail["cancel_state"]) == ("cancelled", cancel_state)


def test_an_event_that_is_no_cancel_has_no_cancel_state():
    detail = job_events.job_event_detail(_job(), "failed", "oom", _attempt())
    assert "cancel_state" not in detail
    assert job_events.job_event_title(_job(), "failed", _attempt()).endswith("finished: failed")


# ── the job route ───────────────────────────────────────────────────────────


@pytest.fixture
def cancel_route():
    """The cancel route over a fake store; posts as alice, returns the body."""
    store = _Store()
    app = FastAPI()
    app.include_router(jobs_api.router)
    caller = jobs_api.CallerIdentity(user_id="alice", project_id="proj-a")
    app.dependency_overrides[jobs_api.get_caller_identity] = lambda: caller
    app.dependency_overrides[jobs_api.get_job_store] = lambda: store
    client = TestClient(app)

    def post(job: Job, headers: dict | None = None) -> dict:
        job.status = JobStatus.RUNNING
        store.jobs[job.job_id] = job
        path = f"{jobs_api.router.prefix}/{job.job_id}/cancel?reason=stop"
        response = client.post(path, headers=headers or {})
        assert response.status_code == 200, response.text
        return response.json()

    return store, post


def test_the_answer_to_a_cancel_does_not_say_cancelled_before_slurm_does(slurm, cancel_route):
    store, post = cancel_route
    store.attempts.append(_attempt())
    body = post(_job(), {"x-umrs-actor": "Robot-7"})
    assert (body["success"], body["cancel_state"]) == (True, "cancel_acknowledged")
    assert body["message"].startswith("Job cancelled: stop. Slurm job 41 is being")
    assert (store.kept()["requested_by"], store.kept()["actor"]) == ("alice", "agent")


def test_the_answer_to_a_cancel_of_a_queued_job_is_cancelled(slurm, cancel_route):
    _store, post = cancel_route
    body = post(_job())
    assert (body["cancel_state"], body["message"]) == ("cancelled", "Job cancelled: stop")


def test_a_request_without_an_actor_header_records_none(slurm, cancel_route):
    store, post = cancel_route
    store.attempts.append(_attempt())
    slurm.refuses = "Access denied"
    body = post(_job())
    assert (body["cancel_state"], store.kept()["actor"]) == ("cancel_requested", None)
