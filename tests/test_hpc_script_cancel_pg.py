"""Cancelling a script job ends it on Slurm, or the answer says that it may
still run. On a real PostgreSQL (skipped without one); Slurm is a fake."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from types import SimpleNamespace

import pytest
import test_fan_out
from fastapi import HTTPException
from umrs.jobs import hpc_script
from umrs.jobs.hpc_script_cancel import THREAD_NAME, slurm_job_of, stop_scripts
from umrs.jobs.models import JobType
from umrs.jobs.scheduler import Scheduler
from umrs.jobs.store import JobStore

pytestmark = test_fan_out.pytestmark
database_url = test_fan_out.database_url
pool = test_fan_out.pool
store = test_fan_out.store
_alice = test_fan_out._alice


class _Slurm:
    """A login node with the jobs of *queue* (id to state). Those of another
    cluster are kept as ``id@cluster`` and reached with ``-M``."""

    def __init__(self) -> None:
        self.queue: dict[str, str] = {}
        self.cancelled: list[str] = []
        self.refuses = ""
        self.down = False
        self.on_sbatch = lambda: None
        self.named_cluster = ""
        self.commands: list[str] = []
        #: What accounting reports, by id; None: sacct fails.
        self.accounting: dict[str, str] | None = {}
        #: sacct does not answer (slurmdbd is down).
        self.accounting_hangs = False

    async def factory(self) -> _Slurm:
        if self.down:
            raise ConnectionError("no route")
        return self

    async def run_remote(self, command: str, **_kw) -> SimpleNamespace:
        self.commands.append(command)
        if self.accounting_hangs and command.startswith("sacct"):
            await asyncio.sleep(30)
        answer = {
            "sbatch": self._sbatch,
            "scancel": self._scancel,
            "squeue": self._squeue,
            "sacct": self._sacct,
        }
        code, stdout, stderr = answer[command.split()[0]](command)
        return SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr, ok=code == 0)

    def _sbatch(self, _command: str) -> tuple[int, str, str]:
        there = self.named_cluster
        self.queue[f"900@{there}" if there else "900"] = "PENDING"
        self.on_sbatch()
        where = f" on cluster {there}" if there else ""
        return 0, f"Submitted batch job 900{where}\n", ""

    @staticmethod
    def _split(command: str) -> tuple[list[str], str]:
        """The words after the command, and ``@cluster`` of a leading ``-M``."""
        words = command.split()[1:]
        return (words[2:], f"@{words[1]}") if words[0] == "-M" else (words, "")

    def _scancel(self, command: str) -> tuple[int, str, str]:
        if self.refuses:
            return 1, "", self.refuses
        words, cluster = self._split(command)
        ids = [job + cluster for job in words]
        self.cancelled += ids
        self.queue.update({job: "COMPLETING" for job in ids if job in self.queue})
        return 0, "", ""

    def _squeue(self, command: str) -> tuple[int, str, str]:
        words, cluster = self._split(command)
        asked = words[2].split(",")
        rows = [f"{j} {self.queue[j + cluster]}" for j in asked if j + cluster in self.queue]
        if not rows:
            return 1, "slurm_load_jobs error: Invalid job id specified\n", ""
        return 0, "\n".join(rows) + "\n", ""

    def _sacct(self, command: str) -> tuple[int, str, str]:
        if self.accounting is None:
            return 1, "", "sacct: error: slurmdbd unreachable"
        words, cluster = self._split(command)
        ids = [job + cluster for job in words[4].split(",")]
        found = [job for job in ids if job in self.accounting]
        # As sacct -M prints them: the id alone, without the cluster.
        rows = [f"{job.partition('@')[0]}|{self.accounting[job]}" for job in found]
        return 0, "\n".join(rows) + "\n", ""


@pytest.fixture
def slurm(monkeypatch):
    slurm = _Slurm()
    monkeypatch.setattr(hpc_script, "_default_ssh_factory", slurm.factory)
    return slurm


def _slurm_answered() -> None:
    """Wait for the threads that ask the cluster."""
    for thread in threading.enumerate():
        if thread.name == THREAD_NAME:
            thread.join(10)


def _script(store, *, user: str = "alice") -> str:
    spec = {"script_path": "/work/run.sh"}
    key = uuid.uuid4().hex
    job = store.create_job("proj-a", user, JobType.HPC_SCRIPT, spec, idempotency_key=key)
    store.enqueue_job(job)
    return job


def _runs_as(store, slurm, job: str, slurm_id: str, state: str = "RUNNING") -> str:
    attempt = store.create_attempt(job, "hpc_script")
    ref = f"hpc_script|script=/work/run.sh|slurm={slurm_id}"
    store.mark_attempt_submitted(attempt, ref)
    slurm.queue[slurm_id] = state
    return attempt


def _submit(store, slurm, monkeypatch, job: str) -> None:
    """One scheduler step for *job*, with the real backend."""
    monkeypatch.setattr(hpc_script, "_ledger_pending", lambda *_a: None)
    monkeypatch.setattr(hpc_script, "_ledger_after", lambda *_a: None)
    identity = SimpleNamespace(to_metrics=lambda: {"site": "site-a"})
    backend = hpc_script.HpcScriptBackend(ssh=slurm.factory, identity=lambda _job: identity)
    asyncio.run(Scheduler(store, lambda _type: backend)._schedule_job(job))


def _answer(store, job: str, caller=None):
    from umrs.api.jobs import cancel_job

    return asyncio.run(
        cancel_job(job, reason="stop", caller=caller or _alice(), store=store)
    )


def _cancel(store, job: str, caller=None):
    return _answer(store, job, caller).message


def test_a_running_script_is_cancelled_on_slurm(store, slurm):
    job = _script(store)
    attempt = _runs_as(store, slurm, job, "41")
    slurm.queue["42"] = "RUNNING"  # somebody else's
    told = "Slurm job 41 is being cancelled (COMPLETING)"
    assert _cancel(store, job) == f"Job cancelled: stop. {told}"
    assert slurm.cancelled == ["41"]
    assert store.get_attempt(attempt).status_detail == told
    assert store.get_job(job).status.value == "cancelled"


def _recorded(store, attempt: str) -> tuple:
    """The cancel record the store keeps for *attempt*, as far as it went."""
    cancel = store.get_attempt(attempt).metrics["cancel"]
    times = (bool(cancel["acknowledged_at"]), bool(cancel["confirmed_at"]))
    return (cancel["state"], *times, cancel["witness"], cancel["scheduler_job_id"])


def _running(store, slurm, first_id: int, count: int) -> tuple[list[str], list[str]]:
    """*count* running scripts with Slurm ids from *first_id*; jobs, attempts."""
    jobs = [_script(store) for _ in range(count)]
    ids = [str(first_id + n) for n in range(count)]
    return jobs, [_runs_as(store, slurm, job, sid) for job, sid in zip(jobs, ids, strict=True)]


def _who_asked(store, attempts: list[str]) -> set[tuple]:
    """The requester and reason of the cancel records of *attempts*."""
    kept = [store.get_attempt(attempt).metrics["cancel"] for attempt in attempts]
    return {(cancel["requested_by"], cancel["reason"]) for cancel in kept}


def _cancel_states(store, jobs: list[str]) -> list[str]:
    return [_answer(store, job).cancel_state for job in jobs]


def test_the_cancel_record_follows_what_slurm_said(store, slurm):
    """ADR-139 D-5, on the real store: an accepted scancel is acknowledged,
    accounting reporting CANCELLED confirms it, a refusal leaves it requested
    and a job that completed on its own is not recorded as cancelled."""
    jobs, attempts = _running(store, slurm, 41, 4)
    slurm.accounting = {"42": "CANCELLED by 1000", "44": "COMPLETED"}
    answers = _cancel_states(store, jobs[:2])
    slurm.refuses = "Access denied"
    answers += _cancel_states(store, jobs[2:])
    assert [_recorded(store, attempt) for attempt in attempts] == [
        ("cancel_acknowledged", True, False, None, "41"),
        ("cancelled", True, True, "CANCELLED", "42"),
        ("cancel_requested", False, False, None, "43"),
        ("cancel_requested", False, True, "COMPLETED", "44"),
    ]
    assert answers == ["cancel_acknowledged", "cancelled"] + ["cancel_requested"] * 2


def _followed_up(store) -> int:
    from umrs.jobs.hpc_script_cancel import follow_up

    return asyncio.run(follow_up(store))


def test_accounting_asked_again_confirms_only_the_open_records(store, slurm):
    """ADR-139 D-5, the follow-up on the real store: it selects the records
    still acknowledged without a witness, asks accounting about them with
    one request, and moves on only what accounting says ended."""
    jobs, attempts = _running(store, slurm, 41, 4)
    slurm.accounting = {"42": "CANCELLED by 1000", "44": "COMPLETED"}
    _cancel_states(store, jobs)
    slurm.accounting, slurm.commands = {"41": "CANCELLED", "43": "RUNNING"}, []
    moved = _followed_up(store)
    assert (moved, slurm.commands) == (1, ["sacct -n -X -P -j 41,43 -o JobID,State"])
    assert [_recorded(store, attempt) for attempt in attempts] == [
        ("cancelled", True, True, "CANCELLED", "41"),
        ("cancelled", True, True, "CANCELLED", "42"),
        ("cancel_acknowledged", True, False, None, "43"),
        ("cancel_acknowledged", True, True, "COMPLETED", "44"),
    ]
    assert store.get_attempt(attempts[0]).status_detail == (
        "Slurm job 41 ended: accounting reports CANCELLED"
    )


def test_the_open_records_are_selected_within_the_time_and_the_cap(store, slurm):
    from datetime import datetime, timedelta, timezone

    jobs, attempts = _running(store, slurm, 41, 3)
    _cancel_states(store, jobs)
    now = datetime.now(timezone.utc)
    found = store.get_cancel_acknowledged_attempts(now - timedelta(hours=1), 10)
    capped = store.get_cancel_acknowledged_attempts(now - timedelta(hours=1), 2)
    later = store.get_cancel_acknowledged_attempts(now + timedelta(hours=1), 10)
    assert ({a.attempt_id for a in found}, len(capped), later) == (set(attempts), 2, [])


def test_the_cancel_record_names_who_asked_and_when(store, slurm):
    (job,), (attempt,) = _running(store, slurm, 41, 1)
    _answer(store, job)
    kept = store.get_attempt(attempt).metrics["cancel"]
    assert (kept["requested_by"], kept["actor"], kept["reason"]) == ("alice", None, "stop")
    assert kept["requested_at"].endswith("+00:00")


def test_a_queued_script_is_cancelled_at_once(store, slurm):
    job = _script(store)
    answer = _answer(store, job)
    assert (answer.cancel_state, answer.message) == ("cancelled", "Job cancelled: stop")
    assert (slurm.commands, store.get_attempts_for_job(job)) == ([], [])


def test_the_event_of_a_cancel_tells_running_work_from_a_queued_job(store, slurm):
    """The store hands its listeners the attempt the cancel ended."""
    heard = []
    store.add_job_terminal_listener(
        lambda job, state, attempt, _why: heard.append(
            (job.job_id, state, getattr(attempt, "attempt_id", None))
        )
    )
    running, queued = _script(store), _script(store)
    attempt = _runs_as(store, slurm, running, "41")
    store.cancel_job(running)
    store.cancel_job(queued)
    assert heard == [(running, "cancelled", attempt), (queued, "cancelled", None)]


def test_a_script_that_ended_in_the_same_moment(store, slurm):
    job = _script(store)
    _runs_as(store, slurm, job, "41")
    del slurm.queue["41"]
    assert _cancel(store, job).endswith("Slurm job 41 is not in the queue any more")


def test_an_ended_job_is_a_conflict_and_slurm_is_not_asked(store, slurm):
    job = _script(store)
    store.mark_attempt_succeeded(_runs_as(store, slurm, job, "41"))
    with pytest.raises(HTTPException) as refused:
        _cancel(store, job)
    assert refused.value.status_code == 409
    assert slurm.cancelled == []


@pytest.mark.parametrize(
    ("fault", "told"),
    [
        ({"refuses": "Access denied"}, "is still RUNNING: scancel failed: Access denied"),
        ({"down": True}, "may still run: the cluster did not answer (ConnectionError)"),
    ],
)
def test_the_answer_says_when_the_script_may_still_run(store, slurm, fault, told):
    job = _script(store)
    _runs_as(store, slurm, job, "41")
    vars(slurm).update(fault)
    assert _cancel(store, job) == f"Job cancelled: stop. Slurm job 41 {told}"


def test_another_users_job_is_not_found_and_not_cancelled(store, slurm):
    job = _script(store, user="bob")
    _runs_as(store, slurm, job, "41")
    with pytest.raises(HTTPException) as refused:
        _cancel(store, job)
    assert refused.value.status_code == 404
    assert slurm.cancelled == []


def test_the_slurm_job_of_an_earlier_attempt_is_never_cancelled(store, slurm):
    """First while the retry waits, then while it runs."""
    job = _script(store)
    _runs_as(store, slurm, job, "41")
    _cancel(store, job)
    store.retry_job(job)
    slurm.cancelled.clear()
    waiting = _answer(store, job)
    # The retry waited: nothing to cancel, but the earlier Slurm job may run.
    assert (waiting.message, waiting.cancel_state) == ("Job cancelled: stop", "cancel_requested")
    assert slurm.cancelled == []
    store.retry_job(job)
    _runs_as(store, slurm, job, "57")
    _cancel(store, job)
    assert slurm.cancelled == ["57"]


def test_a_script_of_another_site_is_not_cancelled_here(pool, store, slurm):
    job = _script(store)
    _runs_as(store, slurm, job, "41")
    told = _cancel(JobStore(pool, site_name="site-b"), job)
    assert told.endswith("it ran at another site (site-a) and may still run there")
    assert slurm.cancelled == []


def test_only_the_last_field_of_the_reference_is_the_id():
    script = "hpc_script|script=/x|slurm=7|cluster=b"  # the path is the user's text
    assert slurm_job_of(f"{script}|slurm=41") == ("41", "")
    assert slurm_job_of(f"{script}|slurm=41|cluster=c") == ("41", "c")
    assert slurm_job_of(f"{script}|degraded=no_ssh") is None
    assert slurm_job_of("research_loop|slurm=41") is slurm_job_of(None) is None


def test_a_script_on_a_named_cluster_is_cancelled_on_that_cluster(store, slurm, monkeypatch):
    """Job ids are per cluster: 900 of the login's own one is another job."""
    slurm.named_cluster = "other"
    slurm.queue["900"] = "RUNNING"
    job = _script(store)
    _submit(store, slurm, monkeypatch, job)
    told = _cancel(store, job)
    assert told.endswith("Slurm job 900 on cluster other is being cancelled (COMPLETING)")
    assert slurm.cancelled == ["900@other"]
    assert slurm.queue["900"] == "RUNNING"


def test_a_cancel_during_sbatch_reaches_the_named_cluster(store, slurm, monkeypatch):
    slurm.named_cluster = "other"
    job = _script(store)
    slurm.on_sbatch = lambda: store.cancel_job(job)
    _submit(store, slurm, monkeypatch, job)
    assert slurm.cancelled == ["900@other"]


@pytest.mark.parametrize(
    ("recorded", "told", "cancelled"),
    [
        ("site-a", "Slurm job 41 is being cancelled (COMPLETING)", ["41"]),
        ("site-b", "it ran at another site (site-b) and may still run there", []),
        ("", "the site that ran it is not recorded; it may still run", []),
    ],
)
def test_a_job_without_a_venue_is_of_the_site_its_submit_recorded(
    pool, store, slurm, recorded, told, cancelled
):
    job = _script(JobStore(pool, site_name=""))
    attempt = _runs_as(store, slurm, job, "41")
    store.update_attempt_metrics(attempt, {"hpc_identity": {"site": recorded}})
    assert _cancel(store, job) == f"Job cancelled: stop. {told}"
    assert slurm.cancelled == cancelled


@pytest.mark.parametrize(
    ("refuses", "told"),
    [("", "cancelled while it was submitted (hpc"), ("busy", "Slurm job 900 may still run")],
)
def test_a_cancel_while_sbatch_runs_reaches_the_new_slurm_job(
    store, slurm, monkeypatch, refuses, told
):
    job = _script(store)
    answers = []

    def cancel_meanwhile():
        answers.append(stop_scripts(store, store.cancel_job(job)))
        slurm.refuses = refuses

    slurm.on_sbatch = cancel_meanwhile
    _submit(store, slurm, monkeypatch, job)
    assert answers == ["if Slurm still accepts it, it is cancelled there at once"]
    assert slurm.cancelled == ([] if refuses else ["900"])
    (attempt,) = store.get_attempts_for_job(job)
    assert told in attempt.status_detail
    assert store.get_job(job).status.value == "cancelled"


def test_the_zeromq_cancel_does_not_wait_for_the_cluster(store, slurm, monkeypatch):
    """It runs in the one command loop of the server."""
    from umrs.server.job_tracking_handler import DurableJobCommandBackend

    job = _script(store)
    attempt = _runs_as(store, slurm, job, "41")
    answered = threading.Event()
    connect = slurm.factory

    async def slow_login():
        assert answered.wait(10)
        return await connect()

    monkeypatch.setattr(hpc_script, "_default_ssh_factory", slow_login)
    reply = json.loads(DurableJobCommandBackend(store).cancel("alice", json.dumps({"job_id": job})))
    assert (reply["status"], slurm.cancelled) == ("ok", [])
    assert "Slurm job 41 is being asked to end and may still run" in reply["message"]
    answered.set()
    _slurm_answered()
    assert slurm.cancelled == ["41"]
    told = "Slurm job 41 is being cancelled (COMPLETING)"
    kept = store.get_attempt(attempt)
    assert (kept.status_detail, kept.metrics["cancel"]["requested_by"]) == (told, "alice")
    assert kept.metrics["cancel"]["state"] == "cancel_acknowledged"


@pytest.mark.parametrize("in_process", [False, True], ids=["command line", "server"])
def test_a_lost_account_ends_its_scripts_with_one_request(store, slurm, in_process):
    """After its credentials are gone: the cluster may take long to answer."""
    from umrs.admin import account_cascade

    _jobs, attempts = _running(store, slurm, 41, 3)
    revoked = []

    def revoke_user(_user):
        assert slurm.commands == []
        revoked.append(True)

    result = account_cascade.run_cascade(
        "alice",
        project=None,
        reason="gone",
        actor="ops",
        trigger="test",
        broker=SimpleNamespace(venue="", revoke_by_owner=lambda *_a, **_k: []),
        job_store=store,
        curve_provider=SimpleNamespace(revoke_user=revoke_user),
        in_process=in_process,
    )
    _slurm_answered()
    assert (result.jobs_cancelled, result.jobs_left, revoked) == (3, False, [True])
    assert sorted(slurm.cancelled) == ["41", "42", "43"]
    asked = [command.split()[0] for command in slurm.commands]
    assert asked == ["scancel", "squeue", "sacct"]
    assert result.scripts_on_slurm.count("Slurm job") == 3
    assert _who_asked(store, attempts) == {("ops", "gone")}


def test_the_command_line_says_what_may_still_run(capsys):
    from umrs.admin.account_cascade import CascadeResult
    from umrs.cli.admin.cascade import _print_result

    told = "Slurm job 41 may still run: the cluster did not answer (ConnectionError)"
    _print_result(CascadeResult("alice", "", "gone", "admin-cli", scripts_on_slurm=told))
    assert told in capsys.readouterr().out
