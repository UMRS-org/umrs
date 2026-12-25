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

    async def factory(self) -> _Slurm:
        if self.down:
            raise ConnectionError("no route")
        return self

    async def run_remote(self, command: str, **_kw) -> SimpleNamespace:
        self.commands.append(command)
        answer = {"sbatch": self._sbatch, "scancel": self._scancel, "squeue": self._squeue}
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


def _cancel(store, job: str, caller=None):
    from umrs.api.jobs import cancel_job

    return asyncio.run(
        cancel_job(job, reason="stop", caller=caller or _alice(), store=store)
    ).message


def test_a_running_script_is_cancelled_on_slurm(store, slurm):
    job = _script(store)
    attempt = _runs_as(store, slurm, job, "41")
    slurm.queue["42"] = "RUNNING"  # somebody else's
    told = "Slurm job 41 is being cancelled (COMPLETING)"
    assert _cancel(store, job) == f"Job cancelled: stop. {told}"
    assert slurm.cancelled == ["41"]
    assert store.get_attempt(attempt).status_detail == told
    assert store.get_job(job).status.value == "cancelled"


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
    assert _cancel(store, job) == "Job cancelled: stop"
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
    assert store.get_attempt(attempt).status_detail == told


@pytest.mark.parametrize("in_process", [False, True], ids=["command line", "server"])
def test_a_lost_account_ends_its_scripts_with_one_request(store, slurm, in_process):
    """After its credentials are gone: the cluster may take long to answer."""
    from umrs.admin import account_cascade

    for slurm_id in ("41", "42", "43"):
        _runs_as(store, slurm, _script(store), slurm_id)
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
    assert [command.split()[0] for command in slurm.commands] == ["scancel", "squeue"]
    assert result.scripts_on_slurm.count("Slurm job") == 3


def test_the_command_line_says_what_may_still_run(capsys):
    from umrs.admin.account_cascade import CascadeResult
    from umrs.cli.admin.cascade import _print_result

    told = "Slurm job 41 may still run: the cluster did not answer (ConnectionError)"
    _print_result(CascadeResult("alice", "", "gone", "admin-cli", scripts_on_slurm=told))
    assert told in capsys.readouterr().out
