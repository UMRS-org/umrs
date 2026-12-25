"""Cancelling a script job ends it on Slurm, or the answer says that it may
still run. On a real PostgreSQL (skipped without one); Slurm is a fake."""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace

import pytest
import test_fan_out
from fastapi import HTTPException
from umrs.jobs import hpc_script
from umrs.jobs.hpc_script_cancel import slurm_id_of
from umrs.jobs.models import JobType
from umrs.jobs.scheduler import Scheduler
from umrs.jobs.store import JobStore

pytestmark = test_fan_out.pytestmark
database_url = test_fan_out.database_url
pool = test_fan_out.pool
store = test_fan_out.store
_alice = test_fan_out._alice


class _Slurm:
    """A login node with the jobs of *queue* (id to state)."""

    def __init__(self) -> None:
        self.queue: dict[str, str] = {}
        self.cancelled: list[str] = []
        self.refuses = ""
        self.down = False
        self.on_sbatch = lambda: None

    async def factory(self) -> _Slurm:
        if self.down:
            raise ConnectionError("no route")
        return self

    async def run_remote(self, command: str, **_kw) -> SimpleNamespace:
        answer = {"sbatch": self._sbatch, "scancel": self._scancel, "squeue": self._squeue}
        code, stdout, stderr = answer[command.split()[0]](command)
        return SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr, ok=code == 0)

    def _sbatch(self, _command: str) -> tuple[int, str, str]:
        self.queue["900"] = "PENDING"
        self.on_sbatch()
        return 0, "Submitted batch job 900\n", ""

    def _scancel(self, command: str) -> tuple[int, str, str]:
        if self.refuses:
            return 1, "", self.refuses
        ids = command.split()[1:]
        self.cancelled += ids
        self.queue.update({job: "COMPLETING" for job in ids if job in self.queue})
        return 0, "", ""

    def _squeue(self, command: str) -> tuple[int, str, str]:
        asked = command.split()[3].split(",")
        rows = [f"{job} {self.queue[job]}" for job in asked if job in self.queue]
        if not rows:
            return 1, "slurm_load_jobs error: Invalid job id specified\n", ""
        return 0, "\n".join(rows) + "\n", ""


@pytest.fixture
def slurm(monkeypatch):
    slurm = _Slurm()
    monkeypatch.setattr(hpc_script, "_default_ssh_factory", slurm.factory)
    return slurm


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
    script = "hpc_script|script=/x|slurm=7"  # the path is the user's text
    assert slurm_id_of(f"{script}|slurm=41") == "41"
    assert slurm_id_of(f"{script}|degraded=no_ssh") == ""
    assert slurm_id_of("research_loop|slurm=41") == slurm_id_of(None) == ""


@pytest.mark.parametrize(
    ("refuses", "told"),
    [("", "cancelled while it was submitted (hpc"), ("busy", "Slurm job 900 may still run")],
)
def test_a_cancel_while_sbatch_runs_reaches_the_new_slurm_job(
    store, slurm, monkeypatch, refuses, told
):
    job = _script(store)
    monkeypatch.setattr(hpc_script, "_ledger_pending", lambda *_a: None)
    monkeypatch.setattr(hpc_script, "_ledger_after", lambda *_a: None)
    answers = []

    def cancel_meanwhile():
        from umrs.jobs.hpc_script_cancel import stop_scripts

        answers.append(stop_scripts(store, store.cancel_job(job)))
        slurm.refuses = refuses

    slurm.on_sbatch = cancel_meanwhile
    identity = SimpleNamespace(to_metrics=dict)
    backend = hpc_script.HpcScriptBackend(ssh=slurm.factory, identity=lambda _job: identity)
    asyncio.run(Scheduler(store, lambda _type: backend)._schedule_job(job))
    assert answers == ["if Slurm still accepts it, it is cancelled there at once"]
    assert slurm.cancelled == ([] if refuses else ["900"])
    (attempt,) = store.get_attempts_for_job(job)
    assert told in attempt.status_detail
    assert store.get_job(job).status.value == "cancelled"


def test_the_zeromq_cancel_and_the_account_cascade_reach_slurm_too(store, slurm):
    from umrs.admin.account_cascade import cancel_owner_jobs
    from umrs.server.job_tracking_handler import DurableJobCommandBackend

    first, second = _script(store), _script(store)
    _runs_as(store, slurm, first, "41")
    _runs_as(store, slurm, second, "42")
    reply = json.loads(DurableJobCommandBackend(store).cancel("alice", json.dumps({"job_id": first})))
    assert reply["status"] == "ok" and "Slurm job 41 is being cancelled" in reply["message"]
    cancel_owner_jobs(store, "alice", None, reason="gone", broadcast=True)
    assert slurm.cancelled == ["41", "42"]
