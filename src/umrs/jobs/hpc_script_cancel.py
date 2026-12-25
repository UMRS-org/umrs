"""End on Slurm what a cancelled ``hpc_script`` job still runs there.

The durable job is cancelled first, so no retry can start; then the Slurm job
of the attempt that this cancel ended is cancelled. Its id is the one
``sbatch`` gave to that attempt, never one from the request or from an earlier
attempt. The answer says what Slurm said: a job that could not be reached is
reported as possibly still running.

A script that is being handed to Slurm at that moment has no id yet. The
scheduler cancels it when ``sbatch`` returns
(:meth:`.hpc_script.HpcScriptBackend.withdraw_job`).
"""

from __future__ import annotations

import asyncio
import logging
import re
import shlex
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, NamedTuple

from .models import Job, JobAttempt, JobType

logger = logging.getLogger(__name__)

#: The whole time one cancel may wait for the cluster.
_TIMEOUT_S = 20
#: How many jobs the answer names.
_NAMED = 5
THREAD_NAME = "hpc-script-cancel"
#: The script path is the user's text, so only the last fields count.
_REF = re.compile(r"hpc_script\|.*\|slurm=(\d+)(?:\|cluster=([^|\s]+))?", re.DOTALL)


class SlurmJob(NamedTuple):
    """A job id, and its cluster when it is not the login's own."""

    id: str
    cluster: str = ""

    def __str__(self) -> str:
        where = f" on cluster {self.cluster}" if self.cluster else ""
        return f"Slurm job {self.id}{where}"


def slurm_job_of(backend_ref: str | None) -> SlurmJob | None:
    """The Slurm job *backend_ref* ends with, or None."""
    match = _REF.fullmatch(backend_ref or "")
    return SlurmJob(match.group(1), match.group(2) or "") if match else None


@dataclass(frozen=True)
class _Answer:
    """What Slurm said to a cancel; *queue* is None when it did not list it."""

    refused: str
    queue: dict[str, str] | None

    def about(self, job: SlurmJob) -> str:
        if self.queue is not None and job.id not in self.queue:
            return f"{job} is not in the queue any more"
        state = (self.queue or {}).get(job.id, "")
        if not self.refused:
            return f"{job} is being cancelled ({state or 'end not confirmed'})"
        runs = f"is still {state}" if state else "may still run"
        return f"{job} {runs}: {self.refused}"


def _on(cluster: str) -> str:
    return f" -M {shlex.quote(cluster)}" if cluster else ""


async def scancel(ssh: Any, slurm_ids: list[str], cluster: str = "") -> str:
    """Ask Slurm to cancel *slurm_ids* on *cluster*; why it refused, or ''."""
    command = f"scancel{_on(cluster)} {' '.join(slurm_ids)}"
    result = await ssh.run_remote(command, timeout=_TIMEOUT_S)
    if result.returncode == 0:
        return ""
    return f"scancel failed: {result.stderr.strip()[:200] or result.returncode}"


async def _queue(ssh: Any, slurm_ids: list[str], cluster: str) -> dict[str, str] | None:
    """The state of those still in the queue (an array under its own id)."""
    command = f"squeue{_on(cluster)} -h -j {','.join(slurm_ids)} -o '%F %T' 2>&1"
    result = await ssh.run_remote(command, timeout=_TIMEOUT_S)
    if result.returncode != 0:
        return {} if "invalid job id" in result.stdout.lower() else None
    rows = (line.split() for line in result.stdout.splitlines())
    return {row[0]: row[1] for row in rows if len(row) == 2}


async def _ask(jobs: list[SlurmJob]) -> dict[SlurmJob, str]:
    from . import hpc_script

    ssh = await hpc_script._default_ssh_factory()
    told: dict[SlurmJob, str] = {}
    for cluster in sorted({job.cluster for job in jobs}):
        there = [job for job in jobs if job.cluster == cluster]
        ids = [job.id for job in there]
        refused = await scancel(ssh, ids, cluster)
        answer = _Answer(refused, await _queue(ssh, ids, cluster))
        told.update({job: answer.about(job) for job in there})
    return told


def _answers(jobs: list[SlurmJob]) -> dict[SlurmJob, str]:
    """:func:`_ask` on an event loop of its own: the caller may run in one."""

    async def bounded() -> dict[SlurmJob, str]:
        return await asyncio.wait_for(_ask(jobs), _TIMEOUT_S)

    try:
        with ThreadPoolExecutor(1) as thread:
            return thread.submit(lambda: asyncio.run(bounded())).result()
    except Exception as exc:  # reported in the answer
        logger.warning("scancel %s not confirmed", jobs, exc_info=True)
        lost = _Answer(f"the cluster did not answer ({type(exc).__name__})", None)
        return {job: lost.about(job) for job in jobs}


def _ended_with(store: Any, job: Job) -> JobAttempt | None:
    """The attempt the cancel of *job* ended (not one that ended before)."""
    since = job.last_state_change_at
    for attempt in store.get_attempts_for_job(job.job_id):
        cancelled = (attempt.exit_reason or "").startswith("cancelled: ")
        if cancelled and since and attempt.ended_at and attempt.ended_at >= since:
            return attempt
    return None


def _elsewhere(store: Any, job: Job, attempt: JobAttempt) -> str:
    """Why *attempt* is not this site's to cancel, or ''. A job without a
    venue may be run by any site: then the site its submit recorded counts."""
    if job.venue == store.site_name:
        return ""
    recorded = (attempt.metrics or {}).get("hpc_identity") or {}
    ran_at = job.venue or str(recorded.get("site") or "")
    if ran_at == store.site_name:
        return ""
    if not ran_at:
        return "the site that ran it is not recorded; it may still run"
    return f"it ran at another site ({ran_at}) and may still run there"


def _without_an_id(attempt: JobAttempt) -> str:
    if not attempt.backend_ref:
        return "if Slurm still accepts it, it is cancelled there at once"
    return "it never reached Slurm"


def _sort_out(
    store: Any, jobs: list[Job]
) -> tuple[dict[str, str], dict[str, SlurmJob]]:
    """By attempt id: what is known without the cluster, and the Slurm jobs
    to cancel."""
    notes: dict[str, str] = {}
    on_slurm: dict[str, SlurmJob] = {}
    for job in jobs:
        attempt = _ended_with(store, job)
        if attempt is None:
            continue  # it was not running
        slurm_job = slurm_job_of(attempt.backend_ref)
        note = _elsewhere(store, job, attempt)
        if note or slurm_job is None:
            notes[attempt.attempt_id] = note or _without_an_id(attempt)
        else:
            on_slurm[attempt.attempt_id] = slurm_job
    return notes, on_slurm


def _cancel_there(store: Any, on_slurm: dict[str, SlurmJob]) -> dict[str, str]:
    told = _answers(list(on_slurm.values()))
    notes = {attempt_id: told[job] for attempt_id, job in on_slurm.items()}
    _keep(store, notes)
    return notes


def _keep(store: Any, notes: dict[str, str]) -> None:
    for attempt_id, note in notes.items():
        store.update_attempt_status_detail(attempt_id, note)


def _cancel_there_later(store: Any, on_slurm: dict[str, SlurmJob]) -> dict[str, str]:
    """:func:`_cancel_there` in a thread; what can be said before it ends."""

    def run() -> None:
        try:
            notes = _cancel_there(store, on_slurm)
            logger.info("cancelled scripts: %s", "; ".join(notes.values()))
        except Exception:
            logger.warning("cancelled scripts: no result kept", exc_info=True)

    notes = {
        attempt_id: f"{job} is being asked to end and may still run; the result "
        "will be in the job's status detail"
        for attempt_id, job in on_slurm.items()
    }
    _keep(store, notes)
    threading.Thread(target=run, name=THREAD_NAME).start()
    return notes


def stop_scripts(store: Any, cancelled: Iterable[Job], *, wait: bool = True) -> str:
    """Cancel on Slurm the script jobs among the just *cancelled* jobs, with
    one request for all. What became of them, for the answer ('' when none was
    running); it is kept as the status detail of the attempts too. Without
    *wait* the cluster is asked in a thread, for a caller that serves others.
    Never raises: the jobs are cancelled in UMRS already."""
    scripts = [job for job in cancelled if job.job_type == JobType.HPC_SCRIPT]
    if not scripts:
        return ""
    try:
        known, on_slurm = _sort_out(store, scripts)
        _keep(store, known)
        ask = _cancel_there if wait else _cancel_there_later
        notes = [*known.values(), *(ask(store, on_slurm).values() if on_slurm else ())]
    except Exception:
        logger.warning("cancelled scripts not followed to Slurm", exc_info=True)
        return "it is not known whether the script still runs on Slurm"
    more = f"; and {len(notes) - _NAMED} more" if len(notes) > _NAMED else ""
    return "; ".join(notes[:_NAMED]) + more


__all__ = ["SlurmJob", "scancel", "slurm_job_of", "stop_scripts"]
