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
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .models import Job, JobAttempt, JobType

logger = logging.getLogger(__name__)

#: The whole time one cancel may wait for the cluster.
_TIMEOUT_S = 20
#: How many jobs the answer names.
_NAMED = 5
#: The script path is the user's text, so only the last field is the id.
_REF = re.compile(r"hpc_script\|.*\|slurm=(\d+)", re.DOTALL)


def slurm_id_of(backend_ref: str | None) -> str:
    """The Slurm job id *backend_ref* ends with, or ''."""
    match = _REF.fullmatch(backend_ref or "")
    return match.group(1) if match else ""


@dataclass(frozen=True)
class _Answer:
    """What Slurm said to a cancel; *queue* is None when it did not list it."""

    refused: str
    queue: dict[str, str] | None

    def about(self, slurm_id: str) -> str:
        if self.queue is not None and slurm_id not in self.queue:
            return f"Slurm job {slurm_id} is not in the queue any more"
        state = (self.queue or {}).get(slurm_id, "")
        if not self.refused:
            return f"Slurm job {slurm_id} is being cancelled ({state or 'end not confirmed'})"
        runs = f"is still {state}" if state else "may still run"
        return f"Slurm job {slurm_id} {runs}: {self.refused}"


async def scancel(ssh: Any, slurm_ids: list[str]) -> str:
    """Ask Slurm to cancel *slurm_ids*; why it refused, or ''."""
    result = await ssh.run_remote(f"scancel {' '.join(slurm_ids)}", timeout=_TIMEOUT_S)
    if result.returncode == 0:
        return ""
    return f"scancel failed: {result.stderr.strip()[:200] or result.returncode}"


async def _queue(ssh: Any, slurm_ids: list[str]) -> dict[str, str] | None:
    """The state of those still in the queue (an array under its own id)."""
    command = f"squeue -h -j {','.join(slurm_ids)} -o '%F %T' 2>&1"
    result = await ssh.run_remote(command, timeout=_TIMEOUT_S)
    if result.returncode != 0:
        return {} if "invalid job id" in result.stdout.lower() else None
    rows = (line.split() for line in result.stdout.splitlines())
    return {row[0]: row[1] for row in rows if len(row) == 2}


async def _ask(slurm_ids: list[str]) -> _Answer:
    from . import hpc_script

    ssh = await hpc_script._default_ssh_factory()
    refused = await scancel(ssh, slurm_ids)
    return _Answer(refused, await _queue(ssh, slurm_ids))


def _answer_of(slurm_ids: list[str]) -> _Answer:
    """:func:`_ask` on an event loop of its own: the caller may run in one."""

    async def bounded() -> _Answer:
        return await asyncio.wait_for(_ask(slurm_ids), _TIMEOUT_S)

    try:
        with ThreadPoolExecutor(1) as thread:
            return thread.submit(lambda: asyncio.run(bounded())).result()
    except Exception as exc:  # noqa: BLE001 — reported in the answer
        logger.warning("scancel %s not confirmed", slurm_ids, exc_info=True)
        return _Answer(f"the cluster did not answer ({type(exc).__name__})", None)


def _ended_with(store: Any, job: Job) -> JobAttempt | None:
    """The attempt the cancel of *job* ended (not one that ended before)."""
    since = job.last_state_change_at
    for attempt in store.get_attempts_for_job(job.job_id):
        cancelled = (attempt.exit_reason or "").startswith("cancelled: ")
        if cancelled and since and attempt.ended_at and attempt.ended_at >= since:
            return attempt
    return None


def _without_an_id(store: Any, job: Job, attempt: JobAttempt) -> str:
    """Why there is no Slurm job to cancel here; '' when *attempt* has one."""
    if job.venue != store.site_name:
        return f"it ran at another site ({job.venue or 'unnamed'}) and may still run there"
    if not attempt.backend_ref:
        return "if Slurm still accepts it, it is cancelled there at once"
    return "" if slurm_id_of(attempt.backend_ref) else "it never reached Slurm"


def _stop(store: Any, jobs: list[Job]) -> list[str]:
    notes: dict[str, str] = {}
    slurm_ids: dict[str, str] = {}
    for job in jobs:
        attempt = _ended_with(store, job)
        if attempt is None:
            continue  # it was not running
        note = _without_an_id(store, job, attempt)
        notes[attempt.attempt_id] = note
        if not note:
            slurm_ids[attempt.attempt_id] = slurm_id_of(attempt.backend_ref)
    if slurm_ids:
        answer = _answer_of(list(slurm_ids.values()))
        notes.update({key: answer.about(slurm) for key, slurm in slurm_ids.items()})
    for attempt_id, note in notes.items():
        store.update_attempt_status_detail(attempt_id, note)
    return list(notes.values())


def stop_scripts(store: Any, cancelled: Iterable[Job]) -> str:
    """Cancel on Slurm the script jobs among the just *cancelled* jobs. What
    became of them, for the answer ('' when none was running); it is kept as
    the status detail of the attempts too. Never raises: the jobs are
    cancelled in UMRS already."""
    scripts = [job for job in cancelled if job.job_type == JobType.HPC_SCRIPT]
    if not scripts:
        return ""
    try:
        notes = _stop(store, scripts)
    except Exception:
        logger.warning("cancelled scripts not followed to Slurm", exc_info=True)
        return "it is not known whether the script still runs on Slurm"
    more = f"; and {len(notes) - _NAMED} more" if len(notes) > _NAMED else ""
    return "; ".join(notes[:_NAMED]) + more


__all__ = ["scancel", "slurm_id_of", "stop_scripts"]
