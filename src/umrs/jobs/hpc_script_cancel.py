"""End on Slurm what a cancelled ``hpc_script`` job still runs there.

The durable job is cancelled first, so no retry can start; then the Slurm job
of the attempt that this cancel ended is cancelled. Its id is the one
``sbatch`` gave to that attempt, never one from the request or from an earlier
attempt. The answer says what Slurm said: a job that could not be reached is
reported as possibly still running. What is known is also kept as a cancel
record (:mod:`.cancel_record`, ADR-139 D-5) in the metrics of the attempt:
requested, acknowledged by ``scancel``, and cancelled only once Slurm's
accounting reports the end.

A script that is being handed to Slurm at that moment has no id yet. The
scheduler cancels it when ``sbatch`` returns
(:meth:`.hpc_script.HpcScriptBackend.withdraw_job`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import shlex
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple

from umrs.shared.slurm_accounting import TERMINAL_STATES

from .cancel_record import (
    ACKNOWLEDGED,
    CANCEL_KEY,
    NOT_SUBMITTED,
    Requester,
    advance,
    at_cancel,
    for_job,
    opened,
)
from .models import Job, JobAttempt, JobType

logger = logging.getLogger(__name__)

#: The whole time one cancel may wait for scancel and squeue.
_TIMEOUT_S = 20
#: What accounting may take on top, per cluster: it only adds the witness,
#: and a slow slurmdbd must not cost the answer scancel already gave.
_ACCOUNTING_TIMEOUT_S = 5
#: How long after Slurm accepted a cancel its accounting is still asked for
#: the end (:func:`follow_up`). A record older than this stays as it is.
FOLLOW_UP_MAX_AGE = timedelta(hours=24)
#: How many records one follow-up asks about.
FOLLOW_UP_BATCH = 50
#: The whole time one follow-up may wait for the login and for accounting.
_FOLLOW_UP_TIMEOUT_S = 20
#: How many jobs the answer names.
_NAMED = 5
THREAD_NAME = "hpc-script-cancel"
#: The script path is the user's text, so only the last fields count.
_REF = re.compile(r"hpc_script\|.*\|slurm=(\d+)(?:\|cluster=([^|\s]+))?", re.DOTALL)
#: Where the id of an array task, a step or a part of a job leaves its job's.
_TASK_SUFFIX = re.compile(r"[_.+]")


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


class _Said(NamedTuple):
    """What is known of one attempt: the sentence for the answer, whether
    Slurm accepted the cancel, and the state its accounting reports for a job
    that ended ('' when it has not, or accounting did not say)."""

    note: str
    acknowledged: bool = False
    witness: str = ""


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

    def said(self, job: SlurmJob, ended: dict[str, str] | None = None) -> _Said:
        """*ended*: the accounting state of the jobs that ended. An empty
        queue is no witness: the job may have ended on its own, and an
        unknown id lists nothing either. Only accounting confirms."""
        return _Said(self.about(job), not self.refused, (ended or {}).get(job.id, ""))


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


def _ended_states(listing: str) -> dict[str, str]:
    """By job id, the accounting state of each job in *listing* (``sacct -X
    -P`` rows of ``JobID|State``) whose every task has ended. An array is
    kept under its own id with the states of its tasks, comma separated;
    ``CANCELLED by <uid>`` is ``CANCELLED``."""
    seen: dict[str, set[str]] = {}
    for line in listing.splitlines():
        job_id, _, state = line.strip().partition("|")
        words = state.split()
        if job_id and words:
            own_id = _TASK_SUFFIX.split(job_id, maxsplit=1)[0]
            seen.setdefault(own_id, set()).add(words[0].rstrip("+"))
    return {
        job_id: ",".join(sorted(states))
        for job_id, states in seen.items()
        if states <= TERMINAL_STATES
    }


async def _accounting(ssh: Any, slurm_ids: list[str], cluster: str) -> dict[str, str]:
    """What Slurm's accounting says ended, by job id (:func:`_ended_states`),
    under a short bound of its own. Never raises: without accounting a
    cancel stays unconfirmed, it does not become unknown."""
    ids = ",".join(slurm_ids)
    command = f"sacct{_on(cluster)} -n -X -P -j {ids} -o JobID,State"
    ask = ssh.run_remote(command, timeout=_ACCOUNTING_TIMEOUT_S)
    try:
        result = await asyncio.wait_for(ask, _ACCOUNTING_TIMEOUT_S)
    except Exception:
        logger.warning("sacct %s gave no answer", ids, exc_info=True)
        return {}
    return _ended_states(result.stdout) if result.returncode == 0 else {}


async def _cancel_and_list(jobs: list[SlurmJob]) -> tuple[Any, dict[str, _Answer]]:
    """scancel and squeue, cluster by cluster: the login, and by cluster
    what Slurm said."""
    from . import hpc_script

    ssh = await hpc_script._default_ssh_factory()
    answers: dict[str, _Answer] = {}
    for cluster in sorted({job.cluster for job in jobs}):
        ids = [job.id for job in jobs if job.cluster == cluster]
        refused = await scancel(ssh, ids, cluster)
        answers[cluster] = _Answer(refused, await _queue(ssh, ids, cluster))
    return ssh, answers


async def _ask(jobs: list[SlurmJob]) -> dict[SlurmJob, _Said]:
    """Cancel *jobs* within the cancel's time, then ask accounting about
    them: what scancel answered is settled before, so an accounting that
    hangs costs only the witness."""
    ssh, answers = await asyncio.wait_for(_cancel_and_list(jobs), _TIMEOUT_S)
    told: dict[SlurmJob, _Said] = {}
    for cluster, answer in answers.items():
        there = [job for job in jobs if job.cluster == cluster]
        ended = await _accounting(ssh, [job.id for job in there], cluster)
        told.update({job: answer.said(job, ended) for job in there})
    return told


def _answers(jobs: list[SlurmJob]) -> dict[SlurmJob, _Said]:
    """:func:`_ask` on an event loop of its own: the caller may run in one."""
    try:
        with ThreadPoolExecutor(1) as thread:
            return thread.submit(lambda: asyncio.run(_ask(jobs))).result()
    except Exception as exc:  # reported in the answer
        logger.warning("scancel %s not confirmed", jobs, exc_info=True)
        lost = _Answer(f"the cluster did not answer ({type(exc).__name__})", None)
        return {job: lost.said(job) for job in jobs}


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


@dataclass
class _Sorted:
    """The cancelled jobs, sorted. By attempt id: *known*, what can be said
    without the cluster; *on_slurm*, the Slurm jobs to cancel; *opened*, the
    cancel record of every attempt the cancel ended. *idle*: the records of
    the jobs that had no attempt to end."""

    known: dict[str, _Said] = field(default_factory=dict)
    on_slurm: dict[str, SlurmJob] = field(default_factory=dict)
    opened: dict[str, dict[str, Any]] = field(default_factory=dict)
    idle: list[dict[str, Any]] = field(default_factory=list)

    def records(self) -> list[dict[str, Any]]:
        return [*self.idle, *self.opened.values()]


def _place_script(
    found: _Sorted, store: Any, job: Job, attempt: JobAttempt
) -> str | None:
    """Sort a script's *attempt* into *found*; the Slurm id it had, if any."""
    slurm_job = slurm_job_of(attempt.backend_ref)
    note = _elsewhere(store, job, attempt)
    if note:
        found.known[attempt.attempt_id] = _Said(note)
    elif slurm_job is None:
        # Without a reference sbatch may still return an id (the scheduler
        # then cancels it): only one that never reached Slurm has ended.
        never = NOT_SUBMITTED if attempt.backend_ref else ""
        found.known[attempt.attempt_id] = _Said(_without_an_id(attempt), witness=never)
    else:
        found.on_slurm[attempt.attempt_id] = slurm_job
    return slurm_job.id if slurm_job else None


def _sort_out(store: Any, jobs: list[Job], requester: Requester | None) -> _Sorted:
    """Open the cancel record of each of *jobs* and sort out what is left to
    do, with one read of their attempts and no write. Only a script has a
    Slurm job of its own to cancel here; the attempt of any other job gets
    its record as the cancel left it."""
    found = _Sorted()
    attempts = store.get_attempts_for_jobs([job.job_id for job in jobs])
    for job in jobs:
        seen = at_cancel(job, attempts.get(job.job_id, ()))
        attempt = seen.ended
        if attempt is None:  # it was not running
            found.idle.append(for_job(job, requester, seen))
            continue
        slurm_id = None
        if job.job_type == JobType.HPC_SCRIPT:
            slurm_id = _place_script(found, store, job, attempt)
        else:
            found.known[attempt.attempt_id] = _Said("")
        found.opened[attempt.attempt_id] = for_job(
            job, requester, seen, scheduler_job_id=slurm_id
        )
    return found


def _keep_one(store: Any, attempt_id: str, note: str, record: dict[str, Any]) -> None:
    """Keep one attempt's sentence and record; a store error costs only
    this one (the cancel on Slurm and the other records do not depend on
    it)."""
    try:
        if note:
            store.update_attempt_status_detail(attempt_id, note)
        store.update_attempt_metrics(attempt_id, {CANCEL_KEY: record})
    except Exception:
        logger.warning("cancel record of %s not kept", attempt_id, exc_info=True)


def _keep(
    store: Any, said: dict[str, _Said], opened: dict[str, dict[str, Any]]
) -> None:
    """Keep the sentence as the attempt's status detail and the record, moved
    on by what was said, in its metrics. The whole record is written each
    time: the store replaces the key, it does not merge into it."""
    for attempt_id, told in said.items():
        opened[attempt_id] = advance(
            opened[attempt_id], acknowledged=told.acknowledged, witness=told.witness
        )
        _keep_one(store, attempt_id, told.note, opened[attempt_id])


def _settle(store: Any, found: _Sorted) -> dict[str, _Said]:
    """Cancel on Slurm first, then write: no record write can keep a script
    running. What Slurm said, by attempt id."""
    told = _answers(list(found.on_slurm.values())) if found.on_slurm else {}
    asked = {attempt_id: told[job] for attempt_id, job in found.on_slurm.items()}
    _keep(store, {**found.known, **asked}, found.opened)
    return asked


def _settle_later(store: Any, found: _Sorted) -> dict[str, _Said]:
    """:func:`_settle` in a thread, with every record write, for a caller
    that serves others; what can be said before it ends. The records the
    caller gets stay as they were opened: the thread moves on copies of its
    own, and the attempt's metrics hold the result."""
    later = dataclasses.replace(found, opened=dict(found.opened))

    def run() -> None:
        try:
            said = _settle(store, later)
            logger.info("cancelled scripts: %s", "; ".join(_notes(said)))
        except Exception:
            logger.warning("cancelled scripts: no result kept", exc_info=True)

    said = {
        attempt_id: _Said(
            f"{job} is being asked to end and may still run; the result "
            "will be in the job's status detail"
        )
        for attempt_id, job in found.on_slurm.items()
    }
    _keep(store, said, dict(found.opened))
    if found.known or found.on_slurm:
        threading.Thread(target=run, name=THREAD_NAME).start()
    return said


def _notes(said: dict[str, _Said]) -> list[str]:
    return [told.note for told in said.values() if told.note]


class Stopped(NamedTuple):
    """What became of cancelled jobs: the sentence for the answer, and the
    cancel record of each job as far as it is known now."""

    note: str
    records: list[dict[str, Any]]


def _not_followed(jobs: list[Job], requester: Requester | None) -> Stopped:
    """Nothing could be found out: every job counts as only requested."""
    scripts = any(job.job_type == JobType.HPC_SCRIPT for job in jobs)
    note = "it is not known whether the script still runs on Slurm" if scripts else ""
    return Stopped(note, [opened(requester) for _job in jobs])


def stop_and_record(
    store: Any,
    cancelled: Iterable[Job],
    *,
    wait: bool = True,
    requester: Requester | None = None,
) -> Stopped:
    """Cancel on Slurm the script jobs among the just *cancelled* jobs, with
    one request for all, and keep a cancel record (``jobs.cancel_record``) in
    the metrics of every attempt the cancel ended, naming *requester*. The
    sentence says what became of the scripts ('' when none was running); it is
    kept as the status detail of their attempts too. Without *wait* the
    cluster is asked in a thread, for a caller that serves others. Never
    raises: the jobs are cancelled in UMRS already."""
    jobs = list(cancelled)
    try:
        found = _sort_out(store, jobs, requester)
        asked = (_settle if wait else _settle_later)(store, found)
        notes = [*_notes(found.known), *_notes(asked)]
    except Exception:
        logger.warning("cancelled jobs not followed to Slurm", exc_info=True)
        return _not_followed(jobs, requester)
    more = f"; and {len(notes) - _NAMED} more" if len(notes) > _NAMED else ""
    return Stopped("; ".join(notes[:_NAMED]) + more, found.records())


def stop_scripts(
    store: Any,
    cancelled: Iterable[Job],
    *,
    wait: bool = True,
    requester: Requester | None = None,
) -> str:
    """The sentence of :func:`stop_and_record`, for a caller that only
    reports it."""
    return stop_and_record(store, cancelled, wait=wait, requester=requester).note


class _Waiting(NamedTuple):
    """An attempt whose cancel Slurm accepted and whose end is not known."""

    attempt_id: str
    record: dict[str, Any]
    job: SlurmJob


def _acknowledged_since(record: dict[str, Any], since: datetime) -> bool:
    """Slurm accepted the cancel of *record* at or after *since*; a time
    that cannot be read counts as too old."""
    try:
        at = datetime.fromisoformat(str(record.get("acknowledged_at")))
    except ValueError:
        return False
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return at >= since


def _unconfirmed(attempt: JobAttempt) -> _Waiting | None:
    """*attempt* as one to ask accounting about: its record is acknowledged,
    has no witness yet and names the Slurm job the attempt was given. A
    record whose scancel was refused is only requested and is never asked
    about: accounting cannot say that this cancel ended the job."""
    record = (attempt.metrics or {}).get(CANCEL_KEY)
    slurm_job = slurm_job_of(attempt.backend_ref)
    if not isinstance(record, dict) or slurm_job is None:
        return None
    if record.get("state") != ACKNOWLEDGED or record.get("witness"):
        return None
    if record.get("scheduler_job_id") != slurm_job.id:
        return None
    return _Waiting(attempt.attempt_id, record, slurm_job)


def _waiting(store: Any, now: datetime) -> list[_Waiting]:
    """The records to ask about now, with two reads: the attempts with an
    acknowledged record of the scripts cancelled within the bound, and their
    jobs (a job that ran at another site is not asked about here: the same
    id names another job on this site's Slurm)."""
    since = now - FOLLOW_UP_MAX_AGE
    attempts = store.get_cancel_acknowledged_attempts(since, FOLLOW_UP_BATCH)
    attempts = list(attempts)[:FOLLOW_UP_BATCH]
    jobs = store.get_jobs_batch(sorted({attempt.job_id for attempt in attempts}))
    found = []
    for attempt in attempts:
        job, waiting = jobs.get(attempt.job_id), _unconfirmed(attempt)
        if job is None or waiting is None or _elsewhere(store, job, attempt):
            continue
        if _acknowledged_since(waiting.record, since):
            found.append(waiting)
    return found


async def _ended(jobs: list[SlurmJob]) -> dict[SlurmJob, str]:
    """The accounting state of those of *jobs* that ended, with one sacct
    per cluster for all of them."""
    from . import hpc_script

    ssh = await hpc_script._default_ssh_factory()
    ended: dict[SlurmJob, str] = {}
    for cluster in sorted({job.cluster for job in jobs}):
        ids = sorted({job.id for job in jobs if job.cluster == cluster})
        states = await _accounting(ssh, ids, cluster)
        ended.update({SlurmJob(id_, cluster): state for id_, state in states.items()})
    return ended


async def _follow_up(store: Any, now: datetime) -> int:
    waiting = _waiting(store, now)
    if not waiting:
        return 0
    asked = _ended([found.job for found in waiting])
    ended = await asyncio.wait_for(asked, _FOLLOW_UP_TIMEOUT_S)
    moved = 0
    for found in waiting:
        witness = ended.get(found.job, "")
        if witness:
            note = f"{found.job} ended: accounting reports {witness}"
            record = advance(found.record, witness=witness, at=now)
            _keep_one(store, found.attempt_id, note, record)
            moved += 1
    return moved


async def follow_up(store: Any, *, now: datetime | None = None) -> int:
    """Ask accounting again about the scripts whose cancel Slurm accepted
    and whose end it had not reported when the cancel was answered, and move
    their records on (``cancel_record.advance``); how many got a witness.

    The rule stays the record's: a job that accounting reports ``CANCELLED``
    becomes ``cancelled``; one that ended in another way gets that state as
    its witness and stays ``cancel_acknowledged``; one still running is left
    alone and asked about again. The status detail of the attempt is
    replaced by what accounting said.

    Bounded: only records acknowledged within :data:`FOLLOW_UP_MAX_AGE`
    (after it a record stays ``cancel_acknowledged`` for good: accounting is
    not asked about it any more), at most :data:`FOLLOW_UP_BATCH` records,
    the newest cancel first, one sacct per cluster for all of them, and
    :data:`_FOLLOW_UP_TIMEOUT_S` for the whole. Nothing is announced: the
    job's cancel event was sent when it was cancelled, and a watcher takes
    every job event for the job's end. Never raises: the caller is a pass
    that has other work, and what was not learnt now is asked again."""
    try:
        moved = await _follow_up(store, now or datetime.now(timezone.utc))
    except Exception:
        logger.warning("cancelled scripts not followed up", exc_info=True)
        return 0
    if moved:
        logger.info("cancelled scripts: accounting confirmed the end of %d", moved)
    return moved


__all__ = [
    "FOLLOW_UP_BATCH",
    "FOLLOW_UP_MAX_AGE",
    "SlurmJob",
    "Stopped",
    "follow_up",
    "scancel",
    "slurm_job_of",
    "stop_and_record",
    "stop_scripts",
]
