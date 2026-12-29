"""One round of the compute-node survey (ADR-141 slice 2).

A round surveys one node of each declared partition with a short batch job,
through the remote step lane's helper and nothing else: ``mkwd``, then
``survey-job`` (the helper composes the job script on the cluster), then
``submit``, a state read every ``POLL_SECONDS``, ``read-reply`` once the job
has COMPLETED, and ``rmwd``.

The round is a small state machine per partition. Its private progress (job
ids, workdirs, wall-clock times) lives beside the capability record in the
store (:mod:`umrs.server.site_capability_store`); every transition is one
``store.amend`` that writes the public entry and the private phase together.
A driver whose ``amend`` is refused has been displaced by a newer round: it
cancels its jobs and stops.

Whatever ends the driver, the entries still pending are closed (``interrupted``)
and the round is marked done. After a restart ``resume_round`` chases the
jobs the stored progress names and submits nothing. A staged workdir's job
that it finds was never recorded as submitted; the driver cancels a job whose
``submitted`` write fails, so an ending of such a job without a reply says
nothing about the node: its entry reads the soft ``interrupted``.

A store that fails is given a second try: a transition's amend is repeated
once, the closing amend ``CLOSE_TRIES`` times and the driver's first read of
the progress ``READ_TRIES`` times, each ``POLL_SECONDS`` apart. A driver that
could not read the progress still closes the round before it gives up.
The driver notes a job id before the store does, so a job whose ``submitted``
write fails is still cancelled.

A driver that ends early (its round expired, was taken over, or broke) sends
each live job one cancel, reads its state once and removes the workdir of a
job that is terminal by then. The workdir of a job still ending, of a cancel
that did not settle and of a submit whose job search failed stays on the
cluster: the step lane's sweep removes an idle ``checkup-`` workdir that no
live job runs.

Nothing private reaches the record: no job id, workdir, host name or round
id, and no text of an exception (through the executor it can hold the whole
ssh command line). Those go to the server log only.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from umrs.shared.slurm_accounting import TERMINAL_STATES

from .remote_slurm_step_executor import (
    _HELPER_ABSENT,
    _JOB_ID,
    _SCHEDULER_RC,
    _TRANSFER_TIMEOUT,
    _reason,
    _StepJob,
    _Unreachable,
)
from .site_capability_store import MIN_ROUND_INTERVAL_SEC, ROUND_EXPIRY_SEC, round_block
from .slurm_step_executor import QUEUED_STATES, UNKNOWN, UNREACHABLE, WALL_GRACE_SEC
from .step_executor import StepExecutionError

logger = logging.getLogger(__name__)

#: The survey job's own ``--time``.
TIME_LIMIT_SEC = 120
#: How long a survey job may wait for a node before it is cancelled.
PENDING_DEADLINE_SEC = 900
#: Slurm's own ``--deadline``: the wait, the run and the grace. It ends a job
#: this server lost track of.
SLURM_DEADLINE_SEC = PENDING_DEADLINE_SEC + TIME_LIMIT_SEC + WALL_GRACE_SEC
POLL_SECONDS = 15.0
#: How long a cancelled job is chased until Slurm reports it terminal.
CANCEL_SETTLE_SEC = 300
#: How long a job's state may stay unreadable before the entry is given up.
UNREADABLE_BUDGET_SEC = 600
#: The cap ``read-reply`` is called with.
REPLY_CAP_BYTES = 65536
_LOG_TAIL_BYTES = 4096
#: How often the closing amend is tried before the round is left to the
#: next round's takeover.
CLOSE_TRIES = 3
#: How often the driver reads the round's progress before it closes the
#: round unread.
READ_TRIES = 3
#: What sbatch says when the Slurm controller did not answer it. Such a
#: submit is no verdict on the job: its outcome is looked up like any other
#: unknown one, and the entry reads the soft ``unreachable``.
_CONTROLLER_DOWN = (
    "unable to contact slurm controller",
    "controller not responding",
    "connect failure",
    "connection refused",
)

_LIVE = ("submitted", "cancelling")
_UNREADABLE = (UNREACHABLE, UNKNOWN)


# ── seams ────────────────────────────────────────────────────────────────
# Each seam imports ``site_checkup`` when called, so a test replaces the seam
# with a function of the same signature.


def _with_measured(
    record: dict, partition: str, answer: dict, *, measured_at: str
) -> dict:
    from .site_checkup import with_measured

    return with_measured(record, partition, answer, measured_at=measured_at)


def _with_not_measured(record: dict, partition: str, reason: str, *, at: str) -> dict:
    from .site_checkup import with_not_measured

    return with_not_measured(record, partition, reason, at=at)


def _checked_reply(raw: bytes) -> dict:
    from .site_checkup import checked_compute_survey

    return checked_compute_survey(raw)


def _checkup_error() -> type[Exception]:
    from .site_checkup import CheckupError

    return CheckupError


def _no_python_error() -> type[Exception]:
    from .site_checkup import NoUsablePython

    return NoUsablePython


def _utc_text(epoch: float) -> str:
    from .site_checkup import utc_text

    return utc_text(epoch)


# ── the round's identity and its first progress ──────────────────────────


def new_round_id() -> str:
    return secrets.token_hex(6)


def _part(index: int, phase: str) -> dict[str, Any]:
    return {
        "index": index,
        "phase": phase,
        "workdir": "",
        "job_id": "",
        "submitted_at": None,
        "running_since": None,
        "unreadable_since": None,
        "cancel_since": None,
    }


def initial_progress(
    round_id: str, targets: list[Any], *, started_by: str, started_at: float
) -> dict[str, Any]:
    """The private progress a round starts with: a target with a refusal is
    done before the round begins, and a round with nothing to submit is done
    as a whole."""
    phases = {
        target.partition: "done" if target.refusal else "planned" for target in targets
    }
    return {
        "round": round_id,
        "state": "running" if "planned" in phases.values() else "done",
        "started_by": started_by,
        "started_at": float(started_at),
        "partitions": {
            target.partition: _part(target.index, phases[target.partition])
            for target in targets
        },
    }


class _TakenOver(Exception):
    """The store holds another round: this driver writes nothing more."""


@dataclass
class _Round:
    """What one driver holds: its tools and its own copy of the partitions'
    private progress (it is the only writer of its round)."""

    executor: Any
    store: Any
    round_id: str
    now: Callable[[], float]
    sleep: Callable[[float], None]
    started_at: float = 0.0
    parts: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: What the entries still pending read once the driver ends.
    end_reason: str = "interrupted"
    #: Partitions whose job a restarted server found for a staged workdir:
    #: nobody recorded that submission.
    unseen: set[str] = field(default_factory=set)


def _job_name(ctx: _Round, name: str) -> str:
    return f"umrs-checkup-{ctx.round_id}-{ctx.parts[name]['index']}"


def _prefix(ctx: _Round, name: str) -> str:
    return f"checkup-{ctx.round_id}-{ctx.parts[name]['index']}-"


# ── store writes ─────────────────────────────────────────────────────────


def _write(
    ctx: _Round,
    name: str,
    *,
    reason: str = "",
    answer: dict | None = None,
    **fields: Any,
) -> None:
    """One transition of partition *name*: the public entry (measured with
    *answer*, or not measured for *reason*; neither leaves it as it is) and
    the private *fields*, in one amend."""
    at = _utc_text(ctx.now())

    def change(record: dict, progress: dict) -> tuple[dict, dict]:
        if answer is not None:
            record = _with_measured(record, name, answer, measured_at=at)
        elif reason:
            record = _with_not_measured(record, name, reason, at=at)
        progress["partitions"][name].update(fields)
        return record, progress

    if not _amend(ctx, change):
        raise _TakenOver()
    ctx.parts[name].update(fields)


def _amend(ctx: _Round, change: Callable[[dict, dict], tuple[dict, dict]]) -> bool:
    """The store's amend, tried once more after ``POLL_SECONDS`` when it
    raises: a short database outage does not end the round. Every change the
    driver writes gives the same pair when applied twice."""
    try:
        return ctx.store.amend(ctx.round_id, change)
    except Exception:
        logger.exception(
            "site check-up %s: a store write failed; it is tried once more",
            ctx.round_id,
        )
    ctx.sleep(POLL_SECONDS)
    return ctx.store.amend(ctx.round_id, change)


def _close(ctx: _Round) -> None:
    """Every entry still pending reads ``end_reason`` and the round is done.
    A displaced driver's amend is refused and writes nothing. A driver that
    could not read the progress and was told no round asks the store which
    round is running."""
    at = _utc_text(ctx.now())

    def change(record: dict, progress: dict) -> tuple[dict, dict]:
        entries = record.get("compute") or {}
        for name in [
            n for n, entry in entries.items() if entry.get("state") == "pending"
        ]:
            record = _with_not_measured(record, name, ctx.end_reason, at=at)
        for part in progress["partitions"].values():
            part["phase"] = "done"
        progress["state"] = "done"
        return record, progress

    round_id = ctx.round_id or _running_round(ctx.store)
    if round_id:
        ctx.store.amend(round_id, change)


def _running_round(store: Any) -> str:
    """The id of the stored running round, or "" when none is running."""
    progress = store.progress()
    if not isinstance(progress, dict) or progress.get("state") != "running":
        return ""
    return str(progress.get("round") or "")


# ── launch: mkwd, survey-job, submit ─────────────────────────────────────


def _refuse(ctx: _Round, name: str, exc: StepExecutionError, what: str) -> None:
    """A helper call that failed before a job existed. The exception's text
    is logged here and nowhere else."""
    reason = "unreachable" if isinstance(exc, _Unreachable) else "refused"
    logger.warning(
        "site check-up %s: %s for partition %s gave %s: %s",
        ctx.round_id,
        what,
        name,
        reason,
        exc.message,
    )
    _write(ctx, name, reason=reason, phase="done")


def _stage(ctx: _Round, name: str) -> str:
    """The new workdir (the executor re-checks the helper's answer), or ""
    with the entry closed."""
    job = _StepJob(
        run_id=ctx.round_id,
        step="checkup",
        attempt=ctx.parts[name]["index"],
        job_name=_job_name(ctx, name),
        prefix=_prefix(ctx, name),
    )
    try:
        workdir = ctx.executor._mkwd(job)
    except StepExecutionError as exc:
        _refuse(ctx, name, exc, "mkwd")
        return ""
    try:
        _write(ctx, name, phase="staged", workdir=workdir)
    except Exception:
        # Nobody else knows this workdir, and no job runs in it yet.
        ctx.executor._rmwd(workdir)
        raise
    return workdir


def _job_args(ctx: _Round, target: Any) -> list[Any]:
    """The checked scalars ``survey-job`` takes; the helper composes the
    script from them on the cluster."""
    args: list[Any] = ["--partition", target.partition, "--round", ctx.round_id]
    args += ["--index", ctx.parts[target.partition]["index"]]
    args += ["--time-limit", TIME_LIMIT_SEC, "--deadline", SLURM_DEADLINE_SEC]
    args += ["--cpus", target.cpus]
    if target.account:
        args += ["--account", target.account]
    if target.gres:
        args += ["--gres", target.gres]
    elif target.gpus:
        args += ["--gpus", target.gpus]
    if target.exclusive:
        args.append("--exclusive")
    return args


def _script(ctx: _Round, target: Any, workdir: str) -> bool:
    """Whether the helper wrote the job script. Any refusal closes the entry
    and nothing is submitted."""
    executor = ctx.executor
    try:
        executor._checked(
            "survey-job", executor.workdir_root, workdir, *_job_args(ctx, target)
        )
    except StepExecutionError as exc:
        _refuse(ctx, target.partition, exc, "survey-job")
        executor._rmwd(workdir)
        return False
    return True


def _no_verdict(returncode: int, reason: str) -> bool:
    """Whether a ``submit`` that gave no job id says nothing about the job:
    an odd answer, Slurm's own timeout (the executor's rule), or a Slurm
    controller that did not answer."""
    text = reason.lower()
    if returncode in (0, _SCHEDULER_RC) or "timed out" in text:
        return True
    return any(marker in text for marker in _CONTROLLER_DOWN)


def _sbatch(ctx: _Round, workdir: str) -> str | None:
    """The job id ``submit`` answered, or None when the outcome is unknown
    (no answer from the login node or from Slurm, an odd answer)."""
    executor = ctx.executor
    try:
        proc = executor._helper(
            "submit", executor.workdir_root, workdir, timeout=_TRANSFER_TIMEOUT
        )
    except _Unreachable:
        return None
    job_id = proc.stdout.decode("utf-8", "replace").strip()
    if proc.returncode == 0 and _JOB_ID.fullmatch(job_id):
        return job_id
    reason = _reason(proc.stderr)
    if _no_verdict(proc.returncode, reason):
        return None
    raise StepExecutionError("worker", f"sbatch refused the survey job: {reason}")


def _job_of(ctx: _Round, name: str, workdir: str) -> Any:
    """This account's job that runs *workdir* under the round's job name, or
    None when there is none."""
    for found in ctx.executor._find_jobs(_job_name(ctx, name)):
        if found.workdir == workdir:
            return found
    return None


def _ended_unseen(ctx: _Round, name: str, found: Any) -> bool:
    """Whether the job found for a staged workdir after a restart has ended
    without COMPLETED. It is not followed: the entry closes at once."""
    if name not in ctx.unseen or found.state == "COMPLETED":
        return False
    return found.state in TERMINAL_STATES


def _end_reason(ctx: _Round, name: str, state: str = "") -> str:
    """What a job that ended without a reply reads: ``failed``; the soft
    ``timeout`` for a job Slurm ended at its own time limit; the soft
    ``interrupted`` for a job nobody recorded as submitted (the driver may
    have cancelled it itself)."""
    if name in ctx.unseen:
        return "interrupted"
    return "timeout" if state == "TIMEOUT" else "failed"


def _submitted(ctx: _Round, name: str, job_id: str, at: float) -> None:
    """The job is this round's. The driver notes it before the store does:
    when the write is refused or fails, the driver's end still cancels it."""
    fields = {"phase": "submitted", "job_id": job_id, "submitted_at": at}
    ctx.parts[name].update(fields)
    _write(ctx, name, **fields)
    logger.info(
        "site check-up %s: partition %s runs as job %s", ctx.round_id, name, job_id
    )


def _adopt(ctx: _Round, name: str, workdir: str, *, reason: str, at: float) -> None:
    """Find the job of a submit whose outcome nobody saw. Found: it is this
    round's. None, or one a restarted server finds already ended without
    COMPLETED: the workdir goes and the entry reads *reason*. A search that
    fails keeps the workdir: a job may be running in it, and Slurm's own
    deadline ends that job."""
    try:
        found = _job_of(ctx, name, workdir)
    except StepExecutionError as exc:
        logger.warning(
            "site check-up %s: find-jobs for partition %s failed; workdir %s is kept: %s",
            ctx.round_id,
            name,
            workdir,
            exc.message,
        )
        return _write(ctx, name, reason=reason, phase="done")
    if found is not None and not _ended_unseen(ctx, name, found):
        return _submitted(ctx, name, found.job_id, at)
    _write(ctx, name, reason=reason, phase="done")
    ctx.executor._rmwd(workdir)
    return None


def _submit(ctx: _Round, name: str, workdir: str) -> None:
    try:
        job_id = _sbatch(ctx, workdir)
    except StepExecutionError as exc:
        _refuse(ctx, name, exc, "sbatch")
        ctx.executor._rmwd(workdir)
        return None
    if job_id is None:
        return _adopt(ctx, name, workdir, reason="unreachable", at=ctx.now())
    return _submitted(ctx, name, job_id, ctx.now())


def _launch(ctx: _Round, target: Any) -> None:
    workdir = _stage(ctx, target.partition)
    if workdir and _script(ctx, target, workdir):
        _submit(ctx, target.partition, workdir)


def _planned(ctx: _Round, target: Any) -> bool:
    part = ctx.parts.get(target.partition)
    return not target.refusal and part is not None and part["phase"] == "planned"


# ── one tick of a submitted job ──────────────────────────────────────────


def _stop(ctx: _Round, name: str, reason: str) -> None:
    """Give the job up: the entry reads *reason* now, the cancel is chased."""
    _write(ctx, name, reason=reason, phase="cancelling", cancel_since=ctx.now())
    _tick_cancelling(ctx, name)


def _tick_cancelling(ctx: _Round, name: str) -> None:
    """Cancel, then read the state. The workdir goes once Slurm reports the
    job terminal; a job that does not settle in time keeps its workdir."""
    part = ctx.parts[name]
    ctx.executor._cancel(part["job_id"])
    if ctx.executor._job_state(part["job_id"]) in TERMINAL_STATES:
        ctx.executor._rmwd(part["workdir"])
        _write(ctx, name, phase="done")
    elif ctx.now() - part["cancel_since"] >= CANCEL_SETTLE_SEC:
        logger.warning(
            "site check-up %s: job %s did not settle; workdir %s is kept",
            ctx.round_id,
            part["job_id"],
            part["workdir"],
        )
        _write(ctx, name, phase="done")


def _unreadable(ctx: _Round, name: str) -> None:
    since = ctx.parts[name]["unreadable_since"]
    if since is None:
        _write(ctx, name, unreadable_since=ctx.now())
    elif ctx.now() - since >= UNREADABLE_BUDGET_SEC:
        _stop(ctx, name, "unreachable")


def _queued(ctx: _Round, name: str) -> None:
    part = ctx.parts[name]
    if ctx.now() - part["submitted_at"] >= PENDING_DEADLINE_SEC:
        _stop(ctx, name, "queue")
    elif part["unreadable_since"] is not None:
        _write(ctx, name, unreadable_since=None)


def _running(ctx: _Round, name: str) -> None:
    part = ctx.parts[name]
    if part["running_since"] is None:
        _write(ctx, name, running_since=ctx.now(), unreadable_since=None)
    elif ctx.now() - part["running_since"] >= TIME_LIMIT_SEC + WALL_GRACE_SEC:
        _stop(ctx, name, "timeout")
    elif part["unreadable_since"] is not None:
        _write(ctx, name, unreadable_since=None)


def _log_tail(ctx: _Round, name: str, state: str) -> None:
    """The failed job's log tail, for the server log only."""
    executor, part = ctx.executor, ctx.parts[name]
    tail = b""
    try:
        proc = executor._helper(
            "tail-log",
            executor.workdir_root,
            part["workdir"],
            _LOG_TAIL_BYTES,
            phase="worker",
        )
        tail = proc.stdout if proc.returncode == 0 else b""
    except StepExecutionError:
        pass
    logger.warning(
        "site check-up %s: job %s on partition %s ended %s; log tail: %s",
        ctx.round_id,
        part["job_id"],
        name,
        state,
        tail[-_LOG_TAIL_BYTES:].decode("utf-8", "replace"),
    )


def _failed(ctx: _Round, name: str, state: str) -> None:
    _log_tail(ctx, name, state)
    _write(ctx, name, reason=_end_reason(ctx, name, state), phase="done")
    ctx.executor._rmwd(ctx.parts[name]["workdir"])


def _reply_outcome(proc: Any) -> tuple[str, dict | None]:
    """(reason, answer) of a ``read-reply`` call: a missing reply is a failed
    job; a reply the helper or the checker refuses is unreadable."""
    if proc.returncode == _HELPER_ABSENT:
        return "failed", None
    if proc.returncode != 0 or len(proc.stdout) > REPLY_CAP_BYTES:
        return "unreadable", None
    try:
        return "", _checked_reply(proc.stdout)
    except _no_python_error():
        return "no_python", None
    except _checkup_error():
        return "unreadable", None


def _collect(ctx: _Round, name: str) -> None:
    """Read the COMPLETED job's reply and close the entry with it. A login
    node that does not answer is waited for within the unreadable budget."""
    executor, workdir = ctx.executor, ctx.parts[name]["workdir"]
    try:
        proc = executor._helper(
            "read-reply",
            executor.workdir_root,
            workdir,
            REPLY_CAP_BYTES,
            phase="worker",
            timeout=_TRANSFER_TIMEOUT,
        )
    except _Unreachable:
        return _unreadable(ctx, name)
    reason, answer = _reply_outcome(proc)
    if reason == "failed":
        reason = _end_reason(ctx, name)
    _write(ctx, name, reason=reason, answer=answer, phase="done")
    executor._rmwd(workdir)
    return None


def _tick_submitted(ctx: _Round, name: str) -> None:
    state = ctx.executor._job_state(ctx.parts[name]["job_id"])
    if state in _UNREADABLE:
        return _unreadable(ctx, name)
    if state == "COMPLETED":
        return _collect(ctx, name)
    if state in TERMINAL_STATES:
        return _failed(ctx, name, state)
    if state in QUEUED_STATES:
        return _queued(ctx, name)
    return _running(ctx, name)


_TICKS = {"submitted": _tick_submitted, "cancelling": _tick_cancelling}


# ── the driver ───────────────────────────────────────────────────────────


def _live(ctx: _Round) -> list[str]:
    return [name for name, part in ctx.parts.items() if part["phase"] in _LIVE]


def _expired(ctx: _Round) -> bool:
    return ctx.now() - ctx.started_at >= ROUND_EXPIRY_SEC


def _cancel_once(ctx: _Round, part: dict[str, Any]) -> None:
    """One cancel and one state read; the workdir goes only when the job is
    terminal by then."""
    ctx.executor._cancel(part["job_id"])
    if ctx.executor._job_state(part["job_id"]) in TERMINAL_STATES:
        ctx.executor._rmwd(part["workdir"])


def _cancel_live(ctx: _Round) -> None:
    """Give up each job this driver still follows; nothing is stored. The
    workdir of a job not terminal after its cancel is left to the lane's
    sweep."""
    for name in _live(ctx):
        try:
            _cancel_once(ctx, ctx.parts[name])
        except Exception:  # the driver is ending: the next job is still cancelled
            logger.exception("site check-up %s: a cancel failed", ctx.round_id)


def _poll(ctx: _Round) -> None:
    """Tick every live partition each ``POLL_SECONDS`` until none is live. A
    round past its expiry may be taken over: its jobs are cancelled."""
    while _live(ctx):
        if _expired(ctx):
            return _cancel_live(ctx)
        for name in _live(ctx):
            _TICKS[ctx.parts[name]["phase"]](ctx, name)
        if _live(ctx):
            ctx.sleep(POLL_SECONDS)
    return None


def _open(
    executor: Any,
    store: Any,
    round_id: str | None,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> _Round | None:
    """The stored running round (the one named *round_id*, when given), or
    None when the store holds no such round."""
    progress = store.progress()
    if not isinstance(progress, dict) or progress.get("state") != "running":
        return None
    if round_id is not None and progress.get("round") != round_id:
        return None
    return _Round(
        executor=executor,
        store=store,
        round_id=progress["round"],
        now=now,
        sleep=sleep,
        started_at=float(progress.get("started_at") or 0.0),
        parts=progress.get("partitions") or {},
    )


def _body(ctx: _Round, body: Callable[[_Round], None]) -> None:
    """Run *body* unless there is nothing to run it with: without an executor
    the pending entries read ``unreachable``; an expired round is only
    closed."""
    if ctx.executor is None:
        ctx.end_reason = "unreachable"
    elif not _expired(ctx):
        body(ctx)


def _drive(ctx: _Round, body: Callable[[_Round], None]) -> None:
    """Run *body* and close the round whatever ends it. An exception's text
    goes to the server log, never to the store."""
    try:
        _body(ctx, body)
    except _TakenOver:
        logger.warning("site check-up %s: another round took over", ctx.round_id)
        _cancel_live(ctx)
    except Exception:
        logger.exception("site check-up %s: the round stopped", ctx.round_id)
        _cancel_live(ctx)
    finally:
        _close_quietly(ctx)


def _close_quietly(ctx: _Round) -> None:
    """Close the round, trying ``CLOSE_TRIES`` times ``POLL_SECONDS`` apart:
    the store failure that stopped a round is often over a moment later. A
    round nobody could close reads ``running`` until it expires."""
    for left in reversed(range(CLOSE_TRIES)):
        try:
            return _close(ctx)
        except Exception:
            logger.exception(
                "site check-up %s: the round could not be closed (%d more tries)",
                ctx.round_id,
                left,
            )
        if left:
            ctx.sleep(POLL_SECONDS)
    return None


def _start(
    executor: Any,
    store: Any,
    round_id: str | None,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    body: Callable[[_Round], None],
) -> None:
    """Drive the stored round. A progress that cannot be read after
    ``READ_TRIES`` tries leaves nothing to drive: the round is closed (its
    pending entries read ``interrupted``) so that it does not read running
    until it expires."""
    read, ctx = _read(executor, store, round_id, now, sleep)
    if not read:
        logger.error("site check-up: the round is closed without its progress")
        _close_quietly(_Round(executor, store, round_id or "", now, sleep))
    elif ctx is not None:
        _drive(ctx, body)


def _read(
    executor: Any,
    store: Any,
    round_id: str | None,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[bool, _Round | None]:
    """(whether the progress was read, ``_open``'s answer): ``_open`` is
    tried ``READ_TRIES`` times ``POLL_SECONDS`` apart."""
    for left in reversed(range(READ_TRIES)):
        try:
            return True, _open(executor, store, round_id, now, sleep)
        except Exception:
            logger.exception(
                "site check-up: the round's progress could not be read (%d more tries)",
                left,
            )
        if left:
            sleep(POLL_SECONDS)
    return False, None


def run_round(
    executor: Any,
    store: Any,
    targets: list[Any],
    round_id: str,
    *,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Drive round *round_id* (already stored by ``start_round``) to its end:
    submit one survey job per target without a refusal, then follow them.
    ``executor`` None (it could not be built) closes the round as
    ``unreachable``."""

    def body(ctx: _Round) -> None:
        for target in targets:
            if _planned(ctx, target):
                _launch(ctx, target)
        _poll(ctx)

    _start(executor, store, round_id, now, sleep, body)


def _resume_staged(ctx: _Round, name: str) -> None:
    """A workdir whose submit this server did not see the end of: the job is
    looked up by name and workdir. Its wait counts from the round's start.
    Nobody recorded the submission, so an ending without a reply reads
    ``interrupted``."""
    ctx.unseen.add(name)
    _adopt(
        ctx, name, ctx.parts[name]["workdir"], reason="interrupted", at=ctx.started_at
    )


def _resume_planned(ctx: _Round, name: str) -> None:
    _write(ctx, name, reason="interrupted", phase="done")


_RESUMES = {"planned": _resume_planned, "staged": _resume_staged}


def resume_round(
    executor: Any,
    store: Any,
    *,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """After a restart: follow the jobs the stored running round names, with
    their stored wall-clock times, and submit nothing. A round older than
    ``ROUND_EXPIRY_SEC`` is closed without a call to the cluster."""

    def body(ctx: _Round) -> None:
        for name in list(ctx.parts):
            resume = _RESUMES.get(ctx.parts[name]["phase"])
            if resume is not None:
                resume(ctx, name)
        _poll(ctx)

    _start(executor, store, None, now, sleep, body)


def start_round_thread(
    executor: Any, store: Any, targets: list[Any], round_id: str
) -> threading.Thread:
    """Run the round in a daemon thread; the request that started it does
    not wait for a job."""
    thread = threading.Thread(
        target=run_round,
        args=(executor, store, targets, round_id),
        name="umrs-site-checkup",
        daemon=True,
    )
    thread.start()
    return thread


__all__ = [
    "CANCEL_SETTLE_SEC",
    "CLOSE_TRIES",
    "MIN_ROUND_INTERVAL_SEC",
    "PENDING_DEADLINE_SEC",
    "POLL_SECONDS",
    "READ_TRIES",
    "ROUND_EXPIRY_SEC",
    "SLURM_DEADLINE_SEC",
    "TIME_LIMIT_SEC",
    "UNREADABLE_BUDGET_SEC",
    "initial_progress",
    "new_round_id",
    "resume_round",
    "round_block",
    "run_round",
    "start_round_thread",
]
