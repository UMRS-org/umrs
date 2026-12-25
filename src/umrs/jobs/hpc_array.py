"""One status for a Slurm job array, read from the ``sacct`` rows of its tasks.

It runs while a task is queued or runs. Then it failed when a task failed,
else it was cancelled when a task was cancelled, else it succeeded. Slurm
writes no row for a task cancelled before it started while others still
waited, so a named task without a row counts as cancelled after a while.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .hpc_ledger import array_numbers, job_rows, named_array
from .monitor import AttemptCheckResult

#: How many failed tasks the reason names.
_NAMED_TASKS = 5
#: How long an array that has left the queue waits for the rows of its other
#: named tasks: ``sacct`` may lag behind.
_MISSING_WAIT_S = 600
#: The attempt metric with the time that wait began.
MISSING_SINCE = "array_tasks_missing_since"


def is_terminal(state: str) -> bool:
    """Whether Slurm reports *state* only for a task that has ended."""
    from umrs.server.slurm_step_executor import TERMINAL_STATES

    return state in TERMINAL_STATES


def _tasks_of(row: dict[str, str]) -> list[Any]:
    """The task numbers of one row (``77_3``, ``77_[3-9%2]``), or its text as
    one entry when Slurm shortened the list (``77_[1,3,...]``)."""
    text = row["job_id"].partition("_")[2]
    return sorted(array_numbers(text.strip("[]"))) or [text]


def _age(row: dict[str, str]) -> tuple[bool, str]:
    """Sorts the rows of one task, the latest last: its own row after that of
    the tasks still listed together, then by start ("Unknown": not yet)."""
    return "[" not in row["job_id"], row["start"]


def _task_states(rows: list[dict[str, str]]) -> dict[Any, str]:
    """The state of each task by number. Slurm may have requeued a task: its
    latest row counts."""
    return {
        task: row["state"].split(" ")[0]
        for row in sorted(rows, key=_age)
        for task in _tasks_of(row)
    }


def _waiting_for(states: dict[Any, str]) -> str | None:
    """Why the listed tasks have not ended, if so."""
    if not states:
        return "its tasks are not in sacct yet"
    unfinished = (state for state in states.values() if not is_terminal(state))
    return next((f"slurm state {state}" for state in unfinished), None)


def _missing_tasks(states: dict[Any, str], named: bytearray) -> tuple[int, list[int]]:
    """How many *named* tasks have no row, and the first of them. Zero when
    Slurm shortened a list: they may be in it. Clears the others in *named*."""
    if not _all_numbered(states):
        return 0, []
    for task in states:
        if task < len(named):
            named[task] = 0
    first: list[int] = []
    task = named.find(1)
    while task >= 0 and len(first) < _NAMED_TASKS:
        first.append(task)
        task = named.find(1, task + 1)
    return named.count(1), first


def _wait_for_missing(count: int, total: int, since: float) -> AttemptCheckResult:
    result = AttemptCheckResult.running(f"{count} of {total} tasks not in sacct yet")
    result.metrics = {MISSING_SINCE: since}
    return result


def _tasks_in(states: dict[Any, str], wanted: Callable[[str], bool]) -> list[Any]:
    """The tasks in a *wanted* state, by number."""
    tasks = [task for task, state in states.items() if wanted(state)]
    return sorted(tasks, key=lambda task: (isinstance(task, str), task))


def _all_numbered(states: dict[Any, str]) -> bool:
    return all(isinstance(task, int) for task in states)


def _reason(states: dict[Any, str], tasks: list[Any], missing: int, verb: str) -> str:
    """How many *tasks* failed or were cancelled, and the first of them."""
    first = ", ".join(f"{task} {states[task]}" for task in tasks[:_NAMED_TASKS])
    more = ", ..." if len(tasks) > _NAMED_TASKS else ""
    count = (
        f"{len(tasks)} of {len(states) + missing}"
        if _all_numbered(states)
        else f"at least {len(tasks)}"
    )
    return f"{count} tasks {verb} ({first}{more})"


def _missing_reason(count: int, total: int, first: list[int]) -> str:
    more = ", ..." if count > len(first) else ""
    return (
        f"{count} of {total} tasks cancelled before they started or without an"
        f" accounting record ({', '.join(map(str, first))}{more})"
    )


def _end_state(
    states: dict[Any, str], missing: int, first: list[int]
) -> tuple[str, str]:
    """The Slurm state of the whole ended array, and the reason."""
    failed = _tasks_in(states, lambda s: s not in ("COMPLETED", "CANCELLED"))
    if failed:
        return "FAILED", _reason(states, failed, missing, "failed")
    reasons = []
    cancelled = _tasks_in(states, lambda s: s == "CANCELLED")
    if cancelled:
        reasons.append(_reason(states, cancelled, missing, "cancelled"))
    if missing:
        reasons.append(_missing_reason(missing, len(states) + missing, first))
    return ("CANCELLED" if reasons else "COMPLETED"), "; ".join(reasons)


def array_result(
    slurm_id: str,
    sacct_text: str,
    sbatch_args: list[str],
    missing_since: float | None = None,
) -> AttemptCheckResult:
    """The status of array *slurm_id* from the ``sacct`` rows of all its tasks.

    *sbatch_args* may name its tasks. One without a row has not ended, until
    ``_MISSING_WAIT_S`` after *missing_since*; a result that waits for such
    tasks carries that time as the metric ``MISSING_SINCE``."""
    states = _task_states(job_rows(sacct_text).get(slurm_id, []))
    waiting = _waiting_for(states)
    if waiting is not None:
        return AttemptCheckResult.running(detail=waiting)
    missing, first = _missing_tasks(states, named_array(sbatch_args))
    now = time.time()
    since = now if missing_since is None else missing_since
    if missing and now - since < _MISSING_WAIT_S:
        return _wait_for_missing(missing, len(states) + missing, since)
    state, reason = _end_state(states, missing, first)
    reason = f"slurm array {slurm_id}: {reason}"
    if state == "FAILED":
        result = AttemptCheckResult.failed(f"{reason}; a retry runs all tasks again")
    elif state == "CANCELLED":
        result = AttemptCheckResult(status="cancelled", exit_reason=reason)
    else:
        result = AttemptCheckResult.succeeded()
    result.metrics = {"slurm_state": state, "slurm_job_id": slurm_id}
    return result
