"""One status for a Slurm job array, read from the ``sacct`` rows of its tasks.

It runs while a task is queued or runs. Then it failed when a task failed,
else it was cancelled when a task was cancelled, else it succeeded.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from .hpc_ledger import array_numbers, job_rows, named_array
from .monitor import AttemptCheckResult

#: How many failed tasks the reason names.
_NAMED_TASKS = 5


def is_terminal(state: str) -> bool:
    """Whether Slurm reports *state* only for a task that has ended."""
    from umrs.server.slurm_step_executor import TERMINAL_STATES

    return state in TERMINAL_STATES


def _tasks_of(row: dict[str, str]) -> list[Any]:
    """The task numbers of one row (``77_3``, ``77_[3-9%2]``), or its text as
    one entry when Slurm shortened the list (``77_[1,3,...]``)."""
    text = row["job_id"].partition("_")[2]
    return sorted(array_numbers(text.strip("[]")) or ()) or [text]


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


def _waiting_for(states: dict[Any, str], named: set[int]) -> Iterator[str]:
    """Why the array has not ended, if so."""
    if not states:
        yield "its tasks are not in sacct yet"
    for state in states.values():
        if not is_terminal(state):
            yield f"slurm state {state}"
    missing = len(named - states.keys())
    if missing and _all_numbered(states):
        yield f"{missing} of {len(named)} tasks not in sacct yet"


def _tasks_in(states: dict[Any, str], wanted: Callable[[str], bool]) -> list[Any]:
    """The tasks in a *wanted* state, by number."""
    tasks = [task for task, state in states.items() if wanted(state)]
    return sorted(tasks, key=lambda task: (isinstance(task, str), task))


def _all_numbered(states: dict[Any, str]) -> bool:
    return all(isinstance(task, int) for task in states)


def _reason(slurm_id: str, states: dict[Any, str], tasks: list[Any], verb: str) -> str:
    """How many *tasks* failed or were cancelled, and the first of them."""
    first = ", ".join(f"{task} {states[task]}" for task in tasks[:_NAMED_TASKS])
    more = ", ..." if len(tasks) > _NAMED_TASKS else ""
    count = (
        f"{len(tasks)} of {len(states)}"
        if _all_numbered(states)
        else f"at least {len(tasks)}"
    )
    return f"slurm array {slurm_id}: {count} tasks {verb} ({first}{more})"


def array_result(
    slurm_id: str, sacct_text: str, sbatch_args: list[str]
) -> AttemptCheckResult:
    """The status of array *slurm_id* from the ``sacct`` rows of all its tasks.

    *sbatch_args* may name its tasks: one without a row has not ended."""
    states = _task_states(job_rows(sacct_text).get(slurm_id, []))
    waiting = next(_waiting_for(states, named_array(sbatch_args)), None)
    if waiting is not None:
        return AttemptCheckResult.running(detail=waiting)
    failed = _tasks_in(states, lambda s: s not in ("COMPLETED", "CANCELLED"))
    cancelled = _tasks_in(states, lambda s: s == "CANCELLED")
    if failed:
        reason = _reason(slurm_id, states, failed, "failed")
        result = AttemptCheckResult.failed(f"{reason}; a retry runs all tasks again")
        state = "FAILED"
    elif cancelled:
        reason = _reason(slurm_id, states, cancelled, "cancelled")
        result = AttemptCheckResult(status="cancelled", exit_reason=reason)
        state = "CANCELLED"
    else:
        result = AttemptCheckResult.succeeded()
        state = "COMPLETED"
    result.metrics = {"slurm_state": state, "slurm_job_id": slurm_id}
    return result
