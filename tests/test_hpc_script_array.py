"""The status of an ``hpc_script`` job that is a Slurm job array: one status
from all its tasks, not from the first line ``squeue`` or ``sacct`` prints."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.hpc_accounts import usage_ledger as ul
from umrs.jobs import hpc_ledger
from umrs.jobs.hpc_script import HpcScriptStatusChecker, sbatch_account

DAY = "2026-11-09T"


def _row(task: str, state: str, start: str = "01:00:00") -> str:
    """One ``sacct`` row of one task that ran half an hour."""
    began = start if start.isalpha() else DAY + start
    ended = "Unknown" if state in ("PENDING", "RUNNING") else DAY + "09:00:00"
    return f"{task}|{state}|00:30:00|cpu=1|1|{began}|{ended}|short"


class _Slurm:
    """A login node: ``squeue`` lists *queue* or fails with *error*, ``sacct``
    lists *rows*."""

    error = ""

    def __init__(self, queue: str, rows: list[str]) -> None:
        self.queue = [line.split() for line in queue.splitlines()]
        self.rows = [row.split("|") for row in rows]
        self.commands: list[str] = []

    async def run_remote(self, command: str, **_kw: Any) -> Any:
        self.commands.append(command)
        if self.error and command.startswith("squeue"):
            stdout = self.error if command.endswith("2>&1") else ""
            return SimpleNamespace(stdout=stdout, returncode=1)
        stdout = "\n".join(self._lines(command)) + "\n"
        return SimpleNamespace(stdout=stdout, returncode=0)

    def _lines(self, command: str) -> list[str]:
        if command.startswith("squeue"):
            return [" ".join(row if "%i" in command else row[1:]) for row in self.queue]
        if "Elapsed" in command:
            return ["|".join(row) for row in self.rows]
        width = 30 if "State%30" in command else 10
        return [self._short(row, "JobID" in command, width) for row in self.rows][:1]

    @staticmethod
    def _short(row: list[str], with_id: bool, width: int) -> str:
        """``sacct`` cuts a column at its width (10 by default), marked with a ``+``."""
        state = row[1] if len(row[1]) <= width else row[1][: width - 1] + "+"
        return f"{row[0]:>30} {state:>{width}} " if with_id else f"{state:>{width}} "


def _check(
    rows: list[str],
    queue: str = "",
    args: tuple[str, ...] = (),
    metrics: dict[str, Any] | None = None,
    error: str = "",
) -> Any:
    slurm = _Slurm(queue, rows)
    slurm.error = error

    async def factory() -> Any:
        return slurm

    spec = {"script_path": "/work/run.sh", "sbatch_args": list(args)}
    job = SimpleNamespace(job_id="j-1", user_id="alice", project_id="p", spec=spec)
    attempt = SimpleNamespace(
        attempt_id="a-1",
        metrics=metrics or {},
        backend_ref="hpc_script|script=/work/run.sh|slurm=77",
    )
    checker = HpcScriptStatusChecker(ssh_factory=factory)
    result = asyncio.run(checker.check_status(attempt, job))
    result.commands = slurm.commands
    return result


@pytest.fixture(autouse=True)
def ledger(monkeypatch):
    """A ledger in memory."""
    ledger = ul.InMemoryUsageLedger()
    monkeypatch.setattr(ul, "_ledger", ledger)
    return ledger


# ── every task ended ─────────────────────────────────────────────────────────


def test_a_failed_task_fails_the_array_and_the_reason_names_it():
    result = _check(
        [
            _row("77_1", "COMPLETED"),
            _row("77_10", "OUT_OF_MEMORY"),
            _row("77_2", "TIMEOUT"),
            _row("77_3", "CANCELLED by 5"),
        ]
    )
    assert result.status == "failed"
    assert result.exit_reason == (
        "slurm array 77: 2 of 4 tasks failed (2 TIMEOUT, 10 OUT_OF_MEMORY);"
        " a retry runs all tasks again"
    )
    assert result.metrics == {"slurm_state": "FAILED", "slurm_job_id": "77"}


def test_the_reason_names_only_the_first_failed_tasks():
    result = _check([_row(f"77_{n}", "FAILED") for n in range(9)])
    assert "9 of 9 tasks failed (0 FAILED," in result.exit_reason
    assert "4 FAILED, ...)" in result.exit_reason and "5 FAILED" not in result.exit_reason


@pytest.mark.parametrize("last", ["BOOT_FAIL", "DEADLINE", "NODE_FAIL", "PREEMPTED"])
def test_every_failure_state_of_slurm_fails_the_array(last):
    for rows in ([_row("77_1", "COMPLETED"), _row("77_2", last)], [_row("77_1", last)]):
        assert _check(rows).status == "failed"


def test_an_array_succeeds_only_when_every_task_did():
    result = _check([_row("77_1", "COMPLETED"), _row("77_2", "COMPLETED")])
    assert result.status == "succeeded"
    assert result.metrics["slurm_state"] == "COMPLETED"


def test_cancelled_tasks_without_a_failed_one_cancel_the_array():
    """Tasks 3 to 9 were still one pending line when they were cancelled."""
    rows = [_row("77_1", "COMPLETED"), _row("77_[3-9%2]", "CANCELLED by 5", "None")]
    for ordered in (rows, rows[::-1]):
        result = _check(ordered, args=("--array=1,3-9%2",))
        assert result.status == "cancelled"
        assert result.exit_reason.startswith("slurm array 77: 7 of 8 tasks cancelled (3 CANC")


def test_a_list_that_slurm_shortened_is_not_counted_as_one_task():
    result = _check(
        [_row("77_2", "FAILED"), _row("77_[4,6,8,...]", "DEADLINE", "None")],
        args=("--array=0-98:2",),
    )
    assert result.status == "failed"
    assert "at least 2 tasks failed (2 FAILED, [4,6,8,...] DEADLINE)" in result.exit_reason


def test_an_array_of_one_task_has_the_state_of_that_task():
    for state, status in (("COMPLETED", "succeeded"), ("FAILED", "failed")):
        assert _check([_row("77_3", state)], args=("--array=3",)).status == status


# ── a task is queued, runs, or is not listed yet ─────────────────────────────


@pytest.mark.parametrize(
    "queue",
    ["77_[3-9%2] PENDING", "77_1 COMPLETED\n77_2 RUNNING", "77_2 COMPLETING"],
)
def test_an_array_runs_while_squeue_lists_a_task(queue):
    result = _check([_row("77_1", "COMPLETED")], queue=queue)
    assert result.status == "running"


@pytest.mark.parametrize(
    "unfinished", [_row("77_2", "RUNNING"), _row("77_[3-9%2]", "PENDING", "Unknown")]
)
def test_an_array_runs_while_sacct_lists_an_unfinished_task(unfinished):
    """``squeue`` answered nothing, for example because it failed."""
    result = _check([_row("77_1", "COMPLETED"), unfinished])
    assert result.status == "running"


def test_a_finished_task_that_squeue_still_lists_does_not_decide():
    rows = [_row("77_1", "FAILED"), _row("77_2", "COMPLETED")]
    assert _check(rows, queue="77_2 COMPLETED").status == "failed"


def test_a_named_task_that_sacct_does_not_list_yet_keeps_the_array_running():
    rows = [_row("77_1", "COMPLETED"), _row("77_3", "FAILED")]
    result = _check(rows, args=("--array=1-3",))
    assert (result.status, result.status_detail) == (
        "running",
        "1 of 3 tasks not in sacct yet",
    )
    # Slurm runs a task that is named twice once.
    assert _check(rows, args=("-a", "1,3,1-3:2")).status == "failed"


# ── a named task that sacct never lists ──────────────────────────────────────


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(time, "time", lambda: clock.now)
    return clock


@pytest.mark.parametrize("error", ["", "slurm_load_jobs error: Invalid job id specified"])
def test_a_named_task_that_never_gets_a_row_counts_as_cancelled(clock, ledger, error):
    """Slurm writes no row for a task cancelled while others still waited."""
    rows = [_row(f"77_{n}", "COMPLETED") for n in range(4)]
    metrics: dict[str, Any] = {}
    seen = []
    for clock.now in (1000.0, 1599.0, 1600.0):
        settled = ledger.current("")
        result = _check(rows, args=("--array=0-4",), metrics=metrics, error=error)
        metrics = result.metrics
        seen.append(result.status)
    assert (seen, settled) == (["running", "running", "cancelled"], [])
    assert result.exit_reason == (
        "slurm array 77: 1 of 5 tasks cancelled before they started or without"
        " an accounting record (4)"
    )
    (row,) = ledger.current("")
    assert row["elapsed_s"] == 4 * 1800


def test_a_failed_task_decides_also_when_others_never_get_a_row(clock):
    rows = [_row("77_0", "FAILED"), _row("77_1", "CANCELLED by 5")]
    waited = {"array_tasks_missing_since": 0}
    result = _check(rows, args=("--array=0-9",), metrics=waited)
    assert result.status == "failed" and "1 of 10 tasks failed (0 FAILED)" in result.exit_reason
    result = _check(rows[1:], args=("--array=0-9",), metrics=waited)
    assert "1 of 10 tasks cancelled (1 CANCELLED); 9 of 10 tasks" in result.exit_reason
    assert "(0, 2, 3, 4, 5, ...)" in result.exit_reason


def test_a_failed_squeue_does_not_start_the_wait(clock):
    error = "slurm_load_jobs error: Unable to contact slurm controller"
    result = _check([_row("77_1", "COMPLETED")], args=("--array=1-2",), error=error)
    assert (result.status, result.metrics) == ("running", {})


# ── arguments that name more tasks than Slurm allows ─────────────────────────


@pytest.mark.parametrize(
    "array", ["0-4999999", "4000001", "999999999", "0-2999999,0-2999999", "0-9,x"]
)
def test_an_array_larger_than_slurm_allows_is_not_expanded(array):
    assert not hpc_ledger.named_array([f"--array={array}"])
    assert not hpc_ledger.array_numbers(array)


def test_the_largest_array_costs_one_byte_per_task():
    named = hpc_ledger.named_array(["--array=0-4000000%50"])
    assert (type(named), len(named), named.count(1)) == (bytearray, 4_000_001, 4_000_001)
    assert list(hpc_ledger.named_array(["-a", "1,3-5:2,3"])) == [0, 1, 0, 1, 0, 1]


def test_the_value_of_another_option_is_not_read_as_an_option():
    args = ["--array=0-1", "--gpus=8", "-A", "one", "--comment"]
    rows = [_row("77_0", "COMPLETED"), _row("77_1", "COMPLETED")]
    assert _check(rows, args=(*args, "-a0-9")).status == "succeeded"
    assert hpc_ledger.script_estimate([*args, "--gpus=0"]).gpus == 8
    assert sbatch_account([*args, "-Atwo"]) == "one"
    # An option with an optional value does not take the next argument.
    assert sbatch_account(["--exclusive", "-Atwo"]) == "two"


# ── a task Slurm requeued: its latest row counts ─────────────────────────────


@pytest.mark.parametrize("old", ["NODE_FAIL", "PREEMPTED", "REQUEUED"])
@pytest.mark.parametrize(
    ("latest", "start", "status"),
    [
        ("COMPLETED", "02:00:00", "succeeded"),
        ("FAILED", "02:00:00", "failed"),
        ("RUNNING", "02:00:00", "running"),
        ("PENDING", "Unknown", "running"),
    ],
)
def test_the_latest_row_of_a_requeued_task_counts(old, latest, start, status):
    rows = [_row("77_1", "COMPLETED"), _row("77_2", old), _row("77_2", latest, start)]
    assert _check(rows).status == status
    assert _check(rows[::-1]).status == status


# ── the ledger and jobs that are no arrays ───────────────────────────────────


def test_the_end_of_an_array_settles_the_time_of_all_tasks_once(ledger):
    unfinished = _check([_row("77_1", "COMPLETED"), _row("77_2", "RUNNING")])
    assert unfinished.status == "running" and ledger.current("") == []
    result = _check([_row("77_1", "COMPLETED"), _row("77_2", "FAILED")])
    (row,) = ledger.current("")
    assert (row["source"], row["elapsed_s"]) == ("sacct", 3600)
    assert len([c for c in result.commands if "Elapsed" in c]) == 1


@pytest.mark.parametrize(
    ("queue", "state", "status", "said"),
    [
        ("77 PENDING", "PENDING", "running", "slurm state PENDING"),
        ("77 COMPLETING", "RUNNING", "running", "slurm state COMPLETING"),
        ("77 FAILED", "FAILED", "failed", "slurm state FAILED"),
        ("", "COMPLETED", "succeeded", "success"),
        ("", "NODE_FAIL", "failed", "slurm state NODE_FAIL"),
        ("", "CANCELLED by 5", "failed", "slurm state CANCELLED"),
        ("", "OUT_OF_MEMORY", "failed", "slurm state OUT_OF_MEMORY"),
        ("", "BOOT_FAIL", "failed", "slurm state BOOT_FAIL"),
        ("", "DEADLINE", "failed", "slurm state DEADLINE"),
    ],
)
def test_a_job_that_is_no_array_has_the_state_slurm_gives(queue, state, status, said):
    result = _check([_row("77", state)], queue=queue)
    assert (result.status, result.exit_reason or result.status_detail) == (status, said)
