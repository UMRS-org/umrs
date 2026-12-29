"""``umrs.server.site_checkup_round``: the driver of a check-up round (ADR-141
slice 2).

The executor is a scripted object with the surface the driver uses
(``workdir_root``, ``_mkwd``, ``_checked``, ``_helper``, ``_job_state``,
``_cancel``, ``_rmwd``, ``_find_jobs``): no SSH and no subprocess. The store
is the in-memory twin. The clock is a number the injected ``sleep`` advances,
so no test waits. The ``site_checkup`` functions the driver calls are
replaced, through its seams, by small stand-ins with the same signatures.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.server import site_checkup_round as scr
from umrs.server.remote_slurm_step_executor import (
    RemoteSlurmStepExecutor,
    _FoundJob,
    _Unreachable,
)
from umrs.server.site_capability_store import InMemorySiteCapabilityStore
from umrs.server.step_executor import StepExecutionError

ROUND = "0123456789ab"
ROOT = "/work/root"
START = 1_000_000.0
SOFT = ("queue", "timeout", "unreachable", "interrupted", "unavailable")
GOOD_REPLY = {"format": 1, "collector": "slurm-node/1", "cpu": {"arch": "x86_64"}, "errors": []}
FACTS = {"cpu": {"arch": "x86_64"}, "errors": []}


# ── stand-ins for umrs.server.site_checkup ───────────────────────────────


class _CheckupError(ValueError):
    pass


class _NoUsablePython(_CheckupError):
    pass


def _checked_reply(raw: bytes) -> dict:
    try:
        answer = json.loads(raw)
    except ValueError as exc:
        raise _CheckupError("the reply is not JSON") from exc
    if "python" in answer.get("errors", []):
        raise _NoUsablePython("the node has no usable Python")
    if answer.get("format") != 1:
        raise _CheckupError("the reply has another format")
    return answer


def _with_measured(record: dict, partition: str, answer: dict, *, measured_at: str) -> dict:
    record = copy.deepcopy(record)
    facts = {key: value for key, value in answer.items() if key not in ("format", "collector")}
    record["compute"][partition] = {
        **record["compute"][partition],
        "state": "measured",
        "reason": "",
        "measured_at": measured_at,
        "collector": answer["collector"],
        "facts": facts,
        "last_attempt": None,
    }
    return record


def _with_not_measured(record: dict, partition: str, reason: str, *, at: str) -> dict:
    record = copy.deepcopy(record)
    entry = record["compute"][partition]
    attempt = {"reason": reason, "at": at}
    if reason in SOFT and entry["facts"] is not None:
        record["compute"][partition] = {**entry, "state": "measured", "last_attempt": attempt}
    else:
        record["compute"][partition] = _entry("not_measured", reason, last_attempt=attempt)
    return record


@pytest.fixture(autouse=True)
def seams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scr, "_with_measured", _with_measured)
    monkeypatch.setattr(scr, "_with_not_measured", _with_not_measured)
    monkeypatch.setattr(scr, "_checked_reply", _checked_reply)
    monkeypatch.setattr(scr, "_checkup_error", lambda: _CheckupError)
    monkeypatch.setattr(scr, "_no_python_error", lambda: _NoUsablePython)
    monkeypatch.setattr(scr, "_utc_text", lambda epoch: f"at-{int(epoch - START)}")


# ── the scripted executor, the clock, the store ──────────────────────────


@dataclass(frozen=True)
class _Target:
    """The fields of ``site_checkup.ComputeTarget``."""

    partition: str
    index: int
    cpus: int = 1
    account: str = ""
    gres: str = ""
    gpus: int = 0
    exclusive: bool = False
    refusal: str = ""


def _proc(returncode: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def _raise_or(value: Any) -> Any:
    if isinstance(value, Exception):
        raise value
    return value


class _Executor:
    """Answers from a script and records every call as ``(verb, argument)``.

    ``states[job]`` is the list of states ``_job_state`` answers, the last
    one for ever; ``after_cancel[job]`` is the list each ``_cancel`` takes
    the job's next state from. ``answers[verb]`` is what ``_helper`` or
    ``_checked`` gives for that verb: a process, or an exception to raise.
    """

    workdir_root = ROOT

    def __init__(self, **answers: Any) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.states: dict[str, list[str]] = {}
        self.after_cancel: dict[str, list[str]] = {}
        self.found: Any = []
        self.job_ids = ["4201", "4202", "4203"]
        self.answers: dict[str, Any] = {
            "read-reply": _proc(stdout=json.dumps(GOOD_REPLY).encode()),
            "tail-log": _proc(stdout=b"planted-log-line"),
            **answers,
        }

    def verbs(self) -> list[str]:
        return [verb for verb, _ in self.calls]

    def _mkwd(self, job: Any) -> str:
        self.calls.append(("mkwd", job.prefix))
        _raise_or(self.answers.get("mkwd"))
        return f"{ROOT}/{job.prefix}wd"

    def _checked(self, verb: str, *args: Any, **_kw: Any) -> bytes:
        self.calls.append((verb, args))
        _raise_or(self.answers.get(verb))
        return b""

    def _helper(self, verb: str, *args: Any, **_kw: Any) -> SimpleNamespace:
        self.calls.append((verb, args))
        if verb == "submit" and "submit" not in self.answers:
            return _proc(stdout=self.job_ids.pop(0).encode() + b"\n")
        return _raise_or(self.answers[verb])

    def _job_state(self, job_id: str) -> str:
        self.calls.append(("status", job_id))
        states = self.states[job_id]
        return _raise_or(states.pop(0) if len(states) > 1 else states[0])

    def _cancel(self, job_id: str) -> bool:
        self.calls.append(("cancel", job_id))
        after = self.after_cancel.get(job_id)
        if after:
            self.states[job_id] = [after.pop(0)]
        return True

    def _rmwd(self, workdir: str) -> bool:
        self.calls.append(("rmwd", workdir))
        return True

    def _find_jobs(self, job_name: str) -> list[_FoundJob]:
        self.calls.append(("find-jobs", job_name))
        return _raise_or(self.found)


class _Clock:
    def __init__(self) -> None:
        self.t = START
        self.sleeps: list[float] = []
        self.on_sleep: Any = None

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds
        if self.on_sleep is not None:
            self.on_sleep()

    @property
    def elapsed(self) -> float:
        return self.t - START


class _CountingStore(InMemorySiteCapabilityStore):
    """Counts the amends. ``fault``, when set, is asked with each amend's
    number (from 1): None lets the amend through, False refuses it (another
    round took over), an exception is raised (the database is gone)."""

    amends = 0
    fault: Any = None

    def amend(self, round_id: str, change: Any) -> bool:
        self.amends += 1
        answer = self.fault(self.amends) if self.fault else None
        if answer is None:
            return super().amend(round_id, change)
        return _raise_or(answer)


def _entry(state: str = "pending", reason: str = "", **over: Any) -> dict[str, Any]:
    entry = {
        "state": state,
        "reason": reason,
        "measured_at": None,
        "collector": None,
        "facts": None,
        "node_groups": 0,
        "last_attempt": None,
    }
    return {**entry, **over}


def _record(targets: list[_Target]) -> dict[str, Any]:
    compute = {}
    for target in targets:
        compute[target.partition] = (
            _entry("not_measured", target.refusal) if target.refusal else _entry()
        )
    return {
        "format": 2,
        "site": "s",
        "measured_at": "2026-12-29T01:02:03Z",
        "collector": "slurm-login/1",
        "digest": "sha256:" + "a" * 64,
        "login": {},
        "flags": {},
        "compute": compute,
    }


GPU = _Target("gpu", 0)
CPU = _Target("cpu", 1)
WD_GPU = f"{ROOT}/checkup-{ROUND}-0-wd"
WD_CPU = f"{ROOT}/checkup-{ROUND}-1-wd"


def _stored(targets: list[_Target], **parts: dict[str, Any]) -> _CountingStore:
    """A store holding the round as ``start_round`` leaves it; *parts* then
    overwrite fields of the private progress (what a dead server left)."""
    store = _CountingStore("v")
    progress = scr.initial_progress(ROUND, targets, started_by="admin", started_at=START)
    assert store.start_round(_record(targets), progress, now=START) == "started"
    for name, fields in parts.items():
        store.rounds["v"]["partitions"][name].update(fields)
    return store


def _run(
    executor: Any,
    targets: list[_Target] | None = None,
    clock: _Clock | None = None,
    fault: Any = None,
) -> tuple[_CountingStore, _Clock]:
    targets = [GPU] if targets is None else targets
    clock = clock or _Clock()
    store = _stored(targets)
    store.fault = fault
    scr.run_round(executor, store, targets, ROUND, now=clock.now, sleep=clock.sleep)
    return store, clock


def _resume(executor: Any, store: Any, clock: _Clock | None = None) -> _Clock:
    clock = clock or _Clock()
    scr.resume_round(executor, store, now=clock.now, sleep=clock.sleep)
    return clock


def _outcome(store: Any, name: str = "gpu") -> tuple[str, str]:
    entry = store.get()["compute"][name]
    return entry["state"], entry["reason"]


def _phases(store: Any) -> tuple[str, list[str]]:
    progress = store.progress()
    return progress["state"], [part["phase"] for part in progress["partitions"].values()]


# ── the round's identity and first progress ──────────────────────────────


def test_a_round_id_is_twelve_hex_digits_and_new_each_time() -> None:
    first, second = scr.new_round_id(), scr.new_round_id()
    assert (len(first), int(first, 16) >= 0, first != second) == (12, True, True)


def test_the_limits_are_the_contracts() -> None:
    limits = (scr.TIME_LIMIT_SEC, scr.PENDING_DEADLINE_SEC, scr.SLURM_DEADLINE_SEC)
    assert limits == (120, 900, 1320)
    budgets = (scr.POLL_SECONDS, scr.CANCEL_SETTLE_SEC, scr.UNREADABLE_BUDGET_SEC)
    assert budgets == (15.0, 300, 600)
    assert (scr.ROUND_EXPIRY_SEC, scr.MIN_ROUND_INTERVAL_SEC) == (2400, 600)


def test_the_first_progress_plans_each_target_without_a_refusal() -> None:
    targets = [GPU, _Target("big", 1, refusal="identity")]
    progress = scr.initial_progress(ROUND, targets, started_by="admin", started_at=START)
    planned = {
        "index": 0,
        "phase": "planned",
        "workdir": "",
        "job_id": "",
        "submitted_at": None,
        "running_since": None,
        "unreadable_since": None,
        "cancel_since": None,
    }
    assert progress == {
        "round": ROUND,
        "state": "running",
        "started_by": "admin",
        "started_at": START,
        "partitions": {"gpu": planned, "big": {**planned, "index": 1, "phase": "done"}},
    }


def test_a_round_with_nothing_to_submit_starts_done() -> None:
    targets = [_Target("gpu", 0, refusal="identity")]
    progress = scr.initial_progress(ROUND, targets, started_by="admin", started_at=START)
    assert (progress["state"], progress["partitions"]["gpu"]["phase"]) == ("done", "done")


@pytest.mark.parametrize(
    ("progress", "age", "block"),
    [
        (None, 0, ""),
        ({"state": "running"}, 2399, "running"),
        ({"state": "running"}, 2400, ""),
        ({"state": "done"}, 599, "too_soon"),
        ({"state": "done"}, 600, ""),
    ],
)
def test_round_block_is_the_stores_rule(progress: Any, age: float, block: str) -> None:
    if progress is not None:
        progress = {**progress, "round": ROUND, "started_at": START}
    assert scr.round_block(progress, now=START + age) == block


# ── a job that completes ─────────────────────────────────────────────────


def test_a_completed_job_with_a_good_reply_is_measured_and_its_workdir_removed() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING", "RUNNING", "COMPLETED"]
    store, clock = _run(executor)
    entry = store.get()["compute"]["gpu"]
    assert (entry["state"], entry["facts"], entry["measured_at"]) == ("measured", FACTS, "at-30")
    assert executor.verbs() == [
        "mkwd",
        "survey-job",
        "submit",
        "status",
        "status",
        "status",
        "read-reply",
        "rmwd",
    ]
    assert executor.calls[-2:] == [("read-reply", (ROOT, WD_GPU, 65536)), ("rmwd", WD_GPU)]
    assert (_phases(store), clock.sleeps) == (("done", ["done"]), [15.0, 15.0])
    # staged, submitted, running, measured, closed: one amend each.
    assert store.amends == 5


def test_the_job_script_is_asked_for_with_checked_scalars_only() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    target = _Target("gpu", 0, cpus=4, account="proj-a", gres="gpu:a100:1", exclusive=True)
    _run(executor, [target])
    expected = (ROOT, WD_GPU, "--partition", "gpu", "--round", ROUND, "--index", 0)
    expected += ("--time-limit", 120, "--deadline", 1320, "--cpus", 4)
    expected += ("--account", "proj-a", "--gres", "gpu:a100:1", "--exclusive")
    assert executor.calls[:3] == [
        ("mkwd", f"checkup-{ROUND}-0-"),
        ("survey-job", expected),
        ("submit", (ROOT, WD_GPU)),
    ]


def test_a_gpu_count_is_passed_when_no_gres_is_set() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    _run(executor, [_Target("gpu", 0, gpus=1)])
    assert executor.calls[1][1][-2:] == ("--gpus", 1)


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (_proc(stdout=b'{"format": 2}'), "unreadable"),
        (_proc(stdout=b"not json"), "unreadable"),
        (_proc(stdout=b" " * 65537), "unreadable"),
        (_proc(returncode=4, stderr=b"refused"), "unreadable"),
        (_proc(stdout=b'{"format": 1, "errors": ["python"]}'), "no_python"),
        (_proc(returncode=3), "failed"),
    ],
)
def test_a_reply_that_cannot_be_used_closes_the_entry(reply: Any, reason: str) -> None:
    executor = _Executor(**{"read-reply": reply})
    executor.states["4201"] = ["COMPLETED"]
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", reason)
    assert (executor.calls[-1], _phases(store)) == (("rmwd", WD_GPU), ("done", ["done"]))


def test_a_reply_the_login_node_does_not_hand_over_is_read_again() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    replies = [_Unreachable("worker", "no answer"), executor.answers["read-reply"]]
    executor._helper = lambda verb, *args, **_kw: (  # type: ignore[method-assign]
        executor.calls.append((verb, args)) or _raise_or(replies.pop(0))
        if verb == "read-reply"
        else _proc(stdout=b"4201\n")
    )
    store, clock = _run(executor)
    assert (_outcome(store), clock.sleeps) == (("measured", ""), [15.0])
    assert executor.verbs().count("read-reply") == 2


def test_the_drivers_job_fits_the_executors_own_mkwd_and_find_jobs() -> None:
    """The real methods run over the scripted helper: the driver hands them
    what they read (the prefix, the job name) and they re-check the answer."""
    executor = _Executor()
    executor.states["4300"] = ["COMPLETED"]
    executor.answers["submit"] = _proc(stdout=b"odd\n")
    listing = f"4300 PENDING umrs-checkup-{ROUND}-0 - {WD_GPU}\n".encode()
    executor._mkwd = lambda job: RemoteSlurmStepExecutor._mkwd(executor, job)  # type: ignore[method-assign]
    executor._find_jobs = lambda name: RemoteSlurmStepExecutor._find_jobs(executor, name)  # type: ignore[method-assign]
    executor._checked = lambda verb, *args, **_kw: (  # type: ignore[method-assign]
        executor.calls.append((verb, args))
        or {"mkwd": WD_GPU.encode() + b"\n", "find-jobs": listing}.get(verb, b"")
    )
    store, _ = _run(executor)
    assert executor.calls[0] == ("mkwd", (ROOT, f"checkup-{ROUND}-0-"))
    assert executor.calls[3] == ("find-jobs", ("--root", ROOT, f"umrs-checkup-{ROUND}-0"))
    assert (_outcome(store), executor.calls[-1]) == (("measured", ""), ("rmwd", WD_GPU))


# ── refusals before a job exists ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (StepExecutionError("setup", "helper survey-job failed (rc=4)"), "refused"),
        (StepExecutionError("setup", "helper survey-job failed (rc=1)"), "refused"),
        (_Unreachable("setup", "helper survey-job did not answer"), "unreachable"),
    ],
)
def test_a_survey_job_the_helper_does_not_write_is_never_submitted(
    error: Exception, reason: str
) -> None:
    executor = _Executor(**{"survey-job": error})
    store, clock = _run(executor)
    assert _outcome(store) == ("not_measured", reason)
    assert executor.verbs() == ["mkwd", "survey-job", "rmwd"]
    assert (_phases(store), clock.sleeps) == (("done", ["done"]), [])


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (StepExecutionError("setup", "helper mkwd failed (rc=4)"), "refused"),
        (_Unreachable("setup", "helper mkwd did not answer"), "unreachable"),
    ],
)
def test_a_workdir_that_cannot_be_made_closes_the_entry(error: Exception, reason: str) -> None:
    executor = _Executor(mkwd=error)
    store, _ = _run(executor)
    assert (_outcome(store), executor.verbs()) == (("not_measured", reason), ["mkwd"])


def test_a_refused_sbatch_closes_the_entry_and_removes_the_workdir() -> None:
    stderr = b'{"detail": "sbatch: error: invalid partition on login.example"}'
    executor = _Executor(submit=_proc(returncode=1, stderr=stderr))
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", "refused")
    assert executor.verbs() == ["mkwd", "survey-job", "submit", "rmwd"]


@pytest.mark.parametrize(
    "answer",
    [
        _proc(
            returncode=1,
            stderr=b'{"detail": "sbatch failed (rc=1): sbatch: error: Batch job submission'
            b' failed: Unable to contact slurm controller (connect failure)"}',
        ),
        _proc(returncode=1, stderr=b'{"detail": "sbatch failed (rc=1): Connection refused"}'),
        _proc(returncode=5, stderr=b'{"detail": "Slurm did not answer"}'),
    ],
)
def test_a_submit_slurm_did_not_answer_is_unreachable_not_refused(answer: Any) -> None:
    """A controller that is down is no verdict: the soft reason keeps the
    partition's earlier facts. The job is looked up; none runs, so the
    workdir goes."""
    executor = _Executor(submit=answer)
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", "unreachable")
    assert executor.verbs() == ["mkwd", "survey-job", "submit", "find-jobs", "rmwd"]


def test_a_target_with_a_refusal_is_never_submitted() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    refused = _Target("big", 0, refusal="identity")
    store, _ = _run(executor, [refused, CPU])
    assert executor.calls[0] == ("mkwd", f"checkup-{ROUND}-1-")
    assert executor.verbs().count("submit") == 1
    assert (_outcome(store, "big"), _outcome(store, "cpu")) == (
        ("not_measured", "identity"),
        ("measured", ""),
    )


def test_a_round_of_refusals_makes_no_call() -> None:
    executor = _Executor()
    store, _ = _run(executor, [_Target("big", 0, refusal="identity")])
    assert (executor.calls, _outcome(store, "big")) == ([], ("not_measured", "identity"))
    assert (_phases(store), store.amends) == (("done", ["done"]), 0)


# ── a submit nobody saw the end of ───────────────────────────────────────


@pytest.mark.parametrize(
    "answer",
    [
        _Unreachable("setup", "helper submit did not answer"),
        _proc(stdout=b"Submitted, perhaps\n"),
        _proc(returncode=1, stderr=b'{"detail": "sbatch timed out"}'),
    ],
)
def test_an_unknown_submit_is_adopted_by_its_workdir(answer: Any) -> None:
    executor = _Executor(submit=answer)
    executor.found = [
        _FoundJob("4100", "RUNNING", f"{ROOT}/checkup-{ROUND}-0-other"),
        _FoundJob("4300", "PENDING", WD_GPU),
    ]
    executor.states["4300"] = ["COMPLETED"]
    store, _ = _run(executor)
    assert executor.calls[3:5] == [
        ("find-jobs", f"umrs-checkup-{ROUND}-0"),
        ("status", "4300"),
    ]
    assert (_outcome(store), executor.calls[-1]) == (("measured", ""), ("rmwd", WD_GPU))


def test_an_unknown_submit_that_queued_nothing_is_unreachable() -> None:
    executor = _Executor(submit=_Unreachable("setup", "helper submit did not answer"))
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", "unreachable")
    assert executor.verbs() == ["mkwd", "survey-job", "submit", "find-jobs", "rmwd"]


def test_an_unknown_submit_whose_search_fails_keeps_the_workdir() -> None:
    executor = _Executor(submit=_Unreachable("setup", "helper submit did not answer"))
    executor.found = StepExecutionError("setup", "helper find-jobs failed (rc=1)")
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", "unreachable")
    assert (executor.verbs()[-1], _phases(store)) == ("find-jobs", ("done", ["done"]))


# ── deadlines ────────────────────────────────────────────────────────────


def test_a_job_still_queued_at_the_deadline_is_cancelled() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    executor.after_cancel["4201"] = ["CANCELLED"]
    store, clock = _run(executor)
    assert (_outcome(store), clock.elapsed) == (("not_measured", "queue"), 900.0)
    assert executor.calls[-3:] == [("cancel", "4201"), ("status", "4201"), ("rmwd", WD_GPU)]
    assert executor.verbs().count("cancel") == 1


def test_a_job_that_runs_too_long_is_cancelled() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING", "RUNNING"]
    executor.after_cancel["4201"] = ["CANCELLED"]
    store, clock = _run(executor)
    # Seen running at 15 s; given up 120 s + 300 s later.
    assert (_outcome(store), clock.elapsed) == (("not_measured", "timeout"), 435.0)
    assert executor.calls[-3:] == [("cancel", "4201"), ("status", "4201"), ("rmwd", WD_GPU)]


def test_a_job_slurm_ends_at_its_time_limit_is_a_timeout_that_keeps_earlier_facts() -> None:
    executor = _Executor()
    executor.states["4201"] = ["RUNNING", "TIMEOUT"]
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", "timeout")
    assert executor.calls[-2:] == [("tail-log", (ROOT, WD_GPU, 4096)), ("rmwd", WD_GPU)]
    assert "cancel" not in executor.verbs()


@pytest.mark.parametrize("state", ["FAILED", "CANCELLED", "DEADLINE", "NODE_FAIL"])
def test_a_job_that_ends_badly_has_failed(state: str) -> None:
    executor = _Executor()
    executor.states["4201"] = ["RUNNING", state]
    store, _ = _run(executor)
    assert _outcome(store) == ("not_measured", "failed")
    assert executor.calls[-2:] == [("tail-log", (ROOT, WD_GPU, 4096)), ("rmwd", WD_GPU)]
    assert "planted-log-line" not in json.dumps([store.get(), store.progress()])


@pytest.mark.parametrize("state", ["UNREACHABLE", "UNKNOWN"])
def test_a_state_unreadable_past_the_budget_is_unreachable(state: str) -> None:
    executor = _Executor()
    executor.states["4201"] = [state]
    store, clock = _run(executor)
    # 600 s unreadable, then 300 s of cancels that never settle.
    assert (_outcome(store), clock.elapsed) == (("not_measured", "unreachable"), 900.0)
    assert ("rmwd" in executor.verbs(), executor.verbs().count("cancel")) == (False, 21)
    assert _phases(store) == ("done", ["done"])


def test_a_state_readable_again_starts_the_budget_anew() -> None:
    executor = _Executor()
    executor.states["4201"] = ["UNKNOWN"] * 39 + ["PENDING"] + ["UNREACHABLE"] * 39 + ["COMPLETED"]
    store, clock = _run(executor)
    assert (_outcome(store), clock.elapsed) == (("measured", ""), 1185.0)
    assert "cancel" not in executor.verbs()


def test_a_cancel_is_sent_again_until_the_job_is_terminal() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    executor.after_cancel["4201"] = ["PENDING", "COMPLETING", "CANCELLED"]
    store, clock = _run(executor)
    assert (executor.verbs().count("cancel"), clock.elapsed) == (3, 930.0)
    assert executor.calls[-1] == ("rmwd", WD_GPU)
    assert (_outcome(store), _phases(store)) == (("not_measured", "queue"), ("done", ["done"]))


def test_a_round_past_its_expiry_cancels_its_jobs_and_ends() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    clock = _Clock()
    clock.on_sleep = lambda: setattr(clock, "t", START + scr.ROUND_EXPIRY_SEC)
    store, _ = _run(executor, clock=clock)
    # One cancel, one state read; the job is not terminal, its workdir stays.
    assert executor.verbs()[-3:] == ["status", "cancel", "status"]
    assert (_outcome(store), _phases(store)) == (
        ("not_measured", "interrupted"),
        ("done", ["done"]),
    )


# ── a displaced driver, a broken driver ──────────────────────────────────


def test_a_displaced_round_cancels_its_jobs_and_writes_nothing_more() -> None:
    executor = _Executor()
    executor.states.update({"4201": ["PENDING", "RUNNING"], "4202": ["PENDING"]})
    clock = _Clock()
    other = scr.initial_progress("ffffffffffff", [GPU, CPU], started_by="x", started_at=START)
    store = _stored([GPU, CPU])
    clock.on_sleep = lambda: store.rounds.update(v=copy.deepcopy(other))
    scr.run_round(executor, store, [GPU, CPU], ROUND, now=clock.now, sleep=clock.sleep)
    # The second tick's first write is refused: both jobs are cancelled.
    assert executor.calls[-5:] == [
        ("status", "4201"),
        ("cancel", "4201"),
        ("status", "4201"),
        ("cancel", "4202"),
        ("status", "4202"),
    ]
    assert (store.progress(), clock.sleeps) == (other, [15.0])
    assert (_outcome(store, "gpu"), _outcome(store, "cpu")) == (("pending", ""), ("pending", ""))


def test_a_round_that_is_not_the_stored_one_makes_no_call() -> None:
    executor = _Executor()
    store = _stored([GPU])
    scr.run_round(executor, store, [GPU], "ffffffffffff")
    assert (executor.calls, store.amends, _outcome(store)) == ([], 0, ("pending", ""))


def test_an_exception_in_a_transition_interrupts_what_is_left() -> None:
    planted = "planted-exception-text ssh svc@login.example"
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    script = executor._checked
    executor._checked = lambda verb, *args, **kw: (  # type: ignore[method-assign]
        _raise_or(RuntimeError(planted)) if args[3] == "cpu" else script(verb, *args, **kw)
    )
    store, _ = _run(executor, [GPU, CPU])
    assert (_outcome(store, "gpu"), _outcome(store, "cpu")) == (
        ("not_measured", "interrupted"),
        ("not_measured", "interrupted"),
    )
    assert _phases(store) == ("done", ["done", "done"])
    assert executor.calls[-2:] == [("cancel", "4201"), ("status", "4201")]
    stored = json.dumps([store.get(), store.progress()])
    assert ("planted" in stored, "login.example" in stored) == (False, False)


def test_a_store_that_fails_while_closing_does_not_raise() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    store = _stored([GPU])
    amend = store.amend
    store.amend = lambda *args: (  # type: ignore[method-assign]
        amend(*args) if store.amends < 3 else _raise_or(ConnectionError("the database is gone"))
    )
    scr.run_round(executor, store, [GPU], ROUND, now=_Clock().now, sleep=_Clock().sleep)
    assert _outcome(store) == ("measured", "")


_GONE = ConnectionError("the database is gone")


@pytest.mark.parametrize("answer", [False, _GONE])
def test_a_job_whose_submitted_write_fails_is_cancelled(answer: Any) -> None:
    """sbatch answered a job id; the store then refuses (a takeover) or
    fails for good. The driver knows the job and gives it up."""
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    executor.after_cancel["4201"] = ["CANCELLED"]
    _run(executor, fault=lambda n: None if n == 1 else answer)
    assert executor.verbs()[:3] == ["mkwd", "survey-job", "submit"]
    assert executor.calls[3:] == [("cancel", "4201"), ("status", "4201"), ("rmwd", WD_GPU)]


def test_an_adopted_job_whose_submitted_write_fails_is_cancelled() -> None:
    executor = _Executor(submit=_Unreachable("setup", "helper submit did not answer"))
    executor.found = [_FoundJob("4300", "PENDING", WD_GPU)]
    executor.states["4300"] = ["PENDING"]
    _run(executor, fault=lambda n: None if n == 1 else False)
    assert executor.calls[3:] == [
        ("find-jobs", f"umrs-checkup-{ROUND}-0"),
        ("cancel", "4300"),
        ("status", "4300"),
    ]


@pytest.mark.parametrize("answer", [False, _GONE])
def test_a_workdir_whose_staged_write_fails_is_removed(answer: Any) -> None:
    executor = _Executor()
    _run(executor, fault=lambda _n: answer)
    assert executor.calls == [("mkwd", f"checkup-{ROUND}-0-"), ("rmwd", WD_GPU)]


def test_a_store_that_fails_once_in_a_transition_is_asked_again() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    store, clock = _run(executor, fault=lambda n: _GONE if n == 2 else None)
    assert (_outcome(store), _phases(store)) == (("measured", ""), ("done", ["done"]))
    # The wait before the second try of the ``submitted`` write.
    assert (clock.sleeps, "cancel" in executor.verbs()) == ([15.0], False)


def test_a_close_that_fails_is_tried_again() -> None:
    store, clock = _run(None, fault=lambda n: _GONE if n < 3 else None)
    assert (_outcome(store), _phases(store)) == (
        ("not_measured", "unreachable"),
        ("done", ["done"]),
    )
    assert (store.amends, clock.sleeps) == (3, [15.0, 15.0])


def test_a_close_that_keeps_failing_is_given_up_without_raising() -> None:
    store, clock = _run(None, fault=lambda _n: _GONE)
    assert (store.amends, clock.sleeps) == (scr.CLOSE_TRIES, [15.0, 15.0])
    assert (_outcome(store), _phases(store)) == (("pending", ""), ("running", ["planned"]))


def test_a_round_past_its_expiry_removes_the_workdir_of_a_job_that_ended() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    executor.after_cancel["4201"] = ["CANCELLED"]
    clock = _Clock()
    clock.on_sleep = lambda: setattr(clock, "t", START + scr.ROUND_EXPIRY_SEC)
    store, _ = _run(executor, clock=clock)
    assert executor.calls[-3:] == [("cancel", "4201"), ("status", "4201"), ("rmwd", WD_GPU)]
    assert _outcome(store) == ("not_measured", "interrupted")


class _UnreadStore(_CountingStore):
    """The next ``lost`` reads of the progress raise (the database is gone);
    ``raised`` counts them."""

    lost = 0
    raised = 0

    def progress(self) -> Any:
        if self.raised < self.lost:
            self.raised += 1
            raise ConnectionError("the database is gone")
        return super().progress()


def _unread(lost: int, **parts: dict[str, Any]) -> _UnreadStore:
    store = _stored([GPU], **parts)
    store.__class__ = _UnreadStore
    store.lost = lost  # type: ignore[attr-defined]
    return store  # type: ignore[return-value]


def test_a_progress_that_cannot_be_read_at_first_is_read_again() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    store = _unread(scr.READ_TRIES - 1)
    clock = _Clock()
    scr.run_round(executor, store, [GPU], ROUND, now=clock.now, sleep=clock.sleep)
    assert (store.raised, clock.sleeps) == (scr.READ_TRIES - 1, [15.0] * (scr.READ_TRIES - 1))
    assert (_outcome(store), _phases(store)) == (("measured", ""), ("done", ["done"]))


def test_a_progress_that_cannot_be_read_closes_the_round_without_a_call() -> None:
    executor = _Executor()
    store = _unread(scr.READ_TRIES)
    clock = _Clock()
    scr.run_round(executor, store, [GPU], ROUND, now=clock.now, sleep=clock.sleep)
    assert (executor.calls, clock.sleeps) == ([], [15.0] * (scr.READ_TRIES - 1))
    assert (store.raised, store.amends) == (scr.READ_TRIES, 1)
    assert (_outcome(store), _phases(store)) == (
        ("not_measured", "interrupted"),
        ("done", ["done"]),
    )


def test_resume_closes_a_round_whose_progress_cannot_be_read() -> None:
    """After a restart no round id is known: the close asks the store for
    the running round, here on its second try."""
    executor = _Executor()
    store = _unread(scr.READ_TRIES + 1, gpu=_SUBMITTED)
    clock = _resume(executor, store)
    assert (executor.calls, store.raised) == ([], scr.READ_TRIES + 1)
    assert clock.sleeps == [15.0] * scr.READ_TRIES
    assert (_outcome(store), _phases(store)) == (
        ("not_measured", "interrupted"),
        ("done", ["done"]),
    )


def test_a_round_nobody_can_read_or_close_is_given_up_without_raising() -> None:
    executor = _Executor()
    store = _unread(99)
    store.fault = lambda _n: _GONE
    clock = _Clock()
    scr.run_round(executor, store, [GPU], ROUND, now=clock.now, sleep=clock.sleep)
    _resume(executor, store, clock)
    # The resumed driver knows no round id: each of its close tries reads too.
    tries = scr.READ_TRIES + scr.CLOSE_TRIES
    assert (executor.calls, store.amends) == ([], scr.CLOSE_TRIES)
    assert (store.raised, len(clock.sleeps)) == (tries + scr.READ_TRIES, 2 * (tries - 2))


def test_without_an_executor_the_round_is_closed_unreachable() -> None:
    store, clock = _run(None)
    assert (_outcome(store), _phases(store)) == (
        ("not_measured", "unreachable"),
        ("done", ["done"]),
    )
    assert (store.amends, clock.sleeps) == (1, [])


# ── after a restart ──────────────────────────────────────────────────────

_SUBMITTED = {"phase": "submitted", "workdir": WD_GPU, "job_id": "4201", "submitted_at": START}


def test_resume_chases_a_submitted_job_with_its_stored_times() -> None:
    executor = _Executor()
    executor.states["4201"] = ["PENDING"]
    executor.after_cancel["4201"] = ["CANCELLED"]
    store = _stored([GPU], gpu=_SUBMITTED)
    clock = _Clock()
    clock.t = START + 870
    _resume(executor, store, clock)
    # The wait counts from the stored submit time, not from the restart.
    assert (_outcome(store), clock.elapsed) == (("not_measured", "queue"), 900.0)
    assert executor.verbs() == ["status", "status", "status", "cancel", "status", "rmwd"]


def test_resume_reads_the_reply_of_a_job_that_completed_meanwhile() -> None:
    executor = _Executor()
    executor.states["4201"] = ["COMPLETED"]
    store = _stored([GPU], gpu=_SUBMITTED)
    _resume(executor, store)
    assert (_outcome(store), _phases(store)) == (("measured", ""), ("done", ["done"]))
    assert executor.verbs() == ["status", "read-reply", "rmwd"]


def test_resume_chases_a_cancel_and_leaves_its_entry() -> None:
    executor = _Executor()
    executor.states["4201"] = ["RUNNING"]
    executor.after_cancel["4201"] = ["RUNNING", "CANCELLED"]
    cancelling = {**_SUBMITTED, "phase": "cancelling", "cancel_since": START}
    store = _stored([GPU], gpu=cancelling)
    store.records["v"]["compute"]["gpu"] = _entry("not_measured", "queue")
    _resume(executor, store)
    assert executor.verbs() == ["cancel", "status", "cancel", "status", "rmwd"]
    assert (_outcome(store), _phases(store)) == (("not_measured", "queue"), ("done", ["done"]))


def test_resume_adopts_the_job_of_a_staged_workdir() -> None:
    executor = _Executor()
    executor.found = [_FoundJob("4300", "RUNNING", WD_GPU)]
    executor.states["4300"] = ["RUNNING", "COMPLETED"]
    store = _stored([GPU], gpu={"phase": "staged", "workdir": WD_GPU})
    seen: list[Any] = []
    clock = _Clock()
    clock.on_sleep = lambda: seen.append(store.progress()["partitions"]["gpu"])
    _resume(executor, store, clock)
    assert executor.calls[0] == ("find-jobs", f"umrs-checkup-{ROUND}-0")
    assert (seen[0]["job_id"], seen[0]["submitted_at"]) == ("4300", START)
    assert (_outcome(store), executor.calls[-1]) == (("measured", ""), ("rmwd", WD_GPU))


def test_resume_removes_a_staged_workdir_that_has_no_job() -> None:
    executor = _Executor()
    executor.found = [_FoundJob("4100", "RUNNING", f"{ROOT}/checkup-{ROUND}-0-other")]
    store = _stored([GPU], gpu={"phase": "staged", "workdir": WD_GPU})
    _resume(executor, store)
    assert _outcome(store) == ("not_measured", "interrupted")
    assert executor.calls == [("find-jobs", f"umrs-checkup-{ROUND}-0"), ("rmwd", WD_GPU)]


_MEASURED = {"measured_at": "at-earlier", "collector": "slurm-node/1", "facts": FACTS}


def _staged_with_facts() -> _CountingStore:
    """A staged workdir whose pending entry carries the earlier check-up's
    facts: what a driver leaves whose ``submitted`` write and close failed."""
    store = _stored([GPU], gpu={"phase": "staged", "workdir": WD_GPU})
    store.records["v"]["compute"]["gpu"] = _entry(**_MEASURED)
    return store


def _kept(store: Any) -> tuple[str, Any, str]:
    entry = store.get()["compute"]["gpu"]
    return entry["state"], entry["facts"], entry["last_attempt"]["reason"]


@pytest.mark.parametrize("state", ["CANCELLED", "FAILED", "DEADLINE"])
def test_resume_interrupts_a_staged_job_found_already_ended(state: str) -> None:
    """The driver cancels a job whose ``submitted`` write fails: its ending
    is no verdict on the node, and the earlier facts stay."""
    executor = _Executor()
    executor.found = [_FoundJob("4300", state, WD_GPU)]
    store = _staged_with_facts()
    _resume(executor, store)
    assert executor.calls == [("find-jobs", f"umrs-checkup-{ROUND}-0"), ("rmwd", WD_GPU)]
    assert (_kept(store), _phases(store)) == (
        ("measured", FACTS, "interrupted"),
        ("done", ["done"]),
    )


@pytest.mark.parametrize(
    ("states", "reply"),
    [
        (["COMPLETING", "CANCELLED"], None),
        (["COMPLETED"], _proc(returncode=scr._HELPER_ABSENT)),
    ],
)
def test_resume_interrupts_an_adopted_staged_job_that_ends_without_a_reply(
    states: list[str], reply: Any
) -> None:
    executor = _Executor(**({"read-reply": reply} if reply else {}))
    executor.found = [_FoundJob("4300", states[0], WD_GPU)]
    executor.states["4300"] = states
    store = _staged_with_facts()
    _resume(executor, store)
    assert (_kept(store), executor.calls[-1]) == (
        ("measured", FACTS, "interrupted"),
        ("rmwd", WD_GPU),
    )


def test_a_submitted_job_that_ends_badly_after_a_restart_has_still_failed() -> None:
    executor = _Executor()
    executor.states["4201"] = ["CANCELLED"]
    store = _stored([GPU], gpu=_SUBMITTED)
    store.records["v"]["compute"]["gpu"] = _entry(**_MEASURED)
    _resume(executor, store)
    assert _outcome(store) == ("not_measured", "failed")


def test_resume_interrupts_a_planned_target_and_submits_nothing() -> None:
    executor = _Executor()
    executor.states["4202"] = ["COMPLETED"]
    submitted = {**_SUBMITTED, "workdir": WD_CPU, "job_id": "4202"}
    store = _stored([GPU, CPU], cpu=submitted)
    _resume(executor, store)
    assert (_outcome(store, "gpu"), _outcome(store, "cpu")) == (
        ("not_measured", "interrupted"),
        ("measured", ""),
    )
    assert not {"mkwd", "survey-job", "submit"} & set(executor.verbs())


def test_resume_closes_an_expired_round_without_a_call() -> None:
    executor = _Executor()
    store = _stored([GPU, CPU], gpu=_SUBMITTED)
    clock = _Clock()
    clock.t = START + scr.ROUND_EXPIRY_SEC
    _resume(executor, store, clock)
    assert (executor.calls, clock.sleeps) == ([], [])
    assert (_outcome(store, "gpu"), _outcome(store, "cpu")) == (
        ("not_measured", "interrupted"),
        ("not_measured", "interrupted"),
    )
    assert _phases(store) == ("done", ["done", "done"])


@pytest.mark.parametrize("state", [None, "done"])
def test_resume_does_nothing_without_a_running_round(state: str | None) -> None:
    executor = _Executor()
    store = _CountingStore("v")
    if state:
        store = _stored([GPU])
        store.rounds["v"]["state"] = state
    _resume(executor, store)
    assert (executor.calls, store.amends) == ([], 0)


# ── what the record never holds ──────────────────────────────────────────


def test_no_job_id_workdir_host_or_round_reaches_the_record() -> None:
    executor = _Executor(
        **{"tail-log": _proc(stdout=b"node17.login.example: /work/root/x: denied")}
    )
    executor.states.update(
        {"4201": ["RUNNING", "COMPLETED"], "4202": ["FAILED"], "4203": ["PENDING"]}
    )
    executor.after_cancel["4203"] = ["CANCELLED"]
    targets = [GPU, CPU, _Target("long", 2), _Target("big", 3, refusal="identity")]
    store, _ = _run(executor, targets)
    reasons = [_outcome(store, name) for name in ("gpu", "cpu", "long")]
    assert reasons == [("measured", ""), ("not_measured", "failed"), ("not_measured", "queue")]
    served = json.dumps(store.get())
    private = ("4201", "4202", "4203", ROOT, "checkup-", ROUND, "login.example", "node17")
    assert [word for word in private if word in served] == []
    assert "4203" in json.dumps(store.progress())


# ── the thread ───────────────────────────────────────────────────────────


def test_the_round_thread_is_a_named_daemon_that_runs_the_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[tuple[Any, ...]] = []
    monkeypatch.setattr(scr, "run_round", lambda *args: ran.append(args))
    thread = scr.start_round_thread("executor", "store", [GPU], ROUND)
    thread.join()
    assert (thread.name, thread.daemon) == ("umrs-site-checkup", True)
    assert ran == [("executor", "store", [GPU], ROUND)]
