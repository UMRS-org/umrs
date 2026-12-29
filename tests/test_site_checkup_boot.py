"""The boot hook of the site check-up round (ADR-141).

``site_capabilities.resume_round_at_boot`` reads the stored round progress
and, when it says running, chases the round in a daemon thread; a round that
nobody can follow is closed through the store. The store, the step executor
and the round module are fakes: no database, cluster or job.

``server_umrs`` keeps only a call to the hook. That module needs the model
server's own packages, so its two functions are read from the source file and
run on their own instead of importing it.
"""

from __future__ import annotations

import ast
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.api import site_capabilities as api

_SSH_LINE = "ssh -i /home/umrs/.ssh/id_file svc-login@login1.cluster.example"
_WAIT_SEC = 60.0
_ROUND = "0123456789ab"
_NOW = 1_800_000_000.0
_AT = "2027-01-15T08:00:00Z"
_SERVER = Path(api.__file__).resolve().parents[2] / "server_umrs.py"
_HOOK_MODULE = "umrs.api.site_capabilities"


def _entry(state: str, reason: str = "") -> dict[str, Any]:
    return {"state": state, "reason": reason, "last_attempt": None}


def _running() -> dict[str, Any]:
    return {"round": _ROUND, "state": "running", "partitions": {"gpu": {"job_id": "41"}}}


def _record() -> dict[str, Any]:
    compute = {
        "gpu": _entry("pending"),
        "cpu": _entry("measured"),
        "old": _entry("not_measured", "unavailable"),
    }
    return {"format": 2, "compute": compute}


class _Store:
    """A store that holds the record and the private round progress.

    ``fail`` names the methods that raise.
    """

    def __init__(self, progress: Any = None, record: Any = None) -> None:
        self.checkup = progress
        self.record = record
        self.fail: set[str] = set()
        self.amended: list[str] = []

    def progress(self) -> Any:
        if "progress" in self.fail:
            raise RuntimeError("relation site_capabilities does not exist")
        return self.checkup

    def amend(self, round_id: str, change: Any) -> bool:
        self.amended.append(round_id)
        if "amend" in self.fail:
            raise RuntimeError("the database did not answer")
        if (self.checkup or {}).get("round") != round_id:
            return False
        self.record, self.checkup = change(self.record, self.checkup)
        return True


@pytest.fixture
def boot(monkeypatch) -> SimpleNamespace:
    """The hook's seams: the store, the lane, the round and the clock."""
    state = SimpleNamespace(store=_Store(), built=[], resumed=[], build_error=None)
    state.done = threading.Event()

    def build() -> str:
        state.built.append("slurm-remote")
        if state.build_error is not None:
            raise state.build_error
        return "executor"

    def resume(executor: Any, store: Any) -> None:
        thread = threading.current_thread()
        state.resumed.append((executor, store, thread.daemon, thread.name))
        state.done.set()

    def not_measured(record: dict, partition: str, reason: str, at: str) -> dict:
        entry = {**_entry("not_measured", reason), "last_attempt": at}
        return {**record, "compute": {**record["compute"], partition: entry}}

    monkeypatch.setattr(api, "_store", lambda: state.store)
    monkeypatch.setattr(api, "_executor", build)
    monkeypatch.setattr(api, "_resume_round", resume)
    monkeypatch.setattr(api, "_not_measured", not_measured)
    monkeypatch.setattr(api, "_now", lambda: _NOW)
    return state


def _reasons(store: _Store) -> dict[str, str]:
    return {name: entry["reason"] for name, entry in store.record["compute"].items()}


def test_a_running_round_is_resumed_once_in_a_daemon_thread(boot) -> None:
    boot.store = _Store(_running(), _record())
    thread = api.resume_round_at_boot()
    assert boot.done.wait(_WAIT_SEC)
    thread.join(_WAIT_SEC)
    assert boot.resumed == [("executor", boot.store, True, "umrs-site-checkup")]
    assert boot.built == ["slurm-remote"]
    assert thread is not threading.current_thread()
    assert (boot.store.amended, boot.store.record) == ([], _record())


@pytest.mark.parametrize(
    "store",
    [
        None,
        _Store(None),
        _Store({"round": _ROUND, "state": "done"}),
        _Store({}),
        _Store("running"),
    ],
)
def test_nothing_is_resumed_without_a_running_round(boot, store) -> None:
    boot.store = store
    assert api.resume_round_at_boot() is None
    assert (boot.built, boot.resumed) == ([], [])


def test_a_store_that_raises_is_logged_and_the_boot_goes_on(boot, caplog) -> None:
    boot.store = _Store(_running())
    boot.store.fail = {"progress"}
    with caplog.at_level(logging.WARNING, logger=api.logger.name):
        assert api.resume_round_at_boot() is None
    assert (boot.built, boot.resumed, boot.store.amended) == ([], [], [])
    assert "site check-up round not resumed" in caplog.text


def test_a_store_that_does_not_build_is_logged_and_the_boot_goes_on(
    boot, monkeypatch, caplog
) -> None:
    def broken() -> Any:
        raise RuntimeError("the database did not answer")

    monkeypatch.setattr(api, "_store", broken)
    with caplog.at_level(logging.WARNING, logger=api.logger.name):
        assert api.resume_round_at_boot() is None
    assert (boot.built, boot.resumed) == ([], [])
    assert "site check-up round not resumed" in caplog.text


def test_an_executor_that_does_not_build_closes_the_round_as_unreachable(boot, caplog) -> None:
    boot.store = _Store(_running(), _record())
    boot.build_error = RuntimeError(f"command failed: {_SSH_LINE}")
    with caplog.at_level(logging.WARNING, logger=api.logger.name):
        assert api.resume_round_at_boot() is None
    assert (boot.built, boot.resumed, boot.store.amended) == (["slurm-remote"], [], [_ROUND])
    assert _reasons(boot.store) == {"gpu": "unreachable", "cpu": "", "old": "unavailable"}
    assert boot.store.record["compute"]["gpu"]["last_attempt"] == _AT
    assert boot.store.checkup == {**_running(), "state": "done"}
    assert "the step lane did not build" in caplog.text
    assert "svc-login" not in str(boot.store.record) + str(boot.store.checkup)


def test_a_thread_that_does_not_start_closes_the_round_as_interrupted(
    boot, monkeypatch, caplog
) -> None:
    def no_thread(_executor: Any, _store: Any) -> Any:
        raise RuntimeError("can't start new thread")

    boot.store = _Store(_running(), _record())
    monkeypatch.setattr(api, "_resume_round_thread", no_thread)
    with caplog.at_level(logging.WARNING, logger=api.logger.name):
        assert api.resume_round_at_boot() is None
    assert _reasons(boot.store) == {"gpu": "interrupted", "cpu": "", "old": "unavailable"}
    assert (boot.store.checkup["state"], boot.resumed) == ("done", [])
    assert "its thread did not start" in caplog.text


def test_a_round_that_cannot_be_closed_is_logged_and_the_boot_goes_on(boot, caplog) -> None:
    boot.store = _Store(_running(), _record())
    boot.store.fail = {"amend"}
    boot.build_error = RuntimeError("no lane")
    with caplog.at_level(logging.WARNING, logger=api.logger.name):
        assert api.resume_round_at_boot() is None
    assert (boot.store.record, boot.store.checkup) == (_record(), _running())
    assert "the round was not closed" in caplog.text


@pytest.mark.parametrize("record", [None, {"format": 1}, {"compute": {"gpu": "pending"}}])
def test_a_record_without_pending_entries_only_ends_the_progress(boot, record) -> None:
    boot.store = _Store(_running(), record)
    boot.build_error = RuntimeError("no lane")
    assert api.resume_round_at_boot() is None
    assert (boot.store.record, boot.store.checkup["state"]) == (record, "done")


def test_the_resume_seams_call_the_round_and_the_check_up_modules(monkeypatch) -> None:
    from umrs.server import site_checkup

    calls: list = []
    module = SimpleNamespace(resume_round=lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setitem(sys.modules, "umrs.server.site_checkup_round", module)
    monkeypatch.setattr(
        site_checkup,
        "with_not_measured",
        lambda *args, **kwargs: calls.append((args, kwargs)),
        raising=False,
    )
    api._resume_round("executor", "store")
    api._not_measured({"r": 1}, "gpu", "unreachable", _AT)
    assert calls == [
        (("executor", "store"), {}),
        (({"r": 1}, "gpu", "unreachable"), {"at": _AT}),
    ]


# ── server_umrs: read from its source, never imported ────────────────────


def _server_function(name: str) -> str:
    """The source text of one top-level function of ``server_umrs``."""
    source = _SERVER.read_text(encoding="utf-8")
    found = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return ast.get_source_segment(source, found[0])


def _server_hook(log: logging.Logger) -> Any:
    """``server_umrs._resume_site_checkup``, compiled on its own."""
    namespace: dict[str, Any] = {"logger": log}
    exec(_server_function("_resume_site_checkup"), namespace)
    return namespace["_resume_site_checkup"]


def test_the_server_hook_calls_the_boot_function(monkeypatch) -> None:
    calls: list = []
    module = SimpleNamespace(resume_round_at_boot=lambda: calls.append("resumed"))
    monkeypatch.setitem(sys.modules, _HOOK_MODULE, module)
    assert _server_hook(logging.getLogger("server-hook"))() is None
    assert calls == ["resumed"]


@pytest.mark.parametrize("module", [None, SimpleNamespace()])
def test_a_hook_that_does_not_load_is_logged_and_the_boot_goes_on(
    monkeypatch, caplog, module
) -> None:
    monkeypatch.setitem(sys.modules, _HOOK_MODULE, module)
    with caplog.at_level(logging.WARNING, logger="server-hook"):
        assert _server_hook(logging.getLogger("server-hook"))() is None
    assert "site check-up round not resumed" in caplog.text


def test_a_hook_that_raises_is_logged_and_the_boot_goes_on(monkeypatch, caplog) -> None:
    def broken() -> None:
        raise RuntimeError(f"command failed: {_SSH_LINE}")

    monkeypatch.setitem(sys.modules, _HOOK_MODULE, SimpleNamespace(resume_round_at_boot=broken))
    with caplog.at_level(logging.WARNING, logger="server-hook"):
        assert _server_hook(logging.getLogger("server-hook"))() is None
    assert "site check-up round not resumed" in caplog.text


def test_the_boot_resumes_the_round_after_the_step_lane_reaper() -> None:
    source = _server_function("main")
    reaper = source.index("_start_step_lane_reaper(booted_at, durable_job_runtime)")
    assert source.count("_resume_site_checkup()") == 1
    assert source.index("_resume_site_checkup()") > reaper
