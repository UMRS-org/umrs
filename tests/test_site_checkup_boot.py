"""The boot hook of the site check-up round (ADR-141).

``server_umrs._resume_site_checkup`` reads the stored round progress and,
when it says running, chases the round in a daemon thread. The store, the
step executor and the round module are fakes: no database, cluster or job.
"""

from __future__ import annotations

import inspect
import logging
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest
import server_umrs
from umrs.server import site_capability_store, step_executor

_SSH_LINE = "ssh -i /home/umrs/.ssh/id_file svc-login@login1.cluster.example"
_WAIT_SEC = 60.0


class _Store:
    """A store that holds only the private round progress."""

    def __init__(self, progress: Any = None, error: Exception | None = None) -> None:
        self._progress = progress
        self._error = error

    def progress(self) -> Any:
        if self._error is not None:
            raise self._error
        return self._progress


@pytest.fixture
def boot(monkeypatch) -> SimpleNamespace:
    """The hook's surroundings: the store factory, the lane and the resume seam."""
    state = SimpleNamespace(store=_Store(), built=[], resumed=[], build_error=None)
    state.done = threading.Event()

    def build(name: str | None = None) -> str:
        state.built.append(name)
        if state.build_error is not None:
            raise state.build_error
        return "executor"

    def resume(executor: Any, store: Any) -> None:
        thread = threading.current_thread()
        state.resumed.append((executor, store, thread.daemon, thread.name))
        state.done.set()

    monkeypatch.setattr(site_capability_store, "_store_factory", lambda _venue: state.store)
    monkeypatch.setattr(site_capability_store, "_venue", lambda: "front-a")
    monkeypatch.setattr(step_executor, "build_step_executor", build)
    monkeypatch.setattr(server_umrs, "_resume_site_checkup_round", resume)
    return state


def test_a_running_round_is_resumed_once_in_a_daemon_thread(boot) -> None:
    boot.store = _Store({"round": "0123456789ab", "state": "running"})
    thread = server_umrs._resume_site_checkup()
    assert boot.done.wait(_WAIT_SEC)
    thread.join(_WAIT_SEC)
    assert boot.resumed == [("executor", boot.store, True, "umrs-site-checkup")]
    assert boot.built == ["slurm-remote"]
    assert thread is not threading.current_thread()


@pytest.mark.parametrize(
    "store",
    [
        None,
        _Store(None),
        _Store({"round": "0123456789ab", "state": "done"}),
        _Store({}),
        _Store("running"),
    ],
)
def test_nothing_is_resumed_without_a_running_round(boot, store) -> None:
    boot.store = store
    assert server_umrs._resume_site_checkup() is None
    assert (boot.built, boot.resumed) == ([], [])


def test_a_store_that_raises_is_logged_and_the_boot_goes_on(boot, caplog) -> None:
    boot.store = _Store(error=RuntimeError("relation site_capabilities does not exist"))
    with caplog.at_level(logging.WARNING, logger=server_umrs.logger.name):
        assert server_umrs._resume_site_checkup() is None
    assert (boot.built, boot.resumed) == ([], [])
    assert "site check-up round not resumed" in caplog.text


def test_a_store_that_does_not_build_is_logged_and_the_boot_goes_on(
    boot, monkeypatch, caplog
) -> None:
    def broken(_venue: str) -> Any:
        raise RuntimeError("the database did not answer")

    monkeypatch.setattr(site_capability_store, "_store_factory", broken)
    with caplog.at_level(logging.WARNING, logger=server_umrs.logger.name):
        assert server_umrs._resume_site_checkup() is None
    assert (boot.built, boot.resumed) == ([], [])
    assert "site check-up round not resumed" in caplog.text


def test_an_executor_that_does_not_build_is_logged_and_the_boot_goes_on(boot, caplog) -> None:
    boot.store = _Store({"round": "0123456789ab", "state": "running"})
    boot.build_error = RuntimeError(f"command failed: {_SSH_LINE}")
    with caplog.at_level(logging.WARNING, logger=server_umrs.logger.name):
        assert server_umrs._resume_site_checkup() is None
    assert (boot.built, boot.resumed) == (["slurm-remote"], [])
    assert "site check-up round not resumed" in caplog.text


def test_the_resume_seam_calls_the_round_module(monkeypatch) -> None:
    calls: list = []
    module = SimpleNamespace(resume_round=lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setitem(sys.modules, "umrs.server.site_checkup_round", module)
    server_umrs._resume_site_checkup_round("executor", "store")
    assert calls == [(("executor", "store"), {})]


def test_the_boot_resumes_the_round_after_the_step_lane_reaper() -> None:
    source = inspect.getsource(server_umrs.main)
    reaper = source.index("_start_step_lane_reaper(booted_at, durable_job_runtime)")
    assert source.count("_resume_site_checkup()") == 1
    assert source.index("_resume_site_checkup()") > reaper
