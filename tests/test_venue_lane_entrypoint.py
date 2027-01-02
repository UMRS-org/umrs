"""The production venue lane owns one runtime and no venue discovery."""

from __future__ import annotations

import threading

import pytest
from umrs.server import durable_job_runtime as runtime_module


class _Runtime:
    def __init__(self, events: list[str], stop: threading.Event) -> None:
        self.events = events
        self.stop = stop
        self.shutdown_calls = 0

    def start(self) -> None:
        self.events.append("start")
        self.stop.set()

    def shutdown(self) -> None:
        self.events.append("shutdown")
        self.shutdown_calls += 1


class _StopEvent:
    def __init__(self) -> None:
        self.wait_calls = 0

    def wait(self) -> bool:
        self.wait_calls += 1
        return True


def test_lane_entrypoint_runs_one_runtime_until_stopped(monkeypatch) -> None:
    monkeypatch.setenv("UMRS_VENUE", "site-a")
    monkeypatch.setenv("UMRS_SITE_CONFIG", "site-a.yaml")
    monkeypatch.delenv("UMRS_VENUES_FILE", raising=False)
    stop = threading.Event()
    events: list[str] = []
    runtime = _Runtime(events, stop)
    factory_calls: list[list[str]] = []

    def runtime_factory(*, venue_names: list[str]) -> _Runtime:
        factory_calls.append(venue_names)
        events.append("construct")
        return runtime

    original_wait = stop.wait

    def record_wait(timeout: float | None = None) -> bool:
        events.append("wait")
        return original_wait(timeout)

    monkeypatch.setattr(stop, "wait", record_wait)
    monkeypatch.setattr(
        runtime_module,
        "venue_map",
        lambda *_args: pytest.fail("a lane must not enumerate sibling venues"),
    )

    runtime_module.run_venue_lane_from_env(
        runtime_factory=runtime_factory, stop_event=stop
    )

    assert factory_calls == [["site-a"]]
    assert events == ["construct", "start", "wait", "shutdown"]
    assert runtime.shutdown_calls == 1


def test_lane_entrypoint_shuts_down_when_start_fails(monkeypatch) -> None:
    monkeypatch.setenv("UMRS_VENUE", "site-a")
    stop = _StopEvent()
    events: list[str] = []
    runtime = _Runtime(events, threading.Event())

    def fail_start() -> None:
        events.append("start")
        raise RuntimeError("start failed")

    runtime.start = fail_start

    with pytest.raises(RuntimeError, match="start failed"):
        runtime_module.run_venue_lane_from_env(
            runtime_factory=lambda **_kwargs: runtime, stop_event=stop
        )

    assert events == ["start", "shutdown"]
    assert runtime.shutdown_calls == 1
    assert stop.wait_calls == 0


def test_lane_entrypoint_uses_the_existing_runtime_factory(monkeypatch) -> None:
    monkeypatch.setenv("UMRS_VENUE", "site-a")
    stop = _StopEvent()
    runtime = _Runtime([], threading.Event())
    calls: list[list[str]] = []

    def start_from_env(*, venue_names: list[str]) -> _Runtime:
        calls.append(venue_names)
        return runtime

    monkeypatch.setattr(
        runtime_module, "start_durable_job_runtime_from_env", start_from_env
    )
    runtime_module.run_venue_lane_from_env(stop_event=stop)

    assert calls == [["site-a"]]
    assert runtime.shutdown_calls == 1
    assert stop.wait_calls == 1
