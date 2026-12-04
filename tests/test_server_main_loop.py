"""The provision finalize runs on the server's main loop (endpoint policy P1).

Before 2026-12-05 the trigger-time ensure ran each provision under
``asyncio.run`` in the run thread. ``EndpointProvisioningService.provision``
leaves a ``_finalize_provision`` task running after it answers, and
``asyncio.run`` cancels every task still pending when its coroutine returns,
so a run-started endpoint could stay PROVISIONING until walltime and its
serving clock never started.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest
from umrs.server import main_loop
from umrs.server import step_endpoint_ensure as ensure


@pytest.fixture
def server_loop():
    """A loop running in its own thread, registered like the sidecar's."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    main_loop.set_main_loop(loop)
    try:
        yield loop
    finally:
        main_loop.set_main_loop(None)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


@pytest.fixture
def no_main_loop():
    main_loop.set_main_loop(None)
    yield
    main_loop.set_main_loop(None)


class _Router:
    """Plans one target; the fake ``_ensure_target`` does the rest."""


def _fake_provision(monkeypatch, finalized: threading.Event, loops: list[Any]) -> None:
    """A provision that, like the service, answers and leaves a finalize task."""

    async def finalize() -> None:
        await asyncio.sleep(0)
        loops.append(asyncio.get_running_loop())
        finalized.set()

    async def fake_ensure_target(target, **_kwargs: Any) -> dict[str, Any]:
        asyncio.get_running_loop().create_task(finalize())
        return {"step": target.step, "via": "user", "outcome": "provisioned", "job_id": None}

    monkeypatch.setattr(ensure, "_ensure_target", fake_ensure_target)
    monkeypatch.setattr(
        ensure,
        "plan_ensure",
        lambda *_a, **_k: [ensure.EnsureTarget(steps=("seg",), model="hmae")],
    )


def _ensure() -> list[dict[str, Any]]:
    return ensure.ensure_step_endpoints(
        [{"name": "seg"}],
        router=_Router(),  # type: ignore[arg-type]
        project_id="p",
        user_id="alice",
        execution_id="wf-1",
    )


def test_finalize_runs_on_main_loop(monkeypatch, server_loop):
    finalized = threading.Event()
    loops: list[Any] = []
    _fake_provision(monkeypatch, finalized, loops)

    (row,) = _ensure()

    assert row["outcome"] == "provisioned"
    assert finalized.wait(timeout=5), "the finalize task was cancelled with the call"
    assert loops == [server_loop]


def test_without_a_main_loop_the_call_still_answers(monkeypatch, no_main_loop, caplog):
    finalized = threading.Event()
    _fake_provision(monkeypatch, finalized, [])

    (row,) = _ensure()

    assert row["outcome"] == "provisioned"
    assert "no main event loop registered" in caplog.text


def test_run_on_main_loop_returns_the_result(server_loop):
    async def answer() -> tuple[int, Any]:
        return 42, asyncio.get_running_loop()

    assert main_loop.run_on_main_loop(answer()) == (42, server_loop)


def test_run_on_main_loop_times_out_but_lets_the_call_finish(server_loop):
    """Before, a timeout cancelled the coroutine: inside a provision, after
    the scheduler accepted the job, that left a job no row tracks."""
    finished = threading.Event()
    cancelled = threading.Event()

    async def slow() -> None:
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        finished.set()

    with pytest.raises(TimeoutError):
        main_loop.run_on_main_loop(slow(), timeout_sec=0.05)
    assert finished.wait(timeout=5)
    assert not cancelled.is_set()


def test_run_on_main_loop_refuses_its_own_thread(server_loop):
    async def inner() -> None:
        return None

    async def outer() -> None:
        main_loop.run_on_main_loop(inner())

    with pytest.raises(RuntimeError, match="own thread"):
        asyncio.run_coroutine_threadsafe(outer(), server_loop).result(5)


def test_a_stopped_loop_is_not_used(no_main_loop):
    loop = asyncio.new_event_loop()
    main_loop.set_main_loop(loop)  # registered but never running
    try:
        assert main_loop.get_main_loop() is None
    finally:
        loop.close()


def test_sidecar_registers_main_loop(monkeypatch, no_main_loop):
    from fastapi.testclient import TestClient
    from umrs.server.http_sidecar import _create_app

    seen: list[tuple[Any, Any]] = []

    def start_janitor() -> None:
        seen.append((main_loop.get_main_loop(), asyncio.get_running_loop()))

    monkeypatch.setattr("umrs.orchestrator.janitor.start_janitor", start_janitor)
    monkeypatch.setattr("umrs.orchestrator.janitor.stop_janitor", lambda: None)
    # Hermetic: no durable runtime (it would dial a job-store database).
    monkeypatch.setattr("umrs.server.http_sidecar._start_durable_runtime", lambda: None)

    with TestClient(_create_app()):
        pass

    ((registered, running),) = seen
    assert registered is running
    assert main_loop.get_main_loop() is None  # cleared at shutdown
