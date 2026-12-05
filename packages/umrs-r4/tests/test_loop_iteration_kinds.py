"""R4 supplies the plan loop-iteration kind used by core resolution/rehosting."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.extensions import loader, reset_extension_context
from umrs.knowledge import loop_iteration_kinds
from umrs.knowledge.loop import ResearchLoop

from umrs_r4.knowledge import plan_iteration


@pytest.fixture(autouse=True)
def _fresh_r4(monkeypatch):
    monkeypatch.setenv(loader.ENV, "r4")
    reset_extension_context()
    yield
    reset_extension_context()


def _plan_loop(**meta: Any) -> ResearchLoop:
    loop = ResearchLoop(
        loop_id="loop-k",
        project_id="proj-x",
        research_goal="g",
        max_iterations=2,
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    loop.metadata.update(iteration_plan={"template": "research-round", "doc": {}}, **meta)
    return loop


def _plain_loop() -> ResearchLoop:
    loop = _plan_loop()
    loop.metadata.pop("iteration_plan")
    return loop


def test_r4_provides_the_plan_kind():
    kind = loop_iteration_kinds.kind_for_loop(_plan_loop())
    assert kind.name == "plan"
    assert kind.matches is plan_iteration.is_plan_loop
    assert loop_iteration_kinds.kind_for_loop(_plain_loop()) is None


def test_start_resolution():
    assert loop_iteration_kinds.kind_for_start(SimpleNamespace(iteration_plan="  ")) is None
    kind = loop_iteration_kinds.kind_for_start(SimpleNamespace(iteration_plan="research-round"))
    assert kind.name == "plan"


def test_a_thread_rehosted_plan_loop_resumes_on_the_plan_executor(monkeypatch):
    from umrs.api import loop as loop_api

    registered: list[Any] = []
    monkeypatch.setattr(
        "umrs.knowledge.engine_loop_runner.register",
        lambda _loop, **kw: registered.append(kw["engine_factory"]),
    )
    monkeypatch.setattr(loop_api._loop_store, "save", lambda _loop: None)
    monkeypatch.setattr(loop_api, "_get_engine", lambda: pytest.fail("not the phased engine"))
    loop_api._rehost_on_thread(_plan_loop(hosting="thread"))
    assert isinstance(registered[0](), plan_iteration.PlanIterationEngine)
