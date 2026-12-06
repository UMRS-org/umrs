"""The loop start route's plan-iteration validation with R4 installed."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.extensions import loader, reset_extension_context


@pytest.fixture
def _api(monkeypatch):
    from umrs.api import loop as loop_api
    from umrs.api.loop import clear_loop_store, router
    from umrs.knowledge.loop import AutonomousResearchLoop

    monkeypatch.setenv(loader.ENV, "r4")
    reset_extension_context()
    clear_loop_store()
    previous = loop_api._loop_engine
    loop_api._loop_engine = AutonomousResearchLoop(simulated=True)
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app), loop_api
    loop_api._loop_engine = previous
    clear_loop_store()
    reset_extension_context()


def test_the_start_route_refuses_a_plan_iteration_before_creating_anything(_api):
    client, loop_api = _api
    resp = client.post(
        "/umrs/loops",
        json={
            "project_id": "proj-plan",
            "research_goal": "a plan per iteration",
            "iteration_plan": "research-round",
        },
    )
    assert resp.status_code == 422, resp.text
    body = resp.text
    assert "plan_iteration_needs_server_venue" in body
    assert "ADR-092 slice 8" in body
    assert loop_api._loop_store.list_all() == []
