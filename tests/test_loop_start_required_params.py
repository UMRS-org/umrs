"""Loop starts refuse workflow inputs their experiments cannot supply."""

from __future__ import annotations

import json

import pytest


@pytest.fixture
def loop_client(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from umrs.api import loop as loop_api
    from umrs.knowledge.loop import AutonomousResearchLoop
    from umrs.knowledge.loop_store import LoopStore
    from umrs.knowledge.planner import ResearchExperiment, ResearchPlan

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    store = LoopStore.memory()
    monkeypatch.setattr(loop_api, "_loop_store", store)
    engine = AutonomousResearchLoop(simulated=False)
    plan = ResearchPlan(
        project_id="project-a",
        experiments=[
            ResearchExperiment(
                experiment_id="experiment-1",
                hypothesis_id="hypothesis-1",
            )
        ],
    )
    monkeypatch.setattr(engine._planner, "generate_plan", lambda **_kwargs: plan)
    monkeypatch.setattr(loop_api, "_loop_engine", engine)

    app = FastAPI()
    app.include_router(loop_api.router)
    submitted = []

    async def submit(loop):
        submitted.append(loop.loop_id)
        return "job-1"

    app.state.loop_job_submitter = submit
    return TestClient(app), store, plan, submitted


@pytest.fixture
def register_workflow(tmp_path, monkeypatch):
    from umrs.server import workflow_registry_handler as registry

    monkeypatch.setattr(registry, "_catalog_path", lambda: str(tmp_path / "catalog.json"))

    def register(schema, name="needs-inputs"):
        source = tmp_path / name
        source.mkdir()
        manifest = {
            "name": name,
            "version": "1.0.0",
            "source": {"type": "local_path", "path": "."},
            "parameter_schema": schema,
            "steps": [],
        }
        (source / "workflow.json").write_text(json.dumps(manifest), encoding="utf-8")
        registry.register_workflow(
            workflow_name=name,
            version="1.0.0",
            user_id="alice",
            source_path=str(source),
            workflow_json=manifest,
            scope="user",
        )

    return register


def _start(client, **extra):
    body = {
        "project_id": "project-a",
        "research_goal": "test required workflow inputs",
        "workflow_name": "needs-inputs",
    }
    body.update(extra)
    headers = {"X-User-ID": "alice", "X-Verified-Project-ID": "project-a"}
    return client.post("/umrs/loops", json=body, headers=headers)


def _named_experiment(experiment_id, workflow_name, parameters=None):
    from umrs.knowledge.planner import ResearchExperiment

    return ResearchExperiment(
        experiment_id=experiment_id,
        hypothesis_id=f"hypothesis-{experiment_id}",
        parameters=parameters or {},
        metadata={"workflow_name": workflow_name},
    )


def test_start_loop_refuses_unfilled_required_params(loop_client, register_workflow):
    client, store, _plan, submitted = loop_client
    register_workflow(
        {
            "type": "object",
            "properties": {"bucket": {"type": "string"}, "input_key": {"type": "string"}},
            "required": ["bucket", "input_key"],
        }
    )

    response = _start(client)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "needs-inputs" in detail
    assert "bucket" in detail
    assert "input_key" in detail
    assert store.list_all() == []
    assert submitted == []


def test_start_loop_allows_required_params_with_defaults(loop_client, register_workflow):
    client, store, _plan, _submitted = loop_client
    register_workflow(
        {
            "type": "object",
            "properties": {"bucket": {"type": "string", "default": "default-bucket"}},
            "required": ["bucket"],
        }
    )

    response = _start(client)

    assert response.status_code == 201
    assert len(store.list_all()) == 1


def test_start_loop_allows_params_the_loop_supplies(loop_client, register_workflow):
    client, store, plan, _submitted = loop_client
    from umrs.knowledge.planner import ResearchHypothesis

    plan.hypotheses = [ResearchHypothesis(hypothesis_id="hypothesis-1")]
    plan.experiments[0].hypothesis_id = ""
    plan.experiments[0].parameters = {"sample_size": 100}
    register_workflow(
        {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "iteration": {"type": "integer"},
                "hypothesis_id": {"type": "string"},
                "experiment_id": {"type": "string"},
                "sample_size": {"type": "integer"},
            },
            "required": [
                "project_id",
                "iteration",
                "hypothesis_id",
                "experiment_id",
                "sample_size",
            ],
        }
    )

    response = _start(client)

    assert response.status_code == 201
    assert len(store.list_all()) == 1


def test_start_loop_keeps_unreachable_catalog_behavior(
    loop_client, register_workflow, monkeypatch
):
    client, store, _plan, _submitted = loop_client
    from umrs.api import loop as loop_api

    register_workflow(
        {
            "type": "object",
            "properties": {"bucket": {"type": "string"}},
            "required": ["bucket"],
        }
    )

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(loop_api, "_registered_workflow_names", unavailable)

    response = _start(client)

    assert response.status_code == 201
    assert len(store.list_all()) == 1


def test_start_loop_validates_each_experiment_workflow(loop_client, register_workflow):
    client, store, plan, _submitted = loop_client
    register_workflow(
        {
            "type": "object",
            "properties": {"first_token": {"type": "string"}},
            "required": ["first_token"],
        },
        name="first-workflow",
    )
    register_workflow(
        {
            "type": "object",
            "properties": {"second_token": {"type": "string"}},
            "required": ["second_token"],
        },
        name="second-workflow",
    )
    plan.experiments = [
        _named_experiment("first", "first-workflow", {"first_token": "one"}),
        _named_experiment("second", "second-workflow", {"second_token": "two"}),
    ]

    response = _start(client)

    assert response.status_code == 201, response.text
    assert len(store.list_all()) == 1


def test_start_loop_refuses_missing_params_in_later_workflow(loop_client, register_workflow):
    client, store, plan, submitted = loop_client
    register_workflow({"type": "object", "properties": {}}, name="first-workflow")
    register_workflow(
        {
            "type": "object",
            "properties": {"second_token": {"type": "string"}},
            "required": ["second_token"],
        },
        name="second-workflow",
    )
    plan.experiments = [
        _named_experiment("first", "first-workflow"),
        _named_experiment("second", "second-workflow"),
    ]

    response = _start(client)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "second-workflow" in detail
    assert "second_token" in detail
    assert store.list_all() == []
    assert submitted == []
