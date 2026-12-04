"""Per-step endpoint policy at trigger time (2026-12-05).

The trigger answer lists the endpoints the run starts (``endpoint_plan``:
key, window, keep, start mode per consumer) and checks the trigger's
``endpoint_overrides`` before anything is accepted: an explicit window above
the site's ceiling is a typed 422, an agent session may not set them (403),
a malformed value is a 400. An author's ``serve`` above the ceiling is
clamped with a note instead. The plan quote lists the same endpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_workflow_plans import SECRET, _h, _step_env_clean, _Store
from umrs.orchestrator.site_config import SiteConfig

WORKFLOW = {
    "name": "segment",
    "version": "1.0",
    "steps": [
        {"name": "prep", "entrypoint": "m:Prep"},
        {"name": "approve", "entrypoint": "m:Gate", "gate": True},
        {
            "name": "seg",
            "entrypoint": "m:Seg",
            "requires": ["vision"],
            "model_type": "vision",
            "endpoint": {"serve": "2h"},
        },
        {"name": "describe", "entrypoint": "m:Desc", "model": "qwen-vl"},
    ],
}


def _register(tmp_path: Path) -> None:
    from umrs.server.workflow_registry_handler import register_workflow

    workflow_dir = tmp_path / "segment"
    workflow_dir.mkdir(exist_ok=True)
    (workflow_dir / "workflow.json").write_text(json.dumps(WORKFLOW))
    register_workflow(
        workflow_name="segment",
        version="1.0",
        user_id="alice",
        source_path=str(workflow_dir),
        workflow_json=WORKFLOW,
        scope="user",
    )


@pytest.fixture
def site(monkeypatch):
    holder = {"site": SiteConfig(name="trigger-test")}
    holder["site"].scheduler.time_limit = "1-00:00:00"
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.get_site_config", lambda *_a, **_k: holder["site"]
    )
    return holder["site"].scheduler


@pytest.fixture
def wf(monkeypatch, tmp_path, site):
    from umrs.api.workflows import router
    from umrs.server.workflow_execution_registry import reset_execution_registry_for_tests

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    _step_env_clean(monkeypatch)
    reset_execution_registry_for_tests()
    store = _Store()
    with (
        patch(
            "umrs.server.workflow_registry_handler._catalog_path",
            return_value=str(tmp_path / "workflow_catalog.json"),
        ),
        patch("umrs.api.workflows.get_optional_job_store", return_value=store),
    ):
        _register(tmp_path)
        app = FastAPI()
        app.include_router(router)
        yield TestClient(app), store


def _trigger(client: TestClient, params: dict[str, Any] | None = None, **headers: str):
    return client.post(
        "/umrs/workflows/segment/trigger",
        json={"parameters": params or {}},
        headers=_h(**headers),
    )


def _row(body: dict[str, Any], step: str) -> dict[str, Any]:
    (row,) = [r for r in body["endpoint_plan"] if step in r["steps"]]
    return row


def test_echo_lists_endpoint_plan(wf):
    client, _store = wf
    r = _trigger(client)
    assert r.status_code == 200, r.text
    body = r.json()
    seg = _row(body, "seg")
    assert (seg["model"], seg["model_type"], seg["requires"]) == (None, "vision", ["vision"])
    # serve 2h; keep defaults to run; start defaults to after_gate (a gate
    # sits upstream on the linear chain).
    assert (seg["serve_sec"], seg["keep"], seg["start"], seg["note"]) == (
        7200,
        "run",
        "after_gate",
        "",
    )
    describe = _row(body, "describe")
    assert (describe["model"], describe["serve_sec"]) == ("qwen-vl", 4 * 3600)
    assert "endpoint_overrides_applied" not in body


def test_policy_above_ceiling_clamped_with_note(wf, site):
    site.serve_max_sec = 3600
    client, _store = wf
    seg = _row(_trigger(client).json(), "seg")
    assert (seg["serve_sec"], seg["note"]) == (3600, "serve clamped to 3600s (site ceiling)")


def test_serve_for_above_ceiling_refused_at_trigger(wf, site):
    site.serve_max_sec = 3600
    client, store = wf
    r = _trigger(client, {"endpoint_overrides": {"serve_sec": 7200}})
    assert r.status_code == 422, r.text
    assert r.headers["x-platform-error-code"] == "workflows.serve_for_above_ceiling"
    assert "3600" in r.json()["detail"]
    assert store.jobs == {}


def test_run_endpoint_max_sec_lowers_the_ceiling(wf, site):
    site.run_endpoint_max_sec = 1800
    client, _store = wf
    r = _trigger(client, {"endpoint_overrides": {"serve_sec": 3600}})
    assert r.status_code == 422, r.text


def test_overrides_are_applied_and_carried_on_the_run(wf):
    client, store = wf
    overrides = {"serve_sec": 1800, "keep": "window"}
    r = _trigger(client, {"endpoint_overrides": overrides})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["endpoint_overrides_applied"] is True
    assert {(row["serve_sec"], row["keep"]) for row in body["endpoint_plan"]} == {(1800, "window")}
    (job,) = store.jobs.values()
    assert job.spec["params"]["endpoint_overrides"] == overrides


def test_agent_session_overrides_refused_403(wf):
    client, store = wf
    r = _trigger(client, {"endpoint_overrides": {"serve_sec": 1800}}, **{"x-r4-session-id": "s-1"})
    assert r.status_code == 403, r.text
    assert r.headers["x-platform-error-code"] == "workflows.endpoint_overrides_need_provision"
    assert store.jobs == {}
    # Without overrides the agent's trigger is unchanged.
    assert _trigger(client, **{"x-r4-session-id": "s-1"}).status_code == 200


@pytest.mark.parametrize(
    "overrides",
    [
        "2h",
        {"serve_sec": "2h"},
        {"serve_sec": True},
        {"serve_sec": 0},
        {"keep": "run"},
        {"serve": 60},
    ],
)
def test_malformed_overrides_refused_400(wf, overrides):
    client, store = wf
    r = _trigger(client, {"endpoint_overrides": overrides})
    assert r.status_code == 400, r.text
    assert "endpoint_overrides" in r.json()["detail"]
    assert store.jobs == {}


def test_ensure_off_echoes_no_plan_and_checks_no_ceiling(wf, site, monkeypatch):
    """Before, the echo listed endpoints (and refused an override above the
    ceiling, 422) for a run whose ensure was off: it starts none."""
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_ENSURE", "false")
    site.serve_max_sec = 3600
    client, _store = wf
    r = _trigger(client, {"endpoint_overrides": {"serve_sec": 7200}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "endpoint_plan" not in body and "endpoint_overrides_applied" not in body


def test_ensure_off_still_refuses_malformed_and_agent_overrides(wf, monkeypatch):
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_ENSURE", "false")
    client, _store = wf
    assert _trigger(client, {"endpoint_overrides": "2h"}).status_code == 400
    agent = _trigger(client, {"endpoint_overrides": {"serve_sec": 60}}, **{"x-r4-session-id": "s"})
    assert agent.status_code == 403


class _Admission:
    def __init__(self, intent: dict[str, str] | None) -> None:
        self._intent = intent

    def intent_spec(self) -> dict[str, str] | None:
        return self._intent


def _echo(admission: Any, project: str | None = "proj-a", workflow: Any = None, **overrides):
    from types import SimpleNamespace

    from umrs.server.workflow_registry_handler import _endpoint_echo

    target = SimpleNamespace(workflow_json=workflow or WORKFLOW)
    payload = {"params": {"endpoint_overrides": overrides} if overrides else {}}
    refused = None if admission is not None else '{"status": "error"}'
    return _endpoint_echo(target, payload, (admission, refused), "alice", project)


def test_intent_run_with_overrides_echoes_nothing(site):
    """Before, an intent (or grant) run, which starts no endpoint, got an
    ``endpoint_plan``, ``endpoint_overrides_applied`` and a ceiling 422."""
    site.serve_max_sec = 3600
    intent = _Admission({"id": "i1", "b64": "x", "signature": "y"})
    assert _echo(intent, serve_sec=7200) == ({}, None)


def test_unverified_project_echoes_nothing(site):
    assert _echo(_Admission(None), project=None, serve_sec=1800) == ({}, None)


def test_refused_admission_echoes_nothing_and_keeps_its_refusal(site):
    site.serve_max_sec = 600
    assert _echo(None, serve_sec=1800) == ({}, '{"status": "error"}')


def test_eligible_run_echoes_and_checks_the_ceiling(site):
    echo, refusal = _echo(_Admission(None), serve_sec=1800)
    assert (refusal, echo["endpoint_overrides_applied"]) == (None, True)
    site.serve_max_sec = 600
    _echo_body, refusal = _echo(_Admission(None), serve_sec=1800)
    assert json.loads(refusal)["code"] == "workflows.serve_for_above_ceiling"


def test_no_routed_step_no_ceiling_check(site):
    """An override on a workflow that routes no step changes nothing."""
    site.serve_max_sec = 600
    plain = {"steps": [{"name": "prep", "entrypoint": "m:Prep"}]}
    assert _echo(_Admission(None), workflow=plain, serve_sec=1800) == ({}, None)


def test_plan_lists_the_endpoints(wf):
    client, _store = wf
    r = client.post("/umrs/workflows/segment/plan", json={"parameters": {}}, headers=_h())
    assert r.status_code == 200, r.text
    endpoints = r.json()["endpoints"]
    assert sorted(tuple(row["steps"]) for row in endpoints) == [("describe",), ("seg",)]


def test_step_meta_carries_policy():
    """Slice 5a: the describe says what kind each step is (``step_type``)
    next to its routing fields and its ``endpoint`` block; a plain step
    keeps its old shape."""
    from umrs.server.workflow_registry_handler import catalog_steps

    steps = {
        s["name"]: s
        for s in catalog_steps(
            {
                "steps": [
                    {"name": "plain", "entrypoint": "m:P"},
                    {"name": "g", "gate": True},
                    {"name": "mg", "manual_gate": True},
                    {
                        "name": "seg",
                        "entrypoint": "m:S",
                        "requires": ["vision"],
                        "endpoint": {"start": "after_gate", "keep": "window"},
                    },
                ]
            }
        )
    }
    assert "step_type" not in steps["plain"]
    assert {n: steps[n]["step_type"] for n in ("g", "mg", "seg")} == {
        "g": "gate",
        "mg": "manual_gate",
        "seg": "model",
    }
    assert steps["seg"]["endpoint"] == {"start": "after_gate", "keep": "window"}


def test_describe_steps_carry_the_serving_fields():
    """``workflow show`` draws a serving step: the model it routes to, its
    endpoint block, and the gate (either spelling). A plain step keeps its
    old shape."""
    from umrs.server.workflow_registry_handler import catalog_steps

    steps = {
        s["name"]: s
        for s in catalog_steps(
            {
                "steps": [
                    *WORKFLOW["steps"],
                    {"name": "ok", "entrypoint": "m:G", "manual_gate": True},
                ]
            }
        )
    }
    assert steps["prep"] == {
        "name": "prep",
        "entrypoint": "m:Prep",
        "depends_on": [],
        "description": "",
    }
    assert steps["approve"]["gate"] is True and steps["ok"]["gate"] is True
    assert (steps["seg"]["endpoint"], steps["seg"]["model_type"], steps["seg"]["requires"]) == (
        {"serve": "2h"},
        "vision",
        ["vision"],
    )
    assert steps["describe"]["model"] == "qwen-vl"


def test_endpoint_listing_resolves_start_per_consumer(site):
    """start defaults from the graph (maintainer, 2026-12-05): after_gate
    downstream of a gate, else at_trigger; an explicit start wins."""
    from umrs.server.run_endpoint_listing import endpoint_listing

    steps = [
        {"name": "a", "entrypoint": "m:A", "model": "m1"},
        {"name": "g", "entrypoint": "m:G", "manual_gate": True, "depends_on": ["a"]},
        {"name": "b", "entrypoint": "m:B", "model": "m1", "depends_on": ["g"]},
        {
            "name": "c",
            "entrypoint": "m:C",
            "model": "m1",
            "depends_on": ["g"],
            "endpoint": {"start": "at_trigger", "serve": "3h"},
        },
        {"name": "pinned", "entrypoint": "m:P", "model": "m1", "config": {"api_base": "http://x"}},
    ]
    (row,) = endpoint_listing(steps)
    assert row["starts"] == {"a": "at_trigger", "b": "after_gate", "c": "at_trigger"}
    assert (row["steps"], row["serve_sec"], row["start"]) == (
        ["a", "b", "c"],
        3 * 3600,
        "at_trigger",
    )
