"""Workflow plans bind the verified actor and companion session (ADR-126 D-06)."""

from __future__ import annotations

from copy import deepcopy

import pytest
from test_workflow_plans import CODE, _commit, _h, _plan, wf  # noqa: F401
from umrs.workflow_plans import plan_digest, verify_plan

AGENT = {"x-r4-actor": "agent"}
SESSION = {"x-r4-session-id": "sess-attribution"}


def test_plan_signature_binds_actor_and_session(wf):  # noqa: F811
    client, store, _ = wf
    plan = _plan(client, **AGENT, **SESSION)

    assert plan["signed"]["origin_actor"] == "agent"
    assert plan["signed"]["origin_session_id"] == "sess-attribution"
    assert verify_plan(plan["signed"], plan["digest"])

    for field, value in (("origin_actor", "user"), ("origin_session_id", "other")):
        tampered = deepcopy(plan)
        tampered["signed"][field] = value
        assert not verify_plan(tampered["signed"], tampered["digest"])
        refused = _commit(client, tampered, **AGENT, **SESSION)
        assert (refused.status_code, refused.headers[CODE]) == (
            403,
            "workflows.plan_invalid",
        )
    assert store.jobs == {}


@pytest.mark.parametrize(
    ("headers", "actor", "session"),
    [({}, "user", None), (SESSION, "user", "sess-attribution"), (AGENT, "agent", None)],
)
def test_plan_and_commit_use_the_verified_attribution(
    wf, headers, actor, session  # noqa: F811
):
    client, store, _ = wf
    plan = _plan(client, **headers)
    assert plan["signed"]["origin_actor"] == actor
    assert plan["signed"]["origin_session_id"] == session

    if actor == "agent":
        committed = client.post(
            "/umrs/workflows/relax/commit",
            json={
                "signed": plan["signed"],
                "digest": plan["digest"],
                "approval": {
                    "digest": plan["digest"],
                    "expires_at": plan["signed"]["expires_at"],
                    "scope": plan["signed"].get("scope"),
                },
            },
            headers=_h(),
        )
    else:
        committed = _commit(client, plan, **headers)
    assert committed.status_code == 200, committed.text
    (job,) = store.jobs.values()
    assert job.spec.get("origin_actor") == ("agent" if actor == "agent" else None)
    assert job.spec.get("origin", {}).get("session_id") == session


@pytest.mark.parametrize(
    ("plan_headers", "commit_headers"),
    [
        ({}, AGENT),
        (AGENT, {}),
        (SESSION, {}),
        ({}, SESSION),
        (SESSION, {"x-r4-session-id": "other-session"}),
    ],
)
def test_commit_refuses_changed_request_attribution(
    wf, plan_headers, commit_headers  # noqa: F811
):
    client, store, _ = wf
    plan = _plan(client, **plan_headers)
    refused = _commit(client, plan, **commit_headers)
    assert (refused.status_code, refused.headers[CODE]) == (
        403,
        "workflows.plan_mismatch",
    )
    assert store.jobs == {}


def test_body_attribution_cannot_override_verified_headers(wf):  # noqa: F811
    client, store, _ = wf
    plan = _plan(client)
    body = {
        "signed": plan["signed"],
        "digest": plan["digest"],
        "origin_actor": "agent",
        "origin_session_id": "body-session",
        "actor": "agent",
        "session_id": "body-session",
    }
    committed = client.post("/umrs/workflows/relax/commit", json=body, headers=_h())
    assert committed.status_code == 200, committed.text
    (job,) = store.jobs.values()
    assert "origin_actor" not in job.spec
    assert "origin" not in job.spec


def test_legacy_human_plan_without_attribution_remains_committable(wf):  # noqa: F811
    client, store, _ = wf
    plan = _plan(client)
    for field in ("origin_actor", "origin_session_id"):
        del plan["signed"][field]
    plan["digest"] = plan_digest(plan["signed"])

    committed = _commit(client, plan)
    assert committed.status_code == 200, committed.text
    (job,) = store.jobs.values()
    assert "origin_actor" not in job.spec
    assert "origin" not in job.spec


@pytest.mark.parametrize("headers", [AGENT, SESSION, {**AGENT, **SESSION}])
def test_legacy_plan_cannot_acquire_agent_or_session_attribution(
    wf, headers  # noqa: F811
):
    client, store, _ = wf
    plan = _plan(client)
    for field in ("origin_actor", "origin_session_id"):
        del plan["signed"][field]
    plan["digest"] = plan_digest(plan["signed"])

    refused = _commit(client, plan, **headers)
    assert (refused.status_code, refused.headers[CODE]) == (
        403,
        "workflows.plan_mismatch",
    )
    assert store.jobs == {}


@pytest.mark.parametrize("field", ["origin_actor", "origin_session_id"])
def test_partial_attribution_is_not_a_legacy_plan(wf, field):  # noqa: F811
    client, store, _ = wf
    plan = _plan(client)
    del plan["signed"][field]
    plan["digest"] = plan_digest(plan["signed"])

    refused = _commit(client, plan)
    assert (refused.status_code, refused.headers[CODE]) == (
        403,
        "workflows.plan_mismatch",
    )
    assert store.jobs == {}


def test_plan_body_attribution_cannot_override_verified_headers(wf):  # noqa: F811
    client, store, _ = wf
    body = {
        "parameters": {"steps": 3},
        "origin_actor": "agent",
        "origin_session_id": "body-session",
    }
    planned = client.post("/umrs/workflows/relax/plan", json=body, headers=_h())
    assert planned.status_code == 200, planned.text
    plan = planned.json()
    assert plan["signed"]["origin_actor"] == "user"
    assert plan["signed"]["origin_session_id"] is None

    committed = client.post(
        "/umrs/workflows/relax/commit",
        json={**body, "signed": plan["signed"], "digest": plan["digest"]},
        headers=_h(),
    )
    assert committed.status_code == 200, committed.text
    (job,) = store.jobs.values()
    assert "origin_actor" not in job.spec
    assert "origin" not in job.spec
