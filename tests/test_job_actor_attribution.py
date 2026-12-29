"""Signed script plans keep the caller's actor and session attribution."""

from __future__ import annotations

from copy import deepcopy

from test_job_plans import (
    SPEC,
    _commit,
    _h,
    _plan,
    _plan_answer,
    _refused,
)
from test_job_plans import (
    server as server,  # noqa: F401,PLC0414
)
from umrs import workflow_plans
from umrs.api import job_plans


def _resign(plan: dict) -> dict:
    plan["digest"] = workflow_plans.plan_digest(plan["signed"], job_plans.JOB_PLAN_KEY_LABEL)
    plan["plan_id"] = workflow_plans.plan_id_for(plan["digest"])
    return plan


def _check_changed_attribution(server, plan: dict, agent_headers: dict) -> None:
    changed_actor = deepcopy(plan)
    changed_actor["signed"]["origin_actor"] = "user"
    _refused(_commit(server, changed_actor, headers=agent_headers), 403, "jobs.plan_invalid")
    changed_session = {**_h(), "x-r4-actor": "agent", "x-r4-session-id": "sess-other"}
    _refused(_commit(server, plan, headers=changed_session), 403, "jobs.plan_mismatch")
    _refused(
        _commit(server, plan, headers={**_h(), "x-r4-actor": "agent"}),
        403,
        "jobs.plan_mismatch",
    )
    _refused(
        _commit(server, plan, headers={**_h(), "x-r4-session-id": "sess-agent"}),
        403,
        "jobs.plan_mismatch",
    )

    missing_session = deepcopy(plan)
    del missing_session["signed"]["origin_session_id"]
    _resign(missing_session)
    _refused(_commit(server, missing_session, headers=agent_headers), 403, "jobs.plan_mismatch")


def _check_durable_attribution(server, plan: dict, agent_headers: dict) -> None:
    made = server.client.post(
        "/umrs/jobs/commit",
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
    assert made.status_code == 200, made.text
    job = server.store.get_job(made.json()["job_id"])
    assert job.spec["origin_actor"] == "agent"
    assert job.spec["origin"] == {"session_id": "sess-agent"}


def _check_human_plan(server, agent_headers: dict) -> dict:
    body_spec = {
        **SPEC,
        "origin_actor": "agent",
        "origin": {"session_id": "body-session"},
    }
    forged = _plan_answer(server, body_spec, headers=agent_headers)
    assert forged.status_code == 422, forged.text

    human = _plan(server)
    assert human["signed"]["origin_actor"] == "user"
    assert human["signed"]["origin_session_id"] is None
    assert human["signed"]["spec"] == SPEC
    _refused(_commit(server, human, headers=agent_headers), 403, "jobs.plan_mismatch")

    promoted = deepcopy(human)
    promoted["signed"]["origin_actor"] = "agent"
    _refused(
        _commit(server, promoted, headers={**_h(), "x-r4-actor": "agent"}),
        403,
        "jobs.plan_invalid",
    )
    return human


def _check_legacy_human_plan(server, human: dict) -> None:
    legacy = deepcopy(human)
    del legacy["signed"]["origin_actor"]
    del legacy["signed"]["origin_session_id"]
    _resign(legacy)
    _refused(
        _commit(server, legacy, headers={**_h(), "x-r4-actor": "agent"}),
        403,
        "jobs.plan_mismatch",
    )
    made = _commit(server, legacy)
    assert made.status_code == 200, made.text
    job = server.store.get_job(made.json()["job_id"])
    assert "origin_actor" not in job.spec
    assert "origin" not in job.spec


def test_job_plan_signature_binds_actor_and_session(server):
    agent_headers = {**_h(), "x-r4-actor": "agent", "x-r4-session-id": "sess-agent"}
    plan = _plan(server, headers=agent_headers)
    assert plan["signed"]["origin_actor"] == "agent"
    assert plan["signed"]["origin_session_id"] == "sess-agent"
    _check_changed_attribution(server, plan, agent_headers)
    _check_durable_attribution(server, plan, agent_headers)
    human = _check_human_plan(server, agent_headers)
    _check_legacy_human_plan(server, human)
