"""Agent plans need a person's approval of their exact signed scope (ADR-126 D-06)."""

from __future__ import annotations

import json

import pytest
from test_job_plans import _h as job_headers
from test_job_plans import _plan as job_plan
from test_job_plans import server as job_server  # noqa: F401
from test_workflow_plans import SECRET as WORKFLOW_SECRET
from test_workflow_plans import _h as workflow_headers
from test_workflow_plans import _level, wf  # noqa: F401
from test_workflow_plans import _plan as workflow_plan
from umrs import workflow_plans
from umrs.api.job_plans import JOB_PLAN_KEY_LABEL

AGENT_HEADERS = {"x-r4-actor": "agent", "x-r4-session-id": "sess-approval"}


def _approval(plan: dict, **changes) -> dict:
    approval = {
        "digest": plan["digest"],
        "expires_at": plan["signed"]["expires_at"],
        "scope": plan["signed"].get("scope"),
    }
    approval.update(changes)
    return approval


def _body(plan: dict, *, approval=None, auto: bool = False) -> dict:
    body = {"signed": plan["signed"], "digest": plan["digest"], "auto": auto}
    if approval is not None:
        body["approval"] = approval
    return body


def _commit(client, route: str, plan: dict, *, headers: dict, approval=None, auto=False):
    return client.post(
        route,
        json=_body(plan, approval=approval, auto=auto),
        headers=headers,
    )


def _refused(response, family: str, code: str) -> None:
    if code == "validation_error":
        assert response.status_code == 422, response.text
        return
    expected_status = 409 if code == "plan_expired" else 403
    assert response.status_code == expected_status, response.text
    assert response.headers["x-platform-error-code"] == f"{family}.{code}"


def _workflow_case(wf, *, scoped: bool = False):  # noqa: F811
    client, store, _ = wf
    scope_headers = _level("workflow:relax") if scoped else {}
    plan = workflow_plan(client, **AGENT_HEADERS, **scope_headers)
    route = "/umrs/workflows/relax/commit"
    return client, store, plan, route, scope_headers


def _job_case(job_server):  # noqa: F811
    plan = job_plan(job_server, headers={**job_headers(), **AGENT_HEADERS})
    return job_server.client, job_server.store, plan, "/umrs/jobs/commit", {}


def _case(request, route_kind: str, scoped: bool = False):
    if route_kind == "workflow":
        return _workflow_case(request.getfixturevalue("wf"), scoped=scoped)
    return _job_case(request.getfixturevalue("job_server"))


def _jobs(store) -> dict:
    return store.jobs if hasattr(store, "jobs") else store._jobs


def _approval_headers(route_kind: str, scope_headers: dict, change: str) -> dict:
    headers = job_headers() if route_kind == "job" else workflow_headers(**scope_headers)
    if change in ("missing", "agent"):
        headers = {**headers, **AGENT_HEADERS}
    return headers


def _mutate_approval(plan: dict, route_kind: str, change: str) -> tuple[dict | None, bool]:
    approval = _approval(plan)
    auto = False
    if change == "missing":
        approval = None
    elif change == "agent":
        pass
    elif change == "auto":
        auto = True
    elif change == "expired":
        plan["signed"]["expires_at"] = "2000-01-01T00:00:00Z"
        plan["digest"] = workflow_plans.plan_digest(
            plan["signed"],
            None if route_kind == "workflow" else JOB_PLAN_KEY_LABEL,
        )
        approval = _approval(plan)
    elif change == "digest":
        approval["digest"] = "0" * 64
    elif change == "scope":
        approval["scope"] = {"path": "another/scope"}
    elif change == "forged":
        # Body identity is not approval evidence; the verified human is used.
        pass
    else:
        raise AssertionError(change)
    return approval, auto


def _approval_body(plan: dict, approval: dict | None, auto: bool, change: str) -> dict:
    body = {"signed": plan["signed"], "digest": plan["digest"], "auto": auto}
    if approval is not None:
        body["approval"] = approval
    if change == "forged":
        body["approved_by"] = "body-forged-approver"
        body["approver"] = "body-forged-approver"
    return body


def _assert_approval_rejected(request, route_kind: str, change: str, code: str) -> None:
    client, store, plan, route, scope_headers = _case(request, route_kind)
    headers = _approval_headers(route_kind, scope_headers, change)
    approval, auto = _mutate_approval(plan, route_kind, change)
    body = _approval_body(plan, approval, auto, change)
    response = client.post(route, json=body, headers=headers)
    _refused(response, "workflows" if route_kind == "workflow" else "jobs", code)
    assert _jobs(store) == {}


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("missing", "plan_required"),
        ("agent", "forbidden"),
        ("auto", "auto_commit_refused"),
        ("expired", "plan_expired"),
        ("digest", "plan_mismatch"),
        ("scope", "plan_mismatch"),
        ("forged", "validation_error"),
    ],
)
def test_agent_plan_requires_digest_bound_human_approval(
    request, route_kind: str, change: str, code: str
):
    """Every refusal happens before a durable job exists, on both commit routes."""
    _assert_approval_rejected(request, route_kind, change, code)


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_human_approval_records_verified_approver_and_signed_origin(request, route_kind: str):
    client, store, plan, route, scope_headers = _case(request, route_kind)
    headers = job_headers() if route_kind == "job" else workflow_headers(**scope_headers)
    response = _commit(
        client, route, plan, headers=headers, approval=_approval(plan)
    )
    assert response.status_code == 200, response.text
    job = next(iter(_jobs(store).values()))
    assert job.spec["approved_by"] == "alice"
    assert job.spec["origin_actor"] == "agent"
    assert job.spec["origin"] == {"session_id": "sess-approval"}
    assert job.user_id == "alice"


def test_scoped_workflow_approval_is_bound_to_the_signed_scope(wf):  # noqa: F811
    client, store, plan, route, scope_headers = _workflow_case(wf, scoped=True)
    assert plan["signed"]["scope"]["path"] == "s-1/loop-7"
    response = _commit(
        client,
        route,
        plan,
        headers=workflow_headers(),
        approval=_approval(plan),
    )
    assert response.status_code == 200, response.text
    job = next(iter(store.jobs.values()))
    assert job.spec["approved_by"] == "alice"
    assert job.spec["scope"] == plan["signed"]["scope"]


def test_human_plan_does_not_need_or_gain_an_approval(wf):  # noqa: F811
    client, store, _ = wf
    plan = workflow_plan(client)
    response = client.post(
        "/umrs/workflows/relax/commit",
        json=_body(plan, approval=_approval(plan, digest="0" * 64)),
        headers=workflow_headers(),
    )
    assert response.status_code == 200, response.text
    job = next(iter(store.jobs.values()))
    assert "approved_by" not in job.spec


def test_scoped_workflow_approval_rejects_another_work_level(wf):  # noqa: F811
    client, store, plan, route, scope_headers = _workflow_case(wf, scoped=True)
    approval = _approval(plan)
    approval["scope"] = {**approval["scope"], "path": "s-1/other"}
    response = _commit(
        client,
        route,
        plan,
        headers=workflow_headers(),
        approval=approval,
    )
    _refused(response, "workflows", "plan_mismatch")
    assert store.jobs == {}


def test_scoped_caller_cannot_approve_an_agent_plan(wf):  # noqa: F811
    client, store, plan, route, scope_headers = _workflow_case(wf, scoped=True)
    response = _commit(
        client,
        route,
        plan,
        headers=workflow_headers(**scope_headers),
        approval=_approval(plan),
    )
    _refused(response, "workflows", "forbidden")
    assert store.jobs == {}


def test_revoked_scope_cannot_be_committed_by_human_approval(wf, monkeypatch):  # noqa: F811
    import umrs.scopes.store as scope_store
    from umrs.scopes.store import MemoryRevocationStore

    client, store, plan, route, _ = _workflow_case(wf, scoped=True)
    revocations = MemoryRevocationStore()
    monkeypatch.setattr(scope_store, "store_for", lambda _app: revocations)
    revocations.revoke("alice", "proj-a", "s-1")
    response = _commit(
        client,
        route,
        plan,
        headers=workflow_headers(),
        approval=_approval(plan),
    )
    assert response.status_code == 403, response.text
    assert response.headers["x-platform-error-code"] == "workflows.plan_stale"
    assert store.jobs == {}


def test_agent_plan_replay_still_requires_approval(job_server):  # noqa: F811
    client, store, plan, route, _ = _job_case(job_server)
    response = _commit(client, route, plan, headers=job_headers(), approval=_approval(plan))
    assert response.status_code == 200, response.text
    replay = _commit(
        client, route, plan, headers={**job_headers(), **AGENT_HEADERS}
    )
    _refused(replay, "jobs", "plan_required")
    assert len(_jobs(store)) == 1


def test_agent_cannot_use_approval_to_commit_a_human_workflow_plan(wf):  # noqa: F811
    client, store, _ = wf
    plan = workflow_plan(client)
    response = _commit(
        client,
        "/umrs/workflows/relax/commit",
        plan,
        headers={**workflow_headers(), **AGENT_HEADERS},
        approval=_approval(plan),
    )
    _refused(response, "workflows", "plan_mismatch")
    assert store.jobs == {}


def test_workflow_plan_expires_with_its_scope_token(wf, monkeypatch):  # noqa: F811
    from umrs.scopes.tokens import issue

    client, store, _ = wf
    token, claims = issue(
        user="alice",
        project="proj-a",
        path="s-short",
        grants=("workflow:relax",),
        secret=WORKFLOW_SECRET,
        ttl=60,
    )
    plan = workflow_plan(client, **AGENT_HEADERS, **{"x-r4-scope": token})
    assert plan["signed"]["expires_at"] == workflow_plans.expires_at_iso(claims.exp, ttl=0)

    monkeypatch.setattr(workflow_plans.time, "time", lambda: claims.exp + 1)
    response = _commit(
        client,
        "/umrs/workflows/relax/commit",
        plan,
        headers=workflow_headers(),
        approval=_approval(plan),
    )
    _refused(response, "workflows", "plan_expired")
    assert store.jobs == {}


def test_untrusted_workflow_payload_cannot_forge_approved_by(wf):  # noqa: F811
    from umrs.server.job_tracking_handler import DurableJobCommandBackend
    from umrs.server.workflow_registry_handler import _handle_run_workflow

    _client, store, _ = wf
    payload = json.dumps(
        {
            "workflow_name": "relax",
            "params": {"project_id": "proj-a"},
            "_identity_verified": True,
            "_approved_by": "body-forged",
        }
    )
    answer = json.loads(
        _handle_run_workflow("alice", payload, DurableJobCommandBackend(store))
    )
    assert answer["status"] == "ok", answer
    job = next(iter(store.jobs.values()))
    assert "approved_by" not in job.spec
