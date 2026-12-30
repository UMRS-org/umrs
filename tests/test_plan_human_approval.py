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
    elif change == "auto_with_approval":
        # ``auto`` says no person approved: it is not combined with an approval.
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
        ("auto_with_approval", "auto_commit_refused"),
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


# ── an agent's own auto commit: the project's threshold decides (ADR-139 D-4) ──

ROUTES = {"workflow": "/umrs/workflows/relax/commit", "job": "/umrs/jobs/commit"}
#: The signed max_gpu_hours of the plan each route's fixture makes.
PLAN_HOURS = {"workflow": 0.5, "job": 4.0}


def _agent_plan(request, route_kind: str, policy: tuple | None):
    """An agent's plan in a project whose policy row is *policy*; the client,
    the store and the caller's headers without the agent mark."""
    if route_kind == "workflow":
        client, store, _ = request.getfixturevalue("wf")
        store.db_pool.policies["proj-a"] = policy
        return client, store, workflow_plan(client, **AGENT_HEADERS), workflow_headers()
    server = request.getfixturevalue("job_server")
    server.store.db_pool.policies["proj-a"] = policy
    plan = job_plan(server, headers={**job_headers(), **AGENT_HEADERS})
    return server.client, server.store, plan, job_headers()


def _within(route_kind: str) -> tuple:
    return (PLAN_HOURS[route_kind], False)


def _code(response) -> tuple:
    return response.status_code, response.headers.get("x-platform-error-code")


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_an_agent_auto_commit_within_the_threshold_starts_its_plan(request, route_kind: str):
    client, store, plan, person = _agent_plan(request, route_kind, _within(route_kind))
    headers = {**person, **AGENT_HEADERS}
    response = _commit(client, ROUTES[route_kind], plan, headers=headers, auto=True)
    assert (plan["auto_commit_allowed"], response.status_code) == (True, 200), response.text
    (job,) = _jobs(store).values()
    recorded = (job.spec["origin_actor"], job.spec["origin"], job.spec.get("approved_by"))
    assert recorded == ("agent", {"session_id": "sess-approval"}, None)


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
@pytest.mark.parametrize("policy", ["no row", "no threshold", "over"])
def test_an_agent_auto_commit_is_refused_without_a_threshold_or_above_it(
    request, route_kind: str, policy: str
):
    """The plan answer and the commit agree: neither offers what the other refuses."""
    below = (PLAN_HOURS[route_kind] - 0.1, False)
    row = {"no row": None, "no threshold": (None, False), "over": below}[policy]
    client, store, plan, person = _agent_plan(request, route_kind, row)
    headers = {**person, **AGENT_HEADERS}
    response = _commit(client, ROUTES[route_kind], plan, headers=headers, auto=True)
    assert plan["auto_commit_allowed"] is False
    _refused(response, f"{route_kind}s", "auto_commit_refused")
    assert _jobs(store) == {}


def test_an_agent_auto_commit_of_an_unbounded_script_is_refused(job_server):  # noqa: F811
    """A threshold cannot admit hours the sbatch arguments do not bound."""
    client, store, plan, person = _unbounded_agent_plan(job_server)
    headers = {**person, **AGENT_HEADERS}
    response = _commit(client, ROUTES["job"], plan, headers=headers, auto=True)
    assert (plan["estimate_complete"], plan["auto_commit_allowed"]) == (False, False)
    _refused(response, "jobs", "auto_commit_refused")
    assert _jobs(store) == {}


def _unbounded_agent_plan(server):
    server.store.db_pool.policies["proj-a"] = (1000.0, False)
    headers = {**job_headers(), **AGENT_HEADERS}
    plan = job_plan(server, {"script_path": "/work/run.sh"}, headers=headers)
    return server.client, server.store, plan, job_headers()


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
@pytest.mark.parametrize(
    "other",
    [
        {"x-r4-actor": "agent", "x-r4-session-id": "sess-another"},
        {"x-r4-actor": "agent"},
        {"x-r4-session-id": "sess-approval"},
        {},
    ],
    ids=["another session", "no session", "a person in the session", "a person"],
)
def test_only_the_asking_agent_and_session_auto_commit_its_plan(
    request, route_kind: str, other: dict
):
    client, store, plan, person = _agent_plan(request, route_kind, _within(route_kind))
    headers = {**person, **other}
    response = _commit(client, ROUTES[route_kind], plan, headers=headers, auto=True)
    _refused(response, f"{route_kind}s", "plan_mismatch")
    assert _jobs(store) == {}


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_a_threshold_does_not_replace_the_approval_of_a_commit_that_is_not_auto(
    request, route_kind: str
):
    client, store, plan, person = _agent_plan(request, route_kind, _within(route_kind))
    headers = {**person, **AGENT_HEADERS}
    response = _commit(client, ROUTES[route_kind], plan, headers=headers)
    _refused(response, f"{route_kind}s", "plan_required")
    assert _jobs(store) == {}


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
@pytest.mark.parametrize("sender", ["person", "agent"])
def test_an_auto_commit_does_not_carry_an_approval(request, route_kind: str, sender: str):
    """Otherwise an approval object would switch off the asker and session
    comparison of an auto commit that no person decided."""
    client, store, plan, person = _agent_plan(request, route_kind, _within(route_kind))
    headers = person if sender == "person" else {**person, "x-r4-actor": "agent"}
    response = _commit(
        client, ROUTES[route_kind], plan, headers=headers, approval=_approval(plan), auto=True
    )
    _refused(response, f"{route_kind}s", "auto_commit_refused")
    assert _jobs(store) == {}


@pytest.mark.parametrize("route_kind", ["workflow", "job"])
def test_a_person_still_approves_an_agent_plan_in_a_project_with_a_threshold(
    request, route_kind: str
):
    client, store, plan, person = _agent_plan(request, route_kind, _within(route_kind))
    response = _commit(
        client, ROUTES[route_kind], plan, headers=person, approval=_approval(plan)
    )
    assert response.status_code == 200, response.text
    (job,) = _jobs(store).values()
    assert (job.spec["approved_by"], job.spec["origin_actor"]) == ("alice", "agent")


def test_a_scoped_agent_auto_commits_its_plan_in_its_own_level_only(wf):  # noqa: F811
    """A work level's token marks the request as an agent's; it is no approval,
    and the plan's signed scope still has to be the committing level's."""
    client, store, _ = wf
    store.db_pool.policies["proj-a"] = _within("workflow")
    level = _level("workflow:relax")
    plan = workflow_plan(client, **AGENT_HEADERS, **level)
    route = ROUTES["workflow"]
    other = {**AGENT_HEADERS, **_level("workflow:relax", root="s-2")}
    refused = _commit(client, route, plan, headers=workflow_headers(**other), auto=True)
    _refused(refused, "workflows", "plan_mismatch")
    assert store.jobs == {}
    own = workflow_headers(**AGENT_HEADERS, **level)
    assert _commit(client, route, plan, headers=own, auto=True).status_code == 200
    (job,) = store.jobs.values()
    assert (job.spec["scope"], job.spec.get("approved_by")) == (plan["signed"]["scope"], None)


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
