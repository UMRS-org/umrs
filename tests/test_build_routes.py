"""The three build routes (ADR-141 slice 4, gate v6): plan, proposal, commit.

The app is the gated trigger tests' app (alice enrolled at ``site-x`` under
her own account, her gate a scripted double) on a site that offers builds.
The build job is another lane's: its one seam (``workflow_builds._enqueue``)
is replaced, so nothing here runs a build.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from build_route_fixtures import BUILD, MODULE, PARTITION, RECORD_DIGEST, entry, install, record
from test_gated_trigger import SIGNATURE
from test_gated_trigger import gated as _trigger_app  # noqa: F401 — fixture
from test_workflow_plans import CODE, _h, wf  # noqa: F401 — fixture
from umrs.api import workflow_builds
from umrs.hpc_accounts.store import InMemorySiteAccountStore
from umrs.server import build_proposal as bp
from umrs.shared import hpc_user_work_access as access

from umrs_protocol import hpc_gate

URL = "/umrs/workflows/relax/build/"
REQUEST = {"build": BUILD, "resources": {"partition": PARTITION, "cpus": 4, "time": 600}}
INVALID = "hpcaccess.intent_invalid"


@pytest.fixture
def site(request, monkeypatch):
    """``(client, store, records, enqueued, gate_dir)`` on a site that
    offers builds; ``records`` is the capability store's content."""
    client, store, _tmp, gate_dir = request.getfixturevalue("_trigger_app")
    records = {"site-x": record()}
    install(monkeypatch, gate_dir, records)
    enqueued: list[dict[str, Any]] = []

    def enqueue(spec: dict[str, Any]) -> str:
        enqueued.append(spec)
        return f"job-{len(enqueued)}"

    monkeypatch.setattr(workflow_builds, "_enqueue", enqueue)
    # The site of these tests can survey its compute nodes unless a test says not.
    monkeypatch.setattr(workflow_builds.bp, "site_surveys_compute", lambda _site: True)
    return client, store, records, enqueued, gate_dir


def _post(client: Any, route: str, body: dict[str, Any], **headers: str) -> Any:
    return client.post(URL + route, json=body, headers=_h(**headers))


def _plan(client: Any, **over: Any) -> dict[str, Any]:
    response = _post(client, "plan", {**REQUEST, **over})
    assert response.status_code == 200, response.text
    return response.json()


def _envelope(plan: dict[str, Any]) -> dict[str, Any]:
    return {"signed": plan["signed"], "digest": plan["digest"]}


def _proposal(client: Any, plan: dict[str, Any]) -> dict[str, Any]:
    response = _post(client, "proposal", _envelope(plan))
    assert response.status_code == 200, response.text
    return response.json()


def _commit(client: Any, plan: dict[str, Any], build_b64: str, **extra: Any) -> Any:
    body = {**_envelope(plan), "build": build_b64, "signature": SIGNATURE, **extra}
    return _post(client, "commit", body)


def _refused(response: Any, reason: str) -> None:
    assert (response.status_code, response.headers[CODE]) == (422, INVALID), response.text
    assert response.json()["detail"] == f"{reason}: {bp.REFUSALS[reason]}"


def _reencoded(answer: dict[str, Any], **change: Any) -> str:
    body = {**json.loads(base64.b64decode(answer["build_b64"])), **change}
    return base64.b64encode(hpc_gate.canonical_bytes(body)).decode()


# ── plan ─────────────────────────────────────────────────────────────────────


def test_a_plan_signs_the_typed_build_and_writes_nothing(site):
    client, store, _records, enqueued, _gate = site
    plan = _plan(client)
    signed = plan["signed"]
    assert set(signed) == {*bp.PLAN_FIELDS, "expires_at"}
    who = (
        signed["user_id"],
        signed["project_id"],
        signed["site"],
        signed["login"],
        signed["account"],
    )
    assert who == ("alice", "proj-a", "site-x", "alice_hpc", "grp-a")
    assert (signed["build"]["modules"], signed["record_digest"]) == ([MODULE], RECORD_DIGEST)
    assert signed["resources"] == {"partition": PARTITION, "cpus": 4, "mem": "", "time": 600}
    assert bp.verify_build_plan(signed, plan["digest"])
    assert (store.jobs, enqueued) == ({}, [])


@pytest.mark.parametrize(
    ("compute", "reason"),
    [
        ({}, "isolation_not_measured"),  # no record entry
        ({PARTITION: entry(errors=["isolation"])}, "isolation_not_measured"),
        (
            {PARTITION: entry(isolation={"bwrap": False, "unshare": False})},
            "isolation_not_measured",
        ),
        ({PARTITION: entry(isolation={"bwrap": False, "unshare": True})}, "isolation_not_measured"),
        ({PARTITION: entry(state="not_measured")}, "isolation_not_measured"),
    ],
)
def test_no_plan_without_a_measured_declared_isolation(site, compute, reason):
    client, _store, records, _enqueued, _gate = site
    records["site-x"] = record(compute=compute)
    _refused(_post(client, "plan", REQUEST), reason)


def test_an_own_account_only_site_plans_on_the_declaration_but_not_a_measured_no(site, monkeypatch):
    """ADR-141, addition of 2026-12-31: no compute survey can run there."""
    client, _store, records, _enqueued, _gate = site
    monkeypatch.setattr(workflow_builds.bp, "site_surveys_compute", lambda _site: False)
    records["site-x"] = record(compute={})
    assert _post(client, "plan", REQUEST).status_code == 200
    no = entry(isolation={"bwrap": False, "unshare": False})
    records["site-x"] = record(compute={PARTITION: no})
    _refused(_post(client, "plan", REQUEST), "isolation_not_measured")


def test_no_plan_for_a_module_or_compiler_the_record_does_not_list(site):
    client, _store, records, _enqueued, _gate = site
    absent = {**REQUEST, "build": {**BUILD, "modules": ["zz-private/9"]}}
    response = _post(client, "plan", absent)
    _refused(response, "module_not_listed")
    assert "zz-private" not in response.text
    _refused(
        _post(
            client,
            "plan",
            {**REQUEST, "build": {**BUILD, "modules": [], "compilers": {"c": "icx"}}},
        ),
        "compiler_not_listed",
    )
    cut = record()
    cut["login"]["modules"] = {"system": "lmod", "names": ["other/3"], "dropped": 12}
    records["site-x"] = cut
    _refused(_post(client, "plan", REQUEST), "module_not_listed")


def test_no_plan_where_the_site_offers_no_build_there(site):
    client, _store, records, _enqueued, _gate = site
    elsewhere = {**REQUEST, "resources": {"partition": "gpu"}}
    _refused(_post(client, "plan", elsewhere), "build_not_offered")
    too_many = {**REQUEST, "resources": {"partition": PARTITION, "cpus": 64}}
    _refused(_post(client, "plan", too_many), "resource_not_allowed")
    profile = access.current_site().scheduler.hpc_access.user_account.profile
    profile["build"]["enabled"] = False
    _refused(_post(client, "plan", REQUEST), "build_not_offered")
    del records["site-x"]


def test_no_plan_for_a_request_the_gate_would_refuse_or_a_grant(site):
    client, _store, _records, _enqueued, _gate = site
    reserved = {**BUILD, "defines": [{"name": "MAKEFLAGS", "value": "x"}]}
    _refused(_post(client, "plan", {**REQUEST, "build": reserved}), "bad_build")
    _refused(_post(client, "plan", {**REQUEST, "grant_id": "a" * 32}), "grant_not_allowed")
    unknown_key = _post(client, "plan", {**REQUEST, "auto": True})
    assert unknown_key.status_code == 422 and CODE not in unknown_key.headers


def test_a_service_lane_site_gets_no_plan(site, monkeypatch):
    """Without an own-account identity (here: an admin with no enrolment,
    who resolves to the platform login) a build is not planned."""
    client, store, _records, enqueued, _gate = site
    monkeypatch.setattr(access, "user_is_admin", lambda _u: True)
    monkeypatch.setattr(access, "_store_factory", lambda v: InMemorySiteAccountStore(v))
    _refused(_post(client, "plan", REQUEST), "not_user_account")
    assert (store.jobs, enqueued) == ({}, [])


def test_the_routes_need_the_verified_identity_and_the_callers_project(site):
    client, _store, _records, _enqueued, _gate = site
    forged = {**_h(), "X-Verified-HMAC": "0" * 64}
    unsigned = client.post(URL + "plan", json=REQUEST, headers=forged)
    other = _post(client, "plan", {**REQUEST, "project_id": "proj-z"})
    unlinked = _post(client, "plan", REQUEST, project="proj-b")
    assert (unsigned.status_code, other.status_code) == (401, 403)
    assert unlinked.headers[CODE] == "hpcaccess.project_not_allowed"


# ── proposal ─────────────────────────────────────────────────────────────────


def test_the_proposal_is_a_valid_build_message_for_the_plan(site):
    client, store, _records, enqueued, _gate = site
    plan = _plan(client)
    answer = _proposal(client, plan)
    assert set(answer) == {
        "build_b64", "build_id", "site_profile_sha256", "summary", "registered_by", "registered_at",
    }  # fmt: skip
    payload = base64.b64decode(answer["build_b64"])
    body = hpc_gate.validate_build(hpc_gate.parse_strict(payload))
    assert answer["build_id"] == hpc_gate.intent_id(payload)
    assert (body["plan_digest"], body["record_digest"]) == (plan["digest"], RECORD_DIGEST)
    assert (body["build"], body["resources"]) == (
        plan["signed"]["build"],
        plan["signed"]["resources"],
    )
    assert (answer["registered_by"], bool(answer["registered_at"])) == ("alice", True)
    assert [f["path"] for f in body["src_manifest"]["files"]] == ["m.py"]
    assert (store.jobs, enqueued) == ({}, [])


def test_the_proposal_needs_a_current_gate_and_names_only_the_refusal(site):
    client, _store, _records, _enqueued, gate_dir = site
    plan = _plan(client)
    (gate_dir / "plan.json").write_text(json.dumps({"hello": {"gate_sha256": "0" * 64}}))
    stale = _post(client, "proposal", _envelope(plan))
    assert (stale.status_code, stale.headers[CODE]) == (409, "hpcaccess.gate_version")
    (gate_dir / "plan.json").write_text(
        json.dumps({"refuse": {"hello": ["not_enrolled", "/home/alice_hpc/.umrs missing"]}})
    )
    refused = _post(client, "proposal", _envelope(plan))
    assert (refused.status_code, refused.headers[CODE]) == (403, "hpcaccess.not_enrolled")
    assert "/home" not in refused.text and "alice_hpc" not in refused.text


def test_a_plan_is_verified_and_resolved_again(site):
    client, _store, records, _enqueued, _gate = site
    plan = _plan(client)
    tampered = {**_envelope(plan), "signed": {**plan["signed"], "account": "grp-z"}}
    workflow_plan = client.post(
        "/umrs/workflows/relax/plan", json={"parameters": {"steps": 3}}, headers=_h()
    ).json()
    codes = [
        _post(client, "proposal", tampered).headers[CODE],
        _post(client, "proposal", _envelope(workflow_plan)).headers[CODE],
        _post(client, "proposal", _envelope(plan), user="bob").headers[CODE],
    ]
    records["site-x"] = record(digest="sha256:" + "f" * 64)
    stale = _post(client, "proposal", _envelope(plan))
    codes.append(stale.headers[CODE])
    assert codes == [
        "workflows.plan_invalid", "workflows.plan_invalid", "workflows.not_found", "workflows.plan_stale",
    ]  # fmt: skip
    assert "record_digest" in stale.text
    records["site-x"] = record(compute={})
    _refused(_post(client, "proposal", _envelope(plan)), "isolation_not_measured")


# ── commit ───────────────────────────────────────────────────────────────────


def test_a_commit_hands_the_signed_message_to_the_build_job(site):
    client, _store, _records, enqueued, _gate = site
    plan = _plan(client)
    answer = _proposal(client, plan)
    response = _commit(client, plan, answer["build_b64"])
    assert response.status_code == 200, response.text
    body = json.loads(base64.b64decode(answer["build_b64"]))
    assert response.json() == {
        "status": "ok",
        "job_id": "job-1",
        "plan_id": plan["plan_id"],
        "build_id": answer["build_id"],
        "run_id": body["run_id"],
        "existing_build": False,
    }
    assert enqueued == [
        {
            "build_b64": answer["build_b64"],
            "signature": SIGNATURE,
            "plan_id": plan["plan_id"],
            "project": "proj-a",
            "principal": "alice",
        }
    ]


def test_a_commit_refuses_auto_a_grant_and_an_agent(site):
    client, _store, _records, enqueued, _gate = site
    plan = _plan(client)
    build = _proposal(client, plan)["build_b64"]
    _refused(_commit(client, plan, build, auto=True), "auto_not_allowed")
    _refused(_commit(client, plan, build, grant_id="a" * 32), "grant_not_allowed")
    body = {**_envelope(plan), "build": build, "signature": SIGNATURE}
    agent = _post(client, "commit", body, **{"x-umrs-actor": "agent"})
    assert (agent.status_code, agent.headers[CODE]) == (403, "workflows.forbidden")
    assert enqueued == []


def test_a_commit_refuses_a_message_that_is_not_this_plans_build(site):
    client, _store, _records, enqueued, _gate = site
    plan = _plan(client)
    answer = _proposal(client, plan)
    other_plan = _commit(client, plan, _reencoded(answer, plan_digest="b" * 64))
    more = {"partition": PARTITION, "cpus": 16, "mem": "", "time": 600}
    other_ask = _commit(client, plan, _reencoded(answer, resources=more))
    other_id = _commit(client, plan, _reencoded(answer, run_id="wf-0123456789ab"))
    codes = [r.headers[CODE] for r in (other_plan, other_ask, other_id)]
    assert codes == ["workflows.plan_mismatch"] * 3
    assert ("another plan" in other_plan.text, "resources" in other_ask.text) == (True, True)
    intent = client.post(
        "/umrs/workflows/relax/intent-proposal", json={"params": {"steps": 3}}, headers=_h()
    ).json()["intent_b64"]
    _refused(_commit(client, plan, intent), "bad_build")  # an intent is not a build
    bad_signature = {**_envelope(plan), "build": answer["build_b64"], "signature": "sig"}
    _refused(_post(client, "commit", bad_signature), "bad_envelope")
    assert enqueued == []


def test_a_commit_resolves_the_build_again(site):
    client, _store, records, enqueued, _gate = site
    plan = _plan(client)
    build = _proposal(client, plan)["build_b64"]
    records["site-x"] = record(compute={PARTITION: entry(errors=["isolation"])})
    _refused(_commit(client, plan, build), "isolation_not_measured")
    records["site-x"] = record(digest="sha256:" + "f" * 64)
    stale = _commit(client, plan, build)
    assert (stale.status_code, stale.headers[CODE]) == (409, "workflows.plan_stale")
    assert enqueued == []


def test_a_second_commit_answers_the_job_already_started(site):
    from types import SimpleNamespace

    client, store, _records, enqueued, _gate = site
    plan = _plan(client)
    build = _proposal(client, plan)["build_b64"]
    first = _commit(client, plan, build).json()
    held = {("proj-a", plan["plan_id"]): SimpleNamespace(job_id=first["job_id"], user_id="alice")}
    store.get_job_by_idempotency_key = lambda project, key: held.get((project, key))
    second = _commit(client, plan, build).json()
    assert (second["job_id"], second["existing_build"], len(enqueued)) == ("job-1", True, 1)
    held[("proj-a", plan["plan_id"])] = SimpleNamespace(job_id="job-9", user_id="bob")
    foreign = _commit(client, plan, build)
    assert foreign.headers[CODE] == "workflows.plan_mismatch" and "job-9" not in foreign.text


def test_the_build_job_module_is_imported_only_at_commit():
    """The seam imports lane S2's module lazily: this module loads without
    it, and one function is the only caller."""
    import inspect

    source = inspect.getsource(workflow_builds)
    assert source.count("native_build import enqueue_build") == 1
    assert "enqueue_build" in inspect.getsource(workflow_builds._enqueue)
