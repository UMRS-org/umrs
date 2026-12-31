"""The plan and commit routes of a toolchain sweep (ADR-141 D-6, slice 5).

The app and site are the build route tests' (``test_build_routes.site``):
alice enrolled at ``site-x`` under her own account, the build job's one seam
replaced, so nothing here runs a build. The sweep store is the in-memory one.
The read routes are ``test_build_sweep_table.py``.
"""

from __future__ import annotations

import time
from typing import Any

import pytest
from build_route_fixtures import BUILD, MODULE, PARTITION, record
from build_sweep_fixtures import (
    LABELS,
    OTHER_MODULE,
    REQUEST,
    VARIANTS,
    commit_body,
    plan,
    post,
    proposal,
    signed_member,
    sweep,  # noqa: F401 — fixture
)
from test_build_routes import _plan as _build_plan
from test_build_routes import (
    _reencoded,
    site,  # noqa: F401 — fixture
)
from test_gated_trigger import SIGNATURE
from test_gated_trigger import gated as _trigger_app  # noqa: F401 — fixture
from test_workflow_plans import CODE, _level, wf  # noqa: F401 — fixture
from umrs.api import workflow_builds
from umrs.server import build_proposal as bp
from umrs.server import build_sweep as bs
from umrs.workflow_plans import expires_at_iso, plan_id_for

INVALID = "hpcaccess.intent_invalid"
MISMATCH = "workflows.plan_mismatch"


def _code(response: Any) -> tuple[int, str]:
    return response.status_code, response.headers.get(CODE, "")


def _nothing_started(s: Any) -> tuple[list[Any], dict[str, Any]]:
    return s.enqueued, s.records


# ── plan ─────────────────────────────────────────────────────────────────────


def _each(rows: list[dict[str, Any]], *keys: str) -> list[tuple[Any, ...]]:
    """The values of *keys* in every row."""
    return [tuple(row[key] for key in keys) for row in rows]


def _key_sets(rows: list[dict[str, Any]]) -> list[set[str]]:
    return [set(row) for row in rows]


def test_a_sweep_plan_signs_every_variant_as_a_build_plan_and_writes_nothing(sweep):  # noqa: F811
    planned = plan(sweep.client)
    members = planned["members"]
    verified = [bp.verify_build_plan(member["signed"], member["digest"]) for member in members]
    plan_ids = [(plan_id_for(digest),) for (digest,) in _each(members, "digest")]
    expiries = set(_each([member["signed"] for member in members], "expires_at"))
    assert (verified, _each(members, "plan_id"), expiries) == (
        [True] * 3,
        plan_ids,
        {(planned["expires_at"],)},
    )
    keys = {"label", "plan_id", "digest", "signed", "record_measured_at"}
    assert _key_sets(members) == [keys] * 3
    assert _nothing_started(sweep) == ([], {})


def test_a_sweep_plan_member_states_when_the_record_was_measured(sweep):  # noqa: F811
    """Unsigned, like the build plan's own: the card shows it as the site's word."""
    members = plan(sweep.client)["members"]
    assert _each(members, "record_measured_at") == [("2026-12-30T00:00:00Z",)] * 3


def test_a_sweep_plan_signs_the_set_of_its_members_under_a_derived_id(sweep):  # noqa: F811
    planned = plan(sweep.client)
    digests = [member["digest"] for member in planned["members"]]
    assert set(planned) == {
        "status", "sweep_id", "expires_at", "workflow_name", "version", "bound", "members",
        "sweep_signed", "sweep_digest",
    }  # fmt: skip
    named = (planned["status"], planned["sweep_id"], planned["workflow_name"], planned["version"])
    assert named == ("ok", bs.sweep_id_for(digests), "relax", "1.0")
    assert bs.verify_sweep(planned["sweep_signed"], planned["sweep_digest"])
    assert planned["sweep_signed"]["members"] == [
        {"label": label, "digest": digest} for label, digest in zip(LABELS, digests, strict=True)
    ]


def test_a_variant_replaces_whole_keys_of_the_base_build_and_shares_the_rest(sweep):  # noqa: F811
    builds = [member["signed"]["build"] for member in plan(sweep.client)["members"]]
    assert [build["flags"]["c"] for build in builds] == [["-O2"], ["-O3"], ["-O2"]]
    assert [build["modules"] for build in builds] == [[MODULE], [MODULE], [MODULE, OTHER_MODULE]]
    shared = [(b["system"], b["targets"], b["compilers"]["c"]) for b in builds]
    assert shared == [("make", ["all"], "gcc")] * 3


def test_the_bound_is_one_for_the_whole_set(sweep):  # noqa: F811
    planned = plan(sweep.client)
    bound = {"builds": 3, "cpus": 4, "seconds_each": 600, "cpu_seconds_total": 7200}
    assert (planned["bound"], planned["sweep_signed"]["bound"]) == (bound, bound)
    resources = {member["signed"]["resources"]["cpus"] for member in planned["members"]}
    assert resources == {4}
    two = plan(sweep.client, variants=VARIANTS[:2], resources={"partition": PARTITION})
    asked = two["members"][0]["signed"]["resources"]
    assert two["bound"] == {
        "builds": 2,
        "cpus": asked["cpus"],
        "seconds_each": asked["time"],
        "cpu_seconds_total": 2 * asked["cpus"] * asked["time"],
    }


def test_the_build_proposal_works_on_a_member_unchanged(sweep):  # noqa: F811
    member = plan(sweep.client)["members"][1]
    answer = proposal(sweep.client, member)
    assert answer["summary"]["workflow"] == "relax"
    assert _nothing_started(sweep) == ([], {})


def test_a_refused_variant_refuses_the_whole_sweep_and_names_only_its_index(sweep):  # noqa: F811
    variants = [
        VARIANTS[0],
        VARIANTS[1],
        {"label": "private-toolset", "modules": ["zz-private/9"]},
    ]
    response = post(sweep.client, "sweep/plan", {**REQUEST, "variants": variants})
    reason = "module_not_listed"
    assert _code(response) == (422, INVALID)
    assert response.json()["detail"] == f"{reason}: {bp.REFUSALS[reason]} (variant 2)"
    assert [word for word in ("zz-private", "private-toolset") if word in response.text] == []
    assert _nothing_started(sweep) == ([], {})


@pytest.mark.parametrize(
    ("variant", "reason"),
    [
        ({"compilers": {"c": "icx"}, "modules": []}, "compiler_not_listed"),
        ({"defines": [{"name": "MAKEFLAGS", "value": "x"}]}, "bad_build"),
        ({"flags": {"c": ["; rm"]}}, "bad_build"),
    ],
    ids=["compiler", "reserved-define", "flag-form"],
)
def test_every_variant_passes_the_build_plans_own_checks(sweep, variant, reason):  # noqa: F811
    variants = [{"label": "bad", **variant}, VARIANTS[0]]
    response = post(sweep.client, "sweep/plan", {**REQUEST, "variants": variants})
    assert _code(response) == (422, INVALID)
    assert response.json()["detail"] == f"{reason}: {bp.REFUSALS[reason]} (variant 0)"


def test_a_refusal_of_the_base_is_the_first_variants(sweep):  # noqa: F811
    client, _store, records, _enqueued, _gate = sweep.site
    records["site-x"] = record(compute={})
    response = post(sweep.client, "sweep/plan", REQUEST)
    reason = "isolation_not_measured"
    assert response.json()["detail"] == f"{reason}: {bp.REFUSALS[reason]} (variant 0)"
    elsewhere = {**REQUEST, "resources": {"partition": "gpu"}}
    assert "build_not_offered" in post(client, "sweep/plan", elsewhere).json()["detail"]
    granted = post(client, "sweep/plan", {**REQUEST, "grant_id": "a" * 32})
    assert granted.json()["detail"].startswith("grant_not_allowed: ")


def test_two_variants_that_resolve_to_one_build_are_refused(sweep):  # noqa: F811
    same = [
        VARIANTS[0],
        VARIANTS[1],
        {"label": "plain-again", "flags": BUILD["flags"], "defines": []},
    ]
    response = post(sweep.client, "sweep/plan", {**REQUEST, "variants": same})
    assert _code(response) == (422, INVALID)
    assert response.json()["detail"] == (
        f"bad_build: {bs.SWEEP_REFUSALS['duplicate_build']} (variant 2)"
    )
    assert "plain" not in response.text


def test_a_label_twice_or_outside_the_pattern_is_refused_by_index(sweep):  # noqa: F811
    twice = [VARIANTS[0], {**VARIANTS[1], "label": "plain"}]
    odd = [VARIANTS[0], {**VARIANTS[1], "label": "has space"}]
    answers = [
        post(sweep.client, "sweep/plan", {**REQUEST, "variants": variants})
        for variants in (twice, odd)
    ]
    assert [_code(answer) for answer in answers] == [(422, INVALID)] * 2
    assert [answer.json()["detail"] for answer in answers] == [
        f"bad_build: {bs.SWEEP_REFUSALS['duplicate_label']} (variant 1)",
        f"bad_build: {bs.SWEEP_REFUSALS['variant_label']} (variant 1)",
    ]
    assert "has space" not in answers[1].text


@pytest.mark.parametrize("count", [1, 17], ids=["one", "seventeen"])
def test_1_and_17_variants_are_refused(sweep, count):  # noqa: F811
    variants = [
        {"label": f"v{index}", "flags": {"c": [f"-O{index % 4}"]}} for index in range(count)
    ]
    response = post(sweep.client, "sweep/plan", {**REQUEST, "variants": variants})
    assert _code(response) == (422, INVALID)
    assert response.json()["detail"] == f"bad_build: {bs.SWEEP_REFUSALS['variant_count']}"


def test_a_variant_cannot_change_what_the_sweep_shares(sweep):  # noqa: F811
    for key, value in (("system", "cmake"), ("targets", ["x"]), ("resources", {"cpus": 1})):
        variants = [VARIANTS[0], {**VARIANTS[1], key: value}]
        response = post(sweep.client, "sweep/plan", {**REQUEST, "variants": variants})
        assert (response.status_code, CODE in response.headers) == (422, False), key


def test_the_sweep_plan_needs_the_verified_identity_and_the_callers_project(sweep):  # noqa: F811
    other = post(sweep.client, "sweep/plan", {**REQUEST, "project_id": "proj-z"})
    unlinked = post(sweep.client, "sweep/plan", REQUEST, project="proj-b")
    assert (other.status_code, unlinked.headers[CODE]) == (403, "hpcaccess.project_not_allowed")


# ── a sweep is not a build plan ──────────────────────────────────────────────


def test_a_sweep_is_not_taken_as_a_build_plan_and_a_build_plan_not_as_a_sweep(sweep):  # noqa: F811
    planned = plan(sweep.client)
    as_build = {"signed": planned["sweep_signed"], "digest": planned["sweep_digest"]}
    member = planned["members"][0]
    body = commit_body(sweep.client, planned)
    as_sweep = {**body, "sweep_signed": member["signed"], "sweep_digest": member["digest"]}
    answers = [
        post(sweep.client, "proposal", as_build),
        post(sweep.client, "commit", {**as_build, "build": "QQ==", "signature": SIGNATURE}),
        post(sweep.client, "sweep/commit", as_sweep),
    ]
    assert [_code(answer) for answer in answers] == [(403, "workflows.plan_invalid")] * 3
    assert _nothing_started(sweep) == ([], {})


# ── commit ───────────────────────────────────────────────────────────────────


def _ids(planned: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``(label, job id, plan id)`` a full commit of *planned* answers."""
    members = planned["members"]
    return [(m["label"], f"job-{index + 1}", m["plan_id"]) for index, m in enumerate(members)]


def test_a_commit_queues_every_member_through_the_build_jobs_seam(sweep):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    response = post(sweep.client, "sweep/commit", body)
    assert response.status_code == 200, response.text
    members = response.json()["members"]
    assert response.json() == {
        "status": "ok",
        "sweep_id": planned["sweep_id"],
        "existing_sweep": False,
        "members": members,
        "not_enqueued": [],
    }
    assert _each(members, "label", "job_id", "plan_id") == _ids(planned)
    assert _key_sets(members) == [{"label", "job_id", "plan_id", "build_id"}] * 3
    sent = _each(body["members"], "build", "signature")
    assert _each(sweep.enqueued, "build_b64", "signature") == sent
    spec_keys = {"build_b64", "signature", "plan_id", "project", "principal"}
    assert _key_sets(sweep.enqueued) == [spec_keys] * 3


def test_a_commit_records_the_sweep_with_ids_only(sweep):  # noqa: F811
    planned = plan(sweep.client)
    answer = post(sweep.client, "sweep/commit", commit_body(sweep.client, planned)).json()
    held = sweep.records[planned["sweep_id"]]
    assert (held["members"], held["bound"]) == (answer["members"], planned["bound"])
    assert (held["user_id"], held["project_id"], held["workflow_name"], held["version"]) == (
        "alice",
        "proj-a",
        "relax",
        "1.0",
    )
    assert set(held) == {
        "sweep_id", "project_id", "user_id", "workflow_name", "version", "bound", "members",
        "created_at",
    }  # fmt: skip


def test_members_may_be_sent_in_any_order_and_are_queued_in_the_planned_one(sweep):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    body["members"].reverse()
    members = post(sweep.client, "sweep/commit", body).json()["members"]
    assert [(m["label"], m["job_id"]) for m in members] == [
        (label, f"job-{index + 1}") for index, label in enumerate(LABELS)
    ]


def _other_member(client: Any) -> dict[str, Any]:
    """A signed build of a plan that belongs to no sweep."""
    return signed_member(client, _build_plan(client))


@pytest.mark.parametrize("case", ["missing", "extra", "foreign", "twice", "none"])
def test_a_commit_whose_members_are_not_the_sweeps_queues_nothing(sweep, case):  # noqa: F811
    body = commit_body(sweep.client, plan(sweep.client))
    own = body["members"]
    members = {
        "missing": own[:2],
        "extra": [*own, _other_member(sweep.client)],
        "foreign": [*own[:2], _other_member(sweep.client)],
        "twice": [own[0], own[0], own[1]],
        "none": [],
    }[case]
    response = post(sweep.client, "sweep/commit", {**body, "members": members})
    assert _code(response) == (403, MISMATCH)
    assert response.json()["detail"] == "the members sent are not exactly the plans of this sweep"
    assert _nothing_started(sweep) == ([], {})


def _spoiled(body: dict[str, Any], client: Any, case: str) -> dict[str, Any]:
    """*body* with its last member failing the build commit's own check."""
    last = body["members"][-1]
    answer = {"build_b64": last["build"]}
    changed = {
        "signature": {**last, "signature": "sig"},
        "other-run": {**last, "build": _reencoded(answer, run_id="wf-0123456789ab")},
        "other-plan": {**last, "build": _reencoded(answer, plan_digest="b" * 64)},
        "more-cpus": {
            **last,
            "build": _reencoded(
                answer, resources={"partition": PARTITION, "cpus": 16, "mem": "", "time": 600}
            ),
        },
        "plan-edited": {**last, "signed": {**last["signed"], "account": "grp-z"}},
    }[case]
    return {**body, "members": [*body["members"][:-1], changed]}


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("signature", (422, INVALID)),
        ("other-run", (403, MISMATCH)),
        ("other-plan", (403, MISMATCH)),
        ("more-cpus", (403, MISMATCH)),
        ("plan-edited", (403, "workflows.plan_invalid")),
    ],
)
def test_one_member_failing_the_build_commits_check_queues_nothing(sweep, case, code):  # noqa: F811
    planned = plan(sweep.client)
    body = _spoiled(commit_body(sweep.client, planned), sweep.client, case)
    response = post(sweep.client, "sweep/commit", body)
    assert _code(response) == code
    assert response.json()["detail"].endswith(" (member 2)")
    assert _nothing_started(sweep) == ([], {})


def test_a_commit_resolves_every_member_again(sweep):  # noqa: F811
    _client, _store, records, _enqueued, _gate = sweep.site
    body = commit_body(sweep.client, plan(sweep.client))
    records["site-x"] = record(digest="sha256:" + "f" * 64)
    stale = post(sweep.client, "sweep/commit", body)
    assert _code(stale) == (409, "workflows.plan_stale")
    assert stale.json()["detail"].endswith(" (member 0)")
    assert _nothing_started(sweep) == ([], {})


def test_an_agent_a_work_level_auto_and_a_grant_cannot_commit_a_sweep(sweep):  # noqa: F811
    body = commit_body(sweep.client, plan(sweep.client))
    agent = post(sweep.client, "sweep/commit", body, **{"x-umrs-actor": "agent"})
    level = post(sweep.client, "sweep/commit", body, **_level("workflow:relax"))
    auto = post(sweep.client, "sweep/commit", {**body, "auto": True})
    grant = post(sweep.client, "sweep/commit", {**body, "grant_id": "a" * 32})
    assert [_code(answer) for answer in (agent, level)] == [(403, "workflows.forbidden")] * 2
    assert [_code(answer) for answer in (auto, grant)] == [(422, INVALID)] * 2
    assert [answer.json()["detail"].split(":")[0] for answer in (auto, grant)] == [
        "auto_not_allowed",
        "grant_not_allowed",
    ]
    assert _nothing_started(sweep) == ([], {})


def test_another_person_cannot_commit_the_sweep(sweep):  # noqa: F811
    body = commit_body(sweep.client, plan(sweep.client))
    response = post(sweep.client, "sweep/commit", body, user="bob")
    assert _code(response) == (404, "workflows.not_found")
    assert _nothing_started(sweep) == ([], {})


def test_a_tampered_or_expired_sweep_or_one_of_another_workflow_is_refused(sweep):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    signed = planned["sweep_signed"]
    fewer = {**signed, "members": signed["members"][:2]}
    fields = {name: signed[name] for name in bs.SWEEP_FIELDS}
    old, old_digest = bs.sign_sweep(fields, expires_at_iso(time.time() - 7200))
    moved, moved_digest = bs.sign_sweep({**fields, "workflow_name": "other"}, signed["expires_at"])
    answers = [
        post(sweep.client, "sweep/commit", {**body, "sweep_signed": fewer}),
        post(
            sweep.client, "sweep/commit", {**body, "sweep_signed": old, "sweep_digest": old_digest}
        ),
        post(
            sweep.client,
            "sweep/commit",
            {**body, "sweep_signed": moved, "sweep_digest": moved_digest},
        ),
    ]
    assert [_code(answer) for answer in answers] == [
        (403, "workflows.plan_invalid"),
        (409, "workflows.plan_expired"),
        (403, MISMATCH),
    ]
    assert _nothing_started(sweep) == ([], {})


def test_a_repeated_commit_answers_the_same_sweep_and_queues_nothing_more(sweep):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    first = post(sweep.client, "sweep/commit", body).json()
    second = post(sweep.client, "sweep/commit", body).json()
    assert second == {**first, "existing_sweep": True}
    assert (len(sweep.enqueued), list(sweep.records)) == (3, [planned["sweep_id"]])


def _failing_at(monkeypatch: Any, enqueued: list[Any], bad_call: int) -> list[int]:
    """Make the build job's seam fail on its *bad_call*-th call; the list
    counts the calls."""
    calls: list[int] = []

    def enqueue(spec: dict[str, Any]) -> str:
        calls.append(len(calls) + 1)
        if calls[-1] == bad_call:
            raise RuntimeError("queue down at /var/spool/secret-path")
        enqueued.append(spec)
        return f"job-{len(enqueued)}"

    monkeypatch.setattr(workflow_builds, "_enqueue", enqueue)
    return calls


def test_an_enqueue_failing_midway_is_recorded_and_reported(sweep, monkeypatch):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    calls = _failing_at(monkeypatch, sweep.enqueued, 2)
    response = post(sweep.client, "sweep/commit", body)
    answer = response.json()
    assert (response.status_code, answer["status"], answer["existing_sweep"]) == (
        200,
        "partial",
        False,
    )
    assert answer["not_enqueued"] == LABELS[1:]
    assert [member["job_id"] for member in answer["members"]] == ["job-1", None, None]
    assert sweep.records[planned["sweep_id"]]["members"] == answer["members"]
    assert (calls, len(sweep.enqueued), "secret-path" in response.text) == ([1, 2], 1, False)


def test_a_later_commit_queues_only_the_members_that_have_no_job(sweep, monkeypatch):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    calls = _failing_at(monkeypatch, sweep.enqueued, 2)
    post(sweep.client, "sweep/commit", body)
    again = post(sweep.client, "sweep/commit", body).json()
    assert (again["status"], again["existing_sweep"], again["not_enqueued"]) == ("ok", True, [])
    assert [member["job_id"] for member in again["members"]] == ["job-1", "job-2", "job-3"]
    assert [spec["plan_id"] for spec in sweep.enqueued] == [
        member["plan_id"] for member in planned["members"]
    ]
    assert (calls, sweep.records[planned["sweep_id"]]["members"]) == (
        [1, 2, 3, 4],
        again["members"],
    )


def test_the_record_is_written_before_the_first_job_is_queued(sweep, monkeypatch):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    seen: list[Any] = []

    def enqueue(_spec: dict[str, Any]) -> str:
        seen.append([m["job_id"] for m in sweep.records[planned["sweep_id"]]["members"]])
        return f"job-{len(seen)}"

    monkeypatch.setattr(workflow_builds, "_enqueue", enqueue)
    post(sweep.client, "sweep/commit", body)
    assert seen == [[None, None, None]] * 3


def test_a_member_whose_plan_is_another_persons_job_queues_nothing(sweep):  # noqa: F811
    from types import SimpleNamespace

    _client, store, _records, _enqueued, _gate = sweep.site
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    taken = planned["members"][2]["plan_id"]
    held = {("proj-a", taken): SimpleNamespace(job_id="job-9", user_id="bob")}
    store.get_job_by_idempotency_key = lambda project, key: held.get((project, key))
    response = post(sweep.client, "sweep/commit", body)
    assert _code(response) == (403, MISMATCH)
    assert ("job-9" in response.text, _nothing_started(sweep)) == (False, ([], {}))


def test_a_member_committed_alone_before_keeps_its_job(sweep):  # noqa: F811
    from types import SimpleNamespace

    _client, store, _records, _enqueued, _gate = sweep.site
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    started = planned["members"][0]["plan_id"]
    held = {("proj-a", started): SimpleNamespace(job_id="job-early", user_id="alice")}
    store.get_job_by_idempotency_key = lambda project, key: held.get((project, key))
    answer = post(sweep.client, "sweep/commit", body).json()
    assert [member["job_id"] for member in answer["members"]] == ["job-early", "job-1", "job-2"]
    assert len(sweep.enqueued) == 2


def test_a_sweep_recorded_for_another_person_is_not_answered(sweep):  # noqa: F811
    planned = plan(sweep.client)
    body = commit_body(sweep.client, planned)
    post(sweep.client, "sweep/commit", body)
    sweep.records[planned["sweep_id"]]["user_id"] = "bob"
    response = post(sweep.client, "sweep/commit", body)
    assert _code(response) == (403, MISMATCH)
    assert (response.json()["detail"], len(sweep.enqueued)) == (
        "the sweep was made for another user",
        3,
    )


def test_a_commit_without_a_readable_sweep_store_queues_nothing(sweep, monkeypatch):  # noqa: F811
    from umrs.server import build_sweep_store as stores

    body = commit_body(sweep.client, plan(sweep.client))

    class Down:
        def get(self, _sweep_id: str) -> None:
            raise RuntimeError("connection to db-host:5432 refused")

    monkeypatch.setattr(stores, "_store_factory", Down)
    down = post(sweep.client, "sweep/commit", body)

    def no_store() -> None:
        raise RuntimeError("no pool for db-host")

    monkeypatch.setattr(stores, "_store_factory", no_store)
    absent = post(sweep.client, "sweep/commit", body)
    assert [_code(answer) for answer in (down, absent)] == [
        (503, "workflows.commit_unavailable")
    ] * 2
    assert ("db-host" in down.text + absent.text, sweep.enqueued) == (False, [])


def test_the_sweep_routes_add_no_second_seam_to_the_build_job():
    import inspect

    from umrs.api import workflow_build_sweeps as sweeps

    source = inspect.getsource(sweeps)
    assert ("enqueue_build" in source, "create_job" in source) == (False, False)
    assert source.count("wb._start_build(") == 1
    assert "_start_build(body.digest" in inspect.getsource(workflow_builds._commit)
