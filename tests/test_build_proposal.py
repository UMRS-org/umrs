"""The refusals and the message of a typed native build (ADR-141 slice 4,
gate v6): ``umrs.server.build_proposal``. No route, no gate, no cluster."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from build_route_fixtures import BUILD, MODULE, PARTITION, RECORD_DIGEST, entry, offer, record
from umrs.server import build_proposal as bp

from umrs_protocol import hpc_gate

SIGNATURE = "-----BEGIN SSH SIGNATURE-----\nU1NIU0lH\n-----END SSH SIGNATURE-----\n"
PROFILE = {"build": offer(), "slurm": {"queue_seconds": 600}}


def _with(partition_entry: Any) -> dict[str, Any]:
    return record(compute={PARTITION: partition_entry})


def _target(tmp_path, **over: Any) -> bp.BuildTarget:
    (tmp_path / "Makefile").write_text("all:\n\ttrue\n")
    (tmp_path / "main.c").write_text("int main(void) { return 0; }\n")
    fields: dict[str, Any] = {
        "workflow": "relax",
        "version": "1.0",
        "source_sha256": "d" * 64,
        "source_path": str(tmp_path),
        "project": "proj-a",
        "principal": "alice",
        "login": "alice_hpc",
        "account": "grp-a",
        "site": "site-x",
        "profile": PROFILE,
        "profile_sha256": "e" * 64,
        "record": record(),
        "build": bp.complete_build(BUILD),
        "resources": {"partition": PARTITION, "cpus": 4, "mem": "", "time": 600},
    }
    return bp.BuildTarget(**{**fields, **over})


def test_a_build_that_loads_modules_may_name_a_compiler_the_login_survey_did_not_see():
    """A module may provide the compiler; the bare PATH is all the survey saw."""
    unseen = {"c": "icx", "cxx": "", "fortran": ""}
    answers = (
        bp.compiler_refusal(unseen, record()),
        bp.compiler_refusal(unseen, record(), []),
        bp.compiler_refusal(unseen, record(), ["intel/2024"]),
        bp.compiler_refusal({"c": 7}, record(), ["intel/2024"]),
    )
    assert answers == ("compiler_not_listed", "compiler_not_listed", None, "compiler_not_listed")


# ── isolation: the rule of the amendment, in one function ────────────────────


def test_a_measured_declared_tool_admits_the_build():
    assert bp.isolation_refusal(offer(), record(), PARTITION) is None


@pytest.mark.parametrize(
    "held",
    [
        record(compute={}),  # no entry for the partition
        _with(entry(state="not_measured")),
        _with(entry(state="pending")),
        _with(entry(errors=["isolation"])),  # the part is named in errors
        _with(entry(isolation={"bwrap": False, "unshare": False})),  # both false
        _with(entry(isolation={"bwrap": False, "unshare": True})),  # true, not declared
        _with({**entry(), "facts": {"errors": []}}),  # a slurm-node/1 answer: no part
        _with(entry(isolation={"bwrap": "yes", "unshare": 1})),  # not booleans
        {},
        None,
    ],
)
def test_isolation_is_refused_unless_measured_true_for_a_declared_tool(held):
    assert bp.isolation_refusal(offer(), held, PARTITION) == "isolation_not_measured"


@pytest.mark.parametrize(
    "held",
    [
        record(compute={}),
        _with(entry(state="not_measured")),
        _with(entry(errors=["isolation"])),
        _with({**entry(), "facts": {"errors": []}}),
        _with(entry(isolation={"bwrap": "yes", "unshare": 1})),
    ],
    ids=["no-entry", "not-measured", "part-in-errors", "older-collector", "not-booleans"],
)
def test_a_site_that_cannot_survey_plans_on_the_profiles_declaration(held):
    """ADR-141, addition of 2026-12-31: own-account-only sites."""
    assert bp.isolation_refusal(offer(), held, PARTITION, surveyable=False) is None


@pytest.mark.parametrize(
    "part",
    [{"bwrap": False, "unshare": False}, {"bwrap": False, "unshare": True}],
    ids=["both-no", "yes-for-an-undeclared-tool"],
)
def test_a_measured_no_refuses_also_where_the_site_cannot_survey(part):
    held = _with(entry(isolation=part))
    refusal = bp.isolation_refusal(offer(), held, PARTITION, surveyable=False)
    assert refusal == "isolation_not_measured"


def test_a_profile_that_declares_no_tool_is_never_admitted_unmeasured():
    bare = offer(isolation=[])
    refusal = bp.isolation_refusal(bare, record(compute={}), PARTITION, surveyable=False)
    assert refusal == "isolation_not_measured"


def test_the_second_declared_tool_counts_when_it_measured_true():
    both = offer(isolation=["bwrap", "unshare"])
    held = _with(entry(isolation={"bwrap": False, "unshare": True}))
    assert bp.isolation_refusal(both, held, PARTITION) is None


# ── modules, compilers, resources, the offer ─────────────────────────────────


def test_a_module_must_be_in_the_measured_list_even_when_the_list_was_cut():
    cut = record()
    cut["login"]["modules"] = {"system": "lmod", "names": ["other/3"], "dropped": 40}
    answers = (
        bp.module_refusal([MODULE], record()),
        bp.module_refusal([MODULE, "absent/9"], record()),
        bp.module_refusal([MODULE], cut),
        bp.module_refusal([MODULE], {"login": {}}),
        bp.module_refusal([], {}),
    )
    assert answers == (None, "module_not_listed", "module_not_listed", "module_not_listed", None)


def test_a_named_compiler_must_be_a_measured_tool():
    answers = (
        bp.compiler_refusal({"c": "gcc", "cxx": "", "fortran": ""}, record()),
        bp.compiler_refusal({"c": "gcc", "cxx": "icpx", "fortran": ""}, record()),
        bp.compiler_refusal({"c": "gcc"}, {"login": {"tools": "gcc"}}),
        bp.compiler_refusal({"c": "", "cxx": "", "fortran": ""}, {}),
    )
    assert answers == (None, "compiler_not_listed", "compiler_not_listed", None)


def test_resources_stay_within_the_build_partition():
    part = offer()["partitions"][PARTITION]
    ok = {"partition": PARTITION, "cpus": 16, "mem": "", "time": 7200}
    answers = (
        bp.resource_refusal(ok, part),
        bp.resource_refusal({**ok, "cpus": 17}, part),
        bp.resource_refusal({**ok, "time": 7201}, part),
        bp.resource_refusal({**ok, "mem": "4G"}, part),
        bp.resource_refusal({**ok, "cpus": True}, part),
    )
    assert answers == (
        None,
        "resource_not_allowed",
        "resource_not_allowed",
        "resource_not_allowed",
        "bad_build",
    )


@pytest.mark.parametrize(
    "profile",
    [{}, {"build": offer(enabled=False)}, {"build": offer(partitions={})}, {"build": "yes"}],
)
def test_a_site_without_an_enabled_build_on_the_partition_offers_none(profile):
    with pytest.raises(bp.BuildRefused) as info:
        bp.build_partition(profile, PARTITION)
    assert info.value.reason == "build_not_offered"
    assert str(info.value) == "build_not_offered: " + bp.REFUSALS["build_not_offered"]


def test_the_first_refusal_is_named_and_a_good_build_has_none(tmp_path):
    good = _target(tmp_path)
    no_module = _target(tmp_path, build=bp.complete_build({**BUILD, "modules": ["absent/9"]}))
    bare = {**BUILD, "modules": [], "compilers": {"c": "icx"}}
    no_tool = _target(tmp_path, build=bp.complete_build(bare))
    unmeasured = _target(tmp_path, record=record(compute={}))
    answers = [bp.build_refusal(t) for t in (good, no_module, no_tool, unmeasured)]
    assert answers == [None, "module_not_listed", "compiler_not_listed", "isolation_not_measured"]


def test_no_refusal_sentence_quotes_a_value():
    hostile = "zz-site-secret-name/9"
    with pytest.raises(bp.BuildRefused) as info:
        bp.check_build(_target_like(hostile))
    text = str(info.value)
    assert (hostile in text, text.startswith("module_not_listed: ")) == (False, True)
    assert all("/" not in sentence.replace("check-up", "") for sentence in bp.REFUSALS.values())


def _target_like(module: str) -> bp.BuildTarget:
    build = bp.complete_build({**BUILD, "modules": [module]})
    resources = {"partition": PARTITION, "cpus": 1, "mem": "", "time": 60}
    return bp.BuildTarget(
        "w", "1", "", "", "p", "u", "l", "a", "s", PROFILE, "", record(), build, resources
    )


# ── the completed request ────────────────────────────────────────────────────


def test_a_request_is_completed_without_changing_what_was_typed():
    build = bp.complete_build(BUILD)
    assert build == {
        "system": "make",
        "source_dir": ".",
        "modules": [MODULE],
        "compilers": {"c": "gcc", "cxx": "", "fortran": ""},
        "flags": {"c": ["-O2"], "cxx": [], "fortran": [], "ld": []},
        "defines": [],
        "targets": ["all"],
        "install": True,
    }
    assert bp.complete_build(build) == build


def test_missing_resources_are_proposed_within_the_partition():
    from types import SimpleNamespace

    part = offer()["partitions"][PARTITION]
    site = SimpleNamespace(step_executor=SimpleNamespace(cpus=64))
    proposed = bp.complete_resources({"partition": PARTITION}, part, site)
    kept = bp.complete_resources({"partition": PARTITION, "cpus": 2, "time": 90}, part, site)
    assert proposed == {"partition": PARTITION, "cpus": 16, "mem": "", "time": 3600}
    assert (kept["cpus"], kept["time"]) == (2, 90)


# ── the plan ─────────────────────────────────────────────────────────────────


def test_a_build_plan_verifies_only_as_a_build_plan(tmp_path, monkeypatch):
    from umrs.workflow_plans import verify_plan

    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    signed, digest, plan_id = bp.sign_build_plan(bp.plan_fields(_target(tmp_path)))
    changed = {**signed, "account": "grp-z"}
    answers = (
        bp.verify_build_plan(signed, digest),
        bp.verify_build_plan(changed, digest),
        verify_plan(signed, digest),  # never a workflow plan
        bp.verify_build_plan({**signed, "kind": "run"}, digest),
    )
    assert answers == (True, False, False, False)
    assert (signed["record_digest"], plan_id.startswith("plan-")) == (RECORD_DIGEST, True)


def test_stale_fields_name_what_resolves_differently(tmp_path):
    signed = bp.plan_fields(_target(tmp_path))
    fresh = bp.plan_fields(_target(tmp_path, record=record(digest="sha256:" + "f" * 64)))
    assert bp.stale_fields(signed, signed) == []
    assert bp.stale_fields(signed, fresh) == ["record_digest"]


# ── the message ──────────────────────────────────────────────────────────────


def test_the_composed_message_is_a_valid_build_for_exactly_this_target(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    target = _target(tmp_path)
    body = bp.build_body(target, "a" * 64, now=1_800_000_000)
    payload, build_id = bp.encode_build(body)
    checked = hpc_gate.validate_build(hpc_gate.parse_strict(payload))
    assert build_id == hpc_gate.intent_id(payload)
    assert (checked["plan_digest"], checked["record_digest"]) == ("a" * 64, RECORD_DIGEST)
    assert [f["path"] for f in checked["src_manifest"]["files"]] == ["Makefile", "main.c"]
    assert (checked["expires"] - checked["issued"], checked["max_run_seconds"]) == (3600, 1200)
    with pytest.raises(ValueError):
        hpc_gate.validate_intent(checked)  # a build is never an intent


def test_a_request_the_gate_would_refuse_gets_no_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    bp.check_plannable(_target(tmp_path))
    reserved = {**BUILD, "defines": [{"name": "CC", "value": "evil"}]}
    for build in (reserved, {**BUILD, "system": "bazel"}, {**BUILD, "flags": {"c": ["-Wl,x"]}}):
        with pytest.raises(bp.BuildRefused) as info:
            bp.check_plannable(_target(tmp_path, build=bp.complete_build(build)))
        assert str(info.value) == "bad_build: " + bp.REFUSALS["bad_build"]


def _signed(
    tmp_path, digest: str = "a" * 64, **change: Any
) -> tuple[bp.BuildTarget, bp.SignedBuild]:
    target = _target(tmp_path)
    body = {**bp.build_body(target, digest), **change}
    b64 = base64.b64encode(hpc_gate.canonical_bytes(body)).decode()
    return target, bp.decode_signed_build(b64, SIGNATURE)


def test_a_signed_message_must_be_the_servers_own_resolution(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    target, same = _signed(tmp_path)
    more_cpus = {"partition": PARTITION, "cpus": 8, "mem": "", "time": 600}
    answers = (
        bp.differing_fields(same, target, "a" * 64),
        bp.differing_fields(same, target, "b" * 64),
        bp.differing_fields(_signed(tmp_path, resources=more_cpus)[1], target, "a" * 64),
        bp.differing_fields(_signed(tmp_path, account="grp-z")[1], target, "a" * 64),
        bp.differing_fields(_signed(tmp_path, run_id="wf-0123456789ab")[1], target, "a" * 64),
    )
    assert answers == ([], ["plan_digest"], ["resources"], ["account"], ["run_id"])


def test_a_signed_message_is_shape_checked_and_expires(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    _target_, signed = _signed(tmp_path)
    bp.check_not_expired(signed, now=signed.body["expires"])
    refusals = []
    for call in (
        lambda: bp.check_not_expired(signed, now=signed.body["expires"] + 1),
        lambda: bp.decode_signed_build(signed.b64, "not a signature"),
        lambda: bp.decode_signed_build("***", SIGNATURE),
        lambda: bp.decode_signed_build(base64.b64encode(b'{"v":1}').decode(), SIGNATURE),
    ):
        with pytest.raises(bp.BuildRefused) as info:
            call()
        refusals.append(info.value.reason)
    assert refusals == ["expired", "bad_envelope", "bad_envelope", "bad_build"]


def test_an_unreadable_record_store_is_refused_by_name(monkeypatch):
    from umrs.server import site_capability_store as stores

    def broken(_venue: str) -> Any:
        raise RuntimeError("db at 10.0.0.9 is down")

    reasons = []
    for factory in (broken, lambda _v: stores.InMemorySiteCapabilityStore("site-x", {})):
        monkeypatch.setattr(stores, "_store_factory", factory)
        with pytest.raises(bp.BuildRefused) as info:
            bp.site_record()
        reasons.append(str(info.value))
    assert reasons == [
        "record_unavailable: " + bp.REFUSALS["record_unavailable"],
        "isolation_not_measured: " + bp.REFUSALS["isolation_not_measured"],
    ]
