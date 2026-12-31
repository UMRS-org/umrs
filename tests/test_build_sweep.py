"""``umrs.server.build_sweep`` (ADR-141 D-6, slice 5): the rules of a sweep's
variants, its one bound, its own signature and the rows of its table. No
route and no store: the route tests are ``test_build_sweep_routes.py``."""

from __future__ import annotations

from typing import Any

import pytest
from umrs import workflow_plans
from umrs.server import build_proposal as bp
from umrs.server import build_sweep as bs

BASE: dict[str, Any] = {
    "system": "make",
    "source_dir": "src",
    "modules": ["toolset/1.2"],
    "compilers": {"c": "gcc"},
    "flags": {"c": ["-O2"]},
    "defines": [],
    "targets": ["all"],
    "install": False,
}
DIGESTS = ["c" * 64, "a" * 64, "b" * 64]


def _variants(count: int) -> list[dict[str, Any]]:
    return [{"label": f"v{index}"} for index in range(count)]


def _refused(variants: list[dict[str, Any]]) -> bs.SweepRefused:
    with pytest.raises(bs.SweepRefused) as caught:
        bs.check_variants(variants)
    return caught.value


# ── variants ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("count", [0, 1, 17, 40])
def test_fewer_than_2_or_more_than_16_variants_are_refused(count: int) -> None:
    refused = _refused(_variants(count))
    assert (refused.word, refused.index, refused.reason) == ("variant_count", None, "bad_build")
    assert str(refused) == "bad_build: " + bs.SWEEP_REFUSALS["variant_count"]


@pytest.mark.parametrize("count", [2, 16])
def test_2_and_16_variants_are_a_sweep(count: int) -> None:
    assert bs.check_variants(_variants(count)) is None


@pytest.mark.parametrize(
    "label",
    ["", "-lead", ".lead", "two words", "a/b", "a:b", "x" * 33, "caf\u00e9", 7, None],
    ids=["empty", "dash", "dot", "space", "slash", "colon", "33", "accent", "int", "none"],
)
def test_a_label_outside_the_pattern_is_refused_by_index_only(label: Any) -> None:
    refused = _refused([{"label": "fine"}, {"label": label}, {"label": "also"}])
    assert (refused.word, refused.index) == ("variant_label", 1)
    assert str(refused) == f"bad_build: {bs.SWEEP_REFUSALS['variant_label']} (variant 1)"


@pytest.mark.parametrize("label", ["a", "9", "A.b_c+d-e", "x" * 32], ids=["a", "9", "mix", "32"])
def test_a_label_of_the_pattern_is_taken(label: str) -> None:
    assert bs.check_variants([{"label": label}, {"label": "other"}]) is None


def test_a_label_used_twice_is_refused_at_the_second_use() -> None:
    refused = _refused([{"label": "one"}, {"label": "two"}, {"label": "one"}])
    assert (refused.word, refused.index) == ("duplicate_label", 2)
    assert str(refused) == f"bad_build: {bs.SWEEP_REFUSALS['duplicate_label']} (variant 2)"


def test_a_variant_replaces_whole_toolchain_keys_and_nothing_else() -> None:
    variant = {
        "label": "v",
        "flags": {"cxx": ["-O3"]},
        "modules": [],
        "system": "cmake",
        "targets": ["x"],
    }
    built = bs.variant_build(BASE, variant)
    assert (built["flags"], built["modules"]) == ({"cxx": ["-O3"]}, [])
    kept = ("system", "source_dir", "compilers", "defines", "targets", "install")
    assert {key: built[key] for key in kept} == {key: BASE[key] for key in kept}
    assert (set(built), bs.variant_build(BASE, {"label": "v"})) == (set(BASE), BASE)


def test_two_members_with_one_plan_digest_are_refused_at_the_later_one() -> None:
    assert bs.check_distinct(DIGESTS) is None
    with pytest.raises(bs.SweepRefused) as caught:
        bs.check_distinct([*DIGESTS, "a" * 64])
    assert (caught.value.word, caught.value.index) == ("duplicate_build", 3)


def test_a_builds_own_refusal_names_the_variant_by_index() -> None:
    text = bs.refusal_text("module_not_listed", 4)
    assert text == f"module_not_listed: {bp.REFUSALS['module_not_listed']} (variant 4)"
    assert bs.refusal_text("bad_build") == f"bad_build: {bp.REFUSALS['bad_build']}"


# ── the bound and the id ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("cpus", "seconds", "builds", "total"),
    [(4, 600, 3, 7200), (1, 60, 2, 120), (16, 7200, 16, 1_843_200)],
    ids=["three", "least", "most"],
)
def test_the_bound_is_builds_times_cpus_times_seconds(cpus, seconds, builds, total) -> None:
    bound = bs.sweep_bound({"partition": "p", "cpus": cpus, "mem": "", "time": seconds}, builds)
    assert bound == {
        "builds": builds,
        "cpus": cpus,
        "seconds_each": seconds,
        "cpu_seconds_total": total,
    }
    assert tuple(bound) == bs.BOUND_KEYS


def test_the_sweep_id_depends_on_the_set_of_member_digests_not_their_order() -> None:
    sweep_id = bs.sweep_id_for(DIGESTS)
    assert sweep_id == bs.sweep_id_for(sorted(DIGESTS))
    assert sweep_id != bs.sweep_id_for(DIGESTS[:2])
    assert (sweep_id[:4], len(sweep_id)) == ("bsw-", 28)


# ── the signature ────────────────────────────────────────────────────────────


def _target() -> bp.BuildTarget:
    return bp.BuildTarget(
        workflow="relax",
        version="1.0",
        source_sha256="d" * 64,
        source_path="/nowhere",
        project="proj-a",
        principal="alice",
        login="alice_hpc",
        account="grp-a",
        site="site-x",
        profile={},
        profile_sha256="e" * 64,
        record={},
        build=bp.complete_build(BASE),
        resources={"partition": "buildq", "cpus": 2, "mem": "", "time": 300},
    )


def _signed_sweep(monkeypatch: Any) -> tuple[dict[str, Any], str]:
    monkeypatch.setenv("UMRS_SECRET_KEY", "sweep-test-signing-words")
    fields = bs.sweep_fields(_target(), ["one", "two", "three"], DIGESTS)
    return bs.sign_sweep(fields, workflow_plans.expires_at_iso(1_900_000_000.0))


def test_a_sweep_signs_who_what_its_members_and_its_bound(monkeypatch) -> None:
    signed, digest = _signed_sweep(monkeypatch)
    assert set(signed) == {*bs.SWEEP_FIELDS, "expires_at"}
    who = (signed["kind"], signed["user_id"], signed["project_id"], signed["workflow_name"])
    assert who == ("build_sweep", "alice", "proj-a", "relax")
    assert signed["members"] == [
        {"label": "one", "digest": DIGESTS[0]},
        {"label": "two", "digest": DIGESTS[1]},
        {"label": "three", "digest": DIGESTS[2]},
    ]
    assert (signed["sweep_id"], signed["bound"]["cpu_seconds_total"]) == (
        bs.sweep_id_for(DIGESTS),
        1800,
    )
    assert bs.verify_sweep(signed, digest)


def test_a_changed_sweep_does_not_verify(monkeypatch) -> None:
    signed, digest = _signed_sweep(monkeypatch)
    fewer = {**signed, "members": signed["members"][:2]}
    cheaper = {**signed, "bound": {**signed["bound"], "cpu_seconds_total": 1}}
    answers = [bs.verify_sweep(changed, digest) for changed in (fewer, cheaper, None)]
    assert answers == [False, False, False]
    assert not bs.verify_sweep(signed, "0" * 64)


def test_a_sweep_is_never_a_build_plan_and_a_build_plan_never_a_sweep(monkeypatch) -> None:
    signed, digest = _signed_sweep(monkeypatch)
    plan, plan_digest, _plan_id = bp.sign_build_plan(bp.plan_fields(_target()))
    with_build_key = workflow_plans.plan_digest(signed, bp.BUILD_PLAN_KEY_LABEL)
    as_sweep = {**plan, "kind": "build_sweep"}
    with_sweep_key = workflow_plans.plan_digest(as_sweep, bs.SWEEP_KEY_LABEL)
    refused = [
        bp.verify_build_plan(signed, digest),
        bp.verify_build_plan({**signed, "kind": "build"}, digest),
        bs.verify_sweep(plan, plan_digest),
        bs.verify_sweep(signed, with_build_key),
        bs.verify_sweep(signed, workflow_plans.plan_digest(signed)),
        workflow_plans.verify_plan(signed, digest),
        bp.verify_build_plan(as_sweep, with_sweep_key),
    ]
    assert refused == [False] * 7
    assert bs.SWEEP_KEY_LABEL not in (bp.BUILD_PLAN_KEY_LABEL, b"")


def test_the_members_of_a_sweep_are_exactly_its_plans(monkeypatch) -> None:
    signed, _digest = _signed_sweep(monkeypatch)
    answers = {
        "same": bs.members_are(signed, list(reversed(DIGESTS))),
        "missing": bs.members_are(signed, DIGESTS[:2]),
        "extra": bs.members_are(signed, [*DIGESTS, "f" * 64]),
        "foreign": bs.members_are(signed, [*DIGESTS[:2], "f" * 64]),
        "twice": bs.members_are(signed, [DIGESTS[0], DIGESTS[0], DIGESTS[1]]),
    }
    assert answers == {
        "same": True,
        "missing": False,
        "extra": False,
        "foreign": False,
        "twice": False,
    }


# ── the table ────────────────────────────────────────────────────────────────

MEMBER = {"label": "one", "job_id": "job-1", "plan_id": "plan-1", "build_id": "b1"}
TOOLCHAIN = {
    "modules": ["toolset/1.2"],
    "compilers": {"c": "gcc"},
    "flags": {"c": ["-O2"]},
    "defines": [],
}


def _receipt(**over: Any) -> dict[str, Any]:
    receipt = {
        "v": 1,
        "outcome": "built",
        "signed": {"build": {**BASE, **TOOLCHAIN}, "site": "site-x", "account": "grp-a"},
        "recorded_by_umrs": {
            "job_id": "job-1",
            "outputs": [
                {"key": "runs/r/build/build.log", "sha256": "1" * 64, "size": 9},
                {"key": "runs/r/build/artefact/artefact.tar", "sha256": "2" * 64, "size": 512},
            ],
            "gate_reported": {"label": "gate", "state": "COMPLETED"},
        },
        "reported_by_job": {
            "label": "the job's label",
            "compilers": {"c": {"name": "gcc", "version": "13.2.0"}},
            "seconds": {"configure": 2, "build": 40, "install": 1, "package": 1},
            "cpu": {"model": "Example CPU"},
            "isolation": "bwrap",
        },
    }
    return {**receipt, **over}


def test_a_row_keeps_the_receipts_three_classes_apart() -> None:
    row = bs.table_row(MEMBER, "succeeded", _receipt())
    assert set(row) == {
        "label", "job_id", "status", "outcome", "signed", "recorded_by_umrs", "reported_by_job",
    }  # fmt: skip
    assert (row["label"], row["job_id"], row["status"], row["outcome"]) == (
        "one",
        "job-1",
        "succeeded",
        "built",
    )
    assert row["signed"] == TOOLCHAIN
    assert row["recorded_by_umrs"] == {"artefact_sha256": "2" * 64, "artefact_size": 512}
    assert row["reported_by_job"] == {
        "label": "the job's label",
        "compilers": {"c": {"name": "gcc", "version": "13.2.0"}},
        "seconds": {"configure": 2, "build": 40, "install": 1, "package": 1},
    }


def test_a_receipt_without_a_report_or_an_artefact_shows_null_there() -> None:
    kept = {"job_id": "job-1", "outputs": [], "gate_reported": {"state": "TIMEOUT"}}
    row = bs.table_row(
        MEMBER,
        "failed",
        _receipt(outcome="no_report", reported_by_job=None, recorded_by_umrs=kept),
    )
    assert (row["outcome"], row["reported_by_job"]) == ("no_report", None)
    assert row["recorded_by_umrs"] == {"artefact_sha256": None, "artefact_size": None}
    assert row["signed"] == TOOLCHAIN


def test_a_job_without_a_receipt_shows_null_for_what_only_a_receipt_says() -> None:
    running = bs.table_row(MEMBER, "running", None, {**BASE, **TOOLCHAIN})
    unknown = bs.table_row({**MEMBER, "job_id": None}, None, None)
    assert (running["status"], running["signed"]) == ("running", TOOLCHAIN)
    assert [running[key] for key in ("outcome", "recorded_by_umrs", "reported_by_job")] == [
        None,
        None,
        None,
    ]
    assert unknown == {
        "label": "one",
        "job_id": None,
        "status": None,
        "outcome": None,
        "signed": None,
        "recorded_by_umrs": None,
        "reported_by_job": None,
    }


def test_the_table_says_that_build_seconds_are_not_run_speed() -> None:
    assert "not the speed of the built code" in bs.TABLE_NOTE
    assert "no variant is ranked" in bs.TABLE_NOTE
    assert "fastest" not in " ".join(bs.table_row(MEMBER, "succeeded", _receipt()))
