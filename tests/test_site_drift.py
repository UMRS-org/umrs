"""The drift report (ADR-141 slice 6): ``umrs.server.site_drift``.

Every site and record here is invented: ``SimpleNamespace`` declarations and
hand-written records, so no site file, cluster or database is read.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.server import site_drift
from umrs.server.site_checkup import execution_flags

_P = "gpu-a"
_AT = "2026-12-29T00:00:00Z"
_NODE_AT = "2026-12-29T00:05:00Z"
_GONE = object()
_BODY_KEYS = {
    "format",
    "site",
    "status",
    "measured_at",
    "digest",
    "declaration",
    "complete_listing",
    "flags_changed",
    "targets_changed",
    "partitions",
    "partitions_dropped",
    "names_dropped",
}
_FINDING_KEYS = {"kind", "declared", "measured", "source", "at", "node_groups"}
#: Values of the invented declaration that no report may hold.
_PRIVATE = ("/keys/lane_ed25519", "svc-lane", "login.invalid", "acct-x", "/work/lane")


# ── an invented site and record in which every kind agrees ───────────────


def _step(**over: Any) -> SimpleNamespace:
    values = {
        "partition": _P,
        "time_limit": "01:00:00",
        "gpu": True,
        "gpus": 1,
        "gpu_flag": "gres",
        "cpus": 4,
        "account": "acct-x",
        "ssh_key": "/keys/lane_ed25519",
        "ssh_user": "svc-lane",
        "ssh_host": "login.invalid",
        "workdir_root": "/work/lane",
    }
    return SimpleNamespace(**{**values, **over})


def _profile(**over: Any) -> SimpleNamespace:
    values = {
        "arch": "x86_64",
        "gpu_vendor": "nvidia",
        "gpus": 1,
        "gpu_request": "gres",
        "gres": "gpu:x100:4",
        "exclusive": False,
        "step_max_nodes": 2,
        "step_launchers": [],
        "step_parallelism": [],
        "step_rank_network": "none",
    }
    return SimpleNamespace(**{**values, **over})


def _site(
    *,
    step: dict[str, Any] | None = None,
    profile: Any = (),  # overrides of the partition's profile; None: no entry
    scheduler: dict[str, Any] | None = None,
) -> SimpleNamespace:
    profiles = {} if profile is None else {_P: _profile(**dict(profile))}
    return SimpleNamespace(
        name="front-x",
        step_executor=_step(**(step or {})),
        partition_profiles=profiles,
        scheduler=SimpleNamespace(**{"kind": "slurm", "partition": "", **(scheduler or {})}),
    )


def _group(nodes: int = 4, gres: tuple[str, ...] = ("gpu:x100:4",)) -> dict[str, Any]:
    return {"nodes": nodes, "cpus": 32, "memory_mb": 64000, "gres": list(gres), "features": []}


def _row(name: str = _P, **over: Any) -> dict[str, Any]:
    row = {
        "name": name,
        "available": True,
        "max_time": "1-00:00:00",
        "default_time": "01:00:00",
        "node_groups": [_group()],
    }
    return {**row, **over}


def _facts(**over: Any) -> dict[str, Any]:
    gpu = {"vendor": "nvidia", "model": "X100", "memory_bytes": 0, "driver": "", "count": 1}
    facts = {
        "cpu": {"arch": "x86_64", "model": "", "sockets": 1, "cores": 8, "threads": 8, "isa": []},
        "memory": {"total_bytes": 1},
        "gpus": [gpu],
        "dropped_rows": 0,
        "errors": [],
    }
    return {**facts, **over}


def _entry(**over: Any) -> dict[str, Any]:
    entry = {
        "state": "measured",
        "reason": "",
        "measured_at": _NODE_AT,
        "collector": "node/1",
        "facts": _facts(),
        "node_groups": 1,
        "last_attempt": None,
    }
    return {**entry, **over}


def _applied(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """*base* with *over* applied; a ``_GONE`` value removes its key."""
    merged = {**base, **over}
    return {key: value for key, value in merged.items() if value is not _GONE}


def _record(
    *,
    rows: list[dict[str, Any]] | None = None,
    entry: Any = (),  # overrides of the partition's compute entry; None: no entry
    login: dict[str, Any] | None = None,
    site: Any = None,
    **top: Any,
) -> dict[str, Any]:
    base_login = {
        "scheduler": {"kind": "slurm", "version": "23.02"},
        "partitions": [_row()] if rows is None else rows,
        "dropped_rows": 0,
        "errors": [],
    }
    record = {
        "format": 2,
        "site": "front-x",
        "measured_at": _AT,
        "collector": "login/1",
        "digest": "sha256:" + "ab" * 4,
        "login": _applied(base_login, login or {}),
        "flags": execution_flags(site or _site()),
        "compute": {} if entry is None else {_P: _entry(**dict(entry))},
    }
    return _applied(record, top)


def _checked(report: dict[str, Any]) -> dict[str, Any]:
    """*report* after the rules every report keeps: the body's keys, and each
    kind of each partition in exactly one of the three lists."""
    assert set(report) == _BODY_KEYS
    for part in report["partitions"]:
        found = [finding["kind"] for finding in part["findings"]]
        unknown = [item["kind"] for item in part["unknown"]]
        assert sorted(found + part["agreed"] + unknown) == sorted(site_drift.KINDS)
        assert {item["why"] for item in part["unknown"]} <= set(site_drift.WHY)
    return report


def _report(site: Any, record: Any, status: str = "measured") -> dict[str, Any]:
    return _checked(site_drift.drift_report(site, record, status=status))


def _part(report: dict[str, Any], name: str = _P) -> dict[str, Any]:
    return next(part for part in report["partitions"] if part["name"] == name)


def _verdict(part: dict[str, Any], kind: str) -> str:
    """``finding``, ``agreed`` or the reason *kind* was not compared."""
    if kind in part["agreed"]:
        return "agreed"
    whys = [item["why"] for item in part["unknown"] if item["kind"] == kind]
    return whys[0] if whys else "finding"


def _finding(part: dict[str, Any], kind: str) -> dict[str, Any]:
    return next(finding for finding in part["findings"] if finding["kind"] == kind)


def _one(site: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    declared = _site(**site)
    return _part(_report(declared, _record(site=declared, **record)))


# ── the base ─────────────────────────────────────────────────────────────


def test_a_site_whose_record_matches_agrees_on_every_kind() -> None:
    report = _report(_site(), _record())
    part = _part(report)
    assert part["agreed"] == list(site_drift.KINDS)
    assert (part["findings"], part["unknown"], part["lanes"]) == ([], [], ["step", "profile"])
    assert (report["format"], report["site"], report["status"]) == (1, "front-x", "measured")
    assert (report["measured_at"], report["digest"]) == (_AT, "sha256:abababab")
    assert (report["declaration"], report["complete_listing"]) == ("read", True)
    assert (report["flags_changed"], report["targets_changed"]) == (False, False)
    assert (report["partitions_dropped"], report["names_dropped"]) == (0, 0)


def test_the_closed_sets_are_the_contract() -> None:
    assert len(site_drift.KINDS) == 8 and len(set(site_drift.KINDS)) == 8
    assert len(site_drift.WHY) == 11
    assert site_drift.SOURCES == ("profile", "no_profile", "site")


# ── findings, kind by kind ───────────────────────────────────────────────

_INCOMPLETE = {"login": {"dropped_rows": 1}}
_NOT_LISTED = {"rows": [_row("cpu-b")]}
_NO_GROUPS = {"rows": [_row(node_groups=[])]}
_NO_GPU_ROW = {"rows": [_row(node_groups=[_group(gres=("mps:8",))])]}

_FINDINGS = [
    (
        "partition_not_listed",
        {},
        _NOT_LISTED,
        {"declared": _P, "measured": 0, "source": "site", "at": _AT, "node_groups": 0},
    ),
    (
        "time_above_max",
        {"step": {"time_limit": "2-00:00:00"}},
        {},
        {"declared": 172800, "measured": 86400, "source": "site", "at": _AT, "node_groups": 1},
    ),
    (
        "gpu_not_listed",
        {},
        _NO_GPU_ROW,
        {"declared": 4, "measured": 0, "source": "profile", "at": _AT, "node_groups": 1},
    ),
    (
        "gpu_not_listed",
        {"profile": None},
        _NO_GPU_ROW,
        {"declared": 1, "measured": 0, "source": "site", "at": _AT, "node_groups": 1},
    ),
    (
        "gpus_above_node",
        {"profile": {"gres": "gpu:x100:8"}},
        {},
        {"declared": 8, "measured": 4, "source": "profile", "at": _AT, "node_groups": 1},
    ),
    (
        "gpus_above_node",
        {"profile": {"gres": "", "gpus": 6, "step_max_nodes": 1}},
        {},
        {"declared": 6, "measured": 4, "source": "profile", "at": _AT, "node_groups": 1},
    ),
    (
        "gpus_above_node",
        {"profile": None, "step": {"gpus": 5}},
        {},
        {"declared": 5, "measured": 4, "source": "site", "at": _AT, "node_groups": 1},
    ),
    (
        "gpu_type_not_listed",
        {"profile": {"gres": "gpu:y200:2"}},
        {},
        {"declared": "y200", "measured": 1, "source": "profile", "at": _AT, "node_groups": 1},
    ),
    (
        "nodes_above_partition",
        {"profile": {"step_max_nodes": 8}},
        {},
        {"declared": 8, "measured": 4, "source": "profile", "at": _AT, "node_groups": 1},
    ),
    (
        "arch_differs",
        {"profile": {"arch": "aarch64"}},
        {},
        {
            "declared": "aarch64",
            "measured": "x86_64",
            "source": "profile",
            "at": _NODE_AT,
            "node_groups": 1,
        },
    ),
    (
        "arch_differs",
        {"profile": None},
        {"entry": {"facts": _facts(cpu={"arch": "aarch64"}), "node_groups": 3}},
        {
            "declared": "x86_64",
            "measured": "aarch64",
            "source": "no_profile",
            "at": _NODE_AT,
            "node_groups": 3,
        },
    ),
    (
        "gpu_vendor_differs",
        {"profile": {"gpu_vendor": "amd"}},
        {},
        {
            "declared": "amd",
            "measured": "nvidia",
            "source": "profile",
            "at": _NODE_AT,
            "node_groups": 1,
        },
    ),
]


@pytest.mark.parametrize(("kind", "site", "record", "expected"), _FINDINGS)
def test_a_disagreement_is_a_finding_of_typed_values(
    kind: str, site: dict, record: dict, expected: dict
) -> None:
    finding = _finding(_one(site, record), kind)
    assert set(finding) == _FINDING_KEYS
    assert finding == {"kind": kind, **expected}


# ── agreed ───────────────────────────────────────────────────────────────

_AGREED = [
    ("partition_not_listed", {}, {}),
    ("time_above_max", {"step": {"time_limit": "1-00:00:00"}}, {}),
    ("time_above_max", {"step": {"time_limit": "30"}}, {"rows": [_row(max_time="30:00")]}),
    (
        "time_above_max",
        {"step": {"time_limit": "9-00:00:00"}},
        {"rows": [_row(max_time="infinite")]},
    ),
    ("gpu_not_listed", {}, {}),
    ("gpu_not_listed", {"profile": None, "step": {"gpu_flag": "gpus"}}, {}),
    ("gpus_above_node", {}, {}),
    ("gpus_above_node", {"profile": {"gres": "gpu:x100:2"}}, {}),
    ("gpu_type_not_listed", {}, {}),
    ("gpu_type_not_listed", {"profile": {"gres": "gpu:X100"}}, {}),
    ("nodes_above_partition", {"profile": {"step_max_nodes": 4}}, {}),
    ("arch_differs", {}, {}),
    ("arch_differs", {"profile": {"arch": "sparc"}}, {}),
    ("arch_differs", {"profile": None}, {}),
    ("gpu_vendor_differs", {}, {}),
]


@pytest.mark.parametrize(("kind", "site", "record"), _AGREED)
def test_values_that_agree_are_listed_as_agreed(kind: str, site: dict, record: dict) -> None:
    part = _one(site, record)
    assert _verdict(part, kind) == "agreed"


# ── unknown: every reason each kind can give ─────────────────────────────

_LISTING_KINDS = site_drift.KINDS[:6]
_GROUP_KINDS = site_drift.KINDS[2:6]
_NODE_KINDS = site_drift.KINDS[6:]

_UNKNOWN = [
    *[(kind, {}, _INCOMPLETE, "incomplete_listing") for kind in _LISTING_KINDS],
    *[
        (kind, {}, {"login": {"errors": ["partitions"]}}, "incomplete_listing")
        for kind in _LISTING_KINDS
    ],
    *[
        (kind, {}, {"login": {"dropped_rows": _GONE}}, "incomplete_listing")
        for kind in _LISTING_KINDS
    ],
    *[(kind, {}, _NOT_LISTED, "not_listed") for kind in _LISTING_KINDS[1:]],
    *[(kind, {}, _NO_GROUPS, "no_value") for kind in _GROUP_KINDS],
    # time_above_max
    ("time_above_max", {"step": {"partition": "cpu-b"}}, {}, "not_applicable"),
    ("time_above_max", {"step": {"time_limit": "1-12"}}, {}, "no_value"),
    ("time_above_max", {"step": {"time_limit": ""}}, {}, "no_value"),
    ("time_above_max", {}, {"rows": [_row(max_time="")]}, "no_value"),
    # gpu_not_listed
    ("gpu_not_listed", {"step": {"partition": "cpu-b"}}, {}, "not_applicable"),
    ("gpu_not_listed", {"step": {"gpu": False}}, {}, "not_applicable"),
    ("gpu_not_listed", {"profile": {"gpu_request": "none"}}, {}, "not_applicable"),
    ("gpu_not_listed", {"profile": {"gpu_request": "odd"}}, {}, "not_applicable"),
    ("gpu_not_listed", {"profile": None, "step": {"gpus": 0}}, {}, "not_applicable"),
    # gpus_above_node
    ("gpus_above_node", {"step": {"partition": "cpu-b"}}, {}, "not_applicable"),
    ("gpus_above_node", {"step": {"gpu": False}}, {}, "not_applicable"),
    ("gpus_above_node", {"profile": {"gres": "", "gpus": 6}}, {}, "not_applicable"),
    ("gpus_above_node", {"profile": {"gres": "", "step_max_nodes": "two"}}, {}, "not_applicable"),
    ("gpus_above_node", {"profile": None, "step": {"gpus": 0}}, {}, "not_applicable"),
    ("gpus_above_node", {"profile": {"gres": "gpu:x100:8"}}, _NO_GPU_ROW, "no_value"),
    # gpu_type_not_listed
    ("gpu_type_not_listed", {"profile": {"gres": "gpu:4"}}, {}, "not_applicable"),
    ("gpu_type_not_listed", {"profile": {"gres": "gpu"}}, {}, "not_applicable"),
    ("gpu_type_not_listed", {"profile": {"gpu_request": ""}}, {}, "not_applicable"),
    ("gpu_type_not_listed", {"profile": {"gres": "gpu:bad type:2"}}, {}, "not_applicable"),
    ("gpu_type_not_listed", {"profile": None}, {}, "not_applicable"),
    ("gpu_type_not_listed", {}, _NO_GPU_ROW, "no_value"),
    # nodes_above_partition
    ("nodes_above_partition", {"profile": {"step_max_nodes": 1}}, {}, "not_applicable"),
    ("nodes_above_partition", {"profile": None}, {}, "not_applicable"),
    # the compute-node kinds
    *[(kind, {}, {"compute": _GONE, "format": 1}, "no_compute_part") for kind in _NODE_KINDS],
    *[(kind, {}, {"compute": ["x"]}, "no_compute_part") for kind in _NODE_KINDS],
    *[(kind, {}, {"entry": None}, "not_surveyed") for kind in _NODE_KINDS],
    *[(kind, {}, {"entry": {"state": "pending"}}, "pending") for kind in _NODE_KINDS],
    *[(kind, {}, {"entry": {"state": "not_measured"}}, "not_measured") for kind in _NODE_KINDS],
    *[(kind, {}, {"entry": {"facts": None}}, "no_value") for kind in _NODE_KINDS],
    *[(kind, {}, {"entry": {"state": "odd"}}, "no_value") for kind in _NODE_KINDS],
    *[
        (kind, {}, {"entry": {"facts": _facts(dropped_rows=1)}}, "part_error")
        for kind in _NODE_KINDS
    ],
    *[(kind, {}, {"entry": {"facts": _facts(errors="cpu")}}, "part_error") for kind in _NODE_KINDS],
    ("arch_differs", {}, {"entry": {"facts": _facts(errors=["cpu"])}}, "part_error"),
    ("arch_differs", {}, {"entry": {"facts": _facts(cpu={"arch": ""})}}, "no_value"),
    ("arch_differs", {}, {"entry": {"facts": _facts(cpu={"arch": "X86 64!"})}}, "no_value"),
    ("arch_differs", {}, {"entry": {"facts": _facts(cpu=None)}}, "no_value"),
    ("gpu_vendor_differs", {}, {"entry": {"facts": _facts(errors=["gpus"])}}, "part_error"),
    ("gpu_vendor_differs", {"profile": None}, {}, "no_profile"),
    ("gpu_vendor_differs", {"profile": {"gpu_vendor": "none"}}, {}, "not_applicable"),
    ("gpu_vendor_differs", {"profile": {"gpu_vendor": "other"}}, {}, "no_value"),
    (
        "gpu_vendor_differs",
        {"profile": {"gpu_vendor": "amd"}},
        {"entry": {"facts": _facts(gpus=[])}},
        "no_value",
    ),
    (
        "gpu_vendor_differs",
        {"profile": {"gpu_vendor": "amd"}},
        {"entry": {"facts": _facts(gpus=None)}},
        "no_value",
    ),
]


@pytest.mark.parametrize(("kind", "site", "record", "why"), _UNKNOWN)
def test_what_cannot_be_compared_is_unknown_with_its_reason(
    kind: str, site: dict, record: dict, why: str
) -> None:
    part = _one(site, record)
    assert _verdict(part, kind) == why


def test_an_error_on_another_part_leaves_the_kind_compared() -> None:
    part = _one({}, {"entry": {"facts": _facts(errors=["cpu"])}})
    assert _verdict(part, "arch_differs") == "part_error"
    assert _verdict(part, "gpu_vendor_differs") == "agreed"


@pytest.mark.parametrize(
    ("status", "top"),
    [("never", {}), ("measured", {"format": 3}), ("stale", {"login": "x"}), ("measured", None)],
)
def test_without_a_readable_record_every_kind_is_no_record(status: str, top: Any) -> None:
    record = None if top is None else {**_record(), **top}
    report = _report(_site(), record, status)
    part = _part(report)
    assert part["unknown"] == [{"kind": kind, "why": "no_record"} for kind in site_drift.KINDS]
    assert (part["findings"], part["agreed"]) == ([], [])
    assert (report["measured_at"], report["digest"], report["complete_listing"]) == (
        None,
        None,
        False,
    )
    assert (report["flags_changed"], report["targets_changed"]) == (False, False)
    assert report["status"] == status


def test_a_stale_record_is_compared_and_keeps_its_mark() -> None:
    report = _report(_site(), _record(), "stale")
    assert report["status"] == "stale"
    assert _part(report)["agreed"] == list(site_drift.KINDS)


def test_a_format_1_record_compares_the_listing_only() -> None:
    report = _report(_site(), _record(format=1, compute=_GONE))
    part = _part(report)
    assert part["agreed"] == list(_LISTING_KINDS)
    assert [item["why"] for item in part["unknown"]] == ["no_compute_part"] * 2


# ── the measured GPUs ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("gres", "count"),
    [
        (("gpu:x100:4", "gpu:4"), 4),
        (("gpu:x100:4", "gpu:y200:2"), 6),
        (("gpu:x100:4", "gpu:y200:2", "gpu:8"), 8),
        (("gpu",), 1),
        (("gpu:x100",), 1),
        (("mps:8", "gpuless:9"), 0),
        (("gpu:x100:1234567",), 1),
        ((), 0),
    ],
)
def test_a_typed_and_an_untyped_token_are_not_summed(gres: tuple, count: int) -> None:
    assert site_drift._group_gpus(_group(gres=gres)) == count


def test_the_largest_node_group_is_the_measured_count() -> None:
    rows = [_row(node_groups=[_group(gres=("gpu:x100:2",)), _group(gres=("gpu:x100:4", "gpu:4"))])]
    part = _one({"profile": {"gres": "gpu:x100:6"}}, {"rows": rows})
    finding = _finding(part, "gpus_above_node")
    assert (finding["declared"], finding["measured"], finding["node_groups"]) == (6, 4, 2)


def test_two_measured_vendors_serve_the_sorted_first() -> None:
    rows = [{"vendor": "nvidia"}, {"vendor": "amd"}, {"vendor": "<b>other</b>"}, "x"]
    facts = _facts(gpus=rows)
    assert site_drift._measured_vendors(facts) == ["amd", "nvidia"]
    part = _one({"profile": {"gpu_vendor": "nvidia"}}, {"entry": {"facts": facts}})
    assert _verdict(part, "gpu_vendor_differs") == "agreed"


def test_a_listing_of_untyped_gpus_names_no_type() -> None:
    rows = [_row(node_groups=[_group(gres=("gpu:4",))])]
    finding = _finding(_one({}, {"rows": rows}), "gpu_type_not_listed")
    assert (finding["declared"], finding["measured"]) == ("x100", 0)


# ── the declared names ───────────────────────────────────────────────────


def _named_site(step: str, serving: str, kind: str, profiles: dict) -> SimpleNamespace:
    site = _site(step={"partition": step}, scheduler={"kind": kind, "partition": serving})
    site.partition_profiles = profiles
    return site


def test_names_come_from_the_three_lanes_in_declared_order() -> None:
    profiles = {"big-c": _profile(), _P: _profile()}
    site = _named_site(f"{_P}, cpu-b", f"serve-d,{_P}", "slurm-remote", profiles)
    report = _report(site, None, "never")
    lanes = {part["name"]: part["lanes"] for part in report["partitions"]}
    assert list(lanes) == [_P, "cpu-b", "serve-d", "big-c"]
    assert lanes == {
        _P: ["step", "serving", "profile"],
        "cpu-b": ["step"],
        "serve-d": ["serving"],
        "big-c": ["profile"],
    }


@pytest.mark.parametrize("kind", ["slurm", "k8s", ""])
def test_the_serving_name_counts_only_on_the_surveyed_scheduler(kind: str) -> None:
    report = _report(_named_site(_P, "serve-d", kind, {}), None, "never")
    assert [part["name"] for part in report["partitions"]] == [_P]


def test_a_name_outside_the_charset_is_counted_and_never_served() -> None:
    profiles = {7: _profile(), "bad name!": _profile(), "x" * 65: _profile(), "ok-e": _profile()}
    site = _named_site(f"{_P},<script>", "$(id)", "slurm-remote", profiles)
    report = _report(site, None, "never")
    assert [part["name"] for part in report["partitions"]] == [_P, "ok-e"]
    assert (report["names_dropped"], report["partitions_dropped"]) == (5, 0)
    assert "script" not in json.dumps(report) and "$(id)" not in json.dumps(report)


def test_at_most_64_partitions_are_served_in_declared_order() -> None:
    profiles = {f"p{index:03d}": _profile() for index in range(70)}
    report = _report(_named_site(_P, "", "slurm", profiles), _record())
    names = [part["name"] for part in report["partitions"]]
    assert (len(names), names[0], names[-1]) == (64, _P, "p062")
    assert (report["partitions_dropped"], report["names_dropped"]) == (7, 0)


def test_an_unreadable_declaration_serves_no_partition() -> None:
    report = _report(None, _record())
    assert (report["declaration"], report["partitions"], report["site"]) == ("unreadable", [], None)
    assert (report["status"], report["measured_at"], report["complete_listing"]) == (
        "measured",
        _AT,
        True,
    )
    assert (report["flags_changed"], report["targets_changed"]) == (False, False)


def test_a_bare_site_object_declares_nothing() -> None:
    report = _report(SimpleNamespace(), _record())
    assert (report["declaration"], report["partitions"], report["site"]) == ("read", [], None)


# ── what changed since the check-up ──────────────────────────────────────


def test_flags_changed_compares_the_stored_flags_with_todays() -> None:
    site = _site()
    stored = {**execution_flags(site), "single_node": not execution_flags(site)["single_node"]}
    assert _report(site, _record(flags=stored))["flags_changed"] is True
    assert _report(site, _record(flags=execution_flags(site)))["flags_changed"] is False


@pytest.mark.parametrize(
    ("partition", "changed"),
    [(_P, False), (f"{_P},cpu-b", True), ("cpu-b", True)],
)
def test_targets_changed_compares_the_compute_keys_with_todays_targets(
    partition: str, changed: bool
) -> None:
    site = _site(step={"partition": partition})
    assert _report(site, _record())["targets_changed"] is changed


# ── what the report never holds, and what it does not depend on ──────────


def test_the_report_holds_nothing_of_the_lanes_login_or_paths() -> None:
    site = _site(profile={"arch": "aarch64", "gres": "gpu:y200:8", "gpu_vendor": "amd"})
    text = json.dumps(_report(site, _record(rows=[_row(max_time="10:00")])))
    assert [word for word in _PRIVATE if word in text] == []
    assert len(_part(json.loads(text))["findings"]) == 5


def test_the_report_does_not_depend_on_the_records_row_order() -> None:
    groups = [_group(nodes=1, gres=("gpu:y200:2",)), _group(nodes=3)]
    rows = [_row("cpu-b", node_groups=[]), _row(node_groups=groups), _row("zz-f")]
    site = _site(step={"partition": f"{_P},cpu-b"}, profile={"step_max_nodes": 8})
    record = _record(rows=rows, site=site)
    turned = copy.deepcopy(record)
    turned["login"]["partitions"].reverse()
    turned["login"]["partitions"][1]["node_groups"].reverse()
    assert _report(site, turned) == _report(site, record)
    assert _verdict(_part(_report(site, record)), "nodes_above_partition") == "finding"


def test_the_report_changes_neither_the_record_nor_the_site() -> None:
    site, record = _site(), _record()
    before = (copy.deepcopy(record), copy.deepcopy(vars(site.step_executor)))
    _report(site, record)
    assert (record, vars(site.step_executor)) == before


@pytest.mark.parametrize(
    "rows",
    ["x", [None, 3, {"name": 9}], [{"name": _P, "node_groups": "x"}], [_row(node_groups=[None])]],
)
def test_a_listing_of_another_shape_gives_no_finding_on_node_groups(rows: Any) -> None:
    part = _part(_report(_site(), _record(login={"partitions": rows})))
    kinds = {finding["kind"] for finding in part["findings"]}
    assert kinds <= {"partition_not_listed"}
