"""``umrs.server.site_checkup`` (ADR-141 D-2, D-3; ADR-139 D-7).

The survey answer comes from a cluster and is not trusted: every test of
``checked_survey`` hands it something a cluster could print and reads what
the server keeps. The flags are read from real ``SiteConfig`` objects.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest
from umrs.orchestrator.site_config import (
    HpcAccessConfig,
    PartitionProfile,
    SchedulerConfig,
    SiteConfig,
    StepExecutorConfig,
)
from umrs.server import site_checkup as sc
from umrs.server.site_checkup import (
    CheckupError,
    build_record,
    checked_survey,
    execution_flags,
    is_stale,
    run_login_survey,
    survey_is_usable,
)
from umrs.server.step_executor import StepExecutionError

_HOSTILE = [
    "a b",
    "$(reboot)",
    "`id`",
    "<script>",
    "a;b",
    "a\nb",
    "a\x00b",
    "é",
    "",
    "x" * 200,
]
_NOT_TEXT = [None, 7, True, 1.5, ["gpu"], {"name": "gpu"}]
_NOT_A_COUNT = [-1, True, 1.5, "4", None, [4], 2**63]


def _survey() -> dict[str, Any]:
    """The contract's example answer."""
    return {
        "format": 1,
        "collector": "slurm-login/1",
        "scheduler": {"kind": "slurm", "version": "23.02.6"},
        "partitions": [
            {
                "name": "gpu",
                "available": True,
                "max_time": "2-00:00:00",
                "default_time": "01:00:00",
                "node_groups": [
                    {
                        "nodes": 4,
                        "cpus": 64,
                        "memory_mb": 512000,
                        "gres": ["gpu:a100:4"],
                        "features": ["avx512", "ib"],
                    }
                ],
            }
        ],
        "modules": {"system": "lmod", "names": ["gcc/12.2.0"], "dropped": 0},
        "tools": [{"name": "gcc", "kind": "compiler", "version": "gcc (GCC) 12.2.0"}],
        "filesystems": [
            {"role": "workdir_root", "type": "lustre", "total_bytes": 1, "free_bytes": 1}
        ],
        "dropped_rows": 0,
        "errors": [],
    }


def _with(path: list[Any], value: Any) -> dict[str, Any]:
    """The example with the value at *path* replaced."""
    survey = _survey()
    node: Any = survey
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return survey


def _group(survey: dict[str, Any]) -> dict[str, Any]:
    return survey["partitions"][0]["node_groups"][0]


# ── checked_survey: what is kept ──────────────────────────────────────────


@pytest.mark.parametrize("encode", [lambda s: s, json.dumps, lambda s: json.dumps(s).encode()])
def test_the_contract_example_is_kept_unchanged(encode: Any) -> None:
    assert checked_survey(encode(_survey())) == _survey()


def test_the_answer_is_a_new_object() -> None:
    raw = _survey()
    clean = checked_survey(raw)
    _group(clean)["gres"].append("x")
    assert raw == _survey()


def test_unknown_keys_are_left_out_at_every_level_without_a_count() -> None:
    raw = _survey()
    raw["hostname"] = "login1"
    raw["scheduler"]["config_path"] = "/etc/slurm/slurm.conf"
    raw["partitions"][0]["nodelist"] = "node[001-004]"
    _group(raw)["hostnames"] = ["node001"]
    raw["modules"]["path"] = "/opt/modules"
    raw["tools"][0]["path"] = "/usr/bin/gcc"
    raw["filesystems"][0]["mount"] = "/work"
    assert checked_survey(raw) == _survey()


def test_absent_parts_are_empty_and_nothing_is_counted() -> None:
    assert checked_survey({"format": 1}) == {
        "format": 1,
        "collector": "",
        "scheduler": {"kind": "", "version": ""},
        "partitions": [],
        "modules": {"system": "unknown", "names": [], "dropped": 0},
        "tools": [],
        "filesystems": [],
        "dropped_rows": 0,
        "errors": [],
    }


def test_special_time_texts_and_an_absent_time_are_kept() -> None:
    raw = _with(["partitions", 0, "max_time"], "infinite")
    del raw["partitions"][0]["default_time"]
    partition = checked_survey(raw)["partitions"][0]
    assert (partition["max_time"], partition["default_time"]) == ("infinite", "")


def test_the_drops_the_cluster_counted_are_kept_and_added_to() -> None:
    raw = _with(["dropped_rows"], 3)
    raw["partitions"].append("not a row")
    assert checked_survey(raw)["dropped_rows"] == 4


def test_the_errors_are_the_known_parts_each_once_in_a_fixed_order() -> None:
    clean = checked_survey(_with(["errors"], ["tools", "scheduler", "tools", "rm -rf", 7]))
    assert clean["errors"] == ["scheduler", "tools"]
    # The two values outside the set are counted; a repeated name is not.
    assert clean["dropped_rows"] == 2


# ── checked_survey: what is dropped and counted ───────────────────────────


@pytest.mark.parametrize(
    "path",
    [
        ["collector"],
        ["scheduler", "kind"],
        ["scheduler", "version"],
        ["modules", "system"],
    ],
)
@pytest.mark.parametrize("bad", ["a b", "$(reboot)", "`id`", "<x>", "a\nb", 7, ["x"], "x" * 200])
def test_a_bad_single_value_becomes_its_blank_and_is_counted(path: list[Any], bad: Any) -> None:
    clean = checked_survey(_with(path, bad))
    blank = "unknown" if path == ["modules", "system"] else ""
    expected = _with(path, blank)
    expected["dropped_rows"] = 1
    assert clean == expected


def _text_row_cases() -> list[tuple[list[Any], Any]]:
    cases: list[tuple[list[Any], Any]] = []
    text_fields = [
        ["partitions", 0, "name"],
        ["tools", 0, "name"],
        ["tools", 0, "kind"],
        ["filesystems", 0, "role"],
        ["filesystems", 0, "type"],
    ]
    for path in text_fields:
        cases += [(path, bad) for bad in [*_HOSTILE, *_NOT_TEXT]]
    for path in (["partitions", 0, "max_time"], ["partitions", 0, "default_time"]):
        cases += [(path, bad) for bad in ["1 day", "forever", "1" * 21, 60, ["1:00"], "$(x)"]]
    cases += [(["tools", 0, "version"], bad) for bad in ["a<b", "a>b", "`x`", "a\tb", "é", 7]]
    cases += [(["tools", 0, "version"], "v" * 121), (["tools", 0, "kind"], "shell")]
    return cases


def _typed_row_cases() -> list[tuple[list[Any], Any]]:
    cases: list[tuple[list[Any], Any]] = []
    cases += [(["partitions", 0, "available"], bad) for bad in ["yes", 1, 0, None, "true"]]
    for field in ("total_bytes", "free_bytes"):
        cases += [(["filesystems", 0, field], bad) for bad in _NOT_A_COUNT]
    for path in (["partitions", 0], ["tools", 0], ["filesystems", 0]):
        cases += [(path, bad) for bad in ["row", 7, None, ["x"]]]
    return cases


@pytest.mark.parametrize(("path", "bad"), [*_text_row_cases(), *_typed_row_cases()])
def test_a_row_with_a_bad_field_is_dropped_whole_and_counted(path: list[Any], bad: Any) -> None:
    clean = checked_survey(_with(path, bad))
    expected = _with([path[0]], [])
    expected["dropped_rows"] = 1
    assert clean == expected


@pytest.mark.parametrize("field", ["nodes", "cpus", "memory_mb"])
@pytest.mark.parametrize("bad", _NOT_A_COUNT)
def test_a_node_group_with_a_bad_number_is_dropped_and_counted(field: str, bad: Any) -> None:
    clean = checked_survey(_with(["partitions", 0, "node_groups", 0, field], bad))
    assert clean["partitions"][0]["node_groups"] == []
    assert clean["dropped_rows"] == 1


@pytest.mark.parametrize("field", ["gres", "features"])
@pytest.mark.parametrize("bad", [*_HOSTILE, "a/b", "x" * 65, 7, None, ["gpu"]])
def test_a_bad_gres_or_feature_token_is_dropped_and_counted(field: str, bad: Any) -> None:
    raw = _survey()
    _group(raw)[field] = ["ok-1", bad, "ok:2"]
    clean = checked_survey(raw)
    assert _group(clean)[field] == ["ok-1", "ok:2"]
    assert clean["dropped_rows"] == 1


@pytest.mark.parametrize(
    "bad",
    [*_HOSTILE, "/opt/modules/gcc", "-rf", "gcc 12", "m" * 121, 7, None, ["gcc"]],
)
def test_a_bad_module_name_is_dropped_and_counted(bad: Any) -> None:
    clean = checked_survey(_with(["modules", "names"], ["gcc/12.2.0", bad, "openmpi/4.1.5@gcc"]))
    assert clean["modules"]["names"] == ["gcc/12.2.0", "openmpi/4.1.5@gcc"]
    assert (clean["dropped_rows"], clean["modules"]["dropped"]) == (1, 0)


@pytest.mark.parametrize(
    "path",
    [
        ["scheduler"],
        ["partitions"],
        ["partitions", 0, "node_groups"],
        ["partitions", 0, "node_groups", 0, "gres"],
        ["modules"],
        ["modules", "names"],
        ["modules", "dropped"],
        ["tools"],
        ["filesystems"],
        ["errors"],
        ["dropped_rows"],
    ],
)
@pytest.mark.parametrize("bad", ["text", 1.5, True])
def test_a_part_of_the_wrong_type_is_empty_and_counted(path: list[Any], bad: Any) -> None:
    clean = checked_survey(_with(path, bad))
    assert clean["dropped_rows"] == 1
    assert clean["format"] == 1 and set(clean) == set(_survey())


@pytest.mark.parametrize("second_first", [False, True])
def test_a_second_row_of_a_partition_name_is_dropped_and_counted(second_first: bool) -> None:
    raw = _survey()
    other = {**copy.deepcopy(raw["partitions"][0]), "available": False}
    raw["partitions"].insert(0 if second_first else 1, other)
    clean = checked_survey(raw)
    # The row kept does not depend on the order: "available": false sorts first.
    assert clean["partitions"] == [other]
    assert clean["dropped_rows"] == 1


# ── checked_survey: order ─────────────────────────────────────────────────


def _wide_survey() -> dict[str, Any]:
    """The contract's example with at least two items in every list."""
    survey = _survey()
    gpu = survey["partitions"][0]
    gpu["node_groups"].append(
        {"nodes": 2, "cpus": 64, "memory_mb": 256000, "gres": ["gpu:a100:4", "gpu:a100:2"]}
    )
    gpu["node_groups"][1]["features"] = ["ib", "avx2"]
    survey["partitions"].append({**copy.deepcopy(gpu), "name": "cpu", "available": False})
    survey["modules"]["names"] += ["openmpi/4.1.5", "cuda/12.1"]
    survey["tools"] += [
        {"name": "mpicc", "kind": "mpi", "version": "Open MPI 4.1.5"},
        {"name": "cmake", "kind": "build", "version": "3.26.5"},
    ]
    survey["filesystems"].append(
        {"role": "image_archive_dir", "type": "nfs", "total_bytes": 9, "free_bytes": 3}
    )
    survey["errors"] = ["tools", "modules"]
    return survey


def _reversed(value: Any) -> Any:
    """*value* with every list in it, at every depth, in reverse order."""
    if isinstance(value, list):
        return [_reversed(item) for item in reversed(value)]
    if isinstance(value, dict):
        return {key: _reversed(item) for key, item in value.items()}
    return value


def test_the_order_the_cluster_lists_things_in_changes_nothing() -> None:
    forwards = checked_survey(_wide_survey())
    backwards = checked_survey(_reversed(_wide_survey()))
    assert _reversed(_wide_survey()) != _wide_survey()
    assert backwards == forwards
    assert forwards["dropped_rows"] == 0
    flags = dict.fromkeys(sc.FLAG_KEYS, False)
    assert (
        build_record("s", backwards, flags, measured_at="2026-12-29T01:02:03Z")["digest"]
        == build_record("s", forwards, flags, measured_at="2026-12-29T01:02:03Z")["digest"]
    )


def _column(rows: list, key: str) -> list:
    return [row[key] for row in rows]


def test_every_list_is_in_its_own_fixed_order() -> None:
    clean = checked_survey(_reversed(_wide_survey()))
    groups = clean["partitions"][0]["node_groups"]
    assert _column(clean["partitions"], "name") == ["cpu", "gpu"]
    assert _column(groups, "nodes") == [2, 4]
    assert (groups[0]["gres"], groups[0]["features"]) == (
        ["gpu:a100:2", "gpu:a100:4"],
        ["avx2", "ib"],
    )
    assert clean["modules"]["names"] == ["cuda/12.1", "gcc/12.2.0", "openmpi/4.1.5"]
    assert _column(clean["tools"], "name") == ["cmake", "gcc", "mpicc"]
    assert _column(clean["filesystems"], "role") == ["image_archive_dir", "workdir_root"]
    assert clean["errors"] == ["modules", "tools"]


# ── checked_survey: caps ──────────────────────────────────────────────────


def test_partitions_beyond_the_cap_are_dropped_and_counted() -> None:
    row = _survey()["partitions"][0]
    rows = [{**row, "name": f"p{i}"} for i in range(sc.MAX_PARTITIONS + 5)]
    clean = checked_survey(_with(["partitions"], rows))
    assert [p["name"] for p in clean["partitions"]] == sorted(f"p{i}" for i in range(256))
    assert clean["dropped_rows"] == 5


@pytest.mark.parametrize(
    ("path", "item", "cap"),
    [
        (["partitions", 0, "node_groups"], {"nodes": 1, "cpus": 2, "memory_mb": 3}, 64),
        (["partitions", 0, "node_groups", 0, "gres"], "gpu:1", 32),
        (["partitions", 0, "node_groups", 0, "features"], "avx2", 64),
        (["tools"], {"name": "cc", "kind": "compiler", "version": ""}, 64),
        (
            ["filesystems"],
            {"role": "scratch", "type": "xfs", "total_bytes": 2, "free_bytes": 1},
            16,
        ),
    ],
)
def test_a_list_beyond_its_cap_is_cut_and_the_rest_counted(
    path: list[Any], item: Any, cap: int
) -> None:
    clean = checked_survey(_with(path, [copy.deepcopy(item) for _ in range(cap + 3)]))
    node: Any = clean
    for key in path:
        node = node[key]
    assert len(node) == cap
    assert clean["dropped_rows"] == 3


def test_module_names_beyond_the_cap_go_to_the_modules_own_count() -> None:
    names = [f"m/{i}" for i in range(sc.MAX_MODULE_NAMES + 7)]
    raw = _with(["modules", "names"], names)
    raw["modules"]["dropped"] = 2
    clean = checked_survey(raw)
    assert clean["modules"]["names"] == sorted(names)[:4000]
    assert (clean["modules"]["dropped"], clean["dropped_rows"]) == (9, 0)


# ── checked_survey: refusals ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [b"", "not json", b"\xff\xfe", "[]", '"survey"', "null", "7", [], None, 7, "[" * 100000],
)
def test_an_answer_that_is_not_a_json_object_is_refused(raw: Any) -> None:
    with pytest.raises(CheckupError):
        checked_survey(raw)


@pytest.mark.parametrize("version", [None, 0, 2, "1", 1.0, True, [1]])
def test_an_answer_of_another_format_is_refused(version: Any) -> None:
    raw = _with(["format"], version)
    if version is None:
        del raw["format"]
    with pytest.raises(CheckupError, match="format"):
        checked_survey(raw)


def test_the_refusal_of_another_format_does_not_quote_the_answer() -> None:
    with pytest.raises(CheckupError) as caught:
        checked_survey(_with(["format"], 4242424242))
    assert "4242424242" not in str(caught.value)


def test_an_answer_beyond_the_size_limit_is_refused_before_it_is_parsed() -> None:
    padded = json.dumps({**_survey(), "pad": "x" * sc.MAX_SURVEY_BYTES})
    with pytest.raises(CheckupError, match="exceeds"):
        checked_survey(padded.encode())


def test_a_checkup_error_is_a_value_error() -> None:
    assert issubclass(CheckupError, ValueError)


# ── execution_flags ───────────────────────────────────────────────────────

_ALL_FALSE = dict.fromkeys(sc.FLAG_KEYS, False)


def _lane(**over: Any) -> StepExecutorConfig:
    values: dict[str, Any] = {
        "kind": "slurm-remote",
        "remote_enabled": True,
        "partition": "gpu, wide",
        "workdir_root": "/work/steps",
        "helper_path": "/opt/umrs/helper.py",
        "venue_script": "/opt/umrs/venue.sh",
        "image_archive_dir": "/work/images",
        "image": "localhost/umrs-step:0123456789ab",
    }
    return StepExecutorConfig(**{**values, **over})


def _wide(**over: Any) -> PartitionProfile:
    values: dict[str, Any] = {
        "step_max_nodes": 4,
        "step_launchers": ["srun"],
        "step_parallelism": ["tasks"],
        "step_rank_network": "host",
    }
    return PartitionProfile(**{**values, **over})


def _access(*modes: str) -> SchedulerConfig:
    return SchedulerConfig(hpc_access=HpcAccessConfig(modes_allowed=list(modes)))


def _site(step: StepExecutorConfig | None = None, **profiles: PartitionProfile) -> SiteConfig:
    """A site with the whole lane, a login node and service-account runs."""
    return SiteConfig(
        name="s",
        scheduler=_access("service_account"),
        step_executor=step or _lane(),
        partition_profiles=dict(profiles),
        extra={"ssh_target": "svc@login1"},
    )


def test_the_flags_have_exactly_the_seven_keys() -> None:
    assert tuple(execution_flags(None)) == (
        "single_node",
        "arrays",
        "multi_node",
        "mpi",
        "cancel_verification",
        "queue_estimate",
        "accounting_receipt",
    )


def test_no_site_and_a_default_site_have_every_flag_false() -> None:
    assert execution_flags(None) == _ALL_FALSE
    assert execution_flags(SiteConfig()) == _ALL_FALSE


@pytest.mark.parametrize(
    "over",
    [
        {"remote_enabled": False},
        {"remote_enabled": "yes"},
        {"remote_enabled": 1},
        {"image": ""},
        {"image": "registry.example/umrs-step@sha256:" + "a" * 64},
        {"gpu_form": "vulkan"},
        {"gpu_form": ""},
        {"gpu_flag": "gpu"},
        {"gpu_flag": ["gres"]},
        {"cgroups": "off"},
        {"cgroups": "disabled"},
        {"cgroups": "disabled", "pids_limit": 1},
        {"pids_limit": "512"},
        {"kind": "slurm"},
        {"kind": "inproc"},
        {"kind": "podman"},
        {"workdir_root": ""},
        {"helper_path": "helper.py"},
        {"venue_script": ""},
        {"image_archive_dir": "images"},
    ],
)
def test_a_lane_that_is_off_or_incomplete_has_every_flag_false(over: dict[str, Any]) -> None:
    assert execution_flags(_site(_lane(**over), wide=_wide())) == _ALL_FALSE


@pytest.mark.parametrize(
    "extra", [{}, {"ssh_target": ""}, {"ssh_target": "  "}, {"ssh_user": "svc"}]
)
def test_a_site_without_its_login_node_has_every_flag_false(extra: dict[str, Any]) -> None:
    site = _site(wide=_wide())
    site.extra = extra
    assert execution_flags(site) == _ALL_FALSE


@pytest.mark.parametrize(
    "over",
    [
        {"cgroups": "disabled", "pids_limit": 0},
        {"gpu_form": "rocm", "gpu_flag": "gpus"},
        {"gpu_form": "nvidia-devices"},
    ],
)
def test_a_posture_the_executor_accepts_keeps_the_lane(over: dict[str, Any]) -> None:
    assert execution_flags(_site(_lane(**over)))["single_node"] is True


def test_the_lane_takes_its_posture_values_from_the_executor() -> None:
    from umrs.server import slurm_step_executor as sse

    for form in sse.STAGED_GPU_DEVICES:
        for flag in sse.STAGED_GPU_FLAGS:
            lane = _lane(gpu_form=form, gpu_flag=flag)
            assert execution_flags(_site(lane))["single_node"] is True


def test_a_lane_on_one_node_gives_single_node_and_cancel_verification() -> None:
    expected = {**_ALL_FALSE, "single_node": True, "cancel_verification": True}
    assert execution_flags(_site()) == expected
    assert execution_flags(_site(gpu=PartitionProfile())) == expected


def test_a_front_end_site_whose_slurm_steps_go_over_ssh_has_the_lane() -> None:
    site = _site(_lane(kind="slurm"))
    site.scheduler.kind = "slurm-remote"
    assert execution_flags(site)["single_node"] is True


def test_a_lane_partition_that_offers_several_nodes_gives_multi_node() -> None:
    flags = execution_flags(_site(wide=_wide()))
    assert flags == {
        **_ALL_FALSE,
        "single_node": True,
        "multi_node": True,
        "cancel_verification": True,
    }


@pytest.mark.parametrize(
    ("modes", "multi_node"),
    [
        (["service_account"], True),
        (["user_account", "service_account"], True),
        (["user_account"], False),
        ([], False),
        (None, False),
    ],
)
def test_multi_node_and_mpi_need_service_account_runs(
    monkeypatch: pytest.MonkeyPatch, modes: list[str] | None, multi_node: bool
) -> None:
    from umrs.server import staged_rank_script

    pairs = frozenset({("srun", "tasks"), ("srun", "mpi")})
    monkeypatch.setattr(staged_rank_script, "RANK_LAUNCH_MODES", pairs)
    site = _site(wide=_wide(step_parallelism=["tasks", "mpi"]))
    # None: the site declares no hpc_access at all.
    site.scheduler = SchedulerConfig() if modes is None else _access(*modes)
    flags = execution_flags(site)
    assert (flags["multi_node"], flags["mpi"]) == (multi_node, multi_node)
    assert (flags["single_node"], flags["cancel_verification"]) == (True, True)


@pytest.mark.parametrize(
    "over",
    [
        {"step_max_nodes": 1},
        {"step_launchers": []},
        {"step_parallelism": []},
        {"step_rank_network": "none"},
        {"step_launchers": ["mpirun"]},
        {"step_parallelism": ["mpi"]},
    ],
)
def test_a_profile_that_offers_less_than_the_lane_starts_gives_no_multi_node(
    over: dict[str, Any],
) -> None:
    flags = execution_flags(_site(wide=_wide(**over)))
    assert (flags["single_node"], flags["multi_node"], flags["mpi"]) == (True, False, False)


def test_a_profile_of_a_partition_outside_the_lane_gives_no_multi_node() -> None:
    assert execution_flags(_site(other=_wide()))["multi_node"] is False


def test_mpi_is_false_while_the_rank_script_starts_no_mpi_pair() -> None:
    profile = _wide(step_launchers=["srun", "mpirun"], step_parallelism=["tasks", "mpi"])
    flags = execution_flags(_site(wide=profile))
    assert (flags["multi_node"], flags["mpi"]) == (True, False)


def test_mpi_follows_the_rank_script_once_it_starts_an_mpi_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from umrs.server import staged_rank_script

    modes = frozenset({("srun", "tasks"), ("srun", "mpi")})
    monkeypatch.setattr(staged_rank_script, "RANK_LAUNCH_MODES", modes)
    profile = _wide(step_parallelism=["mpi"])
    assert execution_flags(_site(wide=profile))["mpi"] is True
    assert execution_flags(_site(wide=_wide()))["mpi"] is False


def test_no_multi_node_when_the_remote_lane_renders_no_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from umrs.server import step_trust

    monkeypatch.setattr(step_trust, "TOPOLOGY_LANES", frozenset())
    flags = execution_flags(_site(wide=_wide()))
    assert (flags["single_node"], flags["multi_node"]) == (True, False)


# ── build_record ──────────────────────────────────────────────────────────

_FLAGS = {**_ALL_FALSE, "single_node": True}
_AT = "2026-12-29T01:02:03Z"


def test_the_record_has_the_contract_shape_and_keeps_measured_at() -> None:
    record = build_record("site-a", _survey(), _FLAGS, measured_at=_AT)
    login = {k: v for k, v in _survey().items() if k not in ("format", "collector")}
    assert record == {
        "format": 2,
        "site": "site-a",
        "measured_at": _AT,
        "collector": "slurm-login/1",
        "digest": record["digest"],
        "login": login,
        "flags": _FLAGS,
        "compute": {},
    }
    assert record["digest"].startswith("sha256:") and len(record["digest"]) == 71
    json.dumps(record)


def test_the_record_holds_the_compute_part_it_is_given() -> None:
    entry = {
        "state": "pending",
        "reason": "",
        "measured_at": None,
        "collector": None,
        "facts": None,
        "node_groups": 0,
        "last_attempt": None,
    }
    record = build_record("site-a", _survey(), _FLAGS, measured_at=_AT, compute={"gpu": entry})
    bare = build_record("site-a", _survey(), _FLAGS, measured_at=_AT)
    assert (record["format"], record["compute"]) == (2, {"gpu": entry})
    assert record["digest"] != bare["digest"]


def test_the_digest_does_not_depend_on_key_order_site_or_time() -> None:
    survey = _survey()
    backwards = {key: survey[key] for key in reversed(list(survey))}
    backwards["scheduler"] = {"version": "23.02.6", "kind": "slurm"}
    flags = {key: _FLAGS[key] for key in reversed(list(_FLAGS))}
    first = build_record("site-a", survey, _FLAGS, measured_at=_AT)
    second = build_record("site-b", backwards, flags, measured_at="2027-01-01T00:00:00Z")
    assert first["digest"] == second["digest"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (["scheduler", "version"], "23.02.7"),
        (["partitions", 0, "available"], False),
        (["partitions", 0, "max_time"], "infinite"),
        (["partitions", 0, "node_groups", 0, "nodes"], 5),
        (["partitions", 0, "node_groups", 0, "gres"], ["gpu:a100:8"]),
        (["modules", "names"], ["gcc/13.1.0"]),
        (["tools", 0, "version"], "gcc (GCC) 13.1.0"),
        (["filesystems", 0, "free_bytes"], 0),
        (["dropped_rows"], 1),
        (["errors"], ["modules"]),
    ],
)
def test_the_digest_changes_with_any_measured_value(path: list[Any], value: Any) -> None:
    base = build_record("s", _survey(), _FLAGS, measured_at=_AT)
    changed = build_record("s", _with(path, value), _FLAGS, measured_at=_AT)
    assert changed["digest"] != base["digest"]


@pytest.mark.parametrize("flag", sc.FLAG_KEYS)
def test_the_digest_changes_with_any_flag(flag: str) -> None:
    base = build_record("s", _survey(), _FLAGS, measured_at=_AT)
    flipped = {**_FLAGS, flag: not _FLAGS[flag]}
    assert build_record("s", _survey(), flipped, measured_at=_AT)["digest"] != base["digest"]


# ── run_login_survey ──────────────────────────────────────────────────────


class _Executor:
    workdir_root = "/work/steps"

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _checked(self, *args: Any, **kw: Any) -> bytes:
        self.calls.append((args, kw))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_the_survey_is_one_fixed_helper_call_and_its_answer_is_checked() -> None:
    raw = {**_survey(), "hostname": "login1"}
    executor = _Executor(json.dumps(raw).encode())
    assert run_login_survey(executor) == _survey()
    assert executor.calls == [(("survey", "/work/steps"), {"timeout": 180})]


def test_a_helper_failure_is_a_fixed_text_and_its_message_goes_to_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    argv = "ssh -i /home/x/.ssh/key svc@login1 helper survey: timed out after 180s"
    failure = StepExecutionError("worker", argv)
    caplog.set_level(logging.WARNING, logger=sc.__name__)
    with pytest.raises(CheckupError) as caught:
        run_login_survey(_Executor(failure))
    assert str(caught.value) == "the login node did not answer the survey"
    for part in ("-i", "/home/x/.ssh/key", "svc", "login1", "ssh ", "180"):
        assert part not in str(caught.value)
    assert caught.value.__cause__ is failure
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "/home/x/.ssh/key svc@login1" in caplog.text


def test_an_answer_that_is_not_a_survey_is_a_checkup_error() -> None:
    with pytest.raises(CheckupError) as caught:
        run_login_survey(_Executor(b"Welcome to login1\n"))
    assert "login1" not in str(caught.value) and "Welcome" not in str(caught.value)


# ── survey_is_usable ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("errors", "usable"),
    [
        ([], True),
        (["modules", "tools", "filesystems", "scheduler"], True),
        (["partitions"], False),
        (["scheduler", "partitions", "modules"], False),
    ],
)
def test_a_survey_that_could_not_measure_the_partitions_is_not_usable(
    errors: list[str], usable: bool
) -> None:
    assert survey_is_usable(checked_survey(_with(["errors"], errors))) is usable


# ── is_stale ──────────────────────────────────────────────────────────────

_NOW = 1798506123.0  # 2026-12-29T01:02:03Z
_DAY = 86400.0


@pytest.mark.parametrize("max_age_days", [0, 0.0, -1])
def test_without_an_age_limit_nothing_is_stale(max_age_days: float) -> None:
    for record in ({"measured_at": "1999-01-01T00:00:00Z"}, {"measured_at": "soon"}, {}):
        assert is_stale(record, now=_NOW, max_age_days=max_age_days) is False


@pytest.mark.parametrize(
    ("age_seconds", "stale"),
    [(0, False), (7 * _DAY - 1, False), (7 * _DAY, False), (7 * _DAY + 1, True), (-_DAY, False)],
)
def test_a_record_is_stale_once_it_is_older_than_the_limit(age_seconds: float, stale: bool) -> None:
    record = {"measured_at": _AT}
    assert is_stale(record, now=_NOW + age_seconds, max_age_days=7) is stale


def test_an_offset_time_is_read_as_the_same_moment() -> None:
    record = {"measured_at": "2026-12-29T10:02:03+09:00"}
    assert is_stale(record, now=_NOW + _DAY - 1, max_age_days=1) is False
    assert is_stale(record, now=_NOW + _DAY + 1, max_age_days=1) is True


@pytest.mark.parametrize(
    "measured_at",
    [None, "", "yesterday", 1798506123, "2026-12-29T01:02:03", ["2026-12-29T01:02:03Z"]],
)
def test_an_unreadable_measured_at_is_stale(measured_at: Any) -> None:
    record = {"measured_at": measured_at}
    assert is_stale(record, now=_NOW, max_age_days=365) is True
    assert is_stale({}, now=_NOW, max_age_days=365) is True
    assert is_stale(None, now=_NOW, max_age_days=365) is True  # type: ignore[arg-type]
