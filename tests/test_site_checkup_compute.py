"""The compute-node part of ``umrs.server.site_checkup`` (ADR-141 D-1 to D-3).

A compute node's reply comes from the cluster and is not trusted: every test
of ``checked_compute_survey`` hands it a literal reply a node could write and
reads what the server keeps. The targets are read from real ``SiteConfig``
objects and compared with what the step lane's own renderer asks Slurm for.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

import pytest
from test_site_checkup import _access, _lane, _site
from umrs.orchestrator import partition_choice as pc
from umrs.orchestrator.site_config import PartitionProfile, SiteConfig
from umrs.server import site_checkup as sc
from umrs.server import slurm_step_executor as sse
from umrs.server.site_checkup import (
    CheckupError,
    ComputeTarget,
    NoUsablePython,
    build_record,
    checked_compute_survey,
    compute_targets,
    execution_flags,
    initial_compute,
    is_stale,
    not_measured_from,
    record_digest,
    utc_text,
    with_measured,
    with_not_measured,
)

_PLANTED = "planted-reply-text"
_HOSTILE = ["/home/alice", "node17;id", "a\nb", "$(id)", "x" * 200, 7, True, ["x"], {"a": 1}]
_NOT_A_COUNT = [-1, True, 1.5, "4", [4], 2**63]


def _reply() -> dict[str, Any]:
    """The contract's example reply."""
    return {
        "format": 1,
        "collector": "slurm-node/1",
        "cpu": {
            "arch": "x86_64",
            "model": "AMD EPYC 7742 64-Core Processor",
            "sockets": 2,
            "cores": 128,
            "threads": 256,
            "isa": ["avx", "avx2", "fma", "sse4_2"],
        },
        "memory": {"total_bytes": 1081722347520},
        "gpus": [
            {
                "vendor": "nvidia",
                "model": "NVIDIA A100-SXM4-80GB",
                "memory_bytes": 85899345920,
                "driver": "550.54.15",
                "count": 8,
            }
        ],
        "gpu_devices": 8,
        "interconnect": [
            {"kind": "ethernet", "driver": "", "rate_gbps": 10, "ports": 1},
            {"kind": "infiniband", "driver": "mlx5", "rate_gbps": 200, "ports": 2},
        ],
        "scratch": [
            {"role": "tmp", "type": "xfs", "total_bytes": 960000000000, "free_bytes": 900000000000}
        ],
        "dropped_rows": 0,
        "errors": [],
    }


def _with(path: list[Any], value: Any) -> dict[str, Any]:
    """The example with the value at *path* replaced."""
    reply = _reply()
    node: Any = reply
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return reply


def _at(answer: dict[str, Any], path: list[Any]) -> Any:
    node: Any = answer
    for key in path:
        node = node[key]
    return node


# ── checked_compute_survey: what is kept ──────────────────────────────────


@pytest.mark.parametrize("encode", [lambda r: r, json.dumps, lambda r: json.dumps(r).encode()])
def test_the_contract_example_is_kept_unchanged(encode: Any) -> None:
    assert checked_compute_survey(encode(_reply())) == _reply()


def test_unknown_keys_are_left_out_at_every_level_without_a_count() -> None:
    reply = _reply()
    reply["hostname"] = "node17"
    reply["cpu"]["serial"] = "0001"
    reply["gpus"][0]["uuid"] = "GPU-1"
    reply["interconnect"][1]["device"] = "ibp94s0f0"
    reply["scratch"][0]["mount"] = "/tmp"
    assert checked_compute_survey(reply) == _reply()


def test_absent_parts_are_blank_and_nothing_is_counted() -> None:
    assert checked_compute_survey({"format": 1}) == {
        "format": 1,
        "collector": "",
        "cpu": {"arch": "", "model": "", "sockets": 0, "cores": 0, "threads": 0, "isa": []},
        "memory": {"total_bytes": 0},
        "gpus": [],
        "gpu_devices": 0,
        "interconnect": [],
        "scratch": [],
        "dropped_rows": 0,
        "errors": [],
    }


def test_the_drops_the_node_counted_are_kept_and_added_to() -> None:
    reply = _with(["dropped_rows"], 3)
    reply["cpu"]["arch"] = "X86/64"
    assert checked_compute_survey(reply)["dropped_rows"] == 4


def test_the_errors_are_the_known_parts_each_once_in_a_fixed_order() -> None:
    clean = checked_compute_survey(_with(["errors"], ["scratch", "disk", "cpu", "cpu", 7]))
    assert (clean["errors"], clean["dropped_rows"]) == (["cpu", "scratch"], 2)


# ── checked_compute_survey: blanking and dropping ─────────────────────────


def _blank_cases() -> list[tuple[list[Any], Any, Any]]:
    """(path, bad value, what the server keeps in its place)."""
    text = [["collector"], ["cpu", "arch"], ["cpu", "model"], ["gpus", 0, "driver"]]
    count = [
        ["cpu", "sockets"],
        ["cpu", "cores"],
        ["cpu", "threads"],
        ["memory", "total_bytes"],
        ["gpus", 0, "memory_bytes"],
        ["gpu_devices"],
    ]
    cases: list[tuple[list[Any], Any, Any]] = [(path, bad, "") for path in text for bad in _HOSTILE]
    cases += [(path, bad, 0) for path in count for bad in _NOT_A_COUNT]
    cases += [(["gpus", 0, "memory_bytes"], "[N/A]", 0), (["cpu", "arch"], "X86_64", "")]
    return cases


@pytest.mark.parametrize(("path", "bad", "blank"), _blank_cases())
def test_a_bad_single_value_becomes_its_blank_and_is_counted(
    path: list[Any], bad: Any, blank: Any
) -> None:
    clean = checked_compute_survey(_with(path, bad))
    expected = _with(path, blank)
    expected["dropped_rows"] = 1
    assert clean == expected


@pytest.mark.parametrize("bad", ["ibp94s0f0", "mlx5_core", "MLX5", 7, ["mlx5"]])
def test_an_interconnect_driver_outside_the_list_becomes_other_and_is_counted(bad: Any) -> None:
    clean = checked_compute_survey(_with(["interconnect", 1, "driver"], bad))
    assert (clean["interconnect"][1]["driver"], clean["dropped_rows"]) == ("other", 1)


@pytest.mark.parametrize("driver", sc.INTERCONNECT_DRIVERS)
def test_every_listed_interconnect_driver_is_kept(driver: str) -> None:
    clean = checked_compute_survey(_with(["interconnect", 1, "driver"], driver))
    assert (clean["interconnect"][1]["driver"], clean["dropped_rows"]) == (driver, 0)


_NOT_A_ROW = ["x", 7]
#: Row field -> the values that drop its row.
_BAD_ROW_VALUES: dict[tuple[Any, ...], list[Any]] = {
    ("gpus", 0, "model"): [*_HOSTILE, ""],
    ("gpus", 0, "vendor"): ["intel", "NVIDIA", None, 7],
    ("gpus", 0, "count"): [*_NOT_A_COUNT, 0, None],
    ("interconnect", 1, "kind"): ["ib", "ibp94s0f0", None, 7],
    ("interconnect", 1, "rate_gbps"): [*_NOT_A_COUNT, None],
    ("interconnect", 1, "ports"): [*_NOT_A_COUNT, 0, None],
    ("scratch", 0, "role"): ["job_tmp", "/tmp", None, 7],
    ("scratch", 0, "type"): ["XFS", "a/b", None, 7],
    ("scratch", 0, "total_bytes"): [*_NOT_A_COUNT, None],
    ("scratch", 0, "free_bytes"): [*_NOT_A_COUNT, None],
    ("gpus", 0): _NOT_A_ROW,
    ("interconnect", 0): _NOT_A_ROW,
    ("scratch", 0): _NOT_A_ROW,
}


def _row_cases() -> list[tuple[list[Any], Any]]:
    return [(list(path), bad) for path, values in _BAD_ROW_VALUES.items() for bad in values]


@pytest.mark.parametrize(("path", "bad"), _row_cases())
def test_a_row_with_a_bad_field_is_dropped_whole_and_counted(path: list[Any], bad: Any) -> None:
    clean = checked_compute_survey(_with(path, bad))
    expected = _reply()
    del expected[path[0]][path[1]]
    expected["dropped_rows"] = 1
    assert clean == expected


def test_an_instruction_set_name_outside_the_list_is_dropped_and_counted() -> None:
    names = ["sve", "avx2", "hypervisor", "avx2", 7, "/proc/cpuinfo"]
    clean = checked_compute_survey(_with(["cpu", "isa"], names))
    assert (clean["cpu"]["isa"], clean["dropped_rows"]) == (["avx2", "sve"], 3)


def test_every_listed_instruction_set_name_is_kept() -> None:
    clean = checked_compute_survey(_with(["cpu", "isa"], list(sc.ISA_FLAGS)))
    assert (clean["cpu"]["isa"], clean["dropped_rows"]) == (sorted(sc.ISA_FLAGS), 0)


@pytest.mark.parametrize(
    ("path", "blank"),
    [
        (["cpu"], {"arch": "", "model": "", "sockets": 0, "cores": 0, "threads": 0, "isa": []}),
        (["cpu", "isa"], []),
        (["memory"], {"total_bytes": 0}),
        (["gpus"], []),
        (["interconnect"], []),
        (["scratch"], []),
        (["errors"], []),
    ],
)
@pytest.mark.parametrize("bad", ["x", 7, True])
def test_a_part_of_the_wrong_type_is_blank_and_counted(
    path: list[Any], blank: Any, bad: Any
) -> None:
    clean = checked_compute_survey(_with(path, bad))
    assert (_at(clean, path), clean["dropped_rows"]) == (blank, 1)


def test_the_order_the_node_lists_its_rows_in_changes_nothing() -> None:
    reply = _reply()
    reply["gpus"].append({**reply["gpus"][0], "model": "NVIDIA A100-PCIE-40GB", "count": 1})
    turned = copy.deepcopy(reply)
    for key in ("gpus", "interconnect"):
        turned[key].reverse()
    turned["cpu"]["isa"].reverse()
    clean = checked_compute_survey(turned)
    assert clean == checked_compute_survey(reply)
    assert [row["model"] for row in clean["gpus"]] == [
        "NVIDIA A100-PCIE-40GB",
        "NVIDIA A100-SXM4-80GB",
    ]


# ── checked_compute_survey: caps ──────────────────────────────────────────


def _gpu_rows(count: int) -> list[dict[str, Any]]:
    return [{**_reply()["gpus"][0], "model": f"model-{n:02d}"} for n in range(count)]


def _link_rows(count: int) -> list[dict[str, Any]]:
    return [{**_reply()["interconnect"][1], "rate_gbps": n} for n in range(count)]


@pytest.mark.parametrize(
    ("path", "rows", "kept"),
    [
        (["gpus"], _gpu_rows(19), 16),
        (["interconnect"], _link_rows(19), 16),
        (["scratch"], [_reply()["scratch"][0]] * 4, 1),
        (["cpu", "isa"], ["avx"] * 22, 1),
        (["errors"], ["cpu"] * 8, 1),
    ],
)
def test_a_list_beyond_its_cap_is_cut_and_the_rest_counted(
    path: list[Any], rows: list[Any], kept: int
) -> None:
    clean = checked_compute_survey(_with(path, rows))
    cap = {"gpus": 16, "interconnect": 16, "scratch": 1, "isa": 19, "errors": 6}[path[-1]]
    assert (len(_at(clean, path)), clean["dropped_rows"]) == (kept, len(rows) - cap)


def test_the_caps_are_the_contract_values() -> None:
    caps = (sc.MAX_COMPUTE_BYTES, sc.MAX_COMPUTE_TARGETS, sc.MAX_GPU_ROWS, sc.MAX_INTERCONNECT_ROWS)
    assert caps == (65536, 16, 16, 16)
    assert (sc.COMPUTE_FORMAT, sc.RECORD_FORMAT) == (1, 2)
    assert sc.COMPUTE_PARTS == ("cpu", "memory", "gpus", "interconnect", "scratch", "isolation")


# ── checked_compute_survey: refusals ──────────────────────────────────────


def _refused(raw: Any) -> str:
    with pytest.raises(CheckupError) as caught:
        checked_compute_survey(raw)
    return str(caught.value)


@pytest.mark.parametrize(
    "raw",
    [b"", _PLANTED, b"\xff\xfe", f'["{_PLANTED}"]', f'"{_PLANTED}"', "null", "7", [], None, 7],
)
def test_a_reply_that_is_not_a_json_object_is_refused_with_a_fixed_text(raw: Any) -> None:
    assert _refused(raw) in (
        "the compute survey answer is not JSON",
        "the compute survey answer is not a JSON object",
    )


@pytest.mark.parametrize("version", [None, 0, 2, "1", 1.0, True, [1], _PLANTED, 4242424242])
def test_a_reply_of_another_format_is_refused_with_a_fixed_text(version: Any) -> None:
    assert _refused(_with(["format"], version)) in (
        "the compute survey answer names no format",
        "the compute survey answer is not of the format this server reads (1)",
    )


def test_a_reply_without_a_format_is_refused() -> None:
    reply = _reply()
    del reply["format"]
    assert _refused(reply) == "the compute survey answer names no format"


@pytest.mark.parametrize("encode", [str, str.encode])
def test_a_reply_beyond_the_size_limit_is_refused_before_it_is_parsed(encode: Any) -> None:
    padded = json.dumps({**_reply(), "pad": _PLANTED * 4000})
    assert _refused(encode(padded)) == "the compute survey answer exceeds 65536 bytes"


def test_the_size_limit_of_a_text_reply_counts_its_utf8_bytes() -> None:
    # 40000 two-byte characters: under the limit as characters, over it as
    # the bytes the node wrote.
    padded = json.dumps({**_reply(), "pad": "\u00e9" * 40000}, ensure_ascii=False)
    sizes = (len(padded) < sc.MAX_COMPUTE_BYTES, len(padded.encode()) > sc.MAX_COMPUTE_BYTES)
    assert sizes == (True, True)
    assert _refused(padded) == "the compute survey answer exceeds 65536 bytes"


def test_a_text_reply_with_a_lone_surrogate_is_sized_without_an_encoding_error() -> None:
    reply = json.dumps(_reply())[:-1] + ', "pad": "\udc80"}'
    assert checked_compute_survey(reply) == _reply()


def test_a_reply_of_the_size_limit_is_read() -> None:
    reply = json.dumps(_reply())
    padded = reply + " " * (sc.MAX_COMPUTE_BYTES - len(reply))
    assert checked_compute_survey(padded) == _reply()


def test_the_job_scripts_own_reply_says_the_node_has_no_usable_python() -> None:
    wrapper = '{"collector":"slurm-node/1","errors":["python"],"format":1}'
    with pytest.raises(NoUsablePython) as caught:
        checked_compute_survey(wrapper)
    assert str(caught.value) == "the compute node has no Python the survey runs under"
    assert issubclass(NoUsablePython, CheckupError)


def test_no_usable_python_is_raised_before_any_part_is_read(monkeypatch: Any) -> None:
    def never(*_args: Any) -> Any:
        raise AssertionError("a part was read")

    for name in ("_cpu", "_memory", "_rows", "_field", "_reported"):
        monkeypatch.setattr(sc, name, never)
    reply = _with(["errors"], ["cpu", "python"])
    reply["cpu"] = _PLANTED
    with pytest.raises(NoUsablePython) as caught:
        checked_compute_survey(reply)
    assert _PLANTED not in str(caught.value)


@pytest.mark.parametrize("version", [2, None])
def test_a_reply_of_another_format_is_refused_also_when_it_names_python(version: Any) -> None:
    with pytest.raises(CheckupError) as caught:
        checked_compute_survey({"format": version, "errors": ["python"]})
    assert not isinstance(caught.value, NoUsablePython)


@pytest.mark.parametrize("errors", ["python", {"python": 1}, [["python"]], ["Python"], None])
def test_only_the_name_python_in_the_error_list_means_no_python(errors: Any) -> None:
    assert checked_compute_survey(_with(["errors"], errors))["errors"] == []


# ── compute_targets ───────────────────────────────────────────────────────


def _login(**available: bool) -> dict[str, Any]:
    """A checked login survey that lists these partitions."""
    rows = [{"name": name, "available": up} for name, up in available.items()]
    return {"partitions": rows}


_BOTH = _login(gpu=True, wide=True)


def _target(**over: Any) -> ComputeTarget:
    values: dict[str, Any] = {
        "partition": "gpu",
        "index": 0,
        "cpus": 8,
        "account": "",
        "gres": "gpu:1",
        "gpus": 0,
        "exclusive": False,
        "refusal": "",
    }
    return ComputeTarget(**{**values, **over})


def test_the_targets_are_the_declared_partitions_in_declared_order() -> None:
    site = _site(_lane(partition="wide, gpu", cpus=4, account="proj-a"))
    assert compute_targets(site, _BOTH) == [
        _target(partition="wide", index=0, cpus=4, account="proj-a"),
        _target(partition="gpu", index=1, cpus=4, account="proj-a"),
    ]


def test_a_partition_that_was_only_measured_is_never_a_target() -> None:
    survey = _login(gpu=True, wide=True, extra=True, debug=True)
    names = [target.partition for target in compute_targets(_site(), survey)]
    assert names == ["gpu", "wide"]


def test_a_declared_name_outside_the_charset_is_no_target(caplog: Any) -> None:
    site = _site(_lane(partition="gpu, -x, a b, $(id), wide, " + "p" * 65))
    with caplog.at_level(logging.WARNING, logger=sc.logger.name):
        targets = compute_targets(site, _BOTH)
    assert [(target.partition, target.index) for target in targets] == [("gpu", 0), ("wide", 1)]
    assert len(caplog.records) == 4


def test_a_partition_declared_twice_is_one_target() -> None:
    targets = compute_targets(_site(_lane(partition="gpu,wide,gpu")), _BOTH)
    assert [target.partition for target in targets] == ["gpu", "wide"]


def test_only_the_first_sixteen_declared_partitions_are_targets() -> None:
    names = [f"p{n:02d}" for n in range(20)]
    site = _site(_lane(partition=",".join(names)))
    targets = compute_targets(site, _login(**dict.fromkeys(names, True)))
    assert [target.partition for target in targets] == names[:16]
    assert [target.index for target in targets] == list(range(16))


@pytest.mark.parametrize(
    "site",
    [
        SiteConfig(
            name="s",
            scheduler=_access("user_account"),
            step_executor=_lane(),
            extra={"ssh_target": "svc@login1"},
        ),
        SiteConfig(name="s", step_executor=_lane(), extra={"ssh_target": "svc@login1"}),
        _site(_lane(remote_enabled=False)),
        _site(_lane(kind="inproc")),
        _site(_lane(helper_path="")),
    ],
    ids=["own-account-only", "no-access-mode", "lane-off", "another-kind", "no-helper"],
)
def test_without_service_account_runs_or_the_lane_every_target_is_identity(site: Any) -> None:
    targets = compute_targets(site, _BOTH)
    assert [(t.partition, t.refusal) for t in targets] == [
        ("gpu", "identity"),
        ("wide", "identity"),
    ]


def test_no_site_and_a_site_without_a_step_partition_have_no_target() -> None:
    assert compute_targets(None, _BOTH) == []
    assert compute_targets(_site(_lane(partition="")), _BOTH) == []


@pytest.mark.parametrize(
    "survey",
    [_login(wide=True), _login(gpu=False, wide=True), {"partitions": []}, {}],
    ids=["not-listed", "listed-down", "no-partitions", "no-part"],
)
def test_a_partition_the_login_survey_lacks_or_lists_down_is_unavailable(survey: Any) -> None:
    target = compute_targets(_site(), survey)[0]
    assert (target.partition, target.refusal) == ("gpu", "unavailable")


def _ask(step: dict[str, Any], profile: PartitionProfile | None) -> tuple[str, int, bool, str]:
    """What the target of partition ``gpu`` asks at a site with this lane
    and this profile."""
    profiles = {} if profile is None else {"gpu": profile}
    target = compute_targets(_site(_lane(**step), **profiles), _BOTH)[0]
    return target.gres, target.gpus, target.exclusive, target.refusal


_STYLES = [
    ({}, PartitionProfile(gpu_request="none"), ("", 0, False, "")),
    ({}, PartitionProfile(gpu_request="none", gres="gpu:2"), ("", 0, False, "")),
    ({}, PartitionProfile(gpu_vendor="none"), ("", 0, False, "")),
    ({}, PartitionProfile(gpu_vendor="none", gpu_request="gres", gres="gpu:2"), ("", 0, False, "")),
    (
        {},
        PartitionProfile(gpu_request="gres", gres="gpu:PRO6000-96GB:2"),
        ("gpu:PRO6000-96GB:2", 0, False, ""),
    ),
    ({"gpus": 0}, PartitionProfile(gpu_request="gres", gres="gpu:2"), ("gpu:2", 0, False, "")),
    ({"gpu": False}, PartitionProfile(gpu_request="gres", gres="gpu:2"), ("", 0, False, "")),
    ({"gpu": False}, PartitionProfile(gpu_request="gres", gpus=4), ("", 0, False, "")),
    ({"gpu": False}, PartitionProfile(gpu_request="gres", gres=":gpu"), ("", 0, False, "")),
    ({"gpus": 4}, PartitionProfile(gpu_request="gres", gpus=4), ("gpu:1", 0, False, "")),
    ({"gpus": 4}, PartitionProfile(gpu_request="gres", gpus=0), ("gpu:1", 0, False, "")),
    ({"gpus": 0}, PartitionProfile(gpu_request="gres", gpus=4), ("", 0, False, "")),
    ({"gpus": True}, PartitionProfile(gpu_request="gres"), ("", 0, False, "")),
    ({"gpus": 4}, PartitionProfile(), ("gpu:1", 0, False, "")),
    ({"gpus": 4}, None, ("gpu:1", 0, False, "")),
    ({"gpus": 4, "gpu_flag": "gpus"}, PartitionProfile(), ("", 1, False, "")),
    ({"gpus": 4, "gpu_flag": "gpus"}, None, ("", 1, False, "")),
    ({"gpu": False}, PartitionProfile(), ("", 0, False, "")),
    ({"gpus": 0}, PartitionProfile(gpus=2), ("", 0, False, "")),
    ({"gpus": 0, "gpu_flag": "gpus"}, None, ("", 0, False, "")),
    ({}, PartitionProfile(gpu_request="none", exclusive=True), ("", 0, True, "")),
    ({}, PartitionProfile(exclusive=True), ("gpu:1", 0, True, "")),
    ({}, PartitionProfile(gpu_request="gres", gres="gpu:a100;id"), ("", 0, False, "refused")),
    ({}, PartitionProfile(gpu_request="gres", gres=":gpu"), ("", 0, False, "refused")),
    ({}, PartitionProfile(gpu_request="gpus"), ("", 0, False, "refused")),
]


@pytest.mark.parametrize(("step", "profile", "expected"), _STYLES)
def test_the_gpu_request_follows_the_profile_style(
    step: dict[str, Any], profile: PartitionProfile | None, expected: tuple[str, int, bool, str]
) -> None:
    assert _ask(step, profile) == expected


def _lane_lines(step: dict[str, Any], profile: PartitionProfile | None) -> list[str]:
    """The GPU and exclusive lines the step lane's own renderer writes for a
    step that needs a GPU on a partition with this profile, built from the
    site's values the way ``RemoteSlurmStepExecutor._job_script`` does."""
    lane = _lane(**step)
    job = sse.StagedJob(
        workdir="/work/steps/w",
        job_name="umrs-step-a",
        attempt=1,
        run_tag="run-a",
        partition="gpu",
        account="",
        cpus=lane.cpus,
        memory="",
        time_limit="00:02:00",
        gres_gpus=lane.gpus,
        image=lane.image,
        image_archive_dir=lane.image_archive_dir,
        venue_script=lane.venue_script,
        needs_gpu=bool(lane.gpu),
        gpu_request=pc.gpu_request_style(profile),
        gres=str(getattr(profile, "gres", "") or ""),
        gpu_flag=lane.gpu_flag,
        exclusive=bool(getattr(profile, "exclusive", False)),
    )
    return sse._staged_gpu_request_lines(job)


def _survey_lines(step: dict[str, Any], profile: PartitionProfile | None) -> list[str]:
    """The same lines as the helper's template writes them for the target."""
    gres, gpus, exclusive, _refusal = _ask(step, profile)
    lines = [f"#SBATCH --gres={gres}"] if gres else []
    lines += [f"#SBATCH --gpus={gpus}"] if gpus else []
    return lines + (["#SBATCH --exclusive"] if exclusive else [])


@pytest.mark.parametrize(
    ("step", "profile"),
    [
        ({"gpus": 1}, PartitionProfile(gpu_request="none")),
        ({"gpus": 1}, PartitionProfile(gpu_request="gres", gres="gpu:PRO6000-96GB:2")),
        ({"gpus": 1}, PartitionProfile(gpu_request="gres", gres="gpu:2", exclusive=True)),
        ({"gpus": 1}, PartitionProfile(gpu_request="gres")),
        ({"gpus": 1}, PartitionProfile()),
        ({"gpus": 1}, None),
        ({"gpus": 1, "gpu_flag": "gpus"}, PartitionProfile()),
        ({"gpus": 1, "gpu_flag": "gpus"}, None),
        ({"gpus": 1, "gpu_flag": "gpus"}, PartitionProfile(gpu_request="gres", gres="gpu:2")),
        ({"gpus": 1, "gpu": False}, PartitionProfile()),
        ({"gpus": 0}, PartitionProfile()),
        ({"gpus": 0, "gpu_flag": "gpus"}, None),
        ({"gpus": 1}, PartitionProfile(exclusive=True)),
        ({"gpus": 1}, PartitionProfile(gpu_request="none", exclusive=True)),
        # The profile's own count and the lane's disagree about zero: the
        # lane's count decides.
        ({"gpus": 1}, PartitionProfile(gpu_request="gres", gpus=0)),
        ({"gpus": 0}, PartitionProfile(gpu_request="gres", gpus=1)),
        ({"gpus": 0}, PartitionProfile(gpu_request="gres", gres="gpu:2")),
        ({"gpus": 0, "gpu_flag": "gpus"}, PartitionProfile(gpu_request="gres", gpus=2)),
        # The site's GPU switch is off: the lane writes no GPU line in any
        # style, and neither does the survey job.
        ({"gpus": 1, "gpu": False}, PartitionProfile(gpu_request="gres", gres="gpu:a100:2")),
        ({"gpus": 1, "gpu": False}, PartitionProfile(gpu_request="gres")),
        ({"gpus": 1, "gpu": False}, PartitionProfile(gpu_request="gres", exclusive=True)),
        ({"gpus": 1, "gpu": False}, PartitionProfile(gpu_request="gres", gres=":gpu")),
        ({"gpus": 1, "gpu": False, "gpu_flag": "gpus"}, None),
        ({"gpus": 1, "gpu": False}, PartitionProfile(gpu_request="none")),
    ],
)
def test_the_survey_job_asks_what_the_lane_renders_for_a_gpu_step(
    step: dict[str, Any], profile: PartitionProfile | None
) -> None:
    assert _survey_lines(step, profile) == _lane_lines(step, profile)


def test_where_the_lane_count_is_free_the_survey_asks_for_one() -> None:
    step = {"gpus": 4}
    assert _lane_lines(step, None) == ["#SBATCH --gres=gpu:4"]
    assert _survey_lines(step, None) == ["#SBATCH --gres=gpu:1"]
    assert _lane_lines({**step, "gpu_flag": "gpus"}, None) == ["#SBATCH --gpus=4"]
    assert _survey_lines({**step, "gpu_flag": "gpus"}, None) == ["#SBATCH --gpus=1"]


@pytest.mark.parametrize(
    ("cpus", "kept"),
    [(1, 1), (64, 64), (1024, 1024), (0, 1), (-2, 1), (1025, 1), (True, 1), ("8", 1), (None, 1)],
)
def test_the_cpus_are_the_lanes_within_the_helpers_bounds(cpus: Any, kept: int) -> None:
    assert compute_targets(_site(_lane(cpus=cpus)), _BOTH)[0].cpus == kept


@pytest.mark.parametrize(
    ("account", "kept"),
    [
        ("proj-a", "proj-a"),
        ("a.b:c@d+e", "a.b:c@d+e"),
        ("", ""),
        ("-x", ""),
        ("a b", ""),
        ("a;id", ""),
    ],
)
def test_an_account_outside_the_helpers_charset_is_left_out(account: str, kept: str) -> None:
    assert compute_targets(_site(_lane(account=account)), _BOTH)[0].account == kept


# ── entries ───────────────────────────────────────────────────────────────

_AT = "2026-12-29T01:02:03Z"
_LATER = "2026-12-30T04:05:06Z"
_FLAGS = {**dict.fromkeys(sc.FLAG_KEYS, False), "single_node": True}
_FACTS = {key: value for key, value in _reply().items() if key not in ("format", "collector")}
_BLANK = {
    "state": "pending",
    "reason": "",
    "measured_at": None,
    "collector": None,
    "facts": None,
    "node_groups": 0,
    "last_attempt": None,
}
_MEASURED = {
    **_BLANK,
    "state": "measured",
    "measured_at": _AT,
    "collector": "slurm-node/1",
    "facts": _FACTS,
    "node_groups": 2,
}


def _not_measured(reason: str, at: str = _LATER) -> dict[str, Any]:
    return {
        **_BLANK,
        "state": "not_measured",
        "reason": reason,
        "last_attempt": {"reason": reason, "at": at},
    }


def _kept(reason: str, at: str = _LATER) -> dict[str, Any]:
    return {**_MEASURED, "last_attempt": {"reason": reason, "at": at}}


def _login_part() -> dict[str, Any]:
    """A checked login survey: ``gpu`` has two node groups, ``wide`` one."""
    group = {"nodes": 4, "cpus": 64, "memory_mb": 512000, "gres": [], "features": []}
    return {
        "format": 1,
        "collector": "slurm-login/1",
        "scheduler": {"kind": "slurm", "version": "23.02.6"},
        "partitions": [
            {"name": "gpu", "available": True, "node_groups": [group, {**group, "nodes": 2}]},
            {"name": "wide", "available": True, "node_groups": [group]},
        ],
        "dropped_rows": 0,
        "errors": [],
    }


def _record(**compute: dict[str, Any]) -> dict[str, Any]:
    return build_record("site-a", _login_part(), dict(_FLAGS), measured_at=_AT, compute=compute)


def test_utc_text_is_the_second_in_utc() -> None:
    assert (utc_text(1798506123.0), utc_text(0.9)) == (_AT, "1970-01-01T00:00:00Z")


@pytest.mark.parametrize(
    "earlier", [None, {}, {"format": 1, "login": {}}, {"compute": "x"}, _record()]
)
def test_a_target_without_earlier_facts_starts_pending_and_blank(earlier: Any) -> None:
    compute = initial_compute([_target(), _target(partition="wide", index=1)], earlier, at=_LATER)
    assert compute == {"gpu": _BLANK, "wide": _BLANK}


@pytest.mark.parametrize("held", [_MEASURED, _kept("queue"), {**_MEASURED, "state": "pending"}])
def test_a_pending_entry_carries_the_facts_measured_earlier(held: dict[str, Any]) -> None:
    earlier = _record(gpu=copy.deepcopy(held), wide=_not_measured("failed", _AT))
    compute = initial_compute([_target(), _target(partition="wide", index=1)], earlier, at=_LATER)
    assert compute == {"gpu": {**_MEASURED, "state": "pending"}, "wide": _BLANK}
    assert compute["gpu"]["facts"] is not earlier["compute"]["gpu"]["facts"]


@pytest.mark.parametrize(
    ("refusal", "entry"),
    [
        ("unavailable", _kept("unavailable")),
        ("identity", _not_measured("identity")),
        ("refused", _not_measured("refused")),
    ],
)
def test_a_refused_target_keeps_carried_facts_only_after_a_soft_reason(
    refusal: str, entry: dict[str, Any]
) -> None:
    targets = [_target(refusal=refusal)]
    assert initial_compute(targets, _record(gpu=_MEASURED), at=_LATER) == {"gpu": entry}
    assert initial_compute(targets, None, at=_LATER) == {"gpu": _not_measured(refusal)}


def test_the_attempt_time_defaults_to_now(monkeypatch: Any) -> None:
    monkeypatch.setattr(sc.time, "time", lambda: 1798506123.0)
    compute = initial_compute([_target(refusal="identity")], None)
    assert compute["gpu"]["last_attempt"] == {"reason": "identity", "at": _AT}


@pytest.mark.parametrize("reason", sc.SOFT_REASONS)
def test_a_soft_reason_keeps_the_earlier_facts_and_names_the_attempt(reason: str) -> None:
    assert not_measured_from(_MEASURED, reason, _LATER) == _kept(reason)
    assert not_measured_from({**_MEASURED, "state": "pending"}, reason, _LATER) == _kept(reason)
    assert not_measured_from(_BLANK, reason, _LATER) == _not_measured(reason)
    assert not_measured_from(None, reason, _LATER) == _not_measured(reason)


@pytest.mark.parametrize("reason", sc.HARD_REASONS)
def test_a_hard_reason_clears_the_entry(reason: str) -> None:
    assert not_measured_from(_MEASURED, reason, _LATER) == _not_measured(reason)
    assert not_measured_from(None, reason, _LATER) == _not_measured(reason)


def test_the_reasons_are_the_contract_lists() -> None:
    assert sc.SOFT_REASONS == ("queue", "timeout", "unreachable", "interrupted", "unavailable")
    assert sc.HARD_REASONS == ("refused", "failed", "unreadable", "no_python", "identity")
    assert sc.NOT_MEASURED_REASONS == sc.SOFT_REASONS + sc.HARD_REASONS


# ── with_measured, with_not_measured ──────────────────────────────────────


def test_a_measured_answer_becomes_the_partitions_entry() -> None:
    record = _record(gpu=dict(_BLANK), wide=dict(_BLANK))
    before = copy.deepcopy(record)
    after = with_measured(record, "gpu", checked_compute_survey(_reply()), measured_at=_LATER)
    assert after["compute"] == {"gpu": {**_MEASURED, "measured_at": _LATER}, "wide": _BLANK}
    assert (record, after["digest"]) == (before, record_digest(after))
    assert after["digest"] != record["digest"]
    assert {k: v for k, v in after.items() if k not in ("compute", "digest")} == {
        k: v for k, v in record.items() if k not in ("compute", "digest")
    }


@pytest.mark.parametrize(("partition", "groups"), [("gpu", 2), ("wide", 1), ("gone", 0)])
def test_node_groups_is_the_login_parts_count_for_the_partition(
    partition: str, groups: int
) -> None:
    record = _record(**{partition: dict(_BLANK)})
    after = with_measured(record, partition, checked_compute_survey(_reply()), measured_at=_AT)
    assert after["compute"][partition]["node_groups"] == groups


def test_a_new_measurement_replaces_the_carried_one_and_its_last_attempt() -> None:
    record = _record(gpu=_kept("queue", _AT))
    answer = checked_compute_survey(_with(["gpu_devices"], 4))
    entry = with_measured(record, "gpu", answer, measured_at=_LATER)["compute"]["gpu"]
    expected = {**_MEASURED, "measured_at": _LATER, "facts": {**_FACTS, "gpu_devices": 4}}
    assert entry == expected


@pytest.mark.parametrize("reason", sc.SOFT_REASONS)
@pytest.mark.parametrize("state", ["pending", "measured"])
def test_a_soft_failure_keeps_the_facts_the_entry_carries(reason: str, state: str) -> None:
    record = _record(gpu={**_MEASURED, "state": state}, wide=dict(_BLANK))
    before = copy.deepcopy(record)
    after = with_not_measured(record, "gpu", reason, at=_LATER)
    assert after["compute"] == {"gpu": _kept(reason), "wide": _BLANK}
    assert (record, after["digest"]) == (before, record_digest(after))


@pytest.mark.parametrize("reason", sc.SOFT_REASONS)
def test_a_soft_failure_without_facts_is_not_measured(reason: str) -> None:
    after = with_not_measured(_record(gpu=dict(_BLANK)), "gpu", reason, at=_LATER)
    assert after["compute"] == {"gpu": _not_measured(reason)}


@pytest.mark.parametrize("reason", sc.HARD_REASONS)
@pytest.mark.parametrize("held", [_BLANK, _MEASURED, {**_MEASURED, "state": "pending"}])
def test_a_hard_failure_clears_the_entry(reason: str, held: dict[str, Any]) -> None:
    record = _record(gpu=copy.deepcopy(held))
    after = with_not_measured(record, "gpu", reason, at=_LATER)
    assert after["compute"] == {"gpu": _not_measured(reason)}
    assert after["digest"] == record_digest(after) != record["digest"]


@pytest.mark.parametrize(
    "record",
    [_record(), _record(wide=dict(_BLANK)), {"format": 1, "login": {}, "flags": {}}],
    ids=["no-entries", "another-partition", "format-1"],
)
def test_a_partition_without_an_entry_is_a_key_error(record: dict[str, Any]) -> None:
    with pytest.raises(KeyError):
        with_measured(record, "gpu", checked_compute_survey(_reply()), measured_at=_AT)
    with pytest.raises(KeyError):
        with_not_measured(record, "gpu", "failed", at=_AT)


@pytest.mark.parametrize("reason", ["", "pending", "measured", "QUEUE", "oom", _PLANTED])
def test_an_unknown_reason_is_a_value_error_that_does_not_quote_it(reason: str) -> None:
    with pytest.raises(ValueError, match="reason") as caught:
        with_not_measured(_record(gpu=dict(_BLANK)), "gpu", reason, at=_AT)
    assert _PLANTED not in str(caught.value)


# ── record_digest ─────────────────────────────────────────────────────────


def _changed(path: list[Any], value: Any) -> dict[str, Any]:
    """A record with one measured entry, the value at *path* replaced and
    the digest computed again."""
    record = _record(gpu=copy.deepcopy(_MEASURED))
    node: Any = record
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    record["digest"] = record_digest(record)
    return record


_ENTRY = ["compute", "gpu"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (["site"], "site-b"),
        (["measured_at"], _LATER),
        (["collector"], "slurm-login/2"),
        ([*_ENTRY, "measured_at"], _LATER),
        ([*_ENTRY, "collector"], "slurm-node/2"),
        ([*_ENTRY, "node_groups"], 7),
        ([*_ENTRY, "last_attempt"], {"reason": "queue", "at": _LATER}),
    ],
)
def test_the_digest_leaves_out_times_collectors_node_groups_and_last_attempt(
    path: list[Any], value: Any
) -> None:
    assert _changed(path, value)["digest"] == _record(gpu=_MEASURED)["digest"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ([*_ENTRY, "state"], "pending"),
        ([*_ENTRY, "reason"], "queue"),
        ([*_ENTRY, "facts"], None),
        ([*_ENTRY, "facts", "cpu", "model"], "another"),
        ([*_ENTRY, "facts", "cpu", "isa"], ["avx"]),
        ([*_ENTRY, "facts", "memory", "total_bytes"], 1),
        ([*_ENTRY, "facts", "gpus", 0, "count"], 4),
        ([*_ENTRY, "facts", "gpu_devices"], 4),
        ([*_ENTRY, "facts", "interconnect", 1, "rate_gbps"], 100),
        ([*_ENTRY, "facts", "scratch", 0, "free_bytes"], 1),
        ([*_ENTRY, "facts", "dropped_rows"], 1),
        ([*_ENTRY, "facts", "errors"], ["gpus"]),
        (["compute", "wide"], _BLANK),
        (["login", "scheduler", "version"], "24.05.1"),
        (["flags", "arrays"], True),
    ],
)
def test_the_digest_changes_with_the_state_the_reason_and_any_fact(
    path: list[Any], value: Any
) -> None:
    assert _changed(path, value)["digest"] != _record(gpu=_MEASURED)["digest"]


def test_the_digest_does_not_depend_on_the_order_of_the_partitions() -> None:
    first = _record(gpu=_MEASURED, wide=_BLANK)
    second = _record(wide=_BLANK, gpu=_MEASURED)
    assert first["digest"] == second["digest"] == record_digest(first)


def test_a_soft_failure_after_a_measurement_gives_the_measured_digest_again() -> None:
    measured = _record(gpu=_MEASURED)
    pending = _record(gpu={**_MEASURED, "state": "pending"})
    after = with_not_measured(pending, "gpu", "timeout", at=_LATER)
    assert pending["digest"] != measured["digest"]
    assert after["digest"] == measured["digest"]


def test_a_format_1_record_has_a_digest_and_is_read_as_one_without_compute() -> None:
    old = {"format": 1, "login": _record()["login"], "flags": dict(_FLAGS)}
    assert record_digest(old) == _record()["digest"]


# ── the compute part grants nothing ───────────────────────────────────────


def test_the_execution_flags_do_not_change_with_a_record_that_holds_compute_facts() -> None:
    site = _site()
    before = execution_flags(site)
    record = build_record(
        "s", _login_part(), before, measured_at=_AT, compute={"gpu": dict(_BLANK)}
    )
    wide = _with(
        ["interconnect"], [{"kind": "infiniband", "driver": "mlx5", "rate_gbps": 400, "ports": 8}]
    )
    after = with_measured(record, "gpu", checked_compute_survey(wide), measured_at=_LATER)
    assert execution_flags(site) == before == after["flags"]
    assert (before["multi_node"], before["mpi"]) == (False, False)


# ── an earlier record ─────────────────────────────────────────────────────

_NOW = 1798506123.0  # 2026-12-29T01:02:03Z


@pytest.mark.parametrize(("age_days", "stale"), [(1, False), (8, True)])
def test_a_format_1_record_is_still_read_for_staleness(age_days: int, stale: bool) -> None:
    old = {
        "format": 1,
        "site": "site-a",
        "measured_at": _AT,
        "collector": "slurm-login/1",
        "digest": "sha256:" + "0" * 64,
        "login": {"partitions": []},
        "flags": dict(_FLAGS),
    }
    assert is_stale(old, now=_NOW + age_days * 86400.0, max_age_days=7) is stale


def test_a_format_2_record_is_stale_by_the_login_parts_time() -> None:
    record = with_measured(
        _record(gpu=dict(_BLANK)), "gpu", checked_compute_survey(_reply()), measured_at=_LATER
    )
    assert is_stale(record, now=_NOW + 8 * 86400.0, max_age_days=7) is True
    assert is_stale(record, now=_NOW + 86400.0, max_age_days=7) is False
