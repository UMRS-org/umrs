"""The signed build message of gate version 6 (ADR-141): its closed schema.

A build is a message type of its own. Every value of ``build`` is a closed
word or a fixed pattern, so none can carry a path, a quote or shell syntax;
an intent never validates as a build, nor a build as an intent.
"""

from __future__ import annotations

import copy
from typing import Any

import gate_build_kit as kit
import pytest

from umrs_protocol import hpc_gate as g


def _set(body: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """A copy of ``body`` with the dotted ``path`` set to ``value``."""
    changed = copy.deepcopy(body)
    node = changed
    *parents, last = path.split(".")
    for key in parents:
        node = node[key]
    node[last] = value
    return changed


def _refused(body: Any) -> bool:
    return kit.refusal(g.validate_build, body) == "bad_schema"


def test_a_good_build_validates_and_names_its_namespace() -> None:
    body = kit.build_body()
    names = g.allowed_signers_line(kit.PRINCIPAL, kit.DOMAIN, "ssh-ed25519", kit.signer_blob())
    assert g.validate_build(body) is body
    assert g.namespace("build", kit.DOMAIN) == f"umrs-build-v1@{kit.DOMAIN}"
    assert names.split('"')[1].split(",")[3] == f"umrs-build-v1@{kit.DOMAIN}"
    assert g.BUILD_SYSTEMS == ("cmake", "make")


GOOD = [
    ("build.system", "make"),
    ("build.source_dir", "src"),
    ("build.modules", []),
    ("build.modules", ["a/1", "b/c/d/2.0"]),
    ("build.compilers", {"c": "", "cxx": "", "fortran": ""}),
    ("build.flags.c", ["-O0", "-Os", "-Ofast", "-g", "-g3", "-std=c11", "-march=native"]),
    ("build.flags.cxx", ["-mavx2", "-fPIC", "-fvisibility=hidden", "-Wall", "-DNDEBUG", "-DN=4"]),
    ("build.flags.ld", ["-UX", "-lm", "-pthread", "-fopenmp", "-mtune=generic"]),
    ("build.defines", []),
    ("build.defines", [{"name": "A", "value": ""}, {"name": "B", "value": "x=1,y:2@z%+-."}]),
    ("build.targets", []),
    ("build.install", False),
    ("resources.mem", "8G"),
]


@pytest.mark.parametrize(("path", "value"), GOOD, ids=[f"{i}-{p}" for i, (p, _) in enumerate(GOOD)])
def test_validate_build_accepts(path: str, value: Any) -> None:
    body = _set(kit.build_body(), path, value)
    assert g.validate_build(body) is body


BAD = [
    ("v", 2),
    ("type", "intent"),
    ("site", "S1"),
    ("principal", "a b"),
    ("login", "a/b"),
    ("account", ""),
    ("project", ""),
    ("workflow", "x\ny"),
    ("version", "v" * 65),
    ("source_sha256", "A" * 64),
    ("run_id", "wf-1"),
    ("output_bucket", "Bucket"),
    ("site_profile_sha256", "b" * 63),
    ("record_digest", ""),
    ("plan_digest", ""),
    ("plan_digest", "D" * 64),
    ("nonce", "0" * 31),
    ("issued", 0),
    ("expires", 1.5),
    ("max_run_seconds", 59),
    ("resources.partition", "a b"),
    ("resources.cpus", 0),
    ("resources.mem", "8 G"),
    ("resources.time", 59),
    ("resources", {"partition": "cpu", "cpus": 1, "mem": "", "time": 600, "gpus": 1}),
    ("src_manifest.files", []),
    ("src_manifest", {"files": [], "entrypoints": {}}),
    ("build.system", "ninja"),
    ("build.source_dir", ""),
    ("build.source_dir", "/src"),
    ("build.source_dir", "../src"),
    ("build.source_dir", "other"),
    ("build.modules", ["gcc"]),
    ("build.modules", ["gcc/12", "gcc/12"]),
    ("build.modules", ["gcc/12;id"]),
    ("build.modules", ["a/b/c/d/e"]),
    ("build.modules", ["-x/1"]),
    ("build.modules", ["m/" + "1" * 120]),
    ("build.modules", [f"m/{i}" for i in range(17)]),
    ("build.compilers.c", "/usr/bin/gcc"),
    ("build.compilers.cxx", "g++ -x"),
    ("build.compilers", {"c": "", "cxx": ""}),
    ("build.flags.c", ["-I/etc"]),
    ("build.flags.c", ["-Wl,-rpath,x"]),
    ("build.flags.c", ["-Wp,-MD"]),
    ("build.flags.c", ["-Wa,x"]),
    ("build.flags.c", ["-o", "x"]),
    ("build.flags.c", ["-fplugin=../x"]),
    ("build.flags.c", ["-fplugin=x.so"]),
    ("build.flags.cxx", ["-fplugin-arg-x-y=1"]),
    ("build.source_dir", "-src"),
    ("build.flags.c", ["-DX=a/b"]),
    ("build.flags.c", ["-DX=$(id)"]),
    ("build.flags.c", ["@file"]),
    ("build.flags.c", ["-O2 -g"]),
    ("build.flags.c", ["-std=c..11"]),
    ("build.flags.ld", ["-L/x"]),
    ("build.flags.cxx", ["-O2"] * 33),
    ("build.flags", {"c": [], "cxx": [], "fortran": []}),
    ("build.defines", [{"name": "B", "value": ""}, {"name": "A", "value": ""}]),
    ("build.defines", [{"name": "A", "value": "a b"}]),
    ("build.defines", [{"name": "A", "value": "a/b"}]),
    ("build.defines", [{"name": "A", "value": "$(id)"}]),
    ("build.defines", [{"name": "1A", "value": ""}]),
    ("build.defines", [{"name": "A", "value": "", "extra": 1}]),
    ("build.targets", ["-j"]),
    ("build.targets", ["all", "all"]),
    ("build.targets", ["a b"]),
    ("build.targets", [f"t{i}" for i in range(17)]),
    ("build.install", 1),
    ("build.prefix", "/usr"),
]


@pytest.mark.parametrize(("path", "value"), BAD, ids=[f"{i}-{p}" for i, (p, _) in enumerate(BAD)])
def test_validate_build_refuses(path: str, value: Any) -> None:
    assert _refused(_set(kit.build_body(), path, value))


def test_validate_build_refuses_a_missing_key_and_a_long_window() -> None:
    body = kit.build_body()
    missing = {key: value for key, value in body.items() if key != "record_digest"}
    late = _set(body, "expires", body["issued"] + g.INTENT_MAX_WINDOW + 1)
    assert [_refused(missing), _refused(late), _refused(None)] == [True, True, True]


MAKE_RESERVED_MORE = [
    "PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "BASH_ENV", "ENV", "MPICH_CC", "OMPI_CXX", "I_MPI_FC",
    "CPP", "AR", "AS", "prefix", "VPATH",
]  # fmt: skip
CMAKE_RESERVED_MORE = [
    "CMAKE_USER_MAKE_RULES_OVERRIDE", "CMAKE_USER_MAKE_RULES_OVERRIDE_C", "CMAKE_LINKER",
    "CMAKE_AR", "CMAKE_C_LINK_EXECUTABLE", "CMAKE_CXX_COMPILE_OBJECT", "CMAKE_RULE_LAUNCH_COMPILE",
    "CMAKE_C_CLANG_TIDY", "CMAKE_CXX_CPPCHECK", "CMAKE_C_INCLUDE_WHAT_YOU_USE",
    "CMAKE_CROSSCOMPILING_EMULATOR", "CMAKE_MODULE_PATH", "CMAKE_STAGING_PREFIX",
]  # fmt: skip
RESERVED = [
    ("cmake", "CMAKE_INSTALL_PREFIX"),
    ("cmake", "CMAKE_TOOLCHAIN_FILE"),
    ("cmake", "CMAKE_MAKE_PROGRAM"),
    ("cmake", "CMAKE_C_COMPILER"),
    ("cmake", "CMAKE_CXX_COMPILER_LAUNCHER"),
    ("cmake", "CMAKE_PROJECT_INCLUDE"),
    ("cmake", "CMAKE_PROJECT_demo_INCLUDE_BEFORE"),
    ("cmake", "CMAKE_GENERATOR"),
    ("cmake", "CMAKE_C_FLAGS"),
    ("cmake", "CMAKE_EXE_LINKER_FLAGS_RELEASE"),
    ("make", "SHELL"),
    ("make", "MAKE"),
    ("make", "MAKEFLAGS"),
    ("make", "MAKEFILES"),
    ("make", "GNUMAKEFLAGS"),
    ("make", "PREFIX"),
    ("make", "DESTDIR"),
    ("make", "CC"),
    ("make", "CXX"),
    ("make", "FC"),
    ("make", "F77"),
    ("make", "LD"),
    ("make", "CFLAGS"),
    ("make", "MY_LDFLAGS"),
    *[("make", name) for name in MAKE_RESERVED_MORE],
    *[("cmake", name) for name in CMAKE_RESERVED_MORE],
]


@pytest.mark.parametrize(("system", "name"), RESERVED, ids=[name for _, name in RESERVED])
def test_reserved_define_names_refuse(system: str, name: str) -> None:
    spec = kit.build_spec(system=system, defines=[{"name": name, "value": "x"}])
    other = "make" if system == "cmake" else "cmake"
    free = kit.build_spec(system=other, defines=[{"name": "CMAKE_BUILD_TYPE", "value": "Release"}])
    assert _refused(kit.build_body(build=spec))
    assert g.validate_build(kit.build_body(build=free))


BAD_PATHS = ["a b.c", "a\\b.c", "a'b.c", 'a".c', "a$b.c", "a;b", "a\nb", "é.c", "a/../b"]
BAD_PATHS += ["-", "-x/a", "a/-b", "a/--help"]


@pytest.mark.parametrize("path", BAD_PATHS, ids=[str(i) for i in range(len(BAD_PATHS))])
def test_a_manifest_path_outside_the_charset_refuses(path: str) -> None:
    files = [{"path": path, "sha256": "0" * 64, "size": 1}]
    assert _refused(kit.build_body(src_manifest={"files": files}))


def test_the_manifest_is_a_sorted_tree() -> None:
    entry = {"sha256": "0" * 64, "size": 1}
    unsorted = [{"path": "b", **entry}, {"path": "a", **entry}]
    nested = [{"path": "a", **entry}, {"path": "a/b", **entry}]
    assert _refused(kit.build_body(src_manifest={"files": unsorted}))
    assert _refused(kit.build_body(src_manifest={"files": nested}))


def test_a_build_is_not_an_intent_and_an_intent_is_not_a_build() -> None:
    build, intent = kit.build_body(), kit.intent_body()
    assert g.validate_intent(intent) is intent
    assert kit.refusal(g.validate_intent, build) == "bad_schema"
    assert kit.refusal(g.validate_intent, {**build, "type": "intent"}) == "bad_schema"
    assert kit.refusal(g.validate_build, intent) == "bad_schema"
    assert kit.refusal(g.validate_build, {**intent, "type": "build"}) == "bad_schema"


def test_every_compiler_name_is_one_plain_word() -> None:
    names = g.BUILD_COMPILERS
    assert len(set(names)) == len(names) > 20
    assert all(g._q(name) == name and "/" not in name for name in names)


# -- the profile's build block ---------------------------------------------------


def test_a_profile_without_a_build_block_still_validates() -> None:
    profile = kit.site_profile()
    plain = {key: value for key, value in profile.items() if key != "build"}
    assert g.validate_site_profile(profile) is profile
    assert g.validate_site_profile(plain) is plain


BAD_OFFERS = [
    {"enabled": 1},
    {"isolation": []},
    {"isolation": ["bwrap", "bwrap"]},
    {"isolation": ["chroot"]},
    {"module_init": "etc/modules.sh"},
    {"module_init": "/etc/my modules.sh"},
    {"ro_trees": ["/opt/b", "/opt/a"]},
    {"ro_trees": ["/opt/../etc"]},
    {"ro_trees": [f"/opt/t{i:02d}" for i in range(33)]},
    {"partitions": {}},
    {"partitions": {"cpu": {"arch": "x86_64", "max_cpus": 8, "max_time": 3600, "mem": False}}},
    {"extra": True},
]


@pytest.mark.parametrize("over", BAD_OFFERS, ids=[str(i) for i in range(len(BAD_OFFERS))])
def test_a_bad_build_block_fails_the_profile(over: dict[str, Any]) -> None:
    profile = kit.site_profile(build=kit.build_offer(**over))
    with pytest.raises(g.ContractError) as caught:
        g.validate_site_profile(profile)
    assert caught.value.error == "failed"
    assert "profile.build" in caught.value.detail


def test_the_checksum_list_names_no_standard_input() -> None:
    """Every line is ``<sha256>  ./<path>``: a path can be neither an option
    nor ``-``, which ``sha256sum --check`` reads as its standard input."""
    body = kit.build_body({"a-b/x-.c": b"1", "z": b"2"})
    lines = g.build_src_list(body).decode().splitlines()
    assert lines == [f"{kit.sha(b'1')}  ./a-b/x-.c", f"{kit.sha(b'2')}  ./z"]
    assert g.validate_build(kit.build_body({"a-b/c-": b"1", "+x": b"2"}))
