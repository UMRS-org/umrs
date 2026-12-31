"""The build job script of gate version 6 (ADR-141), rendered and run.

The script is run under bash with a fake tool directory: ``bwrap`` and
``unshare`` record their arguments and stand in for the namespace, so these
tests show what the script launches and in which order, not that a real
namespace holds (that is a manual check on Linux, see the release notes).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gate_build_kit as kit
import pytest

from umrs_protocol import hpc_gate as g

HOME = "/home/alice"
WD = "/scratch/work/0123456789abcdef-build-01234567"
NS_ENV = {"PATH", "HOME", "LANG", "USER", "LOGNAME", "TMPDIR", "SHELL", "UMRS_NS_OUTER"}
NS_NAMES = ("mnt", "pid", "net", "user", "ipc")
#: names the operating system adds to a Python process on its own
OS_ENV = {"__CF_USER_TEXT_ENCODING", "LC_CTYPE"}
FATAL_NS = "no isolated build namespace could be made on node 3; nothing of the build ran"
FATAL_SRC = "the staged source is not the signed source on node 3"


def _render(body: dict[str, Any] | None = None, **offer: Any) -> str:
    profile = kit.site_profile(build=kit.build_offer(**offer))
    return g.render_build_script(body or kit.build_body(), profile, WD, "alice", HOME)


def _stage_text(body: dict[str, Any]) -> str:
    return g.build_stage_script(g._build_job(body, kit.site_profile(), WD, "alice", HOME))


def _exec_words(body: dict[str, Any], stage: str) -> list[str]:
    found = re.search(r"^ +" + stage + r"\) exec (.*) ;;$", _stage_text(body), re.M)
    assert found is not None
    return shlex.split(found.group(1))


def _bash_n(tmp_path: Path, name: str, text: str) -> int:
    path = tmp_path / name
    path.write_text(text)
    return subprocess.run(["/bin/bash", "-n", str(path)], capture_output=True).returncode


# -- the rendered text ------------------------------------------------------------


def test_every_script_text_parses(tmp_path: Path) -> None:
    body = kit.build_body()
    make = kit.build_body(build=kit.build_spec(system="make", install=False))
    texts = [_render(body), _render(make), _stage_text(body), _stage_text(make), g.BUILD_NS_SETUP]
    assert [_bash_n(tmp_path, f"t{i}.sh", text) for i, text in enumerate(texts)] == [0] * 5


def _directives(script: str) -> list[str]:
    return [line for line in script.splitlines() if line.startswith("#SBATCH")]


def test_only_resources_and_account_reach_a_directive() -> None:
    spec = kit.build_spec(
        source_dir="src",
        modules=["zzmod/9.9"],
        flags={"c": ["-DZZFLAG"], "cxx": [], "fortran": [], "ld": []},
        defines=[{"name": "ZZDEF", "value": "zzval"}],
        targets=["zztarget"],
    )
    script = _render(kit.build_body(build=spec, project="zzproject", workflow="zzworkflow"))
    directives = _directives(script)
    options = {line.split()[1].split("=")[0] for line in directives}
    wanted = ("--partition=cpu", "--account=acct1", "--cpus-per-task=4", "--time=10")
    leaked = re.findall("zz|ZZ|mpicc|mpifort|cmake|src", "\n".join(directives))
    assert set(wanted) <= {line.split()[1] for line in directives}
    assert options <= set(g.SBATCH_OPTIONS) - {"--gres", "--gpus", "--mem"}
    assert leaked == []
    assert script.count("zzmod/9.9") == 1
    assert re.findall("zzproject|zzworkflow", script) == []


def test_the_gates_prefix_is_the_last_argument() -> None:
    cmake = kit.build_body()
    make = kit.build_body(build=kit.build_spec(system="make"))
    assert _exec_words(cmake, "configure")[-1] == "-DCMAKE_INSTALL_PREFIX=/umrs/build/prefix"
    assert _exec_words(make, "install")[-1] == "PREFIX=/umrs/build/prefix"
    assert _exec_words(make, "install")[:4] == ["make", "-C", "/umrs/build/b", "install"]
    assert _exec_words(cmake, "install") == ["cmake", "--install", "/umrs/build/b"]


def test_the_stage_commands_are_the_signed_words() -> None:
    defines = [{"name": "A", "value": "-rf"}, {"name": "B", "value": "%s:x,=@+"}]
    spec = kit.build_spec(defines=defines, targets=["a.b+c", "all"], source_dir="src")
    cmake = kit.build_body(build=spec)
    make = kit.build_body(build={**spec, "system": "make", "install": False})
    assert _exec_words(cmake, "configure")[1:7] == [
        "-S", "/umrs/src/src", "-B", "/umrs/build/b", "-DA=-rf", "-DB=%s:x,=@+",
    ]  # fmt: skip
    assert _exec_words(cmake, "build")[1:] == [
        "--build", "/umrs/build/b", "--parallel", "4", "--target", "a.b+c", "--target", "all",
    ]  # fmt: skip
    assert _exec_words(make, "configure") == ["cp", "-R", "/umrs/src/src/.", "/umrs/build/b/"]
    assert _exec_words(make, "build")[3:] == ["-j4", "A=-rf", "B=%s:x,=@+", "a.b+c", "all"]
    assert _exec_words(make, "package")[-3:] == ["-C", "/umrs/build/b", "."]
    assert _exec_words(cmake, "package")[-3:] == ["-C", "/umrs/build/prefix", "."]


def test_text_the_message_carries_but_the_job_never_needs_is_absent() -> None:
    hostile = {"project": '"; $(touch /tmp/zzpwn) #', "workflow": "`zzid`", "version": "'$(zzid)'"}
    script = _render(kit.build_body(**hostile))
    assert "zzpwn" not in script and "zzid" not in script


def test_the_stage_text_tests_itself_before_any_command() -> None:
    text = _stage_text(kit.build_body())
    first_command = min(text.index("source "), text.index("exec "))
    selftest = text[:first_command]
    for needle in (
        HOME,
        WD,
        "/umrs/home/.ssh",
        "/run/munge",
        "/umrs/src/.umrs-probe",
        "NoNewPrivs",
    ):
        assert needle in selftest
    assert "for _n in mnt pid net user ipc; do" in selftest and selftest.count("|| _no") >= 9
    assert f"exit {g.BUILD_NS_REFUSED}" in selftest


def _selftest_fds(planted: bool) -> subprocess.CompletedProcess[str]:
    """The self-test's descriptor lines alone, under bash (``/dev/fd`` is the
    same listing and also exists where the tests run without ``/proc``)."""
    lines = ['_no() { echo "$1"; exit 90; }', *g._selftest_fd_lines("/dev/fd"), "echo clean"]
    with open(os.devnull) as handle:
        keep = (handle.fileno(),) if planted else ()
        argv = ["/bin/bash", "-p", "-c", "\n".join(lines)]
        return subprocess.run(argv, capture_output=True, text=True, timeout=60, pass_fds=keep)


def test_the_self_test_refuses_an_inherited_descriptor() -> None:
    text = _stage_text(kit.build_body())
    first_command = min(text.index("source "), text.index("exec "))
    clean, planted = _selftest_fds(False), _selftest_fds(True)
    assert "\n".join(g._selftest_fd_lines()) in text[:first_command]
    assert "for _p in /proc/self/fd/*; do" in text[:first_command]
    assert (clean.returncode, clean.stdout) == (0, "clean\n")
    assert (planted.returncode, planted.stdout) == (g.BUILD_NS_REFUSED, "descriptors\n")


@pytest.mark.parametrize("tool", ["bwrap", "unshare"])
def test_no_launch_inherits_a_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    if tool == "unshare":
        rig.mode("bwrap", "fail")
    secret = tmp_path / "planted"
    secret.write_text("zz\n")
    with open(secret) as handle:
        done = rig.run(pass_fds=(handle.fileno(),))
    calls = rig.calls(tool)
    assert done.returncode == 0 and rig.report()["isolation"] == tool
    assert [call["argv"][-1] for call in calls][:2] == ["probe", "facts"] and len(calls) >= 5
    assert [call["fds"] for call in calls] == [[]] * len(calls)


def test_the_fallback_has_no_terminal_and_its_own_session() -> None:
    setup = g.BUILD_NS_SETUP
    assert "for d in null zero full random urandom; do" in setup and "tty" not in setup
    assert setup.rstrip().splitlines()[-2].endswith('-- setsid --wait "$@"')
    assert "command -v setsid" in setup


def test_modules_load_only_inside_the_namespace() -> None:
    script, text = _render(), _stage_text(kit.build_body())
    outer = script.replace(g._q(text), "")
    inside = (
        "module load gcc/12.3.0 >&2 || exit 91",
        "export CC=mpicc",
        "export FC=mpifort",
        "export CFLAGS='-O2 -g'",
        "export CXXFLAGS=''",
    )
    assert _held(inside, text) == list(inside)
    assert text.index("module load openmpi/4.1.5") > text.index("module load gcc/12.3.0")
    assert _held(("export CXX=",), text) == []
    assert _held(("module load", "module purge", "source /"), outer) == []


def _held(words: tuple[str, ...], text: str) -> list[str]:
    return list(filter(text.__contains__, words))


def test_render_refuses_what_the_profile_does_not_offer() -> None:
    body = kit.build_body()
    off = kit.site_profile(build=kit.build_offer(enabled=False))
    plain = {key: value for key, value in off.items() if key != "build"}
    other = kit.build_body(resources={"partition": "gpu", "cpus": 4, "mem": "", "time": 600})
    assert kit.refusal(g.render_build_script, body, off, WD, "alice", HOME) == "build_not_offered"
    assert kit.refusal(g.render_build_script, body, plain, WD, "alice", HOME) == "build_not_offered"
    assert kit.refusal(_render, other) == "resource_not_allowed"
    with pytest.raises(ValueError, match="plain absolute"):
        g.render_build_script(body, kit.site_profile(), WD, "alice", "/")


# -- the script under bash, with fakes --------------------------------------------


@dataclass
class Rig:
    tools: Path
    wd: Path
    script: Path

    def mode(self, tool: str, mode: str) -> None:
        (self.tools / "state" / f"{tool}.mode").write_text(mode)

    def rc(self, tool: str, code: int) -> None:
        (self.tools / "state" / f"{tool}.rc").write_text(str(code))

    def calls(self, tool: str) -> list[Any]:
        path = self.tools / "state" / f"{tool}.calls"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def run(self, pass_fds: tuple[int, ...] = ()) -> subprocess.CompletedProcess[str]:
        env = {
            "UMRS_GATE_CLEAN": "1",
            "PATH": f"{self.tools}:/usr/bin:/bin",
            "HOME": HOME,
            "SLURM_JOB_ID": "17",
            "SLURM_NODEID": "3",
            "SSH_AUTH_SOCK": "/tmp/zzagent",
        }
        argv = ["/bin/bash", "-p", str(self.script)]
        return subprocess.run(
            argv, env=env, capture_output=True, text=True, timeout=120, pass_fds=pass_fds
        )

    def report(self) -> dict[str, Any]:
        return json.loads((self.wd / "reply" / "output.json").read_text())

    @property
    def artefact(self) -> Path:
        return self.wd / "out" / kit.OUT_BUCKET / "artefact" / "artefact.tar"


def _rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **spec: Any) -> Rig:
    """A staged workdir and its script, as the gate leaves them at submit."""
    tools = kit.make_tools(tmp_path)
    monkeypatch.setattr(g, "BUILD_TOOL_DIRS", (str(tools),))
    wd = tmp_path / "work" / "0123456789abcdef-build-01234567"
    for sub in ("in", "out", "reply", "src/src", "log"):
        (wd / sub).mkdir(parents=True, mode=0o700)
    for path, data in kit.SRC.items():
        (wd / "src" / path).write_bytes(data)
    body = kit.build_body(build=kit.build_spec(**spec))
    offer = kit.build_offer(ro_trees=["/opt/apps"])
    profile = kit.site_profile(build=offer)
    script = g.render_build_script(body, profile, str(wd), kit.LOGIN, HOME)
    (wd / "src.sha256").write_bytes(g.build_src_list(body))
    (wd / "job.sbatch").write_text(script)
    return Rig(tools, wd, wd / "job.sbatch")


def test_no_namespace_means_nothing_of_the_build_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    rig.mode("bwrap", "fail")
    rig.mode("unshare", "fail")
    done = rig.run()
    probes = [call["argv"][-1] for tool in ("bwrap", "unshare") for call in rig.calls(tool)]
    assert (done.returncode, probes) == (78, ["probe", "probe"])
    assert done.stderr.rstrip().endswith(f"[umrs-step] FATAL: {FATAL_NS}")
    assert (rig.calls("cmake"), rig.calls("module"), rig.calls("tar")) == ([], [], [])
    left = ((rig.wd / "reply" / "output.json").exists(), rig.artefact.exists())
    assert left == (False, False)


def test_the_second_tool_is_used_when_the_first_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    rig.mode("bwrap", "fail")
    done = rig.run()
    report = rig.report()
    stages = [call["argv"][-1] for call in rig.calls("unshare")]
    assert (done.returncode, done.stderr.count("FATAL")) == (0, 0)
    assert (report["isolation"], report["outcome"], report["stage"]) == ("unshare", "built", "done")
    assert stages == ["probe", "facts", "configure", "build", "install", "package"]
    assert len(rig.calls("bwrap")) == 1 and rig.artefact.read_bytes() == b"fake tar"


def test_a_changed_source_file_stops_before_any_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    (rig.wd / "src" / "src" / "main.c").write_bytes(b"int main(void){return 1;}\n")
    done = rig.run()
    assert done.returncode == 78 and FATAL_SRC in done.stderr
    assert rig.calls("bwrap") == [] and rig.calls("unshare") == [] and rig.calls("cmake") == []


@pytest.mark.parametrize("change", ["extra", "list", "link"])
def test_any_other_source_difference_stops_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    if change == "extra":
        (rig.wd / "src" / "planted.cmake").write_text("x")
    if change == "list":
        (rig.wd / "src.sha256").write_text("")
    if change == "link":
        (rig.wd / "src" / "link").symlink_to("/etc/passwd")
    done = rig.run()
    assert done.returncode == 78 and FATAL_SRC in done.stderr
    assert rig.calls("bwrap") == [] and rig.calls("unshare") == []


def test_a_failing_stage_is_a_result_not_a_failed_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch, system="make")
    rig.rc("make", 2)
    done = rig.run()
    report = rig.report()
    stages = [call["argv"][-1] for call in rig.calls("bwrap")]
    log = (rig.wd / "out" / kit.OUT_BUCKET / "build.log").read_text()
    assert done.returncode == 0
    assert (report["outcome"], report["stage"], report["exit_status"]) == ("failed", "build", 2)
    assert stages == ["probe", "facts", "configure", "build"]
    assert rig.calls("tar") == [] and not rig.artefact.exists()
    assert "make ran: -C /umrs/build/b" in log and "make ran: -C /umrs/build/b" in done.stderr


def _bwrap_argv(wd: Path, stage_text: str, stage: str) -> list[str]:
    """Contract section 3.5, written out: the allow-list root."""
    system = ["--ro-bind", "/usr", "/usr"]
    for path in ("/bin", "/sbin", "/lib", "/lib64"):
        system += ["--ro-bind-try", path, path]
    out = (
        ["--bind", f"{wd}/out/{kit.OUT_BUCKET}/artefact", "/umrs/out"] if stage == "package" else []
    )
    return [
        "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net",
        "--unshare-cgroup-try", "--die-with-parent", "--new-session", "--hostname", "umrs-build",
        *system, "--ro-bind", "/etc", "/etc", "--ro-bind", "/opt/apps", "/opt/apps",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp",
        "--tmpfs", "/run", "--dir", "/umrs", "--tmpfs", "/umrs/home",
        "--ro-bind", f"{wd}/src", "/umrs/src", "--bind", f"{wd}/build", "/umrs/build", *out,
        "--remount-ro", "/", "--chdir", "/umrs/build",
        "--", "/bin/bash", "-p", "-c", stage_text, "umrs-build", stage,
    ]  # fmt: skip


def _binds(argv: list[str]) -> list[str]:
    spots = [i for i, word in enumerate(argv) if word in ("--bind", "--ro-bind", "--ro-bind-try")]
    return [path for spot in spots for path in argv[spot + 1 : spot + 3]]


def test_bubblewrap_gets_the_allow_list_root_and_a_fixed_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    done = rig.run()
    calls = _stage_calls(rig)
    text = calls["configure"]["argv"][-3]
    stages = ("probe", "configure", "package")
    assert (done.returncode, rig.calls("unshare")) == (0, [])
    assert [calls[s]["argv"] for s in stages] == [_bwrap_argv(rig.wd, text, s) for s in stages]
    build = calls["build"]["argv"]
    assert ("--unshare-net" in build, "/umrs/out" in build) == (True, False)
    assert list(filter(_reaches_home, _binds(calls["package"]["argv"]))) == []


def _stage_calls(rig: Any) -> dict[str, Any]:
    return {call["argv"][-1]: call for call in rig.calls("bwrap")}


def _reaches_home(path: str) -> bool:
    return g._paths_overlap(path, HOME)


def test_the_namespace_gets_a_fixed_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    rig.run()
    env = _stage_calls(rig)["build"]["env"]
    assert (set(env) - OS_ENV, "zzagent" in json.dumps(env)) == (NS_ENV, False)
    assert (env["HOME"], env["PATH"], env["USER"]) == ("/umrs/home", g.CLEAN_PATH, kit.LOGIN)
    assert env["UMRS_NS_OUTER"].split() == [f"{n}:[4026531999]" for n in NS_NAMES]


def test_the_fallback_gets_the_same_view_as_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    rig.mode("bwrap", "fail")
    done = rig.run()
    argv = next(call["argv"] for call in rig.calls("unshare") if call["argv"][-1] == "package")
    spot = argv.index("umrs-ns")
    art = f"{rig.wd}/out/{kit.OUT_BUCKET}/artefact"
    assert done.returncode == 0
    assert argv[:spot] == [
        "--user", "--map-root-user", "--mount", "--pid", "--fork", "--ipc", "--uts", "--net",
        "--propagation", "private", "--kill-child=KILL", "/bin/bash", "-p", "-c", g.BUILD_NS_SETUP,
    ]  # fmt: skip
    assert argv[spot + 1 : spot + 8] == [
        "package", f"{rig.wd}/ns", f"{rig.wd}/src", f"{rig.wd}/build", art, "/opt/apps", "--",
    ]  # fmt: skip
    assert argv[spot + 8 : spot + 11] == ["/bin/bash", "-p", "-c"] and argv[-2] == "umrs-build"


def test_the_report_holds_only_filtered_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _rig(tmp_path, monkeypatch)
    done = rig.run()
    report = rig.report()
    log = (rig.wd / "out" / kit.OUT_BUCKET / "build.log").read_text()
    assert (done.returncode, set(report["seconds"])) == (0, set(g._BUILD_STAGES))
    assert (report["v"], report["type"], report["node"]) == (1, "build-report", 3)
    assert (report["modules_loaded"], report["dropped"]) == (["gcc/12.3.0", "openmpi/4.1.5"], 2)
    assert (report["compilers"]["c"], report["compilers"]["cxx"], report["tools"]) == (
        {"name": "mpicc", "version": "12.3.0"},
        {"name": "", "version": ""},
        {"cmake": "3.26.5", "make": "4.3"},
    )
    assert report["cpu"] == {"arch": "x86_64", "model": "Fake CPU @ 2.0GHz", "cores": 8}
    assert re.fullmatch("[0-9a-f]{64}", report["module_init_sha256"])
    assert ("facts stderr line" in log, "cmake ran: --build /umrs/build/b" in log) == (True, True)
    assert sorted(os.listdir(rig.wd / "log")) == ["build.facts", "build.log"]
