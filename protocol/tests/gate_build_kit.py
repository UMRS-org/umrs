"""Shared fixtures of the gate version 6 tests (ADR-141 build, plan digest).

Everything is hermetic: a scratch home with a gate layout, keys made by
``ssh-keygen`` at test time, a fake Slurm and a fake tool directory that
stands in for ``bwrap``, ``unshare``, ``sha256sum``, ``readlink``, ``module``,
``cmake``, ``make`` and ``tar``. No test starts a login shell or a namespace.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pwd
import secrets
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from umrs_protocol import hpc_gate as g

KEYGEN = "/usr/bin/ssh-keygen"
SITE = "s1"
DOMAIN = "umrs.example.org"
PRINCIPAL = "alice"
RUN_ID = "wf-0123456789ab"
OUT_BUCKET = "wf-runner-output"
LOGIN = pwd.getpwuid(os.geteuid()).pw_name
PLAN = "d" * 64
SRC = {
    "CMakeLists.txt": b"project(demo C)\n",
    "src/main.c": b"int main(void){return 0;}\n",
}
STEP_SOURCE = b"class Step:\n    pass\n"
IMAGE = {"ref": "localhost/umrs-step:abc", "image_id": "1" * 64, "archive_sha256": "2" * 64}

FAKE_SLURM = """#!__PYTHON__
import os, sys
tool = os.path.basename(sys.argv[0])
state = __STATE__
with open(os.path.join(state, tool + ".calls"), "a") as fh:
    fh.write(repr(sys.argv[1:]) + "\\n")
answer = os.path.join(state, tool + ".out")
if os.path.exists(answer):
    sys.stdout.write(open(answer).read())
if tool == "sacctmgr":
    sys.stdout.write("c1|acct1|cpu|normal\\n")
if tool == "sbatch":
    print("4242;fakecluster")
"""

#: ``bwrap`` and ``unshare``: record the call (and which descriptors above 2
#: it was started with), then stand in for the namespace.
#: ``state/<tool>.mode`` holds ``fail`` to refuse. A stage runs the fake of the
#: program its ``exec`` line names, so a test sees which programs ran.
FAKE_NAMESPACE = """#!__PYTHON__
import json, os, re, shlex, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
state = os.path.join(here, "state")
tool = os.path.basename(__file__)
argv = sys.argv[1:]
def open_fds():
    found = []
    for number in range(3, 256):
        try:
            os.fstat(number)
        except OSError:
            continue
        found.append(number)
    return found
call = {"argv": argv, "env": dict(os.environ), "fds": open_fds()}
with open(os.path.join(state, tool + ".calls"), "a") as fh:
    fh.write(json.dumps(call) + "\\n")
mode_file = os.path.join(state, tool + ".mode")
if os.path.exists(mode_file) and open(mode_file).read().strip() == "fail":
    sys.stderr.write(tool + ": no namespace\\n")
    sys.exit(1)
stage, text = argv[-1], argv[-3]
if stage == "probe":
    sys.exit(0)
def out_dir():
    if tool == "bwrap":
        spots = [i for i, a in enumerate(argv) if a == "/umrs/out"]
        return argv[spots[0] - 1] if spots else ""
    return argv[argv.index("umrs-ns") + 5]
if stage == "facts":
    rows = subprocess.run([os.path.join(here, "inside", "module"), "-t", "list"],
                          capture_output=True, text=True).stderr.splitlines()
    for row in rows:
        print("module " + row)
    print("cc 12.3.0\\ncmake 3.26.5\\nmake 4.3\\narch x86_64\\ncpu Fake CPU @ 2.0GHz\\ncores 8")
    sys.stderr.write("facts stderr line\\n")
    sys.exit(0)
found = re.search(r"^ +" + stage + r"\\) exec (.*) ;;$", text, re.M)
words = shlex.split(found.group(1))
env = dict(os.environ, FAKE_OUT=out_dir())
sys.exit(subprocess.run([os.path.join(here, "inside", words[0]), *words[1:]], env=env).returncode)
"""

#: ``cmake``, ``make``, ``cp``, ``tar``: record the call, answer ``state/<tool>.rc``.
FAKE_PROGRAM = """#!__PYTHON__
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
state = os.path.join(os.path.dirname(here), "state")
tool = os.path.basename(__file__)
with open(os.path.join(state, tool + ".calls"), "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
print(tool + " ran: " + " ".join(sys.argv[1:3]))
if tool == "tar":
    open(os.path.join(os.environ["FAKE_OUT"], "artefact.tar"), "wb").write(b"fake tar")
rc_file = os.path.join(state, tool + ".rc")
sys.exit(int(open(rc_file).read()) if os.path.exists(rc_file) else 0)
"""

FAKE_MODULE = """#!__PYTHON__
import sys
sys.stderr.write("gcc/12.3.0\\nopenmpi/4.1.5\\nCurrently Loaded:\\nx/1\\"; rm -rf\\n")
"""

FAKE_SHA256SUM = """#!__PYTHON__
import hashlib, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
def digest(handle):
    return hashlib.sha256(handle.read()).hexdigest()
if "--check" not in sys.argv:
    print(digest(sys.stdin.buffer) + "  -")
    sys.exit(0)
for line in open(args[0]):
    want, _, path = line.rstrip("\\n").partition("  ")
    try:
        ok = digest(open(path, "rb")) == want
    except OSError:
        ok = False
    if not ok:
        sys.exit(1)
"""

FAKE_READLINK = """#!/bin/bash
case "$1" in
    /proc/self/ns/*) printf '%s:[4026531999]\\n' "${1##*/}" ;;
    *) exec /usr/bin/readlink "$@" ;;
esac
"""

#: What the job script itself runs, and what only a namespace stage runs.
FAKES = {
    "bwrap": FAKE_NAMESPACE,
    "unshare": FAKE_NAMESPACE,
    "sha256sum": FAKE_SHA256SUM,
    "readlink": FAKE_READLINK,
}
FAKES_INSIDE = {
    "cmake": FAKE_PROGRAM,
    "make": FAKE_PROGRAM,
    "cp": FAKE_PROGRAM,
    "tar": FAKE_PROGRAM,
    "module": FAKE_MODULE,
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def install(directory: Path, name: str, text: str, state: Path | None = None) -> None:
    body = text.replace("__PYTHON__", sys.executable).replace("__STATE__", repr(str(state)))
    path = directory / name
    path.write_text(body)
    path.chmod(0o755)


def make_tools(base: Path) -> Path:
    """The fake tool directory: ``state`` holds what the fakes recorded,
    ``inside`` the programs a namespace stage would run."""
    tools = base / "tools"
    for sub in ("state", "inside"):
        (tools / sub).mkdir(parents=True)
    for name, text in FAKES.items():
        install(tools, name, text)
    for name, text in FAKES_INSIDE.items():
        install(tools / "inside", name, text)
    return tools


def build_offer(module_init: str = "/etc/profile.d/modules.sh", **over: Any) -> dict[str, Any]:
    part = {"arch": "x86_64", "max_cpus": 8, "max_time": 3600, "mem": False, "exclusive": False}
    offer = {
        "enabled": True,
        "isolation": ["bwrap", "unshare"],
        "module_init": module_init,
        "ro_trees": [],
        "partitions": {"cpu": part},
    }
    offer.update(over)
    return offer


def site_profile(slurm_path: str = "/usr/bin", **over: Any) -> dict[str, Any]:
    big = 1 << 30
    caps = {
        "max_object_bytes": big, "max_in_bytes": big, "max_in_objects": 100,
        "max_src_bytes": 1 << 20, "max_src_files": 100, "max_out_files": 100,
        "max_out_bytes": big, "max_out_file_bytes": big, "min_free_bytes": 0,
        "reply_bytes": 1 << 20, "log_tail_bytes": 4096, "max_workdirs": 8,
    }  # fmt: skip
    part = {
        "arch": "x86_64", "max_cpus": 16, "max_gpus": 4, "max_time": 86400, "mem": True,
        "gpu_request": "gres", "gres": "", "gpu_flag": "gres", "exclusive": False,
    }  # fmt: skip
    profile = {
        "v": 1, "site": SITE, "domain": DOMAIN,
        "slurm": {"path": slurm_path, "owner_uids": [os.geteuid()], "queue_seconds": 600,
                  "grace_seconds": 300},
        "partitions": {"gpu": part},
        "gpu": {"enabled": True, "form": "cdi"},
        "podman": {"pids_limit": 512, "cgroups": "enabled", "nproc_limit": 0},
        "venue": {"root": "", "storage_root": "", "network_config_dir": "", "network_backend": ""},
        "image_archive_dir": "/var/tmp/archives",
        "caps": caps,
        "endpoint": {"max_request_bytes": 1 << 20, "max_response_bytes": 1 << 20,
                     "max_total_bytes": 1 << 24},
        "watch_seconds": 15,
        "build": build_offer(),
    }  # fmt: skip
    profile.update(over)
    return profile


def build_spec(**over: Any) -> dict[str, Any]:
    spec = {
        "system": "cmake",
        "source_dir": ".",
        "modules": ["gcc/12.3.0", "openmpi/4.1.5"],
        "compilers": {"c": "mpicc", "cxx": "", "fortran": "mpifort"},
        "flags": {"c": ["-O2", "-g"], "cxx": [], "fortran": ["-O3"], "ld": ["-lm"]},
        "defines": [{"name": "BUILD_TESTING", "value": "OFF"}, {"name": "USE_MPI", "value": "ON"}],
        "targets": ["solver"],
        "install": True,
    }
    spec.update(over)
    return spec


def build_body(src: dict[str, bytes] | None = None, **over: Any) -> dict[str, Any]:
    now = int(time.time())
    files = [g.src_file_entry(path, data) for path, data in sorted((src or SRC).items())]
    body = {
        "v": 1, "type": "build", "site": SITE, "principal": PRINCIPAL, "login": LOGIN,
        "account": "acct1", "project": "proj-1", "workflow": "demo", "version": "1.0.0",
        "source_sha256": "a" * 64, "run_id": RUN_ID, "output_bucket": OUT_BUCKET,
        "site_profile_sha256": "b" * 64, "record_digest": "c" * 64, "plan_digest": PLAN,
        "src_manifest": {"files": files},
        "resources": {"partition": "cpu", "cpus": 4, "mem": "", "time": 600},
        "build": build_spec(),
        "nonce": secrets.token_hex(16), "issued": now, "expires": now + 3600,
        "max_run_seconds": 7200,
    }  # fmt: skip
    body.update(over)
    return body


def intent_step(name: str = "a") -> dict[str, Any]:
    return {
        "name": name, "after": [], "config": {"step_name": name}, "image": IMAGE,
        "partition": "gpu", "cpus": 2, "mem": "", "gpus": 0, "time": 600,
        "inputs": {"objects": [], "prefixes": [], "chained": []},
    }  # fmt: skip


def intent_body(step: str = "a", **over: Any) -> dict[str, Any]:
    now = int(time.time())
    files = [g.src_file_entry("pkg/step.py", STEP_SOURCE)]
    body = {
        "v": 1, "type": "intent", "site": SITE, "principal": PRINCIPAL, "login": LOGIN,
        "account": "acct1", "project": "proj-1", "workflow": "demo", "version": "1.0.0",
        "source_sha256": "a" * 64, "run_id": RUN_ID, "input_bucket": "wf-runner",
        "output_bucket": OUT_BUCKET, "params": {"project_id": "proj-1"},
        "site_profile_sha256": "b" * 64, "plan_digest": "", "trusted_image": IMAGE,
        "src_manifest": {"files": files, "entrypoints": {step: "pkg.step:Step"}},
        "steps": [intent_step(step)], "nonce": secrets.token_hex(16), "issued": now,
        "expires": now + 3600, "max_run_seconds": 7200,
    }  # fmt: skip
    body.update(over)
    return body


def signer_blob() -> str:
    """A well-formed public key blob (all zero), made here: no key in the source."""
    name = b"ssh-ed25519"
    blob = len(name).to_bytes(4, "big") + name + (32).to_bytes(4, "big") + bytes(32)
    return base64.b64encode(blob).decode("ascii")


def refusal(call: Any, *args: Any) -> str:
    """The refusal name ``call(*args)`` raises."""
    with pytest.raises(g.GateError) as caught:
        call(*args)
    return caught.value.error


# ---------------------------------------------------------------------------
# a gate with a scratch home, for the submit path
# ---------------------------------------------------------------------------


def _keygen(path: Path) -> str:
    argv = [KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", path.name, "-f", str(path)]
    subprocess.run(argv, check=True, capture_output=True)
    return (path.parent / (path.name + ".pub")).read_text().split()[1]


def sign(key: Path, kind: str, payload: bytes) -> str:
    argv = [KEYGEN, "-Y", "sign", "-f", str(key), "-n", g.namespace(kind, DOMAIN)]
    proc = subprocess.run(argv, input=payload, check=True, capture_output=True)
    return proc.stdout.decode("ascii")


def tar_of(members: dict[str, bytes]) -> bytes:
    sink = io.BytesIO()
    with tarfile.open(fileobj=sink, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o600
            tar.addfile(info, io.BytesIO(data))
    return sink.getvalue()


@dataclass
class Result:
    code: int
    out: Any
    err: Any
    raw: bytes = b""


@dataclass
class World:
    """A person's gate on a login node: home, keys, profile, fake Slurm."""

    tmp: Path
    home: Path
    key: Path
    profile: dict[str, Any]

    @property
    def root(self) -> Path:
        return self.home / ".umrs" / "gate"

    @property
    def profile_sha(self) -> str:
        return sha(g.site_profile_bytes(self.profile))

    def write_profile(self) -> None:
        (self.root / "site.json").write_bytes(g.site_profile_bytes(self.profile))

    def set_offer(self, **over: Any) -> None:
        self.profile["build"].update(over)
        self.write_profile()

    def run(self, command: str, stdin: bytes = b"") -> Result:
        sink = io.BytesIO()
        try:
            out = g.dispatch(["--site", SITE], command, io.BytesIO(stdin), sink)
        except g.GateError as err:
            return Result(err.code, None, err.as_json())
        return Result(0, out, None, sink.getvalue())

    def body(self, **over: Any) -> dict[str, Any]:
        return build_body(**{"site_profile_sha256": self.profile_sha, **over})

    def envelope(self, body: dict[str, Any], kind: str = "build") -> dict[str, Any]:
        data = g.canonical_bytes(body, True)
        return {"payload": base64.b64encode(data).decode(), "signature": sign(self.key, kind, data)}

    def staged(self, body: dict[str, Any], src: dict[str, bytes] | None = None) -> str:
        """A workdir of ``body`` for step ``build`` with ``src`` staged."""
        bid = g.intent_id(g.canonical_bytes(body, True))
        made = self.run(f"mkwd {bid} build")
        assert made.code == 0, made
        members = {f"src/{path}": data for path, data in (SRC if src is None else src).items()}
        staged = self.run(f"stage-in {made.out['wd']}", tar_of(members))
        assert staged.code == 0, staged
        return made.out["wd"]

    def submit(self, wd: str, envelope: dict[str, Any], step: str = "build") -> Result:
        return self.run(f"submit {wd} {step}", json.dumps(envelope).encode())

    def submit_build(self, body: dict[str, Any], wd: str) -> Result:
        return self.submit(wd, {"build": self.envelope(body)})

    def log_details(self, verb: str = "submit") -> list[str]:
        lines = (self.root / "log" / "gate.jsonl").read_text().splitlines()
        return [e["detail"] for e in map(json.loads, lines) if e["verb"] == verb]


def make_world(tmp_path: Path) -> World:
    if not os.path.exists(KEYGEN):
        pytest.skip("no ssh-keygen")
    home, bindir, state = tmp_path / "home", tmp_path / "bin", tmp_path / "slurm"
    root = home / ".umrs" / "gate"
    root.mkdir(parents=True, mode=0o700)
    for directory in (bindir, state):
        directory.mkdir(mode=0o755)
        directory.chmod(0o755)
    for tool in ("sbatch", "sacctmgr", "squeue", "sacct", "scancel"):
        install(bindir, tool, FAKE_SLURM, state)
    module_init = bindir / "modules.sh"
    module_init.write_text("module() { :; }\n")
    module_init.chmod(0o644)
    signer = _keygen(tmp_path / "signer")
    config = {
        "site": SITE, "domain": DOMAIN, "principal": PRINCIPAL, "uv_required": False,
        "allow_non_sk": True, "gate_version": "6",
    }  # fmt: skip
    (root / "gate.json").write_text(json.dumps(config))
    line = g.allowed_signers_line(PRINCIPAL, DOMAIN, "ssh-ed25519", signer)
    (root / "allowed_signers").write_text(line + "\n")
    offer = build_offer(str(module_init), ro_trees=[str(bindir)])
    profile = site_profile(str(bindir), build=offer)
    world = World(tmp_path, home, tmp_path / "signer", profile)
    world.write_profile()
    return world
