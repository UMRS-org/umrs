"""The staged step's sbatch script (build spec §7).

Golden pins on the rendered script (directives, the hardened podman argv,
exactly five mounts and four ``-e``, nothing about S3 or AWS), then the
script itself run by bash against a fake ``podman`` and venue library: the
image-ensure lines load the archive only when the node's image id differs
from the archive's ``.id``, refuse an image without the step-contract label,
and never pull; a probe in the same posture must read ``--pids-limit`` back;
the pod's output reaches the Slurm log capped; a watchdog stops a step whose
``out/`` or ``reply/`` pass their caps while it runs. The step's seccomp
profile is the node's default with ``fallocate`` failing (review round 3).
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

import pytest
from umrs.orchestrator.ssh_control import SSHControlConfig
from umrs.pipeline_sdk.step import StepContext
from umrs.server.remote_slurm_step_executor import (
    STEP_TIMEOUT_METADATA_KEY,
    RemoteSlurmStepExecutor,
    _StepJob,
)
from umrs.server.slurm_step_executor import (
    SECCOMP_FILTER_PY,
    WALL_GRACE_SEC,
    StagedJob,
    render_staged_job_script,
)
from umrs.server.step_executor import (
    EXECUTOR_GPU_METADATA_KEY,
    EXECUTOR_IMAGE_METADATA_KEY,
    StepExecutionError,
)

WD = "/lvs0/rccs-dmp/u/umrs_steps/wf-0123456789-s1-1-abcdefgh"
IMAGE = "localhost/umrs-step:0123456789ab"


def _job(**overrides) -> StagedJob:
    values = {
        "workdir": WD,
        "job_name": "umrs-step-wf-0123456789-s1",
        "attempt": 1,
        "run_tag": "wf-0123456789ab",
        "partition": "ng-dgx-m0,ng-dgx-m1",
        "account": "cloud-users",
        "cpus": 8,
        "memory": "",
        "time_limit": "01:00:00",
        "gres_gpus": 0,
        "image": IMAGE,
        "image_archive_dir": "/lvs0/rccs-dmp/u/umrs_models/images",
        "venue_script": "/lvs0/rccs-dmp/u/ai4s-platform/umrs/src/umrs/mini-rivault-llm/venue.sh",
        "needs_gpu": False,
    }
    values.update(overrides)
    return StagedJob(**values)


def _podman_run_line(script: str) -> str:
    suffix = " 2>&1 | _step_log >&2"
    [line] = [x for x in script.splitlines() if x.startswith("podman run ") and x.endswith(suffix)]
    return line[: -len(suffix)]


def test_directives_are_the_spec_set_and_logs_live_outside_every_mount():
    script = render_staged_job_script(_job())
    directives = [x for x in script.splitlines() if x.startswith("#SBATCH")]
    assert directives == [
        "#SBATCH --job-name=umrs-step-wf-0123456789-s1",
        "#SBATCH --comment=umrs-step:wf-0123456789ab:1",
        "#SBATCH --no-requeue",
        "#SBATCH --time=01:00:00",
        "#SBATCH --partition=ng-dgx-m0,ng-dgx-m1",
        "#SBATCH --account=cloud-users",
        "#SBATCH --cpus-per-task=8",
        f"#SBATCH --output={WD}/log/slurm.out",
        f"#SBATCH --error={WD}/log/slurm.err",
    ]
    assert script.startswith("#!/bin/bash\n")
    assert "\nset -euo pipefail\numask 077\n" in script


def test_a_deadline_lets_slurm_drop_a_job_no_server_chases():
    script = render_staged_job_script(_job(deadline_seconds=25500))
    assert "#SBATCH --deadline=now+25500" in script.splitlines()
    ex = RemoteSlurmStepExecutor(
        ssh_config=SSHControlConfig(ssh_target="login"), workdir_root="/r", image=IMAGE,
        image_archive_dir="/a", venue_script="/v.sh", time_limit="01:00:00",
        queue_timeout="06:00:00",
    )  # fmt: skip
    job = _StepJob("wf-1", "s1", 1, "umrs-step-wf-1-s1", "wf-1-s1-1-", workdir=WD)
    ctx = StepContext(s3=None, input_bucket="b", input_keys=[], output_bucket="b-output",
                      metadata={STEP_TIMEOUT_METADATA_KEY: 600}, run_id="wf-1")  # fmt: skip
    deadline = 6 * 3600 + 600 + WALL_GRACE_SEC  # queue_timeout + --time + grace
    assert f"#SBATCH --deadline=now+{deadline}" in ex._job_script(job, ctx, IMAGE)


def _tokens(script: str) -> list[str]:
    line = _podman_run_line(script)
    return shlex.split(line.replace('"${_step_ctr}"', "CTR").replace('"${_step_image}"', "IMG"))


def _flag_values(tokens: list[str], flag: str) -> list[str]:
    return [tokens[i + 1] for i, token in enumerate(tokens) if token == flag]


#: The platform step image's own process env, pinned after --unsetenv-all.
BASE_ENV = [
    "PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME=/tmp", "LANG=C.UTF-8", "PYTHONUNBUFFERED=1", "PYTHONDONTWRITEBYTECODE=1",
]  # fmt: skip
STEP_ENV = [
    "UMRS_STEP_INPUT=/work/input.pkl",
    "UMRS_STEP_OUTPUT_JSON=/work/reply/output.json",
    "UMRS_STEP_STAGED=1",
    "UMRS_STEP_SOURCE_DIR=/src",
]
#: The step's own command, never the image's ENTRYPOINT (ADR-110 D-6).
STEP_COMMAND = ["--entrypoint", "python", "IMG", "-m", "umrs.server.step_worker"]


def test_podman_argv_is_hardened():
    tokens = _tokens(render_staged_job_script(_job()))
    posture = [
        "--rm", "--init", "--name", "CTR", "--pull=never", "--network=none",
        "--http-proxy=false", "--unsetenv-all", "--image-volume=ignore", "--workdir=/tmp",
        "--read-only",
        "--tmpfs", "/tmp:rw,size=4g", "--cap-drop=all", "--security-opt", "no-new-privileges",
        "--userns=keep-id", "--user", "$(id -u):$(id -g)",
        *[x for env in BASE_ENV for x in ("-e", env)],
        "--security-opt", "seccomp=${_step_seccomp}", "--pids-limit=512",
        "--ulimit", f"fsize={8 * 1024**3}",
    ]  # fmt: skip
    assert tokens[2 : 2 + len(posture)] == posture
    assert tokens[-5:] == STEP_COMMAND
    assert "--device" not in tokens


def test_the_image_config_never_reaches_the_pod():
    # ADR-110 D-6: no image Env, VOLUME, WORKDIR or ENTRYPOINT applies; the
    # three containers of a job (seccomp writer, pids probe, step) each say so.
    script = render_staged_job_script(_job())
    runs = [x for x in script.splitlines() if "podman run " in x or "podman --cgroup" in x]
    assert len(runs) == 3
    for run in runs:
        for flag in ("--unsetenv-all", "--image-volume=ignore", "--workdir=/tmp", "--entrypoint "):
            assert flag in run, (flag, run)


def test_podman_mounts_only_the_staged_dirs_and_sets_only_four_env():
    tokens = _tokens(render_staged_job_script(_job()))
    assert _flag_values(tokens, "-v") == [
        f"{WD}/in:/work/in:ro",
        f"{WD}/out:/work/out:rw",
        f"{WD}/reply:/work/reply:rw",
        f"{WD}/src:/src:ro",
        f"{WD}/input.pkl:/work/input.pkl:ro",
    ]
    # the platform image's own env (pinned), then the step's four names
    assert _flag_values(tokens, "-e") == [*BASE_ENV, *STEP_ENV]


def test_the_script_never_carries_object_store_or_credential_env(monkeypatch):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_ENDPOINT_URL", "MINIO_ENDPOINT"):
        monkeypatch.setenv(name, "leak-me")
    script = render_staged_job_script(_job())
    for needle in ("AWS_", "S3_", "MINIO", "leak-me", "--network=host", f"-v {WD}:"):
        assert needle not in script
    assert not re.search(r"-v \S*" + re.escape(WD) + r"(:|/log|/job\.sbatch)", script)
    assert "podman pull" not in script and "--pull=never" in script


def test_gpu_mem_and_gres_only_when_asked():
    plain = render_staged_job_script(_job(gres_gpus=2))
    assert "--gres" not in plain and "--device" not in plain and "--mem" not in plain
    gpu = render_staged_job_script(_job(needs_gpu=True, gres_gpus=0, memory="16G"))
    assert "--device nvidia.com/gpu=all" in _podman_run_line(gpu)
    assert "#SBATCH --gres" not in gpu  # ng-dgx-m* reject --gres
    assert "#SBATCH --mem=16G" in gpu
    assert "#SBATCH --gres=gpu:2" in render_staged_job_script(_job(needs_gpu=True, gres_gpus=2))


def test_the_gpu_form_picks_the_devices_of_a_step_that_needs_a_gpu():
    # step_executor.gpu_form: the NVIDIA CDI spec, or the ROCm device nodes.
    rocm = _podman_run_line(render_staged_job_script(_job(needs_gpu=True, gpu_form="rocm")))
    assert "--device /dev/kfd --device /dev/dri" in rocm and "nvidia.com" not in rocm
    cdi = _podman_run_line(render_staged_job_script(_job(needs_gpu=True, gpu_form="cdi")))
    assert "--device nvidia.com/gpu=all" in cdi and "/dev/kfd" not in cdi
    assert _tokens(render_staged_job_script(_job(needs_gpu=True, gpu_form="rocm")))[-5:] == (
        STEP_COMMAND
    )
    # No GPU asked: no device, whatever the form.
    assert "--device" not in render_staged_job_script(_job(gpu_form="rocm"))


def test_the_nvidia_devices_form_maps_what_the_node_has():
    # RCCS GB10 (R2 2026-10-01): podman 4.9.3 there cannot resolve the CDI
    # spec, so the step gets the node's device nodes + host driver libraries.
    script = render_staged_job_script(_job(needs_gpu=True, gpu_form="nvidia-devices"))
    run = _podman_run_line(script)
    assert '"${_step_gpu[@]}"' in run
    assert "nvidia.com/gpu=all" not in run
    for needle in ("/dev/nvidiactl", "/dev/nvidia-uvm", "libcuda.so.1", "no NVIDIA device nodes"):
        assert needle in script
    assert script.index("_step_gpu=()") < script.index(run)
    assert "_step_gpu" not in render_staged_job_script(_job(gpu_form="nvidia-devices"))


def test_the_nvidia_devices_script_is_valid_bash():
    script = render_staged_job_script(_job(needs_gpu=True, gpu_form="nvidia-devices"))
    proc = subprocess.run(["bash", "-n"], input=script.encode(), capture_output=True)
    assert proc.returncode == 0, proc.stderr


def test_a_gpu_form_the_script_cannot_render_is_refused_by_name():
    with pytest.raises(StepExecutionError, match="gpu_form 'opencl'"):
        render_staged_job_script(_job(needs_gpu=True, gpu_form="opencl"))


def test_the_executor_takes_the_gpu_form_from_the_site_env(monkeypatch):
    monkeypatch.setenv("UMRS_STEP_GPU", "1")
    monkeypatch.delenv("UMRS_STEP_GPU_FORM", raising=False)

    def executor() -> RemoteSlurmStepExecutor:
        return RemoteSlurmStepExecutor(ssh_config=SSHControlConfig(ssh_target="login"),
                                       workdir_root="/r", image=IMAGE, image_archive_dir="/a",
                                       venue_script="/v.sh")  # fmt: skip

    assert executor().gpu_form == "cdi"
    monkeypatch.setenv("UMRS_STEP_GPU_FORM", "rocm")
    ex = executor()
    assert ex.gpu_form == "rocm"
    job = _StepJob("wf-1", "s1", 1, "umrs-step-wf-1-s1", "wf-1-s1-1-", workdir=WD)
    ctx = StepContext(s3=None, input_bucket="b", input_keys=[], output_bucket="b-output",
                      metadata={EXECUTOR_GPU_METADATA_KEY: True}, run_id="wf-1")  # fmt: skip
    assert "--device /dev/kfd --device /dev/dri" in ex._job_script(job, ctx, IMAGE)


def test_every_python_value_is_quoted_in_the_script():
    hostile = "/lvs0/x $(touch /tmp/pwned)/wf-1-s-1-abcdefgh"
    script = render_staged_job_script(
        _job(workdir=hostile, venue_script="/v/$(id).sh", image_archive_dir="/a/`id`")
    )
    assert "'/v/$(id).sh'" in script
    assert f"'{hostile}/in:/work/in:ro'" in script
    assert "'/a/`id`/umrs-step-0123456789ab-'" in script
    assert subprocess.run(["bash", "-n"], input=script.encode(), check=False).returncode == 0


@pytest.mark.parametrize("image", ["img@sha256:" + "a" * 64, "img:$(x)", "a/b:c d"])
def test_an_image_without_an_archive_name_is_refused(image):
    with pytest.raises(StepExecutionError, match="archive name"):
        render_staged_job_script(_job(image=image))


def test_executor_time_is_the_least_of_site_step_and_executor_limits(monkeypatch):
    ex = RemoteSlurmStepExecutor(
        ssh_config=SSHControlConfig(ssh_target="login"),
        time_limit="02:00:00",
        timeout_seconds=0,
        workdir_root="/r",
        image=IMAGE,
        image_archive_dir="/a",
        venue_script="/v.sh",
    )
    job = _StepJob("wf-1", "s1", 1, "umrs-step-wf-1-s1", "wf-1-s1-1-", workdir=WD)

    def ctx(meta):
        return StepContext(s3=None, input_bucket="b", input_keys=[], output_bucket="b-output",
                           metadata=meta, run_id="wf-1")  # fmt: skip

    assert "#SBATCH --time=02:00:00" in ex._job_script(job, ctx({}), IMAGE)
    assert "#SBATCH --time=00:10:00" in ex._job_script(
        job, ctx({STEP_TIMEOUT_METADATA_KEY: 600}), IMAGE
    )
    ex.timeout_seconds = 300
    assert "#SBATCH --time=00:05:00" in ex._job_script(
        job, ctx({STEP_TIMEOUT_METADATA_KEY: 600}), IMAGE
    )
    # A GPU needs the step's hint AND a site that enables GPUs (site.yaml gpu).
    assert "--device" not in ex._job_script(job, ctx({EXECUTOR_GPU_METADATA_KEY: True}), IMAGE)
    monkeypatch.setenv("UMRS_STEP_GPU", "1")
    assert "--device" in ex._job_script(job, ctx({EXECUTOR_GPU_METADATA_KEY: True}), IMAGE)


# ── the script run against a fake podman ─────────────────────────────────────

#: The shape of containers-common's default profile: fallocate sits in the
#: big allow rule; the default action refuses everything unlisted.
DEFAULT_PROFILE = {
    "defaultAction": "SCMP_ACT_ERRNO",
    "defaultErrnoRet": 38,
    "syscalls": [
        {"names": ["read", "write", "fallocate", "openat"], "action": "SCMP_ACT_ALLOW"},
        {"names": ["fallocate"], "action": "SCMP_ACT_ALLOW", "includes": {"minKernel": "4.0"}},
        {"name": "fallocate", "action": "SCMP_ACT_ALLOW"},
        {"names": ["keyctl"], "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
    ],
}

FAKE_PODMAN = r"""#!/usr/bin/env bash
state="${FAKE_STATE:?}"
all="$*"
printf '%s\n' "${all//$'\n'/ }" >> "$state/podman.log"
while [[ "${1:-}" == --* ]]; do shift; done  # global flags (--cgroup-manager=...)
case "$1" in
  info)
    if [[ -f "$state/seccomp_base.json" ]]; then echo "$state/seccomp_base.json"; fi ;;
  image)
    if [[ "$4" == *Labels* ]]; then cat "$state/label" 2>/dev/null; exit 0; fi
    [[ -f "$state/have_id" ]] || exit 125
    cat "$state/have_id" ;;
  rmi) rm -f "$state/have_id" ;;
  load) cp "$state/loaded_id" "$state/have_id" ;;
  run)
    if [[ "$*" == *umrs-seccomp-base.json* ]]; then
      args=("$@")
      for i in "${!args[@]}"; do
        if [[ "${args[$i]}" == "-c" ]]; then
          exec "$FAKE_PYTHON" -I -c "${args[$((i + 1))]}" "$state/seccomp_base.json"
        fi
      done
      exit 1
    fi
    if [[ "$*" == *pids.max* ]]; then
      cat "$state/probe_out" 2>/dev/null || echo 512
      exit "$(cat "$state/probe_rc" 2>/dev/null || echo 0)"
    fi
    if [[ -f "$state/run_script" ]]; then source "$state/run_script"; fi
    exit "$(cat "$state/run_rc" 2>/dev/null || echo 0)" ;;
  kill)
    : > "$state/kill_tried"
    if [[ -f "$state/run_pid" ]]; then kill "$(cat "$state/run_pid")"; rm "$state/run_pid"; exit 0; fi
    exit 1 ;;
  pull) echo "PULLED" >> "$state/podman.log"; exit 0 ;;
  ps) cat "$state/ps_out" 2>/dev/null ;;
esac
"""


@pytest.fixture
def node(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "podman").write_text(FAKE_PODMAN)
    (bin_dir / "podman").chmod(0o755)
    # squeue answers only when a test gives it live job ids.
    (bin_dir / "squeue").write_text('#!/bin/bash\ncat "$FAKE_STATE/squeue_out" 2>/dev/null\n')
    (bin_dir / "squeue").chmod(0o755)
    state = tmp_path / "state"
    state.mkdir()
    archive_dir = tmp_path / "images"
    archive_dir.mkdir()
    archive = archive_dir / f"umrs-step-0123456789ab-{platform.machine()}.tar"
    archive.write_bytes(b"tar")
    (archive_dir / (archive.name + ".id")).write_text("f" * 64 + "\n")
    (state / "loaded_id").write_text("f" * 64)
    (state / "label").write_text("1")
    (state / "seccomp_base.json").write_text(json.dumps(DEFAULT_PROFILE))
    venue = tmp_path / "venue.sh"
    venue.write_text('rivault_venue_prepare() { echo "prepared $1"; }\n')
    wd = tmp_path / "wd"
    for sub in ("out", "reply", "log"):
        (wd / sub).mkdir(parents=True)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_STATE": str(state),
        "FAKE_PYTHON": sys.executable,
        "SLURM_JOB_ID": "4242",
        "WD": str(wd),
    }

    def run_script(*, after: str = "", insert: str = "", **overrides) -> subprocess.CompletedProcess:
        script = render_staged_job_script(
            _job(workdir=str(wd), image_archive_dir=str(archive_dir), venue_script=str(venue),
                 **overrides)
        )  # fmt: skip
        if after:  # a fixed ordering: *insert* runs right after the line *after*
            script = script.replace(f"\n{after}\n", f"\n{after}\n{insert}\n", 1)
        return subprocess.run(
            ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60
        )

    def log() -> list[str]:
        path = state / "podman.log"
        return path.read_text().splitlines() if path.exists() else []

    return {
        "run": run_script, "log": log, "state": state, "archive": archive, "wd": wd,
        "bin": bin_dir,
    }  # fmt: skip


def _step_runs(log: list[str]) -> list[str]:
    return [
        x for x in log
        if x.removeprefix("--cgroup-manager=cgroupfs ").startswith("run ")
        and "pids.max" not in x and "umrs-seccomp-base" not in x
    ]  # fmt: skip


def test_a_node_without_the_image_loads_the_archive_then_runs(node):
    proc = node["run"]()
    assert proc.returncode == 0, proc.stderr
    assert "prepared umrs-step-4242" in proc.stdout
    verbs = [line.split()[0] for line in node["log"]()]
    # never pull
    assert verbs == [
        "image", "rmi", "load", "image", "image", "info", "run", "run", "run", "kill", "rm"
    ]  # fmt: skip
    log = node["log"]()
    assert (log[1], log[2]) == ("rmi -f " + IMAGE, f"load -i {node['archive']}")
    assert log[8].startswith("run --rm --init --name umrs-step-4242 ")
    assert log[-2:] == ["kill umrs-step-4242", "rm -f umrs-step-4242"]  # the EXIT trap


def test_the_pids_probe_runs_first_in_the_steps_posture(node):
    assert node["run"]().returncode == 0
    probe = node["log"]()[7]
    seccomp = node["wd"] / "seccomp.json"
    assert probe.startswith("run --rm --init --name umrs-step-4242-pids --pull=never ")
    assert probe.endswith(
        f"--security-opt seccomp={seccomp} --pids-limit=512 --ulimit fsize={8 * 1024**3} "
        f"--entrypoint cat {IMAGE} /sys/fs/cgroup/pids.max"
    )


def test_a_node_whose_image_matches_the_archive_id_skips_the_load(node):
    (node["state"] / "have_id").write_text("f" * 64)
    assert node["run"]().returncode == 0
    assert not any(x.startswith(("load", "rmi")) for x in node["log"]())


def test_a_stale_image_is_replaced_and_a_bad_load_fails_by_name(node):
    (node["state"] / "have_id").write_text("0" * 64)
    (node["state"] / "loaded_id").write_text("e" * 64)
    proc = node["run"]()
    assert proc.returncode == 78
    assert "does not match" in proc.stderr
    assert not any(x.startswith("run ") for x in node["log"]())


def test_a_missing_archive_or_contract_label_fails_before_the_step(node):
    node["archive"].unlink()
    proc = node["run"]()
    assert proc.returncode == 78 and "no step image archive" in proc.stderr
    node["archive"].write_bytes(b"tar")
    (node["state"] / "label").write_text("")
    proc = node["run"]()
    assert proc.returncode == 78 and "org.umrs.step-contract=1" in proc.stderr
    assert not any(x.startswith("run ") for x in node["log"]())


def test_the_step_exit_code_is_the_job_exit_code(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_rc").write_text("3")
    assert node["run"]().returncode == 3


@pytest.mark.parametrize(
    "probe_out",
    [
        "max\n",
        "WARN[0000] Your kernel does not support pids limit capabilities or the cgroup is "
        "not mounted. PIDs limit discarded.\nmax\n",
    ],
)
def test_a_pids_limit_the_runtime_drops_fails_the_job_by_name(node, probe_out):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "probe_out").write_text(probe_out)
    proc = node["run"]()
    assert proc.returncode == 78
    assert "--pids-limit=512 is not applied (pids.max max)" in proc.stderr
    assert _step_runs(node["log"]()) == []


def test_a_runtime_that_refuses_the_posture_fails_the_job_by_name(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "probe_out").write_text(
        "Error: OCI runtime error: runc: rootless needs no limits + no cgrouppath when no "
        "permission is granted for cgroups\n"
    )
    (node["state"] / "probe_rc").write_text("126")
    proc = node["run"]()
    assert proc.returncode == 78
    assert "the step posture was refused: " in proc.stderr
    assert "rootless needs no limits" in proc.stderr
    assert _step_runs(node["log"]()) == []


def test_pids_limit_zero_drops_the_flag_and_its_probe(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "probe_out").write_text("max\n")
    assert node["run"](pids_limit=0).returncode == 0
    [step] = _step_runs(node["log"]())
    assert "--pids-limit" not in step and "--ulimit fsize=" in step
    assert not any("pids.max" in x for x in node["log"]())


def test_a_venue_without_a_cgroup_runs_the_step_without_one_and_bounds_processes(node):
    # R2 on the rccs GB10 nodes (2026-09-26): Slurm's cgroup v2 grants the
    # job no cgroup to create the container's in, so runc refuses any
    # container that asks for one. The step then runs with --cgroups=disabled
    # inside the job's cgroup, RLIMIT_NPROC bounding its processes.
    (node["state"] / "have_id").write_text("f" * 64)
    assert node["run"](pids_limit=0, cgroups_disabled=True, nproc_limit=4096).returncode == 0
    [step] = _step_runs(node["log"]())
    for flag in ("--cgroups=disabled", "--ulimit nproc=4096", "--ulimit fsize="):
        assert flag in step
    assert "--pids-limit" not in step
    assert not [x for x in node["log"]() if "pids.max" in x]


def test_without_a_cgroup_every_container_pins_the_cgroupfs_manager(node):
    # The systemd manager would put conmon in a user@ scope outside the job's
    # Slurm cgroup: the container would outlive scancel (peer review).
    (node["state"] / "have_id").write_text("f" * 64)
    assert node["run"](pids_limit=0, cgroups_disabled=True).returncode == 0
    runs = [x for x in node["log"]() if " run " in f" {x} "]
    assert len(runs) == 2  # the seccomp probe and the step
    assert all(x.startswith("--cgroup-manager=cgroupfs run ") for x in runs)


def test_containers_a_scancel_left_are_removed_when_slurm_no_longer_lists_their_job(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "squeue_out").write_text("4242\n500\n")  # this job and a live one
    (node["state"] / "ps_out").write_text(
        "umrs-step-388530\numrs-step-388530-pids\numrs-step-500\numrs-step-4242-seccomp\n"
    )
    assert node["run"]().returncode == 0
    removed = [x for x in node["log"]() if x.startswith("rm -f ")]
    assert removed[:2] == ["rm -f umrs-step-388530", "rm -f umrs-step-388530-pids"]
    assert "rm -f umrs-step-500" not in removed  # its job is live
    assert removed[2:] == ["rm -f umrs-step-4242"]  # only the EXIT trap touches this job's


def test_nothing_is_removed_when_squeue_does_not_answer(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "ps_out").write_text("umrs-step-388530\n")
    (node["bin"] / "squeue").write_text("#!/bin/bash\nexit 1\n")
    assert node["run"]().returncode == 0
    assert [x for x in node["log"]() if x.startswith(("ps ", "rm -f umrs-step-388530"))] == []


def test_the_pods_output_reaches_the_log_capped_with_its_tail(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text(
        "printf 'HEAD'; head -c 100000 /dev/zero | tr '\\0' m; printf 'TRACEBACK\\n' >&2\n"
    )
    proc = node["run"](log_head_bytes=1000, log_tail_bytes=100)
    assert proc.returncode == 0, proc.stderr
    step_log = proc.stderr.split("prepared", 1)[-1]
    assert "HEAD" in step_log and step_log.rstrip().endswith("TRACEBACK")
    assert len(step_log) <= 1100 + 200  # the head, the tail and the script's own lines


@pytest.mark.skipif(shutil.which("stdbuf") is None, reason="needs coreutils stdbuf")
def test_the_log_streams_while_the_pod_still_runs(tmp_path):
    # R2 2026-10-01: plain `head -c` held a still-running step's first line
    # in its stdio buffer, so the kill check never saw its sleeper's marker.
    script = render_staged_job_script(_job())
    start = script.index("if command -v stdbuf")
    # the function ends at its own closing-brace line (``${_step_head[@]}``
    # carries a brace too)
    definition = script[start : script.index("\n}\n", script.index("_step_log() {")) + 2]
    log = tmp_path / "slurm.err"
    log.write_text("")  # the redirect truncates it; never read a missing file
    proc = subprocess.Popen(
        ["bash", "-c", definition + f"\n( echo marker; sleep 5 ) | _step_log > {log}"]
    )
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and "marker" not in log.read_text():
            time.sleep(0.1)
        assert "marker" in log.read_text()
    finally:
        proc.kill()
        proc.wait()


def test_the_watchdog_stops_a_step_whose_outputs_pass_their_caps(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text(
        'head -c 5000 /dev/zero > "$WD/out/flood"\necho $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n'
    )
    proc = node["run"](watch_seconds=1, max_out_bytes=4096)
    assert proc.returncode != 0
    assert "out/ and reply/ passed their caps" in proc.stderr
    assert "kill umrs-step-4242" in node["log"]()


def test_the_watchdog_counts_entries_too(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text(
        'for i in $(seq 1 40); do : > "$WD/out/f$i"; done\n'
        'echo $$ > "$FAKE_STATE/run_pid"\n'
        "exec sleep 30\n"
    )
    proc = node["run"](watch_seconds=1, max_out_entries=20)
    assert proc.returncode != 0
    assert "entries); the step was stopped" in proc.stderr


def test_the_watchdog_stops_a_step_that_hides_a_directory_from_it(node):
    # The watchdog runs as the job's uid without DAC override: du and find see
    # nothing inside a 0300 directory the step can still fill by name.
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text(
        'mkdir "$WD/out/h"; head -c 100000 /dev/zero > "$WD/out/h/big"; chmod 0300 "$WD/out/h"\n'
        'echo $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n'
    )
    try:
        proc = node["run"](watch_seconds=1, max_out_bytes=50_000)
    finally:
        (node["wd"] / "out" / "h").chmod(0o700)
    assert proc.returncode != 0
    assert "is hidden from the watchdog (not u+rx); the step was stopped" in proc.stderr
    assert "kill umrs-step-4242" in node["log"]()


def test_the_watchdog_stops_a_step_below_the_free_space_floor(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text('echo $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n')
    proc = node["run"](watch_seconds=1, min_free_bytes=10**18)
    assert proc.returncode != 0
    assert f"bytes free (floor {10**18}); the step was stopped" in proc.stderr


def test_the_executor_sets_the_watchdog_floor_to_half_the_staging_floor():
    ex = RemoteSlurmStepExecutor(
        ssh_config=SSHControlConfig(ssh_target="login"), workdir_root="/r", image=IMAGE,
        image_archive_dir="/a", venue_script="/v.sh",
    )  # fmt: skip
    job = _StepJob("wf-1", "s1", 1, "umrs-step-wf-1-s1", "wf-1-s1-1-", workdir=WD)
    ctx = StepContext(s3=None, input_bucket="b", input_keys=[], output_bucket="b-output",
                      run_id="wf-1")  # fmt: skip
    floor = ex.caps.min_free_bytes // 2
    assert f"(( avail < {floor} ))" in ex._job_script(job, ctx, IMAGE)
    assert "(( avail <" not in render_staged_job_script(_job())  # 0: no floor


def test_a_step_within_its_caps_is_left_alone_by_the_watchdog(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text('head -c 100 /dev/zero > "$WD/out/ok"; sleep 2\n')
    proc = node["run"](watch_seconds=1, max_out_bytes=1_000_000)
    assert proc.returncode == 0, proc.stderr
    assert "passed their caps" not in proc.stderr


# ── fallocate, and a watchdog no tree can delay (review round 3) ────────────


def _filtered(profile: dict) -> dict:
    proc = subprocess.run(
        [sys.executable, "-I", "-c", SECCOMP_FILTER_PY, "/dev/stdin"],
        input=json.dumps(profile), capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(proc.stdout)


def test_the_step_profile_is_the_default_with_fallocate_failing_eopnotsupp():
    # glibc's posix_fallocate falls back to writing only on EOPNOTSUPP (95):
    # writes the file size limit and the watchdog both bound.
    out = _filtered(DEFAULT_PROFILE)
    assert out["defaultAction"] == "SCMP_ACT_ERRNO" and out["defaultErrnoRet"] == 38
    assert out["syscalls"] == [
        {"names": ["read", "write", "openat"], "action": "SCMP_ACT_ALLOW"},
        {"names": ["keyctl"], "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
        {"names": ["fallocate"], "action": "SCMP_ACT_ERRNO", "errnoRet": 95},
    ]
    assert "'" not in SECCOMP_FILTER_PY  # it travels single-quoted in the script


def test_the_step_and_its_probe_run_under_the_written_profile(node):
    assert node["run"]().returncode == 0
    profile = json.loads((node["wd"] / "seccomp.json").read_text())
    assert profile["syscalls"][-1] == {
        "names": ["fallocate"], "action": "SCMP_ACT_ERRNO", "errnoRet": 95,
    }  # fmt: skip
    [step] = _step_runs(node["log"]())
    assert f"--security-opt seccomp={node['wd'] / 'seccomp.json'} " in step
    [transform] = [x for x in node["log"]() if "umrs-seccomp-base.json" in x]
    assert "seccomp=" not in transform.split(" python ")[0]  # the default profile


#: An allow-listed step image (the opossum CNN shape): not the platform image.
OTHER = "localhost/umrs-step-opossum-cnn:7afb44c12c0e-a51b1fa4"


def _run_other_image(node) -> list[str]:
    """The job of a step on :data:`OTHER` (its archive staged) with the
    platform image :data:`IMAGE`; the fake podman's log."""
    stem = f"umrs-step-opossum-cnn-7afb44c12c0e-a51b1fa4-{platform.machine()}.tar"
    archive = node["archive"].parent / stem
    archive.write_bytes(b"tar")
    archive.with_name(archive.name + ".id").write_text("f" * 64 + "\n")
    proc = node["run"](image=OTHER, platform_image=IMAGE)
    assert proc.returncode == 0, proc.stderr
    return node["log"]()


def _logged(log: list[str], needle: str) -> str:
    [line] = [x for x in log if needle in x]
    return line


def test_another_image_never_writes_its_own_seccomp_profile(node):
    # ADR-110 D-6: the platform step image's Python writes the profile the
    # step then runs under, and the platform image probes the pids limit; the
    # step's own image only runs the step (it could write a permissive one).
    log = _run_other_image(node)
    transform = _logged(log, "umrs-seccomp-base.json")
    assert transform.split(" -I -c ")[0].endswith(f"--entrypoint python {IMAGE}")
    assert OTHER not in transform
    probe = _logged(log, "pids.max")
    assert f"--entrypoint cat {IMAGE} /sys/fs/cgroup/pids.max" in probe
    [step] = _step_runs(log)
    assert step.endswith(f"--entrypoint python {OTHER} -m umrs.server.step_worker")


def test_another_image_has_the_platform_image_ensured_too(node):
    # both images come from their archives (never pulled), both labelled
    log = _run_other_image(node)
    inspected = {x.rsplit(" ", 1)[1] for x in log if x.startswith("image inspect")}
    assert inspected == {IMAGE, OTHER}
    assert not any(x.startswith("pull") or x == "PULLED" for x in log)


def test_the_platform_image_keeps_one_image_ensure(node):
    # The step image IS the platform image: nothing more is loaded or run.
    script = render_staged_job_script(_job(platform_image=IMAGE))
    assert '_step_trusted="${_step_image}"' in script.splitlines()
    assert script == render_staged_job_script(_job())


def test_the_executor_hands_the_job_its_platform_image(monkeypatch):
    monkeypatch.setenv("UMRS_STEP_ALLOWED_IMAGES", OTHER)
    ex = RemoteSlurmStepExecutor(
        ssh_config=SSHControlConfig(ssh_target="login"), workdir_root="/r", image=IMAGE,
        image_archive_dir="/a", venue_script="/v.sh", partition_profiles={},
    )  # fmt: skip
    job = _StepJob("wf-1", "s1", 1, "umrs-step-wf-1-s1", "wf-1-s1-1-", workdir=WD)
    ctx = StepContext(s3=None, input_bucket="b", input_keys=[], output_bucket="b-output",
                      metadata={EXECUTOR_IMAGE_METADATA_KEY: OTHER}, run_id="wf-1")  # fmt: skip
    assert ex._lane_image(ctx) == OTHER
    script = ex._job_script(job, ctx, OTHER)
    assert f"_step_trusted={IMAGE}" in script.splitlines()
    assert '--entrypoint python "${_step_trusted}" -I -c' in script
    # No platform image on the lane: nothing could write the profile.
    ex.image = ""
    with pytest.raises(StepExecutionError, match="no platform step image"):
        ex._lane_image(ctx)


def test_a_node_without_a_default_seccomp_profile_runs_no_step(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "seccomp_base.json").unlink()
    proc = node["run"]()
    assert proc.returncode == 78
    assert "no default seccomp profile (" in proc.stderr
    assert not any(x.startswith("run ") for x in node["log"]())


def test_the_watchdog_counts_a_preallocated_file_at_its_allocated_size(node):
    # FALLOC_FL_KEEP_SIZE: 0 bytes apparent (du -sb), 200 KiB on the disk.
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text(
        ': > "$WD/out/held"; fallocate -n -l 200K "$WD/out/held"\n'
        'echo $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n'
    )
    proc = node["run"](watch_seconds=1, max_out_bytes=100_000)
    assert proc.returncode != 0
    assert "out/ and reply/ passed their caps" in proc.stderr


# ── a watchdog stop is never a COMPLETED job (CI flake 2026-11-23) ──────────

#: The step's trigger for each stop reason: (script, run overrides).
STOP_REASONS = {
    "bytes": ('head -c 5000 /dev/zero > "$WD/out/flood"', {"max_out_bytes": 4096}),
    "entries": ('for i in $(seq 1 40); do : > "$WD/out/f$i"; done', {"max_out_entries": 20}),
    "hidden": ('mkdir "$WD/out/h"; chmod 0300 "$WD/out/h"', {}),
    "floor": (":", {"min_free_bytes": 10**18}),
}
#: Wait (bounded) until the watchdog has tried its kill.
WAIT_FOR_KILL = (
    'for _ in $(seq 1 300); do [[ -e "$FAKE_STATE/kill_tried" ]] && break; sleep 0.1; done'
)


@pytest.fixture
def stop_run(node):
    (node["state"] / "have_id").write_text("f" * 64)
    yield node
    hidden = node["wd"] / "out" / "h"
    if hidden.exists():
        hidden.chmod(0o700)


@pytest.mark.parametrize("reason", sorted(STOP_REASONS))
def test_a_step_that_exits_0_as_the_watchdog_stops_it_fails_the_job(stop_run, reason):
    # The pod is gone before the kill lands (no run_pid: the kill misses), and
    # the step exits 0 only after the watchdog fired: the old script ended 0.
    trigger, overrides = STOP_REASONS[reason]
    (stop_run["state"] / "run_script").write_text(f"{trigger}\n{WAIT_FOR_KILL}\nexit 0\n")
    proc = stop_run["run"](watch_seconds=1, **overrides)
    assert proc.returncode == 137, proc.stderr
    assert "the step was stopped" in proc.stderr
    assert "the watchdog stopped the step (pod exit 0)" in proc.stderr


def test_a_watchdog_stop_before_the_pod_starts_runs_no_step(stop_run):
    # The floor trips while the job still prepares: the step must not start.
    (stop_run["state"] / "run_script").write_text("exit 0\n")
    proc = stop_run["run"](
        watch_seconds=1, min_free_bytes=10**18, after="_step_watch_pid=$!", insert=WAIT_FOR_KILL
    )
    assert proc.returncode == 137, proc.stderr
    assert "the watchdog stopped the step before it ran" in proc.stderr
    assert _step_runs(stop_run["log"]()) == []


def test_the_watchdog_retries_a_kill_that_missed_until_it_lands(stop_run):
    # The first kill comes before the pod exists; a later one stops it.
    (stop_run["state"] / "run_script").write_text(
        f'head -c 5000 /dev/zero > "$WD/out/flood"\n{WAIT_FOR_KILL}\n'
        'echo $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n'
    )
    proc = stop_run["run"](watch_seconds=1, max_out_bytes=4096)
    assert proc.returncode == 137, proc.stderr
    assert not (stop_run["state"] / "run_pid").exists()  # a kill landed


#: A watchdog held inside its stop (after the line the test names): it has
#: decided to stop the step, and the step sees that before it exits 0.
HOLD_IN_STOP = (
    ': > "$FAKE_STATE/stop_decided"; sleep 3 </dev/null >/dev/null 2>&1'
)
WAIT_FOR_DECISION = (
    'for _ in $(seq 1 300); do [[ -e "$FAKE_STATE/stop_decided" ]] && break; sleep 0.1; done'
)


def _exit_while_the_watchdog_stops(stop_run, after: str) -> tuple[int, bool]:
    """The step passes its byte cap, waits until the watchdog is inside its
    stop (held after *after*), then exits 0: (job exit code, FATAL logged)."""
    (stop_run["state"] / "run_script").write_text(
        f'head -c 5000 /dev/zero > "$WD/out/flood"\n{WAIT_FOR_DECISION}\nexit 0\n'
    )
    proc = stop_run["run"](watch_seconds=1, max_out_bytes=4096, after=after, insert=HOLD_IN_STOP)
    assert (stop_run["state"] / "stop_decided").exists(), proc.stderr
    return proc.returncode, "FATAL" in proc.stderr


def test_a_stop_the_watchdog_has_not_recorded_when_the_step_ends_is_no_stop(stop_run):
    # Held before the marker: the run lines end the watchdog first, so the
    # stop never happens and nothing claims it did (f410eb45 logged FATAL
    # first and ended 0: the CI signature of run 45225154809).
    assert _exit_while_the_watchdog_stops(stop_run, "_step_watch_kill() {") == (0, False)


def test_a_stop_recorded_but_not_yet_logged_still_fails_the_job(stop_run):
    # Held between the marker and its FATAL line: the run lines name the stop.
    rc, fatal = _exit_while_the_watchdog_stops(stop_run, '    : > "${_step_stop}"')
    assert (rc, fatal) == (137, True)


def test_a_stale_stop_marker_never_fails_a_good_step(stop_run):
    (stop_run["wd"] / "log" / "watchdog.stop").write_text("")
    (stop_run["state"] / "run_script").write_text("exit 0\n")
    proc = stop_run["run"](watch_seconds=1)
    assert proc.returncode == 0, proc.stderr


def test_the_watchdog_checks_the_floor_before_it_walks_the_tree(node):
    # A tree of millions of entries makes every walk slow: the floor comes first.
    (node["state"] / "have_id").write_text("f" * 64)
    (node["bin"] / "find").write_text("#!/bin/sh\nexec sleep 120\n")
    (node["bin"] / "find").chmod(0o755)
    (node["state"] / "run_script").write_text('echo $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n')
    proc = node["run"](watch_seconds=1, min_free_bytes=10**18)
    assert proc.returncode != 0
    assert f"bytes free (floor {10**18}); the step was stopped" in proc.stderr


def test_the_watchdog_stops_counting_past_the_entry_cap(node):
    (node["state"] / "have_id").write_text("f" * 64)
    (node["state"] / "run_script").write_text(
        'for i in $(seq 1 200); do : > "$WD/out/f$i"; done\n'
        'echo $$ > "$FAKE_STATE/run_pid"\nexec sleep 30\n'
    )
    proc = node["run"](watch_seconds=1, max_out_entries=20)
    assert proc.returncode != 0
    assert " 21 entries); the step was stopped" in proc.stderr  # cap + 1, not all 202


# ── step_executor.gpu_flag (RIKYU: --gpus=N only, 2026-11-08) ────────────────


def test_gpus_flag_asks_with_gpus_not_gres():
    script = render_staged_job_script(_job(needs_gpu=True, gres_gpus=1, gpu_flag="gpus", partition="gpu"))
    assert "#SBATCH --gpus=1" in script
    assert "--gres" not in script


def test_gpus_flag_asks_nothing_for_a_cpu_step():
    script = render_staged_job_script(_job(needs_gpu=False, gres_gpus=1, gpu_flag="gpus"))
    assert "--gpus" not in script and "--gres" not in script


def test_a_partition_gpu_request_still_wins_over_the_site_flag():
    gres = render_staged_job_script(_job(needs_gpu=True, gres_gpus=1, gpu_flag="gpus", gpu_request="gres", gres="gpu:X:2"))
    assert "#SBATCH --gres=gpu:X:2" in gres and "--gpus=" not in gres
    none = render_staged_job_script(_job(needs_gpu=True, gres_gpus=1, gpu_flag="gpus", gpu_request="none"))
    assert "--gres" not in none and "--gpus=" not in none


def test_an_unknown_gpu_flag_refuses_to_render():
    with pytest.raises(StepExecutionError, match="gpu_flag"):
        render_staged_job_script(_job(needs_gpu=True, gres_gpus=1, gpu_flag="gpu"))


# ── ADR-139 D-3: the loaded image is the one the run's plan signed ───────────

#: The fake node's archive, its ``.id`` and the image podman loads agree on
#: this id (the ``node`` fixture): what a replaced archive looks like to the
#: job when the plan signed another one.
ON_NODE = "f" * 64
SIGNED_CHECK = (
    '[[ "${_step_have}" == "${_step_signed}" ]] || _step_fatal 78 '
    '"the step image on the cluster is not the one the plan signed${_step_where:-}: '
    'expected ${_step_signed}, found ${_step_have}"'
)
NO_ARCH = (
    '    *) _step_fatal 78 "the plan signed no step image id for this '
    'architecture${_step_where:-} (${_step_arch})" ;;'
)


def _signed_here(image_id: str) -> tuple[tuple[str, str], ...]:
    return ((platform.machine(), image_id),)


def test_the_signed_id_is_compared_right_after_the_load_and_before_any_container():
    ids = (("aarch64", "a" * 64), ("x86_64", "b" * 64))
    lines = render_staged_job_script(_job(signed_image_ids=ids)).splitlines()
    loaded = lines.index("    echo '[umrs-step] image loaded from archive'")
    check = lines.index(SIGNED_CHECK)
    first_container = min(i for i, x in enumerate(lines) if "podman run " in x)
    assert (
        lines[check - 7 : check],
        loaded < check < first_container,
        [x for x in lines if "uname" in x],
    ) == (
        [
            '_step_arch="${_step_archive##*-}"',
            '_step_arch="${_step_arch%.tar}"',
            'case "${_step_arch}" in',
            f"    aarch64) _step_signed={'a' * 64} ;;",
            f"    x86_64) _step_signed={'b' * 64} ;;",
            NO_ARCH,
            "esac",
        ],
        True,
        # The architecture is read from the archive's name: no second uname.
        [x for x in lines if x.startswith("_step_archive=")],
    )


def test_a_job_without_a_signed_digest_is_the_script_it_was():
    plain = render_staged_job_script(_job())
    assert (
        render_staged_job_script(_job(signed_image_ids=None)) == plain,
        "_step_signed" in plain or "_step_arch=" in plain,
    ) == (True, False)


def test_a_signed_digest_with_no_usable_id_still_refuses_every_node():
    script = render_staged_job_script(_job(signed_image_ids=()))
    assert (NO_ARCH in script, SIGNED_CHECK in script) == (True, True)


def test_the_signed_script_is_valid_bash_and_names_no_host():
    script = render_staged_job_script(_job(signed_image_ids=_signed_here(ON_NODE)))
    proc = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
    fatal = [x for x in script.splitlines() if "plan signed" in x and "_step_fatal" in x]
    named = [x for x in fatal if "hostname" in x or "NODENAME" in x or "NODELIST" in x]
    assert (proc.returncode, proc.stderr, len(fatal), named) == (0, "", 2, [])


def test_signed_image_ids_reads_what_the_plan_signed():
    from umrs.server.slurm_step_executor import signed_image_ids

    digest = {
        "x86_64": {"image_id": "b" * 64, "archive_sha256": "c" * 64},
        "aarch64": {"image_id": "a" * 64},
        "riscv64": {"archive_sha256": "d" * 64},  # no image id: not covered
        "ppc64le": {"image_id": "'; rm -rf / #"},  # never reaches the script
        "x86_64; echo": {"image_id": "e" * 64},
    }
    assert (
        signed_image_ids({"ref": IMAGE, "digest": digest}, IMAGE),
        signed_image_ids({"ref": IMAGE, "digest": None}, IMAGE),
        signed_image_ids(None, IMAGE),
        # Signed, with nothing the job can compare: every node refuses.
        signed_image_ids({"ref": IMAGE, "digest": {"riscv64": {}}}, IMAGE),
    ) == ((("aarch64", "a" * 64), ("x86_64", "b" * 64)), None, None, ())


def test_a_digest_signed_for_another_reference_submits_nothing():
    from umrs.server.slurm_step_executor import SignedImageRefused, signed_image_ids

    signed = {"ref": "localhost/umrs-step:ffffffffffff", "digest": {"x86_64": {}}}
    with pytest.raises(SignedImageRefused) as refused:
        signed_image_ids(signed, IMAGE)
    assert (
        refused.value.final,
        refused.value.phase,
        "the plan signed the image 'localhost/umrs-step:ffffffffffff'" in str(refused.value),
        # Bound by name only: another reference with no digest is as before.
        signed_image_ids({"ref": "other:1", "digest": None}, IMAGE),
    ) == (True, "setup", True, None)


def _signed_ctx(signed):
    from umrs.server.step_executor import EXECUTOR_SIGNED_IMAGE_METADATA_KEY

    meta = {} if signed is None else {EXECUTOR_SIGNED_IMAGE_METADATA_KEY: signed}
    return StepContext(s3=None, input_bucket="b", input_keys=[], output_bucket="b-output",
                       metadata=meta, run_id="wf-1")  # fmt: skip


def _lane_executor() -> RemoteSlurmStepExecutor:
    return RemoteSlurmStepExecutor(
        ssh_config=SSHControlConfig(ssh_target="login"), time_limit="02:00:00",
        timeout_seconds=0, workdir_root="/r", image=IMAGE, image_archive_dir="/a",
        venue_script="/v.sh",
    )  # fmt: skip


def test_the_executor_hands_the_job_the_signed_ids_of_its_step():
    ex = _lane_executor()
    job = _StepJob("wf-1", "s1", 1, "umrs-step-wf-1-s1", "wf-1-s1-1-", workdir=WD)
    digest = {"x86_64": {"image_id": "b" * 64, "archive_sha256": "c" * 64}}
    signed = ex._job_script(job, _signed_ctx({"ref": IMAGE, "digest": digest}), IMAGE)
    unsigned = ex._job_script(job, _signed_ctx(None), IMAGE)
    by_name = ex._job_script(job, _signed_ctx({"ref": IMAGE, "digest": None}), IMAGE)
    assert (
        f"    x86_64) _step_signed={'b' * 64} ;;" in signed,
        SIGNED_CHECK in signed,
        "_step_signed" in unsigned,
        by_name == unsigned,
        ex.checks_signed_image,
    ) == (True, True, False, True, True)


def test_the_signed_image_never_reaches_the_steps_payload():
    from umrs.server.step_executor import EXECUTOR_SIGNED_IMAGE_METADATA_KEY

    ex = _lane_executor()
    digest = {"x86_64": {"image_id": "b" * 64}}
    signed = ex._payload("m:f", {}, _signed_ctx({"ref": IMAGE, "digest": digest}))
    assert (
        EXECUTOR_SIGNED_IMAGE_METADATA_KEY.encode() in signed,
        signed == ex._payload("m:f", {}, _signed_ctx(None)),
    ) == (False, True)


def test_a_loaded_image_with_the_signed_id_runs_the_step(node):
    proc = node["run"](signed_image_ids=_signed_here(ON_NODE))
    assert (
        proc.returncode,
        "[umrs-step] image is the one the plan signed" in proc.stdout,
        len(_step_runs(node["log"]())),
    ) == (0, True, 1), proc.stderr


def test_an_archive_replaced_with_its_id_runs_nothing_the_plan_did_not_sign(node):
    # The archive, its .id and the loaded image agree with each other (the
    # check the job always made passes); the plan signed another image.
    proc = node["run"](signed_image_ids=_signed_here("a" * 64))
    fatal = [x for x in proc.stderr.splitlines() if "FATAL" in x]
    assert (
        proc.returncode,
        fatal,
        [x for x in node["log"]() if x.startswith("run ")],
    ) == (
        78,
        [
            "[umrs-step] FATAL: the step image on the cluster is not the one the "
            f"plan signed: expected {'a' * 64}, found {ON_NODE}"
        ],
        [],
    )


def test_a_node_whose_architecture_the_plan_did_not_sign_runs_nothing(node):
    proc = node["run"](signed_image_ids=(("no_such_arch", ON_NODE),))
    fatal = [x for x in proc.stderr.splitlines() if "FATAL" in x]
    assert (
        proc.returncode,
        fatal,
        [x for x in node["log"]() if x.startswith("run ")],
    ) == (
        78,
        [
            "[umrs-step] FATAL: the plan signed no step image id for this "
            f"architecture ({platform.machine()})"
        ],
        [],
    )


def test_the_refusal_names_no_host(node):
    proc = node["run"](signed_image_ids=_signed_here("a" * 64))
    assert (platform.node() or "\0") not in proc.stderr
