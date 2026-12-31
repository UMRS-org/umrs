"""ADR-139 D-5, D-8: the staged job script of a step with a typed topology.

One allocation and one ``srun`` for every rank, never a job per rank; the
directives name nodes, ranks and GPUs per node; several ranks only with the
partition profile's leave, and a request beyond it is refused by name, never
cut to one node. Then the script itself run by bash against a fake ``srun``,
``scancel`` and ``podman``: every node prepares itself, rank 0 alone writes
the reply, one failed rank fails the job, and the watchdog's stop reaches
every rank.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest
from test_staged_job_script import DEFAULT_PROFILE, WD, _job
from umrs.pipeline_sdk.topology import StepTopology
from umrs.server.slurm_step_executor import (
    EndpointForward,
    RankPolicy,
    render_staged_job_script,
)
from umrs.server.staged_rank_script import (
    rank_podman_argv,
    ranked_srun_argv,
    render_rank_script,
)
from umrs.server.step_executor import StepExecutionError

TWO_BY_FOUR = StepTopology(
    node_count=2, gpus_per_node=4, ranks_per_node=4, cpus_per_task=8, parallelism="tasks"
)
OPEN = RankPolicy(max_nodes=4, launchers=("srun",), parallelism=("tasks",), network="host")


def _ranked(topology: StepTopology = TWO_BY_FOUR, policy: RankPolicy = OPEN, **overrides):
    values = {"needs_gpu": topology.gpus_per_node > 0, "gpu_flag": "gpus"}
    values.update(overrides)
    return _job(topology=topology, rank_policy=policy, **values)


def _directives(script: str) -> list[str]:
    return [line for line in script.splitlines() if line.startswith("#SBATCH")]


# ── one allocation ────────────────────────────────────────────────────────


def test_the_directives_name_nodes_ranks_and_gpus_per_node():
    assert _directives(render_staged_job_script(_ranked())) == [
        "#SBATCH --job-name=umrs-step-wf-0123456789-s1",
        "#SBATCH --comment=umrs-step:wf-0123456789ab:1",
        "#SBATCH --no-requeue",
        "#SBATCH --time=01:00:00",
        "#SBATCH --partition=ng-dgx-m0,ng-dgx-m1",
        "#SBATCH --account=cloud-users",
        "#SBATCH --nodes=2",
        "#SBATCH --ntasks-per-node=4",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --gpus-per-node=4",
        f"#SBATCH --output={WD}/log/slurm.out",
        f"#SBATCH --error={WD}/log/slurm.err",
    ]


@pytest.mark.parametrize(
    ("overrides", "line"),
    [
        ({"gpu_flag": "gres"}, "#SBATCH --gres=gpu:4"),
        ({"gpu_request": "gres", "gres": "gpu:a100:4"}, "#SBATCH --gres=gpu:a100:4"),
        ({"gpu_request": "gres"}, "#SBATCH --gres=gpu:4"),
    ],
)
def test_a_gres_request_already_counts_per_node(overrides, line):
    directives = _directives(render_staged_job_script(_ranked(**overrides)))
    assert line in directives
    assert not any("--gpus" in d for d in directives)


def test_a_whole_node_partition_asks_no_gpu_line_and_stays_exclusive():
    job = _ranked(gpu_request="none", exclusive=True)
    directives = _directives(render_staged_job_script(job))
    assert "#SBATCH --exclusive" in directives
    assert not any("--gres" in d or "--gpus" in d for d in directives)


def test_a_cpu_topology_asks_for_no_gpu():
    cpu = StepTopology(3, 0, ranks_per_node=16, cpus_per_task=2, parallelism="tasks")
    script = render_staged_job_script(_ranked(cpu))
    directives = _directives(script)
    assert "#SBATCH --nodes=3" in directives
    assert "#SBATCH --ntasks-per-node=16" in directives
    assert not any("--gres" in d or "--gpus" in d for d in directives)
    assert "nvidia.com/gpu" not in script


def test_every_rank_starts_from_one_srun_in_one_job():
    script = render_staged_job_script(_ranked())
    sruns = [line for line in script.splitlines() if line.startswith("srun ")]
    assert sruns == [
        "srun --nodes=2 --ntasks=8 --ntasks-per-node=4 --cpus-per-task=8 --mpi=none "
        '--kill-on-bad-exit=1 --label bash "${_step_rank_script}" 2>&1 | _step_log >&2'
    ]
    assert ranked_srun_argv(TWO_BY_FOUR)[2] == "--ntasks=8"  # world size, calculated
    # No job per rank: nothing in the script submits another.
    assert not [line for line in script.splitlines() if line.lstrip().startswith("sbatch")]


def test_the_batch_shell_writes_the_rank_script_and_names_rank_zeros_host():
    script = render_staged_job_script(_ranked())
    body = render_rank_script(_ranked(), TWO_BY_FOUR)
    assert f"_step_rank_script={WD}/log/rank.sh\n" in script
    assert f"<<'UMRS_STEP_RANK_SCRIPT_END'\n{body}\nUMRS_STEP_RANK_SCRIPT_END\n" in script
    assert 'UMRS_STEP_RANK0_HOST="$(hostname)"\nexport UMRS_STEP_RANK0_HOST\n' in script
    # Outside the rank script the batch shell starts no container.
    batch = script.replace(body, "")
    assert "podman" not in batch


def test_both_scripts_are_valid_bash():
    script = render_staged_job_script(_ranked(gpu_form="nvidia-devices"))
    body = render_rank_script(_ranked(gpu_form="nvidia-devices"), TWO_BY_FOUR)
    for text in (script, body):
        proc = subprocess.run(["bash", "-n"], input=text.encode(), capture_output=True)
        assert proc.returncode == 0, proc.stderr


# ── one rank ──────────────────────────────────────────────────────────────


def test_a_rank_runs_in_the_steps_posture_on_the_nodes_network():
    argv = rank_podman_argv(_ranked(), TWO_BY_FOUR)
    line = " ".join(argv)
    assert argv[:2] == ["podman", "run"]
    assert argv.count("--network=host") == 1
    assert "--network=none" not in argv
    kept = {"--pull=never", "--read-only", "--cap-drop=all", "--unsetenv-all"}
    assert kept <= set(argv)
    assert '--name "${_step_ctr}"' in line
    assert line.endswith('--entrypoint python "${_step_image}" -m umrs.server.step_worker')


def test_a_rank_mounts_the_staged_set_with_its_own_reply():
    argv = rank_podman_argv(_ranked(), TWO_BY_FOUR)
    at = [index + 1 for index, word in enumerate(argv) if word == "-v"]
    assert [argv[index] for index in at] == [
        f"{WD}/in:/work/in:ro",
        f"{WD}/out:/work/out:rw",
        f"{WD}/src:/src:ro",
        f"{WD}/input.pkl:/work/input.pkl:ro",
    ]
    assert '"${_step_reply[@]}"' in argv


def test_a_rank_is_told_its_place_and_nothing_else():
    line = " ".join(rank_podman_argv(_ranked(), TWO_BY_FOUR))
    names = [word.split("=", 1)[0].strip('"') for word in line.split(" -e ")[1:]]
    assert names[-12:] == [
        "UMRS_STEP_INPUT",
        "UMRS_STEP_OUTPUT_JSON",
        "UMRS_STEP_STAGED",
        "UMRS_STEP_SOURCE_DIR",
        "UMRS_STEP_RANK",
        "UMRS_STEP_WORLD_SIZE",
        "UMRS_STEP_NODE_INDEX",
        "UMRS_STEP_NODE_COUNT",
        "UMRS_STEP_LOCAL_RANK",
        "UMRS_STEP_RANKS_PER_NODE",
        "UMRS_STEP_GPUS_PER_NODE",
        "UMRS_STEP_RANK0_HOST",
    ]
    assert "-e UMRS_STEP_WORLD_SIZE=8 " in line
    assert "-e UMRS_STEP_GPUS_PER_NODE=4 " in line
    assert "AWS" not in line and "S3" not in line and "SLURM_JOB" not in line


def test_rank_zero_alone_mounts_the_reply_directory():
    body = render_rank_script(_ranked(), TWO_BY_FOUR)
    assert (
        'if [[ "${SLURM_PROCID}" == "0" ]]; then\n'
        f"    _step_reply=(-v {WD}/reply:/work/reply:rw)\n"
        "else\n"
        "    _step_reply=(--tmpfs /work/reply:rw,size=16m)\n"
        "fi\n"
    ) in body


def test_a_rank_names_its_own_container_profile_and_node_lock():
    body = render_rank_script(_ranked(), TWO_BY_FOUR)
    assert '_step_ctr="umrs-step-${SLURM_JOB_ID}-r${SLURM_PROCID}"' in body
    assert f'_step_seccomp={WD}/log/seccomp."${{SLURM_PROCID}}.json"' in body
    assert f'_step_lock_file={WD}/log/node."${{SLURM_NODEID}}.lock"' in body
    assert "/tmp/umrs" not in body  # no lock where another user can plant a name
    # A forked child that runs the trap never frees the rank's lock.
    assert 'if [[ -n "${_step_lock}" && "${BASHPID}" == "$$" ]]; then' in body


# ── failure messages: a node index, never a host name (ADR-139 D-6) ───────

# The job log's tail is the step error a client reads, so what a job script
# prints on failure is public text.
NODE_FAILURES = (
    "no NVIDIA device nodes${_step_where:-}",
    "podman venue could not be prepared${_step_where:-}",
    "no default seccomp profile${_step_where:-} (",
    "the step seccomp profile could not be written${_step_where:-}",
    "the step posture was refused${_step_where:-}: ",
    "--pids-limit=512 is not applied${_step_where:-} (",
)


def _missing(text: str, needles: tuple[str, ...]) -> list[str]:
    return [needle for needle in needles if needle not in text]


def test_a_rank_names_its_node_by_index_in_every_failure_message():
    job = _ranked(gpu_form="nvidia-devices", venue_script="/opt/venue.sh")
    body = render_rank_script(job, TWO_BY_FOUR)
    late = "the node was not prepared in time${_step_where:-}"
    where = '_step_where=" on node ${SLURM_NODEID}"'
    task_check = body.index("not started as a task of a Slurm job")
    assert (
        _missing(body, (*NODE_FAILURES, late, where)),
        "hostname" in body,
        task_check < body.index(where) < body.index(late),
    ) == ([], False, True)


def test_the_batch_shell_asks_the_host_name_for_rank_zero_only():
    job = _ranked(gpu_form="nvidia-devices", venue_script="/opt/venue.sh")
    script = render_staged_job_script(job)
    asked = [line for line in script.splitlines() if "hostname" in line]
    assert asked == ['UMRS_STEP_RANK0_HOST="$(hostname)"']


def test_the_single_pod_script_names_no_node_in_a_failure_message():
    forward = EndpointForward("10.0.0.5", 8000, "vllm", 1 << 20, 1 << 20, 1 << 24)
    script = render_staged_job_script(
        _job(
            needs_gpu=True,
            gpu_form="nvidia-devices",
            venue_script="/opt/venue.sh",
            endpoint=forward,
        )
    )
    # The phrase is set empty in the script itself, never taken from the
    # environment sbatch exports to the job.
    where = [line for line in script.splitlines() if "_step_where=" in line]
    assert (
        _missing(script, (*NODE_FAILURES, 'did not start"')),
        "hostname" in script,
        where,
    ) == ([], False, ['_step_where=""'])


def _venue_failure(script: str) -> str:
    """What the script's own venue line prints when the venue fails, run by
    bash with the script's own ``_step_where`` line (if it has one) on the
    allocation's second node."""
    needle = "podman venue could not be prepared"
    kept = [
        line for line in script.splitlines() if line.startswith("_step_where=") or needle in line
    ]
    program = [
        "set -euo pipefail",
        '_step_fatal() { printf \'%s\\n\' "$2" >&2; exit "$1"; }',
        "rivault_venue_prepare() { return 1; }",
        *kept,
    ]
    proc = subprocess.run(
        ["bash", "-c", "\n".join(program)],
        env={"PATH": os.environ["PATH"], "SLURM_JOB_ID": "4242", "SLURM_NODEID": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    return f"{proc.returncode}: {proc.stderr}"


def test_a_failed_node_is_reported_by_its_index_and_a_single_node_not_at_all():
    venue = "/opt/venue.sh"
    rank = render_rank_script(_ranked(venue_script=venue), TWO_BY_FOUR)
    single = render_staged_job_script(_job(venue_script=venue))
    assert (_venue_failure(rank), _venue_failure(single)) == (
        "75: podman venue could not be prepared on node 1\n",
        "75: podman venue could not be prepared\n",
    )


# ── one rank only: the single-pod script ──────────────────────────────────


def test_a_topology_of_one_rank_is_the_single_pod_script_with_its_counts():
    one = StepTopology(node_count=1, gpus_per_node=2, cpus_per_task=6)
    typed = render_staged_job_script(_ranked(one, RankPolicy(), gpu_flag="gpus"))
    plain = render_staged_job_script(_job(needs_gpu=True, gpu_flag="gpus", cpus=6, gres_gpus=2))
    assert typed == plain
    assert "#SBATCH --gpus=2" in _directives(typed)
    assert "srun" not in typed and "--network=host" not in typed


def test_an_untyped_job_is_rendered_as_before():
    script = render_staged_job_script(_job())
    assert "srun" not in script and "rank.sh" not in script
    assert "--nodes" not in script and "--ntasks" not in script


# ── refused, never cut to one node ────────────────────────────────────────


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        (RankPolicy(), "at most 1 node"),
        (replace(OPEN, max_nodes=1), "resources.node_count 2: partition"),
        (replace(OPEN, launchers=()), "resources.launcher 'srun' is not offered"),
        (replace(OPEN, parallelism=("mpi",)), "resources.parallelism 'tasks' is not offered"),
        (replace(OPEN, network="none"), "8 ranks cannot reach each other"),
        (replace(OPEN, network="bridge"), "rank network 'bridge' is not none|host"),
    ],
)
def test_several_ranks_need_the_partition_profiles_leave(policy, message):
    with pytest.raises(StepExecutionError, match=message) as refused:
        render_staged_job_script(_ranked(policy=policy))
    assert "nothing was submitted" in str(refused.value)


def test_two_ranks_on_one_node_need_the_network_leave_too():
    one_node = StepTopology(1, 2, ranks_per_node=2, parallelism="tasks")
    with pytest.raises(StepExecutionError, match="2 ranks cannot reach each other"):
        render_staged_job_script(_ranked(one_node, replace(OPEN, network="none")))
    assert "srun --nodes=1 --ntasks=2 " in render_staged_job_script(_ranked(one_node))


@pytest.mark.parametrize(
    "topology",
    [
        StepTopology(2, 4, parallelism="mpi"),
        StepTopology(2, 4, launcher="mpirun", parallelism="mpi"),
    ],
)
def test_a_launch_the_script_cannot_start_is_refused_whatever_a_profile_offers(topology):
    wide = replace(OPEN, launchers=("srun", "mpirun"), parallelism=("mpi", "tasks"))
    with pytest.raises(StepExecutionError, match="srun with tasks only"):
        render_staged_job_script(_ranked(topology, wide))


def test_a_routed_endpoint_is_not_shared_across_ranks():
    forward = EndpointForward("10.0.0.5", 8000, "vllm", 1 << 20, 1 << 20, 1 << 24)
    with pytest.raises(StepExecutionError, match="routed endpoint runs as one rank"):
        render_staged_job_script(_ranked(endpoint=forward))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"needs_gpu": False}, "gpus_per_node 4 does not match"),
        ({"gpu_request": "gres", "gres": "gpu:8"}, "gives 8 GPUs per node"),
    ],
)
def test_the_gpu_count_is_what_the_lane_and_the_partition_give(overrides, message):
    with pytest.raises(StepExecutionError, match=message):
        render_staged_job_script(_ranked(**overrides))
    one = StepTopology(node_count=1, gpus_per_node=4)
    with pytest.raises(StepExecutionError, match=message):
        render_staged_job_script(_ranked(one, RankPolicy(), **overrides))


# ── the scripts run by bash ───────────────────────────────────────────────

#: ``srun``: every rank as its own shell with the task numbers Slurm gives,
#: all at once; with ``--kill-on-bad-exit`` a failed rank ends the others,
#: and the exit code is that first failure's: a rank this fake ended itself
#: (143) is not the cause, and counting it made the result depend on which
#: ranks were still running.
FAKE_SRUN = r"""#!/usr/bin/env bash
state="${FAKE_STATE:?}"
printf '%s\n' "$*" >> "$state/srun.log"
nodes=1; per_node=1
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --nodes=*) nodes="${1#*=}" ;;
    --ntasks-per-node=*) per_node="${1#*=}" ;;
  esac
  shift
done
pids=()
for ((node = 0; node < nodes; node++)); do
  for ((local_id = 0; local_id < per_node; local_id++)); do
    SLURM_PROCID=$((node * per_node + local_id)) SLURM_NODEID="$node" \
      SLURM_LOCALID="$local_id" "$@" &
    pids+=("$!")
  done
done
printf '%s\n' "${pids[@]}" > "$state/srun_pids"
worst=0
for pid in "${pids[@]}"; do
  wait "$pid"; rc=$?
  if (( rc != 0 && worst == 0 )); then
    worst=$rc
    kill "${pids[@]}" 2>/dev/null
  fi
done
exit "$worst"
"""

#: ``scancel --signal=TERM <job>``: TERM to the tasks of the job's steps.
FAKE_SCANCEL = r"""#!/usr/bin/env bash
state="${FAKE_STATE:?}"
printf '%s\n' "$*" >> "$state/scancel.log"
[[ -f "$state/srun_pids" ]] || exit 1
xargs kill -TERM < "$state/srun_pids" 2>/dev/null
exit 0
"""

#: ``podman``: as the single-pod tests' fake, with containers known by name
#: (several run at once) and ``kill <name>`` ending that one.
FAKE_PODMAN = r"""#!/usr/bin/env bash
state="${FAKE_STATE:?}"
all="$*"
printf '%s\n' "${all//$'\n'/ }" >> "$state/podman.log"
while [[ "${1:-}" == --* ]]; do shift; done
store="$state/store.${SLURM_NODEID:-batch}"  # an image store is its node's
mkdir -p "$store"
case "$1" in
  info) echo "$state/seccomp_base.json" ;;
  image)
    if [[ "$4" == *Labels* ]]; then cat "$state/label"; exit 0; fi
    [[ -f "$store/have_id" ]] || exit 125
    cat "$store/have_id" ;;
  rmi) rm -f "$store/have_id" ;;
  load)
    [[ ! -e "$store/loading" ]] || echo "CONCURRENT LOAD" >> "$state/podman.log"
    : > "$store/loading"; sleep 0.2
    cp "$state/loaded_id" "$store/have_id"; rm -f "$store/loading" ;;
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
    if [[ "$*" == *pids.max* ]]; then echo 512; exit 0; fi
    name="$(sed -n 's/.*--name \([^ ]*\).*/\1/p' <<<"$*")"
    echo "$$" > "$state/pid.$name"
    if [[ -f "$state/run_script" ]]; then source "$state/run_script"; fi
    exit 0 ;;
  kill)
    [[ -f "$state/pid.$2" ]] || exit 1
    pkill -P "$(cat "$state/pid.$2")" 2>/dev/null
    kill "$(cat "$state/pid.$2")" 2>/dev/null
    rm -f "$state/pid.$2" ;;
  ps) : ;;
esac
"""


@pytest.fixture
def cluster(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fakes = {"srun": FAKE_SRUN, "scancel": FAKE_SCANCEL, "podman": FAKE_PODMAN}
    for name, text in fakes.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    (bin_dir / "squeue").write_text("#!/bin/bash\nexit 1\n")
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
    venue.write_text('rivault_venue_prepare() { echo "prepared $1 rank ${SLURM_PROCID}"; }\n')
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
    two_by_two = StepTopology(2, 0, ranks_per_node=2, parallelism="tasks")

    def run(topology: StepTopology = two_by_two, **overrides) -> subprocess.CompletedProcess:
        job = _ranked(
            topology,
            workdir=str(wd),
            image_archive_dir=str(archive_dir),
            venue_script=str(venue),
            **overrides,
        )
        script = render_staged_job_script(job)
        return subprocess.run(
            ["bash", "-c", script], env=env, capture_output=True, text=True, timeout=90
        )

    def log(name: str = "podman") -> list[str]:
        path = state / f"{name}.log"
        return path.read_text().splitlines() if path.exists() else []

    return {"run": run, "log": log, "state": state, "wd": wd}


def _is_rank_run(line: str) -> bool:
    probes = ("pids.max", "umrs-seccomp-base")
    return line.startswith("run ") and not any(probe in line for probe in probes)


def _rank_runs(log: list[str]) -> list[str]:
    return sorted(filter(_is_rank_run, log))


def _names(runs: list[str]) -> list[str]:
    return [line.split(" --name ")[1].split()[0] for line in runs]


def _having(runs: list[str], text: str) -> list[bool]:
    return [text in line for line in runs]


def test_every_rank_runs_once_in_one_allocation(cluster):
    proc = cluster["run"]()
    assert proc.returncode == 0, proc.stderr
    assert cluster["log"]("srun") == [
        "--nodes=2 --ntasks=4 --ntasks-per-node=2 --cpus-per-task=1 --mpi=none "
        f"--kill-on-bad-exit=1 --label bash {cluster['wd']}/log/rank.sh"
    ]
    runs = _rank_runs(cluster["log"]())
    assert _names(runs) == [f"umrs-step-4242-r{rank}" for rank in range(4)]
    assert _having(runs, "--network=host") == [True] * 4
    assert _having(runs, "--pull=never") == [True] * 4
    assert "pull" not in {line.split()[0] for line in cluster["log"]()}


def _seccomp_rule(cluster, rank: int) -> dict:
    path = cluster["wd"] / "log" / f"seccomp.{rank}.json"
    return json.loads(path.read_text())["syscalls"][-1]


def test_every_rank_prepares_its_node_under_its_own_profile(cluster):
    proc = cluster["run"]()
    assert proc.returncode == 0, proc.stderr
    said = proc.stderr + proc.stdout
    assert [f"prepared umrs-step-4242 rank {rank}" in said for rank in range(4)] == [True] * 4
    assert [_seccomp_rule(cluster, rank)["names"] for rank in range(4)] == [["fallocate"]] * 4
    runs = _rank_runs(cluster["log"]())
    profiles = [f"seccomp={cluster['wd']}/log/seccomp.{rank}.json " for rank in range(4)]
    assert [profile in line for profile, line in zip(profiles, runs, strict=True)] == [True] * 4


def test_one_rank_of_a_node_loads_the_image_and_the_lock_is_given_back(cluster):
    proc = cluster["run"]()
    assert proc.returncode == 0, proc.stderr
    log = cluster["log"]()
    # Two nodes, two ranks each: one load a node; the next rank finds it there.
    assert len([line for line in log if line.startswith("load ")]) == 2
    assert "CONCURRENT LOAD" not in log
    assert not list((cluster["wd"] / "log").glob("node.*.lock"))


#: A ``mkdir`` that reports success whenever the directory is there afterwards,
#: as the one of uutils coreutils does to both of two simultaneous calls.
LAX_MKDIR = """#!/bin/bash
"{real}" "$@" 2>/dev/null || [[ -d "${{@: -1}}" ]]
"""


def test_the_node_lock_does_not_trust_the_exit_code_of_mkdir(cluster):
    bin_dir = cluster["wd"].parent / "bin"
    (bin_dir / "mkdir").write_text(LAX_MKDIR.format(real=shutil.which("mkdir")))
    (bin_dir / "mkdir").chmod(0o755)
    proc = cluster["run"]()
    assert proc.returncode == 0, proc.stderr
    log = cluster["log"]()
    assert len([line for line in log if line.startswith("load ")]) == 2
    assert "CONCURRENT LOAD" not in log
    assert not list((cluster["wd"] / "log").glob("node.*.lock"))


def test_the_shell_takes_the_node_lock_exclusively():
    body = render_rank_script(_ranked(), TWO_BY_FOUR)
    taking = body.split("_step_lock_file=")[1].split('_step_lock="${_step_lock_file}"')[0]
    assert 'until ( set -o noclobber; : > "${_step_lock_file}" ) 2>/dev/null; do' in taking
    assert "mkdir" not in taking


def test_a_term_during_lock_release_does_not_remove_the_next_ranks_lock(cluster):
    # Model the next rank acquiring the lock immediately after this rank's
    # rm, then deliver TERM before the old shell can finish releasing it.
    bin_dir = cluster["wd"].parent / "bin"
    real_rm = shutil.which("rm")
    assert real_rm is not None
    (bin_dir / "rm").write_text(
        f"""#!/bin/bash
"{real_rm}" "$@"
rc=$?
lock="${{@: -1}}"
if [[ "$lock" == *node.0.lock && ! -e "$FAKE_STATE/rm-injected" ]]; then
  : > "$FAKE_STATE/rm-injected"
  : > "$lock"
  kill -TERM "$PPID"
fi
exit "$rc"
"""
    )
    (bin_dir / "rm").chmod(0o755)
    topology = StepTopology(2, 0, ranks_per_node=2, parallelism="tasks")
    job = _ranked(
        topology,
        workdir=str(cluster["wd"]),
        image_archive_dir=str(cluster["wd"].parent / "images"),
        venue_script=str(cluster["wd"].parent / "venue.sh"),
    )
    script = cluster["wd"] / "log" / "rank.sh"
    script.write_text(render_rank_script(job, topology))
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_STATE": str(cluster["state"]),
        "FAKE_PYTHON": sys.executable,
        "SLURM_JOB_ID": "4242",
        "SLURM_PROCID": "0",
        "SLURM_NODEID": "0",
        "SLURM_LOCALID": "0",
        "UMRS_STEP_RANK0_HOST": "rank0",
        "WD": str(cluster["wd"]),
    }
    proc = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 143, proc.stderr
    assert (cluster["wd"] / "log" / "node.0.lock").is_file()


def test_rank_zero_alone_gets_the_reply_directory(cluster):
    assert cluster["run"]().returncode == 0
    runs = _rank_runs(cluster["log"]())
    reply = f"-v {cluster['wd']}/reply:/work/reply:rw"
    assert _having(runs, reply) == [True, False, False, False]
    assert _having(runs, "--tmpfs /work/reply:rw,size=16m") == [False, True, True, True]


def _place(rank: int, host: str) -> str:
    return (
        f"-e UMRS_STEP_RANK={rank} -e UMRS_STEP_WORLD_SIZE=4 "
        f"-e UMRS_STEP_NODE_INDEX={rank // 2} -e UMRS_STEP_NODE_COUNT=2 "
        f"-e UMRS_STEP_LOCAL_RANK={rank % 2} -e UMRS_STEP_RANKS_PER_NODE=2 "
        f"-e UMRS_STEP_GPUS_PER_NODE=0 -e UMRS_STEP_RANK0_HOST={host}"
    )


def test_each_rank_is_told_its_place_by_slurms_task_numbers(cluster):
    assert cluster["run"]().returncode == 0
    runs = _rank_runs(cluster["log"]())
    host = platform.node().split(".")[0]
    assert [_place(rank, host) in line for rank, line in enumerate(runs)] == [True] * 4


def test_one_failed_rank_fails_the_job(cluster):
    (cluster["state"] / "run_script").write_text(
        'if [[ "$name" == umrs-step-4242-r2 ]]; then exit 7; fi\n'
    )
    proc = cluster["run"]()
    assert proc.returncode == 7, proc.stderr
    kills = [line for line in cluster["log"]() if line.startswith("kill ")]
    assert "kill umrs-step-4242-r2" in kills  # each rank's trap, its own container


def test_a_rank_outside_a_slurm_task_does_not_start(cluster, tmp_path):
    cluster["run"]()
    script = cluster["wd"] / "log" / "rank.sh"
    proc = subprocess.run(
        ["bash", str(script)],
        env={"PATH": os.environ["PATH"], "SLURM_JOB_ID": "4242"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 78
    assert "not started as a task of a Slurm job" in proc.stderr


def test_the_watchdog_stop_reaches_every_rank_and_fails_the_job(cluster):
    (cluster["state"] / "run_script").write_text(
        'head -c 4096 /dev/zero > "$WD/out/big.$name"; sleep 60\n'
    )
    proc = cluster["run"](watch_seconds=1, max_out_bytes=4096)
    assert proc.returncode == 137, proc.stderr
    assert "passed their caps" in proc.stderr
    assert (cluster["wd"] / "log" / "watchdog.stop").exists()
    assert cluster["log"]("scancel")[0] == "--signal=TERM 4242"
    kills = {line for line in cluster["log"]() if line.startswith("kill ")}
    assert kills == {f"kill umrs-step-4242-r{rank}" for rank in range(4)}


# ── ADR-139 D-3: every node's loaded image is the one the plan signed ────────

ON_NODE = "f" * 64  # the id the fake cluster's archive, .id and load agree on


def _signed_here(image_id: str) -> tuple[tuple[str, str], ...]:
    return ((platform.machine(), image_id),)


def test_every_rank_compares_its_nodes_image_with_the_signed_id():
    job = _ranked(signed_image_ids=(("aarch64", "a" * 64),), venue_script="/opt/venue.sh")
    body = render_rank_script(job, TWO_BY_FOUR).splitlines()
    batch = render_staged_job_script(job)
    check = (
        '[[ "${_step_have}" == "${_step_signed}" ]] || _step_fatal 78 '
        '"the step image on the cluster is not the one the plan signed${_step_where:-}: '
        'expected ${_step_signed}, found ${_step_have}"'
    )
    no_arch = (
        '    *) _step_fatal 78 "the plan signed no step image id for this '
        'architecture${_step_where:-} (${_step_arch})" ;;'
    )
    first_container = min(i for i, x in enumerate(body) if "podman run " in x)
    assert (
        f"    aarch64) _step_signed={'a' * 64} ;;" in body,
        no_arch in body,
        body.index(check) < first_container,
        # The rank script is embedded once: each node runs the comparison.
        batch.count(check),
        "_step_signed" in "\n".join(render_rank_script(_ranked(), TWO_BY_FOUR).splitlines()),
    ) == (True, True, True, 1, False)


def test_ranks_run_when_every_node_holds_the_signed_image(cluster):
    proc = cluster["run"](signed_image_ids=_signed_here(ON_NODE))
    assert (proc.returncode, len(_rank_runs(cluster["log"]()))) == (0, 4), proc.stderr


#: The rank script gives its node lock back by ``BASHPID`` (bash 4): under an
#: older bash (macOS ships 3.2) a rank that fails while it holds the lock
#: leaves it, and the other ranks wait for it.
needs_bash4 = pytest.mark.skipif(
    platform.system() != "Linux", reason="a failed rank's lock release needs bash 4"
)


@needs_bash4
def test_no_rank_runs_an_image_the_plan_did_not_sign(cluster):
    proc = cluster["run"](signed_image_ids=_signed_here("a" * 64))
    said = "the step image on the cluster is not the one the plan signed on node "
    found = f": expected {'a' * 64}, found {ON_NODE}"
    assert (
        proc.returncode,
        said in proc.stderr and found in proc.stderr,
        _rank_runs(cluster["log"]()),
        (platform.node() or "\0") in proc.stderr,
    ) == (78, True, [], False), proc.stderr


@needs_bash4
def test_no_rank_runs_on_an_architecture_the_plan_did_not_sign(cluster):
    proc = cluster["run"](signed_image_ids=(("no_such_arch", ON_NODE),))
    said = "the plan signed no step image id for this architecture on node "
    assert (
        proc.returncode,
        said in proc.stderr,
        _rank_runs(cluster["log"]()),
    ) == (78, True, []), proc.stderr
