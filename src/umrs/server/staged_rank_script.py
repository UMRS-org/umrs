"""The staged job script of a step with a typed topology (ADR-139 D-5, D-8).

One step attempt is one Slurm allocation: ``--nodes`` and
``--ntasks-per-node`` on the one job, and one ``srun`` inside it that starts
every rank. Never one job per rank.

A topology of one rank is the single-pod script with the topology's own CPU
and GPU counts. More ranks need the partition profile's leave
(:class:`~umrs.server.slurm_step_executor.RankPolicy`): the nodes, the
launcher, the parallelism and a network on which ranks reach each other. A
request beyond it is refused by name; it is never cut to what the partition
gives.

Each rank is its own container in the step's posture, started by a rank
script the job writes into ``log/`` (no pod mounts it):

- every node prepares itself (venue, image from the archive, seccomp profile,
  pids probe), one rank of a node at a time;
- rank 0 alone mounts ``reply/``, so it writes the step's reply; the other
  ranks get a small tmpfs there;
- a rank that fails ends the others (``--kill-on-bad-exit``), and the job's
  exit code is the worst rank's;
- the watchdog cannot kill one pod: it signals the job's steps until they
  are gone, and each rank's trap kills its own container.
"""

from __future__ import annotations

import shlex
from dataclasses import replace

from umrs.orchestrator import partition_choice as pc
from umrs.pipeline_sdk.topology import StepTopology

from . import slurm_step_executor as staged
from .step_executor import StepExecutionError

#: The (launcher, parallelism) pairs this script can start: ``srun`` starts
#: the ranks as Slurm tasks that find each other by themselves (the rank
#: environment below). An MPI world needs the site's PMI inside each
#: container; no profile can offer it until a script here renders it.
RANK_LAUNCH_MODES = frozenset({("srun", "tasks")})
RANK_NETWORKS = ("none", "host")
#: ``/work/reply`` of a rank other than 0: its reply is not the step's.
_RANK_REPLY_TMPFS = "16m"
#: Half-second waits for the node's preparation lock (10 minutes).
_LOCK_TICKS = 1200
_RANK_SCRIPT_END = "UMRS_STEP_RANK_SCRIPT_END"
_NOTHING = "; nothing was submitted"


def _refuse(message: str) -> StepExecutionError:
    return StepExecutionError("setup", message + _NOTHING)


def _checked_topology(job: staged.StagedJob) -> StepTopology:
    """The job's topology; its GPU count must be what the lane decided
    (``needs_gpu``), and what the partition's fixed gres gives a node."""
    topology = job.topology
    if topology is None:
        raise StepExecutionError("setup", "the job has no typed topology")
    if job.needs_gpu != (topology.gpus_per_node > 0):
        raise _refuse(
            f"resources.gpus_per_node {topology.gpus_per_node} does not match "
            f"the lane's GPU decision for this step (GPU: {job.needs_gpu})"
        )
    fixed = pc.gres_gpu_count(job.gres) if job.gpu_request == pc.GPU_REQUEST_GRES else 0
    if fixed and topology.gpus_per_node not in (0, fixed):
        raise _refuse(
            f"partition {job.partition} gives {fixed} GPUs per node "
            f"({job.gres}); resources.gpus_per_node is {topology.gpus_per_node}"
        )
    return topology


def rank_policy_refusal(
    partition: str, policy: staged.RankPolicy, topology: StepTopology
) -> str:
    """Why *partition*'s profile does not give a step of several ranks what
    *topology* asks for, or ""."""
    where = f"partition {partition}"
    checks = (
        (
            policy.network not in RANK_NETWORKS,
            f"{where}: rank network {policy.network!r} is not {'|'.join(RANK_NETWORKS)}",
        ),
        (
            topology.node_count > policy.max_nodes,
            (
                f"resources.node_count {topology.node_count}: {where} gives a "
                f"step at most {policy.max_nodes} node(s)"
            ),
        ),
        (
            topology.launcher not in policy.launchers,
            f"resources.launcher {topology.launcher!r} is not offered on {where}",
        ),
        (
            topology.parallelism not in policy.parallelism,
            f"resources.parallelism {topology.parallelism!r} is not offered on {where}",
        ),
        (
            policy.network != "host",
            (
                f"{topology.world_size} ranks cannot reach each other: {where} "
                "gives a step no allocation-local network"
            ),
        ),
    )
    return next((message for failed, message in checks if failed), "")


def _check_policy(job: staged.StagedJob, topology: StepTopology) -> None:
    """Several ranks only as far as the partition's profile says."""
    refusal = rank_policy_refusal(job.partition, job.rank_policy, topology)
    if refusal:
        raise _refuse(refusal)


def _check_launch(job: staged.StagedJob, topology: StepTopology) -> None:
    """What this script cannot start, whatever a profile offers."""
    if (topology.launcher, topology.parallelism) not in RANK_LAUNCH_MODES:
        raise _refuse(
            f"the staged lane does not start launcher {topology.launcher!r} "
            f"with parallelism {topology.parallelism!r} yet (srun with tasks only)"
        )
    if job.endpoint is not None:
        raise _refuse(
            "a step with a routed endpoint runs as one rank: its socket is "
            "not shared across ranks"
        )


def _per_node(line: str) -> str:
    """``--gpus=`` counts the whole job; a topology counts GPUs per node."""
    head = "#SBATCH --gpus="
    if not line.startswith(head):
        return line
    return "#SBATCH --gpus-per-node=" + line[len(head) :]


def _ranked_directives(job: staged.StagedJob, topology: StepTopology) -> list[str]:
    """The single-pod directives with the topology's counts, plus the nodes
    and the ranks of a node. ``--gres`` already counts per node."""
    base = replace(
        job,
        topology=None,
        cpus=topology.cpus_per_task,
        gres_gpus=topology.gpus_per_node,
    )
    lines = staged._staged_directives(base)
    at = lines.index(f"#SBATCH --cpus-per-task={topology.cpus_per_task}")
    lines[at:at] = [
        f"#SBATCH --nodes={topology.node_count}",
        f"#SBATCH --ntasks-per-node={topology.ranks_per_node}",
    ]
    return [_per_node(line) for line in lines]


_FATAL_LINES = (
    "_step_fatal() {",
    "    printf '[umrs-step] FATAL: %s\\n' \"$2\" >&2",
    '    exit "$1"',
    "}",
)
_TRAP_LINES = (
    "trap _step_cleanup EXIT",
    "trap 'exit 143' TERM",
    "trap 'exit 130' INT",
    "",
)


def _ranked_prologue() -> list[str]:
    """The batch shell holds no pod: its trap ends the watchdog only. The
    ranks end with their step (scancel and a time limit signal every step
    of the job), each through its own trap."""
    return [
        "",
        "set -euo pipefail",
        "umask 077",
        '_step_watch_pid=""',
        *_FATAL_LINES,
        "_step_cleanup() {",
        "    trap '' TERM INT",
        '    if [[ -n "${_step_watch_pid}" ]]; then',
        '        kill "${_step_watch_pid}" 2>/dev/null || true',
        "    fi",
        "}",
        *_TRAP_LINES,
    ]


def _ranked_kill_lines(job: staged.StagedJob) -> list[str]:
    """The watchdog's stop for several ranks: the marker first, as for one
    pod, then TERM to the job's steps on every tick until the run lines end
    the watchdog. The batch shell is not signalled (scancel leaves it out),
    so it still turns the marker into a failed job; a step that starts after
    a tick is reached by the next."""
    return [
        f"_step_stop={shlex.quote(job.workdir + '/log/watchdog.stop')}",
        'rm -f -- "${_step_stop}"',
        "_step_watch_kill() {",
        '    : > "${_step_stop}"',
        "    printf '[umrs-step] FATAL: %s\\n' \"$1\" >&2",
        "    while :; do",
        '        scancel --signal=TERM "${SLURM_JOB_ID}" >/dev/null 2>&1 || true',
        f"        sleep {int(job.watch_seconds)} </dev/null >/dev/null 2>&1 || return",
        "    done",
        "}",
    ]


def _rank_prologue() -> list[str]:
    """A rank is a Slurm task of this job or nothing; its trap kills its own
    container, and gives back the node's lock if it holds it."""
    task = " && ".join(
        f'"${{{name}:-}}" =~ ^[0-9]+$'
        for name in ("SLURM_JOB_ID", "SLURM_PROCID", "SLURM_NODEID", "SLURM_LOCALID")
    )
    return [
        "#!/bin/bash",
        "set -euo pipefail",
        "umask 077",
        *_FATAL_LINES,
        staged._or_fatal(
            f"[[ {task} ]]", staged._EX_CONFIG, "not started as a task of a Slurm job"
        ),
        staged._or_fatal(
            '[[ "${UMRS_STEP_RANK0_HOST:-}" =~ ^[A-Za-z0-9._-]+$ ]]',
            staged._EX_CONFIG,
            "the job named no host for rank 0",
        ),
        # After the check above, so the index is a number. Failure messages
        # tell the nodes of the allocation apart by it, never by host name:
        # they end in the step error a client reads (ADR-139 D-6).
        '_step_where=" on node ${SLURM_NODEID}"',
        '_step_ctr="umrs-step-${SLURM_JOB_ID}-r${SLURM_PROCID}"',
        '_step_lock=""',
        "_step_cleanup() {",
        "    trap '' TERM INT",
        '    podman kill "${_step_ctr}" >/dev/null 2>&1 || true',
        '    podman rm -f "${_step_ctr}" >/dev/null 2>&1 || true',
        # Only the rank's own shell gives the lock back: a child forked for
        # a substitution that is signalled before it resets its traps would
        # run this too, and free a lock the rank still holds.
        '    if [[ -n "${_step_lock}" && "${BASHPID}" == "$$" ]]; then',
        '        rm -f -- "${_step_lock}" 2>/dev/null || true',
        "    fi",
        "}",
        # Defer TERM/INT while releasing: cleanup must not remove a lock
        # acquired by the next rank after this rank's rm. The signal is
        # still honoured after ownership is cleared; a failed rm keeps
        # ownership so the existing EXIT cleanup can retry it.
        "_step_release_lock() {",
        '    local lock="${_step_lock}"',
        "    local rc=0",
        "    local signal=0",
        "    trap 'signal=143' TERM",
        "    trap 'signal=130' INT",
        '    rm -- "${lock}" || rc=$?',
        "    if (( rc == 0 )); then",
        '        _step_lock=""',
        "    fi",
        "    trap 'exit 143' TERM",
        "    trap 'exit 130' INT",
        "    if (( signal )); then",
        '        exit "${signal}"',
        "    fi",
        '    return "${rc}"',
        "}",
        *_TRAP_LINES,
    ]


def _rank_lock_lines(job: staged.StagedJob) -> list[str]:
    """One rank of a node at a time prepares the node: the image store and
    the venue are the node's, and the ranks of a node start together. The
    lock is a file in ``log/`` (the job's own, 0700 tree: not ``/tmp``,
    where another user could plant a name), one per node.

    The shell itself takes the lock: under ``noclobber`` a redirection
    creates the file with ``O_EXCL``, so of two ranks that start together
    exactly one succeeds. No tool's exit code decides who holds it: the
    ``mkdir`` of uutils coreutils (Ubuntu 25.10 and later) reports success
    to both of two simultaneous calls for one name."""
    lock = shlex.quote(job.workdir + "/log/node.") + '"${SLURM_NODEID}.lock"'
    late = f"the node was not prepared in time{staged._WHERE}"
    return [
        f"_step_lock_file={lock}",
        "_step_waited=0",
        'until ( set -o noclobber; : > "${_step_lock_file}" ) 2>/dev/null; do',
        "    _step_waited=$((_step_waited + 1))",
        f"    if (( _step_waited > {_LOCK_TICKS} )); then",
        f'        _step_fatal {staged._EX_TEMPFAIL} "{late}"',
        "    fi",
        "    sleep 0.5",
        "done",
        '_step_lock="${_step_lock_file}"',
        "",
    ]


def _rank_env(topology: StepTopology) -> list[str]:
    """What a rank knows of its place: values of the topology, and the task
    numbers Slurm gave it (checked to be digits by the prologue)."""
    return [
        '-e "UMRS_STEP_RANK=${SLURM_PROCID}"',
        f"-e UMRS_STEP_WORLD_SIZE={int(topology.world_size)}",
        '-e "UMRS_STEP_NODE_INDEX=${SLURM_NODEID}"',
        f"-e UMRS_STEP_NODE_COUNT={int(topology.node_count)}",
        '-e "UMRS_STEP_LOCAL_RANK=${SLURM_LOCALID}"',
        f"-e UMRS_STEP_RANKS_PER_NODE={int(topology.ranks_per_node)}",
        f"-e UMRS_STEP_GPUS_PER_NODE={int(topology.gpus_per_node)}",
        '-e "UMRS_STEP_RANK0_HOST=${UMRS_STEP_RANK0_HOST}"',
    ]


def rank_podman_argv(job: staged.StagedJob, topology: StepTopology) -> list[str]:
    """``podman run`` of one rank: the step's posture on the node's network
    (the profile's leave, checked before), the staged mounts with
    ``${_step_reply[@]}`` for ``/work/reply``, the step's names and the
    rank's. No other ``-e``."""
    posture = [
        "--network=host" if part == "--network=none" else part
        for part in staged._pod_posture(job, '"${_step_ctr}"')
    ]
    parts = [*staged._podman_run(job), *posture]
    for entry, target, mode in staged._STAGED_MOUNTS:
        if entry != "reply":
            parts += ["-v", shlex.quote(f"{job.workdir}/{entry}:{target}:{mode}")]
    parts.append('"${_step_reply[@]}"')
    for assignment in staged._STAGED_ENV:
        parts += ["-e", assignment]
    parts += _rank_env(topology)
    if job.needs_gpu:
        parts += staged._staged_gpu_devices(job)
    return [
        *parts,
        *staged._pod_command(
            '"${_step_image}"', "python", "-m", "umrs.server.step_worker"
        ),
    ]


def _rank_run_lines(job: staged.StagedJob, topology: StepTopology) -> list[str]:
    """The rank's pod in the background and a ``wait``: a TERM then reaches
    the shell's trap at once (it kills the container), not after a pod that
    ignores the signal. Rank 0 alone writes into ``reply/``."""
    reply = shlex.quote(f"{job.workdir}/reply:/work/reply:rw")
    return [
        'if [[ "${SLURM_PROCID}" == "0" ]]; then',
        f"    _step_reply=(-v {reply})",
        "else",
        f"    _step_reply=(--tmpfs /work/reply:rw,size={_RANK_REPLY_TMPFS})",
        "fi",
        "set +e",
        " ".join(rank_podman_argv(job, topology)) + " &",
        'wait "$!"',
        "_step_rc=$?",
        "set -e",
        'exit "${_step_rc}"',
    ]


def render_rank_script(job: staged.StagedJob, topology: StepTopology) -> str:
    """What every rank runs on its node. Its profile is its own file: the
    ranks of a job do not share one across nodes."""
    seccomp = shlex.quote(job.workdir + "/log/seccomp.") + '"${SLURM_PROCID}.json"'
    lines = _rank_prologue() + _rank_lock_lines(job)
    lines += staged._staged_venue_lines(job.venue_script)
    lines += staged._staged_image_lines(job.image, job.image_archive_dir)
    lines += staged._signed_image_lines(job)
    lines += staged._staged_trusted_image_lines(job)
    lines += staged._staged_seccomp_lines(job, seccomp)
    lines += staged._staged_pids_lines(job) + staged._staged_stale_lines()
    lines += ["_step_release_lock", ""]
    lines += staged._staged_gpu_lines(job) + _rank_run_lines(job, topology)
    return "\n".join(lines)


def _rank_script_lines(job: staged.StagedJob, topology: StepTopology) -> list[str]:
    """The job writes the rank script next to its logs (the workdir is on the
    filesystem every node of the allocation sees) and names rank 0's host:
    the batch shell runs on the allocation's first node, where ``srun``
    starts task 0."""
    body = render_rank_script(job, topology)
    if _RANK_SCRIPT_END in body:
        raise StepExecutionError("setup", "the rank script cannot be embedded")
    return [
        f"_step_rank_script={shlex.quote(job.workdir + '/log/rank.sh')}",
        f"cat > \"${{_step_rank_script}}\" <<'{_RANK_SCRIPT_END}'",
        body,
        _RANK_SCRIPT_END,
        'UMRS_STEP_RANK0_HOST="$(hostname)"',
        "export UMRS_STEP_RANK0_HOST",
        "",
    ]


def ranked_srun_argv(topology: StepTopology) -> list[str]:
    """The one ``srun`` of the job: every rank of the allocation, no MPI
    plugin, the ranks' lines labelled, and the rest ended when one fails."""
    return [
        "srun",
        f"--nodes={int(topology.node_count)}",
        f"--ntasks={int(topology.world_size)}",
        f"--ntasks-per-node={int(topology.ranks_per_node)}",
        f"--cpus-per-task={int(topology.cpus_per_task)}",
        "--mpi=none",
        "--kill-on-bad-exit=1",
        "--label",
        "bash",
        '"${_step_rank_script}"',
    ]


def _ranked_run_lines(topology: StepTopology) -> list[str]:
    """As for one pod: not started once the watchdog stopped the step, the
    job's exit code is ``srun``'s (the worst rank's), and
    :data:`~umrs.server.slurm_step_executor._EX_STOPPED` whenever the
    watchdog stopped it."""
    stopped = '[[ ! -e "${_step_stop}" ]]'
    why = "the watchdog stopped the step"
    return [
        staged._or_fatal(stopped, staged._EX_STOPPED, f"{why} before it ran"),
        "set +e",
        " ".join(ranked_srun_argv(topology)) + " 2>&1 | _step_log >&2",
        "_step_rc=$?",
        'kill "${_step_watch_pid}" 2>/dev/null',
        'wait "${_step_watch_pid}" 2>/dev/null',
        '_step_watch_pid=""',
        "set -e",
        staged._or_fatal(
            stopped, staged._EX_STOPPED, f"{why} (srun exit ${{_step_rc}})"
        ),
        'exit "${_step_rc}"',
        "",
    ]


def render_typed_job_script(job: staged.StagedJob) -> str:
    """The sbatch script of a step with a typed topology."""
    topology = _checked_topology(job)
    if topology.world_size == 1:
        single = replace(
            job,
            topology=None,
            cpus=topology.cpus_per_task,
            gres_gpus=topology.gpus_per_node,
        )
        return staged.render_staged_job_script(single)
    _check_policy(job, topology)
    _check_launch(job, topology)
    lines = _ranked_directives(job, topology) + _ranked_prologue()
    lines += _rank_script_lines(job, topology)
    lines += staged._staged_watch_lines(job, _ranked_kill_lines(job))
    lines += _ranked_run_lines(topology)
    return "\n".join(lines)
