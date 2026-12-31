"""Slurm step executor — runs user workflow steps as Slurm jobs.

This executor follows the same pattern as the existing
:class:`SlurmPodmanBackend` for vLLM/BentoML: it submits a Slurm job
to a GPU compute node, which runs the step inside a podman container.

Flow:
    1. Serialize step entrypoint, config, and StepContext to ``input.pkl``
       using the same nested ``ctx`` payload as PodmanExecutor (includes
       ``parent_results`` / ``input_keys`` for multi-step DAGs)
    2. Generate an sbatch script that:
       - Allocates GPU resources on a compute node
       - Runs ``podman run`` with ``UMRS_STEP_INPUT`` / ``UMRS_STEP_OUTPUT``
         pointing at the bind-mounted pickle files
       - Invokes ``python -m umrs.server.step_worker``
    3. Submit via ``sbatch``
    4. Poll ``squeue`` for completion
    5. Read ``output.pkl`` reply dict and return the :class:`StepResult`

The executor is selected by setting ``UMRS_STEP_EXECUTOR=slurm``.

This module also holds what the front-end lane
(:mod:`umrs.server.remote_slurm_step_executor`, ADR-074) shares with it: the
terminal Slurm states, the queue/run :class:`PollClock` and the staged job
script (:func:`render_staged_job_script`, build spec 2026-09-26 §7) — the
hardened podman argv that mounts only the workdir's ``in``/``out``/``reply``/
``src`` and ``input.pkl``, never the workdir itself, and bounds what the step
can write to the shared filesystem while it runs (a per-file size limit, a
capped log, a watchdog on ``out/`` and ``reply/``).
"""

from __future__ import annotations

import logging
import os
import pickle
import re
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

from umrs.orchestrator import partition_choice as pc
from umrs.pipeline_sdk.step import StepContext, StepResult
from umrs.pipeline_sdk.topology import StepTopology
from umrs.shared.slurm_accounting import TERMINAL_FAILURES

from .step_allocation import ALLOC_NODES_KEY, alloc_nodes
from .step_executor import (
    _PAYLOAD_MAX_BYTES,
    EXECUTOR_GPU_METADATA_KEY,
    EXECUTOR_IMAGE_METADATA_KEY,
    EXECUTOR_SOURCE_DIR_ENV_VAR,
    EXECUTOR_SOURCE_DIR_METADATA_KEY,
    StepExecutionError,
    StepExecutor,
    _serialise_ctx_payload,
    _serialise_s3_client_config,
    _worker_metadata,
)
from .step_host_names import text_without_host_names
from .step_reply import (
    check_reply_size,
    json_reply_path,
    reply_max_bytes,
    result_from_json,
    result_from_legacy_pickle,
)

logger = logging.getLogger(__name__)

#: Waiting for a node; a job seen here again after RUNNING was requeued.
QUEUED_STATES = frozenset(
    {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED"}
)
UNKNOWN = "UNKNOWN"
UNREACHABLE = "UNREACHABLE"
#: Past the job's own ``--time`` before the executor gives up on it: above
#: RCCS KillWait (120 s) plus the epilog, so a Slurm TIMEOUT settles first.
WALL_GRACE_SEC = 300
#: How long the job state may stay unreadable over SSH before giving up.
UNREACHABLE_BUDGET_SEC = 600


def read_slurm_account(job_id: str, run: Any = None) -> str:
    """The account Slurm reports for an existing job, or ``""`` if unknown.

    Resume/adoption uses this instead of relabelling an older job with a
    newly configured allocation. An empty answer is never treated as proof.
    """
    cmd = [
        "sacct",
        "--job",
        str(job_id),
        "--format=Account",
        "--noheader",
        "--parsable2",
    ]
    runner = run or _run_local
    try:
        result = runner(cmd, timeout=15)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return ""
    if result.returncode != 0:
        return ""
    for line in result.stdout.splitlines():
        account = line.split("|", 1)[0].strip()
        if account:
            return account
    return ""


def _with_slurm_account(accounting: dict[str, Any], parts: list[str]) -> dict[str, Any]:
    """Add Slurm's account only when the installed sacct returns it."""
    if len(parts) > 2 and parts[2].strip():
        return {**accounting, "account": parts[2].strip()}
    return accounting


def _with_alloc_nodes(accounting: dict[str, Any], parts: list[str]) -> dict[str, Any]:
    """Add the node count Slurm allocated (``AllocNodes``, ADR-139 D-6) when
    the installed sacct returns one. A count only: the node list is not asked
    for. :func:`stamp_slurm_accounting` leaves it out of a step result; it is
    evidence for the job's allocation record alone."""
    nodes = alloc_nodes(parts[3]) if len(parts) > 3 else None
    if nodes is None:
        return accounting
    return {**accounting, ALLOC_NODES_KEY: nodes}


def measure_slurm_accounting(
    job_id: str,
    run: Any = None,
) -> dict[str, Any]:
    """D-36 leg B: sacct-measured cost for a FINISHED slurm job.

    One ``sacct -o Elapsed,AllocTRES%gres,Account,AllocNodes`` read → seconds
    × GPUs, plus the account and the allocated node count Slurm itself reports
    when available.
    Empty dict when sacct is unavailable or answers garbage — unmeasured,
    never approximated (ADR-067's never-approximate rule).
    """
    from umrs.shared.slurm_accounting import (
        measured_gpu_seconds,
        parse_alloc_tres_gpus,
        parse_slurm_elapsed,
    )

    cmd = [
        "sacct",
        "--job",
        str(job_id),
        "--format=Elapsed,AllocTRES%gres,Account,AllocNodes",
        "--noheader",
        "--parsable2",
    ]
    runner = run or _run_local
    try:
        result = runner(cmd, timeout=15)
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return {}
    if result.returncode != 0 or not result.stdout.strip():
        return {}
    parts = result.stdout.strip().splitlines()[0].split("|")
    elapsed = parse_slurm_elapsed(parts[0]) if parts else None
    gpus = parse_alloc_tres_gpus(parts[1]) if len(parts) > 1 else 0
    if elapsed is None:
        return {}
    accounting = {
        "job_id": str(job_id),
        "elapsed_seconds": elapsed,
        "gpus": gpus,
        "gpu_seconds": measured_gpu_seconds(elapsed, gpus),
    }
    return _with_alloc_nodes(_with_slurm_account(accounting, parts), parts)


def _run_local(cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess:
    """Local Slurm CLI call (the submit host has sbatch/squeue/sacct)."""
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )


def stamp_slurm_accounting(result: Any, accounting: dict[str, Any]) -> Any:
    """Stamp measured accounting onto a StepResult's ``extra`` bag.

    Only stamps when the measurement is real (non-empty) — unmeasured
    steps carry nothing, never an invented zero. The allocated node count
    is not stamped: it belongs to the job's allocation record (ADR-139 D-6),
    and the result's ``slurm`` entry keeps the keys it always had."""
    if not accounting or not isinstance(result.extra, dict):
        return result
    kept = {key: value for key, value in accounting.items() if key != ALLOC_NODES_KEY}
    result.extra["slurm"] = kept
    return result


#: An OCI image reference: registry/name[:tag][@digest] characters only. The
#: image lands in a generated shell script, so anything else is refused.
_IMAGE_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@+-]{0,511}")


def _checked_image(image: str) -> str:
    """*image* when it is a plain image reference; StepExecutionError otherwise."""
    if not _IMAGE_REF_RE.fullmatch(image):
        raise StepExecutionError(
            "setup",
            f"container image {image[:80]!r} is not a plain image reference "
            "(registry/name[:tag][@digest])",
        )
    return image


def _s3_env_args(s3_config: dict[str, Any]) -> list[str]:
    """S3 endpoint/region env for the worker pod (never a credential)."""
    args: list[str] = []
    endpoint = (
        s3_config.get("endpoint_url")
        or os.environ.get("S3_ENDPOINT_URL")
        or os.environ.get("MINIO_ENDPOINT")
    )
    if endpoint:
        # S3_ENDPOINT_URL is canonical (ADR-055); MINIO_ENDPOINT kept for older workers.
        args.extend(
            [
                "-e",
                shlex.quote(f"S3_ENDPOINT_URL={endpoint}"),
                "-e",
                shlex.quote(f"MINIO_ENDPOINT={endpoint}"),
            ]
        )
    region = s3_config.get("region_name") or os.environ.get("AWS_REGION")
    if region:
        args.extend(["-e", shlex.quote(f"AWS_REGION={region}")])
    # No credential value ever reaches the job script or the pod (ADR-074).
    return args


def _podman_run_argv(
    *,
    network: str,
    workdir: str,
    input_rel: str,
    output_rel: str,
    source_dir: str,
    needs_gpu: bool,
    s3_config: dict[str, Any],
    image: str,
) -> list[str]:
    """The step worker's ``podman run`` argv (env-var file transport —
    argv paths alone are ignored by ``step_worker.main()`` unless
    ``UMRS_STEP_*`` is set; same contract as PodmanExecutor)."""
    parts = [
        "podman",
        "run",
        "--rm",
        f"--network={shlex.quote(network)}",
        "-v",
        f"{shlex.quote(workdir)}:/work",
        "-e",
        f"UMRS_STEP_INPUT=/work/{input_rel}",
        "-e",
        f"UMRS_STEP_OUTPUT=/work/{output_rel}",
        # ADR-074 D-6: the reply the server reads is data (JSON); output.pkl
        # stays for images that predate it.
        "-e",
        f"UMRS_STEP_OUTPUT_JSON=/work/{os.path.splitext(output_rel)[0]}.json",
    ]
    if source_dir:
        # User step modules live outside the image (uploaded bundle):
        # mount the tree read-only at the same absolute path and tell
        # the worker to put it on sys.path. Requires the path to be
        # visible from the compute node (shared filesystem).
        parts.extend(
            [
                "-v",
                f"{shlex.quote(source_dir)}:{shlex.quote(source_dir)}:ro",
                "-e",
                f"{EXECUTOR_SOURCE_DIR_ENV_VAR}={shlex.quote(source_dir)}",
            ]
        )
    if needs_gpu:
        # Match PodmanExecutor device CDI form (site-dependent).
        parts.extend(["--device", "nvidia.com/gpu=all"])
    parts.extend(_s3_env_args(s3_config))
    parts.extend(
        [
            shlex.quote(image),
            "python",
            "-m",
            "umrs.server.step_worker",
        ]
    )
    return parts


def slurm_duration_seconds(text: str) -> float | None:
    """A Slurm duration (``[D-]HH:MM:SS``, ``MM:SS``, bare minutes) in seconds."""
    from umrs.shared.slurm_accounting import parse_slurm_elapsed

    raw = str(text or "").strip()
    if raw.isdigit():  # Slurm reads a bare number as minutes
        return float(int(raw) * 60)
    return parse_slurm_elapsed(raw)


@dataclass
class PollClock:
    """Separate queue and run clocks (build spec §8).

    Queue wait is bounded by ``queue_timeout``; Slurm's ``--time`` counts from
    job start, so the run clock starts at the first state past the queue and
    allows the job's own limit plus :data:`WALL_GRACE_SEC`. A job seen queued
    again after it ran was requeued, and Slurm grants the re-run a fresh
    ``--time``, so both clocks restart. An unreadable state (SSH or the Slurm
    CLI failing) is bounded by ``unreachable_budget`` on its own.
    """

    queue_timeout: float
    wall_seconds: float
    unreachable_budget: float = UNREACHABLE_BUDGET_SEC
    submitted: float = field(default_factory=time.monotonic)
    running_since: float | None = None
    unreachable_since: float | None = None

    def observe(self, state: str) -> None:
        now = time.monotonic()
        if state != UNREACHABLE:
            self.unreachable_since = None
        elif self.unreachable_since is None:
            self.unreachable_since = now
        if state in QUEUED_STATES:
            if self.running_since is not None:
                logger.warning("Slurm step job requeued; its clocks restart")
                self.running_since, self.submitted = None, now
        elif state not in (UNKNOWN, UNREACHABLE) and self.running_since is None:
            self.running_since = now

    def expired(self) -> str | None:
        """Why polling must stop now, or None."""
        now = time.monotonic()
        if self.unreachable_since is not None:
            lasted = now - self.unreachable_since
            if lasted >= self.unreachable_budget:
                return f"state unreadable over SSH for {int(lasted)}s"
        if self.running_since is None:
            if now - self.submitted > self.queue_timeout:
                return f"still queued after {int(self.queue_timeout)}s (queue_timeout)"
            return None
        if now - self.running_since > self.wall_seconds + WALL_GRACE_SEC:
            return (
                f"ran past its {int(self.wall_seconds)}s time limit "
                f"(+{WALL_GRACE_SEC}s grace)"
            )
        return None


#: The step container's contract label (``docker/Containerfile.step``).
STEP_CONTRACT_LABEL = "org.umrs.step-contract"
STEP_CONTRACT_VERSION = "1"
#: Exit codes of the job script: 75 = transient, 78 = configuration.
_EX_TEMPFAIL = 75
_EX_CONFIG = 78
#: The watchdog stopped the step (as a pod SIGKILL would end: 128 + 9).
_EX_STOPPED = 137
_ARCHIVE_PART_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RUN_TAG_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
#: What the step container may write to the job's Slurm log (Lustre): the
#: head live, the tail (where a traceback lands) at the end; the middle of an
#: over-long log is dropped.
LOG_HEAD_BYTES = 63 * 1024 * 1024
LOG_TAIL_BYTES = 1024 * 1024
#: How often the job's watchdog measures ``out/`` and ``reply/``.
WATCH_SECONDS = 15


def image_archive_stem(image: str) -> str:
    """``<name>-<tag>`` of the archive a node loads *image* from: the stager
    saves ``localhost/umrs-step:<sha12>`` as ``umrs-step-<sha12>-<arch>.tar``."""
    leaf = image.rsplit("/", 1)[-1]
    name, _, tag = leaf.partition(":")
    tag = tag or "latest"
    if "@" in leaf or not (
        _ARCHIVE_PART_RE.fullmatch(name) and _ARCHIVE_PART_RE.fullmatch(tag)
    ):
        raise StepExecutionError(
            "setup",
            f"image {image!r} has no archive name on this lane "
            "(expected [registry/]name:tag, no digest)",
        )
    return f"{name}-{tag}"


#: What a staged job says when its node holds another image than the one the
#: run's plan signed (ADR-139 D-3), and when the plan signed image ids but
#: none for the node's architecture. The job's log tail is the step's error,
#: so these texts are also how the runner knows the failure: another attempt
#: would load the same archive, so the step is not retried.
SIGNED_IMAGE_MISMATCH = "the step image on the cluster is not the one the plan signed"
SIGNED_IMAGE_NO_ARCH = "the plan signed no step image id for this architecture"
SIGNED_IMAGE_REFUSALS = (SIGNED_IMAGE_MISMATCH, SIGNED_IMAGE_NO_ARCH)
#: An architecture as ``uname -m`` prints it, and an image id as podman does.
_SIGNED_ARCH_RE = re.compile(r"[A-Za-z0-9_]{1,32}")
_SIGNED_ID_RE = re.compile(r"[0-9a-f]{64}")


class SignedImageRefused(StepExecutionError):
    """The step would run another image than its plan signed. Final: the
    runner does not retry it, since nothing an attempt does changes it."""

    final = True


def _signed_ids(digest: Any) -> list[tuple[str, str]]:
    """``(architecture, image id)`` of each entry of a signed *digest* that
    names an image id. An entry with an archive hash alone names none: the
    job does not hash the archive, so that architecture is not covered."""
    entries = digest.items() if isinstance(digest, dict) else ()
    pairs = [
        (str(arch), entry.get("image_id"))
        for arch, entry in entries
        if isinstance(entry, dict)
    ]
    return [
        (arch, image_id)
        for arch, image_id in pairs
        if isinstance(image_id, str)
        and _SIGNED_ARCH_RE.fullmatch(arch)
        and _SIGNED_ID_RE.fullmatch(image_id)
    ]


def signed_image_ids(signed: Any, image: str) -> tuple[tuple[str, str], ...] | None:
    """The image ids the run's plan signed for *image*, by node architecture
    (:attr:`StagedJob.signed_image_ids`); *signed* is the step's entry of the
    plan's ``step_images`` as the runner hands it over.

    None when the run was not started by a plan, or its plan signed no
    digest for the step (``digest: null``: the image is bound by its name
    only): the job then checks what it checked before. A signed digest for
    another reference than the one the lane resolved is refused here,
    before anything is submitted: its ids say nothing about *image*."""
    if not isinstance(signed, dict) or signed.get("digest") is None:
        return None
    if signed.get("ref") != image:
        raise SignedImageRefused(
            "setup",
            f"the plan signed the image {signed.get('ref')!r} for this step, "
            f"not {image!r}; nothing was submitted",
        )
    return tuple(sorted(_signed_ids(signed["digest"])))


#: ADR-109 D-5: the step's socket to its routed endpoint, in the pod and in
#: the forwarder (``reply/endpoint.sock`` on the node), and its env name.
ENDPOINT_SOCKET_ENV = "UMRS_STEP_ENDPOINT_SOCKET"
ENDPOINT_SOCKET_PATH = "/run/umrs/endpoint.sock"
#: The forwarder's credential file in the workdir (0600, written by the
#: helper's ``put``): mounted into the forwarder only, never into the pod.
ENDPOINT_CREDENTIAL_FILE = "endpoint.json"
_ENDPOINT_FORWARDER = "umrs.server.step_endpoint_forwarder"
#: Half-second ticks the job waits for the forwarder's socket.
_ENDPOINT_START_TICKS = 120


@dataclass(frozen=True)
class EndpointForward:
    """The routed endpoint a step reaches through its socket (ADR-109 D-5):
    the one upstream, its kind (the paths it allows) and the byte caps. The
    credential is not here: it is a file only the forwarder reads."""

    host: str
    port: int
    kind: str
    max_request_bytes: int
    max_response_bytes: int
    max_total_bytes: int


@dataclass(frozen=True)
class RankPolicy:
    """What a partition's profile lets a typed step ask for (ADR-139 D-8).
    The default lets no step span nodes or start a second rank: a site says
    each leave by name, and a request beyond it is refused, never cut."""

    #: Nodes one step attempt may span.
    max_nodes: int = 1
    #: The ``launcher`` and ``parallelism`` values the partition offers.
    launchers: tuple[str, ...] = ()
    parallelism: tuple[str, ...] = ()
    #: How the ranks of one allocation reach each other: "none" (they
    #: cannot, so a step has one rank) or "host" (each rank's container is
    #: on its node's network). "host" is the site's statement that the
    #: reach of its compute nodes is the reach it gives a step: UMRS adds
    #: no filter to it. Never implied by anything else.
    network: str = "none"


@dataclass(frozen=True)
class StagedJob:
    """Everything the staged job script is rendered from."""

    workdir: str
    job_name: str
    attempt: int
    #: The run id as ``--comment`` carries it (reconciliation matches it).
    run_tag: str
    partition: str
    account: str
    cpus: int
    memory: str
    time_limit: str
    gres_gpus: int
    image: str
    image_archive_dir: str
    venue_script: str
    needs_gpu: bool
    #: ADR-139 D-3: ``(architecture, image id)`` pairs the run's plan signed
    #: for :attr:`image` (:func:`signed_image_ids`). None: no plan, or a plan
    #: that signed no digest, so the job compares with the archive's ``.id``
    #: alone. Otherwise the loaded image must also carry the id signed for
    #: the node's architecture, and a node of another architecture runs
    #: nothing.
    signed_image_ids: tuple[tuple[str, str], ...] | None = None
    #: ``step_executor.gpu_form`` — the devices a step that needs a GPU gets
    #: (:data:`STAGED_GPU_DEVICES`).
    gpu_form: str = "cdi"
    #: The partition profile's GPU request (ADR-109 D-3): "" the site-wide
    #: ``gres_gpus`` rule, "none" never ``--gres``, "gres" ``--gres=<gres>``
    #: (else ``gpu:<gres_gpus>``) for a step that needs a GPU.
    gpu_request: str = ""
    gres: str = ""
    #: ``step_executor.gpu_flag`` for the site-wide rule (``gpu_request`` ""):
    #: "gres" ``--gres=gpu:<gres_gpus>`` or "gpus" ``--gpus=<gres_gpus>``.
    gpu_flag: str = "gres"
    #: The partition allocates whole nodes: the job says ``--exclusive``.
    exclusive: bool = False
    #: The site's platform step image (``UMRS_STEP_IMAGE``): trusted code that
    #: writes the step's seccomp profile and probes its pids limit, whatever
    #: image the step itself runs (ADR-110 D-6). Empty: the step image IS the
    #: platform image.
    platform_image: str = ""
    #: ``--pids-limit`` (0 omits it and its check).
    pids_limit: int = 512
    #: ``--cgroups=disabled``: the venue grants the job no cgroup to create
    #: the container's in; the container stays in the job's Slurm cgroup.
    cgroups_disabled: bool = False
    #: ``--ulimit nproc`` (0 omits it): a process bound without a cgroup.
    nproc_limit: int = 0
    #: ``--ulimit fsize``: no file the step writes grows past this.
    max_file_bytes: int = 8 * 1024**3
    #: The watchdog stops the step once ``out/`` + ``reply/`` pass these.
    max_out_entries: int = 40_008
    max_out_bytes: int = 32 * 1024**3 + 4 * 1024**2
    #: The watchdog stops the step below this much free space on the
    #: workdir's filesystem (0: no floor) — a bound no permission can hide.
    min_free_bytes: int = 0
    #: ``--deadline=now+N``: Slurm itself ends a job that could no longer
    #: finish N s after submission (0: none), even one no server chases.
    deadline_seconds: int = 0
    watch_seconds: int = WATCH_SECONDS
    log_head_bytes: int = LOG_HEAD_BYTES
    log_tail_bytes: int = LOG_TAIL_BYTES
    #: ADR-109 D-5: the step's routed endpoint, reached through a forwarder
    #: and a socket; None: no forwarder, no socket, no env name.
    endpoint: EndpointForward | None = None
    #: The step's typed topology (ADR-139 D-3); None: the untyped request,
    #: rendered as before. With one, ``cpus`` and ``gres_gpus`` are not read:
    #: the topology names both.
    topology: StepTopology | None = None
    #: What the partition's profile allows a typed step.
    rank_policy: RankPolicy = RankPolicy()


#: The step container's posture (ADR-074 D-4, build spec §7). ``--user``
#: must be explicit: the image's USER 65534 cannot read the 0700 workdir.
#: ``--http-proxy=false``: podman would copy the job's (login session's)
#: ``*_proxy`` variables into the container, a proxy URL may carry a password.
#: The image's config does not reach the pod (ADR-110 D-6): no Env
#: (``--unsetenv-all``, then :data:`_POD_BASE_ENV`), no VOLUME
#: (``--image-volume=ignore``), a fixed WORKDIR, and every container names its
#: ``--entrypoint`` (:func:`_pod_command`), so no image ENTRYPOINT runs.
_POD_POSTURE = (
    "--rm",
    "--init",
    "--pull=never",
    "--network=none",
    "--http-proxy=false",
    "--unsetenv-all",
    "--image-volume=ignore",
    "--workdir=/tmp",
    "--read-only",
    "--tmpfs /tmp:rw,size=4g",
    "--cap-drop=all",
    "--security-opt no-new-privileges",
    "--userns=keep-id",
    '--user "$(id -u):$(id -g)"',
)
#: The pod's process environment besides the step's four names: the platform
#: step image's own values (docker/Containerfile.step and its python:3.11-slim
#: base), set explicitly after ``--unsetenv-all`` — the platform image runs as
#: before, and no image (an allow-listed one included) adds or changes any.
_POD_BASE_ENV = (
    "PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME=/tmp",
    "LANG=C.UTF-8",
    "PYTHONUNBUFFERED=1",
    "PYTHONDONTWRITEBYTECODE=1",
)


def _podman_run(job: StagedJob) -> list[str]:
    """``podman run`` — without a cgroup, with the cgroupfs manager pinned: the
    systemd manager (the containers.conf default on systemd hosts) would put
    conmon in a user@ scope outside the job's Slurm cgroup, and the container
    would outlive scancel (peer review 2026-09-26)."""
    if job.cgroups_disabled:
        return ["podman", "--cgroup-manager=cgroupfs", "run"]
    return ["podman", "run"]


def _pod_posture(job: StagedJob, name: str, *, seccomp: bool = True) -> list[str]:
    """``podman run`` options for container *name* (a shell word); with
    *seccomp*, the node's default profile in which ``fallocate`` fails
    (``${_step_seccomp}``, :func:`_staged_seccomp_lines`)."""
    parts = [*_POD_POSTURE[:2], f"--name {name}", *_POD_POSTURE[2:]]
    parts += [f"-e {assignment}" for assignment in _POD_BASE_ENV]
    if seccomp:
        parts.append('--security-opt seccomp="${_step_seccomp}"')
    if job.cgroups_disabled:
        parts.append("--cgroups=disabled")
    elif job.pids_limit > 0:
        parts.append(f"--pids-limit={int(job.pids_limit)}")
    if job.nproc_limit > 0:
        parts.append(f"--ulimit nproc={int(job.nproc_limit)}")
    return [*parts, f"--ulimit fsize={int(job.max_file_bytes)}"]


def _pod_command(image: str, entrypoint: str, *args: str) -> list[str]:
    """``--entrypoint <entrypoint> <image> <args>``: the command is ours,
    never the image's ENTRYPOINT (ADR-110 D-6)."""
    return ["--entrypoint", entrypoint, image, *args]


#: (workdir entry, container path, mode) — the workdir itself, its job
#: script and its Slurm logs are never mounted.
_STAGED_MOUNTS = (
    ("in", "/work/in", "ro"),
    ("out", "/work/out", "rw"),
    ("reply", "/work/reply", "rw"),
    ("src", "/src", "ro"),
    ("input.pkl", "/work/input.pkl", "ro"),
)
_STAGED_ENV = (
    "UMRS_STEP_INPUT=/work/input.pkl",
    "UMRS_STEP_OUTPUT_JSON=/work/reply/output.json",
    "UMRS_STEP_STAGED=1",
    "UMRS_STEP_SOURCE_DIR=/src",
)


#: ``step_executor.gpu_form`` -> the ``podman run`` devices of a step that
#: needs a GPU: the NVIDIA CDI spec, the ROCm device nodes (AMD), or the
#: NVIDIA device nodes + driver libraries found on the node at job time
#: (``${_step_gpu[@]}``, :func:`_staged_gpu_lines`) — RCCS GB10: podman 4.9.3
#: there cannot resolve ``nvidia.com/gpu=all`` (R2 2026-10-01; the serving
#: path maps devices directly for the same reason, x_nvidia-override.yaml).
#: ``step_executor.gpu_flag`` values: how a GPU step asks Slurm (--gres / --gpus).
STAGED_GPU_FLAGS: tuple[str, ...] = ("gres", "gpus")

STAGED_GPU_DEVICES: dict[str, tuple[str, ...]] = {
    "cdi": ("--device", "nvidia.com/gpu=all"),
    "rocm": ("--device", "/dev/kfd", "--device", "/dev/dri"),
    "nvidia-devices": ('"${_step_gpu[@]}"',),
}

#: The host NVIDIA user-space libraries a step container needs to talk to the
#: driver (the step image ships none), bound read-only at the host path from
#: the first library directory that holds them.
_NVIDIA_HOST_LIBS = (
    "libcuda.so.1",
    "libnvidia-ml.so.1",
    "libnvidia-ptxjitcompiler.so.1",
)
_NVIDIA_LIB_DIRS = (
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
)
_NVIDIA_DEVICE_GLOBS = (
    "/dev/nvidia[0-9]*",
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-caps/nvidia-cap[0-9]*",
)


def _staged_gpu_devices(job: StagedJob) -> tuple[str, ...]:
    devices = STAGED_GPU_DEVICES.get(job.gpu_form)
    if devices is None:
        raise StepExecutionError(
            "setup",
            f"step_executor.gpu_form {job.gpu_form!r} is not "
            f"{'|'.join(STAGED_GPU_DEVICES)}",
        )
    return devices


def _staged_gpu_lines(job: StagedJob) -> list[str]:
    """``${_step_gpu[@]}`` for the ``nvidia-devices`` form: the NVIDIA device
    nodes and host driver libraries present on THIS node (nothing is
    mapped that does not exist); a GPU step on a node without them fails by
    name before the pod starts."""
    if not (job.needs_gpu and job.gpu_form == "nvidia-devices"):
        return []
    libs = " ".join(_NVIDIA_HOST_LIBS)
    dirs = " ".join(_NVIDIA_LIB_DIRS)
    return [
        "_step_gpu=()",
        f"for _d in {' '.join(_NVIDIA_DEVICE_GLOBS)}; do",
        '    [[ -e "${_d}" ]] && _step_gpu+=(--device "${_d}")',
        "done",
        _or_fatal(
            "[[ ${#_step_gpu[@]} -gt 0 ]]",
            _EX_CONFIG,
            f"no NVIDIA device nodes{_WHERE}",
        ),
        f"for _l in {libs}; do",
        f"    for _p in {dirs}; do",
        '        if [[ -e "${_p}/${_l}" ]]; then',
        '            _step_gpu+=(-v "${_p}/${_l}:${_p}/${_l}:ro")',
        "            break",
        "        fi",
        "    done",
        "done",
        "",
    ]


def staged_podman_argv(job: StagedJob) -> list[str]:
    """``podman run`` for a staged step; ``${_step_image}`` is set by the
    image-ensure lines. No other ``-e`` — the step gets files only, and,
    with a routed endpoint, its socket (ADR-109 D-5)."""
    parts = [*_podman_run(job), *_pod_posture(job, '"${_step_ctr}"')]
    for entry, target, mode in _staged_mounts(job):
        parts += ["-v", shlex.quote(f"{job.workdir}/{entry}:{target}:{mode}")]
    for assignment in _staged_env(job):
        parts += ["-e", assignment]
    if job.needs_gpu:
        parts += _staged_gpu_devices(job)
    return [
        *parts,
        *_pod_command('"${_step_image}"', "python", "-m", "umrs.server.step_worker"),
    ]


def _staged_mounts(job: StagedJob) -> tuple[tuple[str, str, str], ...]:
    """The pod's mounts: the staged set, plus the endpoint socket when the
    step has a routed endpoint (never the credential file)."""
    if job.endpoint is None:
        return _STAGED_MOUNTS
    return (*_STAGED_MOUNTS, ("reply/endpoint.sock", ENDPOINT_SOCKET_PATH, "rw"))


def _staged_env(job: StagedJob) -> tuple[str, ...]:
    """The step's four names, plus ``UMRS_STEP_ENDPOINT_SOCKET`` when a
    forwarder runs (ADR-109 D-5)."""
    if job.endpoint is None:
        return _STAGED_ENV
    return (*_STAGED_ENV, f"{ENDPOINT_SOCKET_ENV}={ENDPOINT_SOCKET_PATH}")


def _forwarder_argv(job: StagedJob, fwd: EndpointForward) -> list[str]:
    """``podman run`` of the forwarder: trusted code from the platform step
    image (``${_step_trusted}``) in the step's posture, except its network:
    the host's (rootless: the job user's own reach, no listener — it serves
    only the socket), so it can open TCP to the one upstream. It sees the
    step's ``reply/`` (where its socket lives) and the credential file."""
    posture = [
        "--network=host" if part == "--network=none" else part
        for part in _pod_posture(job, '"${_step_ctr}-endpoint"')
    ]
    mounts = (
        f"{job.workdir}/reply:{ENDPOINT_SOCKET_PATH.rsplit('/', 1)[0]}:rw",
        f"{job.workdir}/{ENDPOINT_CREDENTIAL_FILE}:/umrs-endpoint.json:ro",
    )
    args = (
        ("--socket", ENDPOINT_SOCKET_PATH),
        ("--credential", "/umrs-endpoint.json"),
        ("--upstream", f"{fwd.host}:{int(fwd.port)}"),
        ("--kind", fwd.kind),
        ("--max-request-bytes", str(int(fwd.max_request_bytes))),
        ("--max-response-bytes", str(int(fwd.max_response_bytes))),
        ("--max-total-bytes", str(int(fwd.max_total_bytes))),
    )
    command = _pod_command(
        '"${_step_trusted}"',
        "python",
        "-I",
        "-m",
        _ENDPOINT_FORWARDER,
        *(shlex.quote(word) for pair in args for word in pair),
    )
    volumes = [word for m in mounts for word in ("-v", shlex.quote(m))]
    return [*_podman_run(job), *posture, *volumes, *command]


def _staged_endpoint_lines(job: StagedJob) -> list[str]:
    """ADR-109 D-5: start the step's forwarder and wait for its socket; a
    forwarder that does not come up fails the job before the step runs.
    The EXIT trap stops it after the step (:func:`_staged_prologue`)."""
    if job.endpoint is None:
        return []
    sock = shlex.quote(f"{job.workdir}/reply/endpoint.sock")
    return [
        "# ADR-109 D-5: the step reaches its routed endpoint through a socket.",
        f"_step_sock={sock}",
        " ".join(_forwarder_argv(job, job.endpoint)) + " >&2 &",
        "_step_fwd_pid=$!",
        f"for _ in $(seq 1 {_ENDPOINT_START_TICKS}); do",
        '    [[ -S "${_step_sock}" ]] && break',
        '    kill -0 "${_step_fwd_pid}" 2>/dev/null || break',
        "    sleep 0.5",
        "done",
        _or_fatal(
            '[[ -S "${_step_sock}" ]]',
            _EX_CONFIG,
            "the endpoint forwarder did not start",
        ),
        "",
    ]


def _staged_directives(job: StagedJob) -> list[str]:
    if not _RUN_TAG_RE.fullmatch(job.run_tag):
        raise StepExecutionError(
            "setup", f"run tag {job.run_tag[:80]!r} cannot go into --comment"
        )
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job.job_name}",
        f"#SBATCH --comment=umrs-step:{job.run_tag}:{int(job.attempt)}",
        "#SBATCH --no-requeue",
        f"#SBATCH --time={job.time_limit}",
        f"#SBATCH --partition={job.partition}",
    ]
    if job.account:
        lines.append(f"#SBATCH --account={job.account}")
    lines.append(f"#SBATCH --cpus-per-task={int(job.cpus)}")
    # Partitions such as RCCS ng-dgx-m* reject --mem and --gres.
    if job.memory.strip():
        lines.append(f"#SBATCH --mem={job.memory}")
    lines += _staged_gpu_request_lines(job)
    if job.deadline_seconds > 0:
        lines.append(f"#SBATCH --deadline=now+{int(job.deadline_seconds)}")
    lines += [
        f"#SBATCH --output={job.workdir}/log/slurm.out",
        f"#SBATCH --error={job.workdir}/log/slurm.err",
    ]
    return lines


def _staged_gpu_request_lines(job: StagedJob) -> list[str]:
    """``--gres`` / ``--gpus`` (a step that needs a GPU, as its partition's
    profile asks: ADR-109 D-3, else the site's ``gpu_flag``) and
    ``--exclusive`` (a whole-node partition)."""
    if job.gpu_flag not in STAGED_GPU_FLAGS:
        raise StepExecutionError(
            "setup", f"step_executor.gpu_flag {job.gpu_flag!r} is not gres|gpus"
        )
    request = _staged_gpu_request(job) if job.needs_gpu else None
    lines = [f"#SBATCH {request}"] if request else []
    if job.exclusive:
        lines.append("#SBATCH --exclusive")
    return lines


def _staged_gpu_request(job: StagedJob) -> str | None:
    """The GPU option of a step that needs one: the site-wide rule (profile
    ``gpu_request`` "") with ``gpu_flag`` "gpus" asks ``--gpus=<n>`` (RIKYU
    refuses ``--gres=gpu:N``); otherwise ``--gres`` as the profile asks."""
    if job.gpu_flag == "gpus" and not job.gpu_request and job.gres_gpus > 0:
        return f"--gpus={int(job.gres_gpus)}"
    legacy = f"gpu:{int(job.gres_gpus)}" if job.gres_gpus > 0 else None
    try:
        gres = pc.gres_request(job.gpu_request, job.gres, job.gres_gpus, legacy)
    except ValueError as exc:
        raise StepExecutionError("setup", str(exc)) from exc
    return f"--gres={gres}" if gres else None


def _endpoint_stop_lines(job: StagedJob) -> list[str]:
    """The forwarder goes with the step (TERM, then its summary line)."""
    if job.endpoint is None:
        return []
    return [
        '    podman stop -t 5 "${_step_ctr}-endpoint" >/dev/null 2>&1 || true',
        '    podman rm -f "${_step_ctr}-endpoint" >/dev/null 2>&1 || true',
    ]


def _staged_prologue(job: StagedJob) -> list[str]:
    return [
        "",
        "set -euo pipefail",
        "umask 077",
        '_step_ctr="umrs-step-${SLURM_JOB_ID}"',
        '_step_watch_pid=""',
        # Set here, not left to the environment sbatch exports to the job.
        '_step_where=""',
        "_step_fatal() {",
        "    printf '[umrs-step] FATAL: %s\\n' \"$2\" >&2",
        '    exit "$1"',
        "}",
        "# scancel / TIMEOUT send TERM: exit through the trap so the pod goes too",
        "# (the epilog's pkill backstops it on exclusive nodes).",
        "_step_cleanup() {",
        "    trap '' TERM INT",
        '    if [[ -n "${_step_watch_pid}" ]]; then',
        '        kill "${_step_watch_pid}" 2>/dev/null || true',
        "    fi",
        '    podman kill "${_step_ctr}" >/dev/null 2>&1 || true',
        '    podman rm -f "${_step_ctr}" >/dev/null 2>&1 || true',
        *_endpoint_stop_lines(job),
        "}",
        "trap _step_cleanup EXIT",
        "trap 'exit 143' TERM",
        "trap 'exit 130' INT",
        "",
    ]


#: Where a failure happened, for a message of :func:`_or_fatal`. The message
#: is the tail of the job log, and that tail is the step error a client reads
#: (ADR-139 D-6: identifiers, not cluster host names), so it never names the
#: node. The rank script sets ``_step_where`` to the node's index in the
#: allocation; the single-pod script sets it empty, because its one node
#: is always index 0 and the phrase would say nothing. The site finds the
#: node's name from the scheduler job id.
_WHERE = "${_step_where:-}"


def _or_fatal(command: str, code: int, message: str) -> str:
    """``command || _step_fatal code "message"`` (*message* may expand vars)."""
    return f'{command} || _step_fatal {code} "{message}"'


def _staged_venue_lines(venue_script: str) -> list[str]:
    """Job-private podman configuration (ADR-045 D1: venue.sh)."""
    return [
        "# sbatch over SSH exports the login session's runtime dir, which the",
        "# compute node may not have; venue.sh then picks its own.",
        'if [[ -n "${XDG_RUNTIME_DIR:-}" && ! -w "${XDG_RUNTIME_DIR}" ]]; then',
        "    unset XDG_RUNTIME_DIR",
        "fi",
        f"_step_venue={shlex.quote(venue_script)}",
        _or_fatal(
            '[[ -f "${_step_venue}" ]]',
            _EX_CONFIG,
            "venue script not found: ${_step_venue}",
        ),
        "# shellcheck disable=SC1090",
        'source "${_step_venue}"',
        _or_fatal(
            'rivault_venue_prepare "umrs-step-${SLURM_JOB_ID}"',
            _EX_TEMPFAIL,
            f"podman venue could not be prepared{_WHERE}",
        ),
        "",
    ]


def _staged_image_lines(
    image: str, archive_dir: str, var: str = "_step_image"
) -> list[str]:
    """Image ensure: the node's image must carry the archive's recorded id,
    else it is removed and loaded from the archive; never pulled. ``${var}``
    names the image afterwards."""
    stem = image_archive_stem(image)
    archive = shlex.quote(f"{archive_dir.rstrip('/')}/{stem}-")
    label = "'{{ index .Config.Labels \"" + STEP_CONTRACT_LABEL + "\" }}'"
    inspect = "podman image inspect --format"
    ref = "${" + var + "}"
    image_id = f"$({inspect} '{{{{.Id}}}}' \"{ref}\" 2>/dev/null || true)"
    contract = f'$({inspect} {label} "{ref}" 2>/dev/null || true)'
    return [
        f"{var}={shlex.quote(image)}",
        f'_step_archive={archive}"$(uname -m).tar"',
        _or_fatal(
            '[[ -f "${_step_archive}" && -f "${_step_archive}.id" ]]',
            _EX_CONFIG,
            "no step image archive ${_step_archive} (+ .id)",
        ),
        '_step_want="$(head -c 200 "${_step_archive}.id" | tr -d \'[:space:]\')"',
        f'_step_have="{image_id}"',
        'if [[ -z "${_step_want}" || "${_step_have}" != "${_step_want}" ]]; then',
        f'    podman rmi -f "{ref}" >/dev/null 2>&1 || true',
        "    "
        + _or_fatal(
            'podman load -i "${_step_archive}" >&2',
            _EX_CONFIG,
            "podman load ${_step_archive} failed",
        ),
        f'    _step_have="{image_id}"',
        "    "
        + _or_fatal(
            '[[ -n "${_step_want}" && "${_step_have}" == "${_step_want}" ]]',
            _EX_CONFIG,
            f"image {ref} does not match ${{_step_archive}}.id",
        ),
        "    echo '[umrs-step] image loaded from archive'",
        "fi",
        f'_step_contract="{contract}"',
        _or_fatal(
            f'[[ "${{_step_contract}}" == "{STEP_CONTRACT_VERSION}" ]]',
            _EX_CONFIG,
            f"image {ref} lacks {STEP_CONTRACT_LABEL}={STEP_CONTRACT_VERSION}",
        ),
        "",
    ]


def _signed_image_lines(job: StagedJob) -> list[str]:
    """The step image the node holds must be the one the run's plan signed
    (ADR-139 D-3). The archive and its ``.id`` live on the cluster, so the
    comparison above only says that the two agree; the signed id comes from
    the server. Runs right after the step image's ensure, whose
    ``${_step_have}`` (the loaded image's id) and ``${_step_archive}`` (its
    name ends in the node's architecture) it reads: no further command."""
    if job.signed_image_ids is None:
        return []
    cases = [
        f"    {shlex.quote(arch)}) _step_signed={shlex.quote(image_id)} ;;"
        for arch, image_id in job.signed_image_ids
    ]
    no_arch = f"{SIGNED_IMAGE_NO_ARCH}{_WHERE} (${{_step_arch}})"
    differs = (
        f"{SIGNED_IMAGE_MISMATCH}{_WHERE}: "
        "expected ${_step_signed}, found ${_step_have}"
    )
    return [
        '_step_arch="${_step_archive##*-}"',
        '_step_arch="${_step_arch%.tar}"',
        'case "${_step_arch}" in',
        *cases,
        f'    *) _step_fatal {_EX_CONFIG} "{no_arch}" ;;',
        "esac",
        _or_fatal('[[ "${_step_have}" == "${_step_signed}" ]]', _EX_CONFIG, differs),
        "echo '[umrs-step] image is the one the plan signed'",
        "",
    ]


def _staged_trusted_image_lines(job: StagedJob) -> list[str]:
    """``${_step_trusted}``: the platform step image, the only image whose
    code shapes the step's posture (ADR-110 D-6). A step on another image
    (an allow-listed one) has the platform image ensured from its archive
    too; on the platform image it is the step's image."""
    if not job.platform_image or job.platform_image == job.image:
        return ['_step_trusted="${_step_image}"', ""]
    return _staged_image_lines(
        job.platform_image, job.image_archive_dir, "_step_trusted"
    )


#: Rewrites the node's default seccomp profile (argv[1]) so that
#: ``fallocate`` fails with EOPNOTSUPP: a step could otherwise reserve the
#: shared filesystem's free space in one call the watchdog's size checks
#: never see (``FALLOC_FL_KEEP_SIZE`` keeps the apparent size, and
#: ``RLIMIT_FSIZE`` does not apply to it). glibc's ``posix_fallocate`` then
#: falls back to writing, which the file size limit and the watchdog bound.
#: Runs as ``python -I -c`` inside the platform step image, never the step's
#: own image (ADR-110 D-6: no image writes its own profile; no single quote
#: in it).
SECCOMP_FILTER_PY = """import json, sys
profile = json.load(open(sys.argv[1]))
kept = []
for rule in profile.get("syscalls") or []:
    if rule.get("name") == "fallocate":
        continue
    if "names" in rule:
        rule["names"] = [n for n in rule["names"] if n != "fallocate"]
        if not rule["names"]:
            continue
    kept.append(rule)
kept.append({"names": ["fallocate"], "action": "SCMP_ACT_ERRNO", "errnoRet": 95})
profile["syscalls"] = kept
json.dump(profile, sys.stdout)
"""


def _staged_seccomp_lines(job: StagedJob, target: str = "") -> list[str]:
    """``${_step_seccomp}``: the node's default profile plus the fallocate
    rule, written by the platform step image's Python (``${_step_trusted}``,
    ADR-110 D-6) next to the job script (the workdir itself is never
    mounted). No profile file, no step. *target*: another path for it, as a
    shell word (a rank writes its own)."""
    info = "podman info --format '{{.Host.Security.SECCOMPProfilePath}}'"
    transform = " ".join(
        [
            *_podman_run(job),
            *_pod_posture(job, '"${_step_ctr}-seccomp"', seccomp=False),
            '-v "${_step_seccomp_base}:/umrs-seccomp-base.json:ro"',
            *_pod_command(
                '"${_step_trusted}"',
                "python",
                "-I",
                "-c",
                shlex.quote(SECCOMP_FILTER_PY),
                "/umrs-seccomp-base.json",
            ),
        ]
    )
    return [
        f'_step_seccomp_base="$({info} 2>/dev/null || true)"',
        _or_fatal(
            '[[ -f "${_step_seccomp_base}" ]]',
            _EX_CONFIG,
            f"no default seccomp profile{_WHERE} (${{_step_seccomp_base:0:200}})",
        ),
        f"_step_seccomp={target or shlex.quote(job.workdir + '/seccomp.json')}",
        _or_fatal(
            f'{transform} > "${{_step_seccomp}}"',
            _EX_CONFIG,
            f"the step seccomp profile could not be written{_WHERE}",
        ),
        "",
    ]


def _staged_pids_lines(job: StagedJob) -> list[str]:
    """``--pids-limit`` must hold before the step runs: rootless podman on a
    cgroupfs node without a delegated cgroup drops it with a warning ("PIDs
    limit discarded"), or its runtime refuses the container. A probe in the
    same posture reads the limit back, so neither passes silently."""
    if job.pids_limit <= 0 or job.cgroups_disabled:
        return []
    limit = int(job.pids_limit)
    probe = " ".join(
        [
            *_podman_run(job),
            *_pod_posture(job, '"${_step_ctr}-pids"'),
            *_pod_command('"${_step_trusted}"', "cat", "/sys/fs/cgroup/pids.max"),
        ]
    )
    tail = "$(printf '%s' \"${_step_pids}\" | tail -c 300)"
    return [
        _or_fatal(
            f'_step_pids="$({probe} 2>&1)"',
            _EX_CONFIG,
            f"the step posture was refused{_WHERE}: {tail}",
        ),
        '_step_pids_max="$(printf \'%s\\n\' "${_step_pids}" | tail -n 1)"',
        _or_fatal(
            f'[[ "${{_step_pids_max}}" == "{limit}" ]]',
            _EX_CONFIG,
            f"--pids-limit={limit} is not applied{_WHERE} "
            "(pids.max ${_step_pids_max:0:40})",
        ),
        "",
    ]


def _watch_stop(condition: str, why: str) -> list[str]:
    """``if condition`` then stop the pod (``_step_watch_kill``: the stop
    marker first, then *why* in the log, then the kill)."""
    return [
        f"        if {condition}; then",
        f'            _step_watch_kill "{why}; the step was stopped"',
        "            return",
        "        fi",
    ]


def _watch_kill_lines(job: StagedJob) -> list[str]:
    """A stop is recorded before the kill, in ``log/`` (no pod mounts it), and
    the kill is retried until it lands: a pod not created yet, or one that
    exits 0 between the check and the kill, must not end the job COMPLETED
    (CI flake 2026-11-23: the kill missed, the step ran on and exited 0).
    The run lines turn the marker into a failed job (:func:`_staged_run_lines`).
    The FATAL line follows the marker: a watchdog the run lines end before
    it recorded the stop has logged nothing, so the log never names a stop
    the exit code does not report (review of f410eb45)."""
    return [
        f"_step_stop={shlex.quote(job.workdir + '/log/watchdog.stop')}",
        'rm -f -- "${_step_stop}"',
        "_step_watch_kill() {",
        '    : > "${_step_stop}"',
        "    printf '[umrs-step] FATAL: %s\\n' \"$1\" >&2",
        '    until podman kill "${_step_ctr}" >/dev/null 2>&1; do',
        f"        sleep {int(job.watch_seconds)} </dev/null >/dev/null 2>&1 || return",
        "    done",
        "}",
    ]


def _staged_run_lines(job: StagedJob) -> list[str]:
    """The pod, unless the watchdog already stopped the step; the job's exit
    code is the pod's (``pipefail``), and :data:`_EX_STOPPED` whenever the
    watchdog stopped it, whatever the pod returned. The watchdog is ended
    (TERM: an async subshell keeps no trap of ours) and reaped before the
    marker is read, so a stop it decides on while the pod exits is either
    recorded, and fails the job, or never happens."""
    stopped = '[[ ! -e "${_step_stop}" ]]'
    why = "the watchdog stopped the step"
    return [
        _or_fatal(stopped, _EX_STOPPED, f"{why} before it ran"),
        "set +e",
        " ".join(staged_podman_argv(job)) + " 2>&1 | _step_log >&2",
        "_step_rc=$?",
        'kill "${_step_watch_pid}" 2>/dev/null',
        'wait "${_step_watch_pid}" 2>/dev/null',
        '_step_watch_pid=""',
        "set -e",
        _or_fatal(stopped, _EX_STOPPED, f"{why} (pod exit ${{_step_rc}})"),
        'exit "${_step_rc}"',
        "",
    ]


def _watch_floor_lines(job: StagedJob) -> list[str]:
    if job.min_free_bytes <= 0:
        return []
    floor = int(job.min_free_bytes)
    workdir = shlex.quote(job.workdir)
    return [
        (
            f'        avail="$(df -B1 --output=avail -- {workdir} 2>/dev/null'
            ' | tail -n 1 | tr -dc 0-9)"'
        ),
        *_watch_stop(
            f'[[ -n "${{avail}}" ]] && (( avail < {floor} ))',
            f"the workdir filesystem has ${{avail}} bytes free (floor {floor})",
        ),
    ]


#: One bounded pass over ``out/`` and ``reply/``: the entry count (at most
#: the cap + 1: a tree past it is not walked further) and the bytes, each
#: entry counted at the larger of its apparent and its allocated size, so
#: neither a sparse nor a preallocated file hides what it holds.
_WATCH_STATS_AWK = (
    "awk '{n += 1; b = $2 * 512; t += ($1 > b ? $1 : b)} "
    'END {printf "%.0f %.0f\\n", n, t}\''
)


def _staged_watch_lines(
    job: StagedJob, kill_lines: list[str] | None = None
) -> list[str]:
    """A watchdog stops the step once the filesystem drops below its floor
    (checked first on every tick: a tree the step shaped cannot delay it),
    once ``out/`` and ``reply/`` pass their caps (the shared filesystem has
    no quota, and the collect caps apply only after the job), or once the
    step hides a directory there from it (the watchdog has no DAC override:
    ``find`` cannot see into a 0300 directory the step may still fill). The
    pod's output reaches the Slurm log capped. *kill_lines*: how a job of
    several ranks defines ``_step_watch_kill`` (it has no one pod to kill)."""
    out, reply = (shlex.quote(f"{job.workdir}/{d}") for d in ("out", "reply"))
    hidden = r"-type d \( ! -readable -o ! -executable \) -print -quit"
    cap = int(job.max_out_entries)
    return [
        *(_watch_kill_lines(job) if kill_lines is None else kill_lines),
        "_step_watch() {",
        "    set +eo pipefail",
        "    local stats used entries hidden avail",
        # The sleep holds no stdio: killed with the watchdog, it may linger.
        f"    while sleep {int(job.watch_seconds)} </dev/null >/dev/null 2>&1; do",
        *_watch_floor_lines(job),
        (
            f"        stats=\"$(find {out} {reply} -printf '%s %b\\n' 2>/dev/null"
            f' | head -n {cap + 1} | {_WATCH_STATS_AWK})"'
        ),
        '        entries="${stats%% *}"',
        '        used="${stats##* }"',
        *_watch_stop(
            f"(( used > {int(job.max_out_bytes)} || entries > {cap} ))",
            "out/ and reply/ passed their caps (${used} bytes, ${entries} entries)",
        ),
        f'        hidden="$(find {out} {reply} {hidden} 2>/dev/null)"',
        *_watch_stop(
            '[[ -n "${hidden}" ]]',
            "a directory under out/ or reply/ is hidden from the watchdog (not u+rx)",
        ),
        "    done",
        "}",
        "_step_watch &",
        "_step_watch_pid=$!",
        # GNU head writes through stdio, block-buffered into the log file: a
        # step that prints and keeps running (the kill check's sleeper) showed
        # nothing until it exited (R2 2026-10-01, verified on ng-dgx-m3-14).
        "if command -v stdbuf >/dev/null 2>&1; then",
        "    _step_head=(stdbuf -o0 head)",
        "else",
        "    _step_head=(head)",
        "fi",
        "_step_log() {",
        f'    "${{_step_head[@]}}" -c {int(job.log_head_bytes)}',
        f"    tail -c {int(job.log_tail_bytes)}",
        "}",
        "",
    ]


def _staged_stale_lines() -> list[str]:
    """Step containers a scancel left in the node's store: its SIGKILL takes
    the podman client and conmon before ``--rm`` (peer review 2026-09-26).
    Removed when Slurm no longer lists their job — never when squeue does
    not answer — so their layers do not pile up in the graphroot."""
    listing = (
        "podman ps -a --filter name=^umrs-step- --filter status=exited "
        "--filter status=created --format '{{.Names}}' 2>/dev/null || true"
    )
    return [
        'if _step_live="$(squeue --me -h -o %i 2>/dev/null)"; then',
        "    while read -r _step_old; do",
        '        _step_id="${_step_old#umrs-step-}"',
        '        _step_id="${_step_id%%-*}"',
        '        if [[ -n "${_step_id}" && "${_step_id}" != "${SLURM_JOB_ID}" ]] \\',
        '            && ! grep -qx -- "${_step_id}" <<<"${_step_live}"; then',
        '            podman rm -f "${_step_old}" >/dev/null 2>&1 || true',
        "        fi",
        f"    done < <({listing})",
        "fi",
        "",
    ]


def render_staged_job_script(job: StagedJob) -> str:
    """The staged step's sbatch script (build spec §7). Nothing interpolated
    is echoed and every value from Python is quoted or validated. The pod's
    stdout and stderr go capped to ``log/slurm.err`` (the tail the server
    reads); the job's exit code is the pod's (``pipefail``), never 0 once
    the watchdog stopped the step. A step with a typed topology is rendered
    by :mod:`umrs.server.staged_rank_script`."""
    if job.topology is not None:
        from .staged_rank_script import render_typed_job_script

        return render_typed_job_script(job)
    lines = _staged_directives(job) + _staged_prologue(job)
    lines += _staged_venue_lines(job.venue_script)
    lines += _staged_image_lines(job.image, job.image_archive_dir)
    lines += _signed_image_lines(job)
    lines += _staged_trusted_image_lines(job)
    lines += _staged_seccomp_lines(job)
    lines += _staged_pids_lines(job) + _staged_stale_lines() + _staged_watch_lines(job)
    lines += _staged_gpu_lines(job) + _staged_endpoint_lines(job)
    lines += _staged_run_lines(job)
    return "\n".join(lines)


class _LocalSubmitRefused(StepExecutionError):
    """The local sbatch command definitely refused the job."""


@dataclass
class SlurmStepExecutor(StepExecutor):
    """Run workflow steps as Slurm jobs on GPU compute nodes.

    This executor is designed for the RCCS deployment pattern where
    UMRS runs on a login node and submits Slurm jobs to GPU compute
    nodes. Each step runs inside a podman container with GPU access.

    Configuration via environment variables:

    * ``UMRS_SLURM_PARTITION`` — Slurm partition (default: ``gpu``)
    * ``UMRS_SLURM_GPUS`` — Number of GPUs to request (default: ``1``);
      ``0`` omits the ``--gres`` directive entirely (required on
      partitions that reject explicit GPU requests, e.g. RCCS
      ``ng-dgx-m*``) while podman GPU passthrough still applies when
      the step wants a GPU
    * ``UMRS_SLURM_CPUS`` — CPUs per task (default: ``8``)
    * ``UMRS_SLURM_MEM`` — Memory per node (default: ``32G``); an
      **empty** value omits the ``--mem`` directive entirely (required
      on partitions that reject explicit memory requests)
    * ``UMRS_SLURM_TIME`` — Time limit (default: ``01:00:00``)
    * ``UMRS_SLURM_ACCOUNT`` — Slurm account (optional)
    * ``UMRS_SLURM_WORKDIR_ROOT`` — Parent directory for the per-step
      working directories (default: system temp). On clusters where
      the submit host's local temp is not visible from compute nodes
      this MUST point at a shared filesystem (e.g. Lustre), otherwise
      the worker never sees ``input.pkl``.
    * ``UMRS_STEP_IMAGE`` — Container image to run the step in
    * ``UMRS_STEP_GPU`` — Whether to attach GPU (default: ``0``)
    """

    partition: str = field(
        default_factory=lambda: os.environ.get("UMRS_SLURM_PARTITION", "gpu")
    )
    gpus: int = field(
        default_factory=lambda: int(os.environ.get("UMRS_SLURM_GPUS", "1"))
    )
    cpus: int = field(
        default_factory=lambda: int(os.environ.get("UMRS_SLURM_CPUS", "8"))
    )
    memory: str = field(default_factory=lambda: os.environ.get("UMRS_SLURM_MEM", "32G"))
    time_limit: str = field(
        default_factory=lambda: os.environ.get("UMRS_SLURM_TIME", "01:00:00")
    )
    account: str = field(
        default_factory=lambda: os.environ.get("UMRS_SLURM_ACCOUNT", "")
    )
    image: str = field(default_factory=lambda: os.environ.get("UMRS_STEP_IMAGE", ""))
    timeout_seconds: int = field(
        default_factory=lambda: int(
            os.environ.get("UMRS_STEP_EXECUTOR_TIMEOUT", "3600")
        )
    )
    workdir_root: str = field(
        default_factory=lambda: os.environ.get("UMRS_SLURM_WORKDIR_ROOT", "").strip()
    )
    poll_interval: int = field(default=5)
    keep_workdir: bool = field(default=False)

    def execute(
        self,
        *,
        entrypoint: str,
        config: dict[str, Any],
        ctx: StepContext,
    ) -> StepResult:
        """Execute a step as a Slurm job on a GPU compute node."""
        # Determine the container image
        image = self._resolve_image(ctx)

        # Uploaded workflow source tree (user step modules). The worker
        # runs in a fresh container on a compute node, so the modules
        # must be carried in explicitly — see _generate_sbatch_script.
        source_dir = self._resolve_source_dir(ctx)

        workdir = self._new_workdir()
        logger.info(
            "SlurmStepExecutor: workdir=%s, image=%s, entrypoint=%s, source_dir=%s",
            workdir,
            image,
            entrypoint,
            source_dir or "<none>",
        )
        ledger_job = self._ledger_job(ctx, config)

        try:
            # Serialize the step payload — must match step_worker / PodmanExecutor
            # nested ``ctx`` shape (including parent_results) so multi-step
            # DAGs can hand off via input_keys and parent_results.
            input_path = os.path.join(workdir, "input.pkl")
            output_path = os.path.join(workdir, "output.pkl")

            ctx_payload = _serialise_ctx_payload(ctx, metadata=_worker_metadata(ctx))
            payload = {
                "entrypoint": entrypoint,
                "config": dict(config),
                "ctx": ctx_payload,
                "s3_config": self._step_s3_config(ctx),
            }

            payload_blob = pickle.dumps(payload)
            if len(payload_blob) > _PAYLOAD_MAX_BYTES:
                raise StepExecutionError(
                    "setup",
                    f"payload size {len(payload_blob)} bytes exceeds hard cap "
                    f"({_PAYLOAD_MAX_BYTES} bytes); refactor the step to "
                    "pass large data via S3 keys, not parent_results",
                )

            self._write_bytes(input_path, payload_blob)
            source_dir = self._stage_source_dir(source_dir, workdir)

            # Generate the sbatch script
            sbatch_script = self._generate_sbatch_script(
                workdir=workdir,
                image=image,
                input_path=input_path,
                output_path=output_path,
                ctx=ctx,
                source_dir=source_dir,
                job_name=ledger_job.job_name,
            )

            # Write the sbatch script
            sbatch_path = os.path.join(workdir, "run_step.sbatch")
            self._write_bytes(sbatch_path, sbatch_script.encode("utf-8"))

            # Submit, measure and write the same ledger phases as the remote lane.
            return self._submit_and_settle(
                ledger_job, ctx, sbatch_path, workdir, output_path, entrypoint
            )

        finally:
            if not self.keep_workdir and not ledger_job.keep:
                self._remove_workdir(workdir)

    def _ledger_job(self, ctx: StepContext, config: dict[str, Any]) -> Any:
        import getpass
        import uuid
        from types import SimpleNamespace

        from umrs.jobs.hpc_ledger import recovery_tag

        from .step_ledger import LEDGER_METADATA_KEY

        dispatch_id = uuid.uuid4().hex
        step = str(config.get("step_name") or "step")
        owner = dict((ctx.metadata or {}).get(LEDGER_METADATA_KEY) or {})
        tag = recovery_tag(
            "umrs-step",
            ctx.run_id,
            step,
            dispatch_id,
            owner.get("person", ""),
            owner.get("project_id", ""),
        )
        return SimpleNamespace(
            run_id=str(ctx.run_id),
            step=step,
            attempt=1,
            job_name=tag[:200],
            job_id="",
            dispatch_id=dispatch_id,
            site_login=getpass.getuser(),
            slurm_account=self.account,
            keep=False,
        )

    def _pricing_partition(self) -> Any:
        from umrs.shared.hpc_user_work_access import current_site

        site = current_site()
        if site is None:
            return None
        getter = getattr(site, "get_partition_profile", None)
        if callable(getter):
            return getter(self.partition)
        return (getattr(site, "partition_profiles", {}) or {}).get(self.partition)

    def _ledger_seconds(self) -> int:
        limit = self._format_time_limit(self.timeout_seconds) or self.time_limit
        return int(slurm_duration_seconds(limit) or 0)

    def _ledgered_submit(
        self, job: Any, ctx: StepContext, path: str, workdir: str
    ) -> str:
        from .step_ledger import service_after, service_pending

        gpus = int(self.gpus or 0) if self._needs_gpu(ctx) else 0
        service_pending(
            job,
            ctx,
            int(self.cpus or 1),
            gpus,
            self._ledger_seconds(),
            partition=self._pricing_partition(),
        )
        try:
            job.job_id = self._submit_sbatch(path, workdir)
        except _LocalSubmitRefused:
            service_after("not_submitted", job, ctx, "sacct")
            raise
        except (OSError, subprocess.SubprocessError, StepExecutionError):
            job.keep = True
            logger.warning("local sbatch outcome unknown; workdir %s is kept", workdir)
            raise
        service_after("submitted", job, ctx, job.job_id, None)
        return job.job_id

    def _submit_and_settle(
        self,
        job: Any,
        ctx: StepContext,
        path: str,
        workdir: str,
        output: str,
        entrypoint: str,
    ) -> StepResult:
        from .step_ledger import service_settle

        job_id = self._ledgered_submit(job, ctx, path, workdir)
        logger.info(
            "SlurmStepExecutor: submitted job %s for step %s", job_id, entrypoint
        )
        result = self._poll_completion(
            job_id=job_id, output_path=output, workdir=workdir
        )
        measured = dict(result.extra.get("slurm") or {})
        service_settle(job, ctx, measured, int(self.cpus or 1))
        return result

    # ── I/O hooks (local submit host; RemoteSlurmStepExecutor routes them
    #    over SSH to the cluster login node) ────────────────────────────────

    def _run_cmd(self, cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess:
        return _run_local(cmd, timeout=timeout)

    def _step_s3_config(self, ctx: StepContext) -> dict[str, Any]:
        """S3 connection settings as the compute node must use them."""
        return _serialise_s3_client_config(ctx.s3)

    def _new_workdir(self) -> str:
        """Per-step working directory. When workdir_root is configured it
        must exist and be on a filesystem the compute nodes can see (e.g.
        Lustre) — the whole point of the knob."""
        if not self.workdir_root:
            return tempfile.mkdtemp(prefix="slurm-step-")
        if not os.path.isdir(self.workdir_root):
            raise StepExecutionError(
                "setup",
                f"UMRS_SLURM_WORKDIR_ROOT={self.workdir_root!r} does not "
                "exist; create it (on a shared filesystem visible from "
                "compute nodes) or unset the variable",
            )
        return tempfile.mkdtemp(prefix="slurm-step-", dir=self.workdir_root)

    def _write_bytes(self, path: str, data: bytes) -> None:
        with open(path, "wb") as f:
            f.write(data)

    def _read_bytes(self, path: str, max_bytes: int | None = None) -> bytes | None:
        """File content (at most *max_bytes*), or None when it does not exist."""
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as f:
            return f.read() if max_bytes is None else f.read(max_bytes)

    def _read_reply(self, job_id: str, output_path: str) -> StepResult:
        """The step's reply as data (ADR-074 D-6): ``output.json`` first; an
        image that predates it leaves only ``output.pkl``, read through the
        restricted loader. Never ``pickle.loads`` on step-written bytes."""
        cap = reply_max_bytes()
        json_path = json_reply_path(output_path)
        blob = self._read_bytes(json_path, max_bytes=cap + 1)
        if blob is not None:
            return result_from_json(check_reply_size(blob, json_path, cap))
        blob = self._read_bytes(output_path, max_bytes=cap + 1)
        if blob is None:
            raise StepExecutionError(
                "worker",
                f"Job {job_id} completed but no reply was written: {json_path}",
            )
        logger.warning(
            "SlurmStepExecutor: job %s wrote only a legacy pickle reply "
            "(image predates JSON replies); read restricted",
            job_id,
        )
        return result_from_legacy_pickle(check_reply_size(blob, output_path, cap))

    def _stage_source_dir(self, source_dir: str, workdir: str) -> str:
        """Where the compute node sees the step source tree (same path locally)."""
        return source_dir

    def _remove_workdir(self, workdir: str) -> None:
        import shutil

        shutil.rmtree(workdir, ignore_errors=True)

    def _resolve_image(self, ctx: StepContext) -> str:
        """Resolve the container image to use for the step."""
        # Check per-step image override
        if EXECUTOR_IMAGE_METADATA_KEY in ctx.metadata:
            override = ctx.metadata[EXECUTOR_IMAGE_METADATA_KEY]
            if not isinstance(override, str):
                raise StepExecutionError(
                    "setup",
                    f"per-step image override must be a string, got "
                    f"{type(override).__name__}",
                )
            if not override.strip():
                raise StepExecutionError(
                    "setup",
                    "per-step image override is empty; remove the hint "
                    "or supply a valid image reference",
                )
            return _checked_image(override)

        # Fall back to deployment-wide default
        if not self.image:
            raise StepExecutionError(
                "setup",
                "SlurmStepExecutor requires a container image. "
                "Set UMRS_STEP_IMAGE or routing_hints.image.",
            )
        return _checked_image(self.image)

    @staticmethod
    def _resolve_source_dir(ctx: StepContext) -> str:
        """Resolve the uploaded workflow source dir (user step modules).

        Returns ``""`` when the runner did not provide one (legacy
        callers, image-baked steps). When provided it must be an
        absolute existing directory — the worker bind-mounts it
        read-only at the same path and puts it on ``sys.path`` via
        ``UMRS_STEP_SOURCE_DIR``; a wrong value would surface as a
        confusing import error deep in the worker, so fail fast here.
        """
        raw = ctx.metadata.get(EXECUTOR_SOURCE_DIR_METADATA_KEY)
        if raw is None:
            return ""
        if not isinstance(raw, str) or not raw.strip():
            raise StepExecutionError(
                "setup",
                f"workflow source dir hint must be a non-empty string, got "
                f"{type(raw).__name__}",
            )
        candidate = raw.strip()
        if not os.path.isabs(candidate):
            raise StepExecutionError(
                "setup",
                f"workflow source dir must be an absolute path, got {candidate!r}",
            )
        if not os.path.isdir(candidate):
            raise StepExecutionError(
                "setup",
                f"workflow source dir {candidate!r} does not exist on the "
                "submit host; re-upload the workflow or fix the registration",
            )
        return candidate

    def _needs_gpu(self, ctx: StepContext) -> bool:
        hint = ctx.metadata.get(EXECUTOR_GPU_METADATA_KEY)
        if hint is None:
            return os.environ.get("UMRS_STEP_GPU", "0").strip() == "1"
        return hint is True or str(hint).strip().lower() in ("1", "true", "yes")

    def _generate_sbatch_script(
        self,
        *,
        workdir: str,
        image: str,
        input_path: str,
        output_path: str,
        ctx: StepContext,
        source_dir: str = "",
        job_name: str = "umrs-step",
    ) -> str:
        """Generate the sbatch script for the Slurm job."""
        needs_gpu = self._needs_gpu(ctx)

        time_limit = self._format_time_limit(self.timeout_seconds) or self.time_limit

        # Build sbatch directives
        lines = ["#!/bin/bash"]
        lines.append(f"#SBATCH --job-name={job_name}")
        lines.append(f"#SBATCH --partition={self.partition}")
        lines.append(f"#SBATCH --time={time_limit}")
        lines.append(f"#SBATCH --cpus-per-task={self.cpus}")
        # Empty memory means "let the partition default apply" — several
        # partitions (e.g. RCCS ng-dgx-m*) reject explicit --mem requests.
        if self.memory.strip():
            lines.append(f"#SBATCH --mem={self.memory}")
        lines.append(f"#SBATCH --output={workdir}/slurm-%j.out")
        lines.append(f"#SBATCH --error={workdir}/slurm-%j.err")

        if self.account:
            lines.append(f"#SBATCH --account={self.account}")

        # gpus=0 means "no explicit GPU request" — required on partitions
        # that reject --gres (e.g. RCCS ng-dgx-m*). Podman GPU passthrough
        # below is independent: the node may still expose its GPU to the
        # container via CDI when the partition allocates the whole node.
        if needs_gpu and self.gpus > 0:
            lines.append(f"#SBATCH --gres=gpu:{self.gpus}")

        lines.append("")
        lines.append("set -e")
        lines.append('echo "Starting step at $(date)"')
        # Everything interpolated into this script is quoted: a
        # double-quoted echo still expands $(...) (2026-09-25).
        lines.append(f"echo Workdir: {shlex.quote(workdir)}")
        lines.append(f"echo Image: {shlex.quote(image)}")
        lines.append("")

        input_rel = os.path.relpath(input_path, workdir)
        output_rel = os.path.relpath(output_path, workdir)
        network = os.environ.get("UMRS_STEP_PODMAN_NETWORK", "host").strip() or "host"
        s3_config = self._step_s3_config(ctx)

        parts = _podman_run_argv(
            network=network,
            workdir=workdir,
            input_rel=input_rel,
            output_rel=output_rel,
            source_dir=source_dir,
            needs_gpu=needs_gpu,
            s3_config=s3_config,
            image=image,
        )
        podman_cmd = " ".join(parts)

        # Never echo the command: it carries forwarded S3 credentials, and the
        # .out log is readable from the step's own workdir.
        lines.append('echo "Running the step worker container"')
        lines.append(podman_cmd)
        lines.append('echo "Step completed at $(date)"')
        lines.append("")

        return "\n".join(lines)

    @staticmethod
    def _format_time_limit(timeout_seconds: float | None) -> str | None:
        """Convert timeout seconds to Slurm ``HH:MM:SS`` when usable."""
        if timeout_seconds is None:
            return None
        try:
            total = int(timeout_seconds)
        except (TypeError, ValueError):
            return None
        if total <= 0:
            return None
        hours, rem = divmod(total, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _submit_sbatch(self, sbatch_path: str, workdir: str) -> str:
        """Submit the sbatch script and return the job ID."""
        cmd = ["sbatch", sbatch_path]
        logger.info("Submitting: %s", " ".join(cmd))

        result = self._run_cmd(cmd, timeout=60)

        if result.returncode != 0:
            raise _LocalSubmitRefused(
                "worker",
                f"sbatch submission failed (rc={result.returncode}): "
                f"{result.stderr.strip()}",
            )

        # Parse job ID from "Submitted batch job 12345"
        output = result.stdout.strip()
        if "Submitted batch job" not in output:
            raise StepExecutionError(
                "worker",
                f"Unexpected sbatch output: {output}",
            )

        job_id = output.split()[-1]
        return job_id

    def _poll_completion(
        self,
        *,
        job_id: str,
        output_path: str,
        workdir: str,
    ) -> StepResult:
        """Poll squeue until the job completes, then read the output."""
        start_time = time.monotonic()
        deadline = start_time + self.timeout_seconds

        while time.monotonic() < deadline:
            # Check job status
            status = self._check_job_status(job_id)

            if status == "COMPLETED":
                result = self._read_reply(job_id, output_path)

                logger.info(
                    "SlurmStepExecutor: job %s completed successfully",
                    job_id,
                )
                # D-36 leg B: the only GPU-second number that counts is a
                # measured one — stamp the sacct accounting onto the result
                # so it rides the step record into the execution ledger.
                stamp_slurm_accounting(
                    result, measure_slurm_accounting(job_id, run=self._run_cmd)
                )
                return result

            elif status in TERMINAL_FAILURES:
                # Read the Slurm error log for diagnostics
                error_log = os.path.join(workdir, f"slurm-{job_id}.err")
                raw_log = self._read_bytes(error_log) or b""
                # Slurm's own lines in the log name nodes (ADR-139 D-6).
                error_msg = text_without_host_names(
                    raw_log.decode("utf-8", "replace")[-1000:]
                )

                raise StepExecutionError(
                    "worker",
                    f"Slurm job {job_id} failed with status {status}. "
                    f"Error log: {error_msg}",
                )

            # Still running, wait and poll again
            time.sleep(self.poll_interval)

        # Timeout
        raise StepExecutionError(
            "worker",
            f"Slurm job {job_id} timed out after {self.timeout_seconds}s",
        )

    def _check_job_status(self, job_id: str) -> str:
        """Check the status of a Slurm job via squeue/sacct."""
        # Try squeue first (for running/pending jobs)
        cmd = [
            "squeue",
            "--job",
            job_id,
            "--format=%T",
            "--noheader",
        ]
        try:
            result = self._run_cmd(cmd, timeout=15)
            if result.returncode == 0 and result.stdout.strip():
                # Job is still in queue. Normalize identically to the sacct
                # branch below: array/het jobs emit one line per element —
                # take the first line, then strip trailing info tokens.
                state = result.stdout.strip().split("\n")[0].split()[0].upper()
                # Map Slurm states to our simplified status
                if state in ("PENDING", "CONFIGURING"):
                    return "PENDING"
                elif state in ("RUNNING", "COMPLETING"):
                    return "RUNNING"
                else:
                    return state
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

        # Job not in squeue, check sacct for final state
        cmd = [
            "sacct",
            "--job",
            job_id,
            "--format=State",
            "--noheader",
            "--parsable2",
        ]
        try:
            result = self._run_cmd(cmd, timeout=15)
            if result.returncode == 0 and result.stdout.strip():
                state = result.stdout.strip().split("\n")[0].upper()
                # Remove any extra info like "COMPLETED by 12345"
                state = state.split()[0]
                return state
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

        # Can't determine status, assume running
        return "RUNNING"
