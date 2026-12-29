"""
Site Configuration — declarative, per-site deployment settings.

Replaces hardcoded paths, partition names, and GPU parameters with a single
YAML file per deployment site (for example ``deploy/templates/login-node/site.yaml``
or an operator-owned ``/srv/umrs-ops/example/site.yaml``).

Loading order (first found wins):
  1. ``UMRS_SITE_CONFIG`` environment variable (absolute path)
  2. ``./site.yaml`` (current working directory)
    3. ``<resolved UMRS config dir>/site.yaml``

Usage::

    from umrs.orchestrator.site_config import get_site_config

    cfg = get_site_config()
    print(cfg.scheduler.partition)      # "gpu-a100"
    print(cfg.storage.model_cache_dir)  # "/shared/umrs/models"
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from umrs.orchestrator.site_client_endpoint import parse_client_endpoint
from umrs.orchestrator.site_sources import SourcesPolicy, parse_sources
from umrs.shared.compat_names import env as compat_env
from umrs.shared.config import get_resolved_umrs_subdir

logger = logging.getLogger(__name__)


def _split_partitions(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _expand_env_refs(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expanduser(os.path.expandvars(value))
    if isinstance(value, list):
        return [_expand_env_refs(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env_refs(item) for key, item in value.items()}
    return value


_WRAPPER_CODE_SOURCE_SCRIPTS = frozenset(
    {"serve-model.slurm", "serve-vision.slurm", "loop-job.slurm"}
)


def wrapper_code_source_defaults(
    extra: dict[str, Any], wrapper_script: str
) -> dict[str, str]:
    """Code-tree exports for an ops-hosted Podman/loop wrapper (ADR-107 O-2).

    Singularity ``serve.slurm`` and ``serve-pd.slurm`` are deliberately excluded:
    their ``RIVAULT_DIR`` names a SIF, not the mini-RiVault source directory.
    """
    raw_repo_dir = str((extra or {}).get("code_repo_dir") or "").strip()
    wrapper_name = os.path.basename(str(wrapper_script or "").strip().rstrip("/"))
    if not raw_repo_dir or wrapper_name not in _WRAPPER_CODE_SOURCE_SCRIPTS:
        return {}
    repo_dir = raw_repo_dir.rstrip("/") or "/"
    src_dir = os.path.join(repo_dir, "src", "umrs")
    return {
        "RIVAULT_DIR": os.path.join(src_dir, "mini-rivault-llm"),
        "UMRS_SRC_DIR": src_dir,
    }


def apply_wrapper_code_source_defaults(
    env: dict[str, str], extra: dict[str, Any], wrapper_script: str
) -> None:
    """Add code-source defaults without replacing any explicit export."""
    for name, value in wrapper_code_source_defaults(extra, wrapper_script).items():
        env.setdefault(name, value)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


HPC_ACCESS_MODES = ("service_account", "user_account")
DATA_TRANSFER_MODES = ("relay", "direct")


@dataclass
class DataTransferConfig:
    """``data_transfer``: the site's allowed file-transfer modes.

    ``client_endpoint`` is the one ``https`` origin the site's clients use
    for the site's own object store (``site_client_endpoint``); a direct
    download is signed for it. Unset: no direct download, clients relay.
    """

    modes_allowed: list[str] = field(default_factory=lambda: ["relay"])
    default_mode: str = "relay"
    client_endpoint: str | None = None

    def allows(self, mode: str) -> bool:
        return mode in self.modes_allowed


@dataclass
class BatchRunsConfig:
    """``batch_runs``: the site's caps on chunked selections (ADR-115 S8)."""

    #: The most objects one chunk takes; a workflow may ask for fewer.
    chunk_items: int = 200
    #: The most chunks of one person that run at once, over all selections.
    max_concurrent_children_per_owner: int = 4


@dataclass
class ModelFoldersConfig:
    """``model_folders``: approved roots for user-owned model folders."""

    approved_roots: list[str] = field(default_factory=list)


@dataclass
class ServiceAccountAccess:
    """``scheduler.hpc_access.service_account`` (ADR-112 D-1).

    ``login`` is the site's platform login and must equal ``extra.ssh_user``.
    ``personal`` says that login belongs to a person. ``consent_ref`` names the
    operator's written consent ("" = interim). On a ``default_mode:
    service_account`` site, while it is empty, user-work
    lanes run only for admins and ``allowed_projects`` ([] = admins only).
    Under ``default_mode: user_account`` the list names the projects whose
    user work a person without a link there may run under this login (no
    admin exception; [] = personal accounts only; 2026-12-04).
    The reserved ``*`` entry admits every verified project; ``default`` still
    needs its own entry for runs without a verified project.
    """

    login: str = ""
    personal: bool = False
    consent_ref: str = ""
    allowed_projects: list[str] = field(default_factory=list)


@dataclass
class UserAccountAccess:
    """``scheduler.hpc_access.user_account`` (ADR-112 D-3; wave B1).

    ``signing_domain`` is the platform's DNS name: every signature namespace
    ends in ``@<signing_domain>`` (plan §4 B1.5a). It is required when
    ``modes_allowed`` lists ``user_account``. ``from_address`` is written as
    the ``from=`` option of the user's ``authorized_keys`` line ("" = none).
    ``uv_required`` asks the gate for the FIDO user-verification flag (a PIN);
    ``gate_min_version`` is the oldest gate the server accepts at verify.
    ``profile`` (wave B2, plan §5 B2.0 §2) overrides keys of the gate site
    profile the server publishes (``hpc_accounts.site_profile``); it must
    name ``image_archive_dir`` for gated runs to be proposed.
    """

    methods: list[str] = field(default_factory=list)
    signing_domain: str = ""
    from_address: str = ""
    uv_required: bool = False
    gate_min_version: int = 1
    profile: dict[str, Any] = field(default_factory=dict)


@dataclass
class HpcAccessConfig:
    """``scheduler.hpc_access``: the site's declared access modes (ADR-112 D-1).

    Absent (``SchedulerConfig.hpc_access is None``) means undeclared: user-work
    lanes refuse non-admins and platform lanes keep their login.
    """

    operator: str = ""
    modes_allowed: list[str] = field(default_factory=list)
    default_mode: str = ""
    service_account: ServiceAccountAccess | None = None
    user_account: UserAccountAccess | None = None


@dataclass
class OwnModelEndpointsConfig:
    """``scheduler.own_model_endpoints`` (ADR-122 D-4).

    ``widest_access`` caps who the owner of an endpoint that serves their
    own (user-scope) model may open it to: ``owner`` (nobody else),
    ``project`` (the owning project, default) or ``any`` (no cap).
    """

    widest_access: str = "project"


@dataclass
class SchedulerConfig:
    """Cluster job scheduler settings."""

    kind: str = "slurm"  # slurm | slurm-remote | k8s | compose
    partition: str = ""  # Slurm partition or comma-separated candidates / K8s namespace
    # How a slurm-remote submit picks ONE partition from a comma list:
    # "first" (default) = the first candidate; "earliest_start" = the candidate
    # `sbatch --test-only` says starts earliest (ties keep list order), with a
    # retry on the next one when a per-partition quota refuses the submit
    # (orchestrator/partition_choice.py; RCCS rejects lists, 2026-10-24).
    partition_choice: str = "first"
    # Candidates that win an earliest-start tie before recent-pick spreading
    # (comma list; partition_choice.preferred_partitions). rccs: ng-dgx-s.
    preferred_partitions: str = ""
    account: str = ""  # Slurm account
    qos: str = ""  # Slurm QoS
    time_limit: str = "04:00:00"  # Default wall-clock
    # Slurm --time-min: lets the scheduler start a job earlier with a shorter
    # limit (never below this), e.g. to finish before a maintenance
    # reservation instead of pending behind it. "" = not sent.
    time_min: str = ""
    # Bounded serving windows (ADR-122 amendment, 2026-12-04; see
    # orchestrator/serve_window.py). Flat keys: the generic loader drops
    # nested ones. serve_max_sec > 0 caps a non-admin's endpoint: a window
    # (serve_default_sec when the request names none, raised to
    # serve_min_sec) that starts at READY and extends up to serve_max_sec;
    # its Slurm walltime is serve_max_sec + serve_load_margin_sec (capped by
    # time_limit), with no --time-min. 0 = off (default): endpoints as before.
    serve_default_sec: int = 0
    serve_max_sec: int = 0
    serve_load_margin_sec: int = 0
    serve_min_sec: int = 0
    # Endpoints a workflow run starts for its steps (per-step endpoint
    # policy, 2026-12-05; orchestrator/serve_window.py): always a finite
    # window. run_endpoint_default_sec: the window when neither the step nor
    # the trigger names one (0 = serve_default_sec, else 4 h);
    # run_endpoint_max_sec: their ceiling (0 = the site's serving ceiling,
    # else its time_limit); run_endpoint_extend_headroom_sec: walltime (and
    # extend room) beyond the window; run_endpoint_max_per_user: concurrent
    # run-started endpoints per user, by physical job (0 = no cap; checked by
    # the trigger-time ensure, server/step_endpoint_ensure.py).
    run_endpoint_default_sec: int = 0
    run_endpoint_max_sec: int = 0
    run_endpoint_extend_headroom_sec: int = 3600
    run_endpoint_max_per_user: int = 0
    gpus: int = 1
    cpus: int = 8
    memory: str = "64G"
    nodes: int = 1  # Number of Slurm nodes (>1 for multi-node PP)
    extra_sbatch: list[str] = field(default_factory=list)  # e.g. ["--constraint=a100"]

    # Declared HPC access modes (ADR-112 D-1); None = undeclared. Parsed and
    # validated by _parse_hpc_access (the generic loader drops nested keys).
    hpc_access: HpcAccessConfig | None = None

    # ADR-122 D-4: the cap on widening an own-model endpoint. Parsed and
    # validated by _parse_own_model_endpoints (fail closed on a bad value).
    own_model_endpoints: OwnModelEndpointsConfig = field(
        default_factory=OwnModelEndpointsConfig
    )

    # DEPRECATED by ADR-112 (2026-11-08): parsed so old site files still load,
    # ignored by the backend. A site that says per_user_ssh and declares no
    # hpc_access logs one ERROR at load. Removal one release later.
    slurm_delegation: str = "service_account"  # service_account | per_user_ssh
    # DEPRECATED (ADR-112): the shared delegation key and its forced-command
    # proxy were retired with per_user_ssh (keys destroyed 2026-10-24).
    service_pubkey_path: str = ""
    slurm_proxy_path: str = ""

    # When True, endpoint provisioning rejects users who have no per-user
    # Slurm account configured (HTTP 403).  When False (default), jobs
    # fall back to ``account`` (the site master account) so users without
    # login-node accounts can still submit jobs via UMRS.
    require_user_slurm_account: bool = False


@dataclass
class RuntimeConfig:
    """Container runtime settings."""

    kind: str = "podman-compose"  # podman-compose | singularity | docker-compose
    compose_file: str = ""  # Path to compose YAML
    rivault_dir: str = ""  # Path to mini-rivault-llm directory
    repo_dir: str = ""  # Path to UMRS repo root (for builds)
    vision_image: str = "umrs-vision:latest"  # Vision container image name
    profiles: list[str] = field(
        default_factory=lambda: ["harness", "vllm", "vision-bentoml"]
    )
    gpu_passthrough: str = "auto"  # auto | cdi | device
    cdi_spec: str = "/var/run/cdi/nvidia.yaml"  # CDI spec path (if gpu_passthrough=cdi)
    cgroup_manager: str = "cgroupfs"
    storage_root: str = ""  # podman graphroot override
    # ADR-045 D1: node-local dir for podman network configs (default
    # <graphroot parent>/networks); keeps them off the shared $HOME.
    network_config_dir: str = ""
    # ADR-045 D3: shared-filesystem dir holding `podman save` archives
    # (<name>-<tag>-<arch>.tar) that compute nodes load when an image is absent
    # from their node-local store and no registry can serve it.
    image_archive_dir: str = ""
    # U3 S6f (ADR-117 D10): the custom MCP runner (compose service mcp-custom,
    # profile custom-mcp) is site-declared; core names no image or command.
    # The command must accept ``--config-dir DIR --transport sse --port N``.
    # Empty = undeclared -> provisions with custom MCP mounts are refused.
    mcp_custom_image: str = ""
    mcp_custom_command: str = ""
    # U3 S6e-2 (ADR-117): the image the cluster research-loop driver runs in
    # (LOOP_JOB_IMAGE). Empty = undeclared -> cluster-venue loops are refused.
    loop_job_image: str = ""


@dataclass
class StorageConfig:
    """Filesystem / object-storage paths."""

    model_cache_dir: str = ""  # HuggingFace / vLLM model cache
    sam3_model_path: str = ""
    hmae_model_path: str = ""
    hmae_config_path: str = ""
    hmae_checkpoint: str = ""
    vision_tarball: str = ""  # Pre-built vision image tarball
    user_model_path: str = "/tmp"
    s3_tunnel_host: str = ""  # MinIO tunnel target host
    s3_tunnel_port: int = 9000


@dataclass
class NetworkConfig:
    """Networking and port settings."""

    litellm_port: int = 8001  # nginx → LiteLLM port inside compose
    litellm_master_key: str = ""
    port_range_min: int = 11434
    port_range_max: int = 11534
    port_strategy: str = "static_range"  # static_range | registry_lock
    egress_proxy_url: str = ""  # Forward proxy URL for mini-rivault egress
    egress_no_proxy: str = ""  # Comma-separated internal hosts bypassing proxy
    egress_proxy_image: str = ""  # In-stack egress-guard image (ADR-040); empty = none declared -> egress refused
    # ADR-117 D10: the egress-guard command in that image, run as
    # ``<command> --port N``; empty = none declared -> egress refused.
    egress_proxy_command: str = ""
    # U3 S6e-2 (ADR-117): this front's public base URL that cluster jobs call
    # back (UMRS_GATEWAY_BASE); its host is the cluster loop's only egress
    # destination. Empty = undeclared -> cluster-venue loops are refused.
    gateway_base: str = ""
    # ADR-045 D2: pool the wrapper allocates each job's private /24 from
    # (a.b.0.0/16, walked from a job-id-derived offset) or one fixed a.b.c.0/24.
    # Empty = wrapper default 172.16.0.0/16.
    private_subnet_pool: str = ""


@dataclass
class VllmConfig:
    """vLLM-specific settings."""

    model: str = "intfloat/e5-base-v2"
    docker_tag: str = "latest"
    gpu_mem_util: float = 0.10
    max_model_len: int = 4096
    max_num_seqs: int = 4
    tensor_parallel_size: int = 1
    enable_prefix_caching: bool = False


@dataclass
class PartitionProfile:
    """Declarative per-partition hardware and runtime profile.

    Eliminates fragile runtime detection of OCI runtime, userns_mode,
    network backend, and GPU vendor.  The wrapper looks up the profile
    for the assigned Slurm partition and applies the values directly.
    """

    arch: str = "x86_64"  # x86_64 | aarch64
    gpu_vendor: str = "nvidia"  # nvidia | amd | none
    gpu_memory_gb: float = 0  # per-GPU VRAM in GiB (0 = unknown)
    oci_runtime: str = "crun"  # crun | runc
    userns_mode: str = "keep-id:uid=0,gid=0"  # keep-id:uid=0,gid=0 | host
    network_backend: str = "netavark"  # netavark | cni
    vllm_docker_tag: str = ""  # override per partition (empty → use site default)
    vllm_docker_image: str = ""  # full image override (repo+tag); wins over tag
    # LiteLLM image for this partition, e.g. a digest pin (2026-10-23); empty
    # keeps the wrapper's floating default. Pin only where the GPU nodes have
    # that digest or can pull it.
    litellm_image: str = ""
    gpus: int = 1  # Slurm --gpus count
    # ADR-109 D-3: how a job on this partition asks for GPUs. "" keeps the
    # site-wide rule (scheduler.gpus / step_executor.gpus); "none" never
    # emits --gres (RCCS ng-dgx-* reject --gres/--gpus); "gres" emits
    # --gres=<gres> (else gpu:<count>), even when the site rule says gpus: 0.
    gpu_request: str = ""
    # The exact Slurm gres string for gpu_request "gres", e.g.
    # "gpu:PRO6000-96GB:2" (RCCS ai-pro6000: two GPUs per node).
    gres: str = ""
    # The partition allocates whole nodes (Slurm OverSubscribe=EXCLUSIVE):
    # jobs there say --exclusive, so the request matches what Slurm grants.
    exclusive: bool = False
    needs_netavark_switch: bool = True  # force netavark backend file on startup
    # ADR-139 D-8: what a workflow step with typed resources may ask of this
    # partition. The defaults give nothing: one node, one rank. A step that
    # asks for more is refused by name, never cut down.
    step_max_nodes: int = 1  # nodes one step attempt may span
    step_launchers: list[str] = field(default_factory=list)  # e.g. ["srun"]
    step_parallelism: list[str] = field(default_factory=list)  # e.g. ["tasks"]
    # How the ranks of one allocation reach each other: "none" or "host".
    # "host" puts each rank's container on its node's network: the site says
    # the reach of its compute nodes is the reach it gives a step (UMRS adds
    # no filter). Never implied by another key.
    step_rank_network: str = "none"
    # Ceiling on a model server's --gpu-memory-utilization on this partition
    # (0 = no cap). For nodes whose GPU is shared with co-located services
    # (e.g. GB10: harness + vision sidecar take CUDA memory first).
    gpu_mem_util_max: float = 0.0


@dataclass
class StepExecutorConfig:
    """Workflow step execution backend.

    When ``kind="slurm"`` the server submits each workflow step as a
    Slurm job to a GPU compute node (``SlurmStepExecutor``).  This is
    the correct mode for RCCS / AI4S deployments where UMRS runs on a
    login node and steps must execute on compute nodes with GPUs.

    When ``kind="inproc"`` (default) steps run in the UMRS server
    process — suitable for development or steps that do not need a
    GPU.
    """

    kind: str = "inproc"  # inproc | slurm | slurm-remote | podman | subprocess
    # Slurm partition (e.g. "1n1gpu"). The connected-HPC lane also takes a
    # comma list of candidates (ADR-109 D-3) and submits each step to ONE of
    # them: the earliest sbatch --test-only start, ties to the list order.
    partition: str = ""
    gpus: int = 1  # Number of GPUs to request
    cpus: int = 8  # CPUs per task
    memory: str = "32G"  # Memory per node
    time_limit: str = "01:00:00"  # Time limit
    account: str = ""  # Default Slurm account (optional)
    image: str = ""  # Default container image for steps
    gpu: bool = True  # Whether to attach GPU by default
    # How the HPC lane hands a step that needs a GPU its devices: "cdi"
    # (NVIDIA, --device nvidia.com/gpu=all), "rocm" (AMD, --device /dev/kfd
    # --device /dev/dri) or "nvidia-devices" (the NVIDIA device nodes + host
    # driver libraries found on the node; podman builds without CDI support,
    # RCCS GB10). The lane refuses any other value before submitting.
    gpu_form: str = "cdi"
    # How a step that needs a GPU asks Slurm for it when its partition's
    # profile sets no gpu_request (ADR-109 D-3): "gres" --gres=gpu:<gpus>
    # (default), or "gpus" --gpus=<gpus> (RIKYU's submit filter refuses
    # --gres=gpu:N and accepts only --gpus=N, 2026-11-08).
    gpu_flag: str = "gres"
    # Parent of the per-step workdirs; must be on a filesystem the compute
    # nodes see (required for slurm-remote: a path on the CLUSTER). With
    # kind: podman it is a path on this host, exported as UMRS_STEP_WORKDIR
    # (DEC-064-WD); in a containerised UMRS an identical host/container path.
    workdir_root: str = ""
    # ADR-074 HPC lane for uploaded step code (build spec 2026-09-26 §1).
    # The site's HPC lane may run uploaded code; false keeps it closed.
    remote_enabled: bool = False
    # Sites without a live lane: "refuse" uploaded code by name, or
    # "legacy_in_process" (the pre-ADR-074 lanes; an explicit transition).
    uploaded_code: str = "refuse"
    # Cluster dir holding umrs-step-<sha12>-<arch>.tar (+ .sha256, .id).
    image_archive_dir: str = ""
    # ADR-112 B2 (plan §5 B2.0 §2): a server-local JSON file
    # {"<ref>": {"<arch>": {"image_id": <64 hex>, "archive_sha256": <64 hex>}}}
    # the converge's image stage writes; a gated run's intent pins its images
    # from it. Empty: this site cannot propose gated runs (no_image_digests).
    image_digests: str = ""
    # Images routing_hints.image may name besides the platform image (D-7).
    allowed_images: list[str] = field(default_factory=list)
    # Cluster paths of umrs_step_helper.py and mini-rivault-llm/venue.sh in
    # the pinned cluster checkout.
    helper_path: str = ""
    venue_script: str = ""
    # Max queue wait, separate from the step's wall time.
    queue_timeout: str = "06:00:00"
    # --pids-limit of the step container; 0 drops it for a venue whose
    # runtime cannot apply it (the job refuses to run a step otherwise).
    pids_limit: int = 512
    # "disabled": the venue grants the step job no cgroup of its own (Slurm
    # cgroup v2 without delegation, as the rccs GB10 nodes — R2, 2026-09-26),
    # so the container runs with --cgroups=disabled inside the job's Slurm
    # cgroup (scancel and the job's limits still hold); pids_limit must be 0.
    cgroups: str = "enabled"
    # RLIMIT_NPROC of the step container (--ulimit nproc): a process bound
    # that needs no cgroup. 0 omits it.
    nproc_limit: int = 0
    # ADR-109 D-4: how long a step waits for its endpoint to become READY
    # (queue plus model load) before it fails by name; 0 = fail at once.
    endpoint_wait_sec: int = 2700
    # ADR-109 D-5: byte caps of a staged step's endpoint forwarder (request
    # body, one answer, everything the step sends and receives); 0 = the
    # forwarder's default (32 MiB, 256 MiB, 4 GiB).
    endpoint_max_request_bytes: int = 0
    endpoint_max_response_bytes: int = 0
    endpoint_max_total_bytes: int = 0
    # Verified-project → Slurm account overrides; an unlisted project uses account.
    # Appended after every existing positional field for constructor compatibility.
    project_accounts: dict[str, str] = field(default_factory=dict)
    # ADR-091 D-3: "podman" opts this site into the local staged podman lane
    # for uploaded step code when no HPC lane is available; "" (default)
    # keeps today's behaviour (HPC lane, uploaded_code switch or refusal).
    uploaded_code_lane: str = ""


@dataclass
class DatabaseConfig:
    """PostgreSQL connection settings."""

    host: str = "localhost"
    port: int = 5432
    superuser: str = "postgres"
    superuser_password: str = "postgres"
    user_password: str = ""
    registry_dsn: str = ""  # UMRS_REGISTRY_POSTGRES_DSN


@dataclass
class SiteConfig:
    """
    Top-level site configuration.

    One instance per UMRS deployment site (cluster, workstation, laptop, …).
    """

    name: str = "default"
    description: str = ""
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    vllm: VllmConfig = field(default_factory=VllmConfig)
    step_executor: StepExecutorConfig = field(default_factory=StepExecutorConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    data_transfer: DataTransferConfig = field(default_factory=DataTransferConfig)
    batch_runs: BatchRunsConfig = field(default_factory=BatchRunsConfig)
    # None = no ``sources`` block: the server lane of external data sources
    # is off (ADR-131 D-5; rules in ``site_sources``).
    sources: SourcesPolicy | None = None
    # None keeps the legacy path validator; a block opts into caller roots.
    model_folders: ModelFoldersConfig | None = None
    partition_profiles: dict[str, PartitionProfile] = field(default_factory=dict)
    strict_secrets: bool = False  # Fail provisioning when required secrets missing
    # U3 S3 (ADR-117 §6): enabled UMRS extensions; None = not configured
    # (the loader then applies UMRS_EXTENSIONS or its transitional default).
    extensions: list[str] | None = None
    # ADR-083 D-1 (slice KN-S5): ``knowledge.embedding_spaces`` and future
    # knowledge keys, kept raw; umrs.knowledge.embedding_space_site parses it.
    knowledge: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    # --- helpers -----------------------------------------------------------

    # --- helpers -----------------------------------------------------------

    def get_partition_profile(self, partition: str) -> PartitionProfile | None:
        """Look up a partition profile by name.

        Returns ``None`` when no profile is registered for *partition*.
        """
        return self.partition_profiles.get(partition)

    def partition_env(self, partition: str) -> dict[str, str]:
        """Return env vars for a specific partition profile.

        Useful for the wrapper to apply declarative overrides
        (userns_mode, OCI runtime, docker_tag, etc.) without runtime detection.
        Returns an empty dict when no profile is registered.
        """
        pp = self.get_partition_profile(partition)
        if pp is None:
            return {}
        env: dict[str, str] = {
            "RIVAULT_PARTITION_ARCH": pp.arch,
            "RIVAULT_PARTITION_GPU_VENDOR": pp.gpu_vendor,
            "RIVAULT_PARTITION_OCI_RUNTIME": pp.oci_runtime,
            "RIVAULT_USERNS_MODE": pp.userns_mode,
            "RIVAULT_PARTITION_NETWORK_BACKEND": pp.network_backend,
            "RIVAULT_PARTITION_GPUS": str(pp.gpus),
            "RIVAULT_PARTITION_NEEDS_NETAVARK": "1"
            if pp.needs_netavark_switch
            else "0",
        }
        if pp.vllm_docker_tag:
            env["VLLM_DOCKER_TAG"] = pp.vllm_docker_tag
        if pp.vllm_docker_image:
            env["VLLM_DOCKER_IMAGE"] = pp.vllm_docker_image
        if pp.litellm_image:
            env["LITELLM_IMAGE"] = pp.litellm_image
        return env

    def to_env(self) -> dict[str, str]:
        """Export SiteConfig as a flat dict of environment variables.

        This allows existing code that reads ``os.environ`` to work with
        values loaded from ``site.yaml`` without refactoring every call-site.
        """
        env: dict[str, str] = {}
        for layer in (
            _scheduler_env(self.scheduler),
            _runtime_env(self.runtime),
            _storage_env(self.storage),
            _network_env(self.network),
            _vllm_env(self.vllm),
            _step_executor_env(self.step_executor),
            _database_env(self.database),
        ):
            env.update(layer)
        if self.scheduler.kind == "slurm-remote":
            # No local Slurm CLI: a workflow's `slurm` steps submit over SSH.
            env["UMRS_SLURM_STEP_SUBMIT"] = "remote"
        return {k: v for k, v in env.items() if v}

    def inject_env(self, overwrite: bool = False) -> None:
        """Write :meth:`to_env` values into ``os.environ``.

        Parameters
        ----------
        overwrite
            If *False* (default), existing env vars take precedence.
        """
        for key, value in self.to_env().items():
            if overwrite or key not in os.environ:
                os.environ[key] = value


def _scheduler_env(scheduler: SchedulerConfig) -> dict[str, str]:
    env: dict[str, str] = {}
    partition_candidates = _split_partitions(scheduler.partition)
    if partition_candidates:
        env["SLURM_PARTITIONS"] = ",".join(partition_candidates)
        env["SLURM_PARTITION"] = partition_candidates[0]
    elif scheduler.partition:
        env["SLURM_PARTITION"] = scheduler.partition
    env["SLURM_TIME"] = scheduler.time_limit
    env["SLURM_GPUS"] = str(scheduler.gpus)
    env["SLURM_CPUS"] = str(scheduler.cpus)
    env["SLURM_MEM"] = scheduler.memory
    env["SLURM_NODES"] = str(scheduler.nodes)
    return env


def _nonempty_env(*pairs: tuple[str, str]) -> dict[str, str]:
    """``{name: value}`` for every pair whose value is set (order kept)."""
    return {name: value for name, value in pairs if value}


def _runtime_env(runtime: RuntimeConfig) -> dict[str, str]:
    return _nonempty_env(
        ("RIVAULT_DIR", runtime.rivault_dir),
        ("UMRS_REPO", runtime.repo_dir),
        ("BENTOML_VISION_IMAGE", runtime.vision_image),
        ("RIVAULT_PROFILES", " ".join(runtime.profiles)),
        ("RIVAULT_CGROUP_MANAGER", runtime.cgroup_manager),
        ("RIVAULT_STORAGE_ROOT", runtime.storage_root),
        ("RIVAULT_NETWORK_CONFIG_DIR", runtime.network_config_dir),
        ("RIVAULT_IMAGE_ARCHIVE_DIR", runtime.image_archive_dir),
        ("MCP_CUSTOM_IMAGE", runtime.mcp_custom_image),
        ("MCP_CUSTOM_COMMAND", runtime.mcp_custom_command),
        ("LOOP_JOB_IMAGE", runtime.loop_job_image),
    )


def _storage_env(storage: StorageConfig) -> dict[str, str]:
    env: dict[str, str] = {}
    if storage.model_cache_dir:
        env["VLLM_PATH_TO_HUGGINGFACE"] = storage.model_cache_dir
    if storage.sam3_model_path:
        env["SAM3_MODEL_PATH"] = storage.sam3_model_path
    if storage.hmae_model_path:
        env["HMAE_MODEL_PATH"] = storage.hmae_model_path
    if storage.hmae_config_path:
        env["HMAE_CONFIG_PATH"] = storage.hmae_config_path
    if storage.hmae_checkpoint:
        env["HMAE_CHECKPOINT"] = storage.hmae_checkpoint
    if storage.vision_tarball:
        env["VISION_TARBALL"] = storage.vision_tarball
    env["USER_MODEL_PATH"] = storage.user_model_path
    if storage.s3_tunnel_host:
        env["UMRS_S3_TUNNEL_HOST"] = storage.s3_tunnel_host
    env["UMRS_S3_TUNNEL_PORT"] = str(storage.s3_tunnel_port)
    return env


def _network_env(network: NetworkConfig) -> dict[str, str]:
    env: dict[str, str] = {
        "NGINX_LITELLM_DOCKER_PORT": str(network.litellm_port),
        "RIVAULT_PORT_MIN": str(network.port_range_min),
        "RIVAULT_PORT_MAX": str(network.port_range_max),
        "RIVAULT_PORT_STRATEGY": network.port_strategy,
        "RIVAULT_REMOTE_PORT": str(network.litellm_port),
    }
    proxy = network.egress_proxy_url
    env.update(
        _nonempty_env(
            ("LITELLM_MASTER_KEY", network.litellm_master_key),
            ("RIVAULT_HTTP_PROXY", proxy),
            ("RIVAULT_HTTPS_PROXY", proxy),
            ("EGRESS_GUARD_PROXY_URL", proxy),
            ("RIVAULT_NO_PROXY", network.egress_no_proxy),
            ("EGRESS_GUARD_IMAGE", network.egress_proxy_image),
            ("EGRESS_GUARD_COMMAND", network.egress_proxy_command),
            ("UMRS_GATEWAY_BASE", network.gateway_base),
            ("PRIV_SUBNET_POOL", network.private_subnet_pool),
        )
    )
    return env


def _step_executor_env(cfg: StepExecutorConfig) -> dict[str, str]:
    """Export step-executor config as env vars consumed by
    :func:`build_step_executor` and :class:`SlurmStepExecutor`.
    """
    env: dict[str, str] = {"UMRS_STEP_EXECUTOR": cfg.kind}
    if cfg.image:
        env["UMRS_STEP_IMAGE"] = cfg.image
    if cfg.gpu:
        env["UMRS_STEP_GPU"] = "1"
    env.update(_workdir_env(cfg))
    # Slurm knobs also when the default is inproc but a partition is set:
    # workflows that declare execution_mode=slurm still need them.
    if cfg.kind in ("slurm", "slurm-remote") or cfg.partition:
        if cfg.partition:
            env["UMRS_SLURM_PARTITION"] = cfg.partition
        env["UMRS_SLURM_GPUS"] = str(cfg.gpus)
        env["UMRS_SLURM_CPUS"] = str(cfg.cpus)
        env["UMRS_SLURM_MEM"] = cfg.memory
        env["UMRS_SLURM_TIME"] = cfg.time_limit
        if cfg.account:
            env["UMRS_SLURM_ACCOUNT"] = cfg.account
        if cfg.project_accounts:
            env["UMRS_SLURM_PROJECT_ACCOUNTS"] = json.dumps(
                cfg.project_accounts, sort_keys=True, separators=(",", ":")
            )
    env.update(_step_lane_env(cfg))
    env.update(_local_lane_env(cfg))
    return env


def _workdir_env(cfg: StepExecutorConfig) -> dict[str, str]:
    """``step_executor.workdir_root`` for the lane that uses it.

    The Slurm lanes read it as UMRS_SLURM_WORKDIR_ROOT (a path the compute
    nodes see). A local podman lane (``kind: podman``, or the staged lane
    for uploaded code on a site whose step kind is not Slurm) also gets it
    as UMRS_STEP_WORKDIR (DEC-064-WD, ADR-091 D-5): a path on THIS host,
    where the per-step workdir is created. Other kinds keep the cluster path
    out of UMRS_STEP_WORKDIR so a local lane never mkdtemp's under it.
    """
    if not cfg.workdir_root:
        return {}
    env = {"UMRS_SLURM_WORKDIR_ROOT": cfg.workdir_root}
    if _local_podman_lane(cfg):
        env["UMRS_STEP_WORKDIR"] = cfg.workdir_root
    return env


def _local_podman_lane(cfg: StepExecutorConfig) -> bool:
    """Whether ``workdir_root`` is a path on this host: ``kind: podman``, or
    the staged podman lane for uploaded code (ADR-091) where the step kind
    is not Slurm (whose root is a cluster path)."""
    if cfg.kind == "podman":
        return True
    return cfg.uploaded_code_lane == "podman" and cfg.kind not in (
        "slurm",
        "slurm-remote",
    )


def _local_lane_env(cfg: StepExecutorConfig) -> dict[str, str]:
    """The staged podman lane's opt-in and its container limits (ADR-091
    D-1, D-3): ``uploaded_code_lane``, ``memory`` and ``cpus``."""
    if cfg.uploaded_code_lane != "podman":
        return {"UMRS_STEP_UPLOADED_CODE_LANE": cfg.uploaded_code_lane}
    return {
        "UMRS_STEP_UPLOADED_CODE_LANE": cfg.uploaded_code_lane,
        "UMRS_STEP_MEMORY": cfg.memory,
        "UMRS_STEP_CPUS": str(cfg.cpus) if cfg.cpus else "",
    }


def _step_lane_env(cfg: StepExecutorConfig) -> dict[str, str]:
    """The uploaded-code HPC lane knobs (ADR-074, build spec 2026-09-26 §1)."""
    images = cfg.allowed_images
    if isinstance(images, str):
        images = _split_partitions(images)
    return {
        "UMRS_STEP_REMOTE_ENABLED": "1" if cfg.remote_enabled else "",
        "UMRS_STEP_UPLOADED_CODE": cfg.uploaded_code,
        "UMRS_STEP_IMAGE_ARCHIVE_DIR": cfg.image_archive_dir,
        "UMRS_STEP_ALLOWED_IMAGES": ",".join(str(i).strip() for i in images),
        "UMRS_STEP_HELPER": cfg.helper_path,
        "UMRS_STEP_VENUE_SCRIPT": cfg.venue_script,
        "UMRS_SLURM_QUEUE_TIMEOUT": cfg.queue_timeout,
        "UMRS_STEP_PIDS_LIMIT": str(int(cfg.pids_limit)),
        "UMRS_STEP_CGROUPS": cfg.cgroups,
        "UMRS_STEP_NPROC_LIMIT": str(int(cfg.nproc_limit)),
        "UMRS_STEP_GPU_FORM": cfg.gpu_form,
        "UMRS_STEP_GPU_FLAG": cfg.gpu_flag,
        "UMRS_STEP_ENDPOINT_WAIT_SEC": str(int(cfg.endpoint_wait_sec)),
        "UMRS_STEP_ENDPOINT_MAX_REQUEST_BYTES": str(
            int(cfg.endpoint_max_request_bytes)
        ),
        "UMRS_STEP_ENDPOINT_MAX_RESPONSE_BYTES": str(
            int(cfg.endpoint_max_response_bytes)
        ),
        "UMRS_STEP_ENDPOINT_MAX_TOTAL_BYTES": str(int(cfg.endpoint_max_total_bytes)),
    }


def _vllm_env(vllm: VllmConfig) -> dict[str, str]:
    return {
        "VLLM_MODEL": vllm.model,
        "VLLM_DOCKER_TAG": vllm.docker_tag,
        "VLLM_GPU_MEM_UTIL": str(vllm.gpu_mem_util),
        "VLLM_MAX_MODEL_LEN": str(vllm.max_model_len),
        "VLLM_MAX_NUM_SEQS": str(vllm.max_num_seqs),
        "VLLM_TENSOR_PARALLEL_SIZE": str(vllm.tensor_parallel_size),
        "VLLM_GPU_MEMORY_UTILIZATION": str(vllm.gpu_mem_util),
        "VLLM_ENABLE_PREFIX_CACHING": "true" if vllm.enable_prefix_caching else "false",
    }


def _database_env(database: DatabaseConfig) -> dict[str, str]:
    env: dict[str, str] = {"DB_HOST": database.host, "DB_PORT": str(database.port)}
    if database.superuser:
        env["DB_SUPERUSER"] = database.superuser
        env["POSTGRES_USER"] = database.superuser
    if database.superuser_password:
        env["DB_SUPERUSER_PASSWORD"] = database.superuser_password
        env["POSTGRES_PASSWORD"] = database.superuser_password
    if database.user_password:
        env["DB_USER_PASSWORD"] = database.user_password
    if database.registry_dsn:
        env["UMRS_REGISTRY_BACKEND"] = "postgres"
        env["UMRS_REGISTRY_POSTGRES_DSN"] = database.registry_dsn
    return env


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def _default_site_config_path() -> str:
    return get_resolved_umrs_subdir("site.yaml")


_SEARCH_PATHS = [
    lambda: os.environ.get("UMRS_SITE_CONFIG", ""),
    lambda: str(Path.cwd() / "site.yaml"),
    _default_site_config_path,
]


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (non-destructive)."""
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _apply_env_fallbacks(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill intentionally blank YAML values from environment variables."""
    merged = dict(raw)
    network = dict(merged.get("network") or {})
    if not network.get("litellm_master_key") and os.getenv("LITELLM_MASTER_KEY"):
        network["litellm_master_key"] = os.environ["LITELLM_MASTER_KEY"]
    if network:
        merged["network"] = network
    return merged


def _dict_to_dataclass(cls, data: dict):
    """Construct a dataclass from a dict, ignoring unknown keys."""
    import dataclasses

    field_names = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in field_names})


def resolve_site_config_path(path: str | None = None) -> str | None:
    """The site.yaml :func:`load_site_config` would read, or None.

    An explicit *path* is the only candidate when given; otherwise the
    search paths are tried in order. Lets callers (the server's startup
    log) name the file without triggering ``FileNotFoundError``.
    """
    path_fns = [lambda: path] if path else _SEARCH_PATHS
    for path_fn in path_fns:  # lazy: later search paths are only computed if needed
        candidate = path_fn()
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def load_site_config(path: str | None = None) -> SiteConfig:
    """Load a SiteConfig from a YAML file.

    Parameters
    ----------
    path
        Explicit file path.  When *None*, the standard search paths are tried.

    Raises
    ------
    FileNotFoundError
        If no site.yaml is found.
    """
    resolved = resolve_site_config_path(path)
    if not resolved:
        raise FileNotFoundError(
            "No site.yaml found.  Set UMRS_SITE_CONFIG or place site.yaml in "
            "the working directory or the resolved UMRS config directory."
        )

    raw = _expand_env_refs(_load_raw_with_extends(resolved))

    logger.info("Loaded site config from %s", resolved)
    raw = _apply_env_fallbacks(raw)
    return _parse_raw(raw)


def _load_raw_with_extends(path: str, _seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """Read *path*; honour ``extends: <base site.yaml>`` (ADR-045 D5).

    The base (relative to the extending file unless absolute) is loaded first
    and this file is deep-merged over it: mappings merge key by key (so a
    front overlay can adjust one field of one partition profile), scalars and
    lists replace. ``extends`` chains are followed; cycles raise.
    """
    import yaml  # deferred to avoid hard dep when unused

    real = os.path.realpath(path)
    if real in _seen:
        chain = " -> ".join(_seen + (real,))
        raise ValueError(f"site.yaml extends cycle: {chain}")
    with open(real) as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"site.yaml must be a mapping: {path}")
    base_ref = raw.pop("extends", None)
    if not base_ref:
        return raw
    base_path = os.path.expanduser(os.path.expandvars(str(base_ref)))
    if not os.path.isabs(base_path):
        base_path = os.path.join(os.path.dirname(real), base_path)
    return _deep_merge(_load_raw_with_extends(base_path, _seen + (real,)), raw)


_HPC_ACCESS_KEYS = frozenset(
    {"operator", "modes_allowed", "default_mode", "service_account", "user_account"}
)
_SERVICE_ACCOUNT_KEYS = frozenset(
    {"login", "personal", "consent_ref", "allowed_projects"}
)
_USER_ACCOUNT_KEYS = frozenset(
    {
        "methods",
        "signing_domain",
        "from_address",
        "uv_required",
        "gate_min_version",
        "profile",
    }
)
#: Top-level keys of the gate site profile a site may override (plan §5
#: B2.0 §2); the gate validates the whole profile, values included.
GATE_PROFILE_KEYS = frozenset(
    {
        "slurm",
        "partitions",
        "gpu",
        "podman",
        "venue",
        "image_archive_dir",
        "caps",
        "endpoint",
        "watch_seconds",
    }
)
# A DNS name with at least one dot: lowercase labels of 1-63 characters.
_DNS_NAME = re.compile(
    r"^(?=.{1,253}$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$"
)


def _hpc_mapping(value: Any, where: str, allowed: frozenset[str]) -> dict[str, Any]:
    """A mapping with only *allowed* keys, or ValueError naming *where*."""
    if not isinstance(value, dict):
        raise ValueError(f"site.yaml {where} must be a mapping")  # noqa: TRY004
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise ValueError(f"site.yaml {where} has unknown key(s): {', '.join(unknown)}")
    return value


def _hpc_str_list(value: Any, where: str) -> list[str]:
    """A YAML list of strings (a bare scalar is refused, never split)."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"site.yaml {where} must be a list of strings")
    return [v.strip() for v in value if v.strip()]


def _parse_service_account(value: Any) -> ServiceAccountAccess:
    where = "scheduler.hpc_access.service_account"
    data = _hpc_mapping(value, where, _SERVICE_ACCOUNT_KEYS)
    personal = data.get("personal", False)
    if not isinstance(personal, bool):
        raise ValueError(f"site.yaml {where}.personal must be true or false")  # noqa: TRY004
    return ServiceAccountAccess(
        login=str(data.get("login") or "").strip(),
        personal=personal,
        consent_ref=str(data.get("consent_ref") or "").strip(),
        allowed_projects=_hpc_str_list(
            data.get("allowed_projects"), f"{where}.allowed_projects"
        ),
    )


def _hpc_bool(data: dict[str, Any], key: str, where: str) -> bool:
    value = data.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"site.yaml {where}.{key} must be true or false")  # noqa: TRY004
    return value


def _gate_min_version(data: dict[str, Any], where: str) -> int:
    value = data.get("gate_min_version", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"site.yaml {where}.gate_min_version must be an integer >= 1")
    return value


def _from_address(data: dict[str, Any], where: str) -> str:
    """The gate's own rule (``hpc_gate.check_from_address``), so a site never
    publishes a ``from=`` list that r4 or the gate then refuses to write."""
    value = str(data.get("from_address") or "").strip()
    if not value:
        return ""
    from umrs_protocol.hpc_gate import check_from_address

    try:
        return check_from_address(value)
    except ValueError as exc:
        raise ValueError(
            f"site.yaml {where}.from_address must be sshd from= patterns, "
            "comma-separated (hosts, addresses, CIDR, wildcards, a leading '!'; "
            f"no quotes, spaces or empty items): {exc}"
        ) from None


def _parse_user_account(value: Any) -> UserAccountAccess:
    where = "scheduler.hpc_access.user_account"
    data = _hpc_mapping(value, where, _USER_ACCOUNT_KEYS)
    return UserAccountAccess(
        methods=_hpc_str_list(data.get("methods"), f"{where}.methods"),
        signing_domain=str(data.get("signing_domain") or "").strip(),
        from_address=_from_address(data, where),
        uv_required=_hpc_bool(data, "uv_required", where),
        gate_min_version=_gate_min_version(data, where),
        profile=dict(
            _hpc_mapping(
                data.get("profile") or {}, f"{where}.profile", GATE_PROFILE_KEYS
            )
        ),
    )


def _check_user_account(cfg: HpcAccessConfig) -> None:
    """A site that allows ``user_account`` names its signing domain (plan
    §4 B1.5a): the namespaces end in it, so an empty or malformed one would
    let a signature for another platform verify here."""
    if "user_account" not in cfg.modes_allowed:
        return
    domain = cfg.user_account.signing_domain if cfg.user_account else ""
    if not _DNS_NAME.fullmatch(domain):
        raise ValueError(
            "site.yaml scheduler.hpc_access.user_account.signing_domain is "
            "required when modes_allowed lists user_account: the platform's "
            f"lowercase DNS name (got {domain!r})"
        )


def _check_hpc_modes(cfg: HpcAccessConfig) -> None:
    """Modes are the two names; the default is one of them; its block exists."""
    bad = [m for m in cfg.modes_allowed if m not in HPC_ACCESS_MODES]
    if bad:
        raise ValueError(
            f"site.yaml scheduler.hpc_access.modes_allowed has unknown mode(s) "
            f"{bad}; allowed: {list(HPC_ACCESS_MODES)}"
        )
    if cfg.default_mode not in cfg.modes_allowed:
        raise ValueError(
            f"site.yaml scheduler.hpc_access.default_mode {cfg.default_mode!r} "
            f"is not in modes_allowed {cfg.modes_allowed}"
        )
    if "service_account" in cfg.modes_allowed and cfg.service_account is None:
        raise ValueError(
            "site.yaml scheduler.hpc_access.service_account is required when "
            "modes_allowed lists service_account"
        )


def _check_service_login(cfg: HpcAccessConfig, extra: Any) -> None:
    """``service_account.login`` must be the login the backend actually uses."""
    raw_user = extra.get("ssh_user") if isinstance(extra, dict) else None
    ssh_user = str(raw_user or "").strip()
    if cfg.service_account is None or not ssh_user:
        return
    if cfg.service_account.login != ssh_user:
        raise ValueError(
            "site.yaml scheduler.hpc_access.service_account.login must equal "
            "extra.ssh_user (the platform login every lane connects as)"
        )


def _parse_hpc_access(value: Any, extra: Any) -> HpcAccessConfig:
    """Parse and validate ``scheduler.hpc_access`` fail-closed (ADR-112 D-1)."""
    data = _hpc_mapping(value, "scheduler.hpc_access", _HPC_ACCESS_KEYS)
    sa_raw, ua_raw = data.get("service_account"), data.get("user_account")
    cfg = HpcAccessConfig(
        operator=str(data.get("operator") or "").strip(),
        modes_allowed=_hpc_str_list(
            data.get("modes_allowed"), "scheduler.hpc_access.modes_allowed"
        ),
        default_mode=str(data.get("default_mode") or "").strip(),
        service_account=None if sa_raw is None else _parse_service_account(sa_raw),
        user_account=None if ua_raw is None else _parse_user_account(ua_raw),
    )
    _check_hpc_modes(cfg)
    _check_service_login(cfg, extra)
    _check_user_account(cfg)
    return cfg


def _data_transfer_default_mode(
    data: dict[str, Any], modes: list[str], where: str
) -> str:
    """Resolve and validate ``default_mode`` for a data-transfer block."""
    default = data.get("default_mode")
    if "default_mode" not in data and len(modes) == 1:
        default = modes[0]
    if not isinstance(default, str) or default not in modes:
        raise ValueError(
            f"site.yaml {where}.default_mode {default!r} is not in modes_allowed {modes}"
        )
    return default


_DATA_TRANSFER_KEYS = frozenset({"modes_allowed", "default_mode", "client_endpoint"})


def _parse_data_transfer(value: Any) -> DataTransferConfig:
    """Parse and validate the top-level ``data_transfer`` block."""
    where = "data_transfer"
    if value is None:
        return DataTransferConfig()
    data = _hpc_mapping(value, where, _DATA_TRANSFER_KEYS)
    raw_modes = data.get("modes_allowed")
    modes = _hpc_str_list(raw_modes, f"{where}.modes_allowed")
    if raw_modes is not None and len(modes) != len(raw_modes):
        raise ValueError(
            f"site.yaml {where}.modes_allowed must contain non-empty modes"
        )
    if not modes:
        raise ValueError(f"site.yaml {where}.modes_allowed must be a non-empty list")
    if len(modes) != len(set(modes)):
        raise ValueError(f"site.yaml {where}.modes_allowed must not repeat modes")
    bad = [mode for mode in modes if mode not in DATA_TRANSFER_MODES]
    if bad:
        raise ValueError(
            f"site.yaml {where}.modes_allowed has unknown mode(s) {bad}; "
            f"allowed: {list(DATA_TRANSFER_MODES)}"
        )
    default = _data_transfer_default_mode(data, modes, where)
    return DataTransferConfig(
        modes_allowed=modes,
        default_mode=default,
        client_endpoint=parse_client_endpoint(data.get("client_endpoint")),
    )


def _parse_batch_runs(value: Any) -> BatchRunsConfig:
    """Parse the top-level ``batch_runs`` block; every value is a positive
    integer, and a missing one keeps its default."""
    if value is None:
        return BatchRunsConfig()
    allowed = frozenset(BatchRunsConfig.__dataclass_fields__)
    data = _hpc_mapping(value, "batch_runs", allowed)
    for key, number in data.items():
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise ValueError(f"site.yaml batch_runs.{key} must be a positive integer")
    return BatchRunsConfig(**data)


def _parse_model_folders(value: Any) -> ModelFoldersConfig | None:
    """Parse the optional approved roots for user-owned model folders."""
    where = "model_folders"
    if value is None:
        return None
    data = _hpc_mapping(value, where, frozenset({"approved_roots"}))
    raw_roots = data.get("approved_roots")
    roots = _hpc_str_list(raw_roots, f"{where}.approved_roots")
    if not roots or len(roots) != len(raw_roots or []):
        raise ValueError(f"site.yaml {where}.approved_roots must be a non-empty list")
    if len(set(roots)) != len(roots):
        raise ValueError(f"site.yaml {where}.approved_roots must contain unique paths")
    if any(not os.path.isabs(root) for root in roots):
        raise ValueError(
            f"site.yaml {where}.approved_roots must contain absolute paths"
        )
    return ModelFoldersConfig(approved_roots=roots)


_WIDEST_ACCESS = ("owner", "project", "any")


def _parse_own_model_endpoints(value: Any) -> OwnModelEndpointsConfig:
    """Parse ``scheduler.own_model_endpoints`` fail-closed (ADR-122 D-4)."""
    where = "scheduler.own_model_endpoints"
    data = _hpc_mapping(value, where, frozenset({"widest_access"}))
    widest = str(data.get("widest_access") or "project").strip()
    if widest not in _WIDEST_ACCESS:
        raise ValueError(
            f"site.yaml {where}.widest_access must be one of "
            f"{', '.join(_WIDEST_ACCESS)} (got {widest!r})"
        )
    return OwnModelEndpointsConfig(widest_access=widest)


def _parse_scheduler(raw_scheduler: Any, extra: Any) -> SchedulerConfig:
    """SchedulerConfig with its nested blocks parsed explicitly (never dropped)."""
    data = dict(raw_scheduler or {})
    hpc_raw = data.pop("hpc_access", None)
    own_raw = data.pop("own_model_endpoints", None)
    scheduler = _dict_to_dataclass(SchedulerConfig, data)
    if own_raw is not None:
        scheduler.own_model_endpoints = _parse_own_model_endpoints(own_raw)
    if hpc_raw is not None:
        scheduler.hpc_access = _parse_hpc_access(hpc_raw, extra)
    _log_retired_delegation(scheduler)
    return scheduler


def _log_retired_delegation(scheduler: SchedulerConfig) -> None:
    """One ERROR at load for a site file that still says ``per_user_ssh``
    (plan §3 A.1), naming ``hpc_access``, whether or not the file declares it."""
    if scheduler.slurm_delegation != "per_user_ssh":
        return
    then = (
        "scheduler.hpc_access governs; delete the slurm_delegation line."
        if scheduler.hpc_access is not None
        else "declare scheduler.hpc_access instead. Until then user-work lanes "
        "refuse non-admins (mode_undeclared)."
    )
    logger.error(
        "site.yaml scheduler.slurm_delegation: per_user_ssh is retired "
        "(ADR-112) and ignored; %s",
        then,
    )


def _parse_raw(raw: dict[str, Any]) -> SiteConfig:
    """Turn a raw YAML dict into a :class:`SiteConfig`."""
    pp_raw = raw.get("partition_profiles", {})
    profiles: dict[str, PartitionProfile] = {}
    if isinstance(pp_raw, dict):
        for name, pdata in pp_raw.items():
            if isinstance(pdata, dict):
                profiles[name] = _dict_to_dataclass(PartitionProfile, pdata)

    return SiteConfig(
        name=raw.get("name", "default"),
        description=raw.get("description", ""),
        scheduler=_parse_scheduler(raw.get("scheduler"), raw.get("extra")),
        runtime=_dict_to_dataclass(RuntimeConfig, raw.get("runtime", {})),
        storage=_dict_to_dataclass(StorageConfig, raw.get("storage", {})),
        network=_dict_to_dataclass(NetworkConfig, raw.get("network", {})),
        vllm=_dict_to_dataclass(VllmConfig, raw.get("vllm", {})),
        step_executor=_dict_to_dataclass(
            StepExecutorConfig, raw.get("step_executor", {})
        ),
        database=_dict_to_dataclass(DatabaseConfig, raw.get("database", {})),
        data_transfer=_parse_data_transfer(raw.get("data_transfer")),
        batch_runs=_parse_batch_runs(raw.get("batch_runs")),
        sources=parse_sources(raw.get("sources")),
        model_folders=_parse_model_folders(raw.get("model_folders")),
        partition_profiles=profiles,
        extra=raw.get("extra", {}),
        extensions=_parse_extensions(raw.get("extensions")),
        knowledge=_parse_knowledge(raw.get("knowledge")),
    )


def _parse_knowledge(value: Any) -> dict[str, Any]:
    """site.yaml ``knowledge:``; absent is ``{}``, anything but a mapping is
    an error (the entries are validated where they are used)."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("site.yaml 'knowledge' must be a mapping")
    return dict(value)


def _parse_extensions(value: Any) -> list[str] | None:
    """site.yaml ``extensions: [r4]``; anything but a list of names is an error."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError("site.yaml 'extensions' must be a list of extension names")
    return list(value)


def default_site_config() -> SiteConfig:
    """Return a SiteConfig populated from environment variables only.

    This is the fallback when no ``site.yaml`` exists — it ensures that
    existing env-var-based deployments continue to work unchanged.
    """
    cfg = SiteConfig(name="env-fallback")

    # Scheduler
    cfg.scheduler.kind = os.getenv("RIVAULT_ORCHESTRATOR", "slurm")
    cfg.scheduler.partition = os.getenv(
        "SLURM_PARTITIONS", os.getenv("SLURM_PARTITION", "")
    )
    cfg.scheduler.time_limit = os.getenv("SLURM_TIME", "04:00:00")
    cfg.scheduler.gpus = int(os.getenv("SLURM_GPUS", "1"))
    cfg.scheduler.cpus = int(os.getenv("SLURM_CPUS", "8"))
    cfg.scheduler.memory = os.getenv("SLURM_MEM", "64G")

    # Runtime
    cfg.runtime.rivault_dir = os.getenv("RIVAULT_DIR", "")
    cfg.runtime.repo_dir = os.getenv("UMRS_REPO", "")
    cfg.runtime.vision_image = os.getenv("BENTOML_VISION_IMAGE", "umrs-vision:latest")
    cfg.runtime.storage_root = os.getenv("RIVAULT_STORAGE_ROOT", "")
    cfg.runtime.network_config_dir = os.getenv("RIVAULT_NETWORK_CONFIG_DIR", "")
    cfg.runtime.image_archive_dir = os.getenv("RIVAULT_IMAGE_ARCHIVE_DIR", "")
    cfg.runtime.mcp_custom_image = os.getenv("MCP_CUSTOM_IMAGE", "")
    cfg.runtime.mcp_custom_command = os.getenv("MCP_CUSTOM_COMMAND", "")
    cfg.runtime.loop_job_image = os.getenv("LOOP_JOB_IMAGE", "")
    profiles = os.getenv("RIVAULT_PROFILES", "")
    if profiles:
        cfg.runtime.profiles = profiles.split()
    # Storage
    cfg.storage.model_cache_dir = os.getenv("VLLM_PATH_TO_HUGGINGFACE", "")
    cfg.storage.sam3_model_path = os.getenv("SAM3_MODEL_PATH", "")
    cfg.storage.hmae_model_path = os.getenv("HMAE_MODEL_PATH", "")
    cfg.storage.hmae_config_path = os.getenv("HMAE_CONFIG_PATH", "")
    cfg.storage.hmae_checkpoint = os.getenv("HMAE_CHECKPOINT", "")
    cfg.storage.vision_tarball = os.getenv("VISION_TARBALL", "")
    cfg.storage.s3_tunnel_host = os.getenv("UMRS_S3_TUNNEL_HOST", "")
    cfg.storage.s3_tunnel_port = int(os.getenv("UMRS_S3_TUNNEL_PORT", "9000"))

    # Network
    cfg.network.litellm_port = int(
        os.getenv("NGINX_LITELLM_DOCKER_PORT", os.getenv("RIVAULT_REMOTE_PORT", "8001"))
    )
    cfg.network.litellm_master_key = os.getenv("LITELLM_MASTER_KEY", "")
    cfg.network.port_range_min = int(os.getenv("RIVAULT_PORT_MIN", "11434"))
    cfg.network.port_range_max = int(os.getenv("RIVAULT_PORT_MAX", "11534"))
    cfg.network.port_strategy = os.getenv("RIVAULT_PORT_STRATEGY", "static_range")
    cfg.network.egress_proxy_url = os.getenv(
        "RIVAULT_HTTP_PROXY",
        os.getenv("EGRESS_GUARD_PROXY_URL", ""),
    )
    cfg.network.egress_no_proxy = os.getenv("RIVAULT_NO_PROXY", "")
    cfg.network.egress_proxy_image = os.getenv("EGRESS_GUARD_IMAGE", "")
    cfg.network.egress_proxy_command = os.getenv("EGRESS_GUARD_COMMAND", "")
    cfg.network.gateway_base = compat_env("GATEWAY_BASE")  # UMRS_, then R4_
    cfg.network.private_subnet_pool = os.getenv("PRIV_SUBNET_POOL", "")

    # vLLM
    cfg.vllm.model = os.getenv("VLLM_MODEL", "intfloat/e5-base-v2")
    cfg.vllm.docker_tag = os.getenv("VLLM_DOCKER_TAG", "v0.20.0")
    cfg.vllm.gpu_mem_util = float(os.getenv("VLLM_GPU_MEM_UTIL", "0.10"))
    cfg.vllm.enable_prefix_caching = _env_bool("VLLM_ENABLE_PREFIX_CACHING", False)

    # Database
    cfg.database.host = os.getenv("DB_HOST", "localhost")
    cfg.database.port = int(os.getenv("DB_PORT", "5432"))
    cfg.database.superuser = os.getenv(
        "DB_SUPERUSER", os.getenv("POSTGRES_USER", "postgres")
    )
    cfg.database.superuser_password = os.getenv(
        "DB_SUPERUSER_PASSWORD", os.getenv("POSTGRES_PASSWORD", "postgres")
    )
    cfg.database.registry_dsn = os.getenv("UMRS_REGISTRY_POSTGRES_DSN", "")

    return cfg


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_site_config: SiteConfig | None = None


def get_site_config(path: str | None = None) -> SiteConfig:
    """Return the global site config singleton.

    On first call, tries to load ``site.yaml``; if not found, falls back to
    :func:`default_site_config` (env-var only).  Subsequent calls return the
    cached instance.
    """
    global _site_config
    if _site_config is not None:
        return _site_config

    try:
        _site_config = load_site_config(path)
    except FileNotFoundError:
        logger.info("No site.yaml found — falling back to environment variables")
        _site_config = default_site_config()

    return _site_config


def reset_site_config() -> None:
    """Clear the cached singleton (useful in tests)."""
    global _site_config
    _site_config = None


def this_site_name() -> str:
    """This process's site name, ``""`` when none is configured or it cannot
    be read (U3 S1 item 5; the venue routes' "claiming site" lookup).

    Wraps :func:`umrs.jobs.store.configured_site_name`, which raises on an
    unreadable site.yaml; callers here want the old soft behaviour.
    """
    from umrs.jobs.store import configured_site_name

    try:
        return configured_site_name()
    except Exception:
        logging.getLogger(__name__).warning("site name unresolved", exc_info=True)
        return ""
