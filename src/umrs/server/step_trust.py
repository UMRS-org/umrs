"""Which workflow steps are uploaded code, decided without importing them.

ADR-074 (Amendment 1): normal users upload their own workflows to run on
connected HPCs, and the UMRS server never imports or runs that code — an
import alone runs the module's top-level statements inside the server, with
every platform credential in reach.

A step is *uploaded code* when its entrypoint module lives in the workflow's
uploaded source tree (the worker puts that tree first on ``sys.path``, so any
top-level name it carries is the tree's), or when it is a platform template
that runs a caller-chosen command, binary or script (``ShellStep``,
``VideoStep``, ``ModelScriptStep``). Such a template is known by its class
name alone, so another import path to it changes nothing. Everything else is code the operator installed in the server image.

The site policy for that code lives here too: whether the hardened HPC lane
is available, the site's opt-in to the local staged podman lane (ADR-091),
the ``uploaded_code`` transition switch for sites without either, and the
step-image allow-list (ADR-074 D-7; build spec 2026-09-26 §1-§2).
"""

from __future__ import annotations

import logging
import os
from typing import Any

from umrs.shared.uploaded_code import (  # noqa: F401 — re-exported
    LEGACY_IN_PROCESS,
    UPLOADED_CODE_REFUSE,
    uploaded_code_policy,
)
from umrs.shared.uploaded_code import load_site_env as _load_site_env

logger = logging.getLogger(__name__)


MODEL_SCRIPT_CLASS = "ModelScriptStep"
#: Platform templates whose config names the command/binary/script they run.
_CALLER_COMMAND_CLASSES = frozenset({"ShellStep", "VideoStep", MODEL_SCRIPT_CLASS})
#: The lanes that run a step on a connected HPC (the ADR-061 ``gpu-job`` lane).
HPC_LANES = frozenset({"slurm", "slurm-remote"})
#: ADR-091: the local staged podman lane for uploaded code
#: (:class:`~umrs.server.podman_staged_step_executor.PodmanStagedStepExecutor`).
#: Not ``podman``: that name builds ``PodmanExecutor``, which is never
#: admitted for uploaded code (ADR-091 D-2).
PODMAN_STAGED_LANE = "podman-staged"
#: The lanes that run uploaded code staged: files in, a JSON reply out.
STAGED_LANES = HPC_LANES | {PODMAN_STAGED_LANE}
#: ``step_executor.uploaded_code_lane`` (``UMRS_STEP_UPLOADED_CODE_LANE``):
#: the one value that opts the site into :data:`PODMAN_STAGED_LANE`.
UPLOADED_CODE_LANE_PODMAN = "podman"
UPLOADED_CODE_LANE_ENV = "UMRS_STEP_UPLOADED_CODE_LANE"
#: Lanes that run a step without a container image (an image hint is moot).
IMAGELESS_LANES = frozenset({"inproc", "subprocess"})
#: ``step_executor.uploaded_code`` values (``UMRS_STEP_UPLOADED_CODE``).
#: What the HPC lane needs besides SSH submit and ``remote_enabled``.
_LANE_REQUIRED_ENV = ("UMRS_SLURM_WORKDIR_ROOT", "UMRS_STEP_HELPER", "UMRS_STEP_IMAGE")
_TRUE = frozenset({"1", "true", "yes", "on"})


def _module_in_tree(module_name: str, source_path: str | None) -> bool:
    top = module_name.split(".", 1)[0]
    # No module (a gate step) is no code; a bare root would match the tree itself.
    if not top or not source_path or not os.path.isdir(source_path):
        return False
    root = os.path.realpath(source_path)
    return os.path.isdir(os.path.join(root, top)) or os.path.isfile(
        os.path.join(root, f"{top}.py")
    )


def is_uploaded_step(entrypoint: str, source_path: str | None) -> bool:
    module_name, _, class_name = entrypoint.partition(":")
    if class_name in _CALLER_COMMAND_CLASSES:
        return True
    return _module_in_tree(module_name, source_path)


def model_gpu_refusal(entrypoint: str, gpu_hint: Any, *, gives_gpu: bool) -> str | None:
    """Why a script model that needs a GPU may not run on a lane, or None.

    One rule for every staged lane: a script model gets the GPUs its entry
    asks for (``resources.gpu_count``), or the run is refused. *gives_gpu*:
    the lane gives steps a GPU (``UMRS_STEP_GPU=1``; on the gated lane, the
    profile of the account). Each lane checks the count itself: a Slurm lane
    needs a partition with that many GPUs per job, and the local podman lane
    refuses more than one. Another uploaded step still runs without a GPU,
    as before (2026-12-18).
    """
    needs_gpu = str(gpu_hint).strip().lower() in _TRUE
    if not is_model_script(entrypoint) or not needs_gpu or gives_gpu:
        return None
    return (
        "the model needs a GPU (resources.gpu_count), and this lane gives steps "
        "no GPU; nothing was run"
    )


def is_model_script(entrypoint: str) -> bool:
    return entrypoint.partition(":")[2] == MODEL_SCRIPT_CLASS


def workflow_has_uploaded_code(
    steps: list[dict[str, Any]], source_path: str | None
) -> bool:
    return any(
        is_uploaded_step(str(s.get("entrypoint") or ""), source_path) for s in steps
    )


def _env_set(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def hpc_lane_available() -> bool:
    """Whether uploaded step code may go to this site's connected HPC.

    Only the hardened front-end lane qualifies (build spec 2026-09-26 §1): SSH
    submit, a workdir root, the site's explicit ``remote_enabled``, the
    login-node helper and a platform step image. A local ``sbatch`` alone
    does not: that lane has neither the staged data plane nor the posture.
    """
    _load_site_env()
    if os.environ.get("UMRS_SLURM_STEP_SUBMIT") != "remote":
        return False
    if os.environ.get("UMRS_STEP_REMOTE_ENABLED", "").strip().lower() not in _TRUE:
        return False
    return all(map(_env_set, _LANE_REQUIRED_ENV))


def gated_lane_available() -> bool:
    """Whether this site's gated path (ADR-112 B2) is open: SSH submit, the
    site's explicit ``remote_enabled``, a platform step image (the trusted
    image) and ``user_account`` in ``hpc_access.modes_allowed``. The helper,
    the workdir root, the venue script and the archive directory are not
    needed on that path (plan §5 B2.0 §10.5): the person's gate composes the
    job. Only a run that resolves to ``user_account`` may use it; a service
    run on such a site still needs :func:`hpc_lane_available`."""
    _load_site_env()
    if os.environ.get("UMRS_SLURM_STEP_SUBMIT") != "remote":
        return False
    if os.environ.get("UMRS_STEP_REMOTE_ENABLED", "").strip().lower() not in _TRUE:
        return False
    return _env_set("UMRS_STEP_IMAGE") and _site_allows_user_account()


def _site_allows_user_account() -> bool:
    from umrs.orchestrator.hpc_identity import USER_ACCOUNT
    from umrs.shared.hpc_user_work_access import current_site

    # current_site() is None (never raises) without a readable site file.
    hpc = getattr(getattr(current_site(), "scheduler", None), "hpc_access", None)
    return USER_ACCOUNT in list(getattr(hpc, "modes_allowed", None) or [])


def podman_lane_opted_in() -> bool:
    """Whether the site opts into the local staged podman lane (ADR-091 D-3):
    ``step_executor.uploaded_code_lane: podman``. Any other value is no
    opt-in (an unknown one is logged), so uploaded code stays refused."""
    _load_site_env()
    raw = os.environ.get(UPLOADED_CODE_LANE_ENV, "").strip().lower()
    if raw == UPLOADED_CODE_LANE_PODMAN:
        return True
    if raw:
        logger.warning(
            "unknown %s=%r: no local lane for uploaded code",
            UPLOADED_CODE_LANE_ENV,
            raw,
        )
    return False


def uploaded_code_lane(requested: str | None) -> str | None:
    """The executor for a workflow carrying uploaded code.

    When the site's HPC lane (or its gated path, ADR-112 B2) is available, a
    requested HPC lane stands and any other lane (``in_process``, the
    deployment's ``UMRS_STEP_EXECUTOR``, the ``inproc`` default) becomes
    ``slurm``. Otherwise a site that opted into the local staged podman lane
    (ADR-091 D-3) gets :data:`PODMAN_STAGED_LANE`, whatever lane the
    workflow asked for. Otherwise the transition switch
    decides: :data:`LEGACY_IN_PROCESS` (the caller runs the pre-ADR-074
    lanes) or None (the run is refused by name) — a requested HPC lane does
    not stand while the site keeps its lane closed.
    """
    if hpc_lane_available() or gated_lane_available():
        effective = (
            (requested or os.environ.get("UMRS_STEP_EXECUTOR") or "inproc")
            .strip()
            .lower()
        )
        return effective if effective in HPC_LANES else "slurm"
    if podman_lane_opted_in():
        return PODMAN_STAGED_LANE
    if uploaded_code_policy() == LEGACY_IN_PROCESS:
        return LEGACY_IN_PROCESS
    return None


def allowed_step_images() -> frozenset[str]:
    """The platform step image plus the site's ``allowed_images`` (D-7)."""
    _load_site_env()
    raw = os.environ.get("UMRS_STEP_ALLOWED_IMAGES", "").split(",")
    images = {image.strip() for image in raw}
    images.add(os.environ.get("UMRS_STEP_IMAGE", "").strip())
    images.discard("")
    return frozenset(images)


#: The step lanes whose executor renders a typed topology (ADR-139 D-3): the
#: nodes, GPUs per node, ranks and launcher of ``resources``. A lane outside
#: this set would run the step on one node with the site's default GPU
#: count, so the step is refused instead. The connected-HPC lane renders it
#: as one allocation (:mod:`~umrs.server.staged_rank_script`).
TOPOLOGY_LANES: frozenset[str] = frozenset({"slurm-remote"})


def _renders_topology(lane: str) -> bool:
    # ``slurm`` on a front-end site is the same executor as ``slurm-remote``.
    if lane == "slurm" and os.environ.get("UMRS_SLURM_STEP_SUBMIT") == "remote":
        lane = "slurm-remote"
    return lane in TOPOLOGY_LANES


def topology_lane_text(step: str, lane: str) -> str:
    """The refusal of a step with typed ``resources`` on *lane*."""
    return (
        f"Step '{step}': typed resources (node_count, gpus_per_node, ranks, "
        f"launcher) cannot run on the {lane or 'default'!r} step lane of this "
        "site; it would run on one node, so it is refused (ADR-139 D-8)"
    )


def topology_lane_refusal(step: str, lane: str) -> str:
    """Why a step with typed ``resources`` may not run on *lane*, or ""."""
    return "" if _renders_topology(lane) else topology_lane_text(step, lane)


def step_image_refusal(image: Any, lane: str) -> str | None:
    """Why a step's ``routing_hints.image`` may not run here, or None.

    ADR-074 D-7: a step names the platform step image or one on the site's
    admin-curated ``allowed_images``; on a lane that runs no image the hint
    is moot and passes.
    """
    if image is None or lane in IMAGELESS_LANES:
        return None
    if isinstance(image, str) and image in allowed_step_images():
        return None
    return (
        f"routing_hints.image {image!r} is not an allowed step image on this "
        "site — name the platform step image or one listed in "
        "step_executor.allowed_images (ADR-074 D-7)"
    )
