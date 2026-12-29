"""A step's typed topology on the connected-HPC step lane (ADR-139 D-3, D-5,
D-8): what the runner hands the executor, which partitions may run it, and
what one attempt asks the ledger for.

The executor renders one job per attempt whatever the topology says
(:mod:`~umrs.server.staged_rank_script`): the allocation's job id is the
attempt's only job id, so cancellation, the reaper and adoption act on every
rank at once. Nothing here submits anything.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from umrs.orchestrator import partition_choice as pc
from umrs.pipeline_sdk.topology import StepTopology, TopologyError

from .slurm_step_executor import RankPolicy
from .staged_rank_script import rank_policy_refusal
from .step_executor import EXECUTOR_TOPOLOGY_METADATA_KEY, StepExecutionError

_NOTHING = "; nothing was submitted"


def step_topology(metadata: dict[str, Any]) -> StepTopology | None:
    """The topology the runner resolved for this step, or None (the
    single-node spelling). A value that is not a topology is refused: the
    step never runs on one node instead."""
    raw = metadata.get(EXECUTOR_TOPOLOGY_METADATA_KEY)
    if raw is None:
        return None
    try:
        return StepTopology.from_step(raw)
    except TopologyError as exc:
        raise StepExecutionError(
            "setup", f"invalid step resources: {exc}{_NOTHING}"
        ) from exc


def _names(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value or ())


def rank_policy(profile: Any) -> RankPolicy:
    """The partition profile's leave for a step of several ranks
    (``step_max_nodes``, ``step_launchers``, ``step_parallelism``,
    ``step_rank_network``); no profile gives the default: one rank."""
    if profile is None:
        return RankPolicy()
    return RankPolicy(
        max_nodes=int(getattr(profile, "step_max_nodes", 1) or 1),
        launchers=_names(getattr(profile, "step_launchers", ())),
        parallelism=_names(getattr(profile, "step_parallelism", ())),
        network=str(getattr(profile, "step_rank_network", "") or "none"),
    )


def _gpu_refusal(name: str, profile: Any, topology: StepTopology) -> str:
    """Why *name* cannot give each node the topology's GPUs, or ""."""
    wanted = topology.gpus_per_node
    try:
        style = pc.gpu_request_style(profile)
    except ValueError as exc:
        return f"partition {name}: {exc}"
    fixed = pc.gres_gpu_count(getattr(profile, "gres", "")) if profile else 0
    if style == pc.GPU_REQUEST_GRES and fixed and wanted not in (0, fixed):
        return f"partition {name} gives {fixed} GPUs per node, not {wanted}"
    if wanted >= 2 and pc.partition_gpus(profile) < wanted:
        return f"partition {name} does not give {wanted} GPUs per node"
    return ""


def partition_refusal(name: str, profile: Any, topology: StepTopology) -> str:
    """Why the partition *name* cannot run *topology*, or ""."""
    refusal = _gpu_refusal(name, profile, topology)
    if refusal or topology.world_size == 1:
        return refusal
    return rank_policy_refusal(name, rank_policy(profile), topology)


def eligible_partitions(
    topology: StepTopology,
    candidates: Sequence[str],
    profile_of: Callable[[str], Any],
) -> list[str]:
    """The candidates that can run *topology*, in configured order; none:
    refused with each partition's reason."""
    refusals = {
        name: partition_refusal(name, profile_of(name), topology) for name in candidates
    }
    eligible = [name for name in candidates if not refusals[name]]
    if not eligible:
        reasons = "; ".join(refusals[name] for name in candidates)
        raise StepExecutionError(
            "setup",
            f"no step-lane partition runs these resources: {reasons}{_NOTHING}",
        )
    return eligible


def ledger_request(topology: StepTopology) -> tuple[int, int]:
    """``(cpus, gpus)`` of the whole allocation, for the usage ledger."""
    return topology.world_size * topology.cpus_per_task, topology.total_gpus


def tag_bytes(topology: StepTopology | None) -> bytes:
    """What the topology adds to the attempt's inputs tag: a job that ran
    with other nodes, ranks or GPUs is not this attempt's job, so it is not
    adopted. Empty without a topology (earlier tags stay as they were)."""
    if topology is None:
        return b""
    return b"\0topology:" + json.dumps(topology.to_dict(), sort_keys=True).encode()


def refuse_gated(topology: StepTopology | None) -> None:
    """The person's gate composes the job from the signed intent and its
    own site profile; the intent carries no topology yet, so the gate would
    start one node."""
    if topology is not None:
        raise StepExecutionError(
            "setup",
            "typed resources (node_count, gpus_per_node, ranks, launcher) are "
            "not carried through the person's gate yet; nothing was sent",
        )
