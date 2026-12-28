"""Typed resource topology of one workflow step (ADR-139 D-3, D-8).

One schema for the workflow default (``workflow.resources``) and the per-step
override (``step.resources``): six closed fields, whole numbers and two
enumerations. Nothing here is scheduler or launcher text, so a request cannot
carry an ``#SBATCH`` line or a shell fragment; the site profile spells the
directives.

``total_gpus`` and ``world_size`` are calculated here and are refused as
input. A document without a typed field has no topology (``None``): the
single-node ``gpu_count`` spelling keeps its meaning. A document that names
nodes or ranks in another spelling is refused; it is never read as one node.

Pure standard library, no protocol import: the step image loads this
package on a compute node (``docker/Containerfile.step``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The typed fields, in document order.
TOPOLOGY_KEYS = (
    "node_count",
    "gpus_per_node",
    "ranks_per_node",
    "cpus_per_task",
    "launcher",
    "parallelism",
)
#: A typed request names both: neither has a default.
REQUIRED_KEYS = ("node_count", "gpus_per_node")
#: ``srun``: Slurm starts the ranks. ``mpirun``: the image's MPI starts them
#: inside the allocation. The site profile decides whether it offers each.
LAUNCHERS = ("srun", "mpirun")
#: ``mpi``: one MPI world of ``world_size`` ranks. ``tasks``: ``world_size``
#: Slurm tasks of one allocation that find each other by themselves.
PARALLELISM = ("mpi", "tasks")
#: Calculated by UMRS; a document that supplies one is refused.
DERIVED_KEYS = ("total_gpus", "world_size")
#: Other spellings of nodes and ranks. The platform never read them, so a
#: document that carries one would run on one node without saying so.
AMBIGUOUS_KEYS = frozenset(
    {"nodes", "num_nodes", "ntasks", "ntasks_per_node", "ranks", *DERIVED_KEYS}
)
#: The untyped keys of ``workflow.resources`` (``ResourceSpec``).
LEGACY_RESOURCE_KEYS = frozenset(
    {
        "gpu_count",
        "cpu_limit",
        "memory_limit",
        "timeout_seconds",
        "extra",
        "slurm_partition",
        "slurm_reservation",
    }
)
_TRUE_HINTS = ("1", "true", "yes")


class TopologyError(ValueError):
    """A resource document that is malformed or has two meanings."""


def _whole(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TopologyError(
            f"resources.{name} must be a whole number >= {minimum}, got {value!r}"
        )
    return value


def _one_of(value: Any, name: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise TopologyError(
            f"resources.{name} must be one of {list(allowed)}, got {value!r}"
        )
    return value


@dataclass(frozen=True)
class StepTopology:
    """Nodes, GPUs and ranks of one step attempt: one allocation."""

    node_count: int
    gpus_per_node: int
    ranks_per_node: int = 1
    cpus_per_task: int = 1
    launcher: str = "srun"
    parallelism: str = "mpi"

    def __post_init__(self) -> None:
        _whole(self.node_count, "node_count", 1)
        _whole(self.gpus_per_node, "gpus_per_node", 0)
        _whole(self.ranks_per_node, "ranks_per_node", 1)
        _whole(self.cpus_per_task, "cpus_per_task", 1)
        _one_of(self.launcher, "launcher", LAUNCHERS)
        _one_of(self.parallelism, "parallelism", PARALLELISM)
        if self.launcher == "mpirun" and self.parallelism != "mpi":
            raise TopologyError(
                "resources.launcher 'mpirun' starts an MPI world: "
                "parallelism must be 'mpi'"
            )

    @property
    def total_gpus(self) -> int:
        return self.node_count * self.gpus_per_node

    @property
    def world_size(self) -> int:
        return self.node_count * self.ranks_per_node

    @property
    def multi_node(self) -> bool:
        return self.node_count > 1

    def to_dict(self) -> dict[str, Any]:
        """The document form: the six fields, no calculated value."""
        return {key: getattr(self, key) for key in TOPOLOGY_KEYS}

    def resolved(self) -> dict[str, Any]:
        """The six fields and the totals UMRS calculated, for a quote, a
        plan or a receipt. Not accepted back as a document."""
        return {
            **self.to_dict(),
            "total_gpus": self.total_gpus,
            "world_size": self.world_size,
        }

    @classmethod
    def from_resources(cls, data: Any) -> StepTopology | None:
        """The topology of a ``workflow.resources`` object; None when it
        names no typed field (the single-node ``gpu_count`` spelling)."""
        fields = _checked_mapping(data)
        if not _is_typed(fields):
            return None
        _refuse_unknown(fields, LEGACY_RESOURCE_KEYS.union(TOPOLOGY_KEYS))
        if fields.get("extra"):
            raise TopologyError(
                "resources.extra must be empty beside typed topology fields"
            )
        topology = _build(cls, fields)
        _check_gpu_count(fields.get("gpu_count"), topology)
        return topology

    @classmethod
    def from_step(cls, data: Any) -> StepTopology:
        """The topology of a ``step.resources`` object: the typed fields
        and nothing else."""
        fields = _checked_mapping(data)
        _refuse_unknown(fields, frozenset(TOPOLOGY_KEYS))
        return _build(cls, fields)


def _checked_mapping(data: Any) -> Mapping[str, Any]:
    """*data* as an object with no second spelling of nodes or ranks, at the
    top level or under ``extra``."""
    if not isinstance(data, Mapping):
        raise TopologyError(f"resources must be an object, got {type(data).__name__}")
    extra = data.get("extra")
    nested = extra if isinstance(extra, Mapping) else {}
    found = sorted(AMBIGUOUS_KEYS.intersection(data) | AMBIGUOUS_KEYS.intersection(nested))
    if found:
        raise TopologyError(_ambiguous("resources", found))
    return data


def _ambiguous(where: str, found: list[str]) -> str:
    return (
        f"{where} carries {', '.join(found)}: not read by the platform, and "
        "calculated totals are not accepted; name node_count and gpus_per_node "
        "(with ranks_per_node) instead"
    )


def _is_typed(fields: Mapping[str, Any]) -> bool:
    return any(key in fields for key in TOPOLOGY_KEYS)


def _refuse_unknown(fields: Mapping[str, Any], known: frozenset[str]) -> None:
    unknown = sorted(str(key) for key in fields if key not in known)
    if unknown:
        raise TopologyError(
            f"resources carries {', '.join(unknown)} beside typed topology "
            f"fields; a typed request takes only {', '.join(TOPOLOGY_KEYS)}"
        )


def _build(cls: type[StepTopology], fields: Mapping[str, Any]) -> StepTopology:
    missing = [key for key in REQUIRED_KEYS if key not in fields]
    if missing:
        raise TopologyError(
            f"a typed resource request names {' and '.join(REQUIRED_KEYS)}; "
            f"missing: {', '.join(missing)}"
        )
    return cls(**{key: fields[key] for key in TOPOLOGY_KEYS if key in fields})


def _check_gpu_count(gpu_count: Any, topology: StepTopology) -> None:
    """``gpu_count`` beside typed fields: absent, zero, or on one node the
    same number. On several nodes it has two readings and is refused."""
    if gpu_count in (None, 0) and not isinstance(gpu_count, bool):
        return
    if topology.multi_node:
        raise TopologyError(
            f"resources.gpu_count {gpu_count!r} is the single-node spelling: "
            "with node_count > 1 it is ambiguous; name gpus_per_node only"
        )
    if isinstance(gpu_count, bool) or gpu_count != topology.gpus_per_node:
        raise TopologyError(
            f"resources.gpu_count {gpu_count!r} and gpus_per_node "
            f"{topology.gpus_per_node} disagree"
        )


def _truthy(hint: Any) -> bool:
    return hint is True or str(hint).strip().lower() in _TRUE_HINTS


def check_routing_hints(hints: Any, topology: StepTopology | None) -> None:
    """A step's ``routing_hints`` must not say nodes, ranks or GPUs a second
    time: no other spelling at all, and beside a topology no ``gpu_count``
    and no ``gpu`` switch that contradicts ``gpus_per_node``."""
    if not isinstance(hints, Mapping):
        return
    found = sorted(AMBIGUOUS_KEYS.intersection(hints))
    if found:
        raise TopologyError(_ambiguous("routing_hints", found))
    if topology is None:
        return
    if "gpu_count" in hints:
        raise TopologyError(
            "routing_hints.gpu_count is the single-node spelling: beside typed "
            "resources it is ambiguous; name gpus_per_node only"
        )
    if "gpu" in hints and _truthy(hints["gpu"]) != (topology.total_gpus > 0):
        raise TopologyError(
            f"routing_hints.gpu {hints['gpu']!r} contradicts gpus_per_node "
            f"{topology.gpus_per_node}"
        )


def resolve_step_topology(
    workflow_resources: Any, step: Mapping[str, Any]
) -> StepTopology | None:
    """The topology one step runs with: its own ``resources``, else the
    workflow default, else None (the untyped single-node request). The
    override replaces the default whole; fields are never mixed across the
    two levels. A gate runs nothing: it takes no default and may not carry
    its own."""
    own = step.get("resources")
    if step.get("gate") or step.get("manual_gate"):
        if own is not None:
            raise TopologyError("a gate step carries no resources block")
        check_routing_hints(step.get("routing_hints"), None)
        return None
    if own is not None:
        topology: StepTopology | None = StepTopology.from_step(own)
    else:
        topology = StepTopology.from_resources(
            {} if workflow_resources is None else workflow_resources
        )
    check_routing_hints(step.get("routing_hints"), topology)
    return topology


def step_label(step: Mapping[str, Any]) -> str:
    return f"Step '{step.get('name') or ''}'"


def resolve_workflow_topologies(
    workflow: Mapping[str, Any],
) -> dict[str, StepTopology | None]:
    """Every step's resolved topology by step name, in document order; an
    error names the step."""
    resolved: dict[str, StepTopology | None] = {}
    for step in workflow.get("steps") or []:
        if not isinstance(step, Mapping):
            continue
        try:
            topology = resolve_step_topology(workflow.get("resources"), step)
        except TopologyError as exc:
            raise TopologyError(f"{step_label(step)}: {exc}") from exc
        resolved[str(step.get("name") or "")] = topology
    return resolved
