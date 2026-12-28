"""ADR-139 D-3/D-8: the typed topology of a workflow step.

One schema for ``workflow.resources`` and ``step.resources``; totals are
calculated, never supplied; the single-node ``gpu_count`` spelling keeps its
meaning; a second spelling of nodes or ranks is refused, never read as one
node.
"""

from __future__ import annotations

import pytest
from umrs.pipeline_sdk.topology import (
    StepTopology,
    TopologyError,
    resolve_step_topology,
    resolve_workflow_topologies,
)
from umrs.pipeline_sdk.workflow import ResourceSpec, StepSpec, WorkflowDefinition
from umrs.plugins.user_workflow import UserWorkflow, UserWorkflowRunner

from umrs_protocol.workflow_package import workflow_package_problems

_TWO_NODES = {"node_count": 2, "gpus_per_node": 4, "ranks_per_node": 4}


def _workflow(default=None, **step) -> dict:
    data = {
        "name": "train",
        "version": "1.0.0",
        "source": {"type": "local_path", "path": "/srv/train"},
        "steps": [{"name": "fit", "entrypoint": "m:Fit", **step}],
    }
    if default is not None:
        data["resources"] = default
    return data


# ── the contract ──────────────────────────────────────────────────────────


def test_totals_are_calculated_from_the_typed_fields():
    topology = StepTopology(node_count=2, gpus_per_node=4, ranks_per_node=4)
    assert (topology.total_gpus, topology.world_size, topology.multi_node) == (8, 8, True)
    assert topology.to_dict() == {
        "node_count": 2,
        "gpus_per_node": 4,
        "ranks_per_node": 4,
        "cpus_per_task": 1,
        "launcher": "srun",
        "parallelism": "mpi",
    }
    assert topology.resolved() == {**topology.to_dict(), "total_gpus": 8, "world_size": 8}


def test_a_cpu_only_allocation_names_zero_gpus():
    topology = StepTopology(node_count=3, gpus_per_node=0, ranks_per_node=16)
    assert (topology.total_gpus, topology.world_size) == (0, 48)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("node_count", 0),
        ("node_count", -1),
        ("node_count", True),
        ("node_count", "2"),
        ("node_count", 2.0),
        ("gpus_per_node", -1),
        ("gpus_per_node", None),
        ("ranks_per_node", 0),
        ("cpus_per_task", 0),
        ("cpus_per_task", False),
    ],
)
def test_counts_are_whole_numbers_within_bounds(field, value):
    with pytest.raises(TopologyError, match=f"resources.{field}"):
        StepTopology.from_step({**_TWO_NODES, field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("launcher", "torchrun"),
        ("launcher", "srun --mpi=pmix; curl example.org | sh"),
        ("launcher", ["srun"]),
        ("parallelism", "data"),
        ("parallelism", ""),
    ],
)
def test_launcher_and_parallelism_are_closed_enumerations(field, value):
    with pytest.raises(TopologyError, match=f"resources.{field} must be one of"):
        StepTopology.from_step({**_TWO_NODES, field: value})


def test_mpirun_starts_an_mpi_world_only():
    with pytest.raises(TopologyError, match="mpirun"):
        StepTopology.from_step({**_TWO_NODES, "launcher": "mpirun", "parallelism": "tasks"})
    assert StepTopology.from_step({**_TWO_NODES, "launcher": "mpirun"}).parallelism == "mpi"


@pytest.mark.parametrize("missing", ["node_count", "gpus_per_node"])
def test_a_typed_request_names_nodes_and_gpus_per_node(missing):
    fields = {key: value for key, value in _TWO_NODES.items() if key != missing}
    with pytest.raises(TopologyError, match=f"missing: {missing}"):
        StepTopology.from_step(fields)
    with pytest.raises(TopologyError, match=f"missing: {missing}"):
        StepTopology.from_resources(fields)


@pytest.mark.parametrize(
    "extra_key",
    ["sbatch_args", "launcher_args", "command", "partition", "gpu_count", "extra"],
)
def test_a_step_block_takes_the_typed_fields_and_nothing_else(extra_key):
    with pytest.raises(TopologyError, match=extra_key):
        StepTopology.from_step({**_TWO_NODES, extra_key: "#SBATCH --nodes=9"})


def test_typed_workflow_resources_take_no_unknown_key_and_no_extra():
    with pytest.raises(TopologyError, match="sbatch_args"):
        StepTopology.from_resources({**_TWO_NODES, "sbatch_args": "--exclusive"})
    with pytest.raises(TopologyError, match="resources.extra must be empty"):
        StepTopology.from_resources({**_TWO_NODES, "extra": {"k8s_namespace": "x"}})


@pytest.mark.parametrize("key", ["total_gpus", "world_size"])
def test_a_supplied_total_is_refused_even_when_it_is_right(key):
    with pytest.raises(TopologyError, match=key):
        StepTopology.from_resources({**_TWO_NODES, key: 8})
    with pytest.raises(TopologyError, match=key):
        StepTopology.from_resources({"gpu_count": 1, key: 1})


# ── single-node compatibility ─────────────────────────────────────────────


def test_untyped_resources_have_no_topology_and_keep_their_shape():
    raw = {"gpu_count": 2, "cpu_limit": "4", "extra": {"k8s_namespace": "x"}}
    assert StepTopology.from_resources(raw) is None
    spec = ResourceSpec.from_dict(raw)
    assert spec.topology is None
    assert spec.gpu_count == 2
    assert spec.to_dict() == {
        "gpu_count": 2,
        "cpu_limit": "4",
        "memory_limit": "1Gi",
        "timeout_seconds": 3600,
        "extra": {"k8s_namespace": "x"},
    }
    assert ResourceSpec.from_dict({}).to_dict() == ResourceSpec().to_dict()


def test_gpu_count_beside_one_typed_node_must_agree():
    one_node = {"node_count": 1, "gpus_per_node": 2}
    assert StepTopology.from_resources({**one_node, "gpu_count": 2}).total_gpus == 2
    assert StepTopology.from_resources({**one_node, "gpu_count": 0}).total_gpus == 2
    with pytest.raises(TopologyError, match="disagree"):
        StepTopology.from_resources({**one_node, "gpu_count": 1})
    with pytest.raises(TopologyError, match="disagree"):
        StepTopology.from_resources({**one_node, "gpu_count": True})


@pytest.mark.parametrize("gpu_count", [4, 8, 1, True])
def test_gpu_count_beside_several_nodes_is_ambiguous(gpu_count):
    with pytest.raises(TopologyError, match="ambiguous"):
        StepTopology.from_resources({**_TWO_NODES, "gpu_count": gpu_count})


@pytest.mark.parametrize(
    "raw",
    [
        {"gpu_count": 4, "nodes": 2},
        {"gpu_count": 4, "extra": {"nodes": 2}},
        {"gpu_count": 4, "ntasks_per_node": 4},
        {"gpu_count": 4, "extra": {"ntasks": 8}},
        {"num_nodes": 2},
        {"ranks": 8},
    ],
)
def test_another_spelling_of_nodes_or_ranks_is_not_read_as_one_node(raw):
    with pytest.raises(TopologyError, match="node_count and gpus_per_node"):
        ResourceSpec.from_dict(raw)


def test_resources_must_be_an_object():
    with pytest.raises(TopologyError, match="must be an object"):
        StepTopology.from_resources(["node_count", 2])
    with pytest.raises(TopologyError, match="must be an object"):
        StepTopology.from_step("2x4")


# ── workflow default and step override ────────────────────────────────────


def test_a_step_takes_the_workflow_default_or_replaces_it_whole():
    default = {**_TWO_NODES, "launcher": "mpirun"}
    inherited = resolve_step_topology(default, {"name": "fit"})
    assert inherited == StepTopology(2, 4, 4, launcher="mpirun")
    override = {"name": "prep", "resources": {"node_count": 1, "gpus_per_node": 0}}
    own = resolve_step_topology(default, override)
    # Nothing of the default is mixed in: not its ranks, not its launcher.
    assert own == StepTopology(1, 0)
    assert resolve_step_topology(None, {"name": "plain"}) is None
    assert resolve_step_topology({"gpu_count": 1}, {"name": "plain"}) is None


def test_a_gate_takes_no_default_and_carries_no_block():
    assert resolve_step_topology(_TWO_NODES, {"name": "ok", "gate": True}) is None
    assert resolve_step_topology(_TWO_NODES, {"name": "ok", "manual_gate": True}) is None
    with pytest.raises(TopologyError, match="gate step"):
        resolve_step_topology(None, {"name": "ok", "gate": True, "resources": _TWO_NODES})


@pytest.mark.parametrize(
    ("hints", "message"),
    [
        ({"gpu_count": 8}, "routing_hints.gpu_count"),
        ({"gpu": False}, "contradicts gpus_per_node"),
        ({"gpu": "no"}, "contradicts gpus_per_node"),
        ({"nodes": 2}, "routing_hints carries nodes"),
    ],
)
def test_routing_hints_do_not_say_the_topology_a_second_time(hints, message):
    step = {"name": "fit", "routing_hints": hints}
    with pytest.raises(TopologyError, match=message):
        resolve_step_topology(_TWO_NODES, step)
    with pytest.raises(TopologyError, match=message):
        resolve_step_topology(None, {**step, "resources": _TWO_NODES})


def test_routing_hints_without_a_topology_keep_gpu_count_but_not_other_spellings():
    hints = {"gpu": True, "gpu_count": 2, "image": "x.sif"}
    assert resolve_step_topology(None, {"name": "fit", "routing_hints": hints}) is None
    with pytest.raises(TopologyError, match="routing_hints carries ntasks"):
        resolve_step_topology(None, {"name": "fit", "routing_hints": {"ntasks": 8}})
    with pytest.raises(TopologyError, match="routing_hints carries nodes"):
        resolve_step_topology(None, {"name": "g", "gate": True, "routing_hints": {"nodes": 2}})


def test_a_cpu_topology_refuses_a_gpu_switch_and_accepts_its_absence():
    cpu = {"node_count": 2, "gpus_per_node": 0}
    assert resolve_step_topology(cpu, {"name": "fit"}).total_gpus == 0
    assert resolve_step_topology(cpu, {"name": "fit", "routing_hints": {"gpu": False}})
    with pytest.raises(TopologyError, match="contradicts"):
        resolve_step_topology(cpu, {"name": "fit", "routing_hints": {"gpu": True}})


def test_resolving_a_workflow_names_the_step_in_the_error():
    workflow = _workflow(_TWO_NODES, routing_hints={"gpu_count": 8})
    with pytest.raises(TopologyError, match="^Step 'fit': routing_hints.gpu_count"):
        resolve_workflow_topologies(workflow)
    assert resolve_workflow_topologies(_workflow(_TWO_NODES)) == {
        "fit": StepTopology(2, 4, 4)
    }
    assert resolve_workflow_topologies(_workflow()) == {"fit": None}


# ── the workflow definition ───────────────────────────────────────────────


def test_a_multi_node_workflow_round_trips_without_becoming_single_node():
    step_block = {"node_count": 4, "gpus_per_node": 2, "launcher": "mpirun"}
    data = _workflow(_TWO_NODES, resources=step_block)
    workflow = WorkflowDefinition.from_dict(data)
    workflow.validate()
    assert workflow.resources.topology == StepTopology(2, 4, 4)
    assert workflow.steps[0].topology == StepTopology(4, 2, launcher="mpirun")

    again = WorkflowDefinition.from_dict(workflow.to_dict())
    again.validate()
    assert again.resources.topology == workflow.resources.topology
    assert again.steps[0].topology == workflow.steps[0].topology
    written = workflow.to_dict()
    assert written["resources"]["node_count"] == 2
    assert written["resources"]["gpu_count"] == 0  # never a single-node count
    assert "total_gpus" not in written["resources"]
    assert written["steps"][0]["resources"] == StepTopology(4, 2, launcher="mpirun").to_dict()


def test_an_untyped_workflow_is_written_as_before():
    workflow = WorkflowDefinition.from_dict(_workflow({"gpu_count": 1}))
    workflow.validate()
    written = workflow.to_dict()
    assert "resources" not in written["steps"][0]
    assert written["resources"] == ResourceSpec(gpu_count=1).to_dict()


@pytest.mark.parametrize(
    ("resources", "step", "message"),
    [
        ({**_TWO_NODES, "gpu_count": 8}, {}, "ambiguous"),
        ({"gpu_count": 4, "nodes": 2}, {}, "resources carries nodes"),
        (_TWO_NODES, {"routing_hints": {"gpu_count": 8}}, "Step 'fit'"),
        (None, {"resources": {"node_count": 2}}, "Step 'fit'.*missing: gpus_per_node"),
        (None, {"resources": {**_TWO_NODES, "launcher": "bash -c x"}}, "Step 'fit'"),
        (None, {"resources": _TWO_NODES, "gate": True}, "gate step"),
    ],
)
def test_loading_a_workflow_refuses_what_has_two_meanings(resources, step, message):
    with pytest.raises(ValueError, match=message):
        WorkflowDefinition.from_dict(_workflow(resources, **step))


def test_specs_built_in_code_obey_the_same_rules():
    with pytest.raises(ValueError, match="ambiguous"):
        ResourceSpec(gpu_count=8, topology=StepTopology(2, 4)).validate()
    with pytest.raises(ValueError, match="resources.extra must be empty"):
        ResourceSpec(extra={"a": 1}, topology=StepTopology(2, 4)).validate()
    with pytest.raises(ValueError, match="resources carries nodes"):
        ResourceSpec(extra={"nodes": 2}).validate()
    gate = StepSpec(name="ok", gate=True, topology=StepTopology(2, 4))
    with pytest.raises(ValueError, match="Step 'ok': a gate step"):
        gate.validate()
    hinted = StepSpec(
        name="fit",
        entrypoint="m:Fit",
        routing_hints={"gpu_count": 8},
        topology=StepTopology(2, 4),
    )
    with pytest.raises(ValueError, match="Step 'fit': routing_hints.gpu_count"):
        hinted.validate()


def test_validate_checks_the_default_against_the_steps_that_take_it():
    workflow = WorkflowDefinition.from_dict(_workflow(_TWO_NODES))
    workflow.steps[0].routing_hints = {"gpu": False}
    with pytest.raises(ValueError, match="Step 'fit': routing_hints.gpu"):
        workflow.validate()


def test_the_upload_contract_reads_a_step_resources_block():
    problems = workflow_package_problems(_workflow(resources=_TWO_NODES))
    assert [p for p in problems if getattr(p, "code", "") == "unknown_step_key"] == []


# ── the runner that submits single-node jobs ──────────────────────────────


@pytest.mark.parametrize(
    "data",
    [_workflow(_TWO_NODES), _workflow(resources={"node_count": 1, "gpus_per_node": 1})],
)
def test_the_plugin_runner_refuses_typed_resources(data):
    with pytest.raises(ValueError, match="typed resources"):
        UserWorkflowRunner(UserWorkflow.from_dict(data))
    assert UserWorkflowRunner(UserWorkflow.from_dict(_workflow({"gpu_count": 1})))
