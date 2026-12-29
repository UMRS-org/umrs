"""A step's typed topology on the connected-HPC step lane (ADR-139 D-3, D-5,
D-8).

Through the fake cluster of ``step_lane_harness`` (the real helper, fake
Slurm CLIs; ``sbatch`` records the directives of the script it was given):
one attempt is one job with the nodes and ranks of the topology, a partition
runs it only as far as its profile says, a rank that fails fails the step
whatever rank 0 replied, a cancel ends the one allocation, a retry is a new
attempt with its own job, and an earlier job is adopted only when it ran the
same topology. Nothing here reaches a real cluster.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from step_lane_harness import HELPER, FakeS3, make_cluster, write_step_tree
from umrs.orchestrator import partition_choice as pc
from umrs.orchestrator.site_config import PartitionProfile, load_site_config
from umrs.pipeline_sdk.step import StepContext, StepResult
from umrs.pipeline_sdk.topology import StepTopology
from umrs.server import step_topology_lane as lane
from umrs.server.remote_slurm_step_executor import (
    _INTERNAL_METADATA_KEYS,
    STEP_TIMEOUT_METADATA_KEY,
    safe_segment,
)
from umrs.server.slurm_step_executor import RankPolicy
from umrs.server.step_executor import (
    EXECUTOR_GPU_METADATA_KEY,
    EXECUTOR_SOURCE_DIR_METADATA_KEY,
    EXECUTOR_TOPOLOGY_METADATA_KEY,
    StepExecutionError,
)
from umrs.server.step_reply import reply_to_json
from umrs.server.step_staging import (
    STAGE_REQUEST_METADATA_KEY,
    build_stage_plan,
    inputs_tag,
    register_bucket_registry,
)

OWNER = "alice"
IN_BUCKET = "alice.proj.data"
OUT_BUCKET = "alice.proj.data-output"
RUN = "wf-0123456789ab"
JOB_NAME = f"umrs-step-{safe_segment(RUN, 'run')}-s1"
PREFIX = f"{safe_segment(RUN, 'run')}-s1-"

#: Two nodes, two ranks a node, one GPU a node.
WIDE = {
    "node_count": 2,
    "gpus_per_node": 1,
    "ranks_per_node": 2,
    "cpus_per_task": 2,
    "launcher": "srun",
    "parallelism": "tasks",
}
#: One rank with its own CPU count.
NARROW = {**WIDE, "node_count": 1, "ranks_per_node": 1, "cpus_per_task": 4}

SINGLE = PartitionProfile(gpus=1)
MULTI = PartitionProfile(
    gpus=1,
    step_max_nodes=4,
    step_launchers=["srun"],
    step_parallelism=["tasks"],
    step_rank_network="host",
)
PROFILES = {"single": SINGLE, "multi": MULTI}


@pytest.fixture(autouse=True)
def _lane_state(monkeypatch):
    register_bucket_registry(None)
    pc.recent_picks.clear()
    monkeypatch.setenv("UMRS_STEP_GPU", "1")
    yield
    register_bucket_registry(None)
    pc.recent_picks.clear()


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return make_cluster(tmp_path, monkeypatch)


@pytest.fixture
def tree(tmp_path) -> Path:
    return write_step_tree(tmp_path / "bundle")


def _ctx(tree, topology=WIDE, s3=None, **metadata) -> StepContext:
    meta = {
        EXECUTOR_SOURCE_DIR_METADATA_KEY: str(tree),
        STAGE_REQUEST_METADATA_KEY: {"owner": OWNER, "step": "s1"},
        STEP_TIMEOUT_METADATA_KEY: 60,
        **metadata,
    }
    if topology is not None:
        meta[EXECUTOR_TOPOLOGY_METADATA_KEY] = dict(topology)
        meta[EXECUTOR_GPU_METADATA_KEY] = topology["gpus_per_node"] > 0
    return StepContext(
        s3=s3 if s3 is not None else FakeS3(),
        input_bucket=IN_BUCKET,
        input_keys=[],
        output_bucket=OUT_BUCKET,
        metadata=meta,
        run_id=RUN,
    )


def _executor(cluster, partition="multi", **overrides):
    return cluster.executor(partition=partition, partition_profiles=PROFILES, **overrides)


def _run(cluster, tree, topology=WIDE, ex=None, partition="multi", **metadata):
    ex = ex or _executor(cluster, partition)
    ctx = _ctx(tree, topology, **metadata)
    return ex.execute(entrypoint="steps.lane:Upper", config={}, ctx=ctx)


def _directive(job: dict, name: str) -> str:
    head = f"#SBATCH --{name}="
    found = [line[len(head) :] for line in job["directives"] if line.startswith(head)]
    return found[0] if found else ""


def _asked(job: dict) -> dict[str, str]:
    """What the job asks Slurm for: nodes, ranks, CPUs and GPUs."""
    names = ("nodes", "ntasks-per-node", "cpus-per-task", "gres")
    asked = {name: _directive(job, name) for name in names}
    return {name: value for name, value in asked.items() if value}


# ── one attempt is one allocation ───────────────────────────────────────────


def test_a_multi_node_step_is_one_job_with_its_nodes_and_ranks(cluster, tree):
    result = _run(cluster, tree)

    [job] = cluster.jobs().values()
    assert len(cluster.calls("sbatch")) == 1  # never a job per rank
    # Slurm counts a gres per node.
    assert _asked(job) == {
        "nodes": "2",
        "ntasks-per-node": "2",
        "cpus-per-task": "2",
        "gres": "gpu:1",
    }
    # One launcher line starts every rank inside the allocation.
    [srun] = job["srun"]
    assert "--nodes=2 --ntasks=4 --ntasks-per-node=2" in srun
    assert "--kill-on-bad-exit=1" in srun
    assert result.extra["slurm_job"]["job_id"] in cluster.jobs()
    assert cluster.workdirs() == []


def test_a_single_rank_step_keeps_the_single_pod_job_with_its_own_counts(cluster, tree):
    _run(cluster, tree, NARROW, partition="single")

    [job] = cluster.jobs().values()
    assert _directive(job, "cpus-per-task") == "4"
    assert _directive(job, "nodes") == "" and job["srun"] == []


def test_an_untyped_step_is_rendered_as_before(cluster, tree):
    _run(cluster, tree, None, partition="single")

    [job] = cluster.jobs().values()
    assert _directive(job, "nodes") == "" and job["srun"] == []


def test_the_ledger_is_asked_for_the_whole_allocation(cluster, tree):
    ex = _executor(cluster)

    assert ex._ledger_request(_ctx(tree)) == (8, 2)  # 4 ranks x 2 CPUs, 2 x 1 GPU
    assert ex._ledger_request(_ctx(tree, None)) == (int(ex.cpus or 1), 0)


def test_the_topology_never_reaches_the_step_payload(cluster, tree):
    ex = _executor(cluster)

    blob = ex._payload("steps.lane:Upper", {}, _ctx(tree))

    assert EXECUTOR_TOPOLOGY_METADATA_KEY in _INTERNAL_METADATA_KEYS
    assert EXECUTOR_TOPOLOGY_METADATA_KEY not in pickle.loads(blob)["ctx"]["metadata"]


# ── the partition profile's leave (D-8) ─────────────────────────────────────


def test_a_multi_node_step_goes_only_where_the_profile_gives_its_nodes(cluster, tree):
    _run(cluster, tree, partition="single,multi")

    [job] = cluster.jobs().values()
    assert job["partition"] == "multi"
    assert "test-only" not in cluster.helper_verbs()  # one eligible: no probe


def test_no_partition_giving_the_topology_is_refused_before_any_ssh(cluster, tree):
    with pytest.raises(StepExecutionError) as info:
        _run(cluster, tree, partition="single,ghost")

    message = info.value.message
    assert "no step-lane partition runs these resources" in message
    assert "partition single gives a step at most 1 node(s)" in message
    assert "partition ghost gives a step at most 1 node(s)" in message
    assert message.endswith("nothing was submitted")
    assert cluster.commands == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"node_count": 8}, "gives a step at most 4 node(s)"),
        (
            {"launcher": "mpirun", "parallelism": "mpi"},
            "resources.launcher 'mpirun' is not offered",
        ),
        ({"parallelism": "mpi"}, "resources.parallelism 'mpi' is not offered"),
        ({"gpus_per_node": 2}, "does not give 2 GPUs per node"),
    ],
)
def test_a_request_beyond_the_profile_is_refused_by_name_never_cut(cluster, tree, change, reason):
    with pytest.raises(StepExecutionError, match="nothing was submitted") as info:
        _run(cluster, tree, {**WIDE, **change})

    assert reason in info.value.message
    assert cluster.commands == []


def test_ranks_without_a_rank_network_are_refused():
    profile = PartitionProfile(
        step_max_nodes=2, step_launchers=["srun"], step_parallelism=["tasks"]
    )

    refusal = lane.partition_refusal("p", profile, StepTopology.from_step(WIDE))

    assert "no allocation-local network" in refusal


def test_a_fixed_gres_count_must_be_the_topologys_gpus_per_node():
    profile = PartitionProfile(gpus=2, gpu_request="gres", gres="gpu:PRO6000-96GB:2")

    refusal = lane.partition_refusal("p", profile, StepTopology.from_step(NARROW))

    assert refusal == "partition p gives 2 GPUs per node, not 1"


def test_a_site_that_gives_steps_no_gpu_refuses_a_gpu_topology(cluster, tree, monkeypatch):
    monkeypatch.setenv("UMRS_STEP_GPU", "0")

    with pytest.raises(StepExecutionError, match="lane's GPU decision") as info:
        _run(cluster, tree)

    assert info.value.message.endswith("nothing was submitted")
    assert cluster.calls("sbatch") == []


@pytest.mark.parametrize("raw", ["2x4", {"node_count": 2}, {**WIDE, "nodes": 2}])
def test_a_value_that_is_no_topology_is_refused_never_run_on_one_node(cluster, tree, raw):
    ctx = _ctx(tree, None, **{EXECUTOR_TOPOLOGY_METADATA_KEY: raw})

    with pytest.raises(StepExecutionError, match="invalid step resources"):
        _executor(cluster).execute(entrypoint="steps.lane:Upper", config={}, ctx=ctx)

    assert cluster.commands == []


def test_the_gate_carries_no_topology_yet_so_it_refuses_one():
    lane.refuse_gated(None)

    with pytest.raises(StepExecutionError, match="nothing was sent"):
        lane.refuse_gated(StepTopology.from_step(WIDE))


def test_a_profile_without_the_keys_gives_one_rank():
    assert lane.rank_policy(None) == RankPolicy()
    assert lane.rank_policy(SINGLE) == RankPolicy()
    assert lane.rank_policy(MULTI) == RankPolicy(
        max_nodes=4, launchers=("srun",), parallelism=("tasks",), network="host"
    )


def test_site_yaml_states_the_leave_and_the_schema_checks_it(tmp_path):
    import json

    import jsonschema
    from umrs.orchestrator import site_config

    path = tmp_path / "site.yaml"
    profile = {
        "step_max_nodes": 4,
        "step_launchers": ["srun"],
        "step_parallelism": ["tasks"],
        "step_rank_network": "host",
    }
    path.write_text(yaml.safe_dump({"partition_profiles": {"multi": profile}}))

    loaded = load_site_config(str(path)).partition_profiles["multi"]
    assert lane.rank_policy(loaded).max_nodes == 4

    schema_path = Path(site_config.__file__).with_name("site-config.schema.json")
    rule = json.loads(schema_path.read_text())["$defs"]["partition_profile"]
    jsonschema.validate(profile, rule)
    for bad in ({"step_rank_network": "bridge"}, {"step_max_nodes": 0}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, rule)


# ── failure, cancellation, cleanup ──────────────────────────────────────────


def test_a_failed_rank_fails_the_step_whatever_rank_0_replied(cluster, tree):
    # --kill-on-bad-exit ends the allocation FAILED; rank 0 had replied.
    reply = reply_to_json({"status": "ok", "result": StepResult(output_keys=["r"])})
    cluster.behave(
        run=False,
        states=["RUNNING", "FAILED"],
        files={"reply/output.json": reply.decode(), "log/slurm.err": "rank 3: boom\n"},
    )
    s3 = FakeS3()

    with pytest.raises(StepExecutionError, match="status FAILED.*rank 3: boom"):
        _run(cluster, tree, s3=s3)

    assert s3.objects == {}  # a partial result is not a result
    assert len(cluster.jobs()) == 1
    assert cluster.workdirs() == []


def test_a_cancel_ends_the_one_allocation_and_leaves_nothing(cluster, tree):
    cluster.behave(run=False, states=["RUNNING"])
    polls: list[int] = []
    ex = _executor(cluster)
    ex.bind_run(RUN, cancelled=lambda: polls.append(1) or len(polls) > 2)

    with pytest.raises(StepExecutionError, match="workflow run was cancelled"):
        _run(cluster, tree, ex=ex)

    [(job_id, job)] = cluster.jobs().items()
    # The allocation's job id is the only one: one scancel reaches every rank.
    assert [call[1:] for call in cluster.calls("scancel")] == [[job_id]]
    assert job["states"] == ["CANCELLED"]
    assert _directive(job, "nodes") == "2"
    assert cluster.workdirs() == []


# ── attempts and adoption ───────────────────────────────────────────────────


def test_a_retry_is_a_new_attempt_with_its_own_allocation(cluster, tree):
    cluster.behave(run=False, states=["RUNNING", "FAILED"])
    ex = _executor(cluster)

    for _attempt in (1, 2):
        with pytest.raises(StepExecutionError, match="status FAILED"):
            _run(cluster, tree, ex=ex)

    jobs = list(cluster.jobs().values())
    assert len(jobs) == len(cluster.calls("sbatch")) == 2
    names = [Path(job["workdir"]).name for job in jobs]
    assert names[0].startswith(f"{PREFIX}1-") and names[1].startswith(f"{PREFIX}2-")
    assert [_directive(job, "nodes") for job in jobs] == ["2", "2"]
    assert cluster.workdirs() == []


def _tag(cluster, tree, topology) -> str:
    ex, ctx = _executor(cluster), _ctx(tree, topology)
    payload = ex._payload("steps.lane:Upper", {}, ctx)
    plan = build_stage_plan(ctx, caps=ex.caps)
    tagged = payload + lane.tag_bytes(lane.step_topology(ctx.metadata))
    return inputs_tag(plan, tagged, str(tree), ex.caps, image=ex.image)


def _earlier_job(cluster, tag, job_id, states):
    """An earlier attempt's job on the inputs *tag* names, with a reply."""
    proc = subprocess.run(
        [sys.executable, "-I", str(HELPER), "mkwd", str(cluster.root), f"{PREFIX}1-{tag}-"],
        capture_output=True,
        check=True,
    )
    wd = Path(proc.stdout.decode().strip())
    (wd / "reply" / "output.json").write_bytes(
        reply_to_json({"status": "ok", "result": StepResult(output_keys=["r.txt"])})
    )
    (wd / "out" / OUT_BUCKET).mkdir()
    (wd / "out" / OUT_BUCKET / "r.txt").write_bytes(b"earlier")
    cluster.add_job(job_id, JOB_NAME, str(wd), list(states))


def test_a_live_allocation_of_the_same_topology_is_resumed_not_doubled(cluster, tree):
    _earlier_job(cluster, _tag(cluster, tree, WIDE), "907", ("RUNNING", "COMPLETED"))
    s3 = FakeS3()

    result = _run(cluster, tree, s3=s3)

    assert result.extra["slurm_job"]["job_id"] == "907"
    assert cluster.calls("sbatch") == []  # the allocation it already has
    assert cluster.calls("scancel") == []
    assert s3.objects == {(OUT_BUCKET, f"runs/{RUN}/s1/r.txt"): b"earlier"}


def test_an_allocation_of_another_topology_is_ended_before_the_one_submit(cluster, tree):
    assert _tag(cluster, tree, WIDE) != _tag(cluster, tree, NARROW)
    assert _tag(cluster, tree, WIDE) != _tag(cluster, tree, None)
    _earlier_job(cluster, _tag(cluster, tree, NARROW), "906", ("RUNNING",))
    ex = _executor(cluster)

    result = _run(cluster, tree, ex=ex)

    # Never two live allocations of one step: the other one is cancelled.
    assert [call[1:] for call in cluster.calls("scancel")] == [["906"]]
    assert len(cluster.calls("sbatch")) == 1
    assert result.extra["slurm_job"]["job_id"] != "906"
    for thread in list(ex._settlers):
        thread.join(timeout=30)
    assert cluster.jobs()["906"]["states"] == ["CANCELLED"]


# ── the runner, end to end ──────────────────────────────────────────────────


def test_a_typed_workflow_runs_through_the_runner_as_one_job_a_step(cluster, tree):
    """The workflow default reaches the step that names no block, a step's
    own block replaces it, and each step is one job."""
    from umrs.server import workflow_runner as wr
    from umrs.server.workflow_execution_registry import ExecutionRecord

    workflow = {
        "execution_mode": "slurm",
        "resources": dict(WIDE),
        "steps": [
            {"name": "fit", "entrypoint": "steps.lane:Upper", "config": {"out": "a.txt"}},
            {
                "name": "report",
                "entrypoint": "steps.lane:Upper",
                "depends_on": ["fit"],
                "config": {"out": "b.txt"},
                "resources": {"node_count": 1, "gpus_per_node": 0},
            },
        ],
    }
    record = ExecutionRecord(execution_id=RUN, workflow_name="lane", user_id=OWNER)

    wr.run_workflow_record(
        record, source_path=str(tree), workflow_json=workflow, executor=_executor(cluster)
    )

    assert record.status == "succeeded", record.error
    asked = {job["name"].rsplit("-", 1)[-1]: _asked(job) for job in cluster.jobs().values()}
    # One job per step, not per rank.
    assert asked == {
        "fit": {
            "nodes": "2",
            "ntasks-per-node": "2",
            "cpus-per-task": "2",
            "gres": "gpu:1",
        },
        "report": {"cpus-per-task": "1"},
    }
    assert cluster.workdirs() == []
