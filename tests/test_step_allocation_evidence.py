"""Allocation evidence of a typed step's Slurm job (ADR-139 D-6): the counts
the topology asked for beside the counts Slurm's accounting reports, kept
with the job's other facts and served by the execution status.

Through the fake cluster of ``step_lane_harness``; its ``sacct`` answers the
accounting read with the line a test gives it (``acct_line``). Nothing here
reaches a real cluster.
"""

from __future__ import annotations

import json

import pytest
from step_lane_harness import make_cluster, write_step_tree
from test_step_topology_lane import NARROW, OWNER, RUN, WIDE, _executor, _run
from umrs.orchestrator import partition_choice as pc
from umrs.pipeline_sdk.topology import StepTopology
from umrs.server import step_allocation as alloc
from umrs.server.slurm_step_executor import (
    measure_slurm_accounting,
    stamp_slurm_accounting,
)
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_reaper import JOBS_KEY
from umrs.server.step_staging import register_bucket_registry

#: A node name no record may hold, also when sacct were to print one.
FAKE_NODE = "nodeXYZ"
REQUESTED = StepTopology.from_step(WIDE).resolved()


def _acct(nodes: object, tres: str = "billing=8,cpu=8,gres/gpu=2,node=2") -> str:
    """One accounting line: Elapsed|AllocTRES|Account|AllocNodes."""
    return f"00:00:07|{tres}|cloud-users|{nodes}"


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
def tree(tmp_path):
    return write_step_tree(tmp_path / "bundle")


def _records(cluster, tree, topology=WIDE, partition="multi") -> list[dict]:
    """Run one step; every job record the lane wrote, in order."""
    seen: list[dict] = []
    ex = _executor(cluster, partition)
    ex.bind_run(RUN, on_job=lambda _step, facts: seen.append(facts))
    _run(cluster, tree, topology, ex=ex, partition=partition)
    return seen


def _evidence(facts: dict) -> tuple:
    record = facts["allocation"]
    return (record["allocated"], record["matches"])


# ── the record ──────────────────────────────────────────────────────────────


def test_a_job_slurm_gave_what_was_asked_matches(cluster, tree):
    cluster.behave(acct_line=_acct(2))

    records = _records(cluster, tree)

    [job_id] = cluster.jobs()
    assert records[-1]["allocation"] == {
        "allocation_id": job_id,
        "requested": REQUESTED,
        "allocated": {"node_count": 2, "total_gpus": 2},
        "matches": True,
    }
    assert (REQUESTED["node_count"], REQUESTED["total_gpus"], REQUESTED["world_size"]) == (
        2,
        2,
        4,
    )


def test_before_the_job_ends_nothing_is_reported_and_nothing_guessed(cluster, tree):
    cluster.behave(acct_line=_acct(2))

    first, submitted, *_ = _records(cluster, tree)

    # Before the submit there is no job id; after it Slurm has not reported.
    assert (first["allocation"]["allocation_id"], _evidence(first)) == (None, (None, None))
    assert (submitted["allocation"]["allocation_id"], _evidence(submitted)) == (
        submitted["job_id"],
        (None, None),
    )
    assert submitted["job_id"] != ""


def test_accounting_that_does_not_answer_leaves_allocated_and_matches_null(cluster, tree):
    cluster.behave(acct_rc=1)

    records = _records(cluster, tree)

    assert _evidence(records[-1]) == (None, None)
    assert records[-1]["allocation"]["requested"] == REQUESTED


@pytest.mark.parametrize(
    ("line", "allocated"),
    [
        (_acct(1), {"node_count": 1, "total_gpus": 2}),
        (_acct(2, "cpu=8,gres/gpu=1"), {"node_count": 2, "total_gpus": 1}),
    ],
)
def test_fewer_nodes_or_gpus_is_a_mismatch_and_the_step_still_succeeds(
    cluster, tree, line, allocated
):
    cluster.behave(acct_line=line)

    records = _records(cluster, tree)  # no StepExecutionError: evidence only

    assert _evidence(records[-1]) == (allocated, False)


def test_a_single_node_step_has_its_own_record(cluster, tree):
    cluster.behave(acct_line=_acct(1, "cpu=4,gres/gpu=1"))

    records = _records(cluster, tree, NARROW, partition="single")

    record = records[-1]["allocation"]
    asked = record["requested"]
    assert (asked["node_count"], asked["total_gpus"], asked["world_size"]) == (1, 1, 1)
    assert (record["allocated"], record["matches"]) == (
        {"node_count": 1, "total_gpus": 1},
        True,
    )


def test_a_step_without_a_typed_topology_has_no_allocation_record(cluster, tree):
    cluster.behave(acct_line=_acct(1))

    records = _records(cluster, tree, None, partition="single")

    assert records and not [facts for facts in records if "allocation" in facts]


def test_a_failed_job_is_read_once_and_fails_for_its_own_state(cluster, tree):
    cluster.behave(run=False, states=["RUNNING", "FAILED"], acct_line=_acct(1))
    seen: list[dict] = []
    ex = _executor(cluster)
    ex.bind_run(RUN, on_job=lambda _step, facts: seen.append(facts))

    with pytest.raises(StepExecutionError, match="status FAILED") as failure:
        _run(cluster, tree, ex=ex)

    accounting = [call for call in cluster.calls("sacct") if "--job" in call]
    assert (_evidence(seen[-1]), len(accounting), "alloc" in failure.value.message) == (
        ({"node_count": 1, "total_gpus": 2}, False),
        1,
        False,
    )


def test_a_cancelled_run_reads_no_accounting_and_guesses_nothing(cluster, tree):
    cluster.behave(run=False, states=["RUNNING"], acct_line=_acct(2))
    seen: list[dict] = []
    polls: list[int] = []
    ex = _executor(cluster)
    ex.bind_run(
        RUN,
        cancelled=lambda: polls.append(1) or len(polls) > 2,
        on_job=lambda _step, facts: seen.append(facts),
    )

    with pytest.raises(StepExecutionError, match="workflow run was cancelled"):
        _run(cluster, tree, ex=ex)

    assert {json.dumps(_evidence(facts)) for facts in seen} == {"[null, null]"}


def test_only_counts_are_asked_for_and_kept_never_a_node_list(cluster, tree):
    # A sacct that printed a node list after the counts would not be read.
    cluster.behave(acct_line=_acct(2) + f"|{FAKE_NODE}[01-02]")
    seen: list[dict] = []
    ex = _executor(cluster)
    ex.bind_run(RUN, on_job=lambda _step, facts: seen.append(facts))

    result = _run(cluster, tree, ex=ex)

    assert _asks_no_node_list(cluster)
    assert FAKE_NODE not in json.dumps([seen, result.extra])
    # The step result's accounting keeps the keys it always had.
    assert "alloc_nodes" not in result.extra["slurm"]


def _asks_no_node_list(cluster) -> bool:
    calls = [call for call in cluster.calls("sacct") if "--job" in call]
    formats = [arg for call in calls for arg in call if arg.startswith("--format")]
    return bool(formats) and "NodeList" not in " ".join(formats)


# ── the pure record ─────────────────────────────────────────────────────────


def test_a_gpu_count_accounting_does_not_name_is_not_taken_for_zero():
    opened = alloc.opened(StepTopology.from_step(WIDE))

    got = alloc.observed(opened, {"gpus": 0, "alloc_nodes": 2})
    short = alloc.observed(opened, {"gpus": 0, "alloc_nodes": 1})

    assert (got["allocated"], got["matches"]) == (
        {"node_count": 2, "total_gpus": None},
        None,
    )
    # A reported count that differs is a mismatch whatever is still unknown.
    assert short["matches"] is False
    assert opened == {"requested": REQUESTED, "allocated": None, "matches": None}


def test_a_step_that_asked_for_no_gpu_matches_on_zero():
    cpu_only = StepTopology.from_step({"node_count": 2, "gpus_per_node": 0})

    got = alloc.observed(alloc.opened(cpu_only), {"gpus": 0, "alloc_nodes": 2})

    assert (got["allocated"], got["matches"]) == (
        {"node_count": 2, "total_gpus": 0},
        True,
    )
    assert (alloc.opened(None), alloc.observed(None, {"gpus": 1})) == (None, None)


def _sacct(stdout: str):
    from types import SimpleNamespace

    return lambda _cmd, **_kw: SimpleNamespace(returncode=0, stdout=stdout, stderr="")


@pytest.mark.parametrize(
    ("line", "nodes"),
    [
        ("00:10:00|gres/gpu=2|acct|2\n", 2),
        ("00:10:00|gres/gpu=2|acct|\n", None),
        ("00:10:00|gres/gpu=2|acct|two\n", None),
        ("00:10:00|gres/gpu=2\n", None),
    ],
)
def test_the_accounting_read_carries_the_allocated_node_count(line, nodes):
    measured = measure_slurm_accounting("42", run=_sacct(line))

    assert (measured.get("alloc_nodes"), measured["gpus"]) == (nodes, 2)


def test_the_node_count_is_not_stamped_on_a_step_result():
    from umrs.pipeline_sdk.step import StepResult

    result = StepResult(output_keys=[])
    measured = measure_slurm_accounting("42", run=_sacct("00:10:00|gres/gpu=2|acct|2\n"))

    stamp_slurm_accounting(result, measured)

    assert result.extra["slurm"] == {
        "job_id": "42",
        "elapsed_seconds": 600.0,
        "gpus": 2,
        "gpu_seconds": 1200.0,
        "account": "acct",
    }


# ── the execution status ────────────────────────────────────────────────────


def test_the_execution_status_serves_the_record_with_the_jobs_other_facts(cluster, tree):
    from umrs.server import workflow_runner as wr
    from umrs.server.workflow_execution_registry import ExecutionRecord

    cluster.behave(acct_line=_acct(1))
    workflow = {
        "execution_mode": "slurm",
        "resources": dict(WIDE),
        "steps": [{"name": "fit", "entrypoint": "steps.lane:Upper", "config": {}}],
    }
    record = ExecutionRecord(execution_id=RUN, workflow_name="lane", user_id=OWNER)

    wr.run_workflow_record(
        record, source_path=str(tree), workflow_json=workflow, executor=_executor(cluster)
    )

    [step] = record.to_dict()["steps"]
    [job] = step["extra"][JOBS_KEY].values()
    # A mismatch is evidence: the step and the run succeeded.
    assert (record.status, step["status"]) == ("succeeded", "succeeded")
    assert job["allocation"] == {
        "allocation_id": job["job_id"],
        "requested": REQUESTED,
        "allocated": {"node_count": 1, "total_gpus": 2},
        "matches": False,
    }
