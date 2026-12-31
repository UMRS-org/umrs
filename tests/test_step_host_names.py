"""A step's error names no host (ADR-139 D-6): the node name in Slurm's own
lines of the job log, and the login host in a formatted subprocess failure,
are taken out before the error is stored for any client.

The lane tests run through the fake cluster of ``step_lane_harness``; nothing
here reaches a real cluster or starts a login shell.
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest
from step_lane_harness import make_cluster, write_step_tree
from test_slurm_step_lifecycle import OWNER, RUN, _run
from umrs.api.workflow_run_manifest import RunFacts, build_manifest
from umrs.api.workflows import _execution_diagnostic_logs
from umrs.orchestrator.ssh_control import SSHControlConfig
from umrs.server.slurm_step_executor import SlurmStepExecutor
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_host_names import login_host_names, text_without_host_names
from umrs.server.step_staging import register_bucket_registry
from umrs.server.workflow_execution_registry import ExecutionRecord

#: Names no client may read.
FAKE_NODE = "nodeXYZ"
FAKE_LOGIN = "login9.fake.example"
FAKE_USER_AT = f"svc@{FAKE_LOGIN}"

#: Each line form Slurm prints with a node name, and the line without it.
SLURM_LINES = [
    (
        f"srun: error: {FAKE_NODE}: task 3: Exited with exit code 1",
        "srun: error: node: task 3: Exited with exit code 1",
    ),
    (
        f"srun: error: {FAKE_NODE}[01-02]: tasks 0-3,5: Killed",
        "srun: error: node: tasks 0-3,5: Killed",
    ),
    (
        f"slurmstepd: error: *** JOB 123 ON {FAKE_NODE} CANCELLED AT "
        "2026-12-31T10:00:00 DUE TO TIME LIMIT ***",
        "slurmstepd: error: *** JOB 123 ON node CANCELLED AT "
        "2026-12-31T10:00:00 DUE TO TIME LIMIT ***",
    ),
    (
        f"slurmstepd: error: *** STEP 123.0 ON {FAKE_NODE} CANCELLED AT x ***",
        "slurmstepd: error: *** STEP 123.0 ON node CANCELLED AT x ***",
    ),
    (
        f"slurmstepd: error: *** JOB 123 STEPD TERMINATED ON {FAKE_NODE} AT x ***",
        "slurmstepd: error: *** JOB 123 STEPD TERMINATED ON node AT x ***",
    ),
    (
        f"slurmstepd-{FAKE_NODE}: error: Detected 1 oom_kill event in StepId=123.0",
        "slurmstepd: error: Detected 1 oom_kill event in StepId=123.0",
    ),
    (f"srun: error: Node failure on {FAKE_NODE}", "srun: error: Node failure on node"),
    (
        f"srun: error: Task launch for StepId=123.0 failed on node {FAKE_NODE}: "
        "Communication connection failure",
        "srun: error: Task launch for StepId=123.0 failed on node node: "
        "Communication connection failure",
    ),
    (
        f"srun: launch/slurm: _task_start: Node {FAKE_NODE}, 4 tasks started",
        "srun: launch/slurm: _task_start: Node node, 4 tasks started",
    ),
    (
        f"srun: error: slurm_receive_msgs: [[{FAKE_NODE}.cluster]:6818] failed: "
        "Socket timed out on send/recv operation",
        "srun: error: slurm_receive_msgs: [[node]:6818] failed: "
        "Socket timed out on send/recv operation",
    ),
    (
        f"slurmstepd: error:  {FAKE_NODE} [0] pmixp_utils.c:457 [pmixp_p2p_send] "
        "mpi/pmix: ERROR: send failed",
        "slurmstepd: error:  node [0] pmixp_utils.c:457 [pmixp_p2p_send] "
        "mpi/pmix: ERROR: send failed",
    ),
]
SLURM_LOG = "".join(f"{raw}\n" for raw, _clean in SLURM_LINES)


@pytest.fixture(autouse=True)
def _no_bucket_registry():
    register_bucket_registry(None)
    yield
    register_bucket_registry(None)


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    return make_cluster(tmp_path, monkeypatch)


@pytest.fixture
def tree(tmp_path):
    return write_step_tree(tmp_path / "bundle")


# ── the one function ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("raw", "clean"), SLURM_LINES)
def test_each_slurm_line_form_loses_its_node_name_and_keeps_the_rest(raw, clean):
    assert text_without_host_names(f"before\n{raw}\nafter") == f"before\n{clean}\nafter"


def test_lines_that_name_no_node_are_left_alone():
    plain = (
        f"Traceback: /home/alice/{FAKE_NODE}/run.py line 3\n"
        "rank 3 on node index 1 failed with exit code 1\n"
        "srun: error: Unable to create step for job 123: Invalid node count\n"
        "ValueError: task 3: Exited early\n"
    )

    assert (text_without_host_names(plain), text_without_host_names(None)) == (plain, None)


def _timeout_text(target: str) -> str:
    argv = ["ssh", "-o", "BatchMode=yes", "-J", "hop@jump7.fake.example:2222", target, "x"]
    return str(subprocess.TimeoutExpired(argv, 30))


def test_the_login_host_and_user_at_host_leave_a_formatted_subprocess_failure():
    config = SSHControlConfig(
        ssh_target=FAKE_USER_AT, proxy_jump="hop@jump7.fake.example:2222"
    )
    hosts = login_host_names(config)
    text = (
        f"helper status did not answer: {_timeout_text(FAKE_USER_AT)}; "
        f"ssh: connect to host {FAKE_LOGIN} port 22: Connection refused"
    )

    clean = text_without_host_names(text, hosts)

    assert hosts == (FAKE_LOGIN, "jump7.fake.example")
    assert [name for name in ("fake.example", "svc@", "hop@") if name in clean] == []
    assert "'the login node', 'x']' timed out after 30 seconds" in clean
    assert "connect to host the login node port 22: Connection refused" in clean


def test_a_path_or_word_equal_to_part_of_a_host_name_is_not_mangled():
    hosts = login_host_names(SSHControlConfig(ssh_target=FAKE_USER_AT))
    plain = (
        f"/data/{FAKE_LOGIN}/run.log missing; /home/login9/x; login9 is a word; "
        f"sub.{FAKE_LOGIN} and {FAKE_LOGIN}.backup and {FAKE_LOGIN}-old stay"
    )

    assert text_without_host_names(plain, hosts) == plain


def test_an_ssh_alias_that_is_an_ordinary_word_goes_only_where_ssh_names_a_host():
    hosts = login_host_names(SSHControlConfig(ssh_target="login"))
    text = (
        "helper mkwd: the login node is unreachable; /data/login/run.log; "
        f"{_timeout_text('login')}; ssh: Could not resolve hostname login: x; "
        "ops@login: Permission denied"
    )

    clean = text_without_host_names(text, hosts)

    assert clean == (
        "helper mkwd: the login node is unreachable; /data/login/run.log; "
        "Command '['ssh', '-o', 'BatchMode=yes', '-J', "
        "'hop@jump7.fake.example:2222', 'the login node', 'x']' timed out after "
        "30 seconds; ssh: Could not resolve hostname the login node: x; "
        "the login node: Permission denied"
    )


# ── the lane: the one place every step error passes ─────────────────────────


def _failing_log(cluster) -> None:
    cluster.behave(
        run=False, states=["RUNNING", "FAILED"], files={"log/slurm.err": SLURM_LOG}
    )


def test_the_job_log_tail_in_a_step_error_names_no_node(cluster, tree):
    _failing_log(cluster)

    with pytest.raises(StepExecutionError, match="status FAILED") as failure:
        _run(cluster, tree)

    message = failure.value.message
    assert (FAKE_NODE in message, FAKE_NODE in str(failure.value)) == (False, False)
    assert "srun: error: node: task 3: Exited with exit code 1" in message
    assert "*** JOB 123 ON node CANCELLED AT" in message


def _unanswered(command, **_kw):
    raise subprocess.TimeoutExpired(["ssh", FAKE_USER_AT, command], 30)


def test_a_subprocess_failure_in_a_step_error_names_no_login_host(cluster, tree):
    ex = cluster.executor(
        ssh_config=SSHControlConfig(ssh_target=FAKE_USER_AT), unreachable_budget=0.0
    )
    ex._ssh_run = _unanswered

    with pytest.raises(StepExecutionError, match="did not answer") as failure:
        _run(cluster, tree, ex)

    message = failure.value.message
    assert (FAKE_LOGIN in message, "svc@" in message, FAKE_LOGIN in str(failure.value)) == (
        False,
        False,
        False,
    )
    assert "'the login node'," in message and "timed out after 30 seconds" in message


def test_a_failure_that_is_no_step_error_is_named_without_the_login_host(cluster, tree):
    ex = cluster.executor(ssh_config=SSHControlConfig(ssh_target=FAKE_USER_AT))

    def broken(*_a, **_kw):
        raise OSError(f"ssh {FAKE_USER_AT}: Too many open files")

    ex._check_lane = broken

    with pytest.raises(StepExecutionError) as failure:
        _run(cluster, tree, ex)

    assert failure.value.message == "OSError: ssh the login node: Too many open files"


def test_the_kind_of_failure_survives_the_rewrite(cluster, tree):
    """The runner reads the exception's type and flags (a final refusal is
    not retried): the same object leaves, with another message."""

    class Final(StepExecutionError):
        final = True

    ex = cluster.executor(ssh_config=SSHControlConfig(ssh_target=FAKE_USER_AT))
    raised = Final("setup", f"refused by {FAKE_USER_AT}")

    def refuse(*_a, **_kw):
        raise raised

    ex._check_lane = refuse

    with pytest.raises(Final) as failure:
        _run(cluster, tree, ex)

    assert (failure.value is raised, failure.value.final, failure.value.message) == (
        True,
        True,
        "refused by the login node",
    )


# ── what each client path returns ───────────────────────────────────────────


def _failed_record(cluster, tree, executor) -> ExecutionRecord:
    from umrs.server import workflow_runner as wr

    workflow = {
        "execution_mode": "slurm",
        "steps": [
            {
                "name": "s1",
                "entrypoint": "steps.lane:Upper",
                "config": {},
                "max_retries": 1,
                "retry_delay": 0,
            }
        ],
    }
    record = ExecutionRecord(execution_id=RUN, workflow_name="lane", user_id=OWNER)
    wr.run_workflow_record(
        record, source_path=str(tree), workflow_json=workflow, executor=executor
    )
    return record


def _client_views(record: ExecutionRecord) -> dict[str, str]:
    """What the status route, the logs route and the run manifest hand out
    for *record*, each as text."""
    status = record.to_dict()
    run = RunFacts(
        execution_id=record.execution_id,
        execution=status,
        record=record,
        rows=[],
        workflow={},
    )
    manifest = build_manifest(run)
    return {
        "status": json.dumps(status, default=str),
        "logs": json.dumps(_execution_diagnostic_logs(record, 200), default=str),
        "manifest": json.dumps(
            [manifest.error, [step.error for step in manifest.steps]], default=str
        ),
    }


def _leaks(views: dict[str, str]) -> list[tuple[str, str]]:
    forbidden = (FAKE_NODE, FAKE_LOGIN, "svc@")
    return [(view, name) for view, text in views.items() for name in forbidden if name in text]


def test_no_client_path_returns_a_node_name_from_the_job_log(cluster, tree):
    _failing_log(cluster)

    record = _failed_record(cluster, tree, cluster.executor())
    views = _client_views(record)

    assert (record.status, _leaks(views)) == ("failed", [])
    # The step's error, the retry's last error and the run's error all hold
    # the tail: the rest of each line is still there for the reader.
    assert views["status"].count("task 3: Exited with exit code 1") >= 2
    assert "task 3: Exited with exit code 1" in views["logs"]


def test_no_client_path_returns_the_login_host_of_a_subprocess_failure(cluster, tree):
    ex = cluster.executor(
        ssh_config=SSHControlConfig(ssh_target=FAKE_USER_AT), unreachable_budget=0.0
    )
    ex._ssh_run = _unanswered

    record = _failed_record(cluster, tree, ex)
    views = _client_views(record)

    assert (record.status, _leaks(views)) == ("failed", [])
    assert "did not answer" in views["status"] and "the login node" in views["status"]


# ── the lane on the submit host ─────────────────────────────────────────────


def test_the_local_lanes_error_log_names_no_node():
    ex = SimpleNamespace(
        timeout_seconds=30,
        poll_interval=0,
        _check_job_status=lambda _job_id: "FAILED",
        _read_bytes=lambda _path: SLURM_LOG.encode(),
    )

    with pytest.raises(StepExecutionError, match="status FAILED") as failure:
        SlurmStepExecutor._poll_completion(ex, job_id="7", output_path="/o", workdir="/w")

    message = failure.value.message
    assert FAKE_NODE not in message
    assert "srun: error: node: task 3: Exited with exit code 1" in message
