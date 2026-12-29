"""Fast structural checks for the native agent MCP hosted CI lane."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"


def _workflow() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def _commands(job: dict) -> list[str]:
    return [
        line.strip()
        for step in job["steps"]
        for line in step.get("run", "").splitlines()
        if line.strip()
    ]


def _step(job: dict, name: str) -> dict:
    return next(step for step in job["steps"] if step.get("name") == name)


def _action_step(job: dict, action: str) -> dict:
    return next(step for step in job["steps"] if step.get("uses") == action)


@pytest.fixture(scope="module")
def agent_job() -> dict:
    return _workflow()["jobs"]["agent-mcp"]


def test_agent_mcp_uses_root_checkout_hosted_runner_and_python311(agent_job):
    checkout = _action_step(agent_job, "actions/checkout@v5")
    setup = _action_step(agent_job, "actions/setup-python@v5")
    assert "path" not in checkout.get("with", {})
    assert agent_job["runs-on"] == "ubuntu-latest"
    assert setup["with"]["python-version"] == "${{ env.PYTHON_VERSION }}"
    assert _workflow()["env"]["PYTHON_VERSION"] == "3.11"


def test_agent_mcp_uses_ephemeral_directories_and_native_tests(agent_job):
    # runner and nested env are not valid contexts in a job-level env map.
    assert not agent_job.get("env")
    commands = "\n".join(_commands(agent_job))
    assert "$RUNNER_TEMP/agent-mcp-test-venv" in commands
    assert "$RUNNER_TEMP/agent-mcp-smoke/venv" in commands
    assert '"$RUNNER_TEMP/agent-mcp-test-venv/bin/python" -m pytest' in commands
    for test in (
        "tests/test_agent_mcp.py",
        "tests/test_agent_workflow_commit.py",
        "tests/test_agent_workflow_commit_cli.py",
        "tests/test_agent_skills_export.py",
    ):
        assert test in commands
    assert '"$RUNNER_TEMP/agent-mcp-test-venv/bin/agentskills" validate' in commands
    assert "for skill in platform workflows knowledge compute" in commands


def test_agent_mcp_builds_and_smokes_native_wheels_outside_the_checkout(agent_job):
    commands = _commands(agent_job)
    assert 'uv build --project src --wheel --out-dir "$RUNNER_TEMP/agent-mcp-dist"' in commands
    assert 'uv build --project protocol --wheel --out-dir "$RUNNER_TEMP/agent-mcp-dist"' in commands
    smoke = _step(agent_job, "Install and smoke the wheels without R4")["run"]
    for required in (
        'cd "$RUNNER_TEMP/agent-mcp-smoke"',
        "unset PYTHONPATH",
        "uv pip check --python",
        "skills export exported-skills",
        "len(safe.operations) == 39",
        "len(elevated.operations) == 50",
        '"kg_find", "kg_search", "kg_path", "kg_lineage", "knowledge_query"',
        "workflow_commit",
        "workflows/references/workflow-bundle.md",
    ):
        assert required in smoke
    assert '"umrs" in installed' in smoke
    assert 'installed & {"r4", "r4-contracts", "r4-mcp"}' in smoke


def test_ci_success_requires_the_native_agent_job_and_only_declared_needs():
    workflow = _workflow()
    gate = workflow["jobs"]["ci-success"]
    assert "agent-mcp" in gate["needs"]
    assert "agent-client" not in workflow["jobs"]
    assert 'test "${{ needs.agent-mcp.result }}" = success' in gate["steps"][0]["run"]
    for job_name in gate["needs"]:
        assert f'test "${{{{ needs.{job_name}.result }}}}" = success' in gate["steps"][0]["run"]
