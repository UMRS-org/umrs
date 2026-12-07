"""Fast structural checks for the standalone agent-client hosted CI lane."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
SKILLS = ("umrs", "umrs-workflows", "umrs-hpc", "umrs-knowledge")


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
    return _workflow()["jobs"]["agent-client"]


def test_agent_client_uses_root_checkout_hosted_runner_and_python311(agent_job):
    checkout = _action_step(agent_job, "actions/checkout@v5")
    setup = _action_step(agent_job, "actions/setup-python@v5")
    assert "path" not in checkout.get("with", {})
    assert agent_job["runs-on"] == "ubuntu-latest"
    assert setup["with"]["python-version"] == "${{ env.PYTHON_VERSION }}"
    assert _workflow()["env"]["PYTHON_VERSION"] == "3.11"


def test_agent_client_uses_python311_and_ephemeral_uv_directories(agent_job):
    assert agent_job["env"]["UV_PYTHON"] == "${{ env.PYTHON_VERSION }}"
    assert agent_job["env"]["UV_PROJECT_ENVIRONMENT"].startswith("${{ runner.temp }}/")
    assert agent_job["env"]["UV_CACHE_DIR"].startswith("${{ runner.temp }}/")


def test_agent_client_runs_the_locked_suite_and_all_skill_validators(agent_job):
    commands = _commands(agent_job)
    assert (
        "uv run --locked --project agent-client --extra dev pytest "
        "agent-client/tests -q -p no:cacheprovider"
    ) in commands
    for skill in SKILLS:
        assert (
            "uv run --locked --project agent-client --extra dev agentskills validate "
            f"agent-client/src/umrs_mcp/skills/{skill}"
        ) in commands


def test_agent_client_builds_and_smokes_wheels_outside_the_checkout(agent_job):
    commands = _commands(agent_job)
    assert (
        'uv build --project agent-client --wheel --out-dir "$RUNNER_TEMP/agent-client-dist"'
        in commands
    )
    assert (
        'uv build --project protocol --wheel --out-dir "$RUNNER_TEMP/agent-client-dist"' in commands
    )
    smoke = _step(agent_job, "Install and smoke the wheels without R4")["run"]
    for required in (
        'cd "$RUNNER_TEMP/agent-client-smoke"',
        "unset PYTHONPATH",
        "uv pip check --python",
        'build_operations(*load_contract(), max_risk="safe")',
        "skill_names() == expected_skills",
        "export exported-skills",
    ):
        assert required in smoke
    for forbidden in ("r4", "r4-contracts", "r4-mcp", "umrs"):
        assert f'"{forbidden}"' in smoke


def test_ci_success_requires_the_agent_client_job():
    gate = _workflow()["jobs"]["ci-success"]
    assert "agent-client" in gate["needs"]
    assert 'test "${{ needs.agent-client.result }}" = success' in gate["steps"][0]["run"]
