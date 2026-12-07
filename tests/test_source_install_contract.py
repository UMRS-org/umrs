"""The README's source install is the one CI runs (UMRS-org/umrs#169).

``umrs`` requires ``umrs-protocol>=0.3.1``, which no index publishes, so
``uv pip install -e src/`` alone cannot resolve; the README names ``protocol/``
too. ``scripts/check_source_install.sh`` reads the command from the README
and runs it in a clean environment, in the ``source-install`` CI job, which
``ci-success`` requires. Hermetic: nothing is installed here; the documents
after the one-branch merge are checked for the stale two-branch wording.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "Readme.md"
SCRIPT = ROOT / "scripts" / "check_source_install.sh"
CI = ROOT / ".github" / "workflows" / "ci.yml"


def _printed_command() -> str:
    done = subprocess.run(
        ["bash", str(SCRIPT), "--print-command"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return done.stdout.strip()


def _client_only_block() -> str:
    section = README.read_text(encoding="utf-8").split("### Client only", 1)[1]
    return section.split("```bash", 1)[1].split("```", 1)[0]


def test_readme_installs_the_protocol_package_with_umrs():
    command = _printed_command()
    assert command in _client_only_block().splitlines()
    assert "-e protocol/" in command
    # `umrs --help`, `umrs ping` and `umrs info` import the ZeroMQ and S3
    # libraries, which only this extra installs.
    assert '-e "src[client-full]"' in command


def test_the_check_refuses_a_command_that_is_not_an_editable_install(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / SCRIPT.name).write_text(SCRIPT.read_text(encoding="utf-8"))
    (tmp_path / "Readme.md").write_text(
        "### Client only\n\n```bash\nuv pip install -e src/; touch pwned\n```\n"
    )
    done = subprocess.run(
        ["bash", str(tmp_path / "scripts" / SCRIPT.name), "--print-command"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 1
    assert "unexpected install command" in done.stderr
    assert not (tmp_path / "pwned").exists()


@pytest.fixture(scope="module")
def jobs() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]


def test_ci_runs_the_check_in_its_own_job(jobs):
    job = jobs["source-install"]
    assert job["runs-on"] == "ubuntu-latest"
    runs = [step.get("run", "") for step in job["steps"]]
    assert "python tools/check_r4_free_install.py client" in runs
    assert "python tools/check_r4_free_install.py server" in runs
    # The independent R4-free client/server proofs do not replace the README proof.
    assert "bash scripts/check_source_install.sh" in runs[-1]


def test_the_readme_step_installs_only_uv_before_executing_the_readme(jobs):
    runs = [step.get("run", "") for step in jobs["source-install"]["steps"]]
    installs = [run for run in runs if "pip install" in run]
    assert [" ".join(run.split()) for run in installs] == [
        "pip install uv==0.9.5 bash scripts/check_source_install.sh"
    ]


def test_ci_success_requires_the_job(jobs):
    gate = jobs["ci-success"]
    assert "source-install" in gate["needs"]
    asserted = set(re.findall(r"needs\.([a-z0-9-]+)\.result", gate["steps"][0]["run"]))
    assert asserted == set(gate["needs"])


@pytest.mark.parametrize(
    ("path", "stale"),
    [
        ("Readme.md", "This branch (`ai4s-platform`)"),
        ("Readme.md", "](../"),
        ("Readme.md", "uv pip install -e src/\n"),
        ("doc/AI4S_PLATFORM_BOUNDARY.md", "git checkout ai4s-platform"),
        ("doc/AI4S_PLATFORM_BOUNDARY.md", "canonical deployment branch"),
        ("MERGE_CONSTITUTION.md", "**Status:** CANONICAL"),
        ("src/scripts/benchmarks/README.md", "Only the code is here"),
    ],
)
def test_documents_no_longer_describe_two_branches(path, stale):
    assert stale not in (ROOT / path).read_text(encoding="utf-8")


def test_benchmark_logs_the_readme_points_at_are_in_the_tree():
    logs = ROOT / "src" / "scripts" / "benchmarks" / "log"
    assert any(logs.glob("*.csv"))
