"""Destructive operator scripts refuse to proceed without explicit inputs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "clean_demo_user.sh"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ["PATH"], "HOME": "/nonexistent-test-home"}
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=10,
    )


def test_help_needs_no_operator_environment() -> None:
    result = _run("--help")
    assert result.returncode == 0
    assert "OPERATOR-ONLY" in result.stdout
    assert "UMRS_CLEAN_REMOTE" in result.stdout


def test_server_mode_fails_closed_before_ssh() -> None:
    result = _run("--server")
    assert result.returncode == 2
    for name in (
        "UMRS_CLEAN_REMOTE",
        "UMRS_CLEAN_DEPLOY_DIR",
        "UMRS_CLEAN_S3_ENDPOINT",
        "UMRS_CLEAN_S3_ACCESS_KEY",
        "UMRS_CLEAN_S3_SECRET_KEY",
    ):
        assert name in result.stderr


def test_script_contains_no_builtin_deployment_or_storage_identity() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("minioadmin", "rccs-cloud", "rccs-dmp", "--slurm-account r"):
        assert forbidden not in text
