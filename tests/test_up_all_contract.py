"""The generic multi-roster launcher has no built-in site inventory."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "up-all.sh"


def _run(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = {"PATH": os.environ["PATH"], **(env or {})}
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=merged,
        check=False,
        timeout=10,
    )


def _fake_r4(tmp_path: Path) -> dict[str, str]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "r4.log"
    executable = bindir / "r4"
    executable.write_text(
        '#!/bin/bash\nprintf \'%s|%s\\n\' "$R4_GATEWAY_URL" "$*" >> "$R4_TEST_LOG"\n',
        encoding="utf-8",
    )
    executable.chmod(0o755)
    return {"PATH": f"{bindir}:{os.environ['PATH']}", "R4_TEST_LOG": str(log)}


def _rosters(tmp_path: Path) -> tuple[Path, Path]:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("endpoints: []\n", encoding="utf-8")
    second.write_text("endpoints: []\n", encoding="utf-8")
    return first, second


def test_help_is_available_without_configuration() -> None:
    result = _run("--help")
    assert result.returncode == 0
    assert "GATEWAY_URL=ROSTER_PATH" in result.stdout


def test_missing_rosters_fail_with_usage_before_r4(tmp_path: Path) -> None:
    env = _fake_r4(tmp_path)
    result = _run(env=env)
    assert result.returncode == 2
    assert "Usage:" in result.stderr
    assert "at least one explicit roster" in result.stderr
    assert not Path(env["R4_TEST_LOG"]).exists()


def test_unknown_option_and_missing_file_are_testable_failures(tmp_path: Path) -> None:
    unknown = _run("--not-an-option")
    assert unknown.returncode == 2 and "unknown option" in unknown.stderr
    missing = _run("--roster", f"https://one.example.test={tmp_path}/absent.yaml")
    assert missing.returncode == 2 and "roster not found" in missing.stderr


def test_dry_run_dispatches_each_explicit_gateway_and_roster(tmp_path: Path) -> None:
    first, second = _rosters(tmp_path)
    env = _fake_r4(tmp_path)
    result = _run(
        "--dry-run",
        "--roster",
        f"https://one.example.test={first}",
        f"https://two.example.test={second}",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    lines = sorted(Path(env["R4_TEST_LOG"]).read_text(encoding="utf-8").splitlines())
    assert lines == [
        f"https://one.example.test|pool up --dry-run {first}",
        f"https://two.example.test|pool up --dry-run {second}",
    ]


def test_environment_rosters_use_newlines_not_shell_evaluation(tmp_path: Path) -> None:
    first, _ = _rosters(tmp_path)
    env = {
        **_fake_r4(tmp_path),
        "UMRS_UP_ALL_ROSTERS": f"https://one.example.test={first}",
    }
    result = _run("--dry-run", env=env)
    assert result.returncode == 0, result.stderr
    assert Path(env["R4_TEST_LOG"]).read_text(encoding="utf-8").strip() == (
        f"https://one.example.test|pool up --dry-run {first}"
    )


@pytest.mark.parametrize("spec", ["no-separator", "=empty-gateway", "https://x.example.test="])
def test_malformed_specs_are_refused(tmp_path: Path, spec: str) -> None:
    result = _run("--roster", spec)
    assert result.returncode == 2
    assert "invalid roster" in result.stderr
