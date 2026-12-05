"""Exact JUnit skip evidence: unlisted, excess, stale and invalid input fail."""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.skip_gate import read_allowlist

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "skip_gate.py"
_CASE = '<testcase classname="tests.a" name="t{i}"><skipped message="{reason}"/></testcase>'
_COLLECTION = (
    '<testcase classname="" name="tests.b"><skipped message="collection skipped">'
    "('/x/tests/b.py', 5, \"Skipped: optional backend unavailable\")"
    "</skipped></testcase>"
)


def _junit(tmp_path: Path, reasons: list[str], *, collection: bool = False) -> Path:
    cases = [_CASE.format(i=i, reason=html.escape(r, quote=True)) for i, r in enumerate(reasons)]
    if collection:
        cases.append(_COLLECTION)
    if not cases:
        cases.append('<testcase classname="tests.a" name="passing"/>')
    junit = tmp_path / "junit.xml"
    junit.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    return junit


def _gate_with_paths(junit: Path, allow: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GATE), str(junit), str(allow)],
        capture_output=True,
        text=True,
        check=False,
    )


def _gate(tmp_path: Path, reasons: list[str], rows: str, *, collection: bool = False):
    junit = _junit(tmp_path, reasons, collection=collection)
    allow = tmp_path / "allowed.txt"
    allow.write_text(rows)
    return _gate_with_paths(junit, allow)


def test_exact_rows_pass_and_collection_reason_is_normalized(tmp_path: Path) -> None:
    rows = "1 | opt-in: host kernel\n1 | optional backend unavailable\n"
    done = _gate(tmp_path, ["opt-in: host kernel"], rows, collection=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "2 skips, 0 problems" in done.stdout


def test_prefix_does_not_hide_a_new_skip_reason(tmp_path: Path) -> None:
    done = _gate(tmp_path, ["host kernel: arm64"], "1 | host kernel\n")
    assert done.returncode == 1
    assert "unlisted skip reason: 'host kernel: arm64'" in done.stdout
    assert "allowlist only shrinks: lower 1 -> 0" in done.stdout


def test_new_skip_fails_with_an_empty_baseline(tmp_path: Path) -> None:
    done = _gate(tmp_path, ["Need --db-url or UMRS_TEST_DB_URL"], "")
    assert done.returncode == 1
    assert "unlisted skip reason: 'Need --db-url or UMRS_TEST_DB_URL'" in done.stdout


def test_excess_count_and_stale_rows_fail(tmp_path: Path) -> None:
    excess = _gate(tmp_path, ["k", "k"], "1 | k\n1 | stale\n")
    assert excess.returncode == 1
    assert "2 skips > 1 allowed: 'k'" in excess.stdout
    assert "lower 1 -> 0 for 'stale'" in excess.stdout


@pytest.mark.parametrize("rows", ["1 | *\n", "0 | never observed\n", "1 | k\n2 | k\n"])
def test_ambiguous_or_fake_baseline_rows_fail(tmp_path: Path, rows: str) -> None:
    done = _gate(tmp_path, [], rows)
    assert done.returncode == 1
    assert "skip gate evidence:" in done.stderr


@pytest.mark.parametrize(
    "reason",
    [
        "could not import 'r4.x': No module named 'r4'",
        "kubernetes package not installed",
        "standalone checkout: parent file absent",
        "no CI-shape Postgres",
        "Need UMRS_TEST_DB_URL",
        "set UMRS_S3_CONFORMANCE_ENDPOINT to run",
        "moved test belongs to the parent",
        "placeholder: TODO not implemented",
    ],
)
def test_environment_placeholder_and_wildcard_rows_are_rejected(
    tmp_path: Path, reason: str
) -> None:
    done = _gate(tmp_path, [], f"1 | {reason}\n")
    assert done.returncode == 1
    assert "not an allowed baseline row" in done.stderr


def test_missing_reason_cannot_match_an_allowlist(tmp_path: Path) -> None:
    done = _gate(tmp_path, ["  "], "")
    assert done.returncode == 1
    assert "skip without a normalized reason" in done.stdout


@pytest.mark.parametrize("missing", ["junit", "baseline"])
def test_missing_evidence_is_not_an_empty_success(tmp_path: Path, missing: str) -> None:
    allow = tmp_path / "allowed.txt"
    allow.write_text("")
    junit = _junit(tmp_path, [])
    done = _gate_with_paths(
        tmp_path / "absent.xml" if missing == "junit" else junit,
        tmp_path / "absent.txt" if missing == "baseline" else allow,
    )
    assert done.returncode == 1
    assert "skip gate evidence:" in done.stderr


def test_junit_without_test_cases_is_not_an_empty_success(tmp_path: Path) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuites><testsuite tests="0"/></testsuites>')
    done = _gate_with_paths(junit, tmp_path / "allowed.txt")
    assert done.returncode == 1
    assert "contains no test cases" in done.stderr


def test_committed_baseline_contains_only_the_measured_host_only_lane() -> None:
    assert read_allowlist(ROOT / "tests" / "allowed_skips.txt") == [
        (6, "opt-in: UMRS_STEP_PODMAN_TESTS=1 and rootless podman")
    ]
