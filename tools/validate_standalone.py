#!/usr/bin/env python3
"""Standalone UMRS validation script.

Runs the minimal validation suite required for UMRS-only CI without
requiring R4, Gateway, or other upper-layer components.

Usage:
    python umrs/tools/validate_standalone.py [--full]

Exit codes:
    0  All checks passed
    1  One or more checks failed
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UMRS_ROOT = REPO_ROOT / "umrs"
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

# Use venv python if available, else system python
PYTHON = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable


# One check: the summary label, the command, the label printed while it runs.
Check = tuple[str, list[str], str]

VALIDATORS = [
    ("Import boundary validator", "tools/import_boundary_validator.py"),
    ("Contracts fence", "tools/contracts_fence.py"),
    ("Schema version tracker", "tools/schema_version_tracker.py"),
    ("Stale name validator", "tools/stale_name_validator.py"),
]

DOMAIN_TESTS = [
    "umrs/tests/test_orchestrator.py",
    "umrs/tests/test_site_config.py",
    "umrs/tests/test_site_profiles.py",
    "umrs/tests/test_slurm_script_profiles.py",
    "umrs/tests/test_mini_rivault_definition.py",
    "umrs/tests/test_endpoints_provision_api.py",
    "umrs/tests/test_mini_rivault_egress.py",
    "umrs/tests/test_dag_scheduler.py",
]

ENFORCEMENT_TESTS = [
    "tests/test_import_boundary_validator.py",
    "tests/test_contracts_fence.py",
    "tests/test_dto_equivalence.py",
    "tests/test_schema_version_tracker.py",
    "tests/test_stale_name_validator.py",
    "tests/test_exemption_governance.py",
    "tests/test_orphan_module_detector.py",
    "tests/test_drift_detectors.py",
]


def _run(cmd: list[str], label: str) -> bool:
    """Run a command and return True on success."""
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if result.returncode == 0:
        print(f"  ✓ {label} PASSED")
    else:
        print(f"  ✗ {label} FAILED (exit {result.returncode})")
    return result.returncode == 0


def _slurm_check() -> list[Check]:
    """``bash -n`` on the serve-model Slurm script, when the tree has it."""
    script = UMRS_ROOT / "src" / "umrs" / "mini-rivault-llm" / "serve-model.slurm"
    if not script.exists():
        return []
    return [("Slurm script syntax", ["bash", "-n", str(script)], "Slurm script syntax (bash -n)")]


def _pytest_check(label: str, tests: list[str], run_label: str) -> list[Check]:
    """One pytest run over the listed files that exist; none when none do."""
    existing = [t for t in tests if (REPO_ROOT / t).exists()]
    if not existing:
        return []
    return [(label, [PYTHON, "-m", "pytest", *existing, "-q"], run_label)]


def _checks(full_mode: bool) -> list[Check]:
    """The checks in the order they run; ``--full`` adds the enforcement tests."""
    checks: list[Check] = [(label, [PYTHON, script], label) for label, script in VALIDATORS]
    checks += _slurm_check()
    checks += _pytest_check("UMRS domain tests", DOMAIN_TESTS, "UMRS domain tests")
    if full_mode:
        checks += _pytest_check(
            "Enforcement tests", ENFORCEMENT_TESTS, "Enforcement tests (61 tests)"
        )
    return checks


def _summarise(results: list[tuple[str, bool]]) -> int:
    """Print the summary; the exit code (1 when any check failed)."""
    print(f"\n{'=' * 60}")
    print("  VALIDATION SUMMARY")
    print(f"{'=' * 60}")
    failed = sum(1 for _, ok in results if not ok)
    for label, ok in results:
        status = "✓ PASS" if ok else "✗ FAIL"
        print(f"  {status}  {label}")
    print(f"\n  Total: {len(results) - failed} passed, {failed} failed")
    print(f"{'=' * 60}")
    return 0 if failed == 0 else 1


def main() -> int:
    checks = _checks("--full" in sys.argv)
    return _summarise([(label, _run(cmd, run_label)) for label, cmd, run_label in checks])


if __name__ == "__main__":
    sys.exit(main())
