"""``tools/validate_standalone.py`` runs the same checks in the same order.

The script was one function of complexity 16; it is now a list of checks, a
runner and a summary. These tests pin what it runs (nothing is executed: the
runner is replaced) and that one failed check fails the whole run.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "validate_standalone.py"


@pytest.fixture
def tool(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("validate_standalone_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "UMRS_ROOT", tmp_path / "umrs")
    monkeypatch.setattr(module, "PYTHON", "python")
    return module


def _touch(root: Path, relative: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


def test_a_bare_tree_runs_only_the_four_validators(tool):
    checks = tool._checks(full_mode=False)
    assert [label for label, _cmd, _run_label in checks] == [
        "Import boundary validator",
        "Contracts fence",
        "Schema version tracker",
        "Stale name validator",
    ]
    assert checks[0][1] == ["python", "tools/import_boundary_validator.py"]


def test_existing_files_add_their_checks_and_full_adds_enforcement(tool, tmp_path):
    _touch(tmp_path, "umrs/src/umrs/mini-rivault-llm/serve-model.slurm")
    _touch(tmp_path, tool.DOMAIN_TESTS[1])
    _touch(tmp_path, tool.ENFORCEMENT_TESTS[0])

    plain = tool._checks(full_mode=False)
    assert [label for label, _c, _r in plain][4:] == ["Slurm script syntax", "UMRS domain tests"]
    assert plain[4][1][:2] == ["bash", "-n"]
    assert plain[5][1] == ["python", "-m", "pytest", tool.DOMAIN_TESTS[1], "-q"]

    full = tool._checks(full_mode=True)
    assert full[:6] == plain
    assert full[6][0] == "Enforcement tests"
    assert full[6][1] == ["python", "-m", "pytest", tool.ENFORCEMENT_TESTS[0], "-q"]


def test_one_failed_check_fails_the_run_and_is_named(tool, monkeypatch, capsys):
    monkeypatch.setattr(tool.sys, "argv", ["validate_standalone.py"])
    monkeypatch.setattr(tool, "_run", lambda _cmd, label: label != "Contracts fence")
    assert tool.main() == 1
    out = capsys.readouterr().out
    assert "✗ FAIL  Contracts fence" in out and "Total: 3 passed, 1 failed" in out

    monkeypatch.setattr(tool, "_run", lambda _cmd, _label: True)
    assert tool.main() == 0


def test_the_script_with_a_shebang_is_executable():
    assert SCRIPT.read_text().startswith("#!")
    assert os.access(SCRIPT, os.X_OK)
