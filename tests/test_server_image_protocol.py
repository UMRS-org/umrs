"""Standalone core image and Python contracts for the direct protocol gate.

R4-variant installation, alias and registration checks live in the extension
suite; the core smoke remains completely R4-import-free.
"""

from __future__ import annotations

import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

UMRS_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = UMRS_ROOT / "docker" / "Dockerfile.server"
R4_DOCKERFILE = UMRS_ROOT / "docker" / "Dockerfile.server-r4"
SMOKE = UMRS_ROOT / "docker" / "server-image" / "smoke.py"
GATE_PINS = UMRS_ROOT / "protocol" / "tests" / "golden" / "gate.json"
DIRECT_CHECK = "import runpy, sys; print(runpy.run_path(sys.argv[1])['check_gate_digest']())"


def _runtime_stage(path: Path = DOCKERFILE) -> list[str]:
    """A Dockerfile's runtime stage (after the last FROM), continuations joined."""
    text = re.sub(r"\\\n", " ", path.read_text(encoding="utf-8"))
    lines = text.splitlines()
    last_from = max(i for i, line in enumerate(lines) if line.startswith("FROM "))
    return [line for line in lines[last_from:] if line and not line.startswith("#")]


def _install_run(path: Path = DOCKERFILE) -> str:
    runs = [line for line in _runtime_stage(path) if "-e /app/umrs-src" in line]
    assert len(runs) == 1, runs
    return runs[0]


def test_core_runtime_copies_only_local_protocol_and_core_source() -> None:
    lines = _runtime_stage()
    assert "COPY ./protocol /app/umrs-protocol" in lines
    assert "COPY ./src /app/umrs-src" in lines
    assert not any(line.startswith("COPY ./umrs/") for line in lines)
    text = DOCKERFILE.read_text(encoding="utf-8")
    for forbidden in ("r4-contracts", "mcp-servers", "umrs-r4", "UMRS_EXTENSIONS", "plugins"):
        assert forbidden not in text


def test_protocol_and_core_install_in_order_without_resolving() -> None:
    run = _install_run()
    order = [run.index(f"--no-deps -e /app/{name}") for name in ("umrs-protocol", "umrs-src")]
    assert order == sorted(order)
    assert run.index("pip check") > order[-1]


def test_core_gate_is_direct_not_an_r4_alias() -> None:
    run = _install_run()
    assert "r4_contracts" not in run
    smoke = SMOKE.read_text(encoding="utf-8")
    assert "def check_gate_digest()" in smoke
    assert "import umrs_protocol.hpc_gate as gate" in smoke
    assert "import r4" not in smoke and "from r4" not in smoke


def test_core_build_runs_the_distinct_core_smoke_mode() -> None:
    core = DOCKERFILE.read_text(encoding="utf-8")
    assert "python /opt/umrs/server-image-smoke.py --core-only" in core
    assert "--r4" not in core


def test_core_smoke_argument_parser_accepts_shared_and_core_modes_only() -> None:
    arguments = runpy.run_path(str(SMOKE))["_arguments"]
    assert arguments([]).core_only is False
    assert arguments(["--core-only"]).core_only is True
    with pytest.raises(SystemExit) as rejected:
        arguments(["--r4"])
    assert rejected.value.code == 2


def test_core_smoke_rejects_all_four_r4_distribution_and_import_roots() -> None:
    smoke = runpy.run_path(str(SMOKE))
    assert smoke["R4_ROOTS"] == {
        "r4": "r4",
        "r4-contracts": "r4_contracts",
        "r4-mcp": "r4_mcp",
        "umrs-r4": "umrs_r4",
    }
    assert smoke["R4_APP_ROOTS"] == ("r4", "r4-contracts", "r4-mcp", "umrs-r4")
    core_check = SMOKE.read_text(encoding="utf-8").split("def check_core_only", 1)[1]
    for check in (
        "_installed_r4_distributions",
        "_importable_r4_roots",
        "_copied_r4_roots",
        "load_extensions",
        "context.active",
    ):
        assert check in core_check


def test_core_smoke_has_no_r4_variant_or_alias_import() -> None:
    text = SMOKE.read_text(encoding="utf-8")
    assert "check_protocol_alias" not in text
    assert "check_r4_extension" not in text
    assert "--r4" not in text


def _run_direct_check() -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    protocol = str(UMRS_ROOT / "protocol" / "src")
    env["PYTHONPATH"] = os.pathsep.join([protocol, env.get("PYTHONPATH", "")])
    return subprocess.run(
        [sys.executable, "-c", DIRECT_CHECK, str(SMOKE)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def test_smoke_direct_gate_passes_without_r4_contracts() -> None:
    done = _run_direct_check()
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == json.loads(GATE_PINS.read_text())["sha256"]


def test_smoke_main_always_uses_the_direct_gate() -> None:
    main = SMOKE.read_text(encoding="utf-8").split("def main(", 1)[1]
    assert "check_gate_digest()" in main
    assert "check_r4_extension" not in main
    assert "check_protocol_alias" not in main
