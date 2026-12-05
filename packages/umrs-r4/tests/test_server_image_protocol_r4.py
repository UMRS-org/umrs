"""R4-specific Dockerfile, protocol-alias and image registration contracts."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import umrs_r4.image_smoke as image_smoke
from test_server_image_protocol import (
    GATE_PINS,
    R4_DOCKERFILE,
    UMRS_ROOT,
    _install_run,
    _runtime_stage,
)
from umrs_r4.image_smoke import check_protocol_alias, check_registrations


def test_r4_variant_copies_parent_packages_in_local_install_order() -> None:
    lines = _runtime_stage(R4_DOCKERFILE)
    expected = (
        "COPY ./umrs/protocol /app/umrs-protocol",
        "COPY ./r4-contracts /app/r4-contracts",
        "COPY ./mcp-servers /app/r4-mcp",
        "COPY ./umrs/src /app/umrs-src",
        "COPY ./umrs/packages/umrs-r4 /app/umrs-r4",
    )
    assert [line for line in lines if line in expected] == list(expected)
    text = R4_DOCKERFILE.read_text(encoding="utf-8")
    assert "plugins" not in text


def test_r4_protocol_and_local_packages_install_in_order_without_resolving() -> None:
    run = _install_run(R4_DOCKERFILE)
    names = ("umrs-protocol", "r4-contracts", "umrs-src", "umrs-r4")
    order = [run.index(f"--no-deps -e /app/{name}") for name in names]
    assert order == sorted(order)
    assert run.index("pip check") > order[-1]


def test_r4_mcp_remains_an_explicit_optional_local_install() -> None:
    run = _install_run(R4_DOCKERFILE)
    assert 'if [ "${UMRS_R4_MCP}" = "1" ]; then' in run
    assert "--no-deps -e /app/r4-mcp" in run


def test_r4_image_runs_core_then_extension_specific_smoke() -> None:
    text = R4_DOCKERFILE.read_text(encoding="utf-8")
    assert "python /opt/umrs/server-image-smoke.py" in text
    assert "--r4" not in text
    assert "python -m umrs_r4.image_smoke" in text
    assert 'RUN UMRS_EXTENSIONS=r4 UMRS_R4_MCP="${UMRS_R4_MCP}"' in text
    assert "ENV UMRS_EXTENSIONS=r4" in text


def test_r4_smoke_argument_parser_accepts_the_r4_entry_point_only(monkeypatch) -> None:
    monkeypatch.setattr(image_smoke, "check_protocol_alias", lambda: "digest")
    monkeypatch.setattr(image_smoke, "check_r4_extension", lambda: None)
    assert image_smoke.main([]) == 0
    with pytest.raises(SystemExit) as rejected:
        image_smoke.main(["--core-only"])
    assert rejected.value.code == 2


def test_smoke_alias_check_passes_and_reports_the_pinned_sha() -> None:
    assert check_protocol_alias() == json.loads(GATE_PINS.read_text())["sha256"]


def test_smoke_alias_check_fails_on_a_second_gate_copy(tmp_path: Path) -> None:
    package = tmp_path / "r4_contracts"
    package.mkdir()
    (package / "__init__.py").write_text("")
    gate = UMRS_ROOT / "protocol" / "src" / "umrs_protocol" / "hpc_gate.py"
    shutil.copyfile(gate, package / "hpc_gate.py")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(UMRS_ROOT / "protocol" / "src"), env.get("PYTHONPATH", "")]
    )
    done = subprocess.run(
        [sys.executable, "-c", "from umrs_r4.image_smoke import check_protocol_alias as c; c()"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert done.returncode != 0
    assert "not umrs_protocol's" in done.stderr


def test_smoke_registration_requires_current_routers_lane_and_host_sessions(monkeypatch) -> None:
    from umrs.extensions.loader import load_extensions

    monkeypatch.setenv("UMRS_EXTENSIONS", "r4")
    check_registrations(load_extensions())


@pytest.mark.parametrize("name", ["r4-contracts", "r4-mcp", "umrs-r4"])
def test_r4_image_declares_its_expected_local_distribution(name) -> None:
    assert name in R4_DOCKERFILE.read_text(encoding="utf-8")
