"""Setup contracts for R4 fronts and deliberately R4-free core installs.

The unpublished ``umrs-protocol`` package always comes from this checkout.
Core clients install only protocol and core UMRS. The shared
rccs/ai4s/bdrt/octopus server setup retains R4 by default, with an explicitly
empty ``UMRS_EXTENSIONS`` opt-out. The umrs-front setup is R4-only. Both R4
paths install local contracts, MCP and ``umrs-r4`` in dependency order, check
the resulting environment, prove the installed entry point, and persist R4.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

UMRS_ROOT = Path(__file__).resolve().parents[1]
COMMON_SERVER = "deploy/_common/setup_server.sh"
SERVER_SCRIPTS = (COMMON_SERVER,)
CLIENT_SCRIPTS = ("deploy/_common/setup_client.sh",)
FRONT_SCRIPT = "deploy/umrs-front/setup.sh"
FORBIDDEN_CORE = ("R4_CONTRACTS_DIR", "r4-contracts", "r4_contracts", "umrs-r4", "r4-mcp")


def _code(rel: str) -> list[str]:
    """Non-comment lines of a script."""
    lines = (UMRS_ROOT / rel).read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.lstrip().startswith("#")]


def _first(lines: list[str], pattern: str) -> int:
    return next(i for i, line in enumerate(lines) if re.search(pattern, line))


@pytest.mark.parametrize("rel", SERVER_SCRIPTS)
def test_server_installs_protocol_before_core(rel: str) -> None:
    lines = _code(rel)
    assert 'pip install --quiet -e "${PROTOCOL_DIR}"' in lines
    assert 'PROTOCOL_DIR="${REPO_ROOT}/protocol"' in lines
    assert _first(lines, r"pip install .*PROTOCOL_DIR") < _first(
        lines, r'pip install .*"\$\{SRC_DIR\}"'
    )
    assert re.search(r'\|\| die "umrs-protocol not found', "\n".join(lines))


@pytest.mark.parametrize("rel", CLIENT_SCRIPTS)
def test_client_installs_only_protocol_before_core(rel: str) -> None:
    lines = _code(rel)
    protocol = _first(lines, r'uv pip install -e "\$\{PROTOCOL_DIR\}"')
    assert protocol < _first(lines, r'uv pip install -e "\$\{SRC_DIR\}"')
    assert _first(lines, r"^\s*uv pip check$") > protocol
    assert 'PROTOCOL_DIR="${SCRIPT_DIR}/../../protocol"' in [line.strip() for line in lines]
    assert any("exit 1" in line for line in lines[:protocol])
    text = "\n".join(lines)
    assert all(token not in text for token in FORBIDDEN_CORE)


def test_common_server_r4_install_order_and_dependency_check() -> None:
    lines = _code(COMMON_SERVER)
    installs = [
        _first(lines, rf'pip install --quiet -e "\$\{{{name}\}}"')
        for name in ("PROTOCOL_DIR", "R4_CONTRACTS_DIR", "R4_MCP_DIR", "SRC_DIR", "UMRS_R4_DIR")
    ]
    assert installs == sorted(installs)
    assert _first(lines, r"^pip check$") > installs[-1]
    assert 'UMRS_R4_DIR="${UMRS_R4_DIR:-${REPO_ROOT}/packages/umrs-r4}"' in [
        line.strip() for line in lines
    ]
    text = "\n".join(lines)
    for package in ("r4-contracts", "r4-mcp", "umrs-r4"):
        assert re.search(rf'\|\| die "{package} not found', text)


def test_common_server_r4_is_explicit_and_core_only_is_a_deliberate_opt_out() -> None:
    lines = _code(COMMON_SERVER)
    enablements = [line for line in lines if line.startswith("if [[")]
    assert (
        'UMRS_EXTENSIONS="${UMRS_EXTENSIONS-r4}"' in lines,
        'r4|"") ;;' in [line.strip() for line in lines],
        any("explicitly empty for core-only setup" in line for line in lines),
        all("R4_CONTRACTS_DIR}/pyproject.toml" not in line for line in enablements),
    ) == (True, True, True, True)


def test_common_server_persists_the_explicit_extension_selection() -> None:
    text = "\n".join(_code(COMMON_SERVER))
    assert "grep -q '^UMRS_EXTENSIONS=' \"${SCRIPT_DIR}/.env\"" in text
    assert 'sed -i "s/^UMRS_EXTENSIONS=.*/UMRS_EXTENSIONS=${UMRS_EXTENSIONS}/"' in text
    assert "UMRS_EXTENSIONS=%s\\n" in text
    assert '"${UMRS_EXTENSIONS}" >> "${SCRIPT_DIR}/.env"' in text


def test_front_installs_the_r4_stack_in_dependency_order() -> None:
    lines = _code(FRONT_SCRIPT)
    installs = [
        _first(lines, rf'uv pip install -e "\$\{{{name}\}}"')
        for name in ("PROTOCOL_DIR", "R4_CONTRACTS_DIR", "R4_MCP_DIR")
    ]
    installs.append(_first(lines, r'uv pip install -e "\$\{SRC_DIR\}\[all\]"'))
    installs.append(_first(lines, r'uv pip install -e "\$\{UMRS_R4_DIR\}"'))
    assert installs == sorted(installs)
    assert _first(lines, r"^uv pip check$") > installs[-1]
    assert 'UMRS_R4_DIR="${UMRS_R4_DIR:-${REPO_ROOT}/packages/umrs-r4}"' in lines
    text = "\n".join(lines)
    for package in ("umrs-protocol", "r4-contracts", "r4-mcp", "umrs-r4"):
        assert re.search(rf'\|\| die "{package} not found', text)


@pytest.mark.parametrize("rel", (COMMON_SERVER, FRONT_SCRIPT))
def test_r4_setup_proves_one_installed_entry_point_loads(rel: str) -> None:
    text = "\n".join(_code(rel))
    assert "metadata.entry_points().select(group='umrs.extensions', name='r4')" in text
    assert "assert len(points) == 1, points" in text
    assert "ctx = load_extensions()" in text
    assert "assert ctx.active == ['r4'], ctx.active" in text


def test_front_persistently_enables_the_r4_extension() -> None:
    text = "\n".join(_code(FRONT_SCRIPT))
    assert "UMRS_EXTENSIONS=r4" in text
    assert "grep -q '^UMRS_EXTENSIONS=' \"${SCRIPT_DIR}/.env\"" in text
    assert "sed -i 's/^UMRS_EXTENSIONS=.*/UMRS_EXTENSIONS=r4/'" in text


def test_protocol_and_extension_dirs_the_scripts_install_exist() -> None:
    assert (UMRS_ROOT / "protocol" / "pyproject.toml").is_file()
    assert (UMRS_ROOT / "packages" / "umrs-r4" / "pyproject.toml").is_file()
