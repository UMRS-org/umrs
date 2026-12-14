"""The stand-alone compose image installs the local ``umrs-protocol`` package.

``docker/docker-compose.yml`` builds ``docker/Dockerfile``. Since 2026-11-15
the server imports ``umrs_protocol`` (this repository's ``protocol/``), which
is not published and therefore not in ``src/requirements.txt``. Only
``Dockerfile.server`` was taught to install it, so until 2026-12-14 the
stand-alone ``umrs-server`` applied its migrations and then died at startup
with ``ModuleNotFoundError: No module named 'umrs_protocol'`` (issue #219).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

UMRS_ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = UMRS_ROOT / "docker" / "Dockerfile"
COMPOSE = UMRS_ROOT / "docker" / "docker-compose.yml"
PROTOCOL_DEST = "/app/protocol"


def _instructions() -> list[str]:
    """The Dockerfile's instructions, continuations joined, comments dropped."""
    text = re.sub(r"\\\n", " ", DOCKERFILE.read_text(encoding="utf-8"))
    return [line for line in text.splitlines() if line and not line.startswith("#")]


def _index(lines: list[str], wanted: str) -> int:
    found = [i for i, line in enumerate(lines) if wanted in line]
    assert len(found) == 1, (wanted, found)
    return found[0]


def test_the_compose_server_and_migrate_services_build_this_dockerfile() -> None:
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    for name in ("umrs-server", "migrate"):
        assert services[name]["build"] == {"context": "..", "dockerfile": "docker/Dockerfile"}


def test_the_image_copies_and_installs_the_local_protocol_package() -> None:
    lines = _instructions()
    copied = _index(lines, f"COPY ./protocol {PROTOCOL_DEST}")
    installed = _index(lines, f"pip install --no-cache-dir --no-deps {PROTOCOL_DEST}")
    started = _index(lines, "CMD ")
    assert copied < installed < started


def test_the_build_fails_when_the_protocol_does_not_import() -> None:
    install = _instructions()[_index(_instructions(), f"--no-deps {PROTOCOL_DEST}")]
    assert install.startswith("RUN ")
    assert '&& python -c "import umrs_protocol.endpoint_policy"' in install


def test_the_protocol_needs_no_dependency_resolution() -> None:
    """``--no-deps`` is only safe while the protocol stays stdlib-only."""
    pyproject = (UMRS_ROOT / "protocol" / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r"^dependencies = \[\]$", pyproject, flags=re.MULTILINE)


def test_the_bundled_user_files_pass_the_client_schema() -> None:
    """The image bakes ``docker/user_files``; the server validates each at boot.

    ``user1.json`` and ``user2.json`` lacked the model ``return_type`` the
    schema requires, so once the protocol imported the server stopped on
    "Invalid client JSON file /root/user_files/user1.json".
    """
    from umrs.shared.json_config import load_client_cfg_file

    conf = json.loads((UMRS_ROOT / "docker" / "conf_umrs.json").read_text(encoding="utf-8"))
    names = sorted({Path(entry).name for entry in conf["users"]})
    assert names
    for name in names:
        load_client_cfg_file(str(UMRS_ROOT / "docker" / "user_files" / name))
