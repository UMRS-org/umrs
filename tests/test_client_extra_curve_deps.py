"""``umrs[client]`` carries what a CURVE session needs (2026-12-14).

A profile whose ZMQ auth is ``session`` (what ``umrs login`` / ``r4 login``
write for such a deployment) makes every command set up a CURVE session in
``umrs.client.session_bootstrap``, which imports ``zmq`` and ``requests``.
Both were only in ``client-full``, so the lightweight install the R4
installer uses refused to connect: "pyzmq is required for CURVE session
bootstrap".
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _client_extra() -> list[str]:
    text = (ROOT / "src" / "pyproject.toml").read_text()
    block = text.split("\nclient = [", 1)[1].split("\n]", 1)[0]
    return [line.strip().strip('",') for line in block.splitlines() if line.strip()]


@pytest.mark.parametrize("package", ["pyzmq", "requests"])
def test_the_client_extra_installs_the_curve_session_packages(package):
    assert package in _client_extra()


def test_the_bootstrap_still_imports_exactly_those_two():
    source = (ROOT / "src" / "umrs" / "client" / "session_bootstrap.py").read_text()
    assert "import zmq" in source and "import requests" in source
