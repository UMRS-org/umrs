"""Packages with known holes stay out of what the UMRS images install."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

UMRS = Path(__file__).resolve().parents[1]
SERVER_LOCKS = sorted((UMRS / "docker" / "server-image").glob("requirements*.lock.txt"))
STEP_LOCK = UMRS / "docker" / "step-requirements.txt"
VISION = UMRS / "src" / "umrs" / "vision_service"


def _version(pattern: str, path: Path) -> tuple[int, ...]:
    """The version *pattern* captures in *path*; () when it is not there."""
    match = re.search(pattern, path.read_text(), re.M)
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


@pytest.mark.parametrize("lock", SERVER_LOCKS, ids=lambda p: p.name)
def test_the_server_locks_hold_no_orjson(lock):
    """Every orjson release up to 3.13.0 is open to GHSA-8w9h-qcf8-jg86."""
    assert not re.search(r"^orjson==", lock.read_text(), re.M)


def test_the_source_lock_holds_no_orjson():
    assert 'name = "orjson"' not in (UMRS / "src" / "uv.lock").read_text()


def test_the_step_image_opens_images_with_a_fixed_pillow():
    assert _version(r"^pillow==([\d.]+)", STEP_LOCK) >= (13, 0, 0)


@pytest.mark.parametrize("name", ["requirements-vision.txt", "bentofile.yaml"])
def test_the_vision_image_has_security_floors(name):
    path = VISION / name
    assert _version(r"^[\s-]*Pillow>=([\d.]+)", path) >= (13, 0, 0)
    assert _version(r"^[\s-]*bentoml>=([\d.]+)", path) >= (1, 4, 39)
