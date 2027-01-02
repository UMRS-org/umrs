"""The front's start script builds the new image before it stops a server."""

from __future__ import annotations

from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[1] / "deploy" / "umrs-front" / "start.sh").read_text()


def _only(text: str) -> int:
    assert SCRIPT.count(text) == 1, text
    return SCRIPT.index(text)


def test_the_image_is_built_before_any_container_is_stopped() -> None:
    build = _only('podman compose "${COMPOSE_ARGS[@]}" build "${SERVER_SERVICES[0]}"')

    assert _only("COMPOSE_ARGS=(") < build
    assert _only('export S3_ROOT_PASSWORD="') < build, "the compose file reads it"
    assert build < SCRIPT.index("podman stop")
    assert build < SCRIPT.index("podman rm")


def test_a_failed_build_ends_the_script() -> None:
    assert "set -euo pipefail" in SCRIPT[: SCRIPT.index("podman")]
