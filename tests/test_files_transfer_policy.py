"""Clients can read the site's allowed file-transfer modes."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from umrs.client.transport import HTTPResult
from umrs.orchestrator.site_config import reset_site_config


@pytest.fixture
def site_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    path = tmp_path / "site.yaml"
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))
    reset_site_config()
    yield path
    reset_site_config()


@pytest.mark.asyncio
async def test_transfer_policy_defaults_to_relay_only(site_yaml: Path) -> None:
    from umrs.api.files import get_transfer_policy

    site_yaml.write_text("name: transfer-test\n", encoding="utf-8")

    assert await get_transfer_policy(project_id="default") == {
        "modes_allowed": ["relay"],
        "default_mode": "relay",
    }


@pytest.mark.asyncio
async def test_transfer_policy_reads_allowed_modes_and_default(site_yaml: Path) -> None:
    from umrs.api.files import get_transfer_policy

    site_yaml.write_text(
        "name: transfer-test\n"
        "data_transfer:\n"
        "  modes_allowed: [relay, direct]\n"
        "  default_mode: direct\n",
        encoding="utf-8",
    )

    assert await get_transfer_policy(project_id="default") == {
        "modes_allowed": ["relay", "direct"],
        "default_mode": "direct",
    }


class _FakeTransport:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = body
        self.calls: list[tuple[str, str]] = []

    def request(self, method: str, path: str) -> HTTPResult:
        self.calls.append((method, path))
        return HTTPResult(200, self.body)


def test_client_transfer_policy_gets_route_and_returns_body() -> None:
    from umrs.client.files_http import transfer_policy

    body = {"modes_allowed": ["relay", "direct"], "default_mode": "direct"}
    transport = _FakeTransport(body)

    assert transfer_policy(transport) == body  # type: ignore[arg-type]
    assert transport.calls == [("GET", "/umrs/files/transfer-policy")]
