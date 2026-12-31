"""Bounded JSON response reads for connector API requests."""

from __future__ import annotations

import io
from collections.abc import Callable

import pytest
import umrs.connectors.confluence as confluence
import umrs.connectors.gdrive as gdrive
import umrs.connectors.github as github
from umrs.connectors.confluence import ConfluenceConnector
from umrs.connectors.gdrive import GoogleDriveConnector
from umrs.connectors.github import GitHubConnector


class _Response(io.BytesIO):
    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


def _github_request() -> object:
    return GitHubConnector()._request("/repos/example/repo", "token")


def _confluence_request() -> object:
    return ConfluenceConnector._api_get(
        "https://example.test/rest/api/content", "email", "token"
    )


def _gdrive_request() -> object:
    return GoogleDriveConnector._api_get("https://example.test/drive/v3/files", "token", {})


_REQUESTS = (
    (github, _github_request),
    (confluence, _confluence_request),
    (gdrive, _gdrive_request),
)


def _install_response(monkeypatch: pytest.MonkeyPatch, response: _Response) -> None:
    def urlopen(request: object, timeout: int) -> _Response:
        return response

    monkeypatch.setattr("urllib.request.urlopen", urlopen)


def _assert_bounded_request(
    module: object,
    make_request: Callable[[], object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = 32
    monkeypatch.setattr(module, "_MAX_JSON_RESPONSE_SIZE", limit, raising=False)
    response = _Response(b'{"value":"' + b"x" * limit + b'"}')
    _install_response(monkeypatch, response)

    def unexpected_loads(value: str) -> object:
        raise AssertionError("oversized response was passed to json.loads")

    monkeypatch.setattr("umrs.connectors.json.loads", unexpected_loads)

    with pytest.raises(ValueError, match="JSON response exceeds"):
        make_request()

    assert response.read_sizes == [limit + 1]


def test_github_json_response_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_bounded_request(github, _github_request, monkeypatch)


def test_confluence_json_response_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_bounded_request(confluence, _confluence_request, monkeypatch)


def test_gdrive_json_response_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_bounded_request(gdrive, _gdrive_request, monkeypatch)


@pytest.mark.parametrize(("module", "make_request"), _REQUESTS)
def test_json_response_at_limit_decodes(
    module: object,
    make_request: Callable[[], object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b'{"ok":true}'
    monkeypatch.setattr(module, "_MAX_JSON_RESPONSE_SIZE", len(body))
    response = _Response(body)
    _install_response(monkeypatch, response)

    assert make_request() == {"ok": True}
    assert response.read_sizes == [len(body) + 1]
