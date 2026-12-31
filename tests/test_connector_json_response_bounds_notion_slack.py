"""Bounded JSON response reads for Notion and Slack API requests."""

from __future__ import annotations

import io
from collections.abc import Callable

import pytest
import umrs.connectors.notion as notion
import umrs.connectors.slack as slack
from umrs.connectors.notion import NotionConnector
from umrs.connectors.slack import SlackConnector


class _Response(io.BytesIO):
    def __init__(self, body: bytes) -> None:
        super().__init__(body)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


def _notion_get_request() -> object:
    return NotionConnector._api_get("https://example.test/v1/pages/page", "token", {})


def _notion_post_request() -> object:
    return NotionConnector._api_post(
        "https://example.test/v1/search", "token", {"page_size": 1}
    )


def _slack_get_request() -> object:
    return SlackConnector._api_get("https://example.test/api/auth.test", "token", {})


_REQUESTS = (
    (notion, _notion_get_request),
    (notion, _notion_post_request),
    (slack, _slack_get_request),
)


def _install_response(monkeypatch: pytest.MonkeyPatch, response: _Response) -> None:
    def urlopen(request: object, timeout: int) -> _Response:
        return response

    monkeypatch.setattr("urllib.request.urlopen", urlopen)


@pytest.mark.parametrize(("module", "make_request"), _REQUESTS)
def test_notion_and_slack_json_responses_are_bounded(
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


@pytest.mark.parametrize(("module", "make_request"), _REQUESTS)
def test_notion_and_slack_json_response_at_limit_decodes(
    module: object,
    make_request: Callable[[], object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b'{"ok":true}'
    monkeypatch.setattr(module, "_MAX_JSON_RESPONSE_SIZE", len(body), raising=False)
    response = _Response(body)
    _install_response(monkeypatch, response)

    assert make_request() == {"ok": True}
    assert response.read_sizes == [len(body) + 1]


def test_slack_api_error_behavior_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b'{"ok":false,"error":"ratelimited","detail":"private response detail"}'
    monkeypatch.setattr(slack, "_MAX_JSON_RESPONSE_SIZE", len(body), raising=False)
    _install_response(monkeypatch, _Response(body))

    with pytest.raises(RuntimeError) as exc_info:
        _slack_get_request()

    assert str(exc_info.value) == "Slack API error: ratelimited"
