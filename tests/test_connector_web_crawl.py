"""Tests for WebCrawlConnector synchronization."""

from __future__ import annotations

import urllib.error
import urllib.request
from datetime import datetime, timezone

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, SyncCheckpoint
from umrs.connectors.web_crawl import WebCrawlConnector

_START_URL = "https://example.test/"
_UNCHANGED_URL = "https://example.test/unchanged"
_LATER_URL = "https://example.test/later"


class _Response:
    def __init__(self, html: str) -> None:
        self.status = 200
        self.headers = {"Content-Type": "text/html; charset=utf-8"}
        self._body = html.encode()

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, _limit: int) -> bytes:
        return self._body


def _config() -> ConnectorConfig:
    return ConnectorConfig(
        name="web-crawl-test",
        connector_type=ConnectorType.WEB_CRAWL,
        settings={"start_url": _START_URL, "max_depth": 1},
    )


def _header(request: urllib.request.Request, name: str) -> str | None:
    headers = {key.lower(): value for key, value in request.header_items()}
    return headers.get(name.lower())


@pytest.mark.parametrize(
    "checkpoint",
    [None, SyncCheckpoint(connector_name="web-crawl-test")],
)
def test_full_sync_sends_no_conditional_header(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: SyncCheckpoint | None,
) -> None:
    requests = []

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requests.append(request)
        return _Response("<html><title>Home</title><p>Full crawl</p></html>")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    documents = list(WebCrawlConnector().fetch(_config(), checkpoint))

    assert [document.content for document in documents] == ["Home Full crawl"]
    assert len(requests) == 1
    assert _header(requests[0], "If-Modified-Since") is None


def test_non_304_fetch_errors_do_not_emit_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        raise urllib.error.HTTPError(request.full_url, 500, "Server Error", hdrs=None, fp=None)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    assert list(WebCrawlConnector().fetch(_config())) == []


def test_invalid_page_url_uses_existing_skip_behavior() -> None:
    config = ConnectorConfig(
        name="web-crawl-test",
        connector_type=ConnectorType.WEB_CRAWL,
        settings={"start_url": "not a url"},
    )

    assert list(WebCrawlConnector().fetch(config)) == []


def test_incremental_sync_sends_if_modified_since_and_skips_not_modified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []
    pages = {
        _START_URL: (
            '<html><title>Home</title><a href="/unchanged">Unchanged</a>'
            '<a href="/later">Later</a></html>'
        ),
        _LATER_URL: "<html><title>Later</title><p>Changed page</p></html>",
    }

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requests.append(request)
        if request.full_url == _UNCHANGED_URL:
            raise urllib.error.HTTPError(request.full_url, 304, "Not Modified", hdrs=None, fp=None)
        return _Response(pages[request.full_url])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    checkpoint = SyncCheckpoint(
        connector_name="web-crawl-test",
        last_sync=datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    )

    documents = list(WebCrawlConnector().fetch(_config(), checkpoint))

    assert [request.full_url for request in requests] == [
        _START_URL,
        _UNCHANGED_URL,
        _LATER_URL,
    ]
    assert [_header(request, "If-Modified-Since") for request in requests] == [
        "Tue, 02 Jan 2024 03:04:05 GMT"
    ] * 3
    assert [document.url for document in documents] == [_START_URL, _LATER_URL]


def test_incremental_crawl_traverses_links_when_start_page_is_not_modified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []
    pages = {
        _START_URL: (
            '<html><title>Home</title><a href="/unchanged">Unchanged</a>'
            '<a href="/later">Later</a></html>'
        ),
        _LATER_URL: "<html><title>Later</title><p>Changed page</p></html>",
    }

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requests.append(request)
        if request.full_url in {_START_URL, _UNCHANGED_URL} and _header(
            request, "If-Modified-Since"
        ):
            raise urllib.error.HTTPError(request.full_url, 304, "Not Modified", hdrs=None, fp=None)
        return _Response(pages[request.full_url])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    checkpoint = SyncCheckpoint(
        connector_name="web-crawl-test",
        last_sync=datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    )
    config = _config()
    config.settings["max_pages"] = 3

    documents = list(WebCrawlConnector().fetch(config, checkpoint))

    assert [request.full_url for request in requests] == [
        _START_URL,
        _START_URL,
        _UNCHANGED_URL,
        _LATER_URL,
    ]
    assert [_header(request, "If-Modified-Since") for request in requests] == [
        "Tue, 02 Jan 2024 03:04:05 GMT",
        None,
        "Tue, 02 Jan 2024 03:04:05 GMT",
        "Tue, 02 Jan 2024 03:04:05 GMT",
    ]
    assert [document.url for document in documents] == [_LATER_URL]


def test_max_pages_counts_only_allowed_domain_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    off_domain_url = "https://outside.test/off-domain"
    first_url = "https://example.test/first"
    second_url = "https://example.test/second"
    pages = {
        _START_URL: (
            "<html><title>Home</title>"
            f'<a href="{off_domain_url}">Outside</a>'
            '<a href="/first">First</a><a href="/second">Second</a></html>'
        ),
        off_domain_url: "<html><title>Outside</title><p>Off domain</p></html>",
        first_url: "<html><title>First</title><p>First page</p></html>",
        second_url: "<html><title>Second</title><p>Second page</p></html>",
    }
    requests = []

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requests.append(request)
        return _Response(pages[request.full_url])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    config = _config()
    config.settings["max_pages"] = 3

    documents = list(WebCrawlConnector().fetch(config))

    assert [document.url for document in documents] == [
        _START_URL,
        first_url,
        second_url,
    ]
    assert [request.full_url for request in requests] == [
        _START_URL,
        first_url,
        second_url,
    ]
