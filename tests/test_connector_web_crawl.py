"""Tests for WebCrawlConnector synchronization."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone
from email.message import Message

import pytest
import umrs.connectors.web_crawl as web_crawl
from umrs.connectors import ConnectorConfig, ConnectorType, Document, SyncCheckpoint
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore
from umrs.connectors.web_crawl import WebCrawlConnector

_START_URL = "https://example.test/"
_UNCHANGED_URL = "https://example.test/unchanged"
_LATER_URL = "https://example.test/later"


class _Response:
    def __init__(self, html: str | bytes, url: str = _START_URL) -> None:
        self.status = 200
        self.code = 200
        self.msg = "OK"
        self.url = url
        self.headers = Message()
        self.headers["Content-Type"] = "text/html; charset=utf-8"
        self._body = html.encode() if isinstance(html, str) else html
        self.read_limits: list[int] = []

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def close(self) -> None:
        return None

    def read(self, limit: int = -1) -> bytes:
        self.read_limits.append(limit)
        return self._body

    def info(self) -> Message:
        return self.headers

    def geturl(self) -> str:
        return self.url


class _DecodeTrackingBytes(bytes):
    decode_attempted = False

    def decode(self, encoding: str = "utf-8", errors: str = "strict") -> str:
        self.decode_attempted = True
        return super().decode(encoding, errors)


def _install_transport(
    monkeypatch: pytest.MonkeyPatch,
    open_url: object,
) -> None:
    """Fake both urllib entry points while retaining their redirect machinery."""

    class _Transport(urllib.request.BaseHandler):
        handler_order = 100

        def http_open(self, request: urllib.request.Request) -> object:
            return open_url(request, timeout=request.timeout)

        https_open = http_open

    real_build_opener = urllib.request.build_opener

    def build_opener(*handlers: object) -> urllib.request.OpenerDirector:
        return real_build_opener(urllib.request.ProxyHandler({}), _Transport(), *handlers)

    def urlopen(request: urllib.request.Request, timeout: int) -> object:
        opener = real_build_opener(urllib.request.ProxyHandler({}), _Transport())
        return opener.open(request, timeout=timeout)

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def _config() -> ConnectorConfig:
    return ConnectorConfig(
        name="web-crawl-test",
        connector_type=ConnectorType.WEB_CRAWL,
        settings={"start_url": _START_URL, "max_depth": 1},
    )


def test_document_defaults_to_utf8_content_size() -> None:
    unicode_content = "café 世界"

    assert Document(content=unicode_content).size_bytes == len(
        unicode_content.encode("utf-8")
    )
    assert Document(content="ASCII").size_bytes == 5
    assert Document(content="").size_bytes == 0
    assert Document(content=unicode_content, size_bytes=123).size_bytes == 123


def test_web_crawl_document_size_counts_utf8_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    html = "<html><body><h1>Café</h1><p>世界</p></body></html>"

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert request.full_url == _START_URL
        assert timeout == 15
        return _Response(html)

    _install_transport(monkeypatch, urlopen)

    [document] = list(WebCrawlConnector().fetch(_config()))

    assert document.content == "Café 世界"
    assert document.size_bytes == len(html.encode("utf-8"))
    assert document.size_bytes != len(document.content)


def _header(request: urllib.request.Request, name: str) -> str | None:
    headers = {key.lower(): value for key, value in request.header_items()}
    return headers.get(name.lower())


def test_download_page_rejects_oversized_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = 64
    monkeypatch.setattr(web_crawl, "_MAX_PAGE_SIZE", limit)
    body = _DecodeTrackingBytes(b"x" * (limit + 1))
    response = _Response(body)

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        return response

    _install_transport(monkeypatch, urlopen)

    assert web_crawl._download_page(_START_URL, None, "example.test") is None
    assert response.read_limits == [limit + 1]
    assert not body.decode_attempted


def test_download_page_accepts_body_at_size_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b"<html><title>Exact</title><p>At the limit</p></html>"
    monkeypatch.setattr(web_crawl, "_MAX_PAGE_SIZE", len(body))
    response = _Response(body)

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        return response

    _install_transport(monkeypatch, urlopen)

    assert web_crawl._download_page(_START_URL, None, "example.test") == body.decode()
    assert response.read_limits == [len(body) + 1]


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

    _install_transport(monkeypatch, urlopen)

    documents = list(WebCrawlConnector().fetch(_config(), checkpoint))

    assert [document.content for document in documents] == ["Home Full crawl"]
    assert len(requests) == 1
    assert _header(requests[0], "If-Modified-Since") is None


def test_non_304_fetch_errors_do_not_emit_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        raise urllib.error.HTTPError(request.full_url, 500, "Server Error", hdrs=None, fp=None)

    _install_transport(monkeypatch, urlopen)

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

    _install_transport(monkeypatch, urlopen)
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

    _install_transport(monkeypatch, urlopen)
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

    _install_transport(monkeypatch, urlopen)
    config = _config()
    config.settings["max_pages"] = 3

    documents = list(WebCrawlConnector().fetch(config))

    assert [document.url for document in documents] == [
        _START_URL,
        first_url,
        second_url,
    ]


def test_capped_crawl_resumes_pending_pages_without_restarting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_url = "https://example.test/first"
    second_url = "https://example.test/second"
    pages = {
        _START_URL: (
            "<html><title>Home</title><p>Home</p>"
            '<a href="/first">First</a><a href="/second">Second</a></html>'
        ),
        first_url: "<html><title>First</title><p>First page</p></html>",
        second_url: "<html><title>Second</title><p>Second page</p></html>",
    }
    requests = []
    not_modified = False

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requests.append(request)
        response = _Response(pages[request.full_url], request.full_url)
        if not_modified:
            response.status = response.code = 304
            response.msg = "Not Modified"
        return response

    _install_transport(monkeypatch, urlopen)
    connector = WebCrawlConnector()
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    config = _config()
    config.settings["max_pages"] = 1
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)

    state = store.get(config.name)
    assert state is not None
    _assert_initial_capped_state(first, state, ingested, first_url, second_url)

    config.settings["max_pages"] = 2
    second = runner.run(connector, config, ingest=ingested.append)

    state = store.get(config.name)
    assert state is not None
    _assert_drained_resume(second, state, ingested, requests, first_url, second_url)

    # Once the pending queue is drained, a new incremental crawl is conditional
    # again and retains the existing 304 behavior.
    config.settings["max_depth"] = 0
    not_modified = True
    third = runner.run(connector, config, ingest=ingested.append)

    _assert_fresh_incremental_after_resume(third, ingested, requests, first_url, second_url)


def _assert_initial_capped_state(
    report, state, ingested, first_url: str, second_url: str
) -> None:
    assert report.status == "ok"
    assert [document.url for document in ingested] == [_START_URL]
    assert state.checkpoint_json["web_crawl"] == {
        "pending": [[first_url, 1], [second_url, 1]],
        "visited": [_START_URL, first_url, second_url],
    }


def _assert_drained_resume(
    report, state, ingested, requests, first_url: str, second_url: str
) -> None:
    assert report.status == "ok"
    assert [document.url for document in ingested] == [
        _START_URL,
        first_url,
        second_url,
    ]
    assert [request.full_url for request in requests] == [
        _START_URL,
        first_url,
        second_url,
    ]
    assert all(_header(request, "If-Modified-Since") is None for request in requests)
    assert state.checkpoint_json["web_crawl"] is None


def _assert_fresh_incremental_after_resume(
    report, ingested, requests, first_url: str, second_url: str
) -> None:
    assert report.status == "ok"
    assert len(ingested) == 3
    assert _header(requests[-1], "If-Modified-Since") is not None
    assert [request.full_url for request in requests] == [
        _START_URL,
        first_url,
        second_url,
        _START_URL,
    ]


def test_crawl_bounds_discovered_queue_before_fetching_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discovery_cap = 3
    linked_urls = [f"https://example.test/page-{index}" for index in range(6)]
    pages = {
        _START_URL: (
            "<html><title>Home</title>"
            + "".join(f'<a href="{url}">Page {index}</a>' for index, url in enumerate(linked_urls))
            + "</html>"
        ),
        **dict.fromkeys(linked_urls, "<html><title>Page</title><p>Page content</p></html>"),
    }
    requested_urls = []
    observed_states = []
    original_enqueue_links = web_crawl._enqueue_links

    def enqueue_links(
        queue: deque[tuple[str, int]],
        html: str,
        url: str,
        depth: int,
        max_depth: int,
        visited: set[str],
    ) -> None:
        original_enqueue_links(queue, html, url, depth, max_depth, visited)
        observed_states.append((len(visited), len(queue)))

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requested_urls.append(request.full_url)
        return _Response(pages[request.full_url], request.full_url)

    assert web_crawl._MAX_DISCOVERED_URLS == 10_000
    monkeypatch.setattr(web_crawl, "_MAX_DISCOVERED_URLS", discovery_cap, raising=False)
    monkeypatch.setattr(web_crawl, "_enqueue_links", enqueue_links)
    _install_transport(monkeypatch, urlopen)
    config = _config()
    config.settings["max_pages"] = 10

    documents = list(WebCrawlConnector().fetch(config))

    expected_urls = [_START_URL, *linked_urls[: discovery_cap - 1]]
    assert requested_urls == expected_urls == [document.url for document in documents]
    assert observed_states == [
        (discovery_cap, discovery_cap - 1),
        (discovery_cap, discovery_cap - 2),
        (discovery_cap, 0),
    ]


def test_disallowed_redirect_is_not_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disallowed_url = "https://outside.test/landing"
    requested_urls = []

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requested_urls.append(request.full_url)
        if request.full_url == disallowed_url:
            pytest.fail("the disallowed redirect target was requested")
        response = _Response("", request.full_url)
        response.status = response.code = 302
        response.msg = "Found"
        response.headers["Location"] = disallowed_url
        return response

    _install_transport(monkeypatch, urlopen)

    documents = list(WebCrawlConnector().fetch(_config()))

    assert documents == []
    assert requested_urls == [_START_URL]


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_same_domain_redirect_is_followed(
    monkeypatch: pytest.MonkeyPatch,
    scheme: str,
) -> None:
    redirected_url = f"{scheme}://example.test/landing"
    requested_urls = []

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requested_urls.append(request.full_url)
        if request.full_url == redirected_url:
            return _Response("<html><title>Landing</title><p>Allowed</p></html>", request.full_url)
        response = _Response("", request.full_url)
        response.status = response.code = 302
        response.msg = "Found"
        response.headers["Location"] = redirected_url
        return response

    _install_transport(monkeypatch, urlopen)

    documents = list(WebCrawlConnector().fetch(_config()))

    assert [document.url for document in documents] == [_START_URL]
    assert requested_urls == [_START_URL, redirected_url]


def test_disallowed_final_response_url_yields_no_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_urls = []

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requested_urls.append(request.full_url)
        return _Response(
            "<html><title>Outside</title><p>Outside</p></html>",
            "https://outside.test/landing",
        )

    _install_transport(monkeypatch, urlopen)

    assert list(WebCrawlConnector().fetch(_config())) == []
    assert requested_urls == [_START_URL]


def test_redirect_cannot_bypass_scheme_restrictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_urls = []

    def urlopen(request: urllib.request.Request, timeout: int) -> _Response:
        assert timeout == 15
        requested_urls.append(request.full_url)
        response = _Response("", request.full_url)
        response.status = response.code = 302
        response.msg = "Found"
        response.headers["Location"] = "ftp://example.test/landing"
        return response

    _install_transport(monkeypatch, urlopen)

    assert list(WebCrawlConnector().fetch(_config())) == []
    assert requested_urls == [_START_URL]
