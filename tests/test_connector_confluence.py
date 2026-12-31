"""Tests for incremental Confluence connector synchronization."""

from __future__ import annotations

import urllib.parse
from datetime import datetime, timezone
from typing import Any

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, SyncCheckpoint
from umrs.connectors.confluence import ConfluenceConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore, SyncStateRecord

_CUTOFF = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
_OLD_MODIFIED = "2024-01-01T00:00:00.000Z"
_AT_CUTOFF_MODIFIED = "2024-01-02T03:04:05.000Z"
_NEW_MODIFIED = "2024-01-03T04:05:06.000Z"


def _config() -> ConnectorConfig:
    return ConnectorConfig(
        name="confluence-test",
        connector_type=ConnectorType.CONFLUENCE,
        credentials={"email": "test-email", "api_token": "test-token"},
        settings={"base_url": "https://confluence.example.test/wiki", "space_key": "ENG"},
    )


def _page(page_id: str, modified: str) -> dict[str, Any]:
    return {
        "id": page_id,
        "title": f"Page {page_id}",
        "body": {"storage": {"value": f"<p>{page_id}</p>"}},
        "space": {"key": "ENG"},
        "version": {"number": 1, "when": modified},
        "_links": {"webui": f"/spaces/ENG/pages/{page_id}"},
    }


def _mock_pages(
    monkeypatch: pytest.MonkeyPatch,
    connector: ConfluenceConnector,
) -> list[str]:
    cql_queries: list[str] = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        assert (email, api_token) == ("test-email", "test-token")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        cql_queries.append(query["cql"][0])
        return {
            "results": [
                _page("old", _OLD_MODIFIED),
                _page("at-cutoff", _AT_CUTOFF_MODIFIED),
                _page("new", _NEW_MODIFIED),
            ],
            "_links": {},
        }

    monkeypatch.setattr(connector, "_api_get", api_get)
    return cql_queries


def test_confluence_sync_uses_lastmodified_and_checkpoint_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    cql_queries = _mock_pages(monkeypatch, connector)
    checkpoint = SyncCheckpoint(connector_name="confluence-test", last_sync=_CUTOFF)

    documents = list(connector.fetch(_config(), checkpoint))

    assert cql_queries == [
        'type=page AND space=ENG AND lastmodified >= "2024-01-02T03:04:05+00:00" '
        "ORDER BY lastmodified ASC"
    ]
    assert [document.source_id for document in documents] == [
        "confluence:at-cutoff",
        "confluence:new",
    ]
    assert [document.last_modified for document in documents] == [
        _CUTOFF,
        datetime(2024, 1, 3, 4, 5, 6, tzinfo=timezone.utc),
    ]
    assert [connector.document_checkpoint_cursor(document) for document in documents] == [
        "2024-01-02T03:04:05+00:00",
        "2024-01-03T04:05:06+00:00",
    ]


def test_incremental_sync_keeps_undated_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    undated_page = _page("undated", _NEW_MODIFIED)
    del undated_page["version"]["when"]

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        return {
            "results": [
                _page("old", _OLD_MODIFIED),
                undated_page,
                _page("at-cutoff", _AT_CUTOFF_MODIFIED),
                _page("new", _NEW_MODIFIED),
            ],
            "size": 4,
            "_links": {},
        }

    monkeypatch.setattr(connector, "_api_get", api_get)
    checkpoint = SyncCheckpoint(
        connector_name="confluence-test",
        last_sync=_CUTOFF,
    )

    documents = list(connector.fetch(_config(), checkpoint))

    assert [document.source_id for document in documents] == [
        "confluence:undated",
        "confluence:at-cutoff",
        "confluence:new",
    ]
    assert documents[0].last_modified is None


def test_confluence_naive_checkpoint_uses_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    cql_queries = _mock_pages(monkeypatch, connector)
    checkpoint = SyncCheckpoint(
        connector_name="confluence-test",
        last_sync=_CUTOFF.replace(tzinfo=None),
    )

    documents = list(connector.fetch(_config(), checkpoint))

    assert cql_queries == [
        'type=page AND space=ENG AND lastmodified >= "2024-01-02T03:04:05+00:00" '
        "ORDER BY lastmodified ASC"
    ]
    assert [document.source_id for document in documents] == [
        "confluence:at-cutoff",
        "confluence:new",
    ]


@pytest.mark.parametrize(
    "checkpoint",
    [None, SyncCheckpoint(connector_name="confluence-test", last_sync=None)],
)
def test_confluence_full_sync_keeps_request_and_documents(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: SyncCheckpoint | None,
) -> None:
    connector = ConfluenceConnector()
    requested_urls = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        return {
            "results": [
                _page("old", _OLD_MODIFIED),
                _page("at-cutoff", _AT_CUTOFF_MODIFIED),
                _page("new", _NEW_MODIFIED),
            ],
            "size": 3,
        }

    monkeypatch.setattr(connector, "_api_get", api_get)

    documents = list(connector.fetch(_config(), checkpoint))

    assert requested_urls == [
        "https://confluence.example.test/wiki/rest/api/content?start=0&limit=25"
        "&expand=body.storage,version,space&spaceKey=ENG"
    ]
    assert [document.source_id for document in documents] == [
        "confluence:old",
        "confluence:at-cutoff",
        "confluence:new",
    ]
    assert [document.content for document in documents] == [
        "<p>old</p>",
        "<p>at-cutoff</p>",
        "<p>new</p>",
    ]


def test_confluence_follows_next_link_after_short_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    second_url = "https://confluence.example.test/wiki/rest/api/content?start=1&limit=25"
    responses = {
        0: {
            "results": [_page("first", _NEW_MODIFIED)],
            "size": 1,
            "_links": {"next": "/wiki/rest/api/content?start=1&limit=25"},
        },
        1: {
            "results": [_page("second", _NEW_MODIFIED)],
            "size": 1,
            "_links": {},
        },
    }
    requested_urls = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        if len(requested_urls) == 2:
            assert url == second_url
        return responses[len(requested_urls) - 1]

    monkeypatch.setattr(connector, "_api_get", api_get)

    documents = list(connector.fetch(_config(), None))

    assert [document.source_id for document in documents] == [
        "confluence:first",
        "confluence:second",
    ]
    assert requested_urls == [
        "https://confluence.example.test/wiki/rest/api/content?start=0&limit=25"
        "&expand=body.storage,version,space&spaceKey=ENG",
        second_url,
    ]


def test_confluence_honors_max_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    config = _config()
    config.settings["max_pages"] = 1
    requested_urls = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        if len(requested_urls) > 1:
            raise AssertionError("max_pages did not stop pagination")
        return {
            "results": [_page("first", _NEW_MODIFIED)],
            "size": 1,
            "_links": {"next": "/wiki/rest/api/content?start=1&limit=25"},
        }

    monkeypatch.setattr(connector, "_api_get", api_get)

    documents = list(connector.fetch(config, None))

    assert [document.source_id for document in documents] == ["confluence:first"]
    assert len(requested_urls) == 1


def test_incremental_confluence_orders_pages_for_bounded_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    config = _config()
    config.settings["max_pages"] = 1
    backlog = [
        _page("oldest", "2024-01-02T04:00:00.000Z"),
        _page("middle", "2024-01-02T05:00:00.000Z"),
        _page("newest", "2024-01-02T06:00:00.000Z"),
    ]
    cql_queries = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        cql = query["cql"][0]
        cql_queries.append(cql)
        cutoff = datetime.fromisoformat(cql.split('lastmodified >= "', 1)[1].split('"', 1)[0])

        def modified(page: dict[str, Any]) -> datetime:
            return datetime.fromisoformat(page["version"]["when"].replace("Z", "+00:00"))

        eligible = [page for page in backlog if modified(page) >= cutoff]
        eligible.sort(key=modified, reverse="ORDER BY lastmodified ASC" not in cql)
        results = eligible[:2]
        return {
            "results": results,
            "size": len(results),
            "_links": (
                {"next": "/wiki/rest/api/content/search?start=2&limit=25"}
                if len(eligible) > len(results)
                else {}
            ),
        }

    monkeypatch.setattr(connector, "_api_get", api_get)
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=config.connector_type.value,
            last_sync_at=_CUTOFF.isoformat(),
        )
    )
    runner = ConnectorSyncRunner(store)
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)
    first_cursor = store.get(config.name).cursor
    second = runner.run(connector, config, ingest=ingested.append)
    second_cursor = store.get(config.name).cursor

    assert first.status == second.status == "ok"
    assert [document.source_id for document in ingested] == [
        "confluence:oldest",
        "confluence:middle",
        "confluence:newest",
    ]
    assert first_cursor == "2024-01-02T05:00:00+00:00"
    assert second_cursor == "2024-01-02T06:00:00+00:00"
    assert second.docs_skipped_dup == 1
    assert cql_queries == [
        'type=page AND space=ENG AND lastmodified >= "2024-01-02T03:04:05+00:00" '
        "ORDER BY lastmodified ASC",
        'type=page AND space=ENG AND lastmodified >= "2024-01-02T05:00:00+00:00" '
        "ORDER BY lastmodified ASC",
    ]


def test_confluence_default_page_cap_resumes_initial_listing(monkeypatch):
    connector = ConfluenceConnector()
    config = _config()
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    requested_urls = []
    initial_url = (
        "https://confluence.example.test/wiki/rest/api/content?"
        "start=0&limit=25&expand=body.storage,version,space&spaceKey=ENG"
    )
    next_url = (
        "https://confluence.example.test/wiki/rest/api/content?start=25&limit=25"
    )

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        if url == initial_url:
            return {
                "results": [_page("oldest", _OLD_MODIFIED)],
                "size": 25,
                "_links": {"next": next_url},
            }
        if url == next_url:
            return {"results": [_page("middle", _AT_CUTOFF_MODIFIED)], "size": 1}
        if "cql=" in url:
            return {
                "results": [
                    _page("middle", _AT_CUTOFF_MODIFIED),
                    _page("newest", _NEW_MODIFIED),
                ],
                "size": 2,
            }
        raise AssertionError(f"unexpected Confluence URL: {url}")

    monkeypatch.setattr(connector, "_api_get", api_get)
    monkeypatch.setattr("umrs.connectors.confluence._DEFAULT_MAX_API_PAGES", 1)

    first = runner.run(connector, config, ingest=ingested.append)
    first_state = store.get(config.name)
    second = runner.run(connector, config, ingest=ingested.append)
    second_state = store.get(config.name)
    third = runner.run(connector, config, ingest=ingested.append)
    third_state = store.get(config.name)

    assert first.status == second.status == third.status == "ok"
    assert [document.source_id for document in ingested] == [
        "confluence:oldest",
        "confluence:middle",
        "confluence:newest",
    ]
    assert requested_urls[:2] == [initial_url, next_url]
    assert "cql=" not in requested_urls[1]
    incremental_query = urllib.parse.parse_qs(
        urllib.parse.urlsplit(requested_urls[2]).query
    )["cql"]
    assert incremental_query == [
        'type=page AND space=ENG AND lastmodified >= "2024-01-02T03:04:05+00:00" '
        "ORDER BY lastmodified ASC"
    ]
    assert (
        first_state.checkpoint_json,
        second_state.checkpoint_json["initial_listing_next_url"],
        third_state.checkpoint_json["initial_listing_next_url"],
    ) == ({"initial_listing_next_url": next_url}, None, None)
    assert third.docs_skipped_dup == 1


def test_confluence_rejects_unsafe_pending_initial_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    checkpoint = SyncCheckpoint(
        connector_name="confluence-test",
        last_sync=_CUTOFF,
        metadata={
            "initial_listing_next_url": "https://other.example.test/wiki/rest/api/content"
        },
    )

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        raise AssertionError("unsafe pending initial-listing URL was requested")

    monkeypatch.setattr(connector, "_api_get", api_get)

    with pytest.raises(ValueError, match="unsafe pending Confluence"):
        list(connector.fetch(_config(), checkpoint))


def test_confluence_default_pagination_is_bounded(monkeypatch):
    connector = ConfluenceConnector()

    def run_sync(max_pages: int | None) -> tuple[list[object], list[str]]:
        requested_urls = []
        pages = [
            {
                "results": [_page(f"page-{page}", _NEW_MODIFIED)],
                "size": 25,
                "_links": {"next": f"/wiki/rest/api/content?start={(page + 1) * 25}&limit=25"},
            }
            for page in range(102)
        ]
        pages[-1]["_links"] = {}

        def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
            requested_urls.append(url)
            return pages[len(requested_urls) - 1]

        monkeypatch.setattr(connector, "_api_get", api_get)
        config = _config()
        if max_pages is not None:
            config.settings["max_pages"] = max_pages

        documents = list(connector.fetch(config, None))
        return documents, requested_urls

    documents, requested_urls = run_sync(None)

    assert len(documents) == 100
    assert len(requested_urls) == 100
    assert "start=2475" in requested_urls[-1]

    documents, requested_urls = run_sync(101)

    assert len(documents) == 101
    assert len(requested_urls) == 101
    assert "start=2500" in requested_urls[-1]


@pytest.mark.parametrize(
    "next_link",
    [
        "https://other.example.test/wiki/rest/api/content?start=25&limit=25",
        "https://confluence.example.test:0/wiki/rest/api/content?start=25&limit=25",
        "ftp://confluence.example.test/wiki/rest/api/content?start=25&limit=25",
    ],
)
def test_confluence_refuses_unsafe_next_link(
    monkeypatch: pytest.MonkeyPatch,
    next_link: str,
) -> None:
    connector = ConfluenceConnector()
    requested_urls = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        if len(requested_urls) > 1:
            raise AssertionError("unsafe next link was requested")
        return {
            "results": [_page(str(index), _NEW_MODIFIED) for index in range(25)],
            "size": 25,
            "_links": {"next": next_link},
        }

    monkeypatch.setattr(connector, "_api_get", api_get)

    documents = list(connector.fetch(_config(), None))

    assert len(documents) == 25
    assert len(requested_urls) == 1


def test_confluence_offset_fallback_uses_linked_page_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    responses = [
        {
            "results": [_page("first", _NEW_MODIFIED)],
            "size": 25,
            "_links": {"next": "/wiki/rest/api/content?start=25&limit=25"},
        },
        {
            "results": [_page("second", _NEW_MODIFIED)],
            "size": 25,
            "_links": {"next": "/wiki/rest/api/content?start=50&limit=25"},
        },
        {"results": [_page("third", _NEW_MODIFIED)], "size": 25},
        {"results": [], "size": 0},
    ]
    requested_urls = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        return responses[len(requested_urls) - 1]

    monkeypatch.setattr(connector, "_api_get", api_get)

    documents = list(connector.fetch(_config(), None))

    assert [document.source_id for document in documents] == [
        "confluence:first",
        "confluence:second",
        "confluence:third",
    ]
    assert requested_urls[-1] == (
        "https://confluence.example.test/wiki/rest/api/content?start=75&limit=25"
        "&expand=body.storage,version,space&spaceKey=ENG"
    )


def test_confluence_stops_on_repeated_next_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = ConfluenceConnector()
    second_url = "https://confluence.example.test/wiki/rest/api/content?start=1&limit=25"
    requested_urls = []

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        if len(requested_urls) > 2:
            raise AssertionError("repeated next link was requested")
        if len(requested_urls) == 1:
            return {
                "results": [_page("first", _NEW_MODIFIED)],
                "size": 1,
                "_links": {"next": second_url},
            }
        return {
            "results": [_page("second", _NEW_MODIFIED)],
            "size": 1,
            "_links": {"next": second_url},
        }

    monkeypatch.setattr(connector, "_api_get", api_get)

    documents = list(connector.fetch(_config(), None))

    assert [document.source_id for document in documents] == [
        "confluence:first",
        "confluence:second",
    ]
    assert len(requested_urls) == 2


@pytest.mark.parametrize("failing_request", [0, 1])
def test_confluence_api_failure_is_not_a_successful_empty_sync(
    monkeypatch, failing_request
):
    connector = ConfluenceConnector()
    requested_urls = []
    failure = RuntimeError("Confluence page list failed")

    def api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        requested_urls.append(url)
        if len(requested_urls) == failing_request + 1:
            raise failure
        return {"results": [_page("first", _NEW_MODIFIED)], "size": 25}

    monkeypatch.setattr(connector, "_api_get", api_get)

    with pytest.raises(RuntimeError) as caught:
        list(connector.fetch(_config(), None))

    assert caught.value is failure
    assert len(requested_urls) == failing_request + 1
