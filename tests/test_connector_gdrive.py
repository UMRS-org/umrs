"""Tests for incremental Google Drive connector synchronization."""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, SyncCheckpoint
from umrs.connectors.gdrive import GoogleDriveConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore, SyncStateRecord

_BOUNDARY = "2024-01-03T04:05:06.123Z"
_FRESH = "2024-01-04T05:06:07.000Z"
_BASE_QUERY = (
    "trashed=false and 'folder-1' in parents and "
    "(mimeType='text/plain' or mimeType='application/vnd.google-apps.document')"
)


def _config() -> ConnectorConfig:
    return ConnectorConfig(
        name="gdrive-test",
        connector_type=ConnectorType.GOOGLE_DRIVE,
        credentials={"access_token": "test-token"},
        settings={
            "folder_id": "folder-1",
            "mime_types": ["text/plain", "application/vnd.google-apps.document"],
            "include_shared": True,
        },
    )


def _file(file_id: str, modified_time: str | None) -> dict[str, Any]:
    file = {
        "id": file_id,
        "name": f"{file_id}.txt",
        "mimeType": "text/plain",
        "size": "20",
        "webViewLink": f"https://drive.example.test/{file_id}",
    }
    if modified_time is not None:
        file["modifiedTime"] = modified_time
    return file


def _document(file_id: str, modified_time: str) -> dict[str, Any]:
    return {
        "id": file_id,
        "name": f"{file_id}.gdoc",
        "mimeType": "application/vnd.google-apps.document",
        "modifiedTime": modified_time,
        "webViewLink": f"https://drive.example.test/{file_id}",
    }


def _params(url: str) -> dict[str, str]:
    return {
        key: values[0]
        for key, values in urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).items()
    }


def _json_response(payload: dict[str, Any]) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode())


def _install_http(
    monkeypatch: pytest.MonkeyPatch, pages: list[dict[str, Any]]
) -> list[tuple[str, dict[str, str]]]:
    responses = iter(pages)
    calls: list[tuple[str, dict[str, str]]] = []

    def urlopen(request: urllib.request.Request, timeout: int) -> io.BytesIO:
        params = _params(request.full_url)
        calls.append((request.full_url, params))
        path = urllib.parse.urlsplit(request.full_url).path
        if path.endswith("/files"):
            return _json_response(next(responses))
        file_id = path.split("/")[-2 if path.endswith("/export") else -1]
        if path.endswith("/export"):
            assert params == {"mimeType": "text/plain"}
            return io.BytesIO(f"exported:{file_id}".encode())
        assert params == {"alt": "media"}
        return io.BytesIO(f"content:{file_id}".encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def _listing_params(calls: list[tuple[str, dict[str, str]]]) -> list[dict[str, str]]:
    return [params for url, params in calls if urllib.parse.urlsplit(url).path.endswith("/files")]


def _assert_first_sync(connector, config, store, report, ingested):
    assert report.status == "ok"
    assert report.docs_synced == 3
    assert [doc.source_id for doc in ingested] == [
        "gdrive:first",
        "gdrive:middle",
        "gdrive:boundary",
    ]
    assert ingested[-1].content == "exported:boundary"
    cursor = connector.document_checkpoint_cursor(ingested[-1])
    assert cursor == _BOUNDARY
    assert type(cursor) is str
    assert store.get(config.name).cursor == _BOUNDARY


def _assert_second_sync(config, store, report, ingested):
    assert report.status == "ok"
    assert report.docs_synced == 1
    assert report.docs_skipped_dup == 1
    assert [doc.source_id for doc in ingested] == ["gdrive:fresh"]
    assert store.get(config.name).cursor == _FRESH


def _assert_listing_filters(listings):
    assert len(listings) == 3
    for params in listings:
        assert params["includeItemsFromAllDrives"] == "true"
        assert params["supportsAllDrives"] == "true"
        assert "corpora" not in params
        assert params["pageSize"] == "100"


def _assert_listing_queries(listings):
    assert listings[0]["q"] == _BASE_QUERY
    assert "modifiedTime" not in listings[0]["q"]
    assert "orderBy" not in listings[0]
    assert "pageToken" not in listings[0]
    assert listings[1]["pageToken"] == "local-page-2"
    assert listings[2]["q"] == f"{_BASE_QUERY} and modifiedTime >= '{_BOUNDARY}'"
    assert listings[2]["orderBy"] == "modifiedTime asc"
    assert "pageToken" not in listings[2]


def _assert_legacy_listing(connector, config, monkeypatch):
    calls = _install_http(monkeypatch, [{"files": []}])
    legacy = SyncCheckpoint(
        connector_name=config.name,
        cursor="legacy-page-token",
        last_sync=None,
    )
    assert list(connector.fetch(config, legacy)) == []
    params = _listing_params(calls)[0]
    assert params["q"] == _BASE_QUERY
    assert "pageToken" not in params
    assert "orderBy" not in params


def test_gdrive_incremental_sync_uses_modified_time_checkpoint(monkeypatch):
    connector = GoogleDriveConnector()
    config = _config()
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    calls = _install_http(
        monkeypatch,
        [
            {
                "files": [
                    _file("first", "2024-01-01T00:00:00.000Z"),
                    _file("middle", "2024-01-02T00:00:00.000Z"),
                ],
                "nextPageToken": "local-page-2",
            },
            {"files": [_document("boundary", _BOUNDARY)]},
            {
                "files": [
                    _file("stale", "2024-01-01T00:00:00.000Z"),
                    _document("boundary", _BOUNDARY),
                    _file("fresh", _FRESH),
                ]
            },
        ],
    )

    first_ingested = []
    first = runner.run(connector, config, ingest=first_ingested.append)

    _assert_first_sync(connector, config, store, first, first_ingested)

    second_ingested = []
    second = runner.run(connector, config, ingest=second_ingested.append)

    _assert_second_sync(config, store, second, second_ingested)

    listings = _listing_params(calls)
    _assert_listing_filters(listings)
    _assert_listing_queries(listings)
    _assert_legacy_listing(connector, config, monkeypatch)


def test_gdrive_repeated_page_token_stops_pagination(monkeypatch):
    calls = _install_http(
        monkeypatch,
        [
            {
                "files": [_file("first", _FRESH)],
                "nextPageToken": "repeated-page-token",
            },
            {"files": [], "nextPageToken": "repeated-page-token"},
        ],
    )

    documents = list(GoogleDriveConnector().fetch(_config()))

    assert [doc.source_id for doc in documents] == ["gdrive:first"]
    assert documents[0].content == "content:first"
    listings = _listing_params(calls)
    assert len(listings) == 2
    assert "pageToken" not in listings[0]
    assert listings[1]["pageToken"] == "repeated-page-token"


def test_gdrive_default_pagination_is_bounded(monkeypatch):
    def run_sync(max_files: int | None) -> tuple[list[object], list[dict[str, str]]]:
        pages = [
            {
                "files": [_file(f"page-{page}", _FRESH)],
                "nextPageToken": f"token-{page + 1}",
            }
            for page in range(102)
        ]
        calls = _install_http(monkeypatch, pages)
        config = _config()
        if max_files is not None:
            config.settings["max_files"] = max_files

        documents = list(GoogleDriveConnector().fetch(config))
        return documents, _listing_params(calls)

    documents, listings = run_sync(None)

    assert len(documents) == 100
    assert len(listings) == 100
    assert listings[-1]["pageToken"] == "token-99"

    documents, listings = run_sync(101)

    assert len(documents) == 101
    assert len(listings) == 101
    assert listings[-1]["pageToken"] == "token-100"


def test_gdrive_default_page_cap_resumes_initial_listing(monkeypatch):
    monkeypatch.setattr("umrs.connectors.gdrive._DEFAULT_MAX_API_PAGES", 1)
    newer = _file("newer", _FRESH)
    older = _file("older", _BOUNDARY)
    calls = _install_http(
        monkeypatch,
        [
            {"files": [newer], "nextPageToken": "pending-page"},
            {"files": [older]},
            {"files": []},
        ],
    )
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    connector = GoogleDriveConnector()
    config = _config()
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)

    state = store.get("gdrive-test")
    assert (
        first.status,
        [doc.source_id for doc in ingested],
        state.checkpoint_json["next_page_token"],
    ) == ("ok", ["gdrive:newer"], "pending-page")

    second = runner.run(connector, config, ingest=ingested.append)

    resumed = _listing_params(calls)[1]
    assert (
        second.status,
        [doc.source_id for doc in ingested],
        resumed["pageToken"],
        resumed["q"],
        "orderBy" in resumed,
        store.get("gdrive-test").checkpoint_json["next_page_token"],
    ) == ("ok", ["gdrive:newer", "gdrive:older"], "pending-page", _BASE_QUERY, False, None)

    third = runner.run(connector, config, ingest=ingested.append)

    incremental = _listing_params(calls)[2]
    source_ids = [doc.source_id for doc in ingested]
    assert (
        third.status,
        source_ids,
        source_ids.count("gdrive:older"),
        "pageToken" in incremental,
        incremental["q"],
    ) == (
        "ok",
        ["gdrive:newer", "gdrive:older"],
        1,
        False,
        f"{_BASE_QUERY} and modifiedTime >= '{_FRESH}'",
    )


def test_gdrive_default_page_cap_keeps_incremental_listing_filtered(monkeypatch):
    monkeypatch.setattr("umrs.connectors.gdrive._DEFAULT_MAX_API_PAGES", 1)
    calls = _install_http(
        monkeypatch,
        [
            {"files": [_file("initial", _BOUNDARY)]},
            {
                "files": [_file("incremental", _FRESH)],
                "nextPageToken": "incremental-page",
            },
            {"files": []},
        ],
    )
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    connector = GoogleDriveConnector()
    config = _config()
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)
    second = runner.run(connector, config, ingest=ingested.append)
    capped_checkpoint = store.get("gdrive-test").checkpoint_json.copy()
    third = runner.run(connector, config, ingest=ingested.append)

    listings = _listing_params(calls)
    assert (
        first.status,
        second.status,
        third.status,
        [doc.source_id for doc in ingested],
        capped_checkpoint["next_page_token"],
    ) == ("ok", "ok", "ok", ["gdrive:initial", "gdrive:incremental"], None)
    assert (
        listings[1]["q"],
        listings[1]["orderBy"],
        "pageToken" in listings[2],
        listings[2]["q"],
        listings[2]["orderBy"],
    ) == (
        f"{_BASE_QUERY} and modifiedTime >= '{_BOUNDARY}'",
        "modifiedTime asc",
        False,
        f"{_BASE_QUERY} and modifiedTime >= '{_FRESH}'",
        "modifiedTime asc",
    )


def test_gdrive_max_files_stops_pagination(monkeypatch):
    connector = GoogleDriveConnector()
    config = _config()
    config.settings["max_files"] = 2
    checkpoint = SyncCheckpoint(
        connector_name="gdrive-test",
        last_sync=datetime.fromisoformat(_BOUNDARY.replace("Z", "+00:00")),
    )
    file_to_doc = connector._file_to_doc

    def skip_one_file(file_info, token):
        if file_info["id"] == "skipped":
            return None
        return file_to_doc(file_info, token)

    monkeypatch.setattr(connector, "_file_to_doc", skip_one_file)
    http = _install_http(
        monkeypatch,
        [
            {
                "files": [
                    _file("stale", "2024-01-01T00:00:00.000Z"),
                    _file("first", _FRESH),
                ],
                "nextPageToken": "page-2",
            },
            {
                "files": [
                    _file("also-stale", "2024-01-02T00:00:00.000Z"),
                    _file("skipped", _FRESH),
                    _file("second", _FRESH),
                    _file("not-inspected", _FRESH),
                ],
                "nextPageToken": "page-3",
            },
            {"files": [_file("beyond-budget", _FRESH)]},
        ],
    )

    documents = list(connector.fetch(config, checkpoint))

    assert [document.source_id for document in documents] == [
        "gdrive:first",
        "gdrive:second",
    ]
    assert [document.content for document in documents] == [
        "content:first",
        "content:second",
    ]
    listings = _listing_params(http)
    assert len(listings) == 2
    assert listings[1]["pageToken"] == "page-2"


def _assert_capped_listing(listings, query):
    assert len(listings) == 1
    assert listings[0]["q"] == query
    assert listings[0]["orderBy"] == "modifiedTime asc"
    assert "pageToken" not in listings[0]


def test_gdrive_max_files_stops_pagination_without_skipping_older_files(monkeypatch):
    """Zero-limit no-request behavior remains covered by the optional-limit test."""
    config = _config()
    config.settings["max_files"] = 2
    files = [
        _file("one", "2024-01-01T00:00:00.000Z"),
        _file("two", "2024-01-02T00:00:00.000Z"),
        _file("three", "2024-01-03T00:00:00.000Z"),
        _file("four", "2024-01-04T00:00:00.000Z"),
        _file("five", "2024-01-05T00:00:00.000Z"),
    ]
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    connector = GoogleDriveConnector()

    calls = _install_http(
        monkeypatch,
        [{"files": files, "nextPageToken": "must-not-be-requested"}],
    )
    first = runner.run(connector, config, ingest=ingested.append)

    assert first.status == "ok"
    assert [doc.source_id for doc in ingested] == ["gdrive:one", "gdrive:two"]
    assert store.get("gdrive-test").cursor == files[1]["modifiedTime"]
    _assert_capped_listing(_listing_params(calls), _BASE_QUERY)

    calls = _install_http(
        monkeypatch,
        [{"files": files, "nextPageToken": "must-not-be-requested"}],
    )
    second = runner.run(connector, config, ingest=ingested.append)

    assert second.status == "ok"
    assert [doc.source_id for doc in ingested] == [
        "gdrive:one",
        "gdrive:two",
        "gdrive:three",
        "gdrive:four",
    ]
    assert store.get("gdrive-test").cursor == files[3]["modifiedTime"]
    _assert_capped_listing(
        _listing_params(calls),
        f"{_BASE_QUERY} and modifiedTime >= '{files[1]['modifiedTime']}'",
    )


def test_gdrive_max_files_optional_and_zero_safe(monkeypatch):
    checkpoint = SyncCheckpoint(
        connector_name="gdrive-test",
        last_sync=datetime.fromisoformat(_BOUNDARY.replace("Z", "+00:00")),
    )
    http = _install_http(
        monkeypatch,
        [
            {
                "files": [
                    _file(f"stale-{index}", "2024-01-01T00:00:00.000Z") for index in range(1001)
                ],
                "nextPageToken": "beyond-default-budget",
            },
            {"files": [_file("fresh", _FRESH)]},
        ],
    )

    documents = list(GoogleDriveConnector().fetch(_config(), checkpoint))

    assert [document.source_id for document in documents] == ["gdrive:fresh"]
    listings = _listing_params(http)
    assert len(listings) == 2
    assert listings[1]["pageToken"] == "beyond-default-budget"

    connector = GoogleDriveConnector()
    config = _config()
    config.settings["max_files"] = 0
    assert connector.validate_config(config) == []
    http = _install_http(monkeypatch, [])
    assert list(connector.fetch(config)) == []
    assert http == []


@pytest.mark.parametrize("max_files", [-1, 2.0, "2", None, True])
def test_gdrive_rejects_invalid_max_files(max_files):
    connector = GoogleDriveConnector()
    config = _config()
    config.settings["max_files"] = max_files

    assert connector.validate_config(config) == ["max_files must be a non-negative integer"]
    with pytest.raises(ValueError, match="max_files must be a non-negative integer"):
        list(connector.fetch(config))


def test_gdrive_legacy_cursor_falls_back_to_last_sync(monkeypatch):
    last_sync = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    checkpoint = SyncCheckpoint(
        connector_name="gdrive-test",
        cursor="123",
        last_sync=last_sync,
    )
    calls = _install_http(monkeypatch, [{"files": []}])

    assert list(GoogleDriveConnector().fetch(_config(), checkpoint)) == []
    assert checkpoint.cursor == "123"
    assert checkpoint.last_sync == last_sync

    params = _listing_params(calls)[0]
    assert params["q"] == (f"{_BASE_QUERY} and modifiedTime >= '{last_sync.isoformat()}'")
    assert params["orderBy"] == "modifiedTime asc"
    assert "pageToken" not in params
    assert "123" not in params["q"]


def test_gdrive_missing_and_malformed_modified_times_are_safe(monkeypatch):
    checkpoint = SyncCheckpoint(connector_name="gdrive-test", cursor=_BOUNDARY)
    calls = _install_http(
        monkeypatch,
        [
            {
                "files": [
                    _file("missing", None),
                    _file("malformed", "not-a-timestamp"),
                    _file("stale", "2024-01-01T00:00:00.000Z"),
                ]
            }
        ],
    )

    documents = list(GoogleDriveConnector().fetch(_config(), checkpoint))

    assert [doc.source_id for doc in documents] == ["gdrive:missing", "gdrive:malformed"]
    assert all(doc.last_modified is None for doc in documents)
    connector = GoogleDriveConnector()
    assert all(connector.document_checkpoint_cursor(doc) is None for doc in documents)
    assert len(_listing_params(calls)) == 1


@pytest.mark.parametrize("failure", ["stream", "ingest"])
def test_gdrive_failed_sync_preserves_durable_checkpoint(monkeypatch, failure):
    prior_last_sync = "2024-01-02T00:00:00+00:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="gdrive-test",
            connector_type="gdrive",
            cursor=_BOUNDARY,
            last_sync_at=prior_last_sync,
        )
    )
    if failure == "stream":

        def fail_http(request, timeout):
            raise RuntimeError("Drive listing failed")

        monkeypatch.setattr(urllib.request, "urlopen", fail_http)
    else:
        _install_http(monkeypatch, [{"files": [_file("fresh", _FRESH)]}])

    def fail_ingest(document):
        raise RuntimeError("ingest failed")

    report = ConnectorSyncRunner(store).run(GoogleDriveConnector(), _config(), ingest=fail_ingest)

    assert report.status == ("error" if failure == "stream" else "ok")
    state = store.get("gdrive-test")
    assert state.cursor == _BOUNDARY
    assert state.last_sync_at == prior_last_sync


@pytest.mark.parametrize(
    ("mime_type", "content_helper"),
    [
        ("application/vnd.google-apps.document", "_export_file"),
        ("text/plain", "_download_file"),
    ],
)
def test_gdrive_content_failure_aborts_sync(monkeypatch, mime_type, content_helper):
    prior_last_sync = "2024-01-02T03:04:05+00:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="gdrive-test",
            connector_type="gdrive",
            cursor=_BOUNDARY,
            last_sync_at=prior_last_sync,
        )
    )
    file_info = _file("fresh", _FRESH)
    file_info["mimeType"] = mime_type
    _install_http(monkeypatch, [{"files": [file_info]} for _ in range(3)])
    connector = GoogleDriveConnector()
    source_error = TimeoutError("Drive content unavailable")

    def fail_content(*args):
        raise source_error

    monkeypatch.setattr(connector, content_helper, fail_content)

    with pytest.raises(TimeoutError, match="Drive content unavailable") as caught:
        list(connector.fetch(_config(), SyncCheckpoint(connector_name="gdrive-test")))
    assert caught.value is source_error

    ingested = []
    failed = ConnectorSyncRunner(store).run(connector, _config(), ingest=ingested.append)

    assert (failed.status, failed.error, failed.docs_seen, ingested) == (
        "error",
        "TimeoutError: Drive content unavailable",
        0,
        [],
    )
    state = store.get("gdrive-test")
    assert (state.cursor, state.last_sync_at) == (_BOUNDARY, prior_last_sync)

    monkeypatch.setattr(connector, content_helper, lambda *_: "recovered")
    succeeded = ConnectorSyncRunner(store).run(connector, _config(), ingest=ingested.append)

    assert (
        succeeded.status,
        succeeded.docs_synced,
        [doc.content for doc in ingested],
        store.get("gdrive-test").cursor,
    ) == ("ok", 1, ["recovered"], _FRESH)


def test_gdrive_legacy_cursor_uses_last_sync_after_success(monkeypatch):
    store = InMemorySyncStateStore()
    store.put(SyncStateRecord(name="gdrive-test", connector_type="gdrive", cursor="123"))
    _install_http(monkeypatch, [{"files": [_file("fresh", _FRESH)]}])

    first = ConnectorSyncRunner(store).run(GoogleDriveConnector(), _config())

    assert first.status == "ok"
    state = store.get("gdrive-test")
    assert state.cursor == "123"
    durable_last_sync = state.last_sync_at
    assert durable_last_sync

    # The unchanged runner keeps a legacy cursor it cannot compare.
    http = _install_http(monkeypatch, [{"files": []}])
    second = ConnectorSyncRunner(store).run(GoogleDriveConnector(), _config())

    assert second.status == "ok"
    assert store.get("gdrive-test").cursor == "123"
    listing = _listing_params(http)[0]
    assert listing["q"] == f"{_BASE_QUERY} and modifiedTime >= '{durable_last_sync}'"


def test_gdrive_enforces_response_byte_cap(monkeypatch):
    monkeypatch.setattr("umrs.connectors.gdrive._MAX_FILE_SIZE", 4)
    connector = GoogleDriveConnector()
    files = [_file(file_id, _FRESH) for file_id in ("oversized", "exact", "later")]
    for file_info in files:
        file_info["size"] = "1"
    files[1]["size"] = "4"
    calls = _install_http(monkeypatch, [{"files": files}])
    listing_urlopen = urllib.request.urlopen
    reads = []

    class _UndecodableBytes(bytes):
        def decode(self, *_args, **_kwargs):
            raise AssertionError("oversized response was decoded")

    class _OversizedResponse(io.BytesIO):
        def read(self, *args):
            reads.append(args)
            return _UndecodableBytes(super().read(*args))

    bodies = {"exact": b"1234", "later": b"ok"}

    def urlopen(request, timeout):
        params = _params(request.full_url)
        if params.get("alt") != "media":
            return listing_urlopen(request, timeout)
        calls.append((request.full_url, params))
        file_id = urllib.parse.urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        if file_id == "oversized":
            return _OversizedResponse(b"12345")
        return io.BytesIO(bodies[file_id])

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    documents = list(connector.fetch(_config()))

    assert [document.source_id for document in documents] == ["gdrive:exact", "gdrive:later"]
    assert [document.content for document in documents] == ["1234", "ok"]
    assert reads == [(5,)]
