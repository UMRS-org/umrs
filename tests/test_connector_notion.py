"""Tests for incremental Notion connector synchronization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, SyncCheckpoint
from umrs.connectors.notion import NotionConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore

_CUTOFF = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
_NEW_EDIT = "2024-01-03T04:05:06.000Z"
_NEW_EDIT_PARSED = datetime(2024, 1, 3, 4, 5, 6, tzinfo=timezone.utc)
_OLD_EDIT = "2024-01-01T00:00:00.000Z"
_DEFAULT_MAX_PAGES = 100


def _config(
    database_id: str | None = None,
    operator_filter: dict[str, Any] | None = None,
    max_pages: int | None = None,
) -> ConnectorConfig:
    settings: dict[str, Any] = {}
    if database_id is not None:
        settings["database_id"] = database_id
    if operator_filter is not None:
        settings["filter"] = operator_filter
    if max_pages is not None:
        settings["max_pages"] = max_pages
    return ConnectorConfig(
        name="notion-test",
        connector_type=ConnectorType.NOTION,
        credentials={"api_token": "test-token"},
        settings=settings,
    )


def _page(page_id: str, last_edited_time: str) -> dict[str, Any]:
    return {
        "id": page_id,
        "created_time": "2023-12-01T00:00:00.000Z",
        "last_edited_time": last_edited_time,
        "properties": {},
    }


def _block_response(
    text: str, next_cursor: str | None = None, has_more: bool = False
) -> dict[str, Any]:
    return {
        "results": [
            {
                "type": "paragraph",
                "paragraph": {"rich_text": [{"plain_text": text}]},
            }
        ],
        "next_cursor": next_cursor,
        "has_more": has_more,
    }


def _responses(
    cursor: str,
) -> list[dict[str, Any]]:
    return [
        {
            "results": [_page("new-page", _NEW_EDIT)],
            "next_cursor": cursor,
            "has_more": True,
        },
        {
            "results": [_page("old-page", _OLD_EDIT)],
            "next_cursor": None,
            "has_more": False,
        },
    ]


def _install_fake_api(
    monkeypatch: pytest.MonkeyPatch,
    connector: NotionConnector,
    responses: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    response_iter = iter(responses)

    def fake_api_post(url: str, token: str, body: dict[str, Any]) -> dict[str, Any]:
        calls.append((url, body.copy()))
        return next(response_iter)

    monkeypatch.setattr(connector, "_api_post", fake_api_post)
    return calls


def _install_fake_block_api(
    monkeypatch: pytest.MonkeyPatch,
    connector: NotionConnector,
    responses: list[dict[str, Any]] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    response_iter = iter(responses or [])

    def fake_api_get(
        url: str,
        token: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        calls.append((url, params.copy()))
        if responses is None:
            return {"results": [], "next_cursor": None, "has_more": False}
        return next(response_iter)

    monkeypatch.setattr(connector, "_api_get", fake_api_get)
    return calls


def _assert_capped_search_first_run(
    first: Any, ingested: list[Any], store: InMemorySyncStateStore
) -> None:
    state = store.get("notion-test")
    assert state is not None
    assert (first.status, first.docs_synced, first.docs_skipped_dup) == ("ok", 1, 0)
    assert [document.source_id for document in ingested] == ["notion:first-page"]
    assert state.checkpoint_json["search_next_cursor"] is None
    assert state.checkpoint_json["block_page_id"] == "capped-page"
    assert state.checkpoint_json["block_next_cursor"] == "block-cursor"
    assert state.checkpoint_json["block_text"] == "one"


def _assert_capped_search_second_run(
    second: Any, ingested: list[Any], search_calls: list[Any], block_calls: list[Any]
) -> None:
    assert (
        second.status,
        second.docs_synced,
        second.docs_skipped_dup,
        [document.source_id for document in ingested],
        [document.content for document in ingested],
        [(body.get("start_cursor"), body.get("sort")) for _, body in search_calls],
        [params for _, params in block_calls],
    ) == (
        "ok",
        2,
        1,
        ["notion:first-page", "notion:capped-page", "notion:later-page"],
        ["first", "one\ntwo", "later"],
        [(None, None), (None, None)],
        [{}, {}, {}, {"start_cursor": "block-cursor"}, {}],
    )


def _assert_search_incremental(
    connector: NotionConnector,
    checkpoint: SyncCheckpoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_calls = _install_fake_api(
        monkeypatch,
        connector,
        _responses("transient-search-cursor"),
    )
    _install_fake_block_api(monkeypatch, connector)
    search_docs = list(connector.fetch(_config(), checkpoint))

    assert [(doc.source_id, doc.last_modified) for doc in search_docs] == [
        ("notion:new-page", _NEW_EDIT_PARSED)
    ]
    assert "start_cursor" not in search_calls[0][1]
    assert search_calls[1][1]["start_cursor"] == "transient-search-cursor"
    assert search_calls[0][1]["filter"] == {"property": "object", "value": "page"}
    assert search_calls[0][1]["sort"] == {
        "direction": "descending",
        "timestamp": "last_edited_time",
    }
    assert all(url.endswith("/search") for url, _ in search_calls)


def _assert_database_incremental(
    connector: NotionConnector,
    checkpoint: SyncCheckpoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    operator_filter = {"property": "Status", "select": {"equals": "Ready"}}
    database_calls = _install_fake_api(
        monkeypatch,
        connector,
        _responses("transient-database-cursor"),
    )
    _install_fake_block_api(monkeypatch, connector)
    database_docs = list(connector.fetch(_config("database-id", operator_filter), checkpoint))

    assert [(doc.source_id, doc.last_modified) for doc in database_docs] == [
        ("notion:new-page", _NEW_EDIT_PARSED)
    ]
    assert "start_cursor" not in database_calls[0][1]
    assert database_calls[1][1]["start_cursor"] == "transient-database-cursor"
    assert database_calls[0][1]["filter"] == {
        "and": [
            operator_filter,
            {
                "timestamp": "last_edited_time",
                "last_edited_time": {"after": _CUTOFF.isoformat()},
            },
        ]
    }
    assert all(url.endswith("/databases/database-id/query") for url, _ in database_calls)


def test_incremental_sync_uses_edit_times_not_durable_page_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    checkpoint = SyncCheckpoint(
        connector_name="notion-test",
        last_sync=_CUTOFF,
        cursor="stale-durable-cursor",
    )

    _assert_search_incremental(connector, checkpoint, monkeypatch)
    _assert_database_incremental(connector, checkpoint, monkeypatch)


def test_incremental_search_stops_at_checkpoint_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    undated_page = _page("boundary-undated-page", _NEW_EDIT)
    del undated_page["last_edited_time"]
    search_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("first-new-page", _NEW_EDIT)],
                "next_cursor": "checkpoint-boundary",
                "has_more": True,
            },
            {
                "results": [
                    _page("boundary-new-before-stale", _NEW_EDIT),
                    _page("boundary-stale-page", _OLD_EDIT),
                    _page("boundary-new-after-stale", _NEW_EDIT),
                    undated_page,
                ],
                "next_cursor": "later-search-page",
                "has_more": True,
            },
            {
                "results": [_page("later-new-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )
    _install_fake_block_api(monkeypatch, connector)
    checkpoint = SyncCheckpoint(
        connector_name="notion-test",
        last_sync=_CUTOFF,
    )

    documents = list(connector.fetch(_config(), checkpoint))

    assert [document.source_id for document in documents] == [
        "notion:first-new-page",
        "notion:boundary-new-before-stale",
        "notion:boundary-new-after-stale",
        "notion:boundary-undated-page",
    ]
    assert len(search_calls) == 2
    assert "start_cursor" not in search_calls[0][1]
    assert search_calls[1][1]["start_cursor"] == "checkpoint-boundary"


@pytest.mark.parametrize("database_id", [None, "database-id"])
def test_incremental_search_skips_block_downloads_for_stale_pages(
    monkeypatch: pytest.MonkeyPatch,
    database_id: str | None,
) -> None:
    connector = NotionConnector()
    _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    _page("old-page", _OLD_EDIT),
                    _page("cutoff-page", "2024-01-02T03:04:05.000Z"),
                    _page("new-page", _NEW_EDIT),
                ],
                "next_cursor": None,
                "has_more": False,
            }
        ],
    )
    block_calls = _install_fake_block_api(monkeypatch, connector)
    checkpoint = SyncCheckpoint(
        connector_name="notion-test",
        last_sync=_CUTOFF,
    )

    documents = list(connector.fetch(_config(database_id), checkpoint))

    assert [document.source_id for document in documents] == ["notion:new-page"]
    assert block_calls == [("https://api.notion.com/v1/blocks/new-page/children", {})]


@pytest.mark.parametrize("database_id", [None, "database-id"])
def test_incremental_sync_keeps_undated_pages(
    monkeypatch: pytest.MonkeyPatch,
    database_id: str | None,
) -> None:
    connector = NotionConnector()
    undated_page = _page("undated-page", _NEW_EDIT)
    del undated_page["last_edited_time"]
    _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    _page("old-page", _OLD_EDIT),
                    _page("cutoff-page", "2024-01-02T03:04:05.000Z"),
                    undated_page,
                    _page("new-page", _NEW_EDIT),
                ],
                "next_cursor": None,
                "has_more": False,
            }
        ],
    )
    _install_fake_block_api(monkeypatch, connector)
    checkpoint = SyncCheckpoint(
        connector_name="notion-test",
        last_sync=_CUTOFF,
    )

    documents = list(connector.fetch(_config(database_id), checkpoint))

    assert [document.source_id for document in documents] == [
        "notion:undated-page",
        "notion:new-page",
    ]
    assert documents[0].last_modified is None


def test_notion_page_content_paginates_block_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    page = _page("new-page", _NEW_EDIT)
    page["url"] = "https://www.notion.so/new-page"
    _install_fake_api(
        monkeypatch,
        connector,
        [{"results": [page], "next_cursor": None, "has_more": False}],
    )
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    {
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [
                                {"plain_text": "First "},
                                {"plain_text": "block"},
                            ]
                        },
                    }
                ],
                "next_cursor": "block-cursor",
                "has_more": True,
            },
            {
                "results": [
                    {
                        "type": "paragraph",
                        "paragraph": {"rich_text": [{"plain_text": "Second block"}]},
                    }
                ],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )

    docs = list(connector.fetch(_config()))

    assert len(docs) == 1
    assert docs[0].content == "First block\nSecond block"
    assert docs[0].source_id == "notion:new-page"
    assert docs[0].metadata == {
        "page_id": "new-page",
        "created_time": "2023-12-01T00:00:00.000Z",
        "last_edited_time": _NEW_EDIT,
    }
    assert "start_cursor" not in block_calls[0][1]
    assert block_calls[1][1]["start_cursor"] == "block-cursor"
    assert all(url.endswith("/blocks/new-page/children") for url, _ in block_calls)


def test_repeated_search_cursor_stops_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    search_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("new-page", _NEW_EDIT)],
                "next_cursor": "repeated-search-cursor",
                "has_more": True,
            },
            {
                "results": [_page("second-page", _NEW_EDIT)],
                "next_cursor": "distinct-search-cursor",
                "has_more": True,
            },
            {
                "results": [],
                "next_cursor": "repeated-search-cursor",
                "has_more": True,
            },
        ],
    )
    _install_fake_block_api(monkeypatch, connector)

    documents = list(connector.fetch(_config()))

    assert [document.source_id for document in documents] == [
        "notion:new-page",
        "notion:second-page",
    ]
    assert len(search_calls) == 3
    assert "start_cursor" not in search_calls[0][1]
    assert search_calls[1][1]["start_cursor"] == "repeated-search-cursor"
    assert search_calls[2][1]["start_cursor"] == "distinct-search-cursor"


def test_repeated_database_cursor_stops_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    database_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("new-page", _NEW_EDIT)],
                "next_cursor": "repeated-database-cursor",
                "has_more": True,
            },
            {
                "results": [_page("second-page", _NEW_EDIT)],
                "next_cursor": "distinct-database-cursor",
                "has_more": True,
            },
            {
                "results": [],
                "next_cursor": "repeated-database-cursor",
                "has_more": True,
            },
        ],
    )
    _install_fake_block_api(monkeypatch, connector)

    documents = list(connector.fetch(_config("database-id")))

    assert [document.source_id for document in documents] == [
        "notion:new-page",
        "notion:second-page",
    ]
    assert len(database_calls) == 3
    assert "start_cursor" not in database_calls[0][1]
    assert database_calls[1][1]["start_cursor"] == "repeated-database-cursor"
    assert database_calls[2][1]["start_cursor"] == "distinct-database-cursor"


def test_repeated_block_child_cursor_stops_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("new-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            }
        ],
    )
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    {
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [{"plain_text": "First block"}],
                        },
                    }
                ],
                "next_cursor": "repeated-block-cursor",
                "has_more": True,
            },
            {
                "results": [
                    {
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [{"plain_text": "Second block"}],
                        },
                    }
                ],
                "next_cursor": "distinct-block-cursor",
                "has_more": True,
            },
            {
                "results": [],
                "next_cursor": "repeated-block-cursor",
                "has_more": True,
            },
        ],
    )

    documents = list(connector.fetch(_config()))

    assert len(documents) == 1
    assert documents[0].content == "First block\nSecond block"
    assert len(block_calls) == 3
    assert "start_cursor" not in block_calls[0][1]
    assert block_calls[1][1]["start_cursor"] == "repeated-block-cursor"
    assert block_calls[2][1]["start_cursor"] == "distinct-block-cursor"


def test_notion_block_content_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("new-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            }
        ],
    )

    def fail_block_fetch(url: str, token: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("block fetch failed")

    monkeypatch.setattr(connector, "_api_get", fail_block_fetch)

    with pytest.raises(RuntimeError, match="block fetch failed"):
        list(connector.fetch(_config()))


@pytest.mark.parametrize("database_id", [None, "database-id"])
def test_notion_default_pagination_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
    database_id: str | None,
) -> None:
    connector = NotionConnector()
    responses = [
        {
            "results": [],
            "next_cursor": f"cursor-{index}",
            "has_more": True,
        }
        for index in range(_DEFAULT_MAX_PAGES)
    ]
    responses.append({"results": [], "next_cursor": None, "has_more": False})
    api_calls = _install_fake_api(monkeypatch, connector, responses)

    documents = list(connector.fetch(_config(database_id)))

    assert documents == []
    assert len(api_calls) == _DEFAULT_MAX_PAGES
    assert api_calls[-1][1]["start_cursor"] == f"cursor-{_DEFAULT_MAX_PAGES - 2}"


def test_notion_default_pagination_bounds_block_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("new-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            }
        ],
    )
    responses = [
        {
            "results": [
                {
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [{"plain_text": f"Block {index}"}],
                    },
                }
            ],
            "next_cursor": f"block-cursor-{index}",
            "has_more": True,
        }
        for index in range(_DEFAULT_MAX_PAGES)
    ]
    responses.append(
        {
            "results": [
                {
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": [{"plain_text": "Beyond the default"}],
                    },
                }
            ],
            "next_cursor": None,
            "has_more": False,
        }
    )
    block_calls = _install_fake_block_api(monkeypatch, connector, responses)

    documents = list(connector.fetch(_config()))

    assert len(documents) == 1
    assert documents[0].content == "\n".join(
        f"Block {index}" for index in range(_DEFAULT_MAX_PAGES)
    )
    assert len(block_calls) == _DEFAULT_MAX_PAGES
    assert block_calls[-1][1]["start_cursor"] == (f"block-cursor-{_DEFAULT_MAX_PAGES - 2}")


def test_notion_search_respects_max_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    search_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    _page("first-page", _NEW_EDIT),
                    _page("also-first-page", _NEW_EDIT),
                ],
                "next_cursor": "second-search-page",
                "has_more": True,
            },
            {
                "results": [_page("second-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )
    _install_fake_block_api(monkeypatch, connector)

    documents = list(connector.fetch(_config(max_pages=1)))

    assert [document.source_id for document in documents] == [
        "notion:first-page",
        "notion:also-first-page",
    ]
    assert len(search_calls) == 1
    assert "start_cursor" not in search_calls[0][1]


def test_notion_database_query_respects_max_pages_with_empty_result_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    database_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [],
                "next_cursor": "second-database-page",
                "has_more": True,
            },
            {
                "results": [_page("second-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )
    _install_fake_block_api(monkeypatch, connector)

    documents = list(connector.fetch(_config("database-id", max_pages=1)))

    assert documents == []
    assert len(database_calls) == 1
    assert "start_cursor" not in database_calls[0][1]


def test_notion_block_children_respect_max_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [_page("new-page", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            }
        ],
    )
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    {
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [{"plain_text": "First block"}],
                        },
                    }
                ],
                "next_cursor": "second-block-page",
                "has_more": True,
            },
            {
                "results": [
                    {
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [{"plain_text": "Second block"}],
                        },
                    }
                ],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )

    documents = list(connector.fetch(_config(max_pages=1)))

    assert len(documents) == 1
    assert documents[0].content == "First block"
    assert len(block_calls) == 1
    assert "start_cursor" not in block_calls[0][1]


def test_block_content_checkpoint_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    checkpoint = SyncCheckpoint(connector_name="notion-test")
    page = _page("page-id", _NEW_EDIT)
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [
            _block_response("one", "block-cursor", True),
            _block_response("two"),
        ],
    )

    assert connector._page_to_doc(page, "token", 1, checkpoint) is None
    assert checkpoint.metadata == {
        "block_page_id": "page-id",
        "block_next_cursor": "block-cursor",
        "block_text": "one",
    }

    document = connector._page_to_doc(page, "token", 1, checkpoint)

    assert document is not None
    assert document.content == "one\ntwo"
    assert [params for _, params in block_calls] == [
        {},
        {"start_cursor": "block-cursor"},
    ]
    assert all(
        checkpoint.metadata[key] is None
        for key in ("block_page_id", "block_next_cursor", "block_text")
    )


def test_block_content_checkpoint_preserves_opaque_text_and_other_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    page = _page("page-id", _NEW_EDIT)
    checkpoint = SyncCheckpoint(
        connector_name="notion-test",
        metadata={
            "block_page_id": "page-id",
            "block_next_cursor": "saved-cursor",
            "block_text": "one\n\nthree",
        },
    )
    block_calls = _install_fake_block_api(
        monkeypatch, connector, [_block_response("four")]
    )

    document = connector._page_to_doc(page, "token", 1, checkpoint)

    assert document is not None
    assert document.content == "one\n\nthree\nfour"
    assert block_calls[0][1] == {"start_cursor": "saved-cursor"}

    checkpoint.metadata.update(
        {
            "block_page_id": "other-page",
            "block_next_cursor": "other-cursor",
            "block_text": "other text",
        }
    )
    other_calls = _install_fake_block_api(
        monkeypatch, connector, [_block_response("new text")]
    )

    other_document = connector._page_to_doc(page, "token", 1, checkpoint)

    assert other_document is not None
    assert other_document.content == "new text"
    assert other_calls[0][1] == {}
    assert checkpoint.metadata["block_next_cursor"] == "other-cursor"
    assert checkpoint.metadata["block_text"] == "other text"


def test_block_content_checkpoint_repeated_cursor_clears_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    checkpoint = SyncCheckpoint(
        connector_name="notion-test",
        metadata={
            "block_page_id": "page-id",
            "block_next_cursor": "used-cursor",
            "block_text": "one",
        },
    )
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [_block_response("two", "used-cursor", True)],
    )

    document = connector._page_to_doc(
        _page("page-id", _NEW_EDIT), "token", 1, checkpoint
    )

    assert document is not None
    assert document.content == "one\ntwo"
    assert len(block_calls) == 1
    assert all(
        checkpoint.metadata[key] is None
        for key in ("block_page_id", "block_next_cursor", "block_text")
    )


def test_block_content_checkpoint_ignores_malformed_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    checkpoint = SyncCheckpoint(connector_name="notion-test")
    checkpoint.metadata = {
        "block_page_id": "page-id",
        "block_next_cursor": {"not": "a cursor"},
        "block_text": ["not", "text"],
    }
    block_calls = _install_fake_block_api(
        monkeypatch, connector, [_block_response("fresh")]
    )

    document = connector._page_to_doc(
        _page("page-id", _NEW_EDIT), "token", 1, checkpoint
    )

    assert document is not None
    assert document.content == "fresh"
    assert block_calls[0][1] == {}
    assert all(
        checkpoint.metadata[key] is None
        for key in ("block_page_id", "block_next_cursor", "block_text")
    )


def test_capped_block_children_resume_from_saved_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    result_page = {
        "results": [
            _page("first-page", _NEW_EDIT),
            _page("capped-page", _NEW_EDIT),
            _page("later-page", _NEW_EDIT),
        ],
        "next_cursor": "next-search-page",
        "has_more": True,
    }
    search_calls = _install_fake_api(monkeypatch, connector, [result_page, result_page])
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [
            _block_response("first"),
            _block_response("one", "block-cursor", True),
            _block_response("first"),
            _block_response("two", "block-cursor", True),
            _block_response("later"),
        ],
    )
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    config = _config(max_pages=1)
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)

    _assert_capped_search_first_run(first, ingested, store)

    second = runner.run(connector, config, ingest=ingested.append)

    _assert_capped_search_second_run(second, ingested, search_calls, block_calls)
    state = store.get("notion-test")
    assert state is not None
    assert state.checkpoint_json["search_next_cursor"] == "next-search-page"
    assert all(
        state.checkpoint_json[key] is None
        for key in ("block_page_id", "block_next_cursor", "block_text")
    )


def _assert_capped_database_first_run(
    first: Any,
    ingested: list[Any],
    store: InMemorySyncStateStore,
    database_calls: list[Any],
) -> None:
    state = store.get("notion-test")
    assert state is not None
    assert (
        first.status,
        first.docs_synced,
        [document.content for document in ingested],
        state.checkpoint_json["database_next_cursor"],
        state.checkpoint_json["block_page_id"],
        state.checkpoint_json["block_next_cursor"],
        state.checkpoint_json["block_text"],
        "start_cursor" in database_calls[0][1],
    ) == ("ok", 1, ["first"], None, "capped-page", "block-cursor", "one\ntwo", False)


def _assert_capped_database_second_run(
    second: Any,
    ingested: list[Any],
    store: InMemorySyncStateStore,
    database_calls: list[Any],
    block_calls: list[Any],
) -> None:
    state = store.get("notion-test")
    assert state is not None
    assert (
        second.status,
        second.docs_synced,
        second.docs_skipped_dup,
        [document.content for document in ingested],
        state.checkpoint_json["database_next_cursor"],
        state.checkpoint_json["block_page_id"],
        state.checkpoint_json["block_next_cursor"],
        [call[1].get("start_cursor") for call in database_calls[:3]],
        block_calls[4][1],
    ) == (
        "ok",
        2,
        1,
        ["first", "one\ntwo\nthree", "later"],
        "database-page-b",
        "second-capped-page",
        "second-block-cursor",
        [None, None, "database-page-b"],
        {"start_cursor": "block-cursor"},
    )


def _assert_capped_database_third_run(
    third: Any,
    ingested: list[Any],
    store: InMemorySyncStateStore,
    database_calls: list[Any],
    block_calls: list[Any],
) -> None:
    state = store.get("notion-test")
    assert state is not None
    source_ids = [document.source_id for document in ingested]
    assert (
        third.status,
        third.docs_synced,
        [document.content for document in ingested],
        len(source_ids),
        len(set(source_ids)),
        state.checkpoint_json["database_next_cursor"],
        [call[1].get("start_cursor") for call in database_calls],
        block_calls[8][1],
        tuple(
            state.checkpoint_json[key]
            for key in ("block_page_id", "block_next_cursor", "block_text")
        ),
    ) == (
        "ok",
        2,
        ["first", "one\ntwo\nthree", "later", "four\nfive\nsix", "final"],
        5,
        5,
        None,
        [None, None, "database-page-b", "database-page-b", "database-page-c"],
        {"start_cursor": "second-block-cursor"},
        (None, None, None),
    )


def test_capped_database_block_children_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    first_result_page = {
        "results": [
            _page("first-page", _NEW_EDIT),
            _page("capped-page", _NEW_EDIT),
            _page("later-page", _NEW_EDIT),
        ],
        "next_cursor": "database-page-b",
        "has_more": True,
    }
    second_result_page = {
        "results": [
            _page("second-capped-page", _NEW_EDIT),
            _page("final-page", _NEW_EDIT),
        ],
        "next_cursor": "database-page-c",
        "has_more": True,
    }
    database_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            first_result_page,
            first_result_page,
            second_result_page,
            second_result_page,
            {"results": [], "next_cursor": None, "has_more": False},
        ],
    )
    block_calls = _install_fake_block_api(
        monkeypatch,
        connector,
        [
            _block_response("first"),
            _block_response("one", "block-middle", True),
            _block_response("two", "block-cursor", True),
            _block_response("first"),
            _block_response("three"),
            _block_response("later"),
            _block_response("four", "second-block-middle", True),
            _block_response("five", "second-block-cursor", True),
            _block_response("six"),
            _block_response("final"),
        ],
    )
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    config = _config(database_id="database-id", max_pages=2)
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)

    _assert_capped_database_first_run(first, ingested, store, database_calls)

    second = runner.run(connector, config, ingest=ingested.append)

    _assert_capped_database_second_run(second, ingested, store, database_calls, block_calls)

    third = runner.run(connector, config, ingest=ingested.append)

    _assert_capped_database_third_run(third, ingested, store, database_calls, block_calls)


@pytest.mark.parametrize("database_id", [None, "database-id"])
def test_notion_max_pages_counts_pages_not_result_batches(
    monkeypatch: pytest.MonkeyPatch,
    database_id: str | None,
) -> None:
    connector = NotionConnector()
    api_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    _page("page-1", _NEW_EDIT),
                    _page("page-2", _NEW_EDIT),
                    _page("page-3", _NEW_EDIT),
                ],
                "next_cursor": "next-result-batch",
                "has_more": True,
            },
            {
                "results": [_page("page-4", _NEW_EDIT)],
                "next_cursor": "third-result-batch",
                "has_more": True,
            },
            {
                "results": [_page("page-5", _NEW_EDIT)],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )
    block_calls = _install_fake_block_api(monkeypatch, connector)

    docs = list(connector.fetch(_config(database_id=database_id, max_pages=2)))

    assert [doc.source_id for doc in docs] == [
        "notion:page-1",
        "notion:page-2",
        "notion:page-3",
        "notion:page-4",
    ]
    assert len(api_calls) == 2
    assert [url for url, _ in block_calls] == [
        "https://api.notion.com/v1/blocks/page-1/children",
        "https://api.notion.com/v1/blocks/page-2/children",
        "https://api.notion.com/v1/blocks/page-3/children",
        "https://api.notion.com/v1/blocks/page-4/children",
    ]


def test_notion_capped_sync_resumes_pending_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = NotionConnector()
    now = datetime.now(timezone.utc)
    old_page = _page("old-page", (now - timedelta(days=1)).isoformat())
    search_calls = _install_fake_api(
        monkeypatch,
        connector,
        [
            {
                "results": [
                    _page("new-page", (now - timedelta(minutes=1)).isoformat())
                ],
                "next_cursor": "pending-search-page",
                "has_more": True,
            },
            {
                "results": [old_page],
                "next_cursor": None,
                "has_more": False,
            },
            {
                "results": [
                    old_page,
                    _page("later-page", (now + timedelta(minutes=1)).isoformat()),
                ],
                "next_cursor": None,
                "has_more": False,
            },
        ],
    )
    _install_fake_block_api(monkeypatch, connector)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    config = _config(max_pages=1)
    ingested = []

    first = runner.run(connector, config, ingest=ingested.append)

    state = store.get("notion-test")
    assert state is not None
    assert (
        first.status,
        ingested[0].source_id,
        state.checkpoint_json["search_next_cursor"],
    ) == ("ok", "notion:new-page", "pending-search-page")

    second = runner.run(connector, config, ingest=ingested.append)

    state = store.get("notion-test")
    assert state is not None
    assert (
        second.status,
        (ingested[0].source_id, ingested[1].source_id),
        search_calls[1][1].get("start_cursor"),
        "sort" in search_calls[1][1],
        state.checkpoint_json["search_next_cursor"],
    ) == (
        "ok",
        ("notion:new-page", "notion:old-page"),
        "pending-search-page",
        False,
        None,
    )

    third = runner.run(connector, config, ingest=ingested.append)

    source_ids = [document.source_id for document in ingested]
    state = store.get("notion-test")
    assert state is not None
    assert (
        third.status,
        source_ids,
        source_ids.count("notion:old-page"),
        "start_cursor" in search_calls[2][1],
        search_calls[2][1]["sort"]["timestamp"],
        state.checkpoint_json["search_next_cursor"],
    ) == (
        "ok",
        ["notion:new-page", "notion:old-page", "notion:later-page"],
        1,
        False,
        "last_edited_time",
        None,
    )


class _EditedWorkspace:
    """Four pages, one per result page, newest edit first, like the API."""

    def __init__(self, start: datetime) -> None:
        self.edited = {f"p{i}": start - timedelta(days=i) for i in range(1, 5)}

    def post(self, _url: str, _token: str, body: dict[str, Any]) -> dict[str, Any]:
        order = sorted(self.edited, key=lambda page: self.edited[page], reverse=True)
        at = order.index(body["start_cursor"]) if body.get("start_cursor") else 0
        following = order[at + 1] if at + 1 < len(order) else None
        return {
            "results": [_page(order[at], self.edited[order[at]].isoformat())],
            "has_more": following is not None,
            "next_cursor": following,
        }

    def get(self, url: str, _token: str, _params: dict[str, Any]) -> dict[str, Any]:
        page = url.split("/")[-2]
        return _block_response(f"{page} {self.edited[page].isoformat()}")


@pytest.mark.parametrize("database_id", [None, "database-1"], ids=["search", "database"])
def test_edit_between_a_capped_run_and_its_resume_is_synced(
    monkeypatch: pytest.MonkeyPatch, database_id: str | None
) -> None:
    now = {"at": _CUTOFF}

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return now["at"].astimezone(tz)

    monkeypatch.setattr("umrs.connectors.sync_runner.datetime", _Clock)
    monkeypatch.setattr("umrs.connectors.notion.datetime", _Clock, raising=False)
    workspace = _EditedWorkspace(_CUTOFF)
    connector = NotionConnector()
    monkeypatch.setattr(connector, "_api_post", workspace.post)
    monkeypatch.setattr(connector, "_api_get", workspace.get)
    runner = ConnectorSyncRunner(InMemorySyncStateStore())

    def sync(hour: int) -> list[str]:
        now["at"] = _CUTOFF + timedelta(hours=hour)
        found: list[str] = []
        report = runner.run(
            connector,
            _config(database_id=database_id, max_pages=2),
            ingest=lambda doc: found.append(doc.source_id),
        )
        assert report.status == "ok", report.error
        return found

    assert sync(1) == ["notion:p1", "notion:p2"]
    workspace.edited["p1"] = _CUTOFF + timedelta(hours=1, minutes=30)
    resumed = sync(2)
    assert "notion:p4" in resumed
    assert sync(3) == ["notion:p1"]
    assert sync(4) == []
