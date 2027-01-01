"""Slack incremental cursor ordering and durable checkpoint reuse tests."""

from __future__ import annotations

import io
import json
import urllib.request
from copy import deepcopy

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, Document, SyncCheckpoint
from umrs.connectors.slack import SlackConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore, SyncStateRecord


def _config() -> ConnectorConfig:
    return ConnectorConfig(
        connector_type=ConnectorType.SLACK,
        name="slack-test",
        credentials={"bot_token": ""},
        settings={"channels": ["C1", "C2"], "include_threads": True},
    )


def _json_response(payload):
    return io.BytesIO(json.dumps(payload).encode())


def _history_messages(channel_id):
    return [
        {
            "ts": f"170000000{offset}.00000{offset}",
            "user": f"u{4 - offset}",
            "text": f"{channel_id} {text}",
        }
        for offset, text in ((3, "first"), (2, "second"), (1, "third"))
    ]


def _history_api_get(url, _token, params, calls):
    assert url.endswith("/conversations.history")
    calls.append(dict(params))
    if params.get("cursor"):
        return {"messages": [], "has_more": False}
    return {
        "messages": _history_messages(params["channel"]),
        "has_more": True,
        "response_metadata": {"next_cursor": "next-history"},
    }


def test_list_channels_follows_response_metadata_next_cursor(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings["channels"] = []
    calls = []

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.list":
            if "cursor" not in params:
                return {
                    "channels": [
                        {"id": "C1", "is_member": True},
                        {"id": "C0", "is_member": False},
                    ],
                    "response_metadata": {"next_cursor": "next-channels"},
                }
            assert params["cursor"] == "next-channels"
            return {"channels": [{"id": "C2", "is_member": True}]}

        channel_id = params["channel"]
        return {
            "messages": [
                {
                    "ts": f"170000000{channel_id[-1]}.000001",
                    "user": "u1",
                    "text": f"{channel_id} message",
                }
            ]
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)

    documents = list(connector.fetch(config))

    assert [doc.content for doc in documents] == ["C1 message", "C2 message"]
    assert calls == [
        (
            "conversations.list",
            {"types": "public_channel,private_channel", "limit": "200"},
        ),
        (
            "conversations.list",
            {
                "types": "public_channel,private_channel",
                "limit": "200",
                "cursor": "next-channels",
            },
        ),
        ("conversations.history", {"channel": "C1", "limit": "100"}),
        ("conversations.history", {"channel": "C2", "limit": "100"}),
    ]


@pytest.mark.parametrize("next_cursor", ["", "next-channels"])
def test_list_channels_stops_on_empty_or_repeated_cursor(monkeypatch, next_cursor):
    connector = SlackConnector()
    calls = []

    def _api_get(_url, _token, params):
        calls.append(dict(params))
        if len(calls) == 1:
            return {
                "channels": [{"id": "C1", "is_member": True}],
                "response_metadata": {"next_cursor": "next-channels"},
            }
        return {
            "channels": [{"id": "C2", "is_member": True}],
            "response_metadata": {"next_cursor": next_cursor},
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)

    assert connector._list_channels("") == ["C1", "C2"]
    assert len(calls) == 2


def test_slack_max_channels_stops_discovery(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=[], max_channels=2)
    calls = []

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.list":
            assert "cursor" not in params, "channel page requested after cutoff"
            return {
                "channels": [
                    {"id": "C1", "is_member": True},
                    {"id": "C2", "is_member": True},
                    {"id": "C3", "is_member": True},
                ],
                "response_metadata": {"next_cursor": "next-channels"},
            }
        return {"messages": []}

    monkeypatch.setattr(connector, "_api_get", _api_get)

    assert list(connector.fetch(config)) == []
    assert calls == [
        (
            "conversations.list",
            {"types": "public_channel,private_channel", "limit": "200"},
        ),
        ("conversations.history", {"channel": "C1", "limit": "100"}),
        ("conversations.history", {"channel": "C2", "limit": "100"}),
    ]


def test_slack_max_channels_does_not_limit_explicit_channels(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings["max_channels"] = 1
    calls = []

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        assert endpoint == "conversations.history"
        calls.append(params["channel"])
        return {"messages": []}

    monkeypatch.setattr(connector, "_api_get", _api_get)

    assert list(connector.fetch(config)) == []
    assert calls == ["C1", "C2"]


def test_slack_channel_discovery_has_finite_default(monkeypatch):
    connector = SlackConnector()
    calls = []

    def _api_get(_url, _token, params):
        calls.append(dict(params))
        page = len(calls)
        if page > 5:
            pytest.fail("channel page requested after default cutoff")
        return {
            "channels": [
                {"id": f"C{index}", "is_member": True}
                for index in range((page - 1) * 200, page * 200)
            ],
            "response_metadata": {"next_cursor": f"next-{page}"},
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)

    channels = connector._list_channels("")

    assert len(channels) == 1000
    assert [params.get("cursor") for params in calls] == [
        None,
        "next-1",
        "next-2",
        "next-3",
        "next-4",
    ]


@pytest.mark.parametrize("max_channels", [0, -1, 1.5, "2", True])
def test_slack_max_channels_rejects_invalid_overrides(monkeypatch, max_channels):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=[], max_channels=max_channels)

    def _api_get(*_args):
        pytest.fail("invalid max_channels reached the Slack API")

    monkeypatch.setattr(connector, "_api_get", _api_get)

    with pytest.raises(ValueError, match="max_channels must be a positive integer"):
        list(connector.fetch(config))
    assert "max_channels must be a positive integer" in connector.validate_config(
        config
    )


def test_slack_channel_page_api_error_is_not_an_empty_sync(monkeypatch):
    def urlopen(request, timeout):
        assert request.full_url.startswith("https://slack.com/api/conversations.list?")
        if "cursor=next-channels" in request.full_url:
            return _json_response({"ok": False, "error": "ratelimited"})
        return _json_response(
            {
                "ok": True,
                "channels": [{"id": "C1", "is_member": True}],
                "response_metadata": {"next_cursor": "next-channels"},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    config = _config()
    config.settings["channels"] = []

    with pytest.raises(RuntimeError, match="ratelimited") as exc_info:
        list(SlackConnector().fetch(config))

    assert str(exc_info.value) == "Slack API error: ratelimited"


def test_slack_api_error_is_not_an_empty_sync(monkeypatch):
    def urlopen(request, timeout):
        assert request.full_url.startswith("https://slack.com/api/conversations.history?")
        return _json_response(
            {"ok": False, "error": "ratelimited", "detail": "private response detail"}
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="ratelimited") as exc_info:
        list(SlackConnector().fetch(_config()))

    assert str(exc_info.value) == "Slack API error: ratelimited"


def test_slack_thread_reply_api_error_is_not_an_empty_sync(monkeypatch):
    def urlopen(request, timeout):
        if request.full_url.startswith("https://slack.com/api/conversations.history?"):
            return _json_response(
                {
                    "ok": True,
                    "messages": [
                        {
                            "ts": _PARENT_TS,
                            "thread_ts": _PARENT_TS,
                            "reply_count": 1,
                            "text": "root",
                        }
                    ],
                    "has_more": False,
                }
            )
        assert request.full_url.startswith("https://slack.com/api/conversations.replies?")
        return _json_response(
            {"ok": False, "error": "ratelimited", "detail": "private response detail"}
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="ratelimited") as exc_info:
        list(SlackConnector().fetch(_config()))

    assert str(exc_info.value) == "Slack API error: ratelimited"


def test_slack_max_messages_stops_history_pagination(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings["channels"] = ["C1"]
    config.settings["max_messages"] = 1
    calls = []

    def _api_get(url, _token, params):
        return _history_api_get(url, _token, params, calls)

    monkeypatch.setattr(connector, "_api_get", _api_get)

    assert [doc.content for doc in connector.fetch(config)] == ["C1 first"]
    assert calls == [{"channel": "C1", "limit": "100"}]

    config.settings["channels"] = ["C1", "C2"]
    config.settings["max_messages"] = 1
    calls.clear()

    assert [doc.content for doc in connector.fetch(config)] == ["C1 first", "C2 first"]
    assert calls == [
        {"channel": "C1", "limit": "100"},
        {"channel": "C2", "limit": "100"},
    ]


def _fake_capped_history_api(pages, calls):
    def _api_get(url, _token, params):
        assert url.endswith("/conversations.history")
        calls.append(dict(params))
        return pages[params.get("cursor") or params.get("oldest") or ""]

    return _api_get


def _run_capped_sync(runner, connector, config, ingested):
    return runner.run(connector, config, ingest=ingested.append)


def _assert_capped_resume_state(store, config, cursor, oldest):
    saved = store.get(config.name)
    assert saved.checkpoint_json["history_cursor"] == cursor
    assert saved.checkpoint_json["history_oldest"] == oldest


def _assert_capped_resume_run(runner, connector, config, ingested):
    result = _run_capped_sync(runner, connector, config, ingested)
    assert result.docs_synced == 1


def test_slack_capped_sync_resumes_history_cursor(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=False, max_messages=1)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    initial_oldest = "1699999999.000000"
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=config.connector_type.value,
            cursor=initial_oldest,
        )
    )
    calls = []
    ingested = []
    pages = {
        initial_oldest: {
            "messages": [{"ts": "1700000003.000003", "user": "u3", "text": "newest"}],
            "has_more": True,
            "response_metadata": {"next_cursor": "history-page-2"},
        },
        "history-page-2": {
            "messages": [{"ts": "1700000002.000002", "user": "u2", "text": "middle"}],
            "has_more": True,
            "response_metadata": {"next_cursor": "history-page-3"},
        },
        "history-page-3": {
            "messages": [{"ts": "1700000001.000001", "user": "u1", "text": "oldest"}],
            "has_more": False,
        },
        "1700000003.000003": {
            "messages": [{"ts": "1700000004.000004", "user": "u4", "text": "new"}],
            "has_more": False,
        },
    }
    monkeypatch.setattr(connector, "_api_get", _fake_capped_history_api(pages, calls))

    _assert_capped_resume_run(runner, connector, config, ingested)
    _assert_capped_resume_state(
        store, config, {"C1": "history-page-2"}, {"C1": initial_oldest}
    )
    _assert_capped_resume_run(runner, connector, config, ingested)
    _assert_capped_resume_state(store, config, {"C1": "history-page-3"}, {"C1": initial_oldest})
    _assert_capped_resume_run(runner, connector, config, ingested)
    _assert_capped_resume_state(store, config, {}, {})
    _assert_capped_resume_run(runner, connector, config, ingested)
    assert [doc.content for doc in ingested] == ["newest", "middle", "oldest", "new"]
    assert calls[1]["cursor"] == "history-page-2"
    assert calls[2]["cursor"] == "history-page-3"
    assert calls[3]["oldest"] == "1700000003.000003"


def test_slack_capped_sync_resumes_partial_history_page(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=False, max_messages=2)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    original_oldest = "100.000000"
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=config.connector_type.value,
            cursor=original_oldest,
        )
    )
    calls = []
    ingested = []
    first_page = {
        "messages": [
            {"ts": "105.000000", "user": "u5", "text": "newest"},
            {"ts": "104.000000", "user": "u4", "text": "second"},
            {"ts": "103.000000", "user": "u3", "text": "third"},
            {"ts": "102.000000", "user": "u2", "text": "fourth"},
        ],
        "has_more": True,
        "response_metadata": {"next_cursor": "history-page-2"},
    }
    pages = {
        original_oldest: first_page,
        "": first_page,
        "history-page-2": {
            "messages": [
                {"ts": "102.000000", "user": "u2", "text": "fourth"},
                {"ts": "101.000000", "user": "u1", "text": "oldest"},
            ],
            "has_more": False,
        },
    }
    monkeypatch.setattr(connector, "_api_get", _fake_capped_history_api(pages, calls))

    for _ in range(3):
        runner.run(connector, config, ingest=ingested.append)

    assert [doc.content for doc in ingested] == [
        "newest",
        "second",
        "third",
        "fourth",
        "oldest",
    ]
    assert calls == [
        {"channel": "C1", "limit": "100", "oldest": original_oldest},
        {"channel": "C1", "limit": "100", "oldest": original_oldest},
        {
            "channel": "C1",
            "limit": "100",
            "oldest": original_oldest,
            "cursor": "history-page-2",
        },
    ]


@pytest.mark.parametrize(
    ("metadata", "expected_offset"),
    [
        ({"history_offset": {"C1": "bad"}}, 0),
        ({"history_offset": {"C1": True}}, 0),
        ({"history_offset": {"C1": -1}}, 0),
        ({"history_offset": {"C1": 99}}, 0),
        (
            {
                "history_cursor": {"C1": "other-page"},
                "history_oldest": {"C1": "100.000000"},
                "history_offset": {"C1": 1},
            },
            1,
        ),
        (
            {
                "history_cursor": {"C1": "other-page"},
                "history_oldest": {"C1": "different-oldest"},
                "history_offset": {"C1": 1},
            },
            1,
        ),
        (
            {
                "history_cursor": {"C1": ""},
                "history_oldest": {"C1": "100.000000"},
                "history_offset": {"C1": 1},
            },
            1,
        ),
        (
            {
                "history_oldest": {"C1": "different-oldest"},
                "history_offset": {"C1": 1},
            },
            0,
        ),
        ({"history_oldest": {"C1": "100.000000"}, "history_offset": {"C1": 1}}, 0),
        (
            {
                "history_cursor": {"C1": 123},
                "history_oldest": {"C1": "100.000000"},
                "history_offset": {"C1": 1},
            },
            0,
        ),
        (
            {
                "history_cursor": {"C1": ""},
                "history_oldest": {"C1": None},
                "history_offset": {"C1": 1},
            },
            0,
        ),
    ],
)
def test_slack_history_offset_requires_matching_page_position(
    monkeypatch, metadata, expected_offset
):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=False, max_messages=1)
    checkpoint = SyncCheckpoint(
        connector_name=config.name,
        cursor="100.000000",
        metadata=metadata,
    )
    calls = []
    page = {
        "messages": [
            {"ts": "102.000000", "user": "u2", "text": "newest"},
            {"ts": "101.000000", "user": "u1", "text": "oldest"},
        ],
        "has_more": False,
    }
    pages = {
        "": page,
        "100.000000": page,
        "different-oldest": page,
        "other-page": page,
    }
    monkeypatch.setattr(connector, "_api_get", _fake_capped_history_api(pages, calls))

    documents = list(connector.fetch(config, checkpoint))

    assert documents[0].content == ("oldest" if expected_offset else "newest")
    assert checkpoint.metadata["history_offset"] == (
        {} if expected_offset else {"C1": 1}
    )


def test_slack_threaded_fetch_ignores_non_threaded_history_offset(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=2)
    checkpoint = SyncCheckpoint(
        connector_name=config.name,
        cursor="100.000000",
        metadata={
            "history_cursor": {"C1": ""},
            "history_oldest": {"C1": "100.000000"},
            "history_offset": {"C1": 1},
        },
    )
    parent = {
        "ts": "102.000000",
        "thread_ts": "102.000000",
        "reply_count": 1,
        "user": "u1",
        "text": "root",
    }
    reply = {"ts": "103.000000", "user": "u2", "text": "reply"}
    calls = []

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.replies":
            return {"messages": [parent, reply], "has_more": False}
        return {
            "messages": [parent, {"ts": "101.000000", "user": "u3", "text": "older"}],
            "has_more": False,
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)

    documents = list(connector.fetch(config, checkpoint))

    assert [doc.content for doc in documents] == ["root", "reply"]
    assert calls[0][0] == "conversations.history"
    assert calls[1][0] == "conversations.replies"
    assert checkpoint.metadata["history_offset"] == {}


def test_slack_repeated_history_cursor_preserves_resume_position(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=False, max_messages=0)
    checkpoint = SyncCheckpoint(
        connector_name=config.name,
        cursor="1700000003.000003",
        metadata={
            "history_cursor": {"C1": "history-page-2"},
            "history_oldest": {"C1": "1699999999.000000"},
        },
    )
    calls = []
    pages = {
        "history-page-2": {
            "messages": [{"ts": "1700000002.000002", "user": "u2", "text": "middle"}],
            "has_more": True,
            "response_metadata": {"next_cursor": "history-page-2"},
        }
    }
    monkeypatch.setattr(connector, "_api_get", _fake_capped_history_api(pages, calls))

    assert len(list(connector.fetch(config, checkpoint))) == 1
    assert len(calls) == 1
    assert (
        checkpoint.metadata["history_cursor"],
        checkpoint.metadata["history_oldest"],
    ) == ({"C1": "history-page-2"}, {"C1": "1699999999.000000"})

    pages["history-page-2"] = {
        "messages": [{"ts": "1700000002.000002", "user": "u2", "text": "middle"}],
        "has_more": True,
    }
    assert len(list(connector.fetch(config, checkpoint))) == 1
    assert checkpoint.metadata["history_oldest"] == {"C1": "1699999999.000000"}

    pages["history-page-2"] = {
        "messages": [{"ts": "1700000001.000001", "user": "u1", "text": "oldest"}],
        "has_more": False,
    }
    assert len(list(connector.fetch(config, checkpoint))) == 1
    assert checkpoint.metadata["history_cursor"] == {}
    assert checkpoint.metadata["history_oldest"] == {}


def test_slack_capped_sync_replays_failed_ingestion(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=False, max_messages=2)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    initial_oldest = "1699999999.000000"
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=config.connector_type.value,
            cursor=initial_oldest,
        )
    )
    calls = []
    ingested = []
    newest_ts = "1700000003.000003"
    pages = {
        initial_oldest: {
            "messages": [
                {"ts": newest_ts, "user": "u3", "text": "newest"},
                {"ts": "1700000002.000002", "user": "u2", "text": "retry me"},
                {"ts": "1700000001.000001", "user": "u1", "text": "successful"},
            ],
            "has_more": True,
            "response_metadata": {"next_cursor": "history-page-2"},
        },
        "history-page-2": {
            "messages": [
                {"ts": "1700000000.000000", "user": "u0", "text": "older"}
            ],
            "has_more": False,
        },
        newest_ts: {"messages": [], "has_more": False},
    }
    monkeypatch.setattr(connector, "_api_get", _fake_capped_history_api(pages, calls))
    failed_once = False

    def _fail_once(document):
        nonlocal failed_once
        if document.content == "retry me" and not failed_once:
            failed_once = True
            raise RuntimeError("ingest failed")
        ingested.append(document)

    failed = runner.run(connector, config, ingest=_fail_once)
    failed_state = store.get(config.name)
    assert failed_state.cursor == initial_oldest
    assert failed_state.checkpoint_json == {}
    retried = runner.run(connector, config, ingest=_fail_once)

    assert (
        failed.docs_synced,
        failed.docs_failed,
        retried.docs_synced,
        retried.docs_skipped_dup,
        len(failed.dead_letters),
        calls[:2],
        store.get(config.name).checkpoint_json["history_retry"]["C1"]["errors"],
    ) == (
        1,
        1,
        1,
        1,
        1,
        [{"channel": "C1", "limit": "100", "oldest": initial_oldest}] * 2,
        1,
    )

    continued = runner.run(connector, config, ingest=_fail_once)
    later = runner.run(connector, config, ingest=_fail_once)

    assert (
        continued.docs_synced,
        later.docs_synced,
        [doc.content for doc in ingested],
        calls[2:],
    ) == (
        2,
        0,
        ["newest", "retry me", "successful", "older"],
        [
            {"channel": "C1", "limit": "100", "oldest": initial_oldest},
            {
                "channel": "C1",
                "limit": "100",
                "oldest": initial_oldest,
                "cursor": "history-page-2",
            },
            {"channel": "C1", "limit": "100", "oldest": newest_ts},
        ],
    )


def test_slack_failed_ingestion_preserves_other_channel_position(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(
        channels=["C1", "C2"], include_threads=False, max_messages=2
    )
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    calls = []
    ingested = []
    pages = {
        ("C1", ""): {
            "messages": [
                {"ts": "103.000000", "user": "u", "text": "C1 new"},
                {"ts": "102.000000", "user": "u", "text": "C1 retry"},
            ],
            "has_more": False,
        },
        ("C2", ""): {
            "messages": [
                {"ts": "203.000000", "user": "u", "text": "C2 new"},
                {"ts": "202.000000", "user": "u", "text": "C2 middle"},
            ],
            "has_more": True,
            "response_metadata": {"next_cursor": "C2-page-2"},
        },
        ("C2", "C2-page-2"): {
            "messages": [{"ts": "201.000000", "user": "u", "text": "C2 old"}],
            "has_more": False,
        },
    }

    def _api_get(url, _token, params):
        assert url.endswith("/conversations.history")
        calls.append(dict(params))
        if params["channel"] == "C1" and params.get("oldest"):
            return {"messages": [], "has_more": False}
        return pages[(params["channel"], params.get("cursor", ""))]

    monkeypatch.setattr(connector, "_api_get", _api_get)
    failed_once = False

    def _fail_once(document):
        nonlocal failed_once
        if document.content == "C1 retry" and not failed_once:
            failed_once = True
            raise RuntimeError("ingest failed")
        ingested.append(document)

    failed = runner.run(connector, config, ingest=_fail_once)
    saved = store.get(config.name)
    assert (failed.docs_failed, saved.cursor, saved.checkpoint_json) == (1, None, {})

    retried = runner.run(connector, config, ingest=_fail_once)
    continued = runner.run(connector, config, ingest=_fail_once)

    assert (retried.docs_failed, continued.docs_failed) == (0, 0)
    assert [doc.content for doc in ingested] == [
        "C1 new",
        "C2 new",
        "C2 middle",
        "C1 retry",
        "C2 old",
    ]
    assert calls[2] == {"channel": "C1", "limit": "100"}
    assert calls[3] == {"channel": "C2", "limit": "100"}
    assert calls[5] == {
        "channel": "C2",
        "limit": "100",
        "cursor": "C2-page-2",
    }


def test_slack_capped_sync_replays_failed_thread_ingestion(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=2)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    _, history_pages, reply_pages = _capped_thread_pages()
    monkeypatch.setattr(
        connector, "_api_get", _fake_capped_thread_api(history_pages, reply_pages, calls)
    )
    failed_once = False

    def _ingest(document):
        nonlocal failed_once
        if document.content == "reply 7" and not failed_once:
            failed_once = True
            raise RuntimeError("ingest failed")
        ingested.append(document)

    _run_capped_sync(runner, connector, config, ingested)
    prior_state = store.get(config.name)
    prior_cursor = prior_state.cursor
    prior_checkpoint = deepcopy(prior_state.checkpoint_json)
    config.settings["max_messages"] = 10
    failed = runner.run(connector, config, ingest=_ingest)
    failed_state = store.get(config.name)
    assert failed_state.cursor == prior_cursor
    assert failed_state.checkpoint_json == prior_checkpoint
    retried = runner.run(connector, config, ingest=_ingest)

    assert (failed.docs_failed, retried.docs_failed, retried.docs_synced) == (1, 0, 1)
    assert [doc.content for doc in ingested] == [
        "parent",
        "reply 6",
        "reply 8",
        "reply 9",
        "older 1",
        "older 2",
        "reply 7",
    ]
    assert any(
        endpoint == "conversations.replies" and params.get("cursor") == "more-replies"
        for endpoint, params in calls
    )


def test_slack_history_resume_positions_are_per_channel(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(include_threads=False, max_messages=1)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=config.connector_type.value,
            cursor="100.000000",
        )
    )
    calls = []

    def _api_get(url, _token, params):
        assert url.endswith("/conversations.history")
        calls.append(dict(params))
        channel = params["channel"]
        cursor = params.get("cursor")
        if cursor:
            return {
                "messages": [
                    {"ts": "101.000000", "user": "u", "text": f"{channel} old"}
                ],
                "has_more": False,
            }
        return {
            "messages": [
                {"ts": "103.000000", "user": "u", "text": f"{channel} new"}
            ],
            "has_more": True,
            "response_metadata": {"next_cursor": f"next-{channel}"},
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)
    runner.run(connector, config, ingest=lambda _doc: None)
    saved = store.get(config.name)
    assert saved.checkpoint_json["history_cursor"] == {
        "C1": "next-C1",
        "C2": "next-C2",
    }
    assert saved.checkpoint_json["history_oldest"] == {
        "C1": "100.000000",
        "C2": "100.000000",
    }

    runner.run(connector, config, ingest=lambda _doc: None)
    assert calls[2]["cursor"] == "next-C1"
    assert calls[2]["oldest"] == "100.000000"
    assert calls[3]["cursor"] == "next-C2"
    assert calls[3]["oldest"] == "100.000000"


def test_slack_legacy_history_cursor_remains_readable(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1", "C2"], include_threads=False)
    checkpoint = SyncCheckpoint(
        connector_name=config.name,
        cursor="newest",
        metadata={"history_cursor": "legacy-cursor", "history_oldest": "original"},
    )
    calls = []

    def _api_get(url, _token, params):
        calls.append(dict(params))
        return {"messages": [], "has_more": False}

    monkeypatch.setattr(connector, "_api_get", _api_get)
    assert list(connector.fetch(config, checkpoint)) == []
    assert calls == [
        {
            "channel": channel,
            "limit": "100",
            "cursor": "legacy-cursor",
            "oldest": "original",
        }
        for channel in ("C1", "C2")
    ]


def test_slack_capped_thread_does_not_advance_history_page(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=3)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    parent = {
        "ts": "1700000003.000003",
        "thread_ts": "1700000003.000003",
        "reply_count": 3,
        "user": "u1",
        "text": "root",
    }
    replies = [
        {"ts": f"170000000{index}.00000{index}", "user": "u", "text": f"reply {index}"}
        for index in (4, 5, 6)
    ]

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.replies":
            return {"messages": [parent, *replies], "has_more": False}
        if params.get("cursor") == "next-history":
            return {"messages": [], "has_more": False}
        return {
            "messages": [parent],
            "has_more": True,
            "response_metadata": {"next_cursor": "next-history"},
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)
    _run_capped_sync(runner, connector, config, ingested)
    saved = store.get(config.name)
    assert (
        saved.checkpoint_json.get("history_cursor", {}),
        saved.checkpoint_json.get("history_oldest", {}),
    ) == ({}, {})
    _run_capped_sync(runner, connector, config, ingested)

    assert [doc.content for doc in ingested[:3]] == ["root", "reply 4", "reply 5"]
    history_calls = [params for endpoint, params in calls if endpoint == "conversations.history"]
    assert "cursor" not in history_calls[1]
    assert history_calls[1]["oldest"] == "1700000005.000005"


def _capped_thread_pages():
    parent = {
        "ts": "105.000000",
        "thread_ts": "105.000000",
        "reply_count": 4,
        "user": "u1",
        "text": "parent",
    }
    replies = [
        {"ts": f"10{index}.000000", "user": "u2", "text": f"reply {index}"}
        for index in range(6, 10)
    ]
    older_messages = [
        {"ts": "104.000000", "user": "u3", "text": "older 1"},
        {"ts": "103.000000", "user": "u4", "text": "older 2"},
    ]
    history_pages = {
        "": {
            "messages": [parent],
            "has_more": True,
            "response_metadata": {"next_cursor": "older-history"},
        },
        "older-history": {"messages": older_messages, "has_more": False},
    }
    reply_pages = {
        "": {
            "messages": [parent, *replies[:2]],
            "has_more": True,
            "response_metadata": {"next_cursor": "more-replies"},
        },
        "more-replies": {
            "messages": replies[2:],
            "has_more": False,
        },
    }

    return parent, history_pages, reply_pages


def _fake_capped_thread_api(history_pages, reply_pages, calls):
    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.history" and params.get("oldest"):
            return {"messages": [], "has_more": False}
        pages = history_pages if endpoint == "conversations.history" else reply_pages
        return pages[params.get("cursor", "")]

    return _api_get


def _run_capped_thread_backlog(runner, connector, config, ingested):
    for expected in (2, 2, 2, 1):
        result = _run_capped_sync(runner, connector, config, ingested)
        assert result.docs_seen == expected
        assert result.docs_synced > 0


def _assert_thread_backlog_complete(store, config):
    saved = store.get(config.name).checkpoint_json
    assert saved["thread_position"] == {}
    assert saved["history_cursor"] == {}
    assert saved["history_oldest"] == {}
    assert saved["history_offset"] == {}


def _assert_thread_backlog_drained(runner, connector, config, ingested, store):
    drained = _run_capped_sync(runner, connector, config, ingested)
    assert drained.docs_seen == 0
    assert [doc.content for doc in ingested].count("parent") == 1
    _assert_thread_backlog_complete(store, config)


def test_slack_capped_sync_resumes_thread_replies(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=2)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    parent, history_pages, reply_pages = _capped_thread_pages()
    monkeypatch.setattr(
        connector, "_api_get", _fake_capped_thread_api(history_pages, reply_pages, calls)
    )

    _run_capped_thread_backlog(runner, connector, config, ingested)

    assert [doc.content for doc in ingested] == [
        "parent",
        "reply 6",
        "reply 7",
        "reply 8",
        "reply 9",
        "older 1",
        "older 2",
    ]
    reply_calls = [params for endpoint, params in calls if endpoint == "conversations.replies"]
    assert reply_calls == [
        {"channel": "C1", "ts": parent["ts"], "limit": "100"},
        {"channel": "C1", "ts": parent["ts"], "limit": "100"},
        {
            "channel": "C1",
            "ts": parent["ts"],
            "limit": "100",
            "cursor": "more-replies",
        },
        {
            "channel": "C1",
            "ts": parent["ts"],
            "limit": "100",
            "cursor": "more-replies",
        },
    ]
    assert calls[-1] == (
        "conversations.history",
        {"channel": "C1", "limit": "100", "cursor": "older-history"},
    )
    _assert_thread_backlog_drained(runner, connector, config, ingested, store)


def test_slack_capped_thread_resumes_next_reply_page_at_boundary(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=3)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    parent = {"ts": "3", "thread_ts": "3", "reply_count": 4, "text": "parent"}
    replies = [{"ts": str(index), "text": f"reply {index}"} for index in range(4, 8)]
    history = {"": {"messages": [parent], "has_more": False}}
    thread = {
        "": {
            "messages": [parent, *replies[:2]],
            "has_more": True,
            "response_metadata": {"next_cursor": "next"},
        },
        "next": {"messages": replies[2:], "has_more": False},
    }
    calls = []

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        pages = history if endpoint == "conversations.history" else thread
        return pages[params.get("cursor", "")]

    monkeypatch.setattr(connector, "_api_get", _api_get)
    _run_capped_sync(runner, connector, config, ingested)
    saved = store.get(config.name).checkpoint_json
    assert saved["thread_position"]["C1"]["cursor"] == "next"
    assert saved["thread_position"]["C1"]["offset"] == 0

    _run_capped_sync(runner, connector, config, ingested)

    assert [doc.content for doc in ingested] == [
        "parent",
        "reply 4",
        "reply 5",
        "reply 6",
        "reply 7",
    ]
    assert calls[2][1]["cursor"] == "next"


def _exact_cap_thread_api(history_pages, reply_pages, calls):
    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.history" and params.get("oldest"):
            return {"messages": [], "has_more": False}
        pages = history_pages if endpoint == "conversations.history" else reply_pages
        return pages[params.get("cursor", "")]

    return _api_get


def test_slack_capped_sync_resumes_thread_replies_at_exact_cap(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=2)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    parent = {
        "ts": "105.000000",
        "thread_ts": "105.000000",
        "reply_count": 3,
        "user": "u1",
        "text": "parent",
    }
    replies = [
        {"ts": f"10{index}.000000", "user": "u2", "text": f"reply {index}"}
        for index in range(6, 9)
    ]
    history_pages = {
        "": {
            "messages": [parent],
            "has_more": True,
            "response_metadata": {"next_cursor": "older-history"},
        },
        "older-history": {
            "messages": [{"ts": "104.000000", "user": "u3", "text": "older"}],
            "has_more": False,
        },
    }
    reply_pages = {
        "": {
            "messages": [parent, *replies[:2]],
            "has_more": True,
            "response_metadata": {"next_cursor": "more-replies"},
        },
        "more-replies": {"messages": replies[2:], "has_more": False},
    }
    monkeypatch.setattr(
        connector, "_api_get", _exact_cap_thread_api(history_pages, reply_pages, calls)
    )

    results = [
        _run_capped_sync(runner, connector, config, ingested) for _ in range(4)
    ]

    assert [doc.content for doc in ingested] == [
        "parent",
        "reply 6",
        "reply 7",
        "reply 8",
        "older",
    ]
    assert results[2].docs_synced == 1
    assert results[3].docs_seen == 0


def test_slack_capped_sync_saves_thread_when_parent_fills_cap(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=1)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    parent = {"ts": "105", "thread_ts": "105", "reply_count": 1, "text": "parent"}
    history_pages = {
        "": {"messages": [parent, {"ts": "104", "text": "older"}], "has_more": False}
    }
    reply_pages = {
        "": {"messages": [parent, {"ts": "106", "text": "reply"}], "has_more": False}
    }
    monkeypatch.setattr(
        connector, "_api_get", _exact_cap_thread_api(history_pages, reply_pages, calls)
    )

    results = [_run_capped_sync(runner, connector, config, ingested) for _ in range(3)]

    assert [doc.content for doc in ingested] == ["parent", "reply", "older"]
    assert [result.docs_synced for result in results] == [1, 1, 1]
    _assert_thread_backlog_complete(store, config)


def test_slack_capped_sync_resumes_thread_with_spare_budget(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=3)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    _parent, history_pages, reply_pages = _capped_thread_pages()
    monkeypatch.setattr(
        connector, "_api_get", _fake_capped_thread_api(history_pages, reply_pages, calls)
    )

    results = [_run_capped_sync(runner, connector, config, ingested) for _ in range(4)]

    assert [doc.content for doc in ingested] == [
        "parent",
        "reply 6",
        "reply 7",
        "reply 8",
        "reply 9",
        "older 1",
        "older 2",
    ]
    assert results[1].docs_synced == 3
    assert results[2].docs_synced == 1
    assert results[3].docs_seen == 0
    _assert_thread_backlog_complete(store, config)


def test_slack_capped_sync_keeps_history_offset_after_new_thread(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=2)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []
    calls = []
    parent = {"ts": "105", "thread_ts": "105", "reply_count": 1, "text": "parent"}
    history_pages = {
        "": {"messages": [parent, {"ts": "104", "text": "older"}], "has_more": False}
    }
    reply_pages = {
        "": {"messages": [parent, {"ts": "106", "text": "reply"}], "has_more": False}
    }
    monkeypatch.setattr(
        connector, "_api_get", _exact_cap_thread_api(history_pages, reply_pages, calls)
    )

    _run_capped_sync(runner, connector, config, ingested)
    _run_capped_sync(runner, connector, config, ingested)

    assert [doc.content for doc in ingested] == ["parent", "reply", "older"]
    assert calls[2][1] == {"channel": "C1", "limit": "100"}
    _assert_thread_backlog_complete(store, config)


def test_slack_capped_completed_thread_saves_history_cursor(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], include_threads=True, max_messages=2)
    checkpoint = SyncCheckpoint(connector_name=config.name, cursor="100.000000")
    parent = {
        "ts": "200.000000",
        "thread_ts": "200.000000",
        "reply_count": 1,
        "user": "u1",
        "text": "root",
    }

    def _api_get(url, _token, _params):
        if url.endswith("/conversations.replies"):
            return {
                "messages": [parent, {"ts": "201.000000", "user": "u2", "text": "reply"}],
                "has_more": False,
            }
        return {
            "messages": [parent],
            "has_more": True,
            "response_metadata": {"next_cursor": "older-history"},
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)
    documents = list(connector.fetch(config, checkpoint))

    assert [doc.content for doc in documents] == ["root", "reply"]
    assert checkpoint.metadata["history_cursor"] == {"C1": "older-history"}
    assert checkpoint.metadata["history_oldest"] == {"C1": "100.000000"}


def test_slack_zero_max_messages_uses_bounded_default(monkeypatch):
    monkeypatch.setattr("umrs.connectors.slack._DEFAULT_MAX_MESSAGES", 2)
    connector = SlackConnector()
    config = _config()
    config.settings["channels"] = ["C1"]
    config.settings["max_messages"] = 0
    calls = []

    def _api_get(url, _token, params):
        return _history_api_get(url, _token, params, calls)

    monkeypatch.setattr(connector, "_api_get", _api_get)

    assert [doc.content for doc in connector.fetch(config)] == ["C1 first", "C1 second"]
    assert calls == [{"channel": "C1", "limit": "100"}]


def test_slack_history_stops_on_repeated_cursor(monkeypatch):
    config = _config()
    config.settings.update(
        channels=["C1"],
        include_threads=False,
        max_messages=0,
    )
    checkpoint = SyncCheckpoint(
        connector_name=config.name,
        metadata={"history_cursor": "repeated-history"},
    )
    history_requests = 0
    history_urls = []

    def urlopen(request, timeout):
        nonlocal history_requests
        assert request.full_url.startswith("https://slack.com/api/conversations.history?")
        history_urls.append(request.full_url)
        history_requests += 1
        if history_requests > 1:
            raise AssertionError("unexpected second history request")
        return _json_response(
            {
                "ok": True,
                "messages": _history_messages("C1"),
                "has_more": True,
                "response_metadata": {"next_cursor": "repeated-history"},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    documents = list(SlackConnector().fetch(config, checkpoint))

    assert [doc.content for doc in documents] == [
        "C1 first",
        "C1 second",
        "C1 third",
    ]
    assert history_requests == 1
    assert "cursor=repeated-history" in history_urls[0]


def test_slack_max_messages_includes_thread_replies(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings["channels"] = ["C1"]
    config.settings["max_messages"] = 1
    calls = []

    def _api_get(url, _token, params):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.history":
            if params.get("cursor") == "next-history":
                return {
                    "messages": [
                        {"ts": "1700000000.000000", "user": "u4", "text": "later history"}
                    ]
                }
            return {
                "messages": [
                    {
                        "ts": _PARENT_TS,
                        "thread_ts": _PARENT_TS,
                        "user": "u1",
                        "text": "root",
                        "reply_count": 3,
                    }
                ],
                "has_more": True,
                "response_metadata": {"next_cursor": "next-history"},
            }
        if endpoint == "conversations.replies":
            if params.get("cursor") == "next-replies":
                return {
                    "messages": [
                        {"ts": "1700000004.000004", "user": "u4", "text": "third reply"}
                    ]
                }
            return {
                "messages": [
                    {"ts": _PARENT_TS, "user": "u1", "text": "root"},
                    {"ts": "1700000002.000002", "user": "u2", "text": "first reply"},
                    {"ts": "1700000003.000003", "user": "u3", "text": "second reply"},
                ],
                "response_metadata": {"next_cursor": "next-replies"},
            }
        raise AssertionError(f"unexpected Slack endpoint: {endpoint}")

    monkeypatch.setattr(connector, "_api_get", _api_get)

    documents = list(connector.fetch(config))

    assert [doc.content for doc in documents] == ["root"]
    assert calls == [
        ("conversations.history", {"channel": "C1", "limit": "100"}),
    ]

    config.settings["max_messages"] = 3
    calls.clear()

    documents = list(connector.fetch(config))

    assert [doc.content for doc in documents] == ["root", "first reply", "second reply"]
    assert calls == [
        ("conversations.history", {"channel": "C1", "limit": "100"}),
        (
            "conversations.replies",
            {"channel": "C1", "ts": _PARENT_TS, "limit": "100"},
        ),
    ]


def test_slack_sync_persists_greatest_timestamp_and_reuses_it(monkeypatch):
    connector, calls, store, runner = _run_first_slack_sync(monkeypatch)
    _assert_first_sync(store, calls)

    calls.clear()
    second = runner.run(connector, _config())
    _assert_reused_cursor(second, store, calls)


def _assert_first_sync(store, calls):
    assert store.get("slack-test").cursor == "1700000004.000004"
    history_calls = [params for url, params in calls if url.endswith("/conversations.history")]
    assert len(history_calls) == 2
    assert all("oldest" not in params for params in history_calls)


def _assert_reused_cursor(second, store, calls):
    assert second.status == "ok"
    assert second.docs_skipped_dup == 4
    assert store.get("slack-test").cursor == "1700000004.000004"
    history_calls = [params for url, params in calls if url.endswith("/conversations.history")]
    assert len(history_calls) == 2
    assert {params["oldest"] for params in history_calls} == {"1700000004.000004"}


def _run_first_slack_sync(monkeypatch):
    connector = SlackConnector()
    calls = []

    def _api_get(url, token, params):
        calls.append((url, dict(params)))
        if url.endswith("/conversations.history"):
            if params["channel"] == "C1":
                return {
                    "messages": [
                        {"ts": "1700000003.000003", "user": "u1", "text": "new"},
                        {
                            "ts": "1700000001.000001",
                            "user": "u1",
                            "text": "root",
                            "thread_ts": "1700000001.000001",
                            "reply_count": 1,
                        },
                    ]
                }
            return {
                "messages": [
                    {"ts": "1700000002.000002", "user": "u2", "text": "other"}
                ]
            }
        if url.endswith("/conversations.replies"):
            return {
                "messages": [
                    {"ts": "1700000001.000001", "user": "u1", "text": "root"},
                    {"ts": "1700000004.000004", "user": "u2", "text": "reply"},
                ]
            }
        raise AssertionError(f"unexpected Slack API URL: {url}")

    monkeypatch.setattr(connector, "_api_get", _api_get)
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)

    first = runner.run(connector, _config())

    assert first.status == "ok"
    assert first.docs_synced == 4
    assert first.new_cursor == "1700000004.000004"
    return connector, calls, store, runner


def test_slack_document_cursor_uses_message_and_reply_timestamps():
    connector = SlackConnector()
    assert (
        connector.document_checkpoint_cursor(Document(metadata={"ts": "12.000001"}))
        == "12.000001"
    )
    assert connector.document_checkpoint_cursor(Document(metadata={})) is None


_PARENT_TS = "1700000001.000001"
_CHECKPOINT_TS = "1700000002.000002"


def _thread_api_get(url, params, calls):
    endpoint = url.rsplit("/", 1)[-1]
    cursor = params.get("cursor")
    calls.append((endpoint, cursor, dict(params)))
    responses = {
        ("conversations.history", None): {
            "messages": [
                {
                    "ts": _PARENT_TS,
                    "thread_ts": _PARENT_TS,
                    "reply_count": 2,
                    "user": "u1",
                    "text": "root",
                }
            ]
        },
        ("conversations.replies", None): {
            "messages": [
                {"ts": _PARENT_TS, "user": "u1", "text": "root"},
                {"ts": "1699999999.000009", "user": "u0", "text": "before checkpoint"},
                {"ts": "1700000003.000003", "user": "u3", "text": "first page"},
            ],
            "response_metadata": {"next_cursor": "next-replies"},
        },
        ("conversations.replies", "next-replies"): {
            "messages": [
                {"ts": "1700000004.000004", "user": "u4", "text": "second page"},
            ],
            "response_metadata": {"next_cursor": ""},
        },
    }
    return responses[(endpoint, cursor)]


def test_slack_thread_replies_use_checkpoint_and_paginate(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings["channels"] = ["C1"]
    calls = []
    monkeypatch.setattr(
        connector,
        "_api_get",
        lambda url, _token, params: _thread_api_get(url, params, calls),
    )
    checkpoint = SyncCheckpoint(connector_name=config.name, cursor=_CHECKPOINT_TS)

    documents = list(connector.fetch(config, checkpoint))

    assert calls[1:] == [
        (
            "conversations.replies",
            None,
            {"channel": "C1", "ts": _PARENT_TS, "limit": "100", "oldest": _CHECKPOINT_TS},
        ),
        (
            "conversations.replies",
            "next-replies",
            {
                "channel": "C1",
                "ts": _PARENT_TS,
                "limit": "100",
                "oldest": _CHECKPOINT_TS,
                "cursor": "next-replies",
            },
        ),
    ]
    assert [(doc.source_id, doc.content) for doc in documents] == [
        (f"slack:C1:{_PARENT_TS}", "root"),
        ("slack:C1:1700000003.000003", "first page"),
        ("slack:C1:1700000004.000004", "second page"),
    ]
    assert documents[1].metadata == {
        "channel_id": "C1",
        "ts": "1700000003.000003",
        "user": "u3",
        "thread_ts": _PARENT_TS,
    }

    calls.clear()
    full_sync_documents = list(connector.fetch(config))

    assert calls[1:] == [
        (
            "conversations.replies",
            None,
            {"channel": "C1", "ts": _PARENT_TS, "limit": "100"},
        ),
        (
            "conversations.replies",
            "next-replies",
            {"channel": "C1", "ts": _PARENT_TS, "limit": "100", "cursor": "next-replies"},
        ),
    ]
    assert [doc.content for doc in full_sync_documents] == [
        "root",
        "before checkpoint",
        "first page",
        "second page",
    ]


def test_slack_thread_replies_stop_on_repeated_cursor(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings.update(channels=["C1"], max_messages=0)
    calls = []
    reply_requests = 0

    def _api_get(url, _token, params):
        nonlocal reply_requests
        endpoint = url.rsplit("/", 1)[-1]
        calls.append((endpoint, dict(params)))
        if endpoint == "conversations.history":
            return {
                "messages": [
                    {
                        "ts": _PARENT_TS,
                        "thread_ts": _PARENT_TS,
                        "reply_count": 2,
                        "user": "u1",
                        "text": "root",
                    }
                ]
            }

        assert endpoint == "conversations.replies"
        reply_requests += 1
        if reply_requests > 2:
            raise AssertionError("repeated reply cursor was requested again")
        if reply_requests == 1:
            return {
                "messages": [
                    {"ts": _PARENT_TS, "user": "u1", "text": "root"},
                    {"ts": "1700000003.000003", "user": "u3", "text": "first page"},
                ],
                "has_more": True,
                "response_metadata": {"next_cursor": "repeated-replies"},
            }
        return {
            "messages": [
                {"ts": "1700000004.000004", "user": "u4", "text": "second page"}
            ],
            "has_more": True,
            "response_metadata": {"next_cursor": "repeated-replies"},
        }

    monkeypatch.setattr(connector, "_api_get", _api_get)

    documents = list(connector.fetch(config))

    assert [doc.content for doc in documents] == ["root", "first page", "second page"]
    assert calls == [
        ("conversations.history", {"channel": "C1", "limit": "100"}),
        (
            "conversations.replies",
            {"channel": "C1", "ts": _PARENT_TS, "limit": "100"},
        ),
        (
            "conversations.replies",
            {
                "channel": "C1",
                "ts": _PARENT_TS,
                "limit": "100",
                "cursor": "repeated-replies",
            },
        ),
    ]
