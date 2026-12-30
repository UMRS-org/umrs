"""Slack incremental cursor ordering and durable checkpoint reuse tests."""

from __future__ import annotations

import io
import json
import urllib.request

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, Document, SyncCheckpoint
from umrs.connectors.slack import SlackConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore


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


def test_slack_max_messages_zero_is_unlimited(monkeypatch):
    connector = SlackConnector()
    config = _config()
    config.settings["channels"] = ["C1"]
    config.settings["max_messages"] = 0
    calls = []

    def _api_get(url, _token, params):
        return _history_api_get(url, _token, params, calls)

    monkeypatch.setattr(connector, "_api_get", _api_get)

    assert [doc.content for doc in connector.fetch(config)] == [
        "C1 first",
        "C1 second",
        "C1 third",
    ]
    assert calls == [
        {"channel": "C1", "limit": "100"},
        {"channel": "C1", "limit": "100", "cursor": "next-history"},
    ]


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
