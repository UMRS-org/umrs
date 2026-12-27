"""Slack incremental cursor ordering and durable checkpoint reuse tests."""

from __future__ import annotations

from umrs.connectors import ConnectorConfig, ConnectorType, Document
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
