"""UMRS Slack connector — fetches messages from Slack channels.

No dependency on r4.
"""

from __future__ import annotations

import logging
import urllib.parse
import urllib.request
from collections.abc import Iterator
from decimal import Decimal
from itertools import islice
from typing import Any

from . import (
    _MAX_JSON_RESPONSE_SIZE,
    Connector,
    ConnectorConfig,
    ConnectorType,
    Document,
    DocumentStatus,
    SyncCheckpoint,
    _read_json_response,
    register_connector,
)

logger = logging.getLogger(__name__)

_SLACK_API = "https://slack.com/api"
_DEFAULT_MAX_MESSAGES = 1000
# Five default-sized conversations.list pages keep discovery bounded.
_DEFAULT_MAX_CHANNELS = 1000


def _validate_max_channels(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("max_channels must be a positive integer")
    return value


def _budget_exhausted(max_messages: int, fetched: int) -> bool:
    return bool(max_messages) and fetched >= max_messages


def _remaining(max_messages: int, fetched: int) -> int | None:
    return max_messages - fetched if max_messages else None


def _thread_ts(msg: dict[str, Any], include_threads: bool) -> str | None:
    if not include_threads or msg.get("reply_count", 0) <= 0:
        return None
    return msg.get("thread_ts")


def _next_history_cursor(data: dict[str, Any]) -> str:
    if not data.get("has_more"):
        return ""
    return data.get("response_metadata", {}).get("next_cursor", "")


def _page_complete(
    consumed: int, message_count: int, thread_completion: list[bool]
) -> bool:
    return consumed >= message_count and bool(thread_completion)


def _history_start(offset: int, message_count: int) -> int:
    """Ignore an offset that cannot belong to the returned page."""
    return offset if offset <= message_count else 0


def _mark_thread_complete(
    completion: list[bool] | None, data: dict[str, Any], page_complete: bool = True
) -> None:
    if completion is not None and page_complete and not data.get("has_more"):
        completion.append(True)


def _nonnegative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


_RETRY_POSITION_KEYS = (
    "history_cursor",
    "history_oldest",
    "history_offset",
    "history_thread_complete",
    "thread_position",
)


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


class _ThreadPosition:
    """Keep the first un-emitted reply of one interrupted parent."""

    def __init__(self, checkpoint: SyncCheckpoint | None, channel_id: str) -> None:
        self.checkpoint = checkpoint
        self.channel_id = channel_id
        self.parent = ""
        self.cursor = ""
        self.offset = 0
        self.history_cursor = ""
        self.history_offset = 0
        self.history_oldest = ""
        self.seen_cursors: set[str] = set()
        position = self._saved_position()
        self.parent = _string(position.get("parent"))
        if not self.parent:
            return
        self.cursor = _string(position.get("cursor"))
        self.offset = _nonnegative_int(position.get("offset"))
        self.history_cursor = _string(position.get("history_cursor"))
        self.history_offset = _nonnegative_int(position.get("history_offset"))
        self.history_oldest = _string(position.get("history_oldest"))
        self.seen_cursors = {self.cursor} if self.cursor else set()

    def _saved_position(self) -> dict[str, Any]:
        if self.checkpoint is None:
            return {}
        positions = self.checkpoint.metadata.get("thread_position", {})
        if not isinstance(positions, dict):
            return {}
        position = positions.get(self.channel_id, {})
        return position if isinstance(position, dict) else {}

    def start(self, parent: str) -> None:
        if self.parent != parent:
            self.clear()
            self.parent = parent

    def save(
        self, cursor: str, offset: int, history: _ChannelHistory | None = None
    ) -> None:
        self.cursor = cursor
        self.offset = offset
        if history is not None:
            self.history_cursor = history.cursor
            self.history_offset = history.offset
            self.history_oldest = history.oldest or ""
        if self.checkpoint is None:
            return
        stored = self.checkpoint.metadata.get("thread_position", {})
        positions = dict(stored) if isinstance(stored, dict) else {}
        positions[self.channel_id] = {
            "parent": self.parent,
            "cursor": cursor,
            "offset": offset,
            "history_cursor": self.history_cursor,
            "history_offset": self.history_offset,
            "history_oldest": self.history_oldest,
        }
        self.checkpoint.metadata["thread_position"] = positions

    def clear(self) -> None:
        self.parent = ""
        self.cursor = ""
        self.offset = 0
        self.history_cursor = ""
        self.history_offset = 0
        self.history_oldest = ""
        self.seen_cursors.clear()
        if self.checkpoint is None:
            return
        stored = self.checkpoint.metadata.get("thread_position", {})
        positions = dict(stored) if isinstance(stored, dict) else {}
        positions.pop(self.channel_id, None)
        self.checkpoint.metadata["thread_position"] = positions


class _ChannelHistory:
    """Keep one channel's history page and in-page position in checkpoint metadata."""

    def __init__(
        self,
        checkpoint: SyncCheckpoint | None,
        channel_id: str,
        include_threads: bool = False,
    ) -> None:
        self.checkpoint = checkpoint
        self.channel_id = channel_id
        self._restore_failed_run()
        self.cursor = self._read("history_cursor")
        self.seen_cursors = {self.cursor} if self.cursor else set()
        self.oldest = self._initial_oldest()
        self.thread_completed = self._has_completed_thread()
        self.offset = self._read_offset()
        self.thread = (
            _ThreadPosition(checkpoint, channel_id) if include_threads else None
        )
        self.resumed_thread = bool(
            self.thread is not None and self.thread.parent or self.thread_completed
        )
        self._legacy_thread_offset = False
        self._restore_position(include_threads)

    def _restore_position(self, include_threads: bool) -> None:
        if self.thread is not None and self.thread.parent:
            self.cursor = self.thread.history_cursor
            self.offset = self.thread.history_offset
            self.seen_cursors = {self.cursor} if self.cursor else set()
        elif include_threads and self.offset and not self.thread_completed:
            # A plain history offset cannot represent un-emitted thread replies.
            self._legacy_thread_offset = True
            self.offset = 0
            self._write("history_offset", 0, remove=True)

    def _initial_oldest(self) -> str | None:
        if self._has_saved_oldest():
            return self._read("history_oldest")
        return getattr(self.checkpoint, "cursor", None)

    def _restore_failed_run(self) -> None:
        """Rewind only this channel when the last run recorded new failures."""
        retry = self._retry_point()
        if retry is None:
            return
        errors = _nonnegative_int(getattr(self.checkpoint, "errors", 0))
        if errors <= _nonnegative_int(retry.get("errors")):
            return
        position = retry.get("position", {})
        if not isinstance(position, dict):
            return
        for key in _RETRY_POSITION_KEYS:
            if key in position:
                self._restore_retry_value(key, position[key])
            else:
                self._clear_retry_value(key)

    def _retry_point(self) -> dict[str, Any] | None:
        if self.checkpoint is None:
            return None
        retries = self.checkpoint.metadata.get("history_retry", {})
        if not isinstance(retries, dict):
            return None
        retry = retries.get(self.channel_id)
        return retry if isinstance(retry, dict) else None

    def _restore_retry_value(self, key: str, value: Any) -> None:
        stored = self.checkpoint.metadata.get(key, {})
        positions = dict(stored) if isinstance(stored, dict) else {}
        # Keep an explicit null cursor: it makes a saved in-page offset valid.
        positions[self.channel_id] = value
        self.checkpoint.metadata[key] = positions

    def _clear_retry_value(self, key: str) -> None:
        stored = self.checkpoint.metadata.get(key, {})
        if not isinstance(stored, dict):
            return
        positions = dict(stored)
        positions.pop(self.channel_id, None)
        self.checkpoint.metadata[key] = positions

    def save_retry_point(self) -> None:
        """Save the full traversal start; dedup makes conservative replay safe."""
        if self.checkpoint is None:
            return
        stored = self.checkpoint.metadata.get("history_retry", {})
        retries = dict(stored) if isinstance(stored, dict) else {}
        retries[self.channel_id] = {
            "errors": _nonnegative_int(getattr(self.checkpoint, "errors", 0)),
            "position": {
                key: self._retry_position(key)
                for key in _RETRY_POSITION_KEYS
                if self._has_retry_position(key)
            },
        }
        self.checkpoint.metadata["history_retry"] = retries

    def _has_retry_position(self, key: str) -> bool:
        value = self.checkpoint.metadata.get(key)
        if isinstance(value, dict):
            return self.channel_id in value
        return isinstance(value, str)

    def _retry_position(self, key: str) -> Any:
        value = self.checkpoint.metadata.get(key)
        if isinstance(value, dict):
            return value.get(self.channel_id)
        return value

    def _has_completed_thread(self) -> bool:
        positions = self._positions("history_thread_complete")
        return isinstance(positions, dict) and positions.get(self.channel_id) is True

    @staticmethod
    def normalize_legacy(
        checkpoint: SyncCheckpoint | None, channels: list[str]
    ) -> None:
        """Give every channel the legacy fallback before per-channel writes."""
        if checkpoint is None or not channels:
            return
        for key in ("history_cursor", "history_oldest"):
            value = checkpoint.metadata.get(key)
            if isinstance(value, str):
                checkpoint.metadata[key] = {channel: value for channel in channels}

    def _positions(self, key: str) -> dict[str, Any] | str:
        if self.checkpoint is None:
            return {}
        positions = self.checkpoint.metadata.get(key, {})
        return positions if isinstance(positions, (dict, str)) else {}

    def _read(self, key: str) -> str:
        positions = self._positions(key)
        if isinstance(positions, dict):
            value = positions.get(self.channel_id, "")
        else:
            # Legacy checkpoints stored one cursor for the whole connector.
            value = positions
        return value if isinstance(value, str) else ""

    def _has_saved_oldest(self) -> bool:
        positions = self._positions("history_oldest")
        if isinstance(positions, dict):
            return isinstance(positions.get(self.channel_id), str)
        return bool(positions) or "history_oldest" in (
            self.checkpoint.metadata if self.checkpoint else {}
        )

    def _has_saved_cursor(self) -> bool:
        positions = self._positions("history_cursor")
        if isinstance(positions, dict):
            value = positions.get(self.channel_id)
            return self.channel_id in positions and (
                value is None or isinstance(value, str)
            )
        return bool(positions)

    def _read_offset(self) -> int:
        positions = self._positions("history_offset")
        if (
            not isinstance(positions, dict)
            or not self._has_saved_cursor()
            or not self._has_saved_oldest()
        ):
            return 0
        value = positions.get(self.channel_id, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return 0
        return value

    def params(self) -> dict[str, str]:
        params = {"channel": self.channel_id, "limit": "100"}
        if self.cursor:
            params["cursor"] = self.cursor
        if self.oldest:
            params["oldest"] = self.oldest
        return params

    def advance(self, cursor: str) -> bool:
        if not cursor or cursor in self.seen_cursors:
            return False
        self.seen_cursors.add(cursor)
        self.cursor = cursor
        return True

    def save(
        self, cursor: str, *, offset: int = 0, preserve_oldest: bool = False
    ) -> None:
        """Save a resumable cursor, or clear it when the backlog is exhausted."""
        self.cursor = cursor
        self.offset = offset
        self._write("history_cursor", cursor, remove=not cursor and not offset)
        self._write(
            "history_oldest",
            self.oldest or "",
            remove=not cursor and not offset and not preserve_oldest,
        )
        self._write(
            "history_offset", offset, remove=not offset or not preserve_oldest
        )
        if not offset:
            self._set_completed_thread(False)
        if self._clear_thread(cursor, offset):
            self.thread.clear()

    def _set_completed_thread(self, complete: bool) -> None:
        if not complete and not self._has_completed_thread():
            self.thread_completed = False
            return
        self.thread_completed = complete
        self._write("history_thread_complete", complete, remove=not complete)

    def save_completed_thread(self) -> None:
        """Keep the parent page offset after a thread ends at the message cap."""
        self.save(self.cursor, offset=self.offset, preserve_oldest=True)
        if self.cursor or self.offset:
            self._set_completed_thread(True)

    def _clear_thread(self, cursor: str, offset: int) -> bool:
        return bool(
            not cursor
            and not offset
            and self.thread is not None
            and not self.thread.parent
        )

    def _write(self, key: str, value: Any, *, remove: bool) -> None:
        if self.checkpoint is None:
            return
        if key == "history_cursor" and not remove:
            value = value or None
        stored = self.checkpoint.metadata.get(key, {})
        positions = dict(stored) if isinstance(stored, dict) else {}
        if remove:
            positions.pop(self.channel_id, None)
        else:
            # An empty oldest is meaningful for an initial history traversal.
            positions[self.channel_id] = value
        # Empty maps also clear values shallow-merged by the sync runner.
        self.checkpoint.metadata[key] = positions

    def capped(
        self, data: dict[str, Any], page_finished: bool, *, partial_offset: bool = False
    ) -> None:
        if not page_finished:
            self._save_incomplete(partial_offset)
            return
        cursor = _next_history_cursor(data)
        if cursor and cursor not in self.seen_cursors:
            self.save(cursor, preserve_oldest=True)
        elif cursor or data.get("has_more"):
            # A repeated cursor is a stop, not proof of exhaustion.
            self.save(self.cursor, preserve_oldest=True)
        else:
            self.save("")

    def _save_incomplete(self, partial_offset: bool) -> None:
        if partial_offset:
            self.save(self.cursor, offset=self.offset, preserve_oldest=True)
        elif self.offset and self.thread_completed and not self._legacy_thread_offset:
            self.save_completed_thread()
        elif self.offset and self.resumed_thread:
            self.save(self.cursor, offset=self.offset, preserve_oldest=True)
        elif self.thread is not None and self.thread.parent:
            self.thread.save(self.thread.cursor, self.thread.offset, self)
            self.save(self.cursor)

    def finished(self, data: dict[str, Any]) -> None:
        if data.get("has_more"):
            # Do not discard a position when Slack cannot provide its next page.
            self.save(self.cursor, preserve_oldest=True)
        else:
            self.save("")


def _reply_messages(
    messages: list[dict[str, Any]], thread_ts: str, oldest: str | None
) -> Iterator[dict[str, Any]]:
    for msg in messages:
        ts = msg.get("ts", "")
        if ts == thread_ts or (oldest and ts and Decimal(ts) < Decimal(oldest)):
            continue
        yield msg


def _slack_document(channel_id: str, msg: dict[str, Any]) -> Document:
    user = msg.get("user", "unknown")
    ts = msg.get("ts", "")
    return Document(
        source_type=ConnectorType.SLACK,
        source_id=f"slack:{channel_id}:{ts}",
        title=f"Slack message by {user}",
        content=msg.get("text", ""),
        content_type="text/plain",
        metadata={
            "channel_id": channel_id,
            "user": user,
            "ts": ts,
            "thread_ts": msg.get("thread_ts", ""),
            "reply_count": msg.get("reply_count", 0),
        },
        status=DocumentStatus.FETCHED,
    )


class SlackConnector(Connector):
    """Fetches messages from Slack channels for RAG indexing.

    Required credentials:
      - ``bot_token``: Slack Bot User OAuth Token (xoxb-…)

    Optional settings:
      - ``channels``: List of channel IDs or names to sync
      - ``include_threads``: Whether to fetch thread replies (default: true)
      - ``max_messages``: Max messages per channel per sync (default: 1000)
      - ``max_channels``: Max discovered channels per sync (default: 1000)
    """

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.SLACK

    @property
    def name(self) -> str:
        return "Slack"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        if not config.credentials.get("bot_token"):
            errors.append("bot_token credential is required")
        try:
            _validate_max_channels(
                config.settings.get("max_channels", _DEFAULT_MAX_CHANNELS)
            )
        except ValueError as exc:
            errors.append(str(exc))
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        token = config.credentials["bot_token"]
        channels = config.settings.get("channels", [])
        include_threads = config.settings.get("include_threads", True)
        max_messages = config.settings.get("max_messages", _DEFAULT_MAX_MESSAGES)
        if max_messages == 0:
            max_messages = _DEFAULT_MAX_MESSAGES
        max_channels = _validate_max_channels(
            config.settings.get("max_channels", _DEFAULT_MAX_CHANNELS)
        )

        # If no channels specified, list all joined channels
        if not channels:
            channels = self._list_channels(token, max_channels)
        _ChannelHistory.normalize_legacy(checkpoint, channels)

        for channel_id in channels:
            yield from self._fetch_channel(
                token, channel_id, include_threads, max_messages, checkpoint
            )

    def document_checkpoint_cursor(self, document: Document) -> str | None:
        """Use Slack message/reply timestamps as incremental cursors."""
        timestamp = document.metadata.get("ts")
        return str(timestamp) if timestamp else None

    def _list_channels(
        self, token: str, max_channels: int = _DEFAULT_MAX_CHANNELS
    ) -> list[str]:
        """List member channels from at most max_channels channel entries."""
        max_channels = _validate_max_channels(max_channels)
        params = {"types": "public_channel,private_channel", "limit": "200"}
        channels = []
        entries_seen = 0
        seen_cursors = set()
        while True:
            data = self._api_get(
                f"{_SLACK_API}/conversations.list",
                token,
                params,
            )
            page_entries = list(
                islice(data.get("channels", []), max_channels - entries_seen)
            )
            entries_seen += len(page_entries)
            channels.extend(ch["id"] for ch in page_entries if ch.get("is_member"))
            if entries_seen >= max_channels:
                break
            cursor = data.get("response_metadata", {}).get("next_cursor", "")
            if not cursor or cursor in seen_cursors:
                break
            seen_cursors.add(cursor)
            params["cursor"] = cursor
        return channels

    def _fetch_channel(
        self,
        token: str,
        channel_id: str,
        include_threads: bool,
        max_messages: int,
        checkpoint: SyncCheckpoint | None,
    ) -> Iterator[Document]:
        """Fetch messages from a single channel."""
        history = _ChannelHistory(checkpoint, channel_id, include_threads)
        history.save_retry_point()
        params = history.params()
        fetched = 0
        for reply in self._resume_thread(token, channel_id, max_messages, history):
            yield reply
            fetched += 1
        backlog_params = self._backlog_params(history, params)
        if _budget_exhausted(max_messages, fetched):
            return
        while not _budget_exhausted(max_messages, fetched):
            data, params = self._history_data(token, params, backlog_params)
            backlog_params = None
            messages = data.get("messages", [])
            if not messages:
                history.finished(data)
                return
            for doc in self._history_page(
                token, channel_id, include_threads, max_messages, fetched, data, history
            ):
                yield doc
                fetched += 1
            if _budget_exhausted(max_messages, fetched):
                return

            history.offset = 0
            cursor = _next_history_cursor(data)
            if not cursor:
                history.finished(data)
                return
            if not history.advance(cursor):
                # Keep the last incomplete position for a later run.
                history.save(history.cursor)
                return
            params["cursor"] = cursor

    def _history_data(
        self,
        token: str,
        params: dict[str, str],
        fallback: dict[str, str] | None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        data = self._api_get(f"{_SLACK_API}/conversations.history", token, params)
        if fallback is None:
            return data, params
        if not data.get("messages"):
            data = self._api_get(f"{_SLACK_API}/conversations.history", token, fallback)
        return data, fallback

    @staticmethod
    def _backlog_params(
        history: _ChannelHistory, params: dict[str, str]
    ) -> dict[str, str] | None:
        if not history.resumed_thread or not history.thread_completed:
            return None
        restored = history.params()
        params.pop("cursor", None)
        if history.cursor:
            params["cursor"] = history.cursor
        return restored if restored != params else None

    def _history_page(
        self,
        token: str,
        channel_id: str,
        include_threads: bool,
        max_messages: int,
        fetched: int,
        data: dict[str, Any],
        history: _ChannelHistory,
    ) -> Iterator[Document]:
        messages = data.get("messages", [])
        history.offset = _history_start(history.offset, len(messages))
        pending = islice(messages, history.offset, None)
        for consumed, msg in enumerate(
            islice(pending, _remaining(max_messages, fetched)),
            start=history.offset + 1,
        ):
            yield _slack_document(channel_id, msg)
            fetched += 1
            thread_ts = _thread_ts(msg, include_threads)
            thread_completion = [True]
            if thread_ts:
                thread_completion = []
                history.offset += 1
                history.thread.start(thread_ts)
                for reply in self._fetch_thread(
                    token,
                    channel_id,
                    thread_ts,
                    history.oldest,
                    _remaining(max_messages, fetched),
                    thread_completion,
                    history.thread,
                    history,
                ):
                    yield reply
                    fetched += 1
            if _budget_exhausted(max_messages, fetched):
                page_finished = _page_complete(
                    consumed, len(messages), thread_completion
                )
                if not thread_ts:
                    history.offset = consumed
                history.capped(data, page_finished, partial_offset=not include_threads)
                if not thread_ts:
                    history.offset = 0
                return

    def _resume_thread(
        self,
        token: str,
        channel_id: str,
        max_messages: int,
        history: _ChannelHistory,
    ) -> Iterator[Document]:
        resumed = 0
        if history.thread is None or not history.thread.parent:
            return
        history.cursor = history.thread.history_cursor
        history.offset = history.thread.history_offset
        history.oldest = history.thread.history_oldest or None
        resume_history_offset = history.offset
        for reply in self._fetch_thread(
            token,
            channel_id,
            history.thread.parent,
            history.oldest,
            max_messages or None,
            position=history.thread,
            history=history,
        ):
            yield reply
            resumed += 1
        if not history.thread.parent:
            history.offset = resume_history_offset
            history.thread_completed = True
        if _budget_exhausted(max_messages, resumed) and history.offset:
            history.save_completed_thread()

    def _fetch_thread(
        self,
        token: str,
        channel_id: str,
        thread_ts: str,
        oldest: str | None = None,
        remaining: int | None = None,
        completion: list[bool] | None = None,
        position: _ThreadPosition | None = None,
        history: _ChannelHistory | None = None,
    ) -> Iterator[Document]:
        """Fetch replies in a message thread."""
        params = self._thread_params(channel_id, thread_ts, oldest, position)

        seen_cursors = position.seen_cursors if position is not None else set()
        while remaining is None or remaining > 0:
            data = self._api_get(
                f"{_SLACK_API}/conversations.replies",
                token,
                params,
            )
            messages = list(
                _reply_messages(data.get("messages", []), thread_ts, oldest)
            )
            consumed = 0
            for consumed, doc in self._reply_documents(
                messages, channel_id, thread_ts, remaining, position
            ):
                yield doc
                if remaining is not None:
                    remaining -= 1

            if self._finish_thread_page(
                data,
                messages,
                params,
                consumed,
                remaining,
                completion,
                position,
                history,
                seen_cursors
            ):
                return

    @staticmethod
    def _thread_params(
        channel_id: str,
        thread_ts: str,
        oldest: str | None,
        position: _ThreadPosition | None,
    ) -> dict[str, str]:
        params = {"channel": channel_id, "ts": thread_ts, "limit": "100"}
        if oldest:
            params["oldest"] = oldest
        if position is not None and position.cursor:
            params["cursor"] = position.cursor
        return params

    def _finish_thread_page(
        self,
        data: dict[str, Any],
        messages: list[dict[str, Any]],
        params: dict[str, str],
        consumed: int,
        remaining: int | None,
        completion: list[bool] | None,
        position: _ThreadPosition | None,
        history: _ChannelHistory | None,
        seen_cursors: set[str],
    ) -> bool:
        if position is not None:
            position.offset = consumed
        if remaining == 0:
            self._save_thread_page(
                data, messages, consumed, params, completion, position, history
            )
            return True
        return self._advance_thread_page(
            data, params, consumed, completion, position, history, seen_cursors
        )

    @staticmethod
    def _advance_thread_page(
        data: dict[str, Any],
        params: dict[str, str],
        consumed: int,
        completion: list[bool] | None,
        position: _ThreadPosition | None,
        history: _ChannelHistory | None,
        seen_cursors: set[str],
    ) -> bool:
        if position is not None:
            position.offset = 0
        cursor = data.get("response_metadata", {}).get("next_cursor", "")
        if not cursor:
            _mark_thread_complete(completion, data)
            if position is not None:
                position.clear()
            return True
        if cursor in seen_cursors:
            if position is not None:
                position.save(params.get("cursor", ""), consumed, history)
            return True
        seen_cursors.add(cursor)
        params["cursor"] = cursor
        return False

    @staticmethod
    def _reply_documents(
        messages: list[dict[str, Any]],
        channel_id: str,
        thread_ts: str,
        remaining: int | None,
        position: _ThreadPosition | None,
    ) -> Iterator[tuple[int, Document]]:
        offset = position.offset if position is not None else 0
        if offset >= len(messages):
            offset = 0
        for consumed, msg in enumerate(
            islice(messages, offset, None if remaining is None else offset + remaining),
            start=offset + 1,
        ):
            user = msg.get("user", "unknown")
            ts = msg.get("ts", "")
            yield consumed, Document(
                source_type=ConnectorType.SLACK,
                source_id=f"slack:{channel_id}:{ts}",
                title=f"Slack reply by {user}",
                content=msg.get("text", ""),
                content_type="text/plain",
                metadata={
                    "channel_id": channel_id,
                    "user": user,
                    "ts": ts,
                    "thread_ts": thread_ts,
                },
                status=DocumentStatus.FETCHED,
            )

    @staticmethod
    def _save_thread_page(
        data: dict[str, Any],
        messages: list[dict[str, Any]],
        consumed: int,
        params: dict[str, str],
        completion: list[bool] | None,
        position: _ThreadPosition | None,
        history: _ChannelHistory | None,
    ) -> None:
        page_complete = consumed == len(messages)
        _mark_thread_complete(completion, data, page_complete)
        if position is None:
            return
        if page_complete and not data.get("has_more"):
            position.clear()
            if history is not None:
                history.thread_completed = True
        else:
            cursor = params.get("cursor", "")
            if page_complete:
                cursor = data.get("response_metadata", {}).get("next_cursor", cursor)
            position.save(cursor, 0 if page_complete else consumed, history)

    def health_check(self, config: ConnectorConfig) -> bool:
        token = config.credentials.get("bot_token", "")
        if not token:
            return False
        try:
            data = self._api_get(f"{_SLACK_API}/auth.test", token, {})
            return data.get("ok", False)
        except Exception:
            return False

    @staticmethod
    def _api_get(
        url: str,
        token: str,
        params: dict[str, str],
    ) -> dict[str, Any]:
        """Make an authenticated GET request to Slack API."""
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = _read_json_response(resp, _MAX_JSON_RESPONSE_SIZE)
        if data.get("ok") is False:
            error = data.get("error", "unknown_error")
            raise RuntimeError(f"Slack API error: {error}")
        return data


register_connector(SlackConnector())
