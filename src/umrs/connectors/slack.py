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


def _page_complete(consumed: int, message_count: int, thread_completion: list[bool]) -> bool:
    return consumed >= message_count and bool(thread_completion)


def _history_start(offset: int, message_count: int) -> int:
    """Ignore an offset that cannot belong to the returned page."""
    return offset if offset < message_count else 0


def _mark_thread_complete(
    completion: list[bool] | None, data: dict[str, Any], page_complete: bool = True
) -> None:
    if completion is not None and page_complete and not data.get("has_more"):
        completion.append(True)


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
        self.cursor = self._read("history_cursor")
        self.seen_cursors = {self.cursor} if self.cursor else set()
        saved_oldest = self._read("history_oldest")
        if self._has_saved_oldest():
            self.oldest = saved_oldest
        else:
            self.oldest = getattr(checkpoint, "cursor", None)
        self.offset = self._read_offset()
        if include_threads and self.offset:
            # A plain history offset cannot represent un-emitted thread replies.
            self.offset = 0
            self._write("history_offset", 0, remove=True)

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
        self._write("history_offset", offset, remove=not offset or not preserve_oldest)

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
            if partial_offset:
                self.save(self.cursor, offset=self.offset, preserve_oldest=True)
            # A threaded parent can have un-emitted replies; its position is
            # deliberately left for the thread-resume node.
            return
        cursor = _next_history_cursor(data)
        if cursor and cursor not in self.seen_cursors:
            self.save(cursor, preserve_oldest=True)
        elif cursor or data.get("has_more"):
            # A repeated cursor is a stop, not proof of exhaustion.
            self.save(self.cursor, preserve_oldest=True)
        else:
            self.save("")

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
        params = history.params()
        fetched = 0
        while not _budget_exhausted(max_messages, fetched):
            data = self._api_get(f"{_SLACK_API}/conversations.history", token, params)
            messages = data.get("messages", [])
            if not messages:
                history.finished(data)
                return
            history.offset = _history_start(history.offset, len(messages))

            pending = islice(messages, history.offset, None)
            for consumed, msg in enumerate(
                islice(pending, _remaining(max_messages, fetched)),
                start=history.offset + 1,
            ):
                user = msg.get("user", "unknown")
                text = msg.get("text", "")
                ts = msg.get("ts", "")

                doc = Document(
                    source_type=ConnectorType.SLACK,
                    source_id=f"slack:{channel_id}:{ts}",
                    title=f"Slack message by {user}",
                    content=text,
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
                yield doc
                fetched += 1

                # Fetch thread replies
                thread_ts = _thread_ts(msg, include_threads)
                thread_completion = [True]
                if thread_ts:
                    thread_completion = []
                    remaining = _remaining(max_messages, fetched)
                    for reply in self._fetch_thread(
                        token,
                        channel_id,
                        thread_ts,
                        history.oldest,
                        remaining,
                        thread_completion,
                    ):
                        yield reply
                        fetched += 1

                if _budget_exhausted(max_messages, fetched):
                    page_finished = _page_complete(
                        consumed, len(messages), thread_completion
                    )
                    history.offset = consumed
                    history.capped(
                        data,
                        page_finished,
                        partial_offset=not include_threads,
                    )
                    history.offset = 0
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

    def _fetch_thread(
        self,
        token: str,
        channel_id: str,
        thread_ts: str,
        oldest: str | None = None,
        remaining: int | None = None,
        completion: list[bool] | None = None,
    ) -> Iterator[Document]:
        """Fetch replies in a message thread."""
        params = {"channel": channel_id, "ts": thread_ts, "limit": "100"}
        if oldest:
            params["oldest"] = oldest

        seen_cursors = set()
        while remaining is None or remaining > 0:
            data = self._api_get(
                f"{_SLACK_API}/conversations.replies",
                token,
                params,
            )
            messages = list(_reply_messages(data.get("messages", []), thread_ts, oldest))
            consumed = 0
            for consumed, msg in enumerate(islice(messages, remaining), start=1):
                ts = msg.get("ts", "")
                user = msg.get("user", "unknown")
                text = msg.get("text", "")
                yield Document(
                    source_type=ConnectorType.SLACK,
                    source_id=f"slack:{channel_id}:{ts}",
                    title=f"Slack reply by {user}",
                    content=text,
                    content_type="text/plain",
                    metadata={
                        "channel_id": channel_id,
                        "user": user,
                        "ts": ts,
                        "thread_ts": thread_ts,
                    },
                    status=DocumentStatus.FETCHED,
                )
                if remaining is not None:
                    remaining -= 1

            if remaining == 0:
                _mark_thread_complete(completion, data, consumed == len(messages))
                return
            cursor = data.get("response_metadata", {}).get("next_cursor", "")
            if not cursor:
                _mark_thread_complete(completion, data)
                return
            if cursor in seen_cursors:
                return
            seen_cursors.add(cursor)
            params["cursor"] = cursor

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
