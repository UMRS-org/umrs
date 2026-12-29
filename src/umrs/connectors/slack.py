"""UMRS Slack connector — fetches messages from Slack channels.

No dependency on r4.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

from . import (
    Connector,
    ConnectorConfig,
    ConnectorType,
    Document,
    DocumentStatus,
    SyncCheckpoint,
    register_connector,
)

logger = logging.getLogger(__name__)

_SLACK_API = "https://slack.com/api"


class SlackConnector(Connector):
    """Fetches messages from Slack channels for RAG indexing.

    Required credentials:
      - ``bot_token``: Slack Bot User OAuth Token (xoxb-…)

    Optional settings:
      - ``channels``: List of channel IDs or names to sync
      - ``include_threads``: Whether to fetch thread replies (default: true)
      - ``max_messages``: Max messages per channel per sync (default: 1000)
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
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        token = config.credentials["bot_token"]
        channels = config.settings.get("channels", [])
        include_threads = config.settings.get("include_threads", True)
        max_messages = config.settings.get("max_messages", 1000)

        # If no channels specified, list all joined channels
        if not channels:
            channels = self._list_channels(token)

        for channel_id in channels:
            yield from self._fetch_channel(
                token, channel_id, include_threads, max_messages, checkpoint
            )

    def document_checkpoint_cursor(self, document: Document) -> str | None:
        """Use Slack message/reply timestamps as incremental cursors."""
        timestamp = document.metadata.get("ts")
        return str(timestamp) if timestamp else None

    def _list_channels(self, token: str) -> list[str]:
        """List channels the bot is a member of."""
        params = {"types": "public_channel,private_channel", "limit": "200"}
        channels = []
        seen_cursors = set()
        while True:
            data = self._api_get(
                f"{_SLACK_API}/conversations.list",
                token,
                params,
            )
            channels.extend(
                ch["id"] for ch in data.get("channels", []) if ch.get("is_member")
            )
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
        params: dict[str, str] = {"channel": channel_id, "limit": "100"}

        # Incremental: use oldest from checkpoint
        if checkpoint and checkpoint.cursor:
            params["oldest"] = checkpoint.cursor

        fetched = 0
        while fetched < max_messages:
            data = self._api_get(f"{_SLACK_API}/conversations.history", token, params)
            messages = data.get("messages", [])
            if not messages:
                break

            for msg in messages:
                if fetched >= max_messages:
                    break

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
                thread_ts = msg.get("thread_ts")
                if include_threads and thread_ts and msg.get("reply_count", 0) > 0:
                    oldest = getattr(checkpoint, "cursor", None)
                    yield from self._fetch_thread(token, channel_id, thread_ts, oldest)

            if not data.get("has_more"):
                break
            cursor = data.get("response_metadata", {}).get("next_cursor", "")
            if not cursor:
                break
            params["cursor"] = cursor

    def _fetch_thread(
        self,
        token: str,
        channel_id: str,
        thread_ts: str,
        oldest: str | None = None,
    ) -> Iterator[Document]:
        """Fetch replies in a message thread."""
        params = {"channel": channel_id, "ts": thread_ts, "limit": "100"}
        if oldest:
            params["oldest"] = oldest

        while True:
            data = self._api_get(
                f"{_SLACK_API}/conversations.replies",
                token,
                params,
            )
            for msg in data.get("messages", []):
                ts = msg.get("ts", "")
                # The parent was already yielded; later pages need not repeat it.
                if ts == thread_ts or (oldest and ts and Decimal(ts) < Decimal(oldest)):
                    continue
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

            cursor = data.get("response_metadata", {}).get("next_cursor", "")
            if not cursor:
                break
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
            data = json.loads(resp.read().decode())
        if data.get("ok") is False:
            error = data.get("error", "unknown_error")
            raise RuntimeError(f"Slack API error: {error}")
        return data


register_connector(SlackConnector())
