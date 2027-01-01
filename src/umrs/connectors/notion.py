"""UMRS Notion connector — fetches pages from a Notion workspace.

No dependency on r4.
"""

from __future__ import annotations

import json
import logging
import urllib.parse
import urllib.request
from collections.abc import Iterator
from datetime import datetime, timezone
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

_NOTION_API = "https://api.notion.com/v1"
_NOTION_VERSION = "2022-06-28"
_DEFAULT_MAX_PAGES = 100
_SEARCH_CURSOR_KEY = "search_next_cursor"
_DATABASE_CURSOR_KEY = "database_next_cursor"
_BLOCK_PAGE_ID_KEY = "block_page_id"
_BLOCK_CURSOR_KEY = "block_next_cursor"
_BLOCK_TEXT_KEY = "block_text"
_SCAN_STARTED_KEY = "scan_started_at"
_BLOCK_STATE_KEYS = (_BLOCK_PAGE_ID_KEY, _BLOCK_CURSOR_KEY, _BLOCK_TEXT_KEY)


def _parse_last_edited(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _is_stale(last_modified: datetime | None, last_sync: datetime | None) -> bool:
    return (
        last_modified is not None
        and last_sync is not None
        and last_modified <= last_sync
    )


def _database_filter(
    operator_filter: dict[str, Any] | None,
    last_sync: datetime | None,
) -> dict[str, Any] | None:
    if last_sync is None:
        return operator_filter
    edit_filter = {
        "timestamp": "last_edited_time",
        "last_edited_time": {"after": last_sync.isoformat()},
    }
    if operator_filter:
        return {"and": [operator_filter, edit_filter]}
    return edit_filter


def _next_cursor(data: dict[str, Any], seen_cursors: set[str]) -> str | None:
    """Return an unconsumed cursor, or None when pagination must stop."""
    next_cursor = data.get("next_cursor", "")
    if not next_cursor or next_cursor in seen_cursors:
        return None
    seen_cursors.add(next_cursor)
    return next_cursor


def _search_has_more(data: dict[str, Any], checkpoint_reached: bool) -> bool:
    """Return whether search can continue past the current result page."""
    return bool(data.get("has_more")) and not checkpoint_reached


def _within_page_limit(max_pages: int | None, fetched_pages: int) -> bool:
    return max_pages is None or fetched_pages < max_pages


def _pending_cursor(
    checkpoint: SyncCheckpoint | None, key: str
) -> str | None:
    metadata = getattr(checkpoint, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    cursor = metadata.get(key)
    return cursor if isinstance(cursor, str) and cursor else None


def _set_pending_cursor(
    checkpoint: SyncCheckpoint | None, key: str, cursor: str | None
) -> None:
    if checkpoint is not None:
        # The runner merges metadata with the prior checkpoint, so null clears it.
        checkpoint.metadata[key] = cursor


def _block_resume(
    checkpoint: SyncCheckpoint | None, page_id: str
) -> tuple[SyncCheckpoint | None, str | None, str]:
    """Return the checkpoint and opaque text to resume for this page."""
    if checkpoint is None:
        return None, None, ""
    metadata = getattr(checkpoint, "metadata", None)
    if not isinstance(metadata, dict):
        return None, None, ""
    pending_page_id = metadata.get(_BLOCK_PAGE_ID_KEY)
    if pending_page_id and pending_page_id != page_id:
        # A different page owns the pending state; leave it untouched.
        return None, None, ""
    cursor = metadata.get(_BLOCK_CURSOR_KEY)
    if pending_page_id != page_id or not isinstance(cursor, str) or not cursor:
        return checkpoint, None, ""
    text = metadata.get(_BLOCK_TEXT_KEY)
    return checkpoint, cursor, text if isinstance(text, str) else ""


def _save_block_checkpoint(
    checkpoint: SyncCheckpoint | None,
    page_id: str,
    cursor: str | None,
    text: str,
) -> None:
    """Save only a capped page's cursor and text, or clear its block state."""
    if checkpoint is None:
        return
    metadata = getattr(checkpoint, "metadata", None)
    if not isinstance(metadata, dict):
        return
    if cursor is None and not any(key in metadata for key in _BLOCK_STATE_KEYS):
        return
    metadata[_BLOCK_PAGE_ID_KEY] = page_id if cursor else None
    metadata[_BLOCK_CURSOR_KEY] = cursor
    metadata[_BLOCK_TEXT_KEY] = text if cursor else None


def _block_request_state(cursor: str | None) -> tuple[dict[str, Any], set[str]]:
    if not cursor:
        return {}, set()
    return {"start_cursor": cursor}, {cursor}


def _combine_block_text(saved_text: str, text_parts: list[str]) -> str:
    text = "\n".join(text_parts)
    if saved_text:
        return saved_text + ("\n" + text if text else "")
    return text


def _is_resuming(metadata: dict[str, Any], key: str) -> bool:
    """Return whether the previous run stopped at its page limit."""
    return bool(
        metadata.get(key)
        or (metadata.get(_BLOCK_PAGE_ID_KEY) and metadata.get(_BLOCK_CURSOR_KEY))
    )


def _incremental_start(checkpoint: SyncCheckpoint) -> datetime | None:
    """Return the time after which edits have not been read yet.

    The runner advances last_sync after every capped run, but a resumed run
    never rereads earlier result pages. The start of the scan is then the
    older, correct bound for the first run after that scan.
    """
    scan_started = _parse_last_edited(checkpoint.metadata.get(_SCAN_STARTED_KEY))
    if checkpoint.last_sync is None or scan_started is None:
        return checkpoint.last_sync
    return min(checkpoint.last_sync, scan_started)


def _resume_result_page(
    checkpoint: SyncCheckpoint | None, key: str, body: dict[str, Any]
) -> tuple[datetime | None, set[str]]:
    if checkpoint is None:
        return None, set()
    pending_cursor = _pending_cursor(checkpoint, key)
    if pending_cursor:
        body["start_cursor"] = pending_cursor
    # Refetch a capped result with its original admission window; the runner
    # has advanced last_sync since the previous attempt.
    resuming = _is_resuming(checkpoint.metadata, key)
    last_sync = None if resuming else _incremental_start(checkpoint)
    return last_sync, {pending_cursor} if pending_cursor else set()


def _save_scan_start(
    checkpoint: SyncCheckpoint | None, key: str, started: str, resumed: bool
) -> None:
    """Keep the start of a scan until a later run has reread from it."""
    if checkpoint is None:
        return
    metadata = checkpoint.metadata
    if resumed:
        metadata.setdefault(_SCAN_STARTED_KEY, started)
    elif _is_resuming(metadata, key):
        metadata[_SCAN_STARTED_KEY] = started
    elif _SCAN_STARTED_KEY in metadata:
        # The runner merges metadata with the prior checkpoint: null clears it.
        metadata[_SCAN_STARTED_KEY] = None


class NotionConnector(Connector):
    """Fetches pages from a Notion workspace.

    Required credentials:
      - ``api_token``: Notion internal integration token

    Optional settings:
      - ``database_id``: Restrict sync to a specific database
      - ``filter``: JSON filter object for database queries
      - ``max_pages``: Maximum number of API requests per paginated operation
        (default: 100)
    """

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.NOTION

    @property
    def name(self) -> str:
        return "Notion"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        if not config.credentials.get("api_token"):
            errors.append("api_token credential is required")
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        token = config.credentials["api_token"]
        database_id = config.settings.get("database_id")
        max_pages = config.settings.get("max_pages", _DEFAULT_MAX_PAGES)
        key = _DATABASE_CURSOR_KEY if database_id else _SEARCH_CURSOR_KEY
        started = datetime.now(timezone.utc).isoformat()
        resumed = checkpoint is not None and _is_resuming(checkpoint.metadata, key)

        if database_id:
            pages = self._fetch_database(
                token, database_id, config, checkpoint, max_pages
            )
        else:
            pages = self._search_pages(token, config, checkpoint, max_pages)
        yield from pages
        _save_scan_start(checkpoint, key, started, resumed)

    def _search_pages(
        self,
        token: str,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None,
        max_pages: int | None = None,
    ) -> Iterator[Document]:
        """Search all pages accessible to the integration."""
        body: dict[str, Any] = {"filter": {"value": "page", "property": "object"}}
        last_sync, seen_cursors = _resume_result_page(
            checkpoint, _SEARCH_CURSOR_KEY, body
        )
        if last_sync:
            body["sort"] = {
                "direction": "descending",
                "timestamp": "last_edited_time",
            }
        fetched_pages = 0

        while _within_page_limit(max_pages, fetched_pages):
            data = self._api_post(f"{_NOTION_API}/search", token, body)
            fetched_pages += 1
            results = data.get("results", [])
            checkpoint_reached = False
            for page in results:
                last_edited = _parse_last_edited(page.get("last_edited_time"))
                if _is_stale(last_edited, last_sync):
                    checkpoint_reached = True
                    continue
                doc = self._page_to_doc(page, token, max_pages, checkpoint)
                if doc:
                    yield doc
                elif self._page_capped(checkpoint, page.get("id")):
                    # Leave before saving the next listing cursor: the next
                    # run must repeat this exact search request.
                    _set_pending_cursor(
                        checkpoint, _SEARCH_CURSOR_KEY, body.get("start_cursor")
                    )
                    return

            # Descending edit times make every later result stale too. The
            # whole boundary page has still been processed before stopping.
            next_cursor = None
            if _search_has_more(data, checkpoint_reached):
                next_cursor = _next_cursor(data, seen_cursors)
            _set_pending_cursor(checkpoint, _SEARCH_CURSOR_KEY, next_cursor)
            if next_cursor is None:
                break
            body["start_cursor"] = next_cursor

    @staticmethod
    def _page_capped(checkpoint: SyncCheckpoint | None, page_id: Any) -> bool:
        metadata = checkpoint.metadata if checkpoint else {}
        return bool(
            page_id
            and metadata.get(_BLOCK_PAGE_ID_KEY) == page_id
            and metadata.get(_BLOCK_CURSOR_KEY)
        )

    def _fetch_database(
        self,
        token: str,
        database_id: str,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None,
        max_pages: int | None = None,
    ) -> Iterator[Document]:
        """Query a specific Notion database for pages."""
        body: dict[str, Any] = {}
        last_sync, seen_cursors = _resume_result_page(
            checkpoint, _DATABASE_CURSOR_KEY, body
        )

        filter_obj = _database_filter(config.settings.get("filter"), last_sync)
        if filter_obj:
            body["filter"] = filter_obj
        fetched_pages = 0

        while _within_page_limit(max_pages, fetched_pages):
            url = f"{_NOTION_API}/databases/{database_id}/query"
            data = self._api_post(url, token, body)
            fetched_pages += 1
            results = data.get("results", [])
            for page in results:
                last_edited = _parse_last_edited(page.get("last_edited_time"))
                if _is_stale(last_edited, last_sync):
                    continue
                doc = self._page_to_doc(page, token, max_pages, checkpoint)
                if self._page_capped(checkpoint, page.get("id")):
                    # Refetch this result page on the next run. Keep the
                    # request cursor that admitted the capped page, rather
                    # than advancing past its unprocessed results.
                    _set_pending_cursor(
                        checkpoint, _DATABASE_CURSOR_KEY, body.get("start_cursor")
                    )
                    return
                if doc:
                    yield doc

            next_cursor = None
            if data.get("has_more"):
                next_cursor = _next_cursor(data, seen_cursors)
            _set_pending_cursor(checkpoint, _DATABASE_CURSOR_KEY, next_cursor)
            if next_cursor is None:
                break
            body["start_cursor"] = next_cursor

    def _page_to_doc(
        self,
        page: dict[str, Any],
        token: str,
        max_pages: int | None = None,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Document | None:
        """Convert a Notion page object to a Document."""
        page_id = page.get("id", "")
        url = page.get("url", "")

        # Extract title from properties
        title = ""
        props = page.get("properties", {})
        for prop in props.values():
            if prop.get("type") == "title":
                title_parts = prop.get("title", [])
                title = "".join(t.get("plain_text", "") for t in title_parts)
                break

        if not title:
            title = page_id

        content = self._fetch_page_content(page_id, token, max_pages, checkpoint)
        metadata = getattr(checkpoint, "metadata", None)
        if (
            isinstance(metadata, dict)
            and metadata.get(_BLOCK_PAGE_ID_KEY) == page_id
            and metadata.get(_BLOCK_CURSOR_KEY)
        ):
            return None

        return Document(
            source_type=ConnectorType.NOTION,
            source_id=f"notion:{page_id}",
            title=title,
            content=content,
            content_type="text/plain",
            metadata={
                "page_id": page_id,
                "created_time": page.get("created_time", ""),
                "last_edited_time": page.get("last_edited_time", ""),
            },
            url=url,
            last_modified=_parse_last_edited(page.get("last_edited_time")),
            status=DocumentStatus.FETCHED,
        )

    def _fetch_page_content(
        self,
        page_id: str,
        token: str,
        max_pages: int | None = None,
        checkpoint: SyncCheckpoint | None = None,
    ) -> str:
        """Fetch and concatenate a page's textual block children."""
        checkpoint, resumed_cursor, saved_text = _block_resume(checkpoint, page_id)
        text_parts: list[str] = []
        params, seen_cursors = _block_request_state(resumed_cursor)
        fetched_pages = 0
        next_cursor = resumed_cursor

        while _within_page_limit(max_pages, fetched_pages):
            data = self._api_get(
                f"{_NOTION_API}/blocks/{page_id}/children",
                token,
                params,
            )
            fetched_pages += 1
            for block in data.get("results", []):
                block_data = block.get(block.get("type", ""), {})
                rich_text = block_data.get("rich_text", [])
                text = "".join(part.get("plain_text", "") for part in rich_text)
                if text:
                    text_parts.append(text)

            if not data.get("has_more"):
                next_cursor = None
                break
            next_cursor = _next_cursor(data, seen_cursors)
            if next_cursor is None:
                # A repeated cursor was already consumed; never resume it.
                break
            params["start_cursor"] = next_cursor

        text = _combine_block_text(saved_text, text_parts)
        _save_block_checkpoint(checkpoint, page_id, next_cursor, text)
        return text

    def health_check(self, config: ConnectorConfig) -> bool:
        token = config.credentials.get("api_token", "")
        if not token:
            return False
        try:
            self._api_post(
                f"{_NOTION_API}/search",
                token,
                {"page_size": 1},
            )
            return True
        except Exception:
            return False

    @staticmethod
    def _api_get(
        url: str,
        token: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Make an authenticated GET request to Notion API."""
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Notion-Version": _NOTION_VERSION,
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return _read_json_response(resp, _MAX_JSON_RESPONSE_SIZE)

    @staticmethod
    def _api_post(
        url: str,
        token: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Make an authenticated POST request to Notion API."""
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Notion-Version": _NOTION_VERSION,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return _read_json_response(resp, _MAX_JSON_RESPONSE_SIZE)


register_connector(NotionConnector())
