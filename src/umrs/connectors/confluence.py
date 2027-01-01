"""UMRS Confluence connector — fetches pages from Atlassian Confluence.

No dependency on r4.
"""

from __future__ import annotations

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

# A sync without max_pages still gets a finite number of Confluence API pages.
_DEFAULT_MAX_API_PAGES = 100
_INITIAL_LISTING_NEXT_URL_KEY = "initial_listing_next_url"


def _parse_last_modified(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _start_offset(checkpoint: SyncCheckpoint | None) -> int:
    cursor = checkpoint.cursor if checkpoint else None
    if not cursor:
        return 0
    try:
        return int(cursor)
    except (ValueError, TypeError):
        return 0


def _checkpoint_time(checkpoint: SyncCheckpoint | None) -> datetime | None:
    if checkpoint is None:
        return None
    last_sync = _parse_last_modified(checkpoint.cursor)
    if last_sync is None:
        last_sync = checkpoint.last_sync
    if last_sync is not None and last_sync.tzinfo is None:
        last_sync = last_sync.replace(tzinfo=timezone.utc)
    return last_sync


def _pending_initial_listing_url(checkpoint: SyncCheckpoint | None) -> str | None:
    metadata = getattr(checkpoint, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    url = metadata.get(_INITIAL_LISTING_NEXT_URL_KEY)
    return url if isinstance(url, str) and url else None


def _set_pending_initial_listing_url(
    checkpoint: SyncCheckpoint | None, url: str | None
) -> None:
    if checkpoint is not None:
        # The runner merges metadata with the prior checkpoint, so null clears it.
        checkpoint.metadata[_INITIAL_LISTING_NEXT_URL_KEY] = url


def _initial_listing_resume(
    checkpoint: SyncCheckpoint | None, base_url: str
) -> tuple[str | None, datetime | None]:
    pending_url = _pending_initial_listing_url(checkpoint)
    if pending_url:
        pending_url = _next_page_url(base_url, pending_url)
        if pending_url is None:
            raise ValueError("unsafe pending Confluence initial-listing URL")
    last_sync = None if pending_url else _checkpoint_time(checkpoint)
    return pending_url, last_sync


def _page_cap_reached(fetched_pages: int, max_pages: int | None) -> bool:
    return (
        fetched_pages > 0
        and max_pages is not None
        and fetched_pages >= max_pages
    )


def _update_pending_initial_listing(
    checkpoint: SyncCheckpoint | None,
    config: ConnectorConfig,
    pending_url: str | None,
    last_sync: datetime | None,
    url: str,
    requested_urls: set[str],
    fetched_pages: int,
    max_pages: int | None,
) -> None:
    if pending_url:
        if url in requested_urls:
            _set_pending_initial_listing_url(checkpoint, None)
        elif _page_cap_reached(fetched_pages, max_pages) and url not in requested_urls:
            _set_pending_initial_listing_url(checkpoint, url)
        return
    if last_sync is not None or "max_pages" in config.settings:
        return
    if _page_cap_reached(fetched_pages, max_pages) and url not in requested_urls:
        _set_pending_initial_listing_url(checkpoint, url)


def _request_url(
    base_url: str,
    space_key: str,
    last_sync: datetime | None,
    start: int,
    limit: int,
) -> str:
    if last_sync is None:
        url = f"{base_url}/rest/api/content?start={start}&limit={limit}"
        url += "&expand=body.storage,version,space"
        if space_key:
            url += f"&spaceKey={urllib.parse.quote(space_key)}"
        return url

    cql_parts = ["type=page"]
    if space_key:
        cql_parts.append(f"space={space_key}")
    cql_parts.append(f'lastmodified >= "{last_sync.isoformat()}"')
    params = {
        "cql": " AND ".join(cql_parts) + " ORDER BY lastmodified ASC",
        "start": str(start),
        "limit": str(limit),
        "expand": "body.storage,version,space",
    }
    return f"{base_url}/rest/api/content/search?{urllib.parse.urlencode(params)}"


def _ports_match(
    base: urllib.parse.SplitResult,
    candidate: urllib.parse.SplitResult,
) -> bool:
    try:
        default_port = 443 if candidate.scheme == "https" else 80
        candidate_port = candidate.port if candidate.port is not None else default_port
        base_port = base.port if base.port is not None else default_port
    except ValueError:
        return False
    return candidate_port == base_port


def _next_page_url(base_url: str, next_link: Any) -> str | None:
    if not isinstance(next_link, str) or not next_link:
        return None

    url = urllib.parse.urljoin(f"{base_url}/", next_link)
    base = urllib.parse.urlsplit(base_url)
    candidate = urllib.parse.urlsplit(url)
    if candidate.scheme not in {"http", "https"} or candidate.scheme != base.scheme:
        return None
    if candidate.hostname != base.hostname:
        return None
    if not _ports_match(base, candidate):
        return None
    return url


def _page_start(url: str, fallback: int) -> int:
    values = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query).get("start")
    if not values:
        return fallback
    try:
        return int(values[0])
    except ValueError:
        return fallback


def _next_request(
    data: dict[str, Any],
    results: list[dict[str, Any]],
    base_url: str,
    space_key: str,
    last_sync: datetime | None,
    start: int,
    limit: int,
) -> tuple[str, int] | None:
    next_link = (data.get("_links") or {}).get("next")
    if next_link:
        next_url = _next_page_url(base_url, next_link)
        if next_url is None:
            return None
        return next_url, _page_start(next_url, start + limit)

    size = data.get("size", 0)
    if not results or size < limit:
        return None
    start += limit
    return _request_url(base_url, space_key, last_sync, start, limit), start


def _page_document(
    page: dict[str, Any],
    base_url: str,
    last_sync: datetime | None,
) -> Document | None:
    page_id = page.get("id", "")
    last_modified = _parse_last_modified(page.get("version", {}).get("when"))
    if (
        last_modified is not None
        and last_sync is not None
        and last_modified < last_sync
    ):
        return None

    title = page.get("title", "")
    body = page.get("body", {}).get("storage", {}).get("value", "")
    space = page.get("space", {}).get("key", "")
    return Document(
        source_type=ConnectorType.CONFLUENCE,
        source_id=f"confluence:{page_id}",
        title=title,
        content=body,
        content_type="text/html",
        metadata={
            "space": space,
            "page_id": page_id,
            "version": page.get("version", {}).get("number", 0),
        },
        url=f"{base_url}/pages/{page_id}",
        last_modified=last_modified,
        status=DocumentStatus.FETCHED,
    )


class ConfluenceConnector(Connector):
    """Fetches pages from Atlassian Confluence Cloud or Server.

    Required config settings:
      - ``base_url``: Confluence base URL (e.g. ``https://mysite.atlassian.net/wiki``)
      - ``space_key``: Space to sync (optional, syncs all if empty)

    Optional settings:
      - ``max_pages``: Maximum number of API pages to fetch per sync
        (default: 100). This budget counts API pages, not emitted documents.

    Required credentials:
      - ``email``: Atlassian account email
      - ``api_token``: Atlassian API token
    """

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.CONFLUENCE

    @property
    def name(self) -> str:
        return "Confluence"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        if not config.settings.get("base_url"):
            errors.append("base_url is required")
        if not config.credentials.get("email"):
            errors.append("email credential is required")
        if not config.credentials.get("api_token"):
            errors.append("api_token credential is required")
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        base_url = config.settings["base_url"].rstrip("/")
        space_key = config.settings.get("space_key", "")
        email = config.credentials["email"]
        api_token = config.credentials["api_token"]

        pending_url, last_sync = _initial_listing_resume(checkpoint, base_url)
        start = 0 if pending_url else _start_offset(checkpoint)
        limit = 25
        max_pages = config.settings.get("max_pages", _DEFAULT_MAX_API_PAGES)

        url = pending_url or _request_url(base_url, space_key, last_sync, start, limit)
        requested_urls: set[str] = set()
        fetched_pages = 0
        while url not in requested_urls and (
            max_pages is None or fetched_pages < max_pages
        ):
            requested_urls.add(url)
            data = self._api_get(url, email, api_token)
            fetched_pages += 1

            results = data.get("results", [])
            for page in results:
                doc = _page_document(page, base_url, last_sync)
                if doc is not None:
                    yield doc

            # Pagination
            next_request = _next_request(
                data, results, base_url, space_key, last_sync, start, limit
            )
            if next_request is None:
                break
            url, start = next_request

        _update_pending_initial_listing(
            checkpoint,
            config,
            pending_url,
            last_sync,
            url,
            requested_urls,
            fetched_pages,
            max_pages,
        )

    def document_checkpoint_cursor(self, document: Document) -> str | None:
        if document.last_modified is None:
            return None
        return document.last_modified.isoformat()

    def health_check(self, config: ConnectorConfig) -> bool:
        base_url = config.settings.get("base_url", "").rstrip("/")
        email = config.credentials.get("email", "")
        api_token = config.credentials.get("api_token", "")
        if not base_url or not email or not api_token:
            return False
        try:
            self._api_get(f"{base_url}/rest/api/space?limit=1", email, api_token)
            return True
        except Exception:
            return False

    @staticmethod
    def _api_get(url: str, email: str, api_token: str) -> dict[str, Any]:
        """Make an authenticated GET request to Confluence REST API."""
        import base64

        auth = base64.b64encode(f"{email}:{api_token}".encode()).decode()
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Basic {auth}",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return _read_json_response(resp, _MAX_JSON_RESPONSE_SIZE)


register_connector(ConfluenceConnector())
