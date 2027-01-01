"""UMRS Google Drive connector — fetches documents from Google Drive.

No dependency on r4.
"""

from __future__ import annotations

import re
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

_DRIVE_API = "https://www.googleapis.com/drive/v3"
_MAX_FILE_SIZE = 10_000_000  # 10 MB media response limit
# A sync without max_files still gets a finite number of Drive API pages.
_DEFAULT_MAX_API_PAGES = 100
_PAGE_TOKEN_KEY = "next_page_token"
_RFC3339_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})[Tt](?P<time>\d{2}:\d{2}:\d{2})"
    r"(?P<fraction>\.\d+)?(?P<zone>[Zz]|[+-]\d{2}:\d{2})$"
)


def _modified_time_key(value: Any) -> datetime | None:
    """Return a comparable UTC datetime for a valid RFC3339 timestamp."""
    if not isinstance(value, str):
        return None
    match = _RFC3339_RE.fullmatch(value)
    if match is None:
        return None
    zone = "+00:00" if match.group("zone") in {"Z", "z"} else match.group("zone")
    try:
        return datetime.fromisoformat(
            f"{match.group('date')}T{match.group('time')}"
            f"{match.group('fraction') or ''}{zone}"
        ).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _max_files(config: ConnectorConfig) -> int | None:
    """Return the optional per-sync emitted-document budget."""
    if "max_files" not in config.settings:
        return None
    value = config.settings["max_files"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("max_files must be a non-negative integer")
    return value


def _checkpoint_modified_time(checkpoint: SyncCheckpoint | None) -> str | None:
    """Use a valid RFC3339 cursor, falling back to the durable last-sync time."""
    if checkpoint is None:
        return None
    cursor = checkpoint.cursor
    if _modified_time_key(cursor) is not None:
        return cursor
    last_sync = checkpoint.last_sync
    if last_sync is None:
        return None
    if last_sync.tzinfo is None:
        last_sync = last_sync.replace(tzinfo=timezone.utc)
    return last_sync.astimezone(timezone.utc).isoformat()


def _pending_page_token(
    checkpoint: SyncCheckpoint | None, max_files: int | None
) -> str | None:
    if max_files is not None:
        return None
    metadata = getattr(checkpoint, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    token = metadata.get(_PAGE_TOKEN_KEY)
    return token if isinstance(token, str) and token else None


def _set_pending_page_token(
    checkpoint: SyncCheckpoint | None,
    token: str | None,
    max_files: int | None,
    checkpoint_time: str | None,
) -> None:
    if checkpoint is not None and max_files is None and checkpoint_time is None:
        # The runner merges metadata with the prior checkpoint, so null clears it.
        checkpoint.metadata[_PAGE_TOKEN_KEY] = token


def _is_stale(
    modified_time: Any,
    checkpoint_time: str | None,
    *,
    exclude_checkpoint: bool = False,
) -> bool:
    modified_key = _modified_time_key(modified_time)
    checkpoint_key = _modified_time_key(checkpoint_time)
    if modified_key is None or checkpoint_key is None:
        return False
    if exclude_checkpoint:
        return modified_key <= checkpoint_key
    return modified_key < checkpoint_key


def _drive_query(config: ConnectorConfig, checkpoint_time: str | None) -> str:
    query_parts: list[str] = ["trashed=false"]
    folder_id = config.settings.get("folder_id", "")
    mime_types = config.settings.get("mime_types", [])
    if folder_id:
        query_parts.append(f"'{folder_id}' in parents")
    if mime_types:
        mime_clauses = " or ".join(f"mimeType='{m}'" for m in mime_types)
        query_parts.append(f"({mime_clauses})")
    if checkpoint_time:
        query_parts.append(f"modifiedTime >= '{checkpoint_time}'")
    return " and ".join(query_parts)


def _list_request_params(
    query: str,
    checkpoint_time: str | None,
    page_token: str | None,
    include_shared: bool,
) -> dict[str, str]:
    params = {
        "q": query,
        "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size,webViewLink)",
        "pageSize": "100",
    }
    if checkpoint_time:
        params["orderBy"] = "modifiedTime asc"
    if page_token:
        params["pageToken"] = page_token
    if include_shared:
        params["includeItemsFromAllDrives"] = "true"
        params["supportsAllDrives"] = "true"
    return params


class GoogleDriveConnector(Connector):
    """Fetches documents from Google Drive.

    Required credentials:
      - ``access_token``: OAuth2 access token (or service account token)

    Optional settings:
      - ``folder_id``: Restrict sync to a specific folder
      - ``mime_types``: List of MIME types to include
      - ``include_shared``: Include shared drives (default: false)
      - ``max_files``: Maximum documents emitted per sync (default: unbounded).
        Without it, at most 100 API pages are fetched per sync; API pages are
        distinct from emitted documents.
    """

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.GOOGLE_DRIVE

    @property
    def name(self) -> str:
        return "Google Drive"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        if not config.credentials.get("access_token"):
            errors.append("access_token credential is required")
        try:
            _max_files(config)
        except ValueError as exc:
            errors.append(str(exc))
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        token = config.credentials["access_token"]
        max_files = _max_files(config)
        if max_files == 0:
            return
        pending_page_token = _pending_page_token(checkpoint, max_files)
        checkpoint_time = (
            None if pending_page_token else _checkpoint_modified_time(checkpoint)
        )
        emitted = 0
        for file in self._list_files(
            config, token, checkpoint_time, checkpoint, pending_page_token
        ):
            if _is_stale(
                file.get("modifiedTime"),
                checkpoint_time,
                exclude_checkpoint=max_files is not None,
            ):
                continue
            doc = self._file_to_doc(file, token)
            if doc:
                yield doc
                emitted += 1
                if max_files is not None and emitted >= max_files:
                    return

    def _list_files(
        self,
        config: ConnectorConfig,
        token: str,
        checkpoint_time: str | None,
        checkpoint: SyncCheckpoint | None = None,
        pending_page_token: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        include_shared = config.settings.get("include_shared", False)
        max_files = _max_files(config)
        if max_files == 0:
            return
        query = _drive_query(config, checkpoint_time)

        # Only a default-capped initial listing resumes its unconsumed token.
        page_token = pending_page_token
        seen_page_tokens = {page_token} if page_token else set()
        fetched_pages = 0
        page_budget = None if max_files is not None else _DEFAULT_MAX_API_PAGES

        while page_budget is None or fetched_pages < page_budget:
            params = _list_request_params(
                query, checkpoint_time, page_token, include_shared
            )
            if max_files is not None:
                params["orderBy"] = "modifiedTime asc"

            data = self._api_get(f"{_DRIVE_API}/files", token, params)
            fetched_pages += 1
            files = data.get("files", [])
            yield from files

            page_token = data.get("nextPageToken")
            if page_token in seen_page_tokens:
                page_token = None
            _set_pending_page_token(checkpoint, page_token, max_files, checkpoint_time)
            if not page_token:
                break
            seen_page_tokens.add(page_token)

    def document_checkpoint_cursor(self, document: Document) -> str | None:
        modified_time = document.metadata.get("modified_time")
        if (
            not isinstance(modified_time, str)
            or _modified_time_key(modified_time) is None
        ):
            return None
        return modified_time

    def _file_to_doc(
        self,
        file_info: dict[str, Any],
        token: str,
    ) -> Document | None:
        """Convert a Drive file entry to a Document."""
        file_id = file_info.get("id", "")
        name = file_info.get("name", "")
        mime_type = file_info.get("mimeType", "application/octet-stream")
        size = int(file_info.get("size", 0))
        url = file_info.get("webViewLink", "")

        # Google Docs/Sheets/Slides → export as text
        export_mime = self._export_mime(mime_type)
        content = ""

        if export_mime:
            content = self._export_file(file_id, export_mime, token)
        elif mime_type.startswith("text/") and size <= _MAX_FILE_SIZE:
            content = self._download_file(file_id, token)

        if content is None:
            return None

        return Document(
            source_type=ConnectorType.GOOGLE_DRIVE,
            source_id=f"gdrive:{file_id}",
            title=name,
            content=content,
            content_type=export_mime or mime_type,
            metadata={
                "file_id": file_id,
                "mime_type": mime_type,
                "modified_time": file_info.get("modifiedTime", ""),
            },
            url=url,
            size_bytes=size,
            status=DocumentStatus.FETCHED,
        )

    @staticmethod
    def _export_mime(mime_type: str) -> str:
        """Map Google Workspace MIME types to export formats."""
        mapping = {
            "application/vnd.google-apps.document": "text/plain",
            "application/vnd.google-apps.spreadsheet": "text/csv",
            "application/vnd.google-apps.presentation": "text/plain",
        }
        return mapping.get(mime_type, "")

    def _export_file(self, file_id: str, mime_type: str, token: str) -> str | None:
        """Export a Google Workspace file to the specified MIME type."""
        params = {"mimeType": mime_type}
        url = f"{_DRIVE_API}/files/{file_id}/export"
        return self._api_get_text(url, token, params)

    def _download_file(self, file_id: str, token: str) -> str | None:
        """Download a regular file's content."""
        url = f"{_DRIVE_API}/files/{file_id}"
        return self._api_get_text(url, token, {"alt": "media"})

    def health_check(self, config: ConnectorConfig) -> bool:
        token = config.credentials.get("access_token", "")
        if not token:
            return False
        try:
            self._api_get(
                f"{_DRIVE_API}/about",
                token,
                {"fields": "user"},
            )
            return True
        except Exception:
            return False

    @staticmethod
    def _api_get(
        url: str,
        token: str,
        params: dict[str, str],
    ) -> dict[str, Any]:
        """Authenticated GET returning JSON."""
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
            return _read_json_response(resp, _MAX_JSON_RESPONSE_SIZE)

    @staticmethod
    def _api_get_text(
        url: str,
        token: str,
        params: dict[str, str],
    ) -> str | None:
        """Authenticated GET returning plain text."""
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            content = resp.read(_MAX_FILE_SIZE + 1)
            if len(content) > _MAX_FILE_SIZE:
                return None
            return content.decode(errors="replace")


register_connector(GoogleDriveConnector())
