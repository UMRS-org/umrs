"""Filesystem connector — indexes local/mounted directories.

This is the simplest connector: walk a directory tree, read files,
yield documents. Useful for HPC shared filesystems.
"""

from __future__ import annotations

import io
import logging
import mimetypes
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from . import (
    Connector,
    ConnectorConfig,
    ConnectorType,
    Document,
    SyncCheckpoint,
    register_connector,
)

logger = logging.getLogger(__name__)

# Default extensions to index
_DEFAULT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".sh",
    ".bash",
    ".csv",
    ".tsv",
    ".html",
    ".htm",
    ".xml",
    ".tex",
    ".bib",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".ts",
    ".go",
    ".rs",
    ".rb",
    ".r",
    ".jl",
    ".f90",
    ".f95",
    ".f03",
}

_MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB default
# Default per-sync document bound; an explicit null max_files stays unlimited.
_DEFAULT_MAX_FILES = 1000
_FILESYSTEM_CURSOR_PREFIX = "filesystem:"
_FILESYSTEM_CHECKPOINT_KEY = "filesystem"


def _path_cursor(relative_path: str) -> str:
    """Keep filesystem positions in their own cursor namespace."""
    return _FILESYSTEM_CURSOR_PREFIX + Path(relative_path).as_posix()


def _file_paths(root: Path, extensions: set[str]) -> list[Path]:
    """Return supported paths in stable, root-relative order."""
    paths = []
    for dirpath, _dirs, filenames in os.walk(root):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in extensions:
                paths.append(fpath)
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix())


def _completed_resume_position(state: dict, cursor: str) -> str | None:
    final_position = state.get("position", "")
    final_cursor = (
        _path_cursor(final_position) if final_position else _FILESYSTEM_CURSOR_PREFIX
    )
    if cursor == final_cursor:
        return None
    if cursor.startswith(_FILESYSTEM_CURSOR_PREFIX):
        return cursor.removeprefix(_FILESYSTEM_CURSOR_PREFIX)
    return state.get("start", "")


def _begin_traversal(
    checkpoint: SyncCheckpoint | None,
) -> tuple[str | None, bool]:
    """Return the saved position and whether this is an incomplete traversal."""
    if checkpoint is None:
        return None, False

    state = checkpoint.metadata.get(_FILESYSTEM_CHECKPOINT_KEY)
    cursor = checkpoint.cursor or ""
    complete = isinstance(state, dict) and state.get("complete") is True
    if complete:
        position = _completed_resume_position(state, cursor)
        resuming = position is not None
    else:
        resuming = cursor.startswith(_FILESYSTEM_CURSOR_PREFIX)
        position = cursor.removeprefix(_FILESYSTEM_CURSOR_PREFIX) if resuming else ""
    checkpoint.cursor = (
        _path_cursor(position) if position else _FILESYSTEM_CURSOR_PREFIX
    )
    checkpoint.metadata[_FILESYSTEM_CHECKPOINT_KEY] = {"complete": False}
    return (position or None) if resuming else None, resuming


def _position_or_empty(position: str | None) -> str:
    return position or ""


def _checkpoint_for_read(
    checkpoint: SyncCheckpoint | None, resuming: bool
) -> SyncCheckpoint | None:
    return None if resuming else checkpoint


def _end_traversal(
    checkpoint: SyncCheckpoint | None,
    complete: bool,
    start_position: str,
    last_position: str,
) -> None:
    if checkpoint is None:
        return
    checkpoint.metadata[_FILESYSTEM_CHECKPOINT_KEY] = {
        "complete": complete,
        "start": start_position,
        "position": last_position,
    }
    if complete and not last_position:
        checkpoint.cursor = _FILESYSTEM_CURSOR_PREFIX


def _is_before_checkpoint(mtime: datetime, checkpoint: SyncCheckpoint | None) -> bool:
    last_sync = checkpoint.last_sync if checkpoint else None
    if last_sync is None:
        return False
    if last_sync.tzinfo is None:
        last_sync = last_sync.replace(tzinfo=timezone.utc)
    return mtime < last_sync


def _extensions(config: ConnectorConfig) -> set[str]:
    return {
        f".{extension.lower().removeprefix('.')}"
        for extension in config.settings.get("extensions", _DEFAULT_EXTENSIONS)
    }


def _file_document(
    fpath: Path,
    rel: Path,
    stat: os.stat_result,
    mtime: datetime,
    content: str,
) -> Document:
    mime = mimetypes.guess_type(str(fpath))[0] or "text/plain"
    return Document(
        source_type=ConnectorType.FILESYSTEM,
        source_id=str(rel),
        title=str(rel),
        content=content,
        content_type=mime,
        metadata={"absolute_path": str(fpath)},
        last_modified=mtime,
        size_bytes=stat.st_size,
    )


def _read_file(
    fpath: Path,
    resolved_root: Path,
    max_size: int,
    checkpoint: SyncCheckpoint | None,
) -> tuple[os.stat_result, datetime, str] | None:
    """Return file data when the path is eligible, current, and readable."""
    try:
        fpath.resolve().relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError):
        return None

    try:
        stat = fpath.stat()
    except OSError:
        return None

    if stat.st_size > max_size:
        return None

    mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    # Include the checkpoint boundary: the runner deduplicates
    # unchanged content, while changes at this instant must not
    # be hidden by the next checkpoint's fresh timestamp.
    if _is_before_checkpoint(mtime, checkpoint):
        return None

    try:
        with fpath.open("rb") as file:
            raw_content = file.read(max_size + 1)
    except OSError as exc:
        logger.warning("Cannot read %s: %s", fpath, exc)
        return None
    if len(raw_content) > max_size:
        return None
    content = io.TextIOWrapper(
        io.BytesIO(raw_content), encoding="utf-8", errors="replace"
    ).read()
    return stat, mtime, content


class FilesystemConnector(Connector):
    """Walk a local directory and yield documents."""

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.FILESYSTEM

    @property
    def name(self) -> str:
        return "Filesystem"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        root = config.settings.get("root_path")
        if not root:
            errors.append("root_path is required in settings")
        elif not Path(root).is_dir():
            errors.append(f"root_path does not exist: {root}")
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        root = Path(config.settings["root_path"])
        resolved_root = root.resolve()
        extensions = _extensions(config)
        max_size = config.settings.get("max_file_size", _MAX_FILE_SIZE)
        max_files = config.settings.get("max_files", _DEFAULT_MAX_FILES)
        if max_files is not None and max_files <= 0:
            return
        emitted = 0
        resume_position, resuming = _begin_traversal(checkpoint)
        start_position = _position_or_empty(resume_position)
        last_position = start_position
        read_checkpoint = _checkpoint_for_read(checkpoint, resuming)
        paths = _file_paths(root, extensions)

        for index, fpath in enumerate(paths):
            rel = fpath.relative_to(root)
            relative_path = rel.as_posix()
            if resume_position is not None and relative_path <= resume_position:
                continue
            file_info = _read_file(fpath, resolved_root, max_size, read_checkpoint)
            if file_info is None:
                continue
            stat, mtime, content = file_info
            last_position = relative_path

            emitted += 1
            yield _file_document(fpath, rel, stat, mtime, content)
            if max_files is not None and emitted >= max_files:
                _end_traversal(
                    checkpoint, index + 1 == len(paths), start_position, last_position
                )
                return
        _end_traversal(checkpoint, True, start_position, last_position)

    def document_checkpoint_cursor(self, document: Document) -> str | None:
        return _path_cursor(document.source_id)

    def health_check(self, config: ConnectorConfig) -> bool:
        root = config.settings.get("root_path", "")
        return Path(root).is_dir()


register_connector(FilesystemConnector())
