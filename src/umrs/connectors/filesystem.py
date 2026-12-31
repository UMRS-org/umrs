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


def _is_before_checkpoint(mtime: datetime, checkpoint: SyncCheckpoint | None) -> bool:
    last_sync = checkpoint.last_sync if checkpoint else None
    if last_sync is None:
        return False
    if last_sync.tzinfo is None:
        last_sync = last_sync.replace(tzinfo=timezone.utc)
    return mtime < last_sync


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
        extensions = {
            f".{extension.lower().removeprefix('.')}"
            for extension in config.settings.get("extensions", _DEFAULT_EXTENSIONS)
        }
        max_size = config.settings.get("max_file_size", _MAX_FILE_SIZE)
        max_files = config.settings.get("max_files", _DEFAULT_MAX_FILES)
        emitted = 0

        for dirpath, _dirs, filenames in os.walk(root):
            for fname in filenames:
                if max_files is not None and emitted >= max_files:
                    return
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in extensions:
                    continue
                file_info = _read_file(fpath, resolved_root, max_size, checkpoint)
                if file_info is None:
                    continue
                stat, mtime, content = file_info

                mime = mimetypes.guess_type(str(fpath))[0] or "text/plain"
                rel = fpath.relative_to(root)
                emitted += 1
                yield Document(
                    source_type=ConnectorType.FILESYSTEM,
                    source_id=str(rel),
                    title=str(rel),
                    content=content,
                    content_type=mime,
                    metadata={"absolute_path": str(fpath)},
                    last_modified=mtime,
                    size_bytes=stat.st_size,
                )

    def health_check(self, config: ConnectorConfig) -> bool:
        root = config.settings.get("root_path", "")
        return Path(root).is_dir()


register_connector(FilesystemConnector())
