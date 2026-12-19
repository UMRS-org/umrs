"""Read-only external data source adapters (ADR-131 D-2)."""

from .base import (
    ByteStream,
    ReadOnlySource,
    ReadOnlySourceAdapter,
    SourceAdapter,
    SourceEntry,
    SourceError,
    SourceLimitError,
    SourceNotFoundError,
    SourcePathError,
    SourceResponseError,
)
from .webdav import WebDAVAdapter, WebDAVSource, WebDavSource

__all__ = [
    "ByteStream",
    "ReadOnlySource",
    "ReadOnlySourceAdapter",
    "SourceAdapter",
    "SourceEntry",
    "SourceError",
    "SourceLimitError",
    "SourceNotFoundError",
    "SourcePathError",
    "SourceResponseError",
    "WebDAVAdapter",
    "WebDAVSource",
    "WebDavSource",
]
