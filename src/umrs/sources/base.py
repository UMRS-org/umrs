"""The read-only interface shared by external data source adapters.

Adapters deliberately know nothing about routes, credential storage, or jobs.
Callers provide those concerns, along with the transport, when constructing an
adapter.  Paths in :class:`SourceEntry` are relative to the source root and use
POSIX separators on every platform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import BinaryIO, Protocol, runtime_checkable


class SourceError(RuntimeError):
    """Base class for errors reported by a source adapter."""


class SourcePathError(SourceError, ValueError):
    """A path would escape the configured source root or is malformed."""


class SourceLimitError(SourceError):
    """A source listing exceeded one of the caller's resource limits."""


class SourceNotFoundError(SourceError, FileNotFoundError):
    """The requested remote object does not exist."""


class SourceResponseError(SourceError):
    """The remote server returned an unusable response."""


@dataclass(frozen=True, slots=True)
class SourceEntry:
    """Metadata for one remote file or directory.

    ``version`` (also exposed as ``remote_version``) is the server's ETag when
    available, otherwise its modification time.  It is opaque: callers must not
    interpret it as a content hash.  ``size`` is unknown for directories and
    for servers which do not provide a content length.
    """

    name: str
    path: str
    is_dir: bool
    size: int | None = None
    version: str | None = None
    content_type: str | None = None

    @property
    def remote_version(self) -> str | None:
        """The ETag or modification time supplied by the remote server."""

        return self.version

    @property
    def etag(self) -> str | None:
        """The remote version when it is an ETag."""

        return self.version


@runtime_checkable
class ReadOnlySource(Protocol):
    """Structural interface implemented by every read-only source."""

    def list(self, path: str = "") -> list[SourceEntry]:
        """List the immediate children of a directory."""
        ...

    def stat(self, path: str) -> SourceEntry:
        """Return metadata for one file or directory."""
        ...

    def open(self, path: str, offset: int = 0) -> BinaryIO:
        """Open a file for reading, optionally starting at a byte offset."""
        ...

    def checksum(self, path: str) -> str | None:
        """Return a server-provided checksum, or ``None`` when unavailable."""
        ...


class SourceAdapter(ABC):
    """Read-only operations implemented by every external source kind."""

    @abstractmethod
    def list(self, path: str = "") -> list[SourceEntry]:
        """Return the immediate children of a directory."""

    @abstractmethod
    def stat(self, path: str) -> SourceEntry:
        """Return metadata for one file or directory."""

    @abstractmethod
    def open(self, path: str, offset: int = 0) -> BinaryIO:
        """Open a remote file as a byte stream, optionally at ``offset``."""

    @abstractmethod
    def checksum(self, path: str) -> str | None:
        """Return a server-provided checksum, or ``None`` when unavailable."""


# Descriptive aliases keep the interface convenient for either naming style.
ReadOnlySourceAdapter = ReadOnlySource
ByteStream = Iterator[bytes]
