"""Read-only WebDAV (RFC 4918) source adapter.

The adapter uses a caller-owned, requests-compatible HTTP session.  It never
constructs a session, stores credentials, follows redirects, or issues a
write method.  WebDAV responses are parsed with ``defusedxml`` and all paths,
including paths returned in ``href`` elements, are confined to ``root_path``.
"""

from __future__ import annotations

import io
import posixpath
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit
from xml.etree.ElementTree import TreeBuilder  # builds only; defusedxml parses

from defusedxml import ElementTree

from .base import (
    SourceAdapter,
    SourceEntry,
    SourceError,
    SourceLimitError,
    SourceNotFoundError,
    SourcePathError,
    SourceResponseError,
)

_ALLOWED_METHODS = frozenset({"PROPFIND", "GET", "HEAD"})
_DEFAULT_MAX_ENTRIES = 1000
_DEFAULT_MAX_BYTES = 4 * 1024 * 1024
#: An answer about one file (stat, checksum).
_MAX_STAT_BYTES = 256 * 1024
#: Elements and attributes of one answer: a listing of 1000 entries has about
#: 20 for each.
_MAX_NODES = 100_000
_MAX_DEPTH = 32
#: The parser writes the namespace into every name, so names are bounded too:
#: one namespace, and all names of an answer together (a full listing has
#: about 1 MiB).
_MAX_NAMESPACE = 1024
_MAX_NAME_CHARS = 8 * 1024 * 1024
#: One tag and the text after it; an href takes 12 KiB at most.
_MAX_TAG_BYTES = 16 * 1024
_FEED_BYTES = 64 * 1024

_LIST_BODY = b"""<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">
  <d:prop>
    <d:resourcetype/><d:getcontentlength/><d:getetag/>
    <d:getlastmodified/><d:getcontenttype/><oc:checksums/>
  </d:prop>
</d:propfind>
"""
_STAT_BODY = _LIST_BODY
_CHECKSUM_BODY = b"""<?xml version="1.0" encoding="utf-8"?>
<d:propfind xmlns:d="DAV:" xmlns:oc="http://owncloud.org/ns">
  <d:prop><oc:checksums/></d:prop>
</d:propfind>
"""


def _local_name(tag: object) -> str:
    """Return an XML tag's local name without assuming a namespace prefix."""

    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


class _BoundedBuilder(TreeBuilder):
    """Stops the parse of an answer with too many nodes, too deep ones or too
    long names."""

    def __init__(self) -> None:
        super().__init__()
        self._nodes = self._depth = self._name_chars = 0

    def start_ns(self, _prefix: Any, uri: Any) -> None:
        if len(uri or "") > _MAX_NAMESPACE:
            raise SourceLimitError("WebDAV response has a too long namespace")

    def start(self, tag: Any, attrs: Any) -> Any:
        self._nodes += 1 + len(attrs)
        self._depth += 1
        if self._nodes > _MAX_NODES or self._depth > _MAX_DEPTH:
            raise SourceLimitError("WebDAV response has too many XML elements")
        self._name_chars += len(tag) + sum(map(len, attrs))
        if self._name_chars > _MAX_NAME_CHARS:
            raise SourceLimitError("WebDAV response has too long XML names")
        return super().start(tag, attrs)

    def end(self, tag: Any) -> Any:
        self._depth -= 1
        return super().end(tag)


def _require_short_tags(payload: bytes) -> None:
    """Refuse a tag that is long in itself: the parser handles a whole one,
    every attribute times its namespace, before it calls the builder. The
    check needs an encoding with ``<`` as one byte; UTF-16 has NUL bytes."""
    if b"\0" in payload:
        raise SourceResponseError("WebDAV XML response is not UTF-8")
    tags = (part for part in payload.split(b"<") if not part.startswith(b"!--"))
    if max(map(len, tags), default=0) > _MAX_TAG_BYTES:
        raise SourceLimitError("WebDAV response has a too long XML tag")


def _parse(payload: bytes) -> Any:
    _require_short_tags(payload)
    parser = ElementTree.DefusedXMLParser(
        target=_BoundedBuilder(),
        forbid_dtd=True,
        forbid_entities=True,
        forbid_external=True,
    )
    try:
        # In pieces: a refusal ends the parse only at the end of one.
        for start in range(0, len(payload), _FEED_BYTES):
            parser.feed(payload[start : start + _FEED_BYTES])
        return parser.close()
    except SourceLimitError:
        raise
    except Exception as exc:
        raise SourceResponseError("invalid or unsafe WebDAV XML response") from exc


def _text(element: Any, names: set[str]) -> str | None:
    """The text of the first direct child in *names* that has any. No reader
    here walks a subtree: nested elements would be read again and again."""
    for child in element:
        if _local_name(child.tag) in names and child.text:
            value = child.text.strip()
            if value:
                return value
    return None


def _responses(document: Any, max_entries: int) -> Iterator[Any]:
    """The answer's entries, one more than *max_entries* at most: a listing
    names the directory itself too. Unusable ones count as well."""
    if _local_name(getattr(document, "tag", "")) != "multistatus":
        raise SourceResponseError("WebDAV response is not a multistatus document")
    found = (child for child in document if _local_name(child.tag) == "response")
    for count, element in enumerate(found):
        if count > max_entries:
            raise SourceLimitError(
                "WebDAV listing exceeds the configured cap: entry limit"
            )
        yield element


def _property(response: Any) -> Any | None:
    """Select a successful propstat, accepting servers which omit status."""

    propstats = [p for p in response if _local_name(p.tag) == "propstat"]
    for propstat in propstats:
        prop = _direct_child(propstat, "prop")
        if prop is not None and _successful_propstat(propstat):
            return prop
    return _direct_child(response, "prop")


def _direct_child(element: Any, name: str) -> Any | None:
    return next((child for child in element if _local_name(child.tag) == name), None)


def _successful_propstat(propstat: Any) -> bool:
    status = _text(propstat, {"status"})
    return status is None or " 200 " in f" {status} "


def _fully_unquote(value: str) -> str:
    """Decode until stable so nested encoded traversal cannot hide a segment."""

    for _ in range(32):
        decoded = unquote(value)
        if decoded == value:
            return value
        value = decoded
    raise SourcePathError("too many layers of URL encoding")


def _normalised_path(value: str) -> str:
    value = _fully_unquote(value)
    if "\x00" in value or "\\" in value:
        raise SourcePathError("NUL and backslash are not valid source path characters")
    if any(part == ".." for part in value.split("/")):
        raise SourcePathError("parent traversal is not allowed")
    return posixpath.normpath("/" + value.lstrip("/"))


def _relative_to_root(value: str, root: str) -> str:
    path = _normalised_path(value)
    root = _normalised_path(root)
    if path == root:
        return ""
    prefix = "/" if root == "/" else root + "/"
    if not path.startswith(prefix):
        raise SourcePathError("path is outside the source root")
    return path[len(prefix) :]


def _close_response(response: Any) -> None:
    close = getattr(response, "close", None)
    if close is not None:
        close()


def _check_status(response: Any) -> None:
    status = int(getattr(response, "status_code", 200))
    if 200 <= status < 300:
        return
    if status == 404:
        raise SourceNotFoundError("remote object was not found")
    raise SourceResponseError(f"WebDAV request failed with HTTP status {status}")


def _response_chunks(response: Any) -> Iterator[Any]:
    """Yield response bytes without asking a transport to buffer the body."""

    raw = getattr(response, "raw", None)
    # requests consumes ``raw`` before returning when ``stream=False``.  In
    # that case iter_content() serves the cached body instead of an empty raw
    # stream; streaming responses still take the zero-copy raw path.
    if raw is not None and not getattr(response, "_content_consumed", False):
        while chunk := raw.read(64 * 1024):
            yield chunk
        return
    iterator = getattr(response, "iter_bytes", None)
    if iterator is not None:
        yield from iterator()
        return
    iterator = getattr(response, "iter_content", None)
    if iterator is not None:
        yield from iterator(chunk_size=64 * 1024)
        return
    content = getattr(response, "content", b"")
    yield content() if callable(content) else content


def _read_bounded(response: Any, limit: int) -> bytes:
    """Read an XML response without allowing an unbounded response body."""

    chunks: list[bytes] = []
    total = 0
    for chunk in _response_chunks(response):
        if not chunk:
            continue
        chunk = chunk.encode() if isinstance(chunk, str) else bytes(chunk)
        total += len(chunk)
        if total > limit:
            raise SourceLimitError("WebDAV response exceeds the byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


class _ResponseStream:
    """A closeable byte stream over a caller-supplied HTTP response."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self._stream = getattr(response, "raw", None)
        self._iterator: Iterator[bytes] | None = None
        self._buffer = bytearray()
        if self._stream is not None and getattr(response, "_content_consumed", False):
            self._stream = None
        if self._stream is None:
            chunks = getattr(response, "iter_bytes", None)
            if chunks is not None:
                self._iterator = iter(chunks())
            else:
                chunks = getattr(response, "iter_content", None)
                if chunks is not None:
                    self._iterator = iter(chunks(chunk_size=64 * 1024))
                else:
                    content = getattr(response, "content", b"")
                    content = content() if callable(content) else content
                    content = content.encode() if isinstance(content, str) else content
                    self._stream = io.BytesIO(content)

    def _next_chunk(self) -> bytes:
        if self._stream is not None:
            return self._stream.read(64 * 1024)
        if self._iterator is None:
            return b""
        return next(self._iterator, b"")

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks = [bytes(self._buffer)]
            self._buffer.clear()
            while chunk := self._next_chunk():
                chunks.append(chunk)
            return b"".join(chunks)
        while len(self._buffer) < size:
            chunk = self._next_chunk()
            if not chunk:
                break
            self._buffer.extend(chunk)
        result = bytes(self._buffer[:size])
        del self._buffer[:size]
        return result

    def limit(self, seconds: float) -> None:
        """Let the body take *seconds* from now, where the transport has such
        a limit (``egress.GuardedResponse``)."""

        limit = getattr(self._response, "limit", None)
        if limit is not None:
            limit(seconds)

    def close(self) -> None:
        try:
            if self._stream is not None:
                self._stream.close()
        finally:
            _close_response(self._response)

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[bytes]:
        while chunk := self.read(64 * 1024):
            yield chunk


def _is_directory(prop: Any) -> bool:
    resource_type = _direct_child(prop, "resourcetype")
    return (
        resource_type is not None
        and _direct_child(resource_type, "collection") is not None
    )


def _checksum_text(prop: Any) -> str | None:
    """``checksums`` holds ``checksum`` elements, or the text itself."""

    checksums = _direct_child(prop, "checksums")
    inner = _text(checksums, {"checksum"}) if checksums is not None else None
    return inner or _text(prop, {"checksum"}) or _text(prop, {"checksums"})


def _content_size(prop: Any, is_dir: bool) -> int | None:
    if is_dir:
        return None
    size_text = _text(prop, {"getcontentlength", "size"})
    if not size_text:
        return None
    try:
        return max(0, int(size_text))
    except ValueError as exc:
        raise SourceError("invalid content length in WebDAV response") from exc


def _entry_cost(entry: SourceEntry) -> int:
    """What an entry holds in memory (never the size its file declares)."""

    texts = (entry.name, entry.path, entry.version, entry.content_type)
    return sum(len(text or "") for text in texts)


def _range_start(response: Any) -> int | None:
    """The first byte a 206 answer says it holds."""

    headers = getattr(response, "headers", None) or {}
    named = {str(name).lower(): value for name, value in headers.items()}
    unit, _, rest = str(named.get("content-range", "")).partition(" ")
    first = rest.partition("-")[0].strip()
    return int(first) if unit == "bytes" and first.isdecimal() else None


def _require_range(response: Any, offset: int) -> None:
    """A resumed read must go on at *offset*, and nowhere else."""

    if int(getattr(response, "status_code", 200)) != 206:
        raise SourceError("WebDAV server ignored the requested Range")
    if _range_start(response) != offset:
        raise SourceError("WebDAV server answered another byte range")


def _listing_limits(
    max_entries: int,
    max_bytes: int,
    max_listing_bytes: int | None,
    max_response_bytes: int | None,
) -> tuple[int, int, int]:
    if max_listing_bytes is not None:
        max_bytes = max_listing_bytes
    if max_response_bytes is None:
        max_response_bytes = max_bytes
    if max_entries < 1 or max_bytes < 1 or max_response_bytes < 1:
        raise ValueError("listing limits must be positive")
    return max_entries, max_bytes, max_response_bytes


class WebDAVSource(SourceAdapter):
    """A confined, read-only WebDAV source.

    ``credential`` is passed as the session's per-request ``auth`` value (for
    example ``(username, app_password)``).  ``session`` must be supplied by the
    caller; this is what lets the same adapter run in either ADR-131 lane.
    """

    def __init__(
        self,
        base_url: str,
        root_path: str = "/",
        credential: Any = None,
        session: Any = None,
        *,
        auth: Any = None,
        max_entries: int = _DEFAULT_MAX_ENTRIES,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        max_listing_bytes: int | None = None,
        max_response_bytes: int | None = None,
        timeout: float = 30.0,
    ) -> None:
        if session is None:
            raise ValueError("a caller-owned HTTP session is required")
        if credential is not None and auth is not None:
            raise ValueError("pass only one of credential and auth")
        max_entries, max_bytes, max_response_bytes = _listing_limits(
            max_entries, max_bytes, max_listing_bytes, max_response_bytes
        )
        parts = urlsplit(base_url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("base_url must be an absolute HTTP(S) URL")
        if parts.query or parts.fragment:
            raise ValueError("base_url must not contain a query or fragment")
        self.base_url = base_url.rstrip("/")
        self.root_path = _normalised_path(root_path)
        self.credential = credential if credential is not None else auth
        self.session = session
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.max_listing_bytes = max_bytes
        self.max_response_bytes = max_response_bytes
        self.timeout = timeout
        self._scheme = parts.scheme
        self._netloc = parts.netloc
        base_path = _normalised_path(parts.path)
        self._root_url_path = _normalised_path(
            urljoin(base_path + "/", self.root_path.lstrip("/"))
        )
        self._stat_limit = min(max_response_bytes, _MAX_STAT_BYTES)

    def _resolve(self, path: str) -> str:
        if not isinstance(path, str):
            raise SourcePathError("source paths must be strings")
        decoded = _fully_unquote(path)
        parts = urlsplit(decoded)
        if parts.scheme or parts.netloc or parts.query or parts.fragment:
            raise SourcePathError(
                "absolute URLs and URL components are not source paths"
            )
        if decoded.startswith("/"):
            return self._resolve_absolute(decoded)
        # Validate before urljoin: urljoin normalises ``a/../b`` and would
        # otherwise turn an explicit traversal attempt into a valid path.
        _normalised_path(decoded)
        return _relative_to_root(urljoin(self.root_path + "/", decoded), self.root_path)

    def _resolve_absolute(self, decoded: str) -> str:
        try:
            return _relative_to_root(decoded, self.root_path)
        except SourcePathError:
            return _relative_to_root(decoded, self._root_url_path)

    def _url_for(self, relative: str, *, directory: bool = False) -> str:
        path = _normalised_path(urljoin(self._root_url_path + "/", relative))
        encoded = quote(path, safe="/")
        if directory and not encoded.endswith("/"):
            encoded += "/"
        return urlunsplit((self._scheme, self._netloc, encoded, "", ""))

    def _request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
        stream: bool = False,
    ) -> Any:
        if method not in _ALLOWED_METHODS:
            raise ValueError("only PROPFIND, GET and HEAD are permitted")
        kwargs: dict[str, Any] = {
            "headers": headers or {},
            "timeout": self.timeout,
            "allow_redirects": False,
            "stream": stream,
        }
        if data is not None:
            kwargs["data"] = data
        if self.credential is not None:
            kwargs["auth"] = self.credential
        return self.session.request(method, url, **kwargs)

    def _propfind(
        self, path: str, depth: str, body: bytes, limit: int
    ) -> tuple[Any, str, str]:
        relative = self._resolve(path)
        url = self._url_for(relative, directory=depth == "1")
        response = self._request(
            "PROPFIND",
            url,
            headers={"Depth": depth, "Content-Type": "application/xml; charset=utf-8"},
            data=body,
        )
        try:
            _check_status(response)
            payload = _read_bounded(response, limit)
            return _parse(payload), url, relative
        finally:
            _close_response(response)

    def _path_from_href(self, href: str, request_url: str) -> str:
        # Validate before urljoin: it normalises ``a/../b`` and would hide an
        # explicit traversal attempt in a server response.
        href_parts = urlsplit(href)
        if href_parts.query or href_parts.fragment:
            raise SourcePathError("WebDAV href contains URL components")
        _normalised_path(href_parts.path)
        target = urlsplit(urljoin(request_url, href))
        if target.scheme != self._scheme or target.netloc != self._netloc:
            raise SourcePathError("WebDAV href points outside the source endpoint")
        return _relative_to_root(target.path, self._root_url_path)

    def _entry(self, response: Any, request_url: str) -> SourceEntry | None:
        href = _text(response, {"href"})
        prop = _property(response)
        if href is None or prop is None:
            return None
        path = self._path_from_href(href, request_url)
        is_dir = _is_directory(prop)
        size = _content_size(prop, is_dir)
        version = _text(prop, {"getetag"}) or _text(prop, {"getlastmodified"})
        return SourceEntry(
            name=path.rsplit("/", 1)[-1],
            path=path,
            is_dir=is_dir,
            size=size,
            version=version,
            content_type=_text(prop, {"getcontenttype"}),
        )

    def list(self, path: str = "") -> list[SourceEntry]:
        document, request_url, target = self._propfind(
            path, "1", _LIST_BODY, self.max_listing_bytes
        )
        entries: list[SourceEntry] = []
        total_bytes = 0
        for response in _responses(document, self.max_entries):
            entry = self._entry(response, request_url)
            if entry is None or entry.path == target:
                continue
            if len(entries) >= self.max_entries:
                raise SourceLimitError(
                    "WebDAV listing exceeds the configured cap: entry limit"
                )
            total_bytes += _entry_cost(entry)
            if total_bytes > self.max_listing_bytes:
                raise SourceLimitError(
                    "WebDAV listing exceeds the configured cap: byte limit"
                )
            entries.append(entry)
        return entries

    def stat(self, path: str) -> SourceEntry:
        document, request_url, target = self._propfind(
            path, "0", _STAT_BODY, self._stat_limit
        )
        for response in _responses(document, self.max_entries):
            entry = self._entry(response, request_url)
            if entry is not None and entry.path == target:
                return entry
        raise SourceResponseError("WebDAV stat returned no matching object")

    def open(self, path: str, offset: int = 0) -> _ResponseStream:
        relative = self._resolve(path)
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        response = self._request(
            "GET", self._url_for(relative), headers=headers, stream=True
        )
        try:
            _check_status(response)
            if offset:
                _require_range(response, offset)
            return _ResponseStream(response)
        except Exception:
            _close_response(response)
            raise

    def checksum(self, path: str) -> str | None:
        document, request_url, target = self._propfind(
            path, "0", _CHECKSUM_BODY, self._stat_limit
        )
        for response in _responses(document, self.max_entries):
            href = _text(response, {"href"})
            prop = _property(response)
            if href is None or prop is None:
                continue
            if self._path_from_href(href, request_url) != target:
                continue
            return _checksum_text(prop)
        return None


# Both names are useful to callers: the ADR calls this an adapter, while the
# concrete source name reads naturally in dependency-injection configuration.
WebDAVAdapter = WebDAVSource
WebDavSource = WebDAVSource
