"""Offline tests for the ADR-131 D-2 WebDAV source adapter."""

from __future__ import annotations

import importlib.util
import io
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as StdlibElementTree

import pytest

# The dependency-minimal source-test environment does not install project
# dependencies. Production installs declare defusedxml (pinned below); this
# shim only supplies the parser for the safe, inline fixtures when absent.
if importlib.util.find_spec("defusedxml") is None:

    def _parser(target: Any, **_security_options: bool):
        return StdlibElementTree.XMLParser(target=target)

    defusedxml = types.ModuleType("defusedxml")
    defusedxml.ElementTree = types.SimpleNamespace(DefusedXMLParser=_parser)
    sys.modules["defusedxml"] = defusedxml

from umrs.sources import (
    SourceError,
    SourceLimitError,
    SourcePathError,
    WebDAVSource,
)

BASE_URL = "https://dav.example.test/remote.php/dav/files/alice"
ROOT_URL = BASE_URL + "/data/"
DAV = "DAV:"
OC = "http://owncloud.org/ns"
ROOT = Path(__file__).resolve().parents[1]


def test_defusedxml_is_a_direct_core_dependency() -> None:
    pyproject = (ROOT / "src" / "pyproject.toml").read_text(encoding="utf-8")
    dependencies = pyproject.split("\ndependencies = [", 1)[1].split("\n]", 1)[0]
    assert '"defusedxml>=0.7.1"' in dependencies

    lock = (ROOT / "src" / "uv.lock").read_text(encoding="utf-8")
    umrs_package = lock.split('[[package]]\nname = "umrs"', 1)[1].split("[[package]]", 1)[0]
    locked_dependencies = umrs_package.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert '{ name = "defusedxml"' in locked_dependencies


@dataclass
class StubResponse:
    status_code: int = 207
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    raw: io.BytesIO | None = None
    closed: bool = False

    def __post_init__(self) -> None:
        if self.raw is None:
            self.raw = io.BytesIO(self.body)

    @property
    def content(self) -> bytes:
        return self.body

    def iter_content(self, chunk_size: int = 65536):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start : start + chunk_size]

    def close(self) -> None:
        self.closed = True


class StubSession:
    """A small WebDAV responder; no socket or HTTP library is involved."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.files = {
            "data/readme.txt": b"read me",
            "data/folder/nested.txt": b"nested contents",
        }

    def request(self, method: str, url: str, **kwargs: Any) -> StubResponse:
        self.calls.append((method, url, kwargs))
        if method not in {"PROPFIND", "GET", "HEAD"}:
            raise AssertionError(f"unexpected HTTP method: {method}")
        if method == "PROPFIND":
            return self._propfind(url, kwargs)
        if method == "HEAD":
            return StubResponse(status_code=200, headers={"ETag": '"head"'})
        return self._get(url, kwargs)

    def _propfind(self, url: str, _kwargs: dict[str, Any]) -> StubResponse:
        if url == "https://dav.example.test/":
            return StubResponse(body=_multistatus([]))
        if url.endswith("/data/folder/"):
            return StubResponse(
                body=_multistatus([_folder("data/folder/"), _file("data/folder/nested.txt", 15)])
            )
        if url.endswith("/data/folder/nested.txt"):
            return StubResponse(body=_multistatus([_file("data/folder/nested.txt", 15)]))
        if url.endswith("/data/"):
            return StubResponse(
                body=_multistatus(
                    [
                        _folder("data/"),
                        _folder("data/folder/"),
                        _file("data/readme.txt", 7),
                    ]
                )
            )
        if url.endswith("/data/readme.txt"):
            return StubResponse(body=_multistatus([_file("data/readme.txt", 7, checksum=True)]))
        return StubResponse(status_code=404)

    def _get(self, url: str, kwargs: dict[str, Any]) -> StubResponse:
        path = url.split("/alice/", 1)[-1]
        payload = self.files[path]
        offset = _range_offset(kwargs.get("headers", {}))
        if offset:
            return StubResponse(
                status_code=206,
                body=payload[offset:],
                raw=io.BytesIO(payload[offset:]),
                headers={"Content-Range": f"bytes {offset}-{len(payload) - 1}/{len(payload)}"},
            )
        return StubResponse(status_code=200, body=payload, raw=io.BytesIO(payload))


def _range_offset(headers: dict[str, str]) -> int:
    value = headers.get("Range", "")
    return int(value.removeprefix("bytes=").split("-", 1)[0]) if value else 0


def _href(path: str) -> str:
    return f"{DAV and '/remote.php/dav/files/alice/'}{path}"


def _file(path: str, size: int, *, checksum: bool = False) -> str:
    checksum_xml = (
        "<oc:checksums><oc:checksum>SHA256:abc123</oc:checksum></oc:checksums>" if checksum else ""
    )
    return (
        "<d:response>"
        f"<d:href>{_href(path)}</d:href>"
        "<d:propstat><d:prop>"
        "<d:resourcetype/>"
        f"<d:getcontentlength>{size}</d:getcontentlength>"
        '<d:getetag>"etag-123"</d:getetag>'
        "<d:getcontenttype>text/plain</d:getcontenttype>"
        f"{checksum_xml}"
        "</d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
    )


def _folder(path: str) -> str:
    return (
        "<d:response>"
        f"<d:href>{_href(path)}</d:href>"
        "<d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype>"
        '<d:getetag>"folder-etag"</d:getetag>'
        "</d:prop><d:status>HTTP/1.1 200 OK</d:status></d:propstat></d:response>"
    )


def _multistatus(responses: list[str]) -> bytes:
    return (
        f'<d:multistatus xmlns:d="{DAV}" xmlns:oc="{OC}">' + "".join(responses) + "</d:multistatus>"
    ).encode()


def _source(session: StubSession, **kwargs: Any) -> WebDAVSource:
    return WebDAVSource(
        BASE_URL, "/data", credential=("alice", "app-password"), session=session, **kwargs
    )


def test_list_depth_one_and_nested_folder_metadata() -> None:
    session = StubSession()
    source = _source(session)

    entries = source.list("")
    assert [(entry.name, entry.path, entry.is_dir, entry.size) for entry in entries] == [
        ("folder", "folder", True, None),
        ("readme.txt", "readme.txt", False, 7),
    ]
    assert entries[1].remote_version == '"etag-123"'
    assert entries[1].content_type == "text/plain"
    method, url, kwargs = session.calls[0]
    assert (method, url) == ("PROPFIND", ROOT_URL)
    assert kwargs["headers"]["Depth"] == "1"
    assert kwargs["auth"] == ("alice", "app-password")
    assert kwargs["allow_redirects"] is False


def test_large_files_do_not_use_up_the_listing_cap() -> None:
    session = StubSession()
    session._propfind = lambda _url, _kw: StubResponse(
        body=_multistatus([_folder("data/"), _file("data/readme.txt", 5 << 40)])
    )
    (entry,) = _source(session).list("")
    assert entry.size == 5 << 40


def test_a_range_that_starts_elsewhere_is_refused() -> None:
    session = StubSession()
    session._get = lambda _url, _kw: StubResponse(
        status_code=206, body=b"me", headers={"content-range": "bytes 0-1/7"}
    )
    with pytest.raises(SourceError, match="another byte range"):
        _source(session).open("readme.txt", offset=5)


def test_list_nested_folder_uses_relative_paths() -> None:
    session = StubSession()
    nested = _source(session).list("folder")
    assert [(entry.name, entry.path, entry.size) for entry in nested] == [
        ("nested.txt", "folder/nested.txt", 15)
    ]


def test_stat_and_checksum_use_depth_zero_and_remote_checksum() -> None:
    session = StubSession()
    source = _source(session)

    entry = source.stat("readme.txt")
    assert entry.path == "readme.txt"
    assert entry.size == 7
    assert entry.remote_version == '"etag-123"'
    assert source.checksum("readme.txt") == "SHA256:abc123"
    assert [call[2]["headers"]["Depth"] for call in session.calls] == ["0", "0"]


def test_open_streams_and_uses_http_range_for_offsets() -> None:
    session = StubSession()
    source = _source(session)

    with source.open("readme.txt", offset=2) as stream:
        assert stream.read() == b"ad me"
    method, _, kwargs = session.calls[-1]
    assert method == "GET"
    assert kwargs["headers"]["Range"] == "bytes=2-"
    assert kwargs["stream"] is True


def test_open_without_offset_does_not_send_range() -> None:
    session = StubSession()
    with _source(session).open("readme.txt") as stream:
        assert stream.read(4) == b"read"
    assert "Range" not in session.calls[-1][2]["headers"]


@pytest.mark.parametrize(
    "path",
    ["../secret", "%2e%2e/secret", "%252e%252e/secret", "/etc/passwd", "folder/../../secret"],
)
def test_traversal_is_refused_before_any_request(path: str) -> None:
    session = StubSession()
    with pytest.raises(SourcePathError):
        _source(session).open(path)
    assert session.calls == []


def test_listing_entry_cap_is_enforced() -> None:
    session = StubSession()
    with pytest.raises(SourceLimitError, match="entry"):
        _source(session, max_entries=1).list("")


def test_listing_byte_cap_is_enforced() -> None:
    session = StubSession()
    with pytest.raises(SourceLimitError, match="byte"):
        _source(session, max_bytes=6).list("")


def test_unsupported_method_is_never_sent() -> None:
    session = StubSession()
    source = _source(session)
    with pytest.raises(ValueError, match="PROPFIND"):
        source._request("DELETE", ROOT_URL)
    assert session.calls == []


def test_checksum_is_none_when_server_has_no_checksum() -> None:
    session = StubSession()
    source = _source(session)
    assert source.checksum("folder/nested.txt") is None


def test_response_href_cannot_escape_root() -> None:
    session = StubSession()
    source = _source(session)
    original = session._propfind

    def escaped(url: str, kwargs: dict[str, Any]) -> StubResponse:
        if url.endswith("/data/"):
            return StubResponse(body=_multistatus([_file("../secret.txt", 4)]))
        return original(url, kwargs)

    session._propfind = escaped
    with pytest.raises(SourcePathError):
        source.list("")


def test_root_directory_url_has_one_trailing_slash() -> None:
    session = StubSession()
    source = WebDAVSource("https://dav.example.test", "/", session=session)

    assert source.list("") == []
    assert session.calls[0][1] == "https://dav.example.test/"


def test_propfind_reads_an_already_buffered_response() -> None:
    session = StubSession()
    original = session._propfind

    def buffered(url: str, kwargs: dict[str, Any]) -> StubResponse:
        response = original(url, kwargs)
        response.raw.seek(0, 2)
        response._content_consumed = True
        return response

    session._propfind = buffered
    assert [entry.name for entry in _source(session).list("")] == ["folder", "readme.txt"]


def test_open_reads_an_already_buffered_response() -> None:
    session = StubSession()
    original = session._get

    def buffered(url: str, kwargs: dict[str, Any]) -> StubResponse:
        response = original(url, kwargs)
        response.raw.seek(0, 2)
        response._content_consumed = True
        return response

    session._get = buffered
    with _source(session).open("readme.txt") as stream:
        assert stream.read() == b"read me"


def _answers(body: bytes) -> WebDAVSource:
    session = StubSession()
    session._propfind = lambda _url, _kw: StubResponse(body=body)
    return _source(session, max_entries=3)


@pytest.mark.parametrize("read", ["list", "stat", "checksum"])
@pytest.mark.parametrize(
    "inside",
    [
        "<d:response>" * 2000 + "</d:response>" * 2000,
        "<d:response/>" * 5,
        "<a/>" * 100_001,
        "<a " + " ".join(f'b{n}=""' for n in range(100_001)) + "/>",
    ],
    ids=["nested", "unusable", "many", "attributes"],
)
def test_an_answer_that_takes_long_to_read_is_refused(read: str, inside: str) -> None:
    """Nested responses without an href were each walked to the bottom, and
    counted against no limit: 336 KB took 20 seconds."""
    with pytest.raises(SourceLimitError):
        getattr(_answers(_multistatus([inside])), read)("")


def _named(uri: int, inside: str) -> bytes:
    return f'<multistatus xmlns="{"u" * uri}">{inside}</multistatus>'.encode()


@pytest.mark.parametrize(
    "body",
    [
        _named(1 << 20, "<a/>" * 5_000),
        _named(2_000, "<a/>" * 50_000),
        _named(1_000, "<a/>" * 50_000),
        (
            f'<multistatus xmlns:u="{"u" * (1 << 20)}" '
            + " ".join(f'u:b{n}=""' for n in range(20_000))
            + "/>"
        ).encode(),
    ],
    ids=["one long tag", "long namespace", "many long names", "attributes"],
)
def test_long_names_are_refused(body: bytes) -> None:
    """Every name carries its namespace: 4 MiB took 263 seconds of CPU."""
    began = time.process_time()
    with pytest.raises(SourceLimitError, match="long"):
        _answers(body).list("")
    assert time.process_time() - began < 2


def test_an_answer_that_hides_its_tags_is_refused() -> None:
    body = _multistatus([]).decode().encode("utf-16")
    with pytest.raises(SourceError, match="UTF-8"):
        _answers(body).list("")


def test_a_response_inside_another_is_no_entry() -> None:
    outer = _file("data/a.txt", 1).replace("</d:response>", _file("data/b.txt", 2)) + (
        "</d:response>"
    )
    assert [entry.name for entry in _answers(_multistatus([outer])).list("")] == ["a.txt"]


def test_an_answer_about_one_file_is_small() -> None:
    body = _multistatus([_file("data/a.txt", 1), "<!--" + "x" * (256 << 10) + "-->"])
    assert _answers(body).list("")[0].name == "a.txt"
    for read in ("stat", "checksum"):
        with pytest.raises(SourceLimitError, match="byte limit"):
            getattr(_answers(body), read)("a.txt")
