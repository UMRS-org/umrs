"""The transfer worker's session (wave S-5): one host, read-only, pinned."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import socket
import threading
import time
import types

import pytest
from umrs.knowledge import egress_fetch
from umrs.sources import egress
from umrs.sources.egress import EgressRefused, GuardedSession, checked_address
from umrs.sources.webdav import WebDAVSource

URL = "https://files.site-a.example/dav/a.txt"
KEY = "files.site-a.example:443"


def _resolves(monkeypatch, *addresses: str) -> None:
    monkeypatch.setattr(egress_fetch, "_resolve_host", lambda _h, _p: list(addresses))


@pytest.mark.parametrize(
    ("method", "url"),
    [
        ("GET", "http://files.site-a.example/a"),
        ("GET", "https://files.site-a.example:8443/a"),
        ("GET", "https://files.site-b.example/a"),
        ("GET", "https://files.site-a.example.evil.example/a"),
        ("PUT", URL),
        ("DELETE", URL),
    ],
)
def test_any_other_request_is_refused_before_a_lookup(monkeypatch, method, url):
    monkeypatch.setattr(egress_fetch, "_resolve_host", lambda *_a: pytest.fail("looked up"))
    with pytest.raises(EgressRefused):
        GuardedSession(KEY).request(method, url)


@pytest.mark.parametrize(
    "answers",
    [
        ["127.0.0.1"],
        ["10.0.0.5"],
        ["169.254.169.254"],
        ["93.184.216.34", "10.0.0.5"],
        ["::1"],
        ["::ffff:10.0.0.5"],
    ],
)
def test_a_name_with_an_internal_answer_is_refused(monkeypatch, answers):
    _resolves(monkeypatch, *answers)
    with pytest.raises(EgressRefused):
        checked_address("files.site-a.example", 443)


@pytest.mark.parametrize(
    "literal",
    ["127.0.0.1", "169.254.169.254", "0.0.0.0", "224.0.0.1", "fd00:ec2::254", "::1", "fe80::1"],
)
def test_a_listed_literal_is_still_refused_when_it_is_no_host(literal):
    with pytest.raises(EgressRefused):
        checked_address(literal, 443)


def test_a_listed_private_literal_and_a_public_name_are_reached(monkeypatch):
    assert checked_address("10.0.0.5", 443) == "10.0.0.5"
    _resolves(monkeypatch, "93.184.216.34")
    assert checked_address("files.site-a.example", 443) == "93.184.216.34"


class _Remote(http.server.BaseHTTPRequestHandler):
    seen: list[tuple]

    def do_GET(self) -> None:
        self.seen.append((self.path, dict(self.headers)))
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "https://files.site-b.example/")
            self.end_headers()
            return
        if self.path == "/drip-headers":
            self._drip(b"HTTP/1.1 200 OK\r\nX-Long: ")
            return
        if self.path.startswith("/drip-body"):
            length = self.path.partition("=")[2] or "1000"
            self._drip(f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n".encode())
            return
        if self.path == "/no-length":
            self._drip(b"HTTP/1.1 200 OK\r\n\r\n", 20)
            return
        self.send_response(200)
        self.send_header("Content-Length", "5")
        self.end_headers()
        self.wfile.write(b"hello")

    do_PROPFIND = do_GET

    def _drip(self, start: bytes, count: int = 200) -> None:
        """A byte every 50 ms, each well inside the socket timeout."""
        with contextlib.suppress(OSError):
            self.wfile.write(start)
            for _ in range(count):
                self.wfile.write(b"x")
                time.sleep(0.05)

    def log_message(self, *_args) -> None:
        return None


@pytest.fixture
def remote(monkeypatch):
    """A real HTTP server on loopback in place of the TLS connection."""
    handler = type("Handler", (_Remote,), {"seen": []})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _resolves(monkeypatch, "93.184.216.34")
    pinned = []

    def connect(scheme, host, _port, address, timeout):
        pinned.append((scheme, host, address))
        return http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=timeout)

    monkeypatch.setattr(egress, "_open_connection", connect)
    yield handler.seen, pinned
    server.shutdown()
    server.server_close()


def test_a_read_goes_to_the_checked_address_with_the_credential(remote):
    seen, pinned = remote
    session = GuardedSession(KEY, {"username": "u", "password": "p"})
    response = session.request("GET", URL, stream=True, allow_redirects=False)
    body = b""
    while chunk := response.raw.read(3):
        body += chunk
    response.close()
    assert (response.status_code, body) == (200, b"hello")
    assert pinned == [("https", "files.site-a.example", "93.184.216.34")]
    assert seen[0][0] == "/dav/a.txt"
    assert seen[0][1]["Authorization"] == "Basic dTpw"


def test_a_redirect_is_returned_and_never_followed(remote):
    seen, pinned = remote
    response = GuardedSession(KEY, {"token": "t"}).request(
        "GET", "https://files.site-a.example/moved"
    )
    response.close()
    assert response.status_code == 302
    assert (len(seen), len(pinned)) == (1, 1)
    assert seen[0][1]["Authorization"] == "Bearer t"


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "drip-headers"),
        ("GET", "drip-body"),
        ("PROPFIND", f"drip-body?length={10**15}"),
        ("PROPFIND", f"drip-body?length={10**30}"),
    ],
)
def test_a_remote_that_drips_is_given_up(remote, monkeypatch, method, path):
    """None trips the socket timeout: a whole request has a time limit, and
    the length the remote declares does not move it."""
    monkeypatch.setattr(egress, "HEADER_SECONDS", 0.3)
    monkeypatch.setattr(egress, "BODY_SECONDS", 0.3)
    started = time.monotonic()
    body = b""
    with contextlib.suppress(OSError, http.client.HTTPException):
        response = GuardedSession(KEY).request(method, f"https://files.site-a.example/{path}")
        body = response.raw.read(1000)
        response.close()
    assert len(body) < 1000
    assert time.monotonic() - started < 3


def test_the_reader_moves_the_limit_of_a_long_body(remote, monkeypatch):
    """A steady answer without a length was cut like a dripping one."""
    monkeypatch.setattr(egress, "BODY_SECONDS", 0.3)
    session = GuardedSession(KEY)
    source = WebDAVSource("https://files.site-a.example/", session=session)
    stream = source.open("no-length")
    stream.limit(20.0)
    assert stream.read(1000) == b"x" * 20  # about one second
    stream.close()


@pytest.mark.parametrize("seconds", [1e30, float("inf"), -1.0])
def test_no_limit_is_out_of_range(seconds):
    """The timer's thread died on a value it could not wait for."""
    limits: list[float] = []
    response = types.SimpleNamespace(status=200, getheaders=list)
    deadline = types.SimpleNamespace(set=limits.append)
    egress.GuardedResponse(response, None, deadline).limit(seconds)
    assert 0 <= limits[-1] <= egress.MAX_BODY_SECONDS


@pytest.mark.parametrize("path", ["drip-headers", "drip-body"])
def test_a_session_may_have_one_limit_for_all_it_does(remote, path):
    """Each request had limits of its own, longer than a listing's reader waits."""
    session = GuardedSession(KEY, None, 0.4)
    started = time.monotonic()
    body = b""
    with contextlib.suppress(OSError, http.client.HTTPException):
        response = session.request("GET", f"https://files.site-a.example/{path}")
        body = response.raw.read(1000)
        response.close()
    assert len(body) < 1000
    assert time.monotonic() - started < 3
    with pytest.raises(TimeoutError):
        session.request("GET", URL)


@pytest.fixture
def slow_handshake():
    """A peer that sends a TLS record a byte at a time; its port."""
    with socket.create_server(("127.0.0.1", 0)) as server:

        def drip() -> None:
            with contextlib.suppress(OSError):
                peer, _ = server.accept()
                with peer:
                    peer.sendall(b"\x16\x03\x03\x40\x00\x02")
                    for _ in range(200):
                        peer.sendall(b"\x00")
                        time.sleep(0.05)

        threading.Thread(target=drip, daemon=True).start()
        yield server.getsockname()[1]


def test_a_handshake_that_drips_is_given_up(monkeypatch, slow_handshake):
    monkeypatch.setattr(egress, "HEADER_SECONDS", 0.5)
    monkeypatch.setattr(egress, "checked_address", lambda _h, _p: "127.0.0.1")
    host = f"files.site-a.example:{slow_handshake}"
    started = time.monotonic()
    with pytest.raises(OSError):
        GuardedSession(host).request("GET", f"https://{host}/a")
    assert time.monotonic() - started < 3
