"""The transfer worker's session (wave S-5): one host, read-only, pinned."""

from __future__ import annotations

import http.server
import threading

import pytest
from umrs.knowledge import egress_fetch
from umrs.sources import egress
from umrs.sources.egress import EgressRefused, GuardedSession, checked_address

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
        self.send_response(200)
        self.send_header("Content-Length", "5")
        self.end_headers()
        self.wfile.write(b"hello")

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


def test_a_body_that_takes_too_long_is_given_up(remote, monkeypatch):
    monkeypatch.setattr(egress, "BODY_SECONDS", -60.0)
    response = GuardedSession(KEY).request("GET", URL)
    with pytest.raises(TimeoutError):
        response.raw.read(5)
    response.close()
