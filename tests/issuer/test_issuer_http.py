"""The issuer's HTTP surface: typed answers, limits, and nothing leaks."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import parse_qs, parse_qsl, urlsplit

import psycopg2
import pytest
from issuer_fakes import account, settings
from starlette.testclient import TestClient
from umrs.issuer import app as issuer_app
from umrs.issuer.app import create_app
from umrs.issuer.limits import address_key

from umrs_protocol.errors import ERROR_CODE_HEADER

LOGIN_ADDRESS = "https://login.example.org/umrs"
POSTS = ("/start", "/complete", "/old-token", "/site-token", "/sites", "/logout")


@pytest.fixture
def client(institution):
    """``client(**settings)`` is a client of a new issuer, and the institution."""

    def build(peer: str = "192.0.2.1", **changes):
        place = institution(**changes)
        app = create_app(place.issuer, place.clock)
        found = TestClient(app, client=(peer, 5000), raise_server_exceptions=False)
        found.follow_redirects = False
        return found, place

    return build


def _log_in(http, place, **claims) -> dict:
    begun = http.post("/start", json={}).json()
    code = place.provider.log_in(begun["authorize_url"], **claims)
    fields = {"login": begun["login"], "state": begun["state"], "code": code}
    return http.post("/complete", json=fields).json()


def test_from_login_to_logout(client):
    http, place = client()
    assert http.get("/info").json() == {
        "issuer": "https://login.example.org/umrs",
        "login_methods": ["provider"],
    }
    login = _log_in(http, place)
    assert (login["username"], login["second_factor"]) == ("alice", False)
    grant = {"grant": login["grant"]}
    names = [site["name"] for site in http.post("/sites", json=grant).json()["sites"]]
    assert names == ["site-a", "site-b"]
    issued = http.post("/site-token", json={**grant, "site": "site-a"}).json()
    assert issued.keys() == {"token", "site", "username", "roles", "expires_at"}
    assert http.post("/logout", json=grant).json() == {"ended": True}
    refused = http.post("/site-token", json={**grant, "site": "site-a"})
    assert (refused.status_code, refused.headers[ERROR_CODE_HEADER]) == (401, "login.grant_revoked")
    assert refused.json()["error_id"] == "login.grant_revoked"


def test_a_refusal_is_audited_without_what_was_sent(client, audit, caplog):
    caplog.set_level("DEBUG")
    http, _place = client(old_tokens="accept")
    sent = "umrs-grant-" + "x" * 43
    http.post("/site-token", json={"grant": sent, "site": "site-a"})
    http.post("/old-token", json={"token": sent})
    http.post("/complete", json={"login": sent, "state": sent, "code": sent})
    assert [(row["event"], row["outcome"]) for row in audit] == [("login.refused", "denied")] * 3
    assert [row["details"]["reason"] for row in audit] == [
        "grant_unknown",
        "old_token_refused",
        "not_started",
    ]
    assert audit[0]["details"]["route"] == "/site-token"
    assert "x" * 43 not in json.dumps(audit) + caplog.text


def test_the_audit_row_names_who_could_not_be_mapped(client, audit):
    http, place = client()
    refused = _log_in(http, place, sub="employee-77")
    assert refused["error_id"] == "login.identity_unknown"
    assert audit[-1]["details"]["subject"] == "employee-77"
    assert "employee-77" not in json.dumps(refused)


@pytest.mark.parametrize("path", [*POSTS, "/nowhere", "/info", "/callback"])
@pytest.mark.parametrize("method", ["GET", "POST", "OPTIONS"])
def test_no_answer_is_stored_or_open_to_another_origin(client, path, method):
    http, _place = client()
    answer = http.request(method, path, headers={"origin": "https://elsewhere.example"})
    assert answer.headers["cache-control"] == "no-store"
    assert answer.headers["referrer-policy"] == "no-referrer"
    assert not [name for name in answer.headers if name.startswith("access-control-")]


@pytest.mark.parametrize(
    ("body", "kind", "status"),
    [
        (b"{", "application/json", 400),
        (b"[]", "application/json", 400),
        (b"[" * 9000, "application/json", 400),
        (b"{}", "application/json", 400),
        (b'{"grant": 5}', "application/json", 400),
        (b'{"grant": ""}', "application/json", 400),
        (b'{"grant": "a\\u0000"}', "application/json", 400),
        (b'{"grant": "\\ud800"}', "application/json", 400),
        (b'{"grant": "a b"}', "application/json", 400),
        (b'{"grant": "a"}', "text/plain", 400),  # what a form of another site can send
        (b'{"grant": "a"}', "", 400),
        (b'{"grant": "' + b"a" * 17_000 + b'"}', "application/json", 413),
    ],
)
def test_a_bad_request_is_typed(client, body, kind, status):
    http, _place = client()
    headers = {"content-type": kind} if kind else {}
    answer = http.post("/sites", content=body, headers=headers)
    assert answer.status_code == status
    assert answer.json()["error_id"] in ("login.bad_request", "login.too_large")


def test_a_body_without_a_length_is_limited_too(client):
    http, _place = client()
    read = []

    def endless():
        for _ in range(1000):
            read.append(1)
            yield b"a" * 1024

    answer = http.post("/sites", content=endless(), headers={"content-type": "application/json"})
    assert answer.status_code == 413


def test_a_body_that_never_ends_is_given_up(client, monkeypatch):
    monkeypatch.setattr(issuer_app, "BODY_SEC", 0.05)
    http, _place = client()
    status, headers = asyncio.run(_unfinished(http.app))
    assert status == 400
    assert headers[ERROR_CODE_HEADER.lower()] == "login.bad_request"
    # Without this the server would keep the connection, and count it.
    assert headers["connection"] == "close"


def test_one_address_cannot_hold_every_place(client):
    """Requests that are still arriving; another address is still served."""

    async def scenario(app):
        opened = asyncio.Event()
        most = issuer_app.OPEN_PER_ADDRESS
        held = [
            asyncio.create_task(_unfinished(app, opened if index == most - 1 else None))
            for index in range(most)
        ]
        await opened.wait()
        refused = await _unfinished(app)
        other = asyncio.create_task(_unfinished(app, second := asyncio.Event(), "192.0.2.9"))
        await second.wait()
        for task in (*held, other):
            task.cancel()
        await asyncio.gather(*held, other, return_exceptions=True)
        again = asyncio.create_task(_unfinished(app, third := asyncio.Event()))
        await third.wait()  # the places are free again
        again.cancel()
        return refused

    http, _place = client()
    status, headers = asyncio.run(asyncio.wait_for(scenario(http.app), 30))
    assert (status, headers[ERROR_CODE_HEADER.lower()]) == (429, "login.rate_limited")
    assert headers["retry-after"] == "1"


async def _unfinished(app, waits=None, peer: str = "192.0.2.1"):
    """A request whose body does not end; ``waits`` is set once the app waits."""
    parts = [{"type": "http.request", "body": b"{", "more_body": True}]
    sent = []

    async def receive():
        if parts:
            return parts.pop()
        if waits is not None:
            waits.set()
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "path": "/sites",
        "raw_path": b"/sites",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", b"100")],
        "client": (peer, 5000),
        "server": ("testserver", 80),
        "scheme": "http",
    }
    await app(scope, receive, send)
    headers = {name.decode().lower(): value.decode() for name, value in sent[0]["headers"]}
    return sent[0]["status"], headers


# ── the callback ────────────────────────────────────────────────────────────


def test_the_callback_goes_to_the_configured_address_only(client):
    http, _place = client()
    query = {
        "code": "the-code",
        "state": "s1",
        "redirect_uri": "https://elsewhere.example",
        "cli_port": "1",
        "iss": "https://elsewhere.example",
    }
    answer = http.get("/callback", params=query)
    assert answer.status_code == 303
    where, _, passed = answer.headers["location"].partition("?")
    assert where == "http://127.0.0.1:18338/callback"
    # One iss, our own address: what the request says about it does not count.
    assert parse_qsl(passed) == [("code", "the-code"), ("state", "s1"), ("iss", LOGIN_ADDRESS)]


def test_the_callback_names_the_address_of_the_login_page(client, tmp_path):
    """Not ``issuer``, the text in the site tokens, which can be another one."""
    here = "https://login.example.org/one/umrs-login"
    provider = {**settings(tmp_path)["provider"], "redirect_uri": f"{here}/callback"}
    http, place = client(issuer="the-institution", provider=provider)
    page = place.issuer.start()["authorize_url"]
    assert parse_qs(urlsplit(page).query)["redirect_uri"] == [f"{here}/callback"]
    answer = http.get("/callback", params={"code": "c", "state": "s"})
    assert parse_qs(urlsplit(answer.headers["location"]).query)["iss"] == [here]


def test_the_callback_passes_on_an_error_by_its_word(client):
    http, _place = client()
    for sent, passed in (("access_denied", "access_denied"), ("<b>\r\nx", "login_failed")):
        answer = http.get("/callback", params={"error": sent, "state": "s1", "code": "c"})
        assert parse_qs(urlsplit(answer.headers["location"]).query) == {
            "error": [passed],
            "state": ["s1"],
            "iss": [LOGIN_ADDRESS],
        }


@pytest.mark.parametrize(
    "query",
    [
        {},
        {"code": "c"},
        {"state": "s"},
        {"code": "c", "state": "a b"},
        {"code": "\n", "state": "s"},
    ],
)
def test_the_callback_refuses_anything_else(client, query):
    http, _place = client()
    assert http.get("/callback", params=query).status_code == 400


def test_no_callback_when_the_provider_calls_the_client_itself(client, tmp_path):
    provider = {**settings(tmp_path)["provider"], "redirect_uri": "http://127.0.0.1:18338/callback"}
    del provider["client_callback"]
    http, _place = client(provider=provider)
    assert http.get("/callback", params={"code": "c", "state": "s"}).status_code == 403


# ── limits ──────────────────────────────────────────────────────────────────


def test_an_address_is_limited_and_told_when_to_come_back(client, audit):
    http, place = client(limits={"logins_per_address": 2, "exchanges_per_address": 2})
    assert [http.post("/start", json={}).status_code for _ in range(5)] == [200, 200, 429, 429, 429]
    refused = http.post("/start", json={})
    assert 1 <= int(refused.headers["retry-after"]) <= 60
    # One row a minute, however many requests there are.
    assert [row["details"]["reason"] for row in audit] == ["rate_limited"]
    assert http.post("/sites", json={"grant": "g"}).status_code == 401  # counted apart
    place.clock.value += 60
    assert http.post("/start", json={}).status_code == 200


def test_the_callback_is_limited_and_counted_apart(client, audit):
    http, _place = client(limits={"logins_per_address": 2})
    query = {"code": "c", "state": "s"}
    answers = [http.get("/callback", params=query) for _ in range(4)]
    assert [answer.status_code for answer in answers] == [303, 303, 429, 429]
    assert [row["details"]["reason"] for row in audit] == ["rate_limited"]
    assert http.post("/start", json={}).status_code == 200


def test_a_caller_without_a_login_cannot_fill_the_audit_table(client, audit):
    http, place = client()
    for _ in range(300):
        http.get("/callback")
        http.post("/site-token", json={"grant": "g", "site": "site-a"})
    # A few rows, and one for each limit.
    assert len(audit) == issuer_app.ANONYMOUS_ROWS + 2
    assert _log_in(http, place, sub="employee-77")["error_id"] == "login.identity_unknown"
    assert audit[-1]["details"]["subject"] == "employee-77"  # a proven person is always named


def test_the_address_behind_a_known_proxy_is_the_clients(client):
    limits = {"logins_per_address": 1}
    http, _place = client("127.0.0.1", limits=limits, trusted_proxies=["127.0.0.1"])

    def status(forwarded: str) -> int:
        headers = {"x-forwarded-for": forwarded}
        return http.post("/start", json={}, headers=headers).status_code

    assert [status("192.0.2.7"), status("192.0.2.8"), status("192.0.2.7")] == [200, 200, 429]
    # What the client wrote itself stands before what the proxy added.
    assert status("203.0.113.9, 192.0.2.8") == 429


def test_nobody_else_chooses_an_address(client):
    http, _place = client(limits={"logins_per_address": 1}, trusted_proxies=["127.0.0.1"])
    seen = [
        http.post("/start", json={}, headers={"x-forwarded-for": address}).status_code
        for address in ("192.0.2.7", "192.0.2.8")
    ]
    assert seen == [200, 429]


def test_an_ipv6_client_is_its_network():
    assert address_key("2001:db8::1") == address_key("2001:db8::ffff:2")
    assert address_key("2001:db8:0:1::1") != address_key("2001:db8::1")
    assert address_key("::ffff:192.0.2.1") == address_key("192.0.2.1") == "192.0.2.1"
    assert address_key("testclient") == "testclient"


# ── failures ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (psycopg2.OperationalError("grant=secret-value"), (503, "login.unavailable")),
        (RuntimeError("grant=secret-value"), (500, "login.failure")),
    ],
)
def test_a_failure_is_typed_and_says_nothing_of_the_request(
    client, monkeypatch, caplog, failure, code
):
    def fail(*_args):
        raise failure

    http, place = client()
    monkeypatch.setattr(place.store, "grant", fail)
    answer = http.post("/sites", json={"grant": "g"})
    assert (answer.status_code, answer.json()["error_id"]) == code
    assert "secret-value" not in answer.text + caplog.text


def test_the_running_app_ends_logins_of_disabled_accounts(client):
    http, place = client()
    login = _log_in(http, place)
    place.store.put(
        *(account(site, "alice", disabled=True) for site in ("site-a", "site-b")),
    )
    with http:  # the start of the app runs the first sweep
        for _ in range(100):
            answer = http.post("/logout", json={"grant": login["grant"]}).json()
            if answer == {"ended": False}:
                break
    refused = http.post("/sites", json={"grant": login["grant"]})
    assert refused.json()["error_id"] == "login.grant_revoked"
