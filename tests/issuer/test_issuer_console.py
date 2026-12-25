"""A browser's login at a site's web console: one code, one site, one browser."""

from __future__ import annotations

import base64
import hashlib
import json
from urllib.parse import parse_qsl, urlsplit

import psycopg2
import pytest
from issuer_fakes import SITES, account, read_config, settings
from starlette.testclient import TestClient
from umrs.issuer import cli
from umrs.issuer.app import CONSOLE_COOKIE, create_app
from umrs.issuer.config import CONFIG_ENV, ConfigError
from umrs.issuer.store import IssuerStore
from umrs.shared.site_tokens import SiteTokenSettings, verify_site_token

from umrs_protocol.errors import ERROR_CODE_HEADER

ORIGIN = "https://login.example.org"
VERIFIER = "v" * 43
CHALLENGE = (
    base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).decode().rstrip("=")
)
ASK = {"site": "site-a", "state": "s" * 43, "code_challenge": CHALLENGE}


def _callback(site: str) -> str:
    return f"https://{site}.example.org/auth/web-login/callback"


def _with_consoles(tmp_path, **changes) -> dict:
    document = settings(tmp_path, **changes)
    for name, site in document["sites"].items():
        site["console_callback"] = _callback(name)
    return document


def _browser(place, peer: str = "192.0.2.1") -> TestClient:
    app = create_app(place.issuer, place.clock)
    found = TestClient(app, base_url=ORIGIN, client=(peer, 5000), raise_server_exceptions=False)
    found.follow_redirects = False
    return found


@pytest.fixture
def place(institution, tmp_path):
    return institution(**_with_consoles(tmp_path))


def _at_provider(http: TestClient, **changes) -> str:
    """The provider's address after ``/console``. The front end cuts the login
    path off, so the cookie is carried by hand below."""
    answer = http.get("/console", params={**ASK, **changes})
    assert answer.status_code == 303, answer.text
    return answer.headers["location"]


def _come_back(http: TestClient, query: dict[str, str]):
    cookies = [f"{cookie.name}={cookie.value}" for cookie in http.cookies.jar]
    return http.get("/callback", params=query, headers={"cookie": "; ".join(cookies)})


def _provider_answer(place, address: str, **claims) -> dict[str, str]:
    code = place.provider.log_in(address, **claims)
    return {"code": code, "state": dict(parse_qsl(urlsplit(address).query))["state"]}


def _query(answer) -> dict[str, str]:
    assert answer.status_code == 303, answer.text
    return dict(parse_qsl(urlsplit(answer.headers["location"]).query))


def _code(http: TestClient, place, **claims) -> str:
    return _query(_come_back(http, _provider_answer(place, _at_provider(http), **claims)))["code"]


def _redeem(http: TestClient, code: str, **changes):
    fields = {"site": "site-a", "callback": _callback("site-a"), "verifier": VERIFIER}
    return http.post("/console-token", json={**fields, "code": code, **changes})


def _word(answer) -> tuple[int, str]:
    return answer.status_code, answer.headers[ERROR_CODE_HEADER]


NOT_STARTED = (401, "login.not_started")


def test_a_browser_gets_a_code_and_the_site_its_token(place, tmp_path, monkeypatch):
    http = _browser(place)
    back = _come_back(http, _provider_answer(place, _at_provider(http)))
    assert back.headers["location"].startswith(f"{_callback('site-a')}?code=")
    assert back.headers["cache-control"] == "no-store"
    assert back.headers["referrer-policy"] == "no-referrer"
    answer = _query(back)
    assert answer.keys() == {"code", "state"}
    assert answer["state"] == ASK["state"]
    issued = _redeem(http, answer["code"]).json()
    assert (issued["site"], issued["username"], issued["roles"]) == ("site-a", "alice", ["user"])
    claims = _claims_at(place, "site-a", issued["token"], tmp_path, monkeypatch)
    assert claims["exp"] - claims["iat"] == 3600


def _claims_at(place, site: str, token: str, tmp_path, monkeypatch) -> dict:
    """What the site's own verifier reads."""
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    public = tmp_path / "public.json"
    assert cli.main(["public-keys", "--site", site, "--out", str(public)]) == 0
    env = {"JWT_SITE_KEYS_FILE": str(public), "JWT_SITE_ISSUER": place.issuer.config.issuer}
    here = SiteTokenSettings.from_env({**env, "JWT_SITE_NAME": site})
    return verify_site_token(token, here, now=place.clock())


def test_nothing_secret_is_written_down(place, audit, caplog):
    caplog.set_level("DEBUG", logger="umrs")
    http = _browser(place)
    answer = _provider_answer(place, _at_provider(http))
    (cookie,) = http.cookies.jar
    code = _query(_come_back(http, answer))["code"]
    token = _redeem(http, code).json()["token"]
    assert [row["event"] for row in audit] == ["login.granted", "login.site_token"]
    written = json.dumps(audit) + place.store.stored_text() + caplog.text
    for secret in (code, token, VERIFIER, cookie.value.partition("~")[0]):
        assert secret not in written


def test_the_cookie_is_for_the_callback_of_this_browser_only(place):
    http = _browser(place)
    line = http.get("/console", params=ASK).headers["set-cookie"].lower()
    parts = {part.strip() for part in line.split(";")[1:]}
    assert {"httponly", "secure", "samesite=lax", "path=/umrs/callback", "max-age=600"} <= parts
    back = _come_back(http, _provider_answer(place, _at_provider(http)))
    assert "max-age=0" in back.headers["set-cookie"].lower()


@pytest.mark.parametrize(
    "wrong",
    [
        {"site": "site-b"},
        {"site": "site-b", "callback": _callback("site-b")},
        {"callback": _callback("site-b")},
        {"callback": _callback("site-a") + "/"},
        {"verifier": "w" * 43},
        {"verifier": CHALLENGE},
    ],
)
def test_a_code_is_for_its_site_address_and_browser(place, wrong):
    """And it is used up by the attempt."""
    http = _browser(place)
    code = _code(http, place)
    assert _word(_redeem(http, code, **wrong)) == NOT_STARTED
    assert _word(_redeem(http, code)) == NOT_STARTED


def test_a_code_is_good_once_and_for_a_minute(place):
    http = _browser(place)
    code = _code(http, place)
    place.clock.value += 59
    assert _redeem(http, code).status_code == 200
    assert _word(_redeem(http, code)) == NOT_STARTED
    late = _code(http, place)
    place.clock.value += 60
    assert _word(_redeem(http, late)) == NOT_STARTED


def test_a_code_is_no_grant_and_a_grant_no_code(place):
    http = _browser(place)
    refused = http.post("/site-token", json={"grant": _code(http, place), "site": "site-a"})
    assert _word(refused) == (401, "login.grant_unknown")
    assert _word(_redeem(http, place.log_in().grant)) == NOT_STARTED


def test_an_unused_code_is_cleaned_up(place):
    _code(_browser(place), place)
    made = place.store.stored_text()
    place.clock.value += 61
    place.issuer.sweep()
    assert CHALLENGE in made
    assert CHALLENGE not in place.store.stored_text()


# ── the browser that began, and no other ────────────────────────────────────


def test_another_browser_gets_no_code(place):
    http, other = _browser(place), _browser(place)
    answer = _provider_answer(place, _at_provider(http))
    assert _word(_come_back(other, answer)) == NOT_STARTED
    _at_provider(other)  # its own login has another state
    assert _word(_come_back(other, answer)) == NOT_STARTED
    assert "code" in _query(_come_back(http, answer))


@pytest.mark.parametrize("part", [1, 2, 3])
def test_a_changed_cookie_names_no_login(place, part):
    http = _browser(place)
    answer = _provider_answer(place, _at_provider(http))
    (cookie,) = http.cookies.jar
    parts = cookie.value.split("~")
    parts[part] = {1: "site-b", 2: "t" * 43, 3: "c" * 43}[part]
    cookie.value = "~".join(parts)
    assert _query(_come_back(http, answer))["error"] == "not_started"


def test_a_console_login_gives_no_grant(place):
    """Its parts do not complete a login of the other kind."""
    http = _browser(place)
    answer = _provider_answer(place, _at_provider(http))
    (cookie,) = http.cookies.jar
    login = cookie.value.partition("~")[0]
    for state in (answer["state"], answer["state"].removeprefix("console-")):
        fields = {"login": login, "state": state, "code": answer["code"]}
        assert _word(http.post("/complete", json=fields)) == NOT_STARTED


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"site": "nowhere"}, (404, "login.site_unknown")),
        ({"site": ""}, (404, "login.site_unknown")),
        ({"state": "short"}, (400, "login.bad_request")),
        ({"state": "s" * 40 + "~~~"}, (400, "login.bad_request")),
        ({"code_challenge": ""}, (400, "login.bad_request")),
        ({"code_challenge": "c" * 44}, (400, "login.bad_request")),
    ],
)
def test_a_wrong_start_is_refused(place, change, word):
    answer = _browser(place).get("/console", params={**ASK, **change})
    assert _word(answer) == word
    assert "set-cookie" not in answer.headers


def test_no_address_is_taken_from_the_request(place):
    http = _browser(place)
    asked = {"callback": "https://evil.example", "redirect_uri": "https://evil.example"}
    address = http.get("/console", params={**ASK, **asked}).headers["location"]
    assert "evil" not in address
    back = _come_back(http, {**_provider_answer(place, address), **asked})
    assert back.headers["location"].startswith(_callback("site-a") + "?")


def test_a_site_without_an_address_has_no_console_login(institution, tmp_path):
    document = settings(tmp_path)
    document["sites"]["site-b"]["console_callback"] = _callback("site-b")
    http = _browser(institution(**document))
    assert _word(http.get("/console", params=ASK)) == (403, "login.method_off")


# ── who may not log in goes back to the site with a word ────────────────────


@pytest.mark.parametrize(
    ("claims", "word"),
    [
        ({"sub": "employee-77"}, "identity_unknown"),
        ({"nonce": "another"}, "id_token_refused"),
        ({}, "second_factor_required"),
    ],
)
def test_a_refused_login_returns_with_its_word(institution, tmp_path, audit, claims, word):
    http_place = institution(
        **_with_consoles(tmp_path, second_factor={"admins": "enforce", "everyone": "enforce"})
    )
    http = _browser(http_place)
    back = _come_back(http, _provider_answer(http_place, _at_provider(http), **claims))
    assert _query(back) == {"error": word, "state": ASK["state"]}
    assert (audit[-1]["event"], audit[-1]["details"]["reason"]) == ("login.refused", word)


def test_a_proven_second_factor_passes(institution, tmp_path):
    enforced = institution(**_with_consoles(tmp_path, second_factor={"everyone": "enforce"}))
    http = _browser(enforced)
    assert _redeem(http, _code(http, enforced, acr="urn:example:2fa")).status_code == 200


def test_an_error_of_the_provider_returns_as_one_word(place):
    http = _browser(place)
    state = _provider_answer(place, _at_provider(http))["state"]
    back = _come_back(http, {"error": "access_denied", "state": state})
    assert _query(back) == {"error": "provider_refused", "state": ASK["state"]}


def test_a_database_failure_returns_as_one_word(place, monkeypatch):
    http = _browser(place)
    answer = _provider_answer(place, _at_provider(http))

    def away(*_args):
        raise psycopg2.OperationalError("password=secret")

    monkeypatch.setattr(place.store, "add_code", away)
    assert _query(_come_back(http, answer))["error"] == "unavailable"


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"disabled": True}, (403, "login.account_disabled")),
        ({"subject": "somebody-else"}, (403, "login.identity_ambiguous")),
    ],
)
def test_the_record_decides_when_the_code_is_redeemed(place, change, word):
    http = _browser(place)
    code = _code(http, place)
    place.store.put(account("site-a", "alice", **{"subject": "subject-alice", **change}))
    assert _word(_redeem(http, code)) == word


def test_ending_a_persons_logins_ends_their_codes(place):
    http = _browser(place)
    code = _code(http, place)
    assert place.issuer.revoke_user("alice") == 1
    assert _word(_redeem(http, code)) == (401, "login.grant_revoked")


# ── limits and settings ─────────────────────────────────────────────────────


def test_starts_and_redemptions_are_limited(institution, tmp_path):
    limits = {"logins_per_address": 2, "redemptions_per_address": 2}
    http = _browser(institution(**_with_consoles(tmp_path, limits=limits)))
    starts = [http.get("/console", params=ASK).status_code for _ in range(3)]
    assert starts == [303, 303, 429]
    assert [_redeem(http, "guess").status_code for _ in range(3)] == [401, 401, 429]


@pytest.mark.parametrize("configured", [False, True])
def test_used_up_console_starts_leave_the_other_logins_alone(institution, tmp_path, configured):
    """Any page can make a browser ask for ``/console``."""
    document = (_with_consoles if configured else settings)(tmp_path)
    http = _browser(institution(**document))
    codes = [http.get("/console", params=ASK).status_code for _ in range(31)]
    assert codes == [303 if configured else 403] * 30 + [429]
    assert http.post("/start", json={}).status_code == 200


def test_made_up_codes_do_not_lock_out_a_good_one(place):
    """All requests of a gateway come from its one address."""
    http = _browser(place)
    code = _code(http, place)
    assert {_redeem(http, f"x{number}").status_code for number in range(300)} == {401}
    assert _redeem(http, code).status_code == 200
    refused = http.post("/site-token", json={"grant": "none", "site": "site-a"})
    assert _word(refused) == (401, "login.grant_unknown")  # counted apart


def test_a_large_redemption_is_refused(place):
    assert _word(_redeem(_browser(place), "c" * 17_000)) == (413, "login.too_large")


@pytest.mark.parametrize(
    "address",
    [
        "http://site-a.example.org/auth/web-login/callback",
        "https://site-a.example.org/back?next=/",
        "https://user@site-a.example.org/auth/web-login/callback",
        "https://site-a.example.org/back",
        "https://shared.example.org/site-a/auth/web-login/callback",
        "/auth/web-login/callback",
        "https://site-a.example.org/auth/web-login/callback?",
        "https://site-a.example.org/auth/web-login/callback#",
        # Hosts that a browser reads as another text.
        "https://\uff53ite-b.example.org/auth/web-login/callback",
        "https://site%2Db.example.org/auth/web-login/callback",
        "https://site-b.example.org\\.example.net/auth/web-login/callback",
        "https://3221225985/auth/web-login/callback",
        "https://192.0.2.0x1/auth/web-login/callback",
        5,
    ],
)
def test_a_wrong_console_address_stops_the_start(tmp_path, address):
    document = settings(tmp_path)
    document["sites"]["site-a"]["console_callback"] = address
    with pytest.raises(ConfigError, match="console_callback"):
        read_config(tmp_path, document)


@pytest.mark.parametrize("address", ["http://127.0.0.1:18338/callback", ORIGIN + "/umrs/back"])
def test_a_console_needs_our_own_callback_route(tmp_path, address):
    document = _with_consoles(tmp_path)
    document["provider"]["redirect_uri"] = address
    del document["provider"]["client_callback"]  # it has a rule of its own
    with pytest.raises(ConfigError, match="console_callback"):
        read_config(tmp_path, document)
    del document["provider"]
    with pytest.raises(ConfigError, match="console_callback"):
        read_config(tmp_path, {**document, "old_tokens": "accept"})


@pytest.mark.parametrize(
    "host",
    ["site-b.example.org", "SITE-B.example.org.", "site-b.example.org:8443", "login.example.org"],
)
def test_a_console_has_a_host_of_its_own(tmp_path, host):
    """Pages of one host can read each other's address, and the code in it."""
    document = _with_consoles(tmp_path)
    document["sites"]["site-a"]["console_callback"] = f"https://{host}/auth/web-login/callback"
    with pytest.raises(ConfigError, match="console_callback needs a host of its own"):
        read_config(tmp_path, document)


def test_the_login_path_has_a_host_that_can_be_compared(tmp_path):
    document = _with_consoles(tmp_path)
    address = "https://\uff53ite-a.example.org/callback"
    document["provider"]["redirect_uri"] = address
    del document["provider"]["client_callback"]  # it has a rule of its own
    with pytest.raises(ConfigError, match="console_callback needs a provider.redirect_uri"):
        read_config(tmp_path, document)


@pytest.mark.parametrize("ending", ["?", "#"])
@pytest.mark.parametrize("name", ["authorize_url", "redirect_uri", "token_url"])
def test_an_empty_query_or_fragment_stops_the_start(tmp_path, name, ending):
    document = settings(tmp_path)
    document["provider"][name] += ending
    with pytest.raises(ConfigError, match=name):
        read_config(tmp_path, document)


def test_the_console_of_the_only_site_may_be_beside_the_login_path(tmp_path):
    document = _with_consoles(tmp_path)
    del document["sites"]["site-b"]
    document["sites"]["site-a"]["console_callback"] = f"{ORIGIN}/auth/web-login/callback"
    assert read_config(tmp_path, document).consoles


def test_check_names_the_consoles(tmp_path, monkeypatch, capsys):
    read_config(tmp_path, _with_consoles(tmp_path))
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "issuer.json"))
    assert cli.main(["check"]) == 0
    said = capsys.readouterr().out
    assert all(f"web console of {site}: {_callback(site)}" in said for site in SITES)


def test_the_right_on_codes_is_needed_only_with_a_console(database, pool):
    store = IssuerStore(pool, ["site-a"])
    role = urlsplit(database.issuer_url).username
    database.run(f"REVOKE DELETE ON login_console_codes FROM {role}")
    try:
        store.check()
        with pytest.raises(ConfigError, match="DELETE on login_console_codes"):
            store.check(consoles=True)
    finally:
        database.run(f"GRANT DELETE ON login_console_codes TO {role}")
    store.check(consoles=True)


@pytest.mark.parametrize("value", ["the-code-itself", "", "A" * 64])
def test_the_code_table_takes_hashes_only(database, value):
    insert = "INSERT INTO login_console_codes VALUES (%s, %s, 'site-a', 'u', 'c', now())"
    for row in ((value, "a" * 64), ("a" * 64, value)):
        with pytest.raises(psycopg2.errors.CheckViolation):
            database.run(insert, *row)


def test_the_cookie_name_is_kept_to_https():
    assert CONSOLE_COOKIE.startswith("__Secure-")
