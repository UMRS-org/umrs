"""The umrs clients find the login that r4 stored for the same deployment."""

from __future__ import annotations

import base64
import importlib
import json
import time
from types import SimpleNamespace

import pytest
import umrs.client
from umrs.agent_mcp.config import resolve_config
from umrs.client.r4_login import r4_login_token, r4_row_with_key
from umrs.client.settings import resolve_gateway

GW = "https://gw.example/one"
TOKEN = "stored-login"
_ENV = (
    "UMRS_GATEWAY_URL",
    "UMRS_JWT_TOKEN",
    "UMRS_API_KEY",
    "UMRS_JWT",
    "UMRS_PROFILE",
    "R4_CONFIG_HOME",
)


class Home:
    """The settings folders of r4 and umrs of one test."""

    def __init__(self, root):
        self.r4, self.connections = root / "r4", root / "umrs" / "connections"
        self.r4.mkdir()
        self.connections.mkdir(parents=True)

    def write(self, name, value):
        text = value if isinstance(value, str) else json.dumps(value)
        (self.r4 / name).write_text(text, encoding="utf-8")

    def login(self, name="mine", url=GW, token=TOKEN, ends=3600.0):
        """What an r4 login leaves, with a row of another name for it."""
        self.write("tokens.json", {name: {"access_token": token, "expires_at": time.time() + ends}})
        self.write("config.json", {"profiles": {name: {"login_gateway_url": url}}})
        self.rows(row("lab", name, url))

    def rows(self, *rows, **extra):
        self.write("sources.json", {"sources": list(rows), **extra})

    def profile(self, name="lab", url=GW, token=None):
        path = self.connections / f"{name}.json"
        zmq = {"host": "127.0.0.1"}
        path.write_text(
            json.dumps({"name": name, "mode": "direct", "gateway_url": url, "zmq": zmq})
        )
        if token:
            path.with_suffix(".token").write_text(token + "\n")
        (self.connections.parent / "current_connection_profile").write_text(name)
        return SimpleNamespace(gateway_url=url, profile_name=name, profile_path=str(path))


def row(name, login, url=GW, kind="platform"):
    return {"name": name, "kind": kind, "url": url, "login_profile": login}


def _jwt(**claims) -> str:
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"h.{body}.s"


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path / "umrs"))
    return Home(tmp_path)


@pytest.fixture
def cli():
    return importlib.import_module("client_umrs")


# -- every client -----------------------------------------------------------


def test_the_python_client_and_the_mcp_server_find_the_login(home):
    home.login()
    home.profile()

    assert resolve_gateway().token == TOKEN
    assert resolve_config().api_key == TOKEN
    assert umrs.client.connect()._transport.config.api_key == TOKEN


def test_the_command_finds_the_login_of_a_row_with_another_name(home, cli):
    home.login()
    connection = home.profile()

    assert cli._resolve_session_jwt(connection) == TOKEN
    assert cli._get_api_key_from_profile(SimpleNamespace(connection=connection)) == TOKEN
    assert cli._info_token(connection) == (TOKEN, "r4 login (tokens.json)")


def test_umrs_ping_sends_the_login(home, cli, monkeypatch):
    home.login()
    home.profile()
    sent = []
    monkeypatch.setattr(
        cli, "_http_ping", lambda url, key=None: sent.append((url, key)) or {"server_ready": True}
    )
    monkeypatch.setattr("sys.argv", ["umrs", "ping"])
    with pytest.raises(SystemExit):
        cli.main()

    assert sent == [(GW, TOKEN)]


def test_an_address_without_a_profile_finds_its_login(home):
    home.login()

    assert resolve_gateway(gateway_url=GW).token == TOKEN


# -- precedence -------------------------------------------------------------


def test_argument_environment_and_token_file_come_first(home, monkeypatch):
    home.login()
    home.profile(token="file-token")

    assert resolve_gateway().token == "file-token"
    monkeypatch.setenv("UMRS_JWT_TOKEN", "env-token")
    assert resolve_gateway().token == "env-token"
    assert resolve_gateway(token="given").token == "given"


def test_the_command_keeps_the_same_order(home, cli, monkeypatch):
    home.login()
    without_file = home.profile("other")
    with_file = home.profile(token="file-token")

    assert cli._resolve_session_jwt(with_file) == "file-token"
    monkeypatch.setenv("UMRS_API_KEY", "env-token")
    assert cli._resolve_session_jwt(with_file) == "env-token"
    assert cli._get_api_key_from_profile_static(without_file) == "env-token"


# -- one login, one deployment ----------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://gw.example/one",
        "https://gw.example/two",
        "https://gw.example",
        "https://gw.example:8443/one",
        "https://other.example/one",
        "https://gw.example@other.example/one",
        "http://localhost:18080",
    ],
)
def test_a_login_is_not_used_for_another_address(home, cli, url):
    home.login()

    assert resolve_gateway(gateway_url=url).token is None
    # Neither when the profile has the name of the login itself.
    assert cli._resolve_session_jwt(home.profile("mine", url)) is None


def test_a_row_moved_to_another_address_does_not_take_the_login_along(home):
    home.login()
    home.rows(row("lab", "mine", "https://other.example"))

    assert r4_login_token("https://other.example") is None


@pytest.mark.parametrize(
    ("made_for", "asked"),
    [
        ("http://localhost:8080", "http://127.0.0.1:8080/"),
        ("https://GW.example/one", "https://gw.example:443/one/"),
    ],
)
def test_spellings_of_one_address_are_one_deployment(home, made_for, asked):
    home.login(url=made_for)

    assert r4_login_token(asked) == TOKEN


@pytest.mark.parametrize(
    ("token", "record", "found"),
    [
        (_jwt(gateway_url=GW), {}, True),
        (_jwt(gateway_url="https://other.example"), {"gateway_url": GW}, False),
        (_jwt(sub="a"), {"gateway_url": GW}, True),
        (TOKEN, {}, False),
    ],
)
def test_where_a_login_was_made_without_the_newer_record(home, token, record, found):
    home.login(token=token)
    home.write("config.json", {"profiles": {"mine": record}})

    assert r4_login_token(GW) == (token if found else None)


# -- several rows -----------------------------------------------------------


def _two_logins(home, **extra):
    home.write("tokens.json", {n: {"access_token": f"token-{n}"} for n in ("a", "b")})
    record = {"login_gateway_url": GW}
    home.write("config.json", {"profiles": {"a": record, "b": record}})
    home.rows(row("row-a", "a"), row("row-b", "b"), **extra)


def test_two_logins_are_never_guessed_between(home):
    _two_logins(home)
    assert r4_login_token(GW) is None
    assert r4_login_token(GW, "row-b") == "token-b"

    _two_logins(home, active="public-models", active_platform="row-a")
    assert r4_login_token(GW) == "token-a"


def test_an_ended_login_is_not_replaced_by_another(home):
    _two_logins(home, active="row-b")
    ended = {"access_token": "token-a", "expires_at": time.time() + 30}
    home.write(
        "tokens.json",
        {"a": ended, "b": {"access_token": "token-b"}, "row-a": {"access_token": "x"}},
    )

    assert r4_login_token(GW, "row-a", same_name=True) is None


def test_a_login_of_the_same_name_needs_no_row(home, cli):
    home.login("lab")
    home.rows()
    connection = home.profile()

    assert cli._resolve_session_jwt(connection) == TOKEN
    connection.gateway_url = None
    assert cli._resolve_session_jwt(connection) == TOKEN


# -- files that cannot be used ----------------------------------------------


def test_without_r4_there_is_no_token(home, cli):
    connection = home.profile()

    access = resolve_gateway()
    assert (access.url, access.token) == (GW, None)
    assert cli._resolve_session_jwt(connection) is None
    assert cli._info_token(connection) == (None, None)
    assert r4_login_token(None) is None


@pytest.mark.parametrize("name", ["sources.json", "tokens.json", "config.json"])
@pytest.mark.parametrize(
    "content",
    ["", "{", "[]", "null", '{"sources": 1, "mine": 1, "profiles": 1}', "[" * 100_000, None],
)
def test_a_damaged_file_means_no_token(home, name, content):
    home.login()
    if content is None:
        (home.r4 / name).unlink()
        (home.r4 / name).mkdir()
    else:
        home.write(name, content)

    assert r4_login_token(GW, "lab", same_name=True) is None


@pytest.mark.parametrize(
    "entry",
    [
        {"access_token": TOKEN, "expires_at": "soon"},
        {"access_token": TOKEN, "expires_at": 0},
        {"access_token": "two\nlines"},
        {"access_token": 7},
        {},
    ],
)
def test_a_damaged_or_ended_token_is_not_used(home, entry):
    home.login()
    home.write("tokens.json", {"mine": entry})

    assert r4_login_token(GW) is None


def test_bad_rows_are_passed_over(home):
    home.login()
    good = row("lab", "mine")
    home.rows(
        1, {}, {**good, "login_profile": [1]}, {**good, "url": "https://[x"}, {**good, "url": 3}, good
    )
    assert r4_login_token(GW) == TOKEN

    home.rows(row("lab", "mine", kind="public"))
    assert r4_login_token(GW) is None


def test_the_r4_folder_can_be_named(home, tmp_path, monkeypatch):
    home.login()
    home.r4.rename(tmp_path / "elsewhere")
    assert r4_login_token(GW) is None

    monkeypatch.setenv("R4_CONFIG_HOME", str(tmp_path / "elsewhere"))
    assert r4_login_token(GW) == TOKEN


def test_the_key_on_the_active_row_is_shown(home, cli):
    home.rows({"name": "lab", "api_key": "key"}, active="lab")
    assert r4_row_with_key() == "lab"
    shown = "\n".join(cli._info_auth(home.profile()))
    assert "sources.json (source=lab)" in shown
    assert "claims" not in shown


@pytest.mark.parametrize("key", ["", None, 7])
def test_a_row_without_a_usable_key_is_not_shown(home, key):
    home.rows({"name": "lab", "api_key": key}, active="lab")
    assert r4_row_with_key() is None


def test_umrs_info_shows_the_claims_and_never_the_token(home, cli):
    token = _jwt(sub="alice", exp=time.time() + 500, project_id="p1", email="a@x")
    home.login(token=token)
    shown = "\n".join(cli._info_auth(home.profile()))

    assert "r4 login (tokens.json)" in shown
    assert all(text in shown for text in ("alice", "s remaining", "p1"))
    assert not any(part in shown for part in (token.split(".")[1], "a@x"))


@pytest.mark.parametrize(
    ("claims", "text"),
    [({}, "no expiry"), ({"exp": 5}, "expired"), ({"exp": "soon"}, "not readable")],
)
def test_umrs_info_shows_an_expiry_in_every_case(cli, claims, text):
    assert text in "\n".join(cli._info_claims(cli._shown_claims(_jwt(**claims))))


def test_umrs_info_says_when_a_token_has_no_claims(cli):
    assert "(decode failed)" in "\n".join(cli._info_claims(cli._shown_claims("opaque")))


def test_umrs_info_names_the_token_that_is_sent(home, cli, monkeypatch, capsys):
    home.login()
    home.profile(token="file-token")
    monkeypatch.setattr(cli, "_http_ping", lambda *_args: {"server_ready": True})
    monkeypatch.setattr(cli, "_info_zmq_status", lambda _connection: "")
    monkeypatch.setattr("sys.argv", ["umrs", "info"])
    with pytest.raises(SystemExit):
        cli.main()

    assert "profile .token (lab)" in capsys.readouterr().out
