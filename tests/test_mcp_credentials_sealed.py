"""Stored MCP server credentials are sealed at rest.

``mcp_servers.auth_config`` held the credential as plain JSON; only the API's
answers hid it. The fake table below keeps what the store writes, so a test can
look at the column itself; the ``pg`` tests repeat the core on PostgreSQL.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tests.test_mcp_registration_owner import _KEY_MIGRATION, _REGISTRY, _pg_conn, pg
from umrs.api import mcp as mcp_api
from umrs.mcp.store import MCPServerStore
from umrs.shared.storage import project_storage as ps

SECRET = "s3cr3t-upstream"
CONFIG = {"token": SECRET, "header": "X-API-Key"}
TS = datetime(2026, 12, 24, tzinfo=timezone.utc)
CODE = "x-platform-error-code"


class _Table:
    """``mcp_servers`` keyed by (project, name), behind one connection."""

    closed = 0

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict] = {}
        self._result: list[tuple] = []

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def get_transaction_status(self) -> int:
        return 0

    def commit(self) -> None:
        pass

    rollback = commit

    def execute(self, sql, params=()) -> None:
        text = " ".join(sql.split())
        for prefix, handler in (
            ("INSERT INTO mcp_servers", self._upsert),
            ("SELECT server_id, name, project_id, auth_config", self._plaintext),
            ("UPDATE mcp_servers SET auth_config", self._reseal),
            ("SELECT server_id, name, version", self._servers),
            ("SELECT s.server_id", self._servers),
        ):
            if text.startswith(prefix):
                self._result = handler(params)
                return
        self._result = []

    def _upsert(self, p):
        project = (p[10] or "").strip()
        kept = self.rows.get((project, p[1]), {"server_id": p[0]})
        self.add(
            p[1], json.loads(p[7]), project_id=p[10], auth_type=p[6], server_id=kept["server_id"]
        )
        return [(kept["server_id"], TS, TS)]

    def add(self, name, auth_config, *, project_id=None, auth_type="api_key", server_id="mcp-1"):
        self.rows[((project_id or "").strip(), name)] = {
            "server_id": server_id,
            "name": name,
            "project_id": project_id,
            "auth_type": auth_type,
            "auth_config": auth_config,
        }

    def _plaintext(self, _params):
        return [
            (r["server_id"], r["name"], r["project_id"], r["auth_config"])
            for r in self.rows.values()
            if r["auth_config"] and "umrs_sealed" not in r["auth_config"]
        ]

    def _reseal(self, params):
        for row in self.rows.values():
            if row["server_id"] == params[1]:
                row["auth_config"] = json.loads(params[0])
        return []

    def _servers(self, _params):
        return [
            (
                r["server_id"], r["name"], "1", "http://mcp.example.org", "http", "healthy", "",
                r["auth_type"], r["auth_config"], {}, None, r["project_id"], "local",
                "local-safe", TS, TS,
            )
            for r in self.rows.values()
        ]  # fmt: skip

    def fetchone(self):
        return self._result[0] if self._result else None

    def fetchall(self):
        return list(self._result)


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv(ps.KEY_ENV, "key-1")


@pytest.fixture
def table():
    return _Table()


@pytest.fixture
def api(table, monkeypatch):
    """The real routes over the real store; ``api.sent`` is the upstream call."""
    from umrs.api import governance

    monkeypatch.setattr(mcp_api, "_store", MCPServerStore(table))
    monkeypatch.setattr(mcp_api, "_refuse_blocked_resolution", AsyncMock())
    monkeypatch.setattr(mcp_api, "_record_registration_audit", lambda *_a: None)
    monkeypatch.setattr(governance, "check_quota", lambda *_a: None)
    sent = AsyncMock(return_value={"content": []})
    monkeypatch.setattr(mcp_api, "_proxy_tool_call", sent)
    app = FastAPI()
    app.include_router(mcp_api.router)
    return SimpleNamespace(client=TestClient(app), sent=sent)


def _register(api, config=CONFIG, *, name="search", project="proj-a"):
    return api.client.post(
        "/umrs/mcp/servers",
        json={
            "name": name,
            "url": "https://mcp.example.org",
            "auth_type": "api_key" if config else "none",
            "auth_config": config,
            "project_id": project,
        },
    )


def _call(api):
    return api.client.post("/umrs/mcp/call", json={"tool": "t", "arguments": {}})


def _headers_sent(api) -> dict:
    return api.sent.await_args.kwargs["auth_headers"]


def _assert_call_refused(api, status: int, code: str):
    resp = _call(api)
    assert (resp.status_code, resp.headers[CODE]) == (status, code)
    assert SECRET not in resp.text
    api.sent.assert_not_awaited()
    return resp


def test_the_column_holds_a_sealed_envelope_and_the_call_the_credential(api, table):
    resp = _register(api)
    assert resp.status_code == 201
    assert resp.json()["auth_config"] == {"token": "***", "header": "***"}
    stored = table.rows["proj-a", "search"]["auth_config"]
    assert SECRET not in json.dumps(stored) and "X-API-Key" not in json.dumps(stored)
    assert stored["keys"] == ["token", "header"]
    assert _call(api).status_code == 200
    assert _headers_sent(api) == {"X-API-Key": SECRET}


def test_registering_again_keeps_the_id_and_replaces_the_credential(api):
    first = _register(api).json()["server_id"]
    assert _register(api, {"token": "second"}).json()["server_id"] == first
    assert _call(api).status_code == 200
    assert _headers_sent(api) == {"Authorization": "Bearer second"}


def test_a_padded_project_is_the_same_project(api, table):
    _register(api, project=" proj-a ")
    table.rows["proj-a", "search"]["project_id"] = "proj-a"
    assert _call(api).status_code == 200


def test_servers_from_the_store_never_carry_the_plaintext(table):
    table.add("old", dict(CONFIG))
    store = MCPServerStore(table)
    made = store.register_server("new", "http://mcp.example.org", auth_config=CONFIG)
    for server in (made, *store.list_servers()):
        assert SECRET not in repr(server)


@pytest.mark.parametrize("moved_to", [("search", "proj-b"), ("other", "proj-a")])
def test_a_sealed_text_moved_to_another_row_does_not_open(api, table, moved_to):
    _register(api)
    stored = table.rows.pop(("proj-a", "search"))["auth_config"]
    table.add(moved_to[0], stored, project_id=moved_to[1])
    resp = _assert_call_refused(api, 409, "mcp.credential_unreadable")
    assert "sealed_value_invalid" in resp.text


@pytest.mark.parametrize("text", ["v1:", "v1:{kid}:AAAA", "v1:{kid}:A", "plain", None, 7])
def test_a_damaged_sealed_text_is_refused_by_name(api, table, text):
    _register(api)
    stored = table.rows["proj-a", "search"]["auth_config"]
    kid = stored["umrs_sealed"].split(":")[1]
    stored["umrs_sealed"] = text.format(kid=kid) if isinstance(text, str) else text
    _assert_call_refused(api, 409, "mcp.credential_unreadable")


def test_a_changed_key_is_refused_by_name(api, monkeypatch):
    _register(api)
    monkeypatch.setenv(ps.KEY_ENV, "key-2")
    resp = _assert_call_refused(api, 409, "mcp.credential_unreadable")
    assert "sealing_key_changed" in resp.text


def test_without_a_key_a_credential_is_neither_stored_nor_opened(api, table, monkeypatch):
    _register(api)
    monkeypatch.delenv(ps.KEY_ENV)
    resp = _register(api, name="second")
    assert (resp.status_code, resp.headers[CODE]) == (503, "mcp.sealing_unavailable")
    assert ps.KEY_ENV in resp.text and SECRET not in resp.text
    assert list(table.rows) == [("proj-a", "search")]
    _assert_call_refused(api, 503, "mcp.sealing_unavailable")
    listed = api.client.get("/umrs/mcp/servers").json()
    assert listed[0]["auth_config"] == {"token": "***", "header": "***"}


def test_without_credentials_no_key_is_needed(api, table, monkeypatch):
    monkeypatch.delenv(ps.KEY_ENV)
    assert _register(api, {}).status_code == 201
    assert table.rows["proj-a", "search"]["auth_config"] == {}
    assert _call(api).status_code == 200
    assert _headers_sent(api) == {}


def test_a_plaintext_row_works_with_a_key_and_is_refused_without(api, table, monkeypatch):
    table.add("old", dict(CONFIG), project_id="proj-a")
    assert _call(api).status_code == 200
    assert _headers_sent(api) == {"X-API-Key": SECRET}
    api.sent.reset_mock()
    monkeypatch.delenv(ps.KEY_ENV)
    _assert_call_refused(api, 503, "mcp.sealing_unavailable")
    listed = api.client.get("/umrs/mcp/servers").json()
    assert listed[0]["auth_config"] == {"token": "***", "header": "***"}


def _pool(conn):
    return SimpleNamespace(getconn=lambda: conn, putconn=lambda *_a, **_k: None)


def _boot(monkeypatch, table) -> None:
    import umrs.jobs.adapters as adapters
    import umrs.mcp as mcp_pkg
    from umrs.server.http_sidecar import _init_mcp_store

    monkeypatch.setattr(mcp_pkg, "ensure_schema", lambda _conn: 1)
    monkeypatch.setattr(mcp_api, "_store", None)
    monkeypatch.setattr(adapters, "_MCP_REGISTRY", None)
    _init_mcp_store(SimpleNamespace(state=SimpleNamespace()), _pool(table))
    assert mcp_api._store is not None


def test_the_boot_seals_plaintext_rows(api, table, monkeypatch):
    table.add("old", dict(CONFIG), project_id="proj-a")
    table.add("open", {}, server_id="mcp-2")
    _boot(monkeypatch, table)
    sealed = table.rows["proj-a", "old"]["auth_config"]
    assert SECRET not in json.dumps(sealed) and sealed["umrs_sealed"]
    assert table.rows["", "open"]["auth_config"] == {}
    _boot(monkeypatch, table)  # sealed rows are left alone
    assert table.rows["proj-a", "old"]["auth_config"] == sealed
    assert _call(api).status_code == 200
    assert _headers_sent(api) == {"X-API-Key": SECRET}


def test_a_boot_without_a_key_says_so_and_changes_nothing(table, monkeypatch, caplog):
    table.add("old", dict(CONFIG))
    monkeypatch.delenv(ps.KEY_ENV)
    _boot(monkeypatch, table)
    assert table.rows["", "old"]["auth_config"] == CONFIG
    assert ps.KEY_ENV in caplog.text and SECRET not in caplog.text


_READS = {
    "get": lambda store: store.get_server("mcp-1"),
    "by_name": lambda store: store.get_server_by_name("old", project_id="proj-a"),
    "list": lambda store: store.list_servers(),
    "for_tool": lambda store: store.get_server_for_tool("t"),
}


@pytest.mark.parametrize("read", _READS.values(), ids=_READS)
def test_a_read_seals_a_row_an_older_server_wrote_after_the_boot(table, caplog, read):
    table.add("old", dict(CONFIG), project_id="proj-a")
    read(MCPServerStore(pool=_pool(table)))
    stored = table.rows["proj-a", "old"]["auth_config"]
    assert SECRET not in json.dumps(stored) and stored["umrs_sealed"]
    assert "older UMRS version" in caplog.text and SECRET not in caplog.text


def test_a_read_answers_when_the_row_cannot_be_sealed(table, monkeypatch, caplog):
    def refuse(_params):
        raise RuntimeError(SECRET)

    table.add("old", dict(CONFIG))
    monkeypatch.setattr(table, "_reseal", refuse)
    assert len(MCPServerStore(pool=_pool(table)).list_servers()) == 1
    assert "not sealed: RuntimeError" in caplog.text and SECRET not in caplog.text


def test_a_read_never_writes_without_a_key_or_on_a_callers_connection(table, monkeypatch):
    table.add("old", dict(CONFIG))
    MCPServerStore(table).list_servers()
    monkeypatch.delenv(ps.KEY_ENV)
    MCPServerStore(pool=_pool(table)).list_servers()
    assert table.rows["", "old"]["auth_config"] == CONFIG


def test_the_first_storage_key_must_be_the_jwt_secret_in_use(api, monkeypatch):
    monkeypatch.delenv(ps.KEY_ENV)
    monkeypatch.setenv("JWT_SECRET", "jwt-1")
    _register(api)
    monkeypatch.setenv(ps.KEY_ENV, "fresh")
    resp = _assert_call_refused(api, 409, "mcp.credential_unreadable")
    assert ps.KEY_ENV in resp.text and "JWT_SECRET" in resp.text
    monkeypatch.setenv(ps.KEY_ENV, "jwt-1")
    monkeypatch.setenv("JWT_SECRET", "jwt-2")
    assert _call(api).status_code == 200
    assert _headers_sent(api) == {"X-API-Key": SECRET}


def test_project_storage_tokens_from_before_still_open(monkeypatch):
    """Sealed with the code of 2026-12-23: the generalised seal reads it."""
    monkeypatch.setenv(ps.KEY_ENV, "unit-test-key")
    token = "v1:ed64fb2a:9XhdPTKtLhRcuogXOIPIA+OJeo0CrsyEk7ZtJJQqpe7kGvBC7sYtEOz9IC3P2Byza5Mb6Q=="
    assert ps.unseal(token, project_id="proj-a", field="s3") == "http://ak:sk@site-a:8333"


# ── real Postgres ───────────────────────────────────────────────────────────


@pytest.fixture
def pg_conn():
    with _pg_conn((*_REGISTRY, _KEY_MIGRATION)) as conn:
        yield conn


def _column(conn) -> str:
    with conn.cursor() as cur:
        cur.execute("SELECT string_agg(auth_config::text, ' ') FROM mcp_servers")
        return cur.fetchone()[0]


@pg
def test_pg_registration_is_sealed_and_opens(pg_conn):
    store = MCPServerStore(pg_conn)
    store.register_server(
        "s", "http://mcp.example.org", auth_type="api_key", auth_config=CONFIG, project_id=" p "
    )
    assert SECRET not in _column(pg_conn)
    server = store.get_server_by_name("s", project_id="p")
    assert mcp_api._upstream_auth_headers(server) == {"X-API-Key": SECRET}


@pg
def test_pg_plaintext_rows_are_sealed_once_and_keep_their_timestamps(pg_conn):
    with pg_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO mcp_servers (server_id, name, url, auth_type, auth_config, updated_at)"
            " VALUES ('mcp-old', 'old', 'http://mcp.example.org', 'api_key', %s, %s),"
            "        ('mcp-none', 'none', 'http://mcp.example.org', 'none', '{}', %s),"
            "        ('mcp-null', 'null', 'http://mcp.example.org', 'none', NULL, %s)",
            (json.dumps(CONFIG), TS, TS, TS),
        )
    pg_conn.commit()
    store = MCPServerStore(pg_conn)
    assert store.reseal_plaintext_credentials() == 1
    assert store.reseal_plaintext_credentials() == 0
    assert SECRET not in _column(pg_conn)
    server = store.get_server("mcp-old")
    assert mcp_api._upstream_auth_headers(server) == {"X-API-Key": SECRET}
    assert server.updated_at.timestamp() == TS.timestamp()


@pg
def test_pg_a_row_locked_by_an_older_server_is_sealed_by_the_next_read(pg_conn):
    """The boot skips the row; the older server then commits its plaintext."""
    import psycopg2
    from tests.test_mcp_registration_owner import _db_url

    store = MCPServerStore(pool=_pool(pg_conn))
    store.register_server("s", "http://mcp.example.org", auth_type="api_key", auth_config=CONFIG)
    with pg_conn.cursor() as cur:
        cur.execute("SELECT quote_ident(current_schema())")
        table = f"{cur.fetchone()[0]}.mcp_servers"
    pg_conn.commit()
    older = psycopg2.connect(_db_url())
    try:
        with older.cursor() as cur:
            cur.execute(f"UPDATE {table} SET auth_config = %s", (json.dumps(CONFIG),))
        assert store.reseal_plaintext_credentials() == 0
        older.commit()
    finally:
        older.close()
    assert SECRET in _column(pg_conn)
    pg_conn.rollback()
    server = store.get_server_by_name("s")
    assert mcp_api._upstream_auth_headers(server) == {"X-API-Key": SECRET}
    assert SECRET not in _column(pg_conn)
