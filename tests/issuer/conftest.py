"""The login issuer over a memory store and, with a database, over Postgres.

The Postgres half runs as a role that holds only what ``doc/login_issuer.md``
grants, on a database built by the migrations, so the guide is tested too.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest
from issuer_fakes import (
    SITES,
    Clock,
    FakeProvider,
    MemoryStore,
    account,
    read_config,
    settings,
)
from test_migration_completeness import _admin, _server_url
from umrs.api import audit_events
from umrs.issuer.provider import Provider
from umrs.issuer.service import Issuer, Login
from umrs.issuer.store import Account, IssuerStore
from umrs.shared import auth

GUIDE = Path(__file__).parents[2] / "doc" / "login_issuer.md"


# ── Postgres ────────────────────────────────────────────────────────────────


@dataclass
class Database:
    """``url`` for the test, ``issuer_url`` as the issuer's restricted role."""

    url: str
    issuer_url: str

    def run(self, sql: str, *params: Any) -> list[tuple]:
        import psycopg2

        connection = psycopg2.connect(self.url)
        try:
            with connection, connection.cursor() as cursor:
                cursor.execute(sql, params or None)
                return cursor.fetchall() if cursor.description else []
        finally:
            connection.close()


def _documented_grants(role: str) -> str:
    grants = re.findall(r"^ *(GRANT .*;)$", GUIDE.read_text(encoding="utf-8"), re.MULTILINE)
    assert grants, "the guide lists no grants"
    return "\n".join(grants).replace("umrs_issuer", role)


@pytest.fixture(scope="session")
def migrated() -> Iterator[Database]:
    psycopg2 = pytest.importorskip("psycopg2")
    server = _server_url()
    if server is None:
        pytest.skip("needs UMRS_TEST_DB_URL or a POSTGRES_HOST test server")
    from umrs.migrations import apply_migrations

    mark = uuid.uuid4().hex[:12]
    name, role, password = f"umrs_issuer_{mark}", f"issuer_{mark}", uuid.uuid4().hex
    parts = urlsplit(server)
    url = urlunsplit(parts._replace(path=f"/{name}"))
    place = parts.netloc.rpartition("@")[2]
    _admin(server, f'CREATE DATABASE "{name}"')
    try:
        connection = psycopg2.connect(url)
        try:
            apply_migrations(connection)
        finally:
            connection.close()
        _admin(server, f"CREATE ROLE {role} LOGIN PASSWORD '{password}'")
        database = Database(
            url, urlunsplit(parts._replace(netloc=f"{role}:{password}@{place}", path=f"/{name}"))
        )
        database.run(_documented_grants(role))
        yield database
    finally:
        _admin(server, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        _admin(server, f"DROP ROLE IF EXISTS {role}")


@pytest.fixture
def database(migrated: Database) -> Database:
    migrated.run(
        "TRUNCATE users, login_starts, login_grants, login_used_tokens, login_keys,"
        " login_console_codes, audit_events"
    )
    return migrated


@pytest.fixture
def pool(database: Database) -> Iterator[Any]:
    from umrs.shared.pg import BlockingThreadedConnectionPool

    found = BlockingThreadedConnectionPool(1, 8, dsn=database.issuer_url)
    yield found
    found.closeall()


class PostgresStore(IssuerStore):
    """The real store, with the test's hands on the user records."""

    def __init__(self, pool: Any, database: Database) -> None:
        super().__init__(pool, SITES)
        self._database = database

    def put(self, *accounts: Account) -> None:
        for item in accounts:
            self._database.run(
                "INSERT INTO users (venue, username, email, role, disabled, projects, oidc_subject)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (venue, username) DO UPDATE SET"
                " role = EXCLUDED.role, disabled = EXCLUDED.disabled,"
                " projects = EXCLUDED.projects, oidc_subject = EXCLUDED.oidc_subject",
                *(item.site, item.username, item.email, item.role, item.disabled),
                *(json.dumps(item.projects), item.subject),
            )

    def remove(self, username: str) -> None:
        self._database.run("DELETE FROM users WHERE username = %s", username)

    def stored_text(self) -> str:
        tables = ("login_starts", "login_grants", "login_used_tokens", "login_keys")
        tables += ("login_console_codes",)
        return "\n".join(
            repr(row) for table in tables for row in self._database.run(f"SELECT * FROM {table}")
        )


# ── the institution ─────────────────────────────────────────────────────────


@dataclass
class Institution:
    """Alice has an account at both sites, linked to the provider; Bob, not
    linked, only at site-a, as its administrator."""

    issuer: Issuer
    store: Any
    provider: FakeProvider
    clock: Clock

    def log_in(self, **claims: Any) -> Login:
        begun = self.issuer.start()
        code = self.provider.log_in(begun["authorize_url"], **claims)
        return self.issuer.complete(begun["login"], begun["state"], code)


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Any:
    if request.param == "memory":
        return MemoryStore()
    return PostgresStore(request.getfixturevalue("pool"), request.getfixturevalue("database"))


@pytest.fixture
def audit(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The audit rows this test writes."""
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(audit_events, "_audit_buffer", rows)
    return rows


@pytest.fixture
def institution(tmp_path, monkeypatch, store, audit) -> Callable[..., Institution]:
    """Build one; keyword arguments change the configuration file."""
    clock = Clock()
    fake = FakeProvider(clock)
    monkeypatch.setattr(auth, "_jwks_cache", None)
    monkeypatch.setattr(auth, "_jwks_fetched_at", float("-inf"))
    monkeypatch.setattr(auth, "_jwks_fetch_failed", False)
    monkeypatch.setattr(auth, "_fetch_jwks", lambda _url: {"keys": fake.keys})
    store.put(
        *(account(site, "alice", subject="subject-alice") for site in SITES),
        account("site-a", "bob", role="admin"),
    )

    def build(**changes: Any) -> Institution:
        config = read_config(tmp_path, settings(tmp_path, **changes))
        assert config.provider is not None
        provider = Provider(config.provider, fake.client())
        return Institution(Issuer(config, store, provider, clock), store, fake, clock)

    return build
