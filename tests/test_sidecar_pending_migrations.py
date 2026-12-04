"""The sidecar boot names pending migrations; ``UMRS_REQUIRE_MIGRATED=1`` refuses.

Before 2026-12-04 nothing on the startup path read ``schema_migrations``: a
server booted on a database behind its code without a word, and the first
sign was an ``UndefinedTable`` on a later request (stand-alone installs never
ran ``python -m umrs.migrations`` at all). The HTTP sidecar now reads the
ledger on its pool before any store's boot DDL and logs one ERROR naming the
count, the first pending version and the command; with
``UMRS_REQUIRE_MIGRATED=1`` the boot stops (exit code 78, which also works
when the server is a container's PID 1).

The read is DDL-free (2026-12-04 review): ``get_pending_migrations`` runs
``CREATE TABLE IF NOT EXISTS schema_migrations`` and treats any error as an
empty ledger, so a server role without CREATE on the schema saw every
migration as pending on a fully migrated database.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import pytest
from umrs import migrations
from umrs.server import http_sidecar, migration_guard

_STORE_INITS = (
    "_init_job_store",
    "_init_catalog_meta_store",
    "_init_usage_pool",
    "_init_extension_startups",
    "_init_skill_store",
    "_init_model_store",
    "_init_mcp_store",
    "_init_audit_store",
    "_init_governance_store",
    "_init_research_sessions_store",
    "_init_companion_trust_store",
)
_PENDING = [
    ("0153", Path("0153_example.sql")),
    ("0154", Path("0154_example.sql")),
]


@pytest.fixture
def booted(monkeypatch):
    """A sidecar whose pool is a sentinel and whose store inits are no-ops.

    Returns the list the ledger read hands back (edit it in the test) and
    records which pool the check was given.
    """
    state = {"pending": [], "pools": []}
    pool = object()
    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: pool)
    for name in _STORE_INITS:
        monkeypatch.setattr(http_sidecar, name, lambda *_a: None)

    def _pending(db_pool):
        state["pools"].append(db_pool)
        return list(state["pending"])

    monkeypatch.setattr(migration_guard, "_read_pending", _pending)
    monkeypatch.delenv("UMRS_REQUIRE_MIGRATED", raising=False)
    state["pool"] = pool
    return state


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


def test_pending_migrations_log_one_error_naming_count_first_and_command(booted, caplog):
    booted["pending"] = _PENDING
    with caplog.at_level(logging.ERROR):
        http_sidecar._create_app()
    assert booted["pools"] == [booted["pool"]]
    errors = [m for m in _errors(caplog) if "pending migration" in m]
    assert len(errors) == 1
    for part in (
        "2 pending migration(s)",
        "first pending version 0153 (0153_example.sql)",
        "umrs-server admin migrate",
        "python -m umrs.migrations",
    ):
        assert part in errors[0]


def test_a_current_database_boots_without_the_error(booted, caplog):
    with caplog.at_level(logging.ERROR):
        http_sidecar._create_app()
    assert booted["pools"] == [booted["pool"]]
    assert not [m for m in _errors(caplog) if "migration" in m]


def test_require_migrated_refuses_the_boot(booted, monkeypatch):
    from umrs.server.migration_guard import PendingMigrationsError

    booted["pending"] = _PENDING
    monkeypatch.setenv("UMRS_REQUIRE_MIGRATED", "1")
    with pytest.raises(PendingMigrationsError, match="2 pending migration"):
        http_sidecar._create_app()


def test_require_migrated_boots_a_current_database(booted, monkeypatch):
    monkeypatch.setenv("UMRS_REQUIRE_MIGRATED", "1")
    assert http_sidecar._create_app() is not None


class _Exited(BaseException):
    """Stands in for ``os._exit`` so the test process survives."""


def _record_exits(monkeypatch) -> list[int]:
    exits: list[int] = []

    def _exit(code: int) -> None:
        exits.append(code)
        raise _Exited

    monkeypatch.setattr(http_sidecar.os, "_exit", _exit)
    return exits


def test_refusal_on_the_sidecar_thread_exits_the_process(booted, monkeypatch):
    """The sidecar runs on a daemon thread, and a SIGTERM to itself is
    ignored when the server is a container's PID 1: the refusal exits."""
    booted["pending"] = _PENDING
    monkeypatch.setenv("UMRS_REQUIRE_MIGRATED", "1")
    exits = _record_exits(monkeypatch)
    with pytest.raises(_Exited):
        http_sidecar._create_app_or_refuse()
    assert exits == [http_sidecar.REFUSE_TO_START_EXIT_CODE] == [78]


def test_warn_only_on_the_sidecar_thread_keeps_the_process(booted, monkeypatch):
    booted["pending"] = _PENDING
    exits = _record_exits(monkeypatch)
    assert http_sidecar._create_app_or_refuse() is not None
    assert exits == []


def test_unreadable_ledger_warns_by_default_and_refuses_when_required(monkeypatch, caplog):
    from umrs.server.migration_guard import (
        PendingMigrationsError,
        check_pending_migrations,
    )

    def _boom(_pool):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(migration_guard, "_read_pending", _boom)
    monkeypatch.delenv("UMRS_REQUIRE_MIGRATED", raising=False)
    with caplog.at_level(logging.ERROR):
        assert check_pending_migrations(object()) == 0
    assert any("migration ledger" in m for m in _errors(caplog))
    monkeypatch.setenv("UMRS_REQUIRE_MIGRATED", "1")
    with pytest.raises(PendingMigrationsError):
        check_pending_migrations(object())


class _Cursor:
    """Records statements; ``schema_migrations`` exists with one version."""

    def __init__(self, log: list[str], fail_on: str | None) -> None:
        self.log, self.fail_on, self.rows = log, fail_on, []

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, statement: str, *_args) -> None:
        self.log.append(statement)
        if self.fail_on and self.fail_on in statement:
            raise RuntimeError("permission denied")
        self.rows = [("schema_migrations",)] if "to_regclass" in statement else [("0001",)]

    def fetchone(self):
        return self.rows[0]

    def fetchall(self):
        return self.rows


class _Conn:
    def __init__(self, fail_on: str | None = None) -> None:
        self.log: list[str] = []
        self.fail_on = fail_on
        self.rollbacks = 0

    def cursor(self) -> _Cursor:
        return _Cursor(self.log, self.fail_on)

    def rollback(self) -> None:
        self.rollbacks += 1

    def commit(self) -> None:  # pragma: no cover - must not be needed
        raise AssertionError("the ledger read must not commit anything")


def test_the_ledger_read_issues_no_ddl(monkeypatch):
    monkeypatch.setattr(
        migrations, "get_migration_files", lambda: [("0001", Path("0001_a.sql")), *_PENDING]
    )
    conn = _Conn(fail_on="CREATE")
    assert migration_guard.check_pending_migrations(conn) == 2
    assert not [s for s in conn.log if "CREATE" in s.upper()]
    assert conn.rollbacks == 1


def test_a_failed_ledger_read_is_unknown_not_everything_pending(monkeypatch, caplog):
    conn = _Conn(fail_on="SELECT version")
    monkeypatch.delenv("UMRS_REQUIRE_MIGRATED", raising=False)
    with caplog.at_level(logging.ERROR):
        assert migration_guard.check_pending_migrations(conn) == 0
    errors = _errors(caplog)
    assert any("migration ledger" in m for m in errors)
    assert not any("pending migration(s)" in m for m in errors)
    monkeypatch.setenv("UMRS_REQUIRE_MIGRATED", "1")
    with pytest.raises(migration_guard.PendingMigrationsError, match="unknown"):
        migration_guard.check_pending_migrations(_Conn(fail_on="SELECT version"))


def test_against_postgres_a_role_without_create_reads_the_ledger(db_connection, monkeypatch):
    """A least-privilege server role (USAGE on the schema, SELECT on the
    ledger, no CREATE) sees a migrated database as current."""
    import psycopg2

    migrations.apply_migrations(db_connection)
    dsn = db_connection.get_dsn_parameters()
    role = f"umrs_guard_{uuid.uuid4().hex[:8]}"
    with db_connection.cursor() as cur:
        try:
            cur.execute(f"CREATE ROLE {role} LOGIN PASSWORD 'guard' NOINHERIT")
        except psycopg2.errors.InsufficientPrivilege:
            pytest.skip("the test database user cannot create roles")
        cur.execute(f"GRANT CONNECT ON DATABASE {dsn['dbname']} TO {role}")
        cur.execute(f"GRANT USAGE ON SCHEMA public TO {role}")
        cur.execute(f"GRANT SELECT ON schema_migrations TO {role}")
    db_connection.commit()
    try:
        restricted = psycopg2.connect(
            host=dsn["host"], port=dsn["port"], dbname=dsn["dbname"], user=role, password="guard"
        )
        try:
            _assert_no_create_and_current(restricted, monkeypatch)
        finally:
            restricted.close()
    finally:
        _drop_role(db_connection, role)


def _assert_no_create_and_current(conn, monkeypatch) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT has_schema_privilege(current_user, 'public', 'CREATE')")
        can_create = cur.fetchone()[0]
    conn.rollback()
    if can_create:  # PG < 15 grants CREATE on public to PUBLIC
        pytest.skip("public schema grants CREATE to every role on this server")
    monkeypatch.setenv("UMRS_REQUIRE_MIGRATED", "1")
    assert migration_guard.check_pending_migrations(conn) == 0


def _drop_role(conn, role: str) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(f"DROP OWNED BY {role}")
        cur.execute(f"DROP ROLE IF EXISTS {role}")
    conn.commit()


def test_against_postgres_a_migrated_database_has_nothing_pending(db_connection, monkeypatch):
    """Real ledger: a migrated database reads as current, and a migration
    file the database has not seen reads as one pending. Migrates first, so a
    local run against an unmigrated UMRS_TEST_DB_URL does not fail spuriously."""
    from umrs.server.migration_guard import check_pending_migrations

    migrations.apply_migrations(db_connection)
    monkeypatch.delenv("UMRS_REQUIRE_MIGRATED", raising=False)
    assert check_pending_migrations(db_connection) == 0
    files = migrations.get_migration_files()
    future = ("9999", Path("9999_not_applied_yet.sql"))
    monkeypatch.setattr(migrations, "get_migration_files", lambda: [*files, future])
    assert check_pending_migrations(db_connection) == 1
