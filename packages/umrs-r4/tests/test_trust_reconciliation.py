"""Transactional trust startup and research-session archive reconciliation."""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.extensions import (
    ExtensionContext,
    load_extensions,
    loader,
    reset_extension_context,
)
from umrs.extensions.seams import run_extension_startups
from umrs.research_sessions import ResearchSession
from umrs.research_sessions.store import SessionStore

import umrs_r4
from umrs_r4.api.trust_routes import router
from umrs_r4.trust.access import get_trust_store, set_trust_store
from umrs_r4.trust.store import SessionArchivedError, TrustAllowlistStore


class _SqlitePool:
    def __init__(self, conn):
        self.conn = conn
        self.borrowed = []
        self.returned = []

    def getconn(self):
        self.borrowed.append(self.conn)
        return self.conn

    def putconn(self, conn):
        self.returned.append(conn)


class _CommitFailConnection(sqlite3.Connection):
    fail_commit = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rollbacks = 0

    def commit(self):
        if self.fail_commit:
            raise sqlite3.OperationalError("injected startup commit failure")
        super().commit()

    def rollback(self):
        self.rollbacks += 1
        super().rollback()


@pytest.fixture(autouse=True)
def _clean_process_state():
    set_trust_store(None)
    reset_extension_context()
    yield
    set_trust_store(None)
    reset_extension_context()


def _database(*, commit_can_fail: bool = False):
    factory = _CommitFailConnection if commit_can_fail else sqlite3.Connection
    conn = sqlite3.connect(":memory:", factory=factory, check_same_thread=False)
    trust = TrustAllowlistStore(conn=conn)
    sessions = SessionStore(conn=conn)
    return conn, trust, sessions


def _install_r4_entry_point(monkeypatch):
    point = SimpleNamespace(load=lambda: umrs_r4.register)
    monkeypatch.setattr(loader, "_installed", lambda: {"r4": point})


def _existing_tombstone_with_live_grant(conn, trust, session_id="rs-tombstoned"):
    trust.grant("alice", "shell_exec", scope=f"session:{session_id}")
    conn.execute(
        "INSERT INTO companion_session_archives (session_id, archived_by) VALUES (?, ?)",
        (session_id, "core-only"),
    )
    conn.commit()


def _assert_typed_unavailable():
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).get(
        "/umrs/companion/trust/check",
        params={"tool_name": "shell_exec", "scope": "session:rs-tombstoned"},
    )
    assert (response.status_code, response.headers["x-platform-error-code"]) == (
        503,
        "companion.unavailable",
    )


def _seed_recovery_sessions(sessions, trust):
    for session_id in ("rs-offline-a", "rs-offline-b", "rs-active"):
        sessions.create(ResearchSession(session_id=session_id, project_id="p-1"))
    for session_id in ("rs-offline-a", "rs-offline-b", "rs-active"):
        trust.grant("alice", "shell_exec", scope=f"session:{session_id}")


def _plain_rows(rows):
    return [tuple(row) for row in rows]


def test_grant_disable_core_archive_enable_reconciles_every_archive_once(monkeypatch):
    _install_r4_entry_point(monkeypatch)
    conn, trust, sessions = _database()
    pool = _SqlitePool(conn)
    _seed_recovery_sessions(sessions, trust)
    trust.grant("alice", "keep", scope="system")
    _existing_tombstone_with_live_grant(conn, trust)
    set_trust_store(trust)
    reset_extension_context(load_extensions(("r4",)))

    # A disabled extension has no participant. Core archives complete and leave
    # the old grant rows behind for the next enabled startup to reconcile.
    reset_extension_context(load_extensions(()))
    first = sessions.archive_with_cascade("rs-offline-a")
    second = sessions.archive_with_cascade("rs-offline-b")
    stranded = conn.execute(
        "SELECT COUNT(*) FROM companion_trust_allowlist "
        "WHERE scope IN ('session:rs-offline-a', 'session:rs-offline-b')"
    ).fetchone()[0]
    assert (first.status, second.status, stranded) == ("archived", "archived", 2)

    reset_extension_context(load_extensions(("r4",)))
    umrs_r4.init_trust_store(pool)
    published = get_trust_store()
    assert published is not None
    archived_checks = [
        published.check("alice", "shell_exec", scope="session:rs-offline-a"),
        published.check("alice", "shell_exec", scope="session:rs-offline-b"),
        published.check("alice", "shell_exec", scope="session:rs-tombstoned"),
    ]
    assert (
        published.check("alice", "shell_exec", scope="session:rs-active") is not None,
        published.check("alice", "keep") is not None,
        archived_checks,
    ) == (True, True, [None, None, None])
    tombstones = conn.execute(
        "SELECT session_id, archived_by FROM companion_session_archives ORDER BY session_id"
    ).fetchall()
    audits = conn.execute(
        "SELECT session_id FROM companion_trust_revoke_log ORDER BY session_id"
    ).fetchall()
    assert (_plain_rows(tombstones), _plain_rows(audits)) == (
        [
            ("rs-offline-a", "r4.startup"),
            ("rs-offline-b", "r4.startup"),
            ("rs-tombstoned", "core-only"),
        ],
        [("rs-offline-a",), ("rs-offline-b",), ("rs-tombstoned",)],
    )

    # A restart and a late grant cannot duplicate history or revive the scope.
    umrs_r4.init_trust_store(pool)
    audit_count = conn.execute("SELECT COUNT(*) FROM companion_trust_revoke_log").fetchone()[0]
    assert (audit_count, pool.returned) == (3, [conn, conn])
    with pytest.raises(SessionArchivedError, match="session archived"):
        get_trust_store().grant("alice", "late", scope="session:rs-offline-a")
    conn.close()


def test_pool_store_is_published_only_after_commit(monkeypatch):
    pool = MagicMock()
    conn = MagicMock()
    pool.getconn.return_value = conn
    ensured = []
    published_at_commit = []
    set_trust_store(object())
    conn.commit.side_effect = lambda: published_at_commit.append(get_trust_store())
    monkeypatch.setattr("umrs.companion_trust.schema.ensure_schema", ensured.append)

    umrs_r4.init_trust_store(pool)

    assert ensured == [conn]
    assert published_at_commit == [None]
    conn.commit.assert_called_once_with()
    pool.putconn.assert_called_once_with(conn)
    assert get_trust_store()._pool is pool


def test_ordinary_startup_error_is_typed_and_cleans_up_every_retry(monkeypatch):
    pool = MagicMock()
    conn = MagicMock()
    pool.getconn.return_value = conn
    failure = TypeError("injected ordinary startup failure")
    monkeypatch.setattr(umrs_r4, "_prepare_startup_store", MagicMock(side_effect=failure))

    for attempts in (1, 2):
        with pytest.raises(umrs_r4.TrustStartupError) as caught:
            umrs_r4.init_trust_store(pool)

        assert caught.value.__cause__ is failure
        assert get_trust_store() is None
        assert (
            pool.getconn.call_count,
            conn.rollback.call_count,
            pool.putconn.call_count,
        ) == (attempts, attempts, attempts)
    conn.commit.assert_not_called()


def test_pool_return_failure_is_typed_after_commit(monkeypatch):
    pool = MagicMock()
    conn = MagicMock()
    pool.getconn.return_value = conn
    failure = TypeError("injected ordinary pool return failure")
    pool.putconn.side_effect = failure
    monkeypatch.setattr(umrs_r4, "_prepare_startup_store", lambda _pool, _conn: object())
    monkeypatch.setattr(
        "umrs_r4.trust.archive_participant.reconcile_archives_on_startup",
        lambda _trust, _conn: None,
    )

    with pytest.raises(umrs_r4.TrustStartupError) as caught:
        umrs_r4.init_trust_store(pool)

    assert caught.value.__cause__ is failure
    assert get_trust_store() is None
    conn.commit.assert_called_once_with()
    conn.rollback.assert_not_called()
    pool.putconn.assert_called_once_with(conn)


@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, SystemExit, asyncio.CancelledError])
def test_process_exit_errors_survive_cleanup_without_typed_normalization(monkeypatch, failure_type):
    pool = MagicMock()
    conn = MagicMock()
    pool.getconn.return_value = conn
    pool.putconn.side_effect = TypeError("injected pool return failure")
    failure = failure_type("injected process exit")
    monkeypatch.setattr(umrs_r4, "_prepare_startup_store", MagicMock(side_effect=failure))

    with pytest.raises(failure_type) as caught:
        umrs_r4.init_trust_store(pool)

    assert caught.value is failure
    assert get_trust_store() is None
    conn.rollback.assert_called_once_with()
    pool.putconn.assert_called_once_with(conn)


def _prepare_replay_failure(conn, sessions, failure):
    if failure not in {"read", "replay"}:
        return
    sessions.create(ResearchSession(session_id="rs-core", project_id="p-1"))
    conn.execute("UPDATE research_sessions SET status = 'archived' WHERE session_id = 'rs-core'")
    conn.commit()


def _inject_startup_failure(monkeypatch, conn, failure):
    from umrs_r4.trust import archive_participant

    if failure == "read":
        monkeypatch.setattr(
            archive_participant,
            "_archived_research_session_ids",
            MagicMock(side_effect=sqlite3.OperationalError("injected archived read failure")),
        )
    elif failure == "replay":
        original = TrustAllowlistStore.archive_session_conn

        def fail_replay(self, *args, **kwargs):
            original(self, *args, **kwargs)
            raise sqlite3.OperationalError("injected archive replay failure")

        monkeypatch.setattr(TrustAllowlistStore, "archive_session_conn", fail_replay)
    elif failure == "revoke":
        original = TrustAllowlistStore._revoke_scope_on

        def fail_revoke(self, *args, **kwargs):
            original(self, *args, **kwargs)
            raise sqlite3.OperationalError("injected stale-grant revoke failure")

        monkeypatch.setattr(TrustAllowlistStore, "_revoke_scope_on", fail_revoke)
    else:
        conn.fail_commit = True


def _assert_failed_reconcile(caught, conn, pool, rollbacks_before, failure):
    assert (caught.value.code, get_trust_store()) == (
        "companion_trust_startup_failed",
        None,
    )
    assert pool.returned == [conn]
    assert conn.rollbacks > rollbacks_before
    live_grants = conn.execute(
        "SELECT COUNT(*) FROM companion_trust_allowlist WHERE scope = 'session:rs-tombstoned'"
    ).fetchone()[0]
    assert live_grants == 1
    assert conn.execute("SELECT COUNT(*) FROM companion_trust_revoke_log").fetchone()[0] == 0
    if failure == "replay":
        replay_tombstones = conn.execute(
            "SELECT COUNT(*) FROM companion_session_archives WHERE session_id = 'rs-core'"
        ).fetchone()[0]
        assert replay_tombstones == 0
    _assert_typed_unavailable()


@pytest.mark.parametrize("failure", ["read", "replay", "revoke", "commit"])
def test_failed_reconcile_rolls_back_returns_connection_and_stays_unavailable(monkeypatch, failure):
    conn, trust, sessions = _database(commit_can_fail=True)
    pool = _SqlitePool(conn)
    _existing_tombstone_with_live_grant(conn, trust)
    _prepare_replay_failure(conn, sessions, failure)
    set_trust_store(trust)
    rollbacks_before = conn.rollbacks
    _inject_startup_failure(monkeypatch, conn, failure)

    with pytest.raises(umrs_r4.TrustStartupError) as caught:
        umrs_r4.init_trust_store(pool)

    _assert_failed_reconcile(caught, conn, pool, rollbacks_before, failure)
    conn.fail_commit = False
    conn.close()


def test_durable_and_http_startups_retry_failure_then_memoize_success():
    from umrs.server import http_sidecar

    conn, trust, _sessions = _database(commit_can_fail=True)
    pool = _SqlitePool(conn)
    _existing_tombstone_with_live_grant(conn, trust)
    set_trust_store(trust)
    ctx = ExtensionContext().bind("r4")
    ctx.add_startup(umrs_r4.init_trust_store)
    reset_extension_context(ctx)
    conn.fail_commit = True

    # The direct durable runtime and the HTTP sidecar share this startup seam.
    # Failure is returned by extension, leaves trust unavailable and is retried.
    direct_failure = run_extension_startups(ctx, pool)
    assert ("r4" in direct_failure, get_trust_store()) == (True, None)
    _assert_typed_unavailable()
    http_failure = http_sidecar._init_extension_startups(pool)
    assert ("r4" in http_failure, get_trust_store()) == (True, None)

    conn.fail_commit = False
    http_retry = http_sidecar._init_extension_startups(pool)
    assert (http_retry, get_trust_store() is not None) == ({}, True)
    assert trust.check("alice", "shell_exec", scope="session:rs-tombstoned") is None
    borrows_after_success = len(pool.borrowed)
    memoized = run_extension_startups(ctx, pool)
    assert (memoized, len(pool.borrowed), len(pool.returned)) == (
        {},
        borrows_after_success,
        3,
    )
    conn.close()
