"""R4 trust-store commits, reads, reconnects and archive/startup wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_sync_store_connection_loss import _Conn, _Pool
from umrs_r4.trust.store import SessionArchivedError, TrustAllowlistStore


def test_archive_cascade_is_one_committed_transaction_on_one_connection(monkeypatch):
    import umrs_r4.trust.access as trust_access
    from umrs.research_sessions.store import SessionStore
    from umrs_r4.trust.archive_participant import revoke_trust_on_archive

    conn = _Conn()
    pool = _Pool(conn)
    monkeypatch.setattr(trust_access, "_trust_store", TrustAllowlistStore(pool))
    SessionStore(pool).archive_with_cascade("rs-1", participants=[revoke_trust_on_archive])
    archive = [s for s in conn.durable if "research_sessions SET status" in s]
    revoke = [s for s in conn.durable if "DELETE FROM companion_trust_allowlist" in s]
    assert archive and revoke
    assert pool.borrowed == len(pool.returned)


@pytest.mark.parametrize(
    ("call", "statement"),
    [
        (lambda t: t.grant("alice", "shell_exec"), "INSERT INTO companion_trust"),
        (lambda t: t.revoke("alice", "shell_exec"), "DELETE FROM companion_trust"),
        (lambda t: t.revoke_scope("project:p1"), "DELETE FROM companion_trust"),
        (lambda t: t.archive_session("s-1"), "INSERT INTO companion_session_archives"),
    ],
    ids=["grant", "revoke", "revoke_scope", "archive_session"],
)
def test_a_trust_write_commits_on_postgres(call, statement):
    conn = _Conn()
    call(TrustAllowlistStore(_Pool(conn)))
    assert any(stmt.startswith(statement) for stmt in conn.durable)
    assert not conn.in_transaction


@pytest.mark.parametrize(
    "read",
    [
        lambda t: t.check("alice", "shell_exec"),
        lambda t: t.check("alice", "shell_exec", scope="session:s-1"),
        lambda t: t.list("alice"),
    ],
    ids=["check", "check_session_scope", "list"],
)
def test_a_trust_read_leaves_no_open_transaction(read):
    conn = _Conn()
    assert read(TrustAllowlistStore(conn))
    assert conn.executed and not conn.in_transaction


def test_a_refused_grant_ends_its_transaction():
    conn = _Conn(tombstoned=True)
    with pytest.raises(SessionArchivedError):
        TrustAllowlistStore(conn).grant("alice", "shell_exec", scope="session:s-1")
    assert conn.rollbacks == 1 and not conn.in_transaction and not conn.durable


def test_trust_store_recovers_from_a_killed_connection():
    dead, fresh = _Conn(die_on_execute=True), _Conn()
    pool = _Pool(dead, fresh)
    store = TrustAllowlistStore(pool)
    store.grant("alice", "shell_exec")
    assert (dead, True) in pool.returned
    assert any(s.startswith("INSERT INTO companion_trust") for s in fresh.durable)


def test_sidecar_trust_store_and_inbox_borrow_per_call(monkeypatch):
    import umrs.companion_trust as trust_pkg
    import umrs.knowledge.tool_approvals as tool_approvals
    import umrs_r4
    import umrs_r4.trust.access as trust_access
    from umrs.server.http_sidecar import _init_companion_trust_store

    app = SimpleNamespace(state=SimpleNamespace())
    monkeypatch.setattr(trust_pkg, "ensure_schema", lambda _conn: True)
    monkeypatch.setattr(trust_access, "_trust_store", None)
    monkeypatch.setattr(tool_approvals, "_STORE", None)
    pool = _Pool(_Conn())
    _init_companion_trust_store(app, pool)
    umrs_r4.init_trust_store(pool)
    assert trust_access._trust_store._pool is pool
    assert tool_approvals._STORE._pool is pool
    assert pool.borrowed == len(pool.returned)
