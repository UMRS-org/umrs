"""BlockingThreadedConnectionPool: getconn() waits for a free connection.

``psycopg2.connect`` is replaced by a fake, hence no PostgreSQL is involved.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import psycopg2
import pytest
from psycopg2 import extensions
from psycopg2 import pool as pg_pool
from umrs.shared.pg import BlockingThreadedConnectionPool


def _fake_connect(*_args, **_kwargs):
    info = SimpleNamespace(transaction_status=extensions.TRANSACTION_STATUS_IDLE)
    conn = SimpleNamespace(closed=False, info=info)
    conn.close = lambda: setattr(conn, "closed", True)
    return conn


@pytest.fixture
def make_pool(monkeypatch):
    monkeypatch.setattr(psycopg2, "connect", _fake_connect)

    def _make(maxconn=1, acquire_timeout=5.0):
        return BlockingThreadedConnectionPool(
            maxconn, maxconn, acquire_timeout=acquire_timeout, application_name="test"
        )

    return _make


def test_getconn_waits_for_a_returned_connection(make_pool):
    pool = make_pool(maxconn=1)
    first = pool.getconn()
    got = []
    waiter = threading.Thread(target=lambda: got.append(pool.getconn()))
    waiter.start()
    waiter.join(timeout=0.2)
    assert waiter.is_alive()  # the plain pool raised "connection pool exhausted"
    assert got == []
    pool.putconn(first)
    waiter.join(timeout=5)
    assert got == [first]


def test_getconn_raises_pool_error_at_the_timeout(make_pool, caplog):
    pool = make_pool(maxconn=1, acquire_timeout=0.05)
    pool.getconn()
    with pytest.raises(pg_pool.PoolError, match="no free connection"):
        pool.getconn()
    assert "PG POOL STARVED" in caplog.text


def test_warning_before_the_timeout(make_pool, monkeypatch, caplog):
    monkeypatch.setattr(BlockingThreadedConnectionPool, "_WARN_AFTER_S", 0.02)
    pool = make_pool(maxconn=1, acquire_timeout=0.06)
    pool.getconn()
    with pytest.raises(pg_pool.PoolError):
        pool.getconn()
    assert "PG pool saturated" in caplog.text


def test_token_is_given_back_when_getconn_fails(make_pool):
    pool = make_pool(maxconn=2, acquire_timeout=0.05)
    conn = pool.getconn()
    pool.putconn(conn)
    pool.closeall()
    for _ in range(3):  # more failures than tokens: none of them is lost
        with pytest.raises(pg_pool.PoolError, match="closed"):
            pool.getconn()


def test_every_connection_can_be_taken_again_after_putconn(make_pool):
    pool = make_pool(maxconn=2, acquire_timeout=0.05)
    for _ in range(3):
        conns = [pool.getconn(), pool.getconn()]
        for conn in conns:
            pool.putconn(conn)
