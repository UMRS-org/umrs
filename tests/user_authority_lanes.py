"""The ``users`` table two ways for the account-authority tests (U-2): an
in-memory fake that understands the user store's statements, and a scratch
schema of the real test database (``UMRS_TEST_DB_URL``; 0110 + 0113)."""

from __future__ import annotations

import os
from pathlib import Path

from umrs.admin.user_store import _UPSERT_SQL, UserRecord, _pg_row

_MIGRATIONS = Path(__file__).resolve().parents[1] / "src" / "umrs" / "migrations"
_SCHEMA = f"u2_authority_{os.getpid()}"


class DatabaseDown(Exception):
    """What a pool that cannot connect raises."""


class _FakeCursor:
    def __init__(self, table: dict):
        self._table = table
        self._result: list = []
        self.rowcount = 0

    def execute(self, sql, params=None):
        params = tuple(params or ())
        text = " ".join(sql.split())
        if text.startswith("INSERT INTO users"):
            self._upsert(params)
        elif text.startswith("DELETE FROM users"):
            self.rowcount = int(self._table.pop(params, None) is not None)
        elif "AND username = %s" in text:
            row = self._table.get(params)
            self._result = [row[1:]] if row else []
        else:
            self._result = self._venue_rows(params[0])

    def _upsert(self, params):
        old = self._table.get(params[:2])
        row = list(params)
        if old is not None:
            row[14] = old[14]  # ON CONFLICT keeps created_at
        self._table[params[:2]] = tuple(row)

    def _venue_rows(self, venue):
        keys = sorted(k for k in self._table if k[0] == venue)
        return [self._table[k][1:] for k in keys]

    def fetchone(self):
        return self._result[0] if self._result else None

    def fetchall(self):
        return list(self._result)


class _FakeConn:
    def __init__(self, table):
        self._table = table

    def cursor(self):
        return _FakeCursor(self._table)

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


class FakePool:
    """``users`` keyed by (venue, username); ``down`` refuses connections."""

    def __init__(self):
        self.table: dict[tuple[str, str], tuple] = {}
        self.down = False
        self.leases = 0

    def getconn(self):
        self.leases += 1
        if self.down:
            raise DatabaseDown("connection refused")
        return _FakeConn(self.table)

    def putconn(self, conn):
        pass


class RealPool:
    """A fresh connection per lease into the scratch schema."""

    def __init__(self, url: str):
        self._url = url
        self.down = False
        self.leases = 0

    def getconn(self):
        import psycopg2

        self.leases += 1
        if self.down:  # a port nothing listens on: a real connection failure
            return psycopg2.connect("postgresql://x:x@127.0.0.1:1/x", connect_timeout=2)
        return psycopg2.connect(self._url, options=f"-c search_path={_SCHEMA}")

    def putconn(self, conn):
        conn.close()


def _admin(url: str, statement) -> None:
    import psycopg2

    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cur:
            cur.execute(statement)
        conn.commit()
    finally:
        conn.close()


def _schema_sql(verb: str):
    from psycopg2 import sql

    return sql.SQL(verb).format(sql.Identifier(_SCHEMA))


def open_real_pool(url: str) -> RealPool:
    _admin(url, _schema_sql("DROP SCHEMA IF EXISTS {} CASCADE"))
    _admin(url, _schema_sql("CREATE SCHEMA {}"))
    pool = RealPool(url)
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute((_MIGRATIONS / "0110_users.sql").read_text())
            cur.execute((_MIGRATIONS / "0113_users_venue_scoping.sql").read_text())
        conn.commit()
    finally:
        conn.close()
    return pool


def close_real_pool(url: str) -> None:
    _admin(url, _schema_sql("DROP SCHEMA IF EXISTS {} CASCADE"))


def put_row(pool, venue: str, username: str, **fields) -> UserRecord:
    """Write one ``users`` row straight into the table, no file."""
    record = UserRecord(username=username, **fields)
    conn = pool.getconn()
    try:
        cur = conn.cursor()
        cur.execute(_UPSERT_SQL, _pg_row(record, venue))
        conn.commit()
    finally:
        pool.putconn(conn)
    return record
