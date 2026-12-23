"""``PgSourceStore`` and migration 0165: the data source record.

Hermetic: a recording connection instead of Postgres. What is pinned is the
custody rule in the statements themselves: no read names a sealed column,
delete erases them, and the API role is granted no SELECT on them.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest
import umrs.sources.records as records
from umrs.security.seal import SealedBlob
from umrs.sources.records import (
    PgSourceStore,
    SourceNameTaken,
    SourceRecord,
    SourceStoreUnavailable,
    visible_to,
)

pytest.importorskip("psycopg2")

MIGRATION = (
    Path(__file__).resolve().parents[1] / "src/umrs/migrations/0165_data_sources.sql"
)
SEALED_COLUMNS = ("dek_wrapped", "nonce", "ciphertext")
NOW = dt.datetime(2026, 12, 24, tzinfo=dt.timezone.utc)
BLOB = SealedBlob(ciphertext=b"\x01ct", nonce=b"\x02n", dek_wrapped=b"\x03dw", seal_key_id="v1:abc123")


class _UniqueViolation(Exception):
    pgcode = "23505"


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._conn.statements.append((" ".join(sql.split()), tuple(params)))
        if self._conn.fail is not None:
            raise self._conn.fail

    def fetchall(self) -> list[dict]:
        return list(self._conn.rows)


class _Conn:
    """A pool of one connection that records every statement."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple]] = []
        self.rows: list[dict] = []
        self.fail: Exception | None = None
        self.commits = self.rollbacks = self.returned = 0

    def getconn(self) -> _Conn:
        return self

    def putconn(self, _conn) -> None:
        self.returned += 1

    def cursor(self, **_kwargs) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


def _source(**over) -> SourceRecord:
    fields = {
        "id": "src-0123456789abcdef",
        "kind": "webdav",
        "scope": "user",
        "owner": "alice",
        "project_id": "",
        "name": "nc-lab",
        "base_url": "https://files.site-a.example/dav",
        "root_path": "/data",
        "host": "files.site-a.example:443",
        "lane": "server",
    }
    fields.update(over)
    return SourceRecord(**fields)


def _row(**over) -> dict:
    row = {
        **_source().__dict__,
        "tombstoned_at": None,
        "created_at": NOW,
        "updated_at": NOW,
    }
    row.update(over)
    return row


def _module_statements() -> dict[str, str]:
    return {
        name: " ".join(value.split())
        for name, value in vars(records).items()
        if name.endswith("_SQL") and isinstance(value, str)
    }


# -- the statements ------------------------------------------------------------------


def _sealed_named(sql: str) -> list[str]:
    return [column for column in SEALED_COLUMNS if column in sql]


def test_no_statement_reads_a_sealed_column() -> None:
    """Every statement but the insert and the erasing tombstone is free of
    the sealed column names; those two only write them."""
    statements = _module_statements()
    writers = {"_INSERT_SQL", "_TOMBSTONE_SQL"}
    assert writers | {"_LIST_SQL", "_GET_SQL"} <= set(statements)
    readers = " ".join(sql for name, sql in statements.items() if name not in writers)
    assert _sealed_named(readers) == []
    assert _sealed_named(records.METADATA_COLUMNS) == []
    assert _sealed_named(statements["_INSERT_SQL"]) == list(SEALED_COLUMNS)


def test_the_writing_statements_return_no_sealed_column() -> None:
    statements = _module_statements()
    returning = statements["_INSERT_SQL"].split("RETURNING", 1)[1]
    assert returning.strip() == "created_at, updated_at"
    assert statements["_TOMBSTONE_SQL"].split("RETURNING", 1)[1].strip() == "id"


def test_the_module_has_no_unseal_read() -> None:
    assert not [name for name in vars(PgSourceStore) if "unseal" in name or "sealed" in name]
    assert "SELECT *" not in " ".join(_module_statements().values())


def test_delete_erases_the_sealed_columns_in_the_same_statement() -> None:
    sql = _module_statements()["_TOMBSTONE_SQL"]
    for column in SEALED_COLUMNS:
        assert f"{column} = NULL" in sql
    assert "has_credential = false" in sql
    assert "tombstoned_at IS NULL" in sql


def test_reads_see_live_rows_only() -> None:
    statements = _module_statements()
    for name in ("_LIST_SQL", "_GET_SQL", "_COUNT_USER_SQL", "_COUNT_PROJECT_SQL"):
        assert "tombstoned_at IS NULL" in statements[name], name


# -- the store -------------------------------------------------------------------------


def test_a_store_needs_a_pool() -> None:
    with pytest.raises(SourceStoreUnavailable):
        PgSourceStore(None)


def test_insert_writes_the_envelope_once_and_returns_metadata() -> None:
    conn = _Conn()
    conn.rows = [{"created_at": NOW, "updated_at": NOW}]
    stored = PgSourceStore(conn).insert(_source(), BLOB)
    (_sql, params), = conn.statements
    assert params[-5:] == (True, "v1:abc123", b"\x03dw", b"\x02n", b"\x01ct")
    assert (stored.has_credential, stored.seal_key_id, stored.created_at) == (True, "v1:abc123", NOW)
    assert not any(isinstance(value, bytes) for value in stored.to_dict().values())
    assert (conn.commits, conn.returned) == (1, 1)


def test_insert_without_a_credential_writes_no_envelope() -> None:
    conn = _Conn()
    conn.rows = [{"created_at": NOW, "updated_at": NOW}]
    stored = PgSourceStore(conn).insert(_source(lane="client"), None)
    assert conn.statements[0][1][-5:] == (False, None, None, None, None)
    assert (stored.has_credential, stored.seal_key_id) == (False, None)


def test_a_taken_name_is_named_and_the_connection_goes_back() -> None:
    conn = _Conn()
    conn.fail = _UniqueViolation("duplicate key")
    with pytest.raises(SourceNameTaken):
        PgSourceStore(conn).insert(_source(), BLOB)
    assert (conn.rollbacks, conn.returned) == (1, 1)


def test_another_failure_passes_through_after_a_rollback() -> None:
    conn = _Conn()
    conn.fail = RuntimeError("connection lost")
    with pytest.raises(RuntimeError):
        PgSourceStore(conn).insert(_source(), None)
    assert (conn.rollbacks, conn.returned) == (1, 1)


def test_list_asks_for_the_callers_rows_and_filters_again() -> None:
    conn = _Conn()
    conn.rows = [
        _row(),
        _row(id="src-1111111111111111", owner="bob"),  # a row the query must not return
        _row(id="src-2222222222222222", scope="project", owner="bob", project_id="proj-a"),
        _row(id="src-3333333333333333", scope="project", owner="bob", project_id="proj-b"),
    ]
    listed = PgSourceStore(conn).list_visible("alice", "proj-a")
    assert [r.id for r in listed] == ["src-0123456789abcdef", "src-2222222222222222"]
    assert conn.statements[0][1] == ("alice", "proj-a")


def test_get_and_tombstone_and_count() -> None:
    conn = _Conn()
    store = PgSourceStore(conn)
    assert store.get("src-0123456789abcdef") is None
    assert store.tombstone("src-0123456789abcdef") is False
    conn.rows = [_row(has_credential=True, seal_key_id="v1:abc123")]
    got = store.get("src-0123456789abcdef")
    assert (got.has_credential, got.seal_key_id, got.principal) == (True, "v1:abc123", "user:alice")
    conn.rows = [{"id": "src-0123456789abcdef"}]
    assert store.tombstone("src-0123456789abcdef") is True
    conn.rows = [{"live": 3}]
    assert store.count_live("user", "alice", "") == 3
    assert store.count_live("project", "alice", "proj-a") == 3
    assert [params for _sql, params in conn.statements[-2:]] == [("alice",), ("proj-a",)]


@pytest.mark.parametrize(
    ("record", "user", "project", "seen"),
    [
        (_source(), "alice", "proj-a", True),
        (_source(), "bob", "proj-a", False),
        (_source(), "", "proj-a", False),
        (_source(scope="project", project_id="proj-a"), "bob", "proj-a", True),
        (_source(scope="project", project_id="proj-a"), "alice", "proj-b", False),
        (_source(scope="project", project_id="proj-a"), "alice", "", False),
    ],
)
def test_visible_to(record: SourceRecord, user: str, project: str, seen: bool) -> None:
    assert visible_to(record, user, project) is seen


# -- the migration ---------------------------------------------------------------------


def test_the_api_role_is_granted_no_read_of_a_sealed_column() -> None:
    sql = MIGRATION.read_text()
    (select_grant,) = re.findall(r"GRANT SELECT \(([^)]*)\) ON TABLE data_sources TO umrs_api", sql)
    granted = {column.strip() for column in select_grant.split(",")}
    assert not granted & set(SEALED_COLUMNS)
    assert granted == {column.strip() for column in records.METADATA_COLUMNS.split(",")}
    assert "GRANT SELECT ON" not in sql and "GRANT ALL" not in sql


def test_the_table_keeps_a_client_lane_row_unsealed() -> None:
    sql = " ".join(MIGRATION.read_text().split())
    assert "CHECK ( lane = 'server' OR NOT has_credential )" in sql
    assert "ON data_sources (owner, name) WHERE scope = 'user' AND tombstoned_at IS NULL" in sql
    assert "ON data_sources (project_id, name) WHERE scope = 'project' AND tombstoned_at IS NULL" in sql
