"""ADR-141 slice 2: migration 0187, the private progress of a check-up round.

Pins the column to the store that relies on it
(``umrs.server.site_capability_store``): its name is ``ROUND_COLUMN``, it may
be NULL (a venue that has had no round), and the columns of migration 0186
that the store names in ``COLUMNS`` stay as they are. The integration test
(``--db-url`` / ``UMRS_TEST_DB_URL``) applies both files in a rolled-back
transaction and runs the store's round statements against the table.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest
from umrs import migrations
from umrs.server import site_capability_store as scs
from umrs.server.site_capability_store import COLUMNS, ROUND_COLUMN

MIGRATION = migrations.MIGRATIONS_DIR / "0187_site_checkup_round.sql"
TABLE = migrations.MIGRATIONS_DIR / "0186_site_capabilities.sql"
_RECORD = '{"digest": "sha256:aa", "measured_at": "2026-12-29T00:00:00Z"}'
_NOW = 1_000_000.0


def _code() -> str:
    lines = MIGRATION.read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("--")).strip()


def test_0187_is_the_only_migration_with_its_number_and_follows_0186() -> None:
    versions = [version for version, _ in migrations.get_migration_files()]
    assert versions.count("0187") == 1
    assert dict(migrations.get_migration_files())["0187"] == MIGRATION
    assert versions.index("0187") == versions.index("0186") + 1


def test_0187_adds_the_one_column_the_store_names() -> None:
    assert ROUND_COLUMN == "checkup"
    assert _code() == (
        f"ALTER TABLE site_capabilities ADD COLUMN IF NOT EXISTS {ROUND_COLUMN} JSONB;"
    )


def test_0187_leaves_the_columns_of_0186() -> None:
    assert COLUMNS == ("venue", "record", "digest", "measured_at", "updated_at")
    assert ROUND_COLUMN not in COLUMNS


def test_0187_runs_inside_the_runners_transaction_and_allows_null() -> None:
    code = _code().upper()
    assert ("CONCURRENTLY" in code, "NOT NULL" in code, "DEFAULT" in code) == (False, False, False)


def test_only_the_round_statements_name_the_column() -> None:
    named = [ROUND_COLUMN in sql for sql in (scs._START_SQL, scs._PROGRESS_SQL, scs._LOCK_SQL)]
    assert named + [ROUND_COLUMN in scs._AMEND_SQL] == [True] * 4
    assert ROUND_COLUMN not in scs._GET_SQL + scs._PUT_SQL


# ── integration: a real Postgres (skipped without a database URL) ────────────


@pytest.fixture()
def pg_conn(request: pytest.FixtureRequest) -> Any:
    psycopg2 = pytest.importorskip("psycopg2")
    url = request.config.getoption("--db-url") or os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("no database URL (--db-url / UMRS_TEST_DB_URL)")
    conn = psycopg2.connect(url)
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def _start(cur: Any, round_id: str, state: str, started_at: float, now: float) -> list[Any]:
    progress = json.dumps({"round": round_id, "state": state, "started_at": started_at})
    bounds = (now - scs.ROUND_EXPIRY_SEC, now - scs.MIN_ROUND_INTERVAL_SEC)
    cur.execute(
        scs._START_SQL, ("v-187", _RECORD, "sha256:aa", "2026-12-29T00:00:00Z", progress, *bounds)
    )
    return cur.fetchall()


@pytest.mark.integration
def test_0187_twice_keeps_a_put_row_and_the_start_statement_follows_the_rule(pg_conn: Any) -> None:
    with pg_conn.cursor() as cur:
        cur.execute(TABLE.read_text())
        cur.execute(MIGRATION.read_text())
        cur.execute(MIGRATION.read_text())
        cur.execute(scs._PUT_SQL, ("v-187", _RECORD, "sha256:aa", "2026-12-29T00:00:00Z"))
        cur.execute(scs._PROGRESS_SQL, ("v-187",))
        assert cur.fetchall() == [(None,)]
        started = [
            bool(_start(cur, "aaaaaaaaaaaa", "running", _NOW, _NOW)),
            bool(_start(cur, "bbbbbbbbbbbb", "running", _NOW + 2399, _NOW + 2399)),
            bool(_start(cur, "cccccccccccc", "done", _NOW + 2400, _NOW + 2400)),
            bool(_start(cur, "dddddddddddd", "running", _NOW + 2999, _NOW + 2999)),
            bool(_start(cur, "eeeeeeeeeeee", "running", _NOW + 3000, _NOW + 3000)),
        ]
        assert started == [True, False, True, False, True]
        cur.execute(scs._LOCK_SQL, ("v-187",))
        assert cur.fetchall()[0][1]["round"] == "eeeeeeeeeeee"
