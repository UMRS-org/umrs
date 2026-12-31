"""ADR-141 slice 4: migration 0189, the usage ledger's lane of a native build.

Pins the CHECK to the ledger that writes the lane
(``umrs.hpc_accounts.usage_ledger.LANES``): every lane the code names is
allowed, the lanes of migration 0138 stay, and nothing else of the table
changes. The integration test (``--db-url`` / ``UMRS_TEST_DB_URL``) applies
0138 and 0189 in a rolled-back transaction and writes a row of the new lane.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pytest
from umrs import migrations
from umrs.hpc_accounts.usage_ledger import LANES

MIGRATION = migrations.MIGRATIONS_DIR / "0189_usage_ledger_native_build.sql"
TABLE = migrations.MIGRATIONS_DIR / "0138_hpc_usage_ledger.sql"
_LANE_CHECK = re.compile(r"CHECK \(lane IN \(([^)]*)\)\)")
_INSERT = (
    "INSERT INTO hpc_usage_ledger (venue, attempt_id, tag, person, access_mode, method,"
    " lane, state, source) VALUES ('v-189', %s, 't', 'p', 'user_account', 'gated_key',"
    " %s, 'pending', 'estimate')"
)


def _code(path: Any = MIGRATION) -> str:
    lines = path.read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("--")).strip()


def _lanes(path: Any) -> tuple[str, ...]:
    (listed,) = _LANE_CHECK.findall(_code(path))
    return tuple(word.strip().strip("'") for word in listed.split(","))


def test_0189_is_the_only_migration_with_its_number_and_follows_0188() -> None:
    versions = [version for version, _ in migrations.get_migration_files()]
    assert versions.count("0189") == 1
    assert dict(migrations.get_migration_files())["0189"] == MIGRATION
    assert versions.index("0189") == versions.index("0188") + 1


def test_0189_allows_exactly_the_lanes_the_ledger_names() -> None:
    assert _lanes(MIGRATION) == LANES
    assert LANES[-1] == "native_build"
    assert _lanes(TABLE) == LANES[:-1]


def test_0189_replaces_only_the_lane_check_and_only_once() -> None:
    code = _code()
    assert code.count("hpc_usage_ledger_lane_check") == 3
    assert "position('native_build' IN pg_get_constraintdef(oid))" in code
    named = re.findall(r"(?:ADD|DROP) CONSTRAINT (?:IF EXISTS )?(\w+)", code)
    assert named == ["hpc_usage_ledger_lane_check"] * 2
    upper = code.upper()
    assert ("CONCURRENTLY" in upper, "ADD COLUMN" in upper, "CREATE TABLE" in upper) == (False,) * 3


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


@pytest.mark.integration
def test_0189_twice_admits_the_new_lane_and_still_refuses_an_unknown_one(pg_conn: Any) -> None:
    psycopg2 = pytest.importorskip("psycopg2")
    with pg_conn.cursor() as cur:
        cur.execute(TABLE.read_text())
        cur.execute(MIGRATION.read_text())
        cur.execute(MIGRATION.read_text())
        for lane in LANES:
            cur.execute(_INSERT, (f"a-{lane}", lane))
        cur.execute("SAVEPOINT before_bad")
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(_INSERT, ("a-bad", "another_lane"))
        cur.execute("ROLLBACK TO SAVEPOINT before_bad")
        cur.execute("SELECT count(*) FROM hpc_usage_ledger WHERE venue = 'v-189'")
        assert cur.fetchone()[0] == len(LANES)
