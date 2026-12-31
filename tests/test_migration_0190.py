"""ADR-141 slice 5: migration 0190, the record of a toolchain sweep.

Pins the table to the store that relies on it
(``umrs.server.build_sweep_store``): the sweep id as the key, exactly the
columns the store names, every value required, and no column that could hold
a job's state. The integration test (``--db-url`` / ``UMRS_TEST_DB_URL``)
applies the file twice in a rolled-back transaction and runs the store's
statements against the table.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pytest
from umrs import migrations
from umrs.server import build_sweep_store as stores

MIGRATION = migrations.MIGRATIONS_DIR / "0190_build_sweeps.sql"
_BOUND = '{"builds": 2, "cpus": 4, "seconds_each": 60, "cpu_seconds_total": 480}'
_MEMBERS = '[{"label": "a", "job_id": null, "plan_id": "plan-a", "build_id": "ba"}]'


def _code() -> str:
    lines = MIGRATION.read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("--")).strip()


def _columns() -> dict[str, str]:
    found = re.findall(r"^\s{4}(\w+)\s+((?:TEXT|JSONB|TIMESTAMPTZ)[^\n]*?),?$", _code(), re.M)
    return {name: " ".join(kind.split()) for name, kind in found}


def test_0190_is_the_only_migration_with_its_number_and_follows_0189() -> None:
    versions = [version for version, _ in migrations.get_migration_files()]
    assert versions.count("0190") == 1
    assert dict(migrations.get_migration_files())["0190"] == MIGRATION
    assert versions.index("0190") == versions.index("0189") + 1


def test_0190_has_exactly_the_columns_the_store_names_keyed_by_the_sweep() -> None:
    columns = _columns()
    assert tuple(columns) == stores.COLUMNS
    assert columns["sweep_id"] == "TEXT PRIMARY KEY"
    assert columns["created_at"] == "TIMESTAMPTZ NOT NULL DEFAULT now()"
    assert (columns["bound"], columns["members"]) == ("JSONB NOT NULL",) * 2
    assert {columns[name] for name in stores.TEXT_COLUMNS[1:]} == {"TEXT NOT NULL"}


def test_0190_makes_one_table_and_one_index_and_keeps_no_state_of_a_job() -> None:
    code = _code()
    upper = code.upper()
    assert code.count("CREATE TABLE IF NOT EXISTS build_sweeps") == upper.count("CREATE TABLE")
    assert (upper.count("CREATE TABLE"), upper.count("CREATE INDEX IF NOT EXISTS")) == (1, 1)
    assert "ON build_sweeps (project_id, user_id, created_at DESC)" in code
    unwanted = ("CONCURRENTLY", "ALTER TABLE", "DROP ", "STATUS", "RECEIPT", "ATTEMPT")
    assert [word for word in unwanted if word in upper] == []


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
def test_0190_twice_keeps_one_row_per_sweep_and_only_its_owner_rewrites_it(pg_conn: Any) -> None:
    given = ("bsw-190", "p-190", "u-190", "w", "1.0", _BOUND, _MEMBERS)
    later = _MEMBERS.replace("null", '"job-1"')
    with pg_conn.cursor() as cur:
        cur.execute(MIGRATION.read_text())
        cur.execute(MIGRATION.read_text())
        cur.execute(stores._PUT_SQL, given)
        cur.execute(stores._PUT_SQL, (*given[:2], "u-other", *given[3:6], later))
        cur.execute(stores._GET_SQL, ("bsw-190",))
        kept = stores._from_row(cur.fetchone())
        cur.execute(stores._PUT_SQL, (*given[:6], later))
        cur.execute(stores.list_sql("user_id", "workflow_name"), ("p-190", "u-190", "w", 5))
        listed = [stores._from_row(row) for row in cur.fetchall()]
    assert (kept["user_id"], kept["members"][0]["job_id"]) == ("u-190", None)
    assert [row["members"][0]["job_id"] for row in listed] == ["job-1"]
