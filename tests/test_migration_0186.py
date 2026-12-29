"""ADR-141 D-3: migration 0186, one capability record per site.

Pins the table to the store that relies on it
(``umrs.server.site_capability_store``): the venue key every front scopes by,
the columns the store writes, and that every value column is required. The
integration test (``--db-url`` / ``UMRS_TEST_DB_URL``) applies the file in a
rolled-back transaction and shows one venue keeps one row.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pytest
from umrs import migrations
from umrs.server.site_capability_store import _PUT_SQL, COLUMNS

MIGRATION = migrations.MIGRATIONS_DIR / "0186_site_capabilities.sql"
_RECORD = '{"digest": "sha256:aa", "measured_at": "2026-12-29T00:00:00Z"}'


def _code() -> str:
    lines = MIGRATION.read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("--"))


def _columns() -> dict[str, str]:
    found = re.findall(
        r"^\s{4}(\w+)\s+((?:TEXT|VARCHAR|JSONB|TIMESTAMPTZ|BOOLEAN)[^\n]*?),?$",
        _code(),
        re.M,
    )
    return dict(found)


def test_0186_is_the_only_migration_with_its_number_and_follows_0185() -> None:
    versions = [version for version, _ in migrations.get_migration_files()]
    assert versions.count("0186") == 1
    assert dict(migrations.get_migration_files())["0186"] == MIGRATION
    assert versions.index("0186") == versions.index("0185") + 1


def test_0186_keys_on_the_venue_alone() -> None:
    assert _columns()["venue"] == "VARCHAR(32) PRIMARY KEY"
    assert "CREATE TABLE IF NOT EXISTS site_capabilities" in _code()


def test_0186_has_exactly_the_columns_the_store_names() -> None:
    assert tuple(_columns()) == COLUMNS


def test_0186_requires_every_value_and_types_them_as_the_store_writes() -> None:
    columns = _columns()
    assert columns["record"] == "JSONB       NOT NULL"
    assert columns["digest"] == "TEXT        NOT NULL"
    assert columns["measured_at"] == "TIMESTAMPTZ NOT NULL"
    assert columns["updated_at"] == "TIMESTAMPTZ NOT NULL DEFAULT now()"
    assert not [c for c in columns if "private" in c or "secret" in c]


def test_0186_runs_inside_the_runners_transaction() -> None:
    assert "CONCURRENTLY" not in _code().upper()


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
def test_0186_keeps_one_row_per_venue_and_refuses_a_missing_value(pg_conn: Any) -> None:
    psycopg2 = pytest.importorskip("psycopg2")
    with pg_conn.cursor() as cur:
        cur.execute(MIGRATION.read_text())
        for digest in ("sha256:aa", "sha256:bb"):
            cur.execute(_PUT_SQL, ("v-186", _RECORD, digest, "2026-12-29T00:00:00Z"))
        cur.execute("SELECT digest FROM site_capabilities WHERE venue = 'v-186'")
        assert cur.fetchall() == [("sha256:bb",)]
        cur.execute("SAVEPOINT s")
        with pytest.raises(psycopg2.errors.NotNullViolation):
            cur.execute(
                "INSERT INTO site_capabilities (venue, record, digest)"
                " VALUES ('v-186b', '{}'::jsonb, 'sha256:aa')"
            )
        cur.execute("ROLLBACK TO SAVEPOINT s")
