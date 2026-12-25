"""Migration 0168: the ``deleted`` knowledge event (ADR-118 D-4).

The file text is checked everywhere. With a database URL (``--db-url`` /
``UMRS_TEST_DB_URL``) the rows it allows and refuses are checked on Postgres,
in a transaction that is rolled back.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from typing import Any

import pytest
from umrs import migrations
from umrs.knowledge.events import _VALID_EVENT_TYPES

#: The newest migration that sets the check: it repeats the whole list.
LATEST = migrations.MIGRATIONS_DIR / "0178_knowledge_redaction.sql"
MIGRATION = migrations.MIGRATIONS_DIR / "0168_knowledge_deleted_event.sql"


def test_the_check_lists_the_types_the_code_knows() -> None:
    listed = re.search(r"CHECK \(event_type IN \((.+?)\)\)", LATEST.read_text(), re.DOTALL)
    assert listed
    assert set(re.findall(r"'(\w+)'", listed.group(1))) == set(_VALID_EVENT_TYPES)


@pytest.fixture()
def cur(request: pytest.FixtureRequest) -> Iterator[Any]:
    psycopg2 = pytest.importorskip("psycopg2")
    url = request.config.getoption("--db-url") or os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("no database URL (--db-url / UMRS_TEST_DB_URL)")
    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT to_regclass('knowledge_events') IS NOT NULL")
            if not cursor.fetchone()[0]:
                pytest.skip("knowledge_events is absent: migrate the test database first")
            yield cursor
    finally:
        conn.rollback()
        conn.close()


_INSERT = "INSERT INTO knowledge_events (event_id, event_type, job_id, attempt_id) VALUES "


@pytest.mark.integration
def test_only_a_deleted_event_may_lack_a_job(cur: Any) -> None:
    import psycopg2

    cur.execute(MIGRATION.read_text())
    cur.execute(MIGRATION.read_text())  # idempotent
    cur.execute(_INSERT + "('m168-a', 'deleted', NULL, NULL), ('m168-b', 'indexed', 'j', 'a')")
    for row in ("('m168-c', 'indexed', NULL, NULL)", "('m168-d', 'renamed', 'j', 'a')"):
        cur.execute("SAVEPOINT refused")
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(_INSERT + row)
        cur.execute("ROLLBACK TO SAVEPOINT refused")
