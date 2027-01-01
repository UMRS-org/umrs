"""Regression tests for deterministic artifact-list pagination."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from umrs.artifact_registry.models import ArtifactQuery
from umrs.artifact_registry.store import ArtifactStore


class _FakeCursor:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows
        self._result: list[tuple] = []
        self.calls: list[tuple[str, list]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, sql: str, params: list) -> None:
        self.calls.append((sql, params))
        normalized_sql = " ".join(sql.split())
        rows = list(self._rows)
        if "ORDER BY created_at DESC, id DESC" in normalized_sql:
            # Every fixture row has the same timestamp, so UUID order breaks the tie.
            rows.sort(key=lambda row: row[0], reverse=True)
        elif len(self.calls) % 2 == 0:
            # A database may return equal-timestamp rows differently on the next query.
            rows.reverse()
        limit, offset = params[-2:]
        self._result = rows[offset : offset + limit]

    def fetchall(self) -> list[tuple]:
        return self._result


class _FakeConnection:
    def __init__(self, rows: list[tuple] | None = None) -> None:
        self.cursor_instance = _FakeCursor(rows or [])

    def cursor(self) -> _FakeCursor:
        return self.cursor_instance


def _artifact_row(artifact_id: uuid.UUID, created_at: datetime) -> tuple:
    return (
        artifact_id,
        "dataset",
        f"artifact-{artifact_id.int}",
        "owner",
        "project",
        f"/artifacts/{artifact_id}",
        None,
        None,
        1,
        None,
        {},
        None,
        None,
        None,
        1,
        created_at,
        created_at,
    )


def test_list_orders_equal_created_at_by_id_before_offset():
    conn = _FakeConnection()
    store = ArtifactStore(lambda: conn)

    store.list(ArtifactQuery(limit=25, offset=50))

    sql, params = conn.cursor_instance.calls[0]
    assert " ".join(sql.split()) == (
        "SELECT * FROM artifacts ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s"
    )
    assert params == [25, 50]


def test_list_preserves_filters_and_limit_offset_parameters():
    conn = _FakeConnection()
    store = ArtifactStore(lambda: conn)
    query = ArtifactQuery(
        artifact_type="dataset",
        owner_id="owner",
        project_id="project",
        execution_id="execution",
        job_id="job",
        name_prefix="sample",
        limit=7,
        offset=14,
    )

    store.list(query)

    sql, params = conn.cursor_instance.calls[0]
    assert " ".join(sql.split()) == (
        "SELECT * FROM artifacts WHERE artifact_type = %s AND owner_id = %s "
        "AND project_id = %s AND execution_id = %s AND job_id = %s "
        "AND name LIKE %s ESCAPE '\\' ORDER BY created_at DESC, id DESC "
        "LIMIT %s OFFSET %s"
    )
    assert params == [
        "dataset",
        "owner",
        "project",
        "execution",
        "job",
        "sample%",
        7,
        14,
    ]


def test_name_prefix_treats_like_wildcards_as_literal_characters():
    conn = _FakeConnection()
    store = ArtifactStore(lambda: conn)

    store.list(ArtifactQuery(name_prefix=r"sample%_\prefix"))

    sql, params = conn.cursor_instance.calls[0]
    assert " ".join(sql.split()) == (
        "SELECT * FROM artifacts WHERE name LIKE %s ESCAPE '\\' "
        "ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s"
    )
    assert params == [r"sample\%\_\\prefix%", 100, 0]


def test_list_equal_created_at_pages_have_stable_membership():
    created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [
        _artifact_row(uuid.UUID(int=value), created_at) for value in (1, 2, 3, 4)
    ]
    conn = _FakeConnection(rows)
    store = ArtifactStore(lambda: conn)

    first_page = store.list(ArtifactQuery(limit=2, offset=0))
    second_page = store.list(ArtifactQuery(limit=2, offset=2))
    repeated_first_page = store.list(ArtifactQuery(limit=2, offset=0))

    first_ids = [artifact.id for artifact in first_page]
    second_ids = [artifact.id for artifact in second_page]
    expected_ids = [uuid.UUID(int=value) for value in (4, 3, 2, 1)]
    assert first_ids + second_ids == expected_ids
    assert set(first_ids).isdisjoint(second_ids)
    assert [artifact.id for artifact in repeated_first_page] == first_ids
