"""Regression tests for artifact metadata PATCH storage semantics."""

from __future__ import annotations

import uuid

from psycopg2.extras import Json
from umrs.artifact_registry.store import ArtifactStore


class _RecordingCursor:
    rowcount = 1

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, sql: str, params: tuple) -> None:
        self.calls.append((sql, params))


class _RecordingConnection:
    def __init__(self) -> None:
        self.cursor_instance = _RecordingCursor()
        self.commit_count = 0
        self.rollback_count = 0

    def cursor(self) -> _RecordingCursor:
        return self.cursor_instance

    def commit(self) -> None:
        self.commit_count += 1

    def rollback(self) -> None:
        self.rollback_count += 1


def test_update_metadata_merges_top_level_json_patch():
    artifact_id = uuid.uuid4()
    patch = {
        "status": "ready",
        "details": {"labels": ["new", {"rank": 2}], "enabled": True, "note": None},
    }
    conn = _RecordingConnection()
    released = []
    store = ArtifactStore(lambda: conn, conn_release=released.append)

    store.update_metadata(artifact_id, patch)

    assert len(conn.cursor_instance.calls) == 1
    sql, params = conn.cursor_instance.calls[0]
    normalized_sql = " ".join(sql.split())
    assert normalized_sql == (
        "UPDATE artifacts SET metadata = metadata || %s::jsonb, updated_at = NOW() WHERE id = %s"
    )

    assert len(params) == 2
    adapted_patch, target_id = params
    assert (isinstance(adapted_patch, Json), adapted_patch.adapted, target_id) == (
        True,
        patch,
        str(artifact_id),
    )
    assert (conn.commit_count, conn.rollback_count, released) == (1, 0, [conn])
