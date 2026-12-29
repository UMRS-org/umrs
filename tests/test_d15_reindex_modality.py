"""Modality-scoped knowledge reindex sweeps (D-15).

The predicate deliberately uses only stored artifact fields. A non-blank
metadata.modality is authoritative; without it, explicit non-text kinds stay
non-text and legacy text-bearing rows fall back to text. No object bytes are
inspected during a sweep.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from umrs.jobs import reindex
from umrs.jobs.reindex import validate_knowledge_reindex_spec
from umrs.knowledge.embedding_metadata import (
    EmbeddingMetadataError,
    HeldBy,
    count_failed_artifacts,
    select_stale_artifacts,
)

SPEC = {
    "target_model": "bge-m3",
    "index_name": "knowledge_items_v1_hnsw",
    "database": "umrs_db",
    "table": "knowledge_artifacts_embeddings",
    "embedding_dim": 1024,
    "batch_limit": 2,
    "project_id": "p1",
    "chunk_scheme": "fixed-v0",
}


class _Cursor:
    def __init__(self, rows=()):
        self.rows = list(rows)
        self.statements = []

    def execute(self, sql, params=None):
        self.statements.append((" ".join(str(sql).split()), params))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Connection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor


def _selection(modality):
    cursor = _Cursor([("art-1",)])
    select_stale_artifacts(
        _Connection(cursor),
        "bge-m3",
        chunk_scheme="fixed-v0",
        project_id="p1",
        embedding_dim=1024,
        modality=modality,
        after="art-0",
        held_by=HeldBy(("knowledge_embed",), ("queued", "running")),
        skip_failed=True,
        limit=2,
    )
    return cursor.statements[0]


def _contains(sql, fragments):
    return all(fragment in sql for fragment in fragments)


@pytest.mark.parametrize("modality", ["text", "image", "video"])
def test_reindex_selects_only_the_target_modality(modality):
    sql, params = _selection(modality)

    assert _contains(
        sql,
        (
            "kind IN ('image', 'video')",
            "kind IN ('audio', 'binary')",
            "kind IN ('embedding', 'other')",
            "metadata->>'modality'",
            "ELSE 'text' END = %s",
            "embedding_status <> 'current'",
            "embedding_model IS NULL OR embedding_model <> %s",
            "embedding_dim IS NULL OR embedding_dim <> %s",
            "project_id = %s",
            "NOT EXISTS (SELECT 1 FROM jobs",
            "embed_failed",
            "artifact_id > %s",
            "ORDER BY artifact_id LIMIT %s",
        ),
    )
    assert modality in params
    assert params[-1] == 2  # page limit remains bound, not interpolated
    assert "source_ref" not in sql  # no object lookup/download in selection


def test_reindex_rejects_an_unknown_modality():
    for bad in ("audio", "", "   ", 42):
        with pytest.raises(EmbeddingMetadataError, match="modality"):
            validate_knowledge_reindex_spec({**SPEC, "modality": bad})

    for modality in ("text", "image", "video"):
        assert validate_knowledge_reindex_spec({**SPEC, "modality": modality})[
            "modality"
        ] == modality


def test_omitted_modality_preserves_the_legacy_sweep():
    cursor = _Cursor()
    select_stale_artifacts(_Connection(cursor), "bge-m3", limit=7)

    ((sql, params),) = cursor.statements
    assert "modality" not in sql
    assert "kind IN ('image', 'video')" not in sql
    assert params == ("bge-m3", 7)

    # The backend also retains the old selector call shape when unscoped.
    seen = {}

    def fake_select(conn, target_model, **kwargs):
        seen.update(kwargs)
        return []

    original = reindex.select_stale_artifacts
    try:
        reindex.select_stale_artifacts = fake_select
        reindex._sweep(object(), {"target_model": "bge-m3"}, None)
    finally:
        reindex.select_stale_artifacts = original
    assert "modality" not in seen


def test_legacy_audio_and_binary_kinds_are_not_text():
    sql, _ = _selection("text")
    assert "WHEN kind IN ('audio', 'binary') THEN kind" in sql


def test_failed_count_uses_the_same_modality_scope():
    cursor = _Cursor([(7,)])
    assert count_failed_artifacts(
        _Connection(cursor),
        "bge-m3",
        chunk_scheme="fixed-v0",
        project_id="p1",
        modality="image",
    ) == 7
    sql, params = cursor.statements[0]
    assert _contains(sql, ("SELECT count(*)", "kind IN ('audio', 'binary')", "embed_failed"))
    assert params[-3:] == ("image", "bge-m3", "fixed-v0")


def test_failed_skipped_forwards_modality(monkeypatch):
    calls = []

    def fake_count(conn, target_model, **kwargs):
        calls.append(kwargs)
        return 3

    monkeypatch.setattr(reindex, "count_failed_artifacts", fake_count)
    assert reindex._failed_skipped(object(), {"target_model": "m", "modality": "video"}) == 3
    assert reindex._failed_skipped(object(), {"target_model": "m"}) == 3
    assert calls == [
        {"chunk_scheme": None, "project_id": None, "modality": "video"},
        {"chunk_scheme": None, "project_id": None},
    ]


def test_backend_passes_modality_to_every_page(monkeypatch):
    spec = validate_knowledge_reindex_spec({**SPEC, "modality": "image"})
    pages = iter((["art-1", "art-2"], ["art-3"]))
    calls = []

    def fake_select(conn, target_model, **kwargs):
        calls.append(kwargs)
        return next(pages)

    monkeypatch.setattr(reindex, "select_stale_artifacts", fake_select)
    monkeypatch.setattr(reindex, "_stale_sources", lambda _conn, _ids, _project: [])
    monkeypatch.setattr(reindex, "_enqueue_reembed", lambda _job, _batches: [])
    monkeypatch.setattr(reindex, "_failed_skipped", lambda _conn, _spec: 0)
    job = SimpleNamespace(job_id="job-1", project_id="p1", user_id="u", priority=0)

    totals = reindex._pass(job, object(), spec)

    assert totals.swept == 3
    assert [
        (call["modality"], call["after"], call["project_id"], call["limit"])
        for call in calls
    ] == [("image", None, "p1", 2), ("image", "art-2", "p1", 2)]
