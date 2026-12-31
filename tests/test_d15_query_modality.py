"""Dense queries honor the modality contract of their resolved space."""

from __future__ import annotations

from umrs.knowledge.embedding_spaces import CODE_MODALITY, EmbeddingSpace
from umrs.knowledge.retrieval import dense
from umrs.knowledge.retrieval.types import RetrieveSpec


def _run_text_query(monkeypatch, space):
    calls = []

    def query_rows(_pool, sql, params):
        calls.append((sql, params))
        return [(0, None)] if "count(*)" in sql else []

    monkeypatch.setattr(dense.ann, "query_space", lambda _pool, _model: space)
    monkeypatch.setattr(dense, "query_rows", query_rows)
    spec = RetrieveSpec(queries=("q",), project_id="p1", graph_ids=("g1",), modality="text")
    lane = dense.dense_lane(object(), [[1.0, 0.0]], space.model_name, spec, limit=5)
    return lane, calls


def test_dense_query_rejects_undeclared_modality(monkeypatch):
    space = EmbeddingSpace(
        space_id="image_only",
        model_name="image-model",
        dimension=2,
        modalities=("image",),
    )

    lane, calls = _run_text_query(monkeypatch, space)

    assert lane.status == "unavailable"
    assert CODE_MODALITY in lane.reason
    assert calls == []


def test_dense_query_allows_declared_modality(monkeypatch):
    space = EmbeddingSpace(
        space_id="text_only",
        model_name="text-model",
        dimension=2,
        modalities=("text",),
    )

    lane, calls = _run_text_query(monkeypatch, space)

    assert lane.status == "ok", lane.reason
    assert len(calls) == 2
    count_sql, count_params = calls[0]
    ann_sql, ann_params = calls[1]
    # A single-modality space's read names the modality as a literal, the
    # same predicate as its index, and binds none (task 5512).
    literal = "e.modality = 'text'"
    assert "count(*)" in count_sql and literal in count_sql
    assert "<=>" in ann_sql and literal in ann_sql
    assert "text" not in [*count_params, *ann_params]
