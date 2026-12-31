"""Text-modality enforcement for the K3 similarity vector read (D-15)."""

from __future__ import annotations

import json

from umrs.api import knowledge_query as kq
from umrs.knowledge.embedding_spaces import CODE_MODALITY, EmbeddingSpace
from umrs.knowledge.retrieval import ann


def _encoder(model_name: str):
    return lambda _query: (model_name, [0.1, 0.2], "")


def test_similarity_rejects_space_without_text_modality(monkeypatch):
    space = EmbeddingSpace(
        space_id="image_only",
        model_name="/models/image-only",
        dimension=2,
        modalities=("image",),
    )
    monkeypatch.setattr(ann, "query_space", lambda _pool, _model: space)

    def unexpected_ann_query(*_args, **_kwargs):
        raise AssertionError("ANN SQL must not be built for an image-only space")

    def unexpected_fetch(*_args, **_kwargs):
        raise AssertionError("ANN SQL must not be executed for an image-only space")

    monkeypatch.setattr(ann, "ann_query", unexpected_ann_query)
    monkeypatch.setattr(ann, "fetch", unexpected_fetch)
    backend = kq._EmbeddingsSearchBackend(
        object(), encoder=_encoder("/models/image-only")
    )

    hits = backend.search_embeddings("query", project_id="project-a")

    assert hits == []
    assert backend.lane_report["lane"] == "unavailable"
    assert CODE_MODALITY in backend.lane_report["reason"]
    assert "does not declare modality 'text'" in backend.lane_report["reason"]


def test_similarity_reads_text_space_with_explicit_text_modality(monkeypatch):
    space = EmbeddingSpace(
        space_id="text_space",
        model_name="/models/text",
        dimension=2,
        modalities=("text",),
    )
    monkeypatch.setattr(ann, "query_space", lambda _pool, _model: space)
    queries = []

    def query(space_arg, **kwargs):
        queries.append((space_arg, kwargs))
        return "SELECT similarity", ["params"]

    row = (
        "node-1",
        "/models/text",
        2,
        None,
        "Node label",
        "project-a",
        json.dumps({"text": "similarity evidence"}),
        0.25,
    )
    monkeypatch.setattr(ann, "ann_query", query)
    monkeypatch.setattr(ann, "fetch", lambda _pool, _sql, _params: [row])
    backend = kq._EmbeddingsSearchBackend(object(), encoder=_encoder("/models/text"))

    hits = backend.search_embeddings("query", project_id="project-a", limit=3)

    assert len(queries) == 1
    assert queries[0][0] is space
    assert queries[0][1]["modality"] == "text"
    assert queries[0][1]["k"] == 3
    assert hits == [
        {
            "title": "Node label",
            "content": "similarity evidence",
            "score": 0.75,
            "source_id": "node-1",
            "source_type": "knowledge_node_embedding",
            "metadata": {
                "model_name": "/models/text",
                "dimension": 2,
                "project_id": "project-a",
                "lane": "similarity",
                "distance": 0.25,
                "clipped": False,
            },
        }
    ]
    assert backend.lane_report == {"lane": "similarity", "model": "/models/text"}
