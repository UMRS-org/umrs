"""G5 (ADR-027 P1b): node-keyed pgvector rows via migration 0075.

Verifies the store API emits the intended upsert/nearest SQL and that the
vector literal is a valid pgvector text form. No live database — SQL
capture via the shared fake-pool pattern.
"""

from __future__ import annotations

import asyncio

import pytest
from umrs.knowledge.embedding_spaces import (
    CODE_MODALITY,
    COLUMNS,
    EmbeddingSpace,
    EmbeddingSpaceError,
    UnregisteredEmbeddingModel,
    space_to_row,
)
from umrs.knowledge.store import KnowledgeStore
from umrs.migrations import get_migration_files


class _Conn:
    def __init__(self, spaces=()) -> None:
        self.executed: list[tuple] = []
        self.fetched: list[tuple] = []
        self.registry_fetched: list[tuple] = []
        self.spaces = list(spaces)

    async def execute(self, sql: str, *params: object) -> str:
        self.executed.append((sql, params))
        return "INSERT 0 1"

    async def fetch(self, sql: str, *params: object) -> list[dict]:
        if "FROM knowledge_embedding_spaces" in sql:
            self.registry_fetched.append((sql, params))
            return self.spaces
        self.fetched.append((sql, params))
        if "query_id" in sql:
            return []
        return [
            {"node_id": "doc-1-chunk0", "distance": 0.01},
            {"node_id": "doc-1-chunk1", "distance": 0.20},
        ]


class _AcquireCtx:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _Conn:
        return self._conn

    async def __aexit__(self, *_exc: object) -> None:
        pass


class _Pool:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn

    def acquire(self) -> _AcquireCtx:
        return _AcquireCtx(self._conn)


def _run(coro):
    """Fresh loop per call — safe under pytest-asyncio's auto mode."""
    return asyncio.new_event_loop().run_until_complete(coro)


def _registered_space(model_name="test-encoder", *, modalities=("text",), dimension=2):
    space = EmbeddingSpace(
        space_id="canonical_test",
        model_name=model_name,
        dimension=dimension,
        modalities=modalities,
    )
    return dict(zip(COLUMNS, space_to_row(space), strict=True))


def test_upsert_node_embedding_emits_cast_and_conflict():
    conn = _Conn([_registered_space("e5-large", dimension=3)])
    store = KnowledgeStore(_Pool(conn))
    _run(
        store.upsert_node_embedding(
            "doc-1-chunk0", "e5-large", [0.5, 0.25, -1.0], content_hash="abc123"
        )
    )
    assert len(conn.executed) == 1
    sql, params = conn.executed[0]
    assert "knowledge_node_embeddings" in sql
    assert "$4::vector" in sql
    assert "ON CONFLICT (node_id, model_name)" in sql
    node_id, model, dim, vec, h, modality = params
    assert (node_id, model, dim, h) == ("doc-1-chunk0", "e5-large", 3, "abc123")
    assert vec == "[0.5,0.25,-1.0]"
    assert modality == "text"


def test_node_embedding_modality_migration():
    migration = dict(get_migration_files())["0188"]
    assert migration.name == "0188_knowledge_node_embedding_modality.sql"
    sql = "\n".join(
        line for line in migration.read_text().splitlines() if not line.lstrip().startswith("--")
    )
    normalized = " ".join(sql.split())
    assert (
        "ALTER TABLE knowledge_node_embeddings "
        "ADD COLUMN IF NOT EXISTS modality TEXT NOT NULL DEFAULT 'text'" in normalized
    )


def test_upsert_node_embedding_records_modality():
    conn = _Conn(
        [
            _registered_space("image-encoder", modalities=("image",), dimension=3),
            _registered_space("text-encoder"),
        ]
    )
    store = KnowledgeStore(_Pool(conn))
    _run(
        store.upsert_node_embedding(
            "node-image-1",
            "image-encoder",
            [0.5, 0.25, -1.0],
            content_hash="image-hash",
            modality="image",
        )
    )

    sql, params = conn.executed[0]
    normalized = " ".join(sql.split())
    assert "(node_id, model_name, dimension, embedding, content_hash, modality)" in normalized
    assert "VALUES ($1, $2, $3, $4::vector, $5, $6)" in normalized
    assert "modality = EXCLUDED.modality" in normalized
    assert params == (
        "node-image-1",
        "image-encoder",
        3,
        "[0.5,0.25,-1.0]",
        "image-hash",
        "image",
    )

    _run(store.upsert_node_embedding("node-text-1", "text-encoder", [1.0, 0.0]))
    _, default_params = conn.executed[1]
    assert default_params[-1] == "text"


def test_upsert_node_embedding_refuses_unregistered_model(monkeypatch):
    monkeypatch.setattr("umrs.knowledge.store.site_embedding_spaces", lambda: [])
    conn = _Conn()
    store = KnowledgeStore(_Pool(conn))

    with pytest.raises(UnregisteredEmbeddingModel):
        _run(store.upsert_node_embedding("node-1", "unknown-encoder", [1.0, 0.0]))

    assert conn.executed == []


def test_upsert_node_embedding_refuses_cross_modality_vector():
    conn = _Conn([_registered_space()])
    store = KnowledgeStore(_Pool(conn))

    with pytest.raises(EmbeddingSpaceError) as caught:
        _run(
            store.upsert_node_embedding(
                "node-1", "test-encoder", [1.0, 0.0], modality="image"
            )
        )

    assert caught.value.code == CODE_MODALITY
    assert conn.executed == []


def test_upsert_node_embedding_label_vector_bypasses_dense_space_registry(monkeypatch):
    monkeypatch.setattr("umrs.knowledge.store.site_embedding_spaces", lambda: [])
    conn = _Conn()
    store = KnowledgeStore(_Pool(conn))

    _run(store.upsert_node_embedding("node-label-1", "test-encoder#label", [1.0, 0.0]))

    assert len(conn.executed) == 1
    assert conn.registry_fetched == []


def test_nearest_node_ids_scopes_by_project_and_model():
    conn = _Conn()
    store = KnowledgeStore(_Pool(conn))
    rows = _run(
        store.nearest_node_ids([0.1, 0.2], project_id="spring8", model_name="e5-large", limit=7)
    )
    sql, params = conn.fetched[0]
    assert "JOIN knowledge_nodes" in sql
    assert "e.model_name = $1" in sql and "n.project_id = $2" in sql
    assert params[0] == "e5-large" and params[1] == "spring8" and params[2] == 7
    assert rows == [("doc-1-chunk0", 0.01), ("doc-1-chunk1", 0.2)]


@pytest.mark.parametrize(
    ("model_name", "registered_name", "expected_names"),
    [
        ("models/current", "models/current", "'models/current', 'models/legacy'"),
        ("models/legacy", "models/current", "'models/current', 'models/legacy'"),
        ("/srv/models/current", "current", "'current', 'models/legacy', '/srv/models/current'"),
    ],
)
def test_nearest_node_ids_reads_registered_legacy_space_names(
    model_name, registered_name, expected_names
):
    space = EmbeddingSpace(
        space_id="canonical_test",
        model_name=registered_name,
        dimension=2,
        legacy_names=("models/legacy",),
    )
    row = dict(zip(COLUMNS, space_to_row(space), strict=True))
    conn = _Conn([row])
    store = KnowledgeStore(_Pool(conn))
    rows = _run(
        store.nearest_node_ids(
            [0.1, 0.2],
            project_id="spring8",
            model_name=model_name,
            graph_id="graph-1",
            modality="text",
            limit=7,
        )
    )

    assert rows == [("doc-1-chunk0", 0.01), ("doc-1-chunk1", 0.2)]
    assert len(conn.registry_fetched) == 1
    sql, params = conn.fetched[0]
    normalized = " ".join(sql.split())
    assert f"e.model_name IN ({expected_names}) AND e.modality = 'text'" in normalized
    assert all(
        fragment in normalized
        for fragment in (
            "(e.embedding)::vector(2)",
            "($3::vector)::vector(2)",
            "n.project_id = $1",
            "($4::text[] IS NULL OR n.graph_id = ANY($4::text[]))",
            "e.modality = $5",
            "ORDER BY distance ASC",
            "LIMIT $2",
        )
    )
    assert params == ("spring8", 7, "[0.1,0.2]", ["graph-1"], "text")


def test_nearest_node_ids_refuses_unregistered_model_before_vector_read():
    space = EmbeddingSpace(space_id="canonical_test", model_name="models/current", dimension=2)
    row = dict(zip(COLUMNS, space_to_row(space), strict=True))
    conn = _Conn([row])
    store = KnowledgeStore(_Pool(conn))

    with pytest.raises(UnregisteredEmbeddingModel):
        _run(
            store.nearest_node_ids(
                [0.1, 0.2], project_id="spring8", model_name="models/unknown"
            )
        )

    assert len(conn.registry_fetched) == 1
    assert conn.fetched == []


def test_node_vector_reads_never_mix_modalities():
    conn = _Conn()
    store = KnowledgeStore(_Pool(conn))

    _run(store.nearest_node_ids([0.1, 0.2], project_id="spring8", model_name="e5-large"))
    _assert_node_read(conn.fetched[-1], "e5-large", None, "text")

    _run(
        store.nearest_node_ids(
            [0.1, 0.2],
            project_id="spring8",
            model_name="image-encoder",
            limit=7,
            graph_id="images",
            modality="image",
        )
    )
    _assert_node_read(conn.fetched[-1], "image-encoder", ["images"], "image")

    queries = [("node-query", "artifact-query", [0.1, 0.2])]
    _run(
        store.nearest_label_neighbours(
            queries, project_id="spring8", model_name="e5-large#label", limit=5
        )
    )
    _assert_label_read(conn.fetched[-1], "e5-large#label", None, "text")

    _run(
        store.nearest_label_neighbours(
            queries,
            project_id="spring8",
            model_name="video-encoder",
            limit=5,
            graph_id="videos",
            modality="video",
        )
    )
    _assert_label_read(conn.fetched[-1], "video-encoder", ["videos"], "video")


def _assert_node_read(call, model_name, graphs, modality):
    sql, params = call
    normalized = " ".join(sql.split())
    assert normalized.count("e.modality = $6") == 1
    assert "e.model_name = $1" in normalized
    assert "n.project_id = $2" in normalized
    assert "($5::text[] IS NULL OR n.graph_id = ANY($5::text[]))" in normalized
    limit = 20 if graphs is None else 7
    assert params == (model_name, "spring8", limit, "[0.1,0.2]", graphs, modality)


def _assert_label_read(call, model_name, graphs, modality):
    sql, params = call
    normalized = " ".join(sql.split())
    assert normalized.count("e.modality = $8") == 1
    assert "e.model_name = $4" in normalized
    assert "n.project_id = $5" in normalized
    assert "($6::text[] IS NULL OR n.graph_id = ANY($6::text[]))" in normalized
    assert "n.node_id <> q.node_id" in normalized
    assert "(n.content->>'artifact_id') IS DISTINCT FROM q.artifact_id" in normalized
    assert params[:3] == (["node-query"], ["artifact-query"], ["[0.1,0.2]"])
    assert params[3:] == (model_name, "spring8", graphs, 5, modality)


def test_vector_literal_is_parsable_pgvector_form():
    literal = KnowledgeStore._vector_literal([1, 0.125, -3])
    assert literal == "[1.0,0.125,-3.0]"
    assert literal.startswith("[") and literal.endswith("]")
    floats = [float(x) for x in literal[1:-1].split(",")]
    assert floats == [1.0, 0.125, -3.0]
