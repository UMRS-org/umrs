"""Capacity metrics count only rows covered by each partial HNSW index."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from umrs.knowledge import embedding_space_index
from umrs.knowledge.embedding_spaces import EmbeddingSpace


class _Cursor:
    def __init__(self, conn: _Connection) -> None:
        self.conn = conn

    def execute(self, sql: str, params: Any = None) -> None:
        self.conn.executed.append((sql, params))
        self.conn.rows = self.conn.results.pop(0)

    def fetchall(self) -> list[tuple]:
        return self.conn.rows


class _Connection:
    def __init__(self, results: list[list[tuple]]) -> None:
        self.results = results
        self.rows: list[tuple] = []
        self.executed: list[tuple[str, Any]] = []

    def cursor(self) -> _Cursor:
        return _Cursor(self)


SPACE = EmbeddingSpace(
    space_id="me5b",
    model_name="/models/me5b",
    dimension=768,
    legacy_names=("intfloat/multilingual-e5-base", "me5b"),
)


def test_capacity_metrics_counts_only_rows_in_single_modality_index():
    conn = _Connection(
        [
            [
                ("/models/me5b", "text", 3),
                ("/models/me5b", "image", 100),
                ("intfloat/multilingual-e5-base", "text", 2),
                ("me5b", "text", 1),
            ],
            [("hnsw_me5b", True, 8192)],
        ]
    )

    assert embedding_space_index.capacity_metrics(conn, [SPACE]) == [
        {
            "space_id": "me5b",
            "vector_count": 6,
            "dimension": 768,
            "index_name": "hnsw_me5b",
            "index_present": True,
            "index_valid": True,
            "index_size_bytes": 8192,
        }
    ]
    assert conn.executed == [
        (
            embedding_space_index.VECTOR_COUNT_SQL,
            (["/models/me5b", "intfloat/multilingual-e5-base", "me5b"],),
        ),
        (embedding_space_index.INDEX_CAPACITY_SQL, (["hnsw_me5b"],)),
    ]


def test_capacity_metrics_counts_all_modalities_and_preserves_retired_state():
    multi = replace(SPACE, modalities=("image", "text"))
    retired = replace(
        SPACE,
        space_id="old",
        model_name="/models/old",
        legacy_names=(),
        dimension=8,
        status="retired",
    )
    conn = _Connection(
        [
            [
                ("/models/me5b", "text", 3),
                ("/models/me5b", "image", 4),
                ("intfloat/multilingual-e5-base", "text", 2),
                ("me5b", "image", 1),
                ("/models/old", "text", 7),
            ],
            [("hnsw_me5b", False, 8192)],
        ]
    )

    assert embedding_space_index.capacity_metrics(conn, [multi, retired]) == [
        {
            "space_id": "me5b",
            "vector_count": 10,
            "dimension": 768,
            "index_name": "hnsw_me5b",
            "index_present": True,
            "index_valid": False,
            "index_size_bytes": 8192,
        },
        {
            "space_id": "old",
            "vector_count": 7,
            "dimension": 8,
            "index_name": "hnsw_old",
            "index_present": False,
            "index_valid": None,
            "index_size_bytes": None,
        },
    ]
    assert len(conn.executed) == 2
