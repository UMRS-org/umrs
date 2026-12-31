"""Writer-space admission tests for the node-embedding maintenance backfill."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest
from umrs.knowledge import node_embedding_backfill as backfill
from umrs.knowledge.embedding_space_site import site_embedding_spaces
from umrs.knowledge.embedding_spaces import (
    CODE_MODALITY,
    EmbeddingSpace,
    EmbeddingSpaceError,
    UnregisteredEmbeddingModel,
)


class _Cursor:
    def __init__(self, query_results: list[list[tuple[Any, ...]]] | None = None) -> None:
        self.executions: list[tuple[str, Any]] = []
        self._query_results = iter(query_results or [])
        self._result: list[tuple[Any, ...]] = []

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executions.append((sql, params))
        if sql.lstrip().startswith("SELECT"):
            self._result = next(self._query_results)

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._result


class _Connection:
    def __init__(self, query_results: list[list[tuple[Any, ...]]] | None = None) -> None:
        self.cur = _Cursor(query_results)
        self.commits = 0
        self.rollbacks = 0

    def cursor(self) -> _Cursor:
        return self.cur

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class _Pool:
    def __init__(self, query_results: list[list[tuple[Any, ...]]] | None = None) -> None:
        self.conn = _Connection(query_results)
        self.returned: list[_Connection] = []

    def getconn(self) -> _Connection:
        return self.conn

    def putconn(self, conn: _Connection) -> None:
        self.returned.append(conn)


def _row(node_id: str, model_name: str = "registered/model") -> dict[str, Any]:
    return {
        "node_id": node_id,
        "model_name": model_name,
        "dimension": 3,
        "embedding": "[0.1,0.2,0.3]",
        "md5": f"hash-{node_id}",
    }


def test_plan_backfill_keeps_every_model_for_a_chunk_hash() -> None:
    pool = _Pool(
        [
            [
                ("node-1", "project-1", "shared-hash"),
                ("node-without-vector", "project-1", "missing-hash"),
            ],
            [
                ("shared-hash", "registered/model-a", [0.1, 0.2, 0.3]),
                ("shared-hash", "registered/model-b", "[0.4,0.5]"),
                ("shared-hash", "registered/model-a", [9.0, 9.0, 9.0]),
            ],
        ]
    )

    plan = backfill.plan_backfill(pool, ["vector_xp_text_1"])

    assert plan == [
        {
            "node_id": "node-1",
            "project_id": "project-1",
            "model_name": "registered/model-a",
            "dimension": 3,
            "embedding": "[0.1,0.2,0.3]",
            "md5": "shared-hash",
        },
        {
            "node_id": "node-1",
            "project_id": "project-1",
            "model_name": "registered/model-b",
            "dimension": 2,
            "embedding": "[0.4,0.5]",
            "md5": "shared-hash",
        },
    ]
    assert all(sql.lstrip().startswith("SELECT") for sql, _ in pool.conn.cur.executions)
    assert pool.returned == [pool.conn]


def _assert_text_upserts(
    first_application: list[tuple[str, Any]], executions: list[tuple[str, Any]]
) -> None:
    assert [
        (params["node_id"], params["model_name"], params["modality"])
        for _, params in first_application
    ] == [
        ("node-1", "registered/model-a", "text"),
        ("node-1", "registered/model-b", "text"),
    ]
    assert all("ON CONFLICT (node_id, model_name) DO UPDATE" in sql for sql, _ in executions)


def test_apply_backfill_writes_every_model_and_repeats_idempotently(monkeypatch) -> None:
    plan_pool = _Pool(
        [
            [
                ("node-1", "project-1", "shared-hash"),
                ("node-without-vector", "project-1", "missing-hash"),
            ],
            [
                ("shared-hash", "registered/model-a", [0.1, 0.2, 0.3]),
                ("shared-hash", "registered/model-b", "[0.4,0.5]"),
                ("shared-hash", "registered/model-a", [9.0, 9.0, 9.0]),
            ],
        ]
    )
    plan = backfill.plan_backfill(plan_pool, ["vector_xp_text_1"])
    assert [(row["node_id"], row["model_name"]) for row in plan] == [
        ("node-1", "registered/model-a"),
        ("node-1", "registered/model-b"),
    ]

    pool = _Pool()
    admitted_models: list[str] = []
    dimensions = {"registered/model-a": 3, "registered/model-b": 2}

    def admit_space(
        conn: Any, model_name: str, *, site_spaces: Any, modality: str
    ) -> EmbeddingSpace:
        assert conn is pool.conn
        assert site_spaces is site_embedding_spaces
        assert modality == "text"
        admitted_models.append(model_name)
        return EmbeddingSpace(
            space_id=f"test_{model_name.rsplit('/', 1)[-1]}",
            model_name=model_name,
            dimension=dimensions[model_name],
            modalities=("image", "text"),
        )

    monkeypatch.setattr(backfill, "require_writer_space_sync", admit_space, raising=False)

    assert backfill.apply_backfill(pool, plan) == 2
    first_application = [(sql, dict(params)) for sql, params in pool.conn.cur.executions]
    assert backfill.apply_backfill(pool, plan) == 2

    assert admitted_models == [
        "registered/model-a",
        "registered/model-b",
        "registered/model-a",
        "registered/model-b",
    ]
    assert pool.conn.cur.executions == first_application + first_application
    _assert_text_upserts(first_application, pool.conn.cur.executions)
    assert (pool.conn.commits, pool.conn.rollbacks, pool.returned) == (
        2,
        0,
        [pool.conn, pool.conn],
    )


def test_apply_backfill_refuses_unregistered_model_before_writing(monkeypatch) -> None:
    pool = _Pool()
    guard_calls: list[tuple[Any, str, Any, str]] = []

    def require_space(conn: Any, model_name: str, *, site_spaces: Any, modality: str) -> None:
        guard_calls.append((conn, model_name, site_spaces, modality))
        if model_name == "unregistered/model":
            raise UnregisteredEmbeddingModel(model_name)

    monkeypatch.setattr(backfill, "require_writer_space_sync", require_space, raising=False)
    plan = [
        _row("node-1"),
        _row("node-2", "unregistered/model"),
        _row("node-3"),
    ]

    with pytest.raises(UnregisteredEmbeddingModel) as err:
        backfill.apply_backfill(pool, plan)

    assert err.value.model_name == "unregistered/model"
    assert guard_calls == [
        (pool.conn, "registered/model", site_embedding_spaces, "text"),
        (pool.conn, "unregistered/model", site_embedding_spaces, "text"),
    ]
    assert pool.conn.cur.executions == []
    assert pool.returned == [pool.conn]


def test_apply_backfill_registered_model_keeps_planned_upserts(monkeypatch) -> None:
    pool = _Pool()
    guard_calls: list[str] = []

    def require_space(
        conn: Any, model_name: str, *, site_spaces: Any, modality: str
    ) -> EmbeddingSpace:
        assert conn is pool.conn
        assert site_spaces is site_embedding_spaces
        assert modality == "text"
        guard_calls.append(model_name)
        return EmbeddingSpace(space_id="test_text", model_name=model_name, dimension=3)

    monkeypatch.setattr(backfill, "require_writer_space_sync", require_space, raising=False)
    plan = [_row("node-1"), _row("node-2")]

    written = backfill.apply_backfill(pool, plan)

    assert written == 2
    assert guard_calls == ["registered/model"]
    assert [params for _, params in pool.conn.cur.executions] == [
        {**row, "modality": "text"} for row in plan
    ]
    assert all(
        "ON CONFLICT (node_id, model_name) DO UPDATE" in sql for sql, _ in pool.conn.cur.executions
    )
    assert pool.returned == [pool.conn]


def test_apply_backfill_refuses_modality_mismatch_before_writing(monkeypatch) -> None:
    pool = _Pool()

    def refuse_modality(conn: Any, model_name: str, *, site_spaces: Any, modality: str) -> None:
        raise EmbeddingSpaceError(CODE_MODALITY, f"{model_name} does not accept {modality}")

    monkeypatch.setattr(backfill, "require_writer_space_sync", refuse_modality, raising=False)

    with pytest.raises(EmbeddingSpaceError) as err:
        backfill.apply_backfill(pool, [_row("node-1")])

    assert err.value.code == CODE_MODALITY
    assert pool.conn.cur.executions == []
    assert pool.returned == [pool.conn]


@pytest.mark.parametrize(
    ("declared_modalities", "requested_modality"),
    [(("image",), "image"), (("image", "text"), "text")],
)
def test_apply_backfill_stamps_resolved_modality(
    monkeypatch, declared_modalities, requested_modality
) -> None:
    pool = _Pool()
    image_space = EmbeddingSpace(
        space_id="test_image",
        model_name="registered/model",
        dimension=3,
        modalities=declared_modalities,
    )

    def admit_space(conn: Any, model_name: str, *, site_spaces: Any, modality: str):
        assert modality == requested_modality
        return image_space

    monkeypatch.setattr(backfill, "require_writer_space_sync", admit_space, raising=False)

    assert backfill.apply_backfill(pool, [_row("node-1")], modality=requested_modality) == 1

    sql, params = pool.conn.cur.executions[0]
    assert "modality" in sql
    assert params["modality"] == requested_modality


def test_cli_forwards_requested_modality(monkeypatch) -> None:
    pool = Mock()
    planned_rows = [_row("node-1")]
    plan = Mock(return_value=planned_rows)
    apply = Mock(return_value=1)
    monkeypatch.setattr(backfill, "_build_pool", lambda _dsn: pool)
    monkeypatch.setattr(backfill, "plan_backfill", plan)
    monkeypatch.setattr(backfill, "apply_backfill", apply)

    assert (
        backfill.main(
            [
                "--dsn",
                "test-dsn",
                "--tables",
                "vector_xp_text_1",
                "--apply",
                "--modality",
                "image",
            ]
        )
        == 0
    )

    plan.assert_called_once_with(pool, ["vector_xp_text_1"], project_id=None, modality="image")
    apply.assert_called_once_with(pool, planned_rows, batch_size=500, modality="image")


def test_cli_defaults_to_text_modality(monkeypatch) -> None:
    pool = Mock()
    planned_rows = [_row("node-1")]
    plan = Mock(return_value=planned_rows)
    apply = Mock(return_value=1)
    monkeypatch.setattr(backfill, "_build_pool", lambda _dsn: pool)
    monkeypatch.setattr(backfill, "plan_backfill", plan)
    monkeypatch.setattr(backfill, "apply_backfill", apply)

    assert backfill.main(["--dsn", "test-dsn", "--tables", "vector_xp_text_1", "--apply"]) == 0

    plan.assert_called_once_with(pool, ["vector_xp_text_1"], project_id=None, modality="text")
    apply.assert_called_once_with(pool, planned_rows, batch_size=500, modality="text")
