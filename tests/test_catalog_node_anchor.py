"""Catalog objects anchor only to knowledge nodes in the same project."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from umrs.data_catalog.pg_store import CatalogMetaStore

_PROJECT = "project-a"
_OTHER_PROJECT = "project-b"
_KEY = "project-a/images/cells.png"
_NODE = "catalog-asset-existing"
_OTHER_NODE = "catalog-asset-foreign"
_ANCHOR_STATEMENT = (
    "UPDATE catalog_objects AS object SET node_id = %s "
    "WHERE object.project_id = %s AND object.s3_key = %s "
    "AND EXISTS ( SELECT 1 FROM knowledge_nodes AS node "
    "WHERE node.node_id = %s AND node.project_id = object.project_id AND TRUE )"
)


def _object_row(project_id: str, s3_key: str) -> dict[str, Any]:
    return {
        "project_id": project_id,
        "s3_key": s3_key,
        "owner": "owner-a",
        "acl_scope": project_id,
        "summary": "legacy metadata",
        "tags": ["keep"],
        "state": "ready",
        "node_id": None,
    }


class _Cursor:
    def __init__(self, pool: _Pool) -> None:
        self.pool = pool
        self.rowcount = 0

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        statement = " ".join(sql.split())
        assert statement == _ANCHOR_STATEMENT
        self.pool.statements.append((statement, params))
        node_id, project_id, s3_key, exists_node_id = params
        assert node_id == exists_node_id
        row = self.pool.objects.get((project_id, s3_key))
        if row is None or (node_id, project_id) not in self.pool.knowledge_nodes:
            self.rowcount = 0
        else:
            row["node_id"] = node_id
            self.rowcount = 1
        self.pool.rowcounts.append(self.rowcount)


class _Connection:
    def __init__(self, pool: _Pool) -> None:
        self.pool = pool

    def cursor(self) -> _Cursor:
        return _Cursor(self.pool)

    def commit(self) -> None:
        self.pool.commits += 1

    def rollback(self) -> None:
        self.pool.rollbacks += 1


class _Pool:
    def __init__(self) -> None:
        self.objects = {
            (_PROJECT, _KEY): _object_row(_PROJECT, _KEY),
            (_OTHER_PROJECT, _KEY): _object_row(_OTHER_PROJECT, _KEY),
        }
        self.knowledge_nodes = {(_NODE, _PROJECT), (_OTHER_NODE, _OTHER_PROJECT)}
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.rowcounts: list[int] = []
        self.commits = 0
        self.rollbacks = 0
        self.connection = _Connection(self)

    def getconn(self) -> _Connection:
        return self.connection

    def putconn(self, conn: _Connection) -> None:
        assert conn is self.connection


def _assert_successful_anchor(pool: _Pool, store: CatalogMetaStore) -> None:
    other_project_row = deepcopy(pool.objects[(_OTHER_PROJECT, _KEY)])

    store.anchor_node(_PROJECT, _KEY, _NODE)

    assert pool.objects[(_PROJECT, _KEY)] == {
        **_object_row(_PROJECT, _KEY),
        "node_id": _NODE,
    }
    assert pool.objects[(_OTHER_PROJECT, _KEY)] == other_project_row
    assert (pool.commits, pool.rollbacks) == (1, 0)


def _assert_refused_writes(pool: _Pool, store: CatalogMetaStore) -> None:
    other_project_row = deepcopy(pool.objects[(_OTHER_PROJECT, _KEY)])
    anchored_row = deepcopy(pool.objects[(_PROJECT, _KEY)])

    refused_writes = (
        (_PROJECT, "project-a/images/missing.png", _NODE),
        (_PROJECT, _KEY, "missing-node"),
        (_PROJECT, _KEY, _OTHER_NODE),
    )
    for project_id, s3_key, node_id in refused_writes:
        with pytest.raises(ValueError, match="does not exist"):
            store.anchor_node(project_id, s3_key, node_id)
        assert pool.objects[(_PROJECT, _KEY)] == anchored_row
        assert pool.objects[(_OTHER_PROJECT, _KEY)] == other_project_row

    assert (pool.commits, pool.rollbacks) == (1, len(refused_writes))


def _assert_invalid_arguments(pool: _Pool, store: CatalogMetaStore) -> None:
    statement_count = len(pool.statements)
    invalid_arguments = (
        ("  ", _KEY, _NODE),
        (_PROJECT, "", _NODE),
        (_PROJECT, _KEY, ""),
    )
    for project_id, s3_key, node_id in invalid_arguments:
        with pytest.raises(ValueError, match="required"):
            store.anchor_node(project_id, s3_key, node_id)

    assert len(pool.statements) == statement_count
    assert pool.rowcounts == [1, 0, 0, 0]
    assert (pool.commits, pool.rollbacks) == (1, 3)
    assert all(statement == _ANCHOR_STATEMENT for statement, _ in pool.statements)


def test_anchor_node_updates_only_in_project_object_anchor() -> None:
    pool = _Pool()
    store = CatalogMetaStore(pool)

    _assert_successful_anchor(pool, store)
    _assert_refused_writes(pool, store)
    _assert_invalid_arguments(pool, store)
