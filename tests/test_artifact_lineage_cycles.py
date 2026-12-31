"""Artifact lineage cycle checks using a fake borrowed connection."""

from __future__ import annotations

import uuid

import pytest
from umrs.artifact_registry.store import ArtifactStore


class _FakeCursor:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def execute(self, sql, params):
        normalized = " ".join(sql.split())
        self._conn.executed.append((normalized, params))
        if normalized.startswith("WITH RECURSIVE"):
            self._conn.set_reachability_result(params)
        elif normalized.startswith("INSERT INTO artifact_lineage"):
            self._conn.insert_edge(normalized, params)
        else:
            raise AssertionError(f"Unexpected SQL: {normalized}")

    def fetchone(self):
        return self._conn.reachability_result


class _FakeConnection:
    def __init__(self):
        self.edges = set()
        self.executed = []
        self.inserts = []
        self.commits = 0
        self.rollbacks = 0
        self.reachability_result = None

    def cursor(self):
        return _FakeCursor(self)

    def set_reachability_result(self, params):
        parent, child = params
        reachable = {parent}
        pending = [parent]
        while pending:
            current = pending.pop()
            for edge_child, edge_parent, _relation in self.edges:
                if edge_child == current and edge_parent not in reachable:
                    reachable.add(edge_parent)
                    pending.append(edge_parent)
        self.reachability_result = (1,) if child in reachable else None

    def insert_edge(self, sql, params):
        self.inserts.append(params)
        if params in self.edges and "ON CONFLICT DO NOTHING" not in sql:
            raise RuntimeError("duplicate lineage edge")
        self.edges.add(params)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _artifact_id(number):
    return str(uuid.UUID(int=number))


def _assert_rejected(store, conn, released, child, parent, *, inserts, rollbacks, calls):
    with pytest.raises(ValueError, match="would create a cycle"):
        store.add_lineage(uuid.UUID(child), uuid.UUID(parent))
    assert len(conn.inserts) == inserts
    assert conn.rollbacks == rollbacks
    assert released == [conn] * calls


def _assert_duplicate_insert(conn, released, expected):
    assert conn.inserts == expected
    assert conn.edges == set(expected)
    assert conn.commits == 3
    assert conn.rollbacks == 3
    assert released == [conn] * 6
    assert all(
        "ON CONFLICT DO NOTHING" in sql
        for sql, _params in conn.executed
        if sql.startswith("INSERT INTO artifact_lineage")
    )


def test_rejects_cycles_and_preserves_acyclic_edges():
    child = _artifact_id(1)
    parent = _artifact_id(2)
    grandparent = _artifact_id(3)
    relation = "derived_from"
    conn = _FakeConnection()
    released = []
    store = ArtifactStore(lambda: conn, conn_release=released.append)

    _assert_rejected(store, conn, released, child, child, inserts=0, rollbacks=1, calls=1)

    assert store.add_lineage(uuid.UUID(child), uuid.UUID(parent)) is None
    _assert_rejected(store, conn, released, parent, child, inserts=1, rollbacks=2, calls=3)

    store.add_lineage(uuid.UUID(parent), uuid.UUID(grandparent))
    _assert_rejected(
        store,
        conn,
        released,
        grandparent,
        child,
        inserts=2,
        rollbacks=3,
        calls=5,
    )
    assert conn.inserts == [
        (child, parent, relation),
        (parent, grandparent, relation),
    ]

    store.add_lineage(uuid.UUID(child), uuid.UUID(parent))
    _assert_duplicate_insert(
        conn,
        released,
        [
            (child, parent, relation),
            (parent, grandparent, relation),
            (child, parent, relation),
        ],
    )
