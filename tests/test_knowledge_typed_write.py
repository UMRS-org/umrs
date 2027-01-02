"""ADR-081 W2a typed writes through ``KnowledgeStore`` (KN-S7 acceptance).

Hermetic half (runs now): batch refusals, untyped writers keep the exact
pre-W2a statements, and the fallbacks when the database has no typed
columns or no seeded registry.

Composed half (the Postgres tests need a migrated database): undeclared
attr -> ``content.undeclared`` + gap; unknown relation -> ``r4:relatedTo``; enforce refuses the whole batch and
keeps ``graph_version``; legacy rows stay valid; the raw-SQL mint agrees with
``prepare_row``; the bundled seed applies offline.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import uuid
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from test_knowledge_claims import _claim, _FakeConnection, _seed_claim_nodes
from test_knowledge_claims import _Pool as _ClaimPool
from umrs.knowledge import rag_upload_mint as mint
from umrs.knowledge import store as store_mod
from umrs.knowledge import term_registry as reg
from umrs.knowledge import typed_write as tw
from umrs.knowledge.claim_store import Claim, ClaimError, ClaimStore
from umrs.knowledge.edge_typing import prepare_edge
from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.node_typing import prepare_row
from umrs.knowledge.ontologies import bundled_by_ref
from umrs.knowledge.ontologies.seed_sql import render_seed_sql
from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode, KnowledgeStore
from umrs.knowledge.term_closure import admitted_set, build_closure
from umrs.knowledge.term_types import (
    EdgeDraft,
    NodeDraft,
    OntologyViolationError,
    TypingContext,
)


@pytest.fixture(autouse=True)
def _fresh_probe_memos() -> Any:
    store_mod._typed_probes.clear()
    store_mod._search_text_probes.clear()
    yield
    store_mod._typed_probes.clear()
    store_mod._search_text_probes.clear()


class _ClaimWriteConnection(_FakeConnection):
    """A claim fake that also records typed node upserts and linkage reads."""

    def __init__(self) -> None:
        super().__init__()
        self.graphs[default_graph_id("project-a")] = "project-a"
        self.graphs["other-default"] = "project-a"
        self.typed = True
        self.node_rows: dict[str, dict[str, Any]] = {}
        self.node_writes = 0
        self.no_op = False
        self._saved_nodes: dict[str, dict[str, Any]] = {}

    def transaction(self) -> _ClaimWriteTransaction:
        return _ClaimWriteTransaction(self)

    async def fetchval(self, sql: str, *params: Any) -> Any:
        if sql == tw.TYPED_COLUMNS_PROBE_SQL:
            return self.typed
        return await super().fetchval(sql, *params)

    async def fetchrow(self, sql: str, *params: Any) -> dict[str, Any] | None:
        if "FROM knowledge_nodes AS n" in sql:
            return self._typed_linkage(sql, params)
        return await super().fetchrow(sql, *params)

    def _typed_linkage(
        self, sql: str, params: tuple[Any, ...]
    ) -> dict[str, Any] | None:
        project_id, graph_id, node_id = params[:3]
        node = self.node_rows.get(node_id)
        if node is None or self.graphs.get(graph_id) != project_id:
            return None
        if node["project_id"] != project_id:
            return None
        if "n.graph_id = ''" in sql:
            if graph_id != default_graph_id(project_id):
                raise AssertionError("legacy linkage used for a non-default graph")
            if node["graph_id"] not in {graph_id, ""}:
                return None
        elif node["graph_id"] != graph_id:
            return None
        return {"node_id": node_id}

    async def execute(self, sql: str, *params: Any) -> str:
        if sql.lstrip().startswith("INSERT INTO knowledge_nodes"):
            return self._upsert_typed_node(params)
        if "INSERT INTO knowledge_vocab_gaps" in sql:
            return "INSERT 0 1"
        return await super().execute(sql, *params)

    def _upsert_typed_node(self, params: tuple[Any, ...]) -> str:
        if self.no_op:
            return "INSERT 0 0"
        keys = (
            "node_id", "project_id", "label", "node_type", "content",
            "content_hash", "source_ir", "created_at", "updated_at", "graph_id",
            "status", "confidence", "node_class", "attrs", "natural_key", "search_text",
        )
        self.node_rows[params[0]] = dict(zip(keys, params, strict=True))
        self.node_writes += 1
        return "INSERT 0 1"


class _ClaimWriteTransaction:
    def __init__(self, connection: _ClaimWriteConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _ClaimWriteConnection:
        self.saved = (
            deepcopy(self.connection.rows),
            deepcopy(self.connection.node_rows),
            self.connection.node_writes,
        )
        return self.connection

    async def __aexit__(self, exc_type: Any, *_args: Any) -> bool:
        if exc_type is not None:
            rows, nodes, writes = self.saved
            self.connection.rows = rows
            self.connection.node_rows = nodes
            self.connection.node_writes = writes
            self.connection.rollbacks += 1
        else:
            self.connection.commits += 1
        return False


def _typed_claim_node(node_id: str, **attrs: Any) -> KnowledgeNode:
    values: dict[str, Any] = {
        "kind": "measurement",
        "subject": "sample-1",
        "property": "r4:temperature",
        "qualifier": "q-1",
        "value": 10,
        "unit": "K",
        "polarity": "positive",
        "statement": "sample-1 has temperature 10 K",
        "stated_at": "2026-01-01T00:00:00Z",
        "source_section": "results",
        "source_span": [4, 18],
        "method": "measurement",
        "lifecycle": "current",
        "evidence_refs": ["artifact-1"],
        "created_by": "alice",
    }
    values.update(attrs)
    return KnowledgeNode(
        node_id=node_id,
        project_id="project-a",
        graph_id="graph-a",
        label=node_id,
        node_type="concept",
        node_class="r4:Claim",
        attrs=values,
    )


def _typed_claim_cache() -> reg.SnapshotCache:
    cache = reg.SnapshotCache()
    cache.put(("project-a", "graph-a"), reg.bundled_snapshot(mode="warn"))
    cache.put(
        ("project-a", default_graph_id("project-a")),
        reg.bundled_snapshot(mode="warn"),
    )
    return cache


def _assert_linked_claim_fields(row: dict[str, Any]) -> None:
    assert row["claim_id"] == row["node_id"] == "claim-1"
    assert (row["project_id"], row["graph_id"]) == ("project-a", "graph-a")
    assert {key: row[key] for key in (
        "kind", "subject", "property", "qualifier", "value", "unit",
        "polarity", "statement", "source_section", "source_span", "method",
        "lifecycle", "evidence_refs", "created_by",
    )} == {
        "kind": "measurement", "subject": "sample-1", "property": "r4:temperature",
        "qualifier": "q-1", "value": 10, "unit": "K", "polarity": "positive",
        "statement": "sample-1 has temperature 10 K", "source_section": "results",
        "source_span": [4, 18], "method": "measurement", "lifecycle": "current",
        "evidence_refs": ["artifact-1"], "created_by": "alice",
    }
    assert row["stated_at"] == datetime(2026, 1, 1, tzinfo=timezone.utc)


def _assert_linked_subclass(db: _ClaimWriteConnection) -> None:
    row = db.rows["finding-1"]
    assert row["kind"] == "r4:Finding"
    assert row["node_id"] == "finding-1"
    assert row["project_id"] == "project-a"
    assert row["graph_id"] == "graph-a"


def test_typed_claim_node_creates_linked_claim() -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        cache = _typed_claim_cache()
        first = _typed_claim_node("claim-1")
        assert await tw.write_typed_node(db, cache, first, writer="test") is True
        _assert_linked_claim_fields(db.rows["claim-1"])

        subclass = _typed_claim_node("finding-1", subject="sample-2", kind="")
        subclass = KnowledgeNode(**{**subclass.__dict__, "node_class": "r4:Finding"})
        assert await tw.write_typed_node(db, cache, subclass, writer="test") is True
        _assert_linked_subclass(db)
        assert db.node_writes == 2

        ordinary = _node(
            node_id="ordinary-1", project_id="project-a", graph_id="graph-a",
            node_class="r4:Concept",
        )
        assert await tw.write_typed_node(db, cache, ordinary, writer="test") is True
        assert "ordinary-1" not in db.rows
        assert db.node_writes == 3

    asyncio.run(run())


def _research_finding_node() -> tuple[KnowledgeNode, str, datetime]:
    from umrs.knowledge.finding_ingest import InMemoryFindingSink, mint_iteration
    from umrs.knowledge.loop import LoopIteration, ResearchLoop

    from umrs_protocol.research import EvidenceRef, EvidenceSource, Finding

    statement = "Batch-3 yield was 85% at 4.21."
    completed_at = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
    loop = ResearchLoop(loop_id="loop-1", project_id="project-a")
    iteration = LoopIteration(
        iteration_id="iteration-1",
        loop_id=loop.loop_id,
        iteration_number=1,
        status="completed",
        started_at="2026-01-02T03:00:00+00:00",
        completed_at=completed_at.isoformat(),
        findings=[
            Finding(
                finding_id="finding-1",
                hypothesis_id="hypothesis-1",
                statement=statement,
                evidence_refs=[
                    EvidenceRef(
                        source=EvidenceSource.WORKFLOW_OUTPUT,
                        artifact_id="artifact-1",
                    )
                ],
            )
        ],
    )
    sink = InMemoryFindingSink()
    outcome = mint_iteration(loop, iteration, sink=sink)
    assert outcome.errors == []
    return KnowledgeNode(**sink.nodes["finding-1"]), statement, completed_at


def test_research_finding_lineage_creates_linked_claim() -> None:
    async def run() -> None:
        node, statement, completed_at = _research_finding_node()
        db = _ClaimWriteConnection()
        cache = _typed_claim_cache()
        assert await tw.write_typed_node(db, cache, node, writer="test") is True
        row = db.rows["finding-1"]
        assert row["subject"] == "hypothesis-1"
        assert row["property"] == "r4:states"
        assert row["qualifier"] == hashlib.sha1(
            statement.encode(), usedforsecurity=False
        ).hexdigest()[:12]
        assert row["statement"] == statement
        assert row["stated_at"] == completed_at
        assert row["lifecycle"] == "candidate"
        assert row["evidence_refs"] == ["artifact-1"]

    asyncio.run(run())


def test_typed_claim_aliases_dates_and_legacy_default_graph() -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        cache = _typed_claim_cache()
        canonical = _typed_claim_node("canonical", subject="canonical-subject")
        attrs = dict(canonical.attrs)
        attrs["r4:statedAt"] = attrs.pop("stated_at")
        canonical = KnowledgeNode(**{**canonical.__dict__, "attrs": attrs})
        await tw.write_typed_node(db, cache, canonical, writer="test")
        assert db.rows["canonical"]["stated_at"] == datetime(
            2026, 1, 1, tzinfo=timezone.utc
        )

        alias = _typed_claim_node("alias", subject="alias-subject", stated_at="2026-01-02")
        await tw.write_typed_node(db, cache, alias, writer="test")
        assert db.rows["alias"]["stated_at"] == datetime(2026, 1, 2, tzinfo=timezone.utc)

        aware = datetime(2026, 1, 3, 12, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        aware_node = _typed_claim_node("aware", subject="aware-subject", stated_at=aware)
        await tw.write_typed_node(db, cache, aware_node, writer="test")
        assert db.rows["aware"]["stated_at"] == aware
        json.dumps(db.node_rows["aware"]["content"])
        json.dumps(db.node_rows["aware"]["attrs"])
        assert db.node_rows["aware"]["content"]["undeclared"]["stated_at"] == aware.isoformat()

        legacy = _typed_claim_node("legacy", subject="legacy-subject")
        legacy = KnowledgeNode(**{**legacy.__dict__, "graph_id": ""})
        await tw.write_typed_node(db, cache, legacy, writer="test")
        assert db.node_rows["legacy"]["graph_id"] == ""
        assert db.rows["legacy"]["graph_id"] == default_graph_id("project-a")

    asyncio.run(run())


@pytest.mark.parametrize(
    "stated_at",
    [
        "2026-01-04T12:00:00+02:00",
        datetime(2026, 1, 4, 12, tzinfo=timezone(timedelta(hours=2))),
    ],
)
@pytest.mark.parametrize("attribute", ["r4:statedAt", "stated_at"])
def test_typed_claim_enforce_mode_accepts_datetime_stated_at(
    stated_at: Any, attribute: str
) -> None:
    async def run() -> None:
        aware = datetime(2026, 1, 4, 12, tzinfo=timezone(timedelta(hours=2)))
        db = _ClaimWriteConnection()
        cache = reg.SnapshotCache()
        cache.put(("project-a", "graph-a"), reg.bundled_snapshot(mode="enforce"))
        node = KnowledgeNode(
            node_id="enforced-aware",
            project_id="project-a",
            graph_id="graph-a",
            label="enforced-aware",
            node_type="concept",
            node_class="r4:Claim",
            attrs={attribute: stated_at},
            content={
                "undeclared": {
                    "subject": "sample-enforced",
                    "property": "r4:temperature",
                }
            },
        )
        assert await tw.write_typed_node(db, cache, node, writer="test") is True
        assert db.rows["enforced-aware"]["stated_at"] == aware
        json.dumps(db.node_rows["enforced-aware"]["attrs"])
        json.dumps(db.node_rows["enforced-aware"]["content"])

    asyncio.run(run())


def test_research_finding_lineage_preserves_enforce_mode() -> None:
    async def run() -> None:
        node, _statement, completed_at = _research_finding_node()
        db = _ClaimWriteConnection()
        cache = reg.SnapshotCache()
        cache.put(
            ("project-a", default_graph_id("project-a")),
            reg.bundled_snapshot(mode="enforce"),
        )
        assert await tw.write_typed_node(db, cache, node, writer="test") is True
        assert db.rows["finding-1"]["stated_at"] == completed_at
        assert db.node_rows["finding-1"]["attrs"] == {}

    asyncio.run(run())


def test_typed_claim_no_op_node_write_does_not_create_claim() -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        db.no_op = True
        cache = _typed_claim_cache()
        assert await tw.write_typed_node(
            db, cache, _typed_claim_node("no-op"), writer="test"
        ) is False
        assert not db.rows
        assert not db.node_rows

    asyncio.run(run())


def test_typed_claim_repeated_upsert_is_idempotent() -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        cache = _typed_claim_cache()
        node = _typed_claim_node("repeat")
        assert await tw.write_typed_node(db, cache, node, writer="test") is True
        first = deepcopy(db.rows["repeat"])
        assert await tw.write_typed_node(db, cache, node, writer="test") is True
        assert db.rows["repeat"] == first
        assert db.node_writes == 2

    asyncio.run(run())


@pytest.mark.parametrize(
    ("attrs", "match"),
    [
        ({"subject": ""}, "subject"),
        ({"property": ""}, "property"),
        ({"stated_at": None}, "stated_at"),
        ({"evidence_refs": "artifact-1"}, "evidence_refs"),
        ({"evidence_refs": ["ok", ""]}, "evidence_refs"),
        ({"lifecycle": "superseded"}, "transition"),
        ({"lifecycle": "retracted"}, "transition"),
        ({"superseded_by": "old"}, "history"),
        ({"revision_of": "old"}, "history"),
    ],
)
def test_typed_claim_rejects_invalid_fields_before_commit(attrs, match) -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        with pytest.raises((ValueError, TypeError), match=match):
            async with db.transaction():
                await tw.write_typed_node(
                    db, _typed_claim_cache(), _typed_claim_node("bad", **attrs), writer="test"
                )
        assert not db.rows and not db.node_rows and db.node_writes == 0

    asyncio.run(run())


def test_typed_claim_rejects_cross_project_and_non_default_legacy_graph() -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        db.node_rows["foreign"] = {"project_id": "project-b", "graph_id": "graph-b"}
        with pytest.raises(ClaimError):
            await ClaimStore(conn=db).create_claim(
                _claim("foreign-claim", node_id="foreign")
            )
        assert "foreign-claim" not in db.rows

        # A non-default claim graph cannot use the empty-node compatibility path.
        db.node_rows["non-default"] = {"project_id": "project-a", "graph_id": ""}
        with pytest.raises(ClaimError):
            await ClaimStore(conn=db).create_claim(
                _claim("non-default-claim", graph_id="other-default", node_id="non-default")
            )
        assert "non-default-claim" not in db.rows

    asyncio.run(run())


def test_public_typed_claim_write_commits_and_rolls_back_together() -> None:
    async def run() -> None:
        db = _ClaimWriteConnection()
        store = KnowledgeStore(_ClaimPool(db))
        store._snapshots = _typed_claim_cache()
        assert await store.upsert_node(
            _typed_claim_node("public-claim"), writer="test"
        ) is True
        assert db.commits == 1
        assert {"public-claim"} == set(db.rows)
        assert {"public-claim"} == set(db.node_rows)

        db.graphs.pop("graph-a")
        with pytest.raises(ClaimError):
            await store.upsert_node(_typed_claim_node("rolled-back"), writer="test")
        assert db.rollbacks == 1
        assert "rolled-back" not in db.rows
        assert "rolled-back" not in db.node_rows

    asyncio.run(run())


def _endpoint_in_scope(
    node_id: str,
    project: str,
    graph: str,
    wanted: list[str],
    project_id: str,
    graph_id: str | None,
    include_legacy: bool,
) -> bool:
    if node_id not in wanted or project != project_id:
        return False
    if graph_id is None:
        return True
    return graph == graph_id or (graph == "" and include_legacy)


class _Conn:
    """Records writes; answers the typed-column probe and the registry reads."""

    def __init__(
        self,
        typed: bool,
        seeded: bool,
        *,
        nodes: tuple[tuple[str, str, str, str | None], ...] = (),
    ) -> None:
        self.typed, self.seeded = typed, seeded
        self.nodes = nodes
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.fetched: list[tuple[Any, ...]] = []

    async def fetchval(self, sql: str, *_a: Any) -> Any:
        if sql == tw.TYPED_COLUMNS_PROBE_SQL:
            return self.typed
        if sql == reg._SEEDED_SQL:
            return self.seeded
        raise AssertionError(f"unexpected read: {sql[:80]}")

    async def fetchrow(self, sql: str, *_a: Any) -> Any:
        assert sql == reg._GRAPH_SQL, sql[:80]
        return None

    async def fetch(self, sql: str, *params: Any) -> list[dict[str, str | None]]:
        assert sql == tw.NODE_CLASSES_SQL, sql[:80]
        self.fetched.append(params)
        wanted, project_id = params[:2]
        graph_id = params[2] if len(params) >= 3 else None
        include_legacy = params[3] if len(params) >= 4 else False
        return [
            {"node_id": node_id, "node_class": node_class}
            for node_id, project, graph, node_class in self.nodes
            if _endpoint_in_scope(
                node_id,
                project,
                graph,
                wanted,
                project_id,
                graph_id,
                include_legacy,
            )
        ]

    async def execute(self, sql: str, *params: Any) -> str:
        self.executed.append((sql, params))
        return "INSERT 0 1"

    @contextlib.asynccontextmanager
    async def transaction(self) -> Any:
        yield self


class _Pool:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    @contextlib.asynccontextmanager
    async def acquire(self) -> Any:
        yield self.conn


def _node(**kw: Any) -> KnowledgeNode:
    base: dict[str, Any] = {
        "node_id": "n-1",
        "project_id": "p",
        "label": "img",
        "node_type": "file",
    }
    return KnowledgeNode(**{**base, **kw})


def _edge(**kw: Any) -> KnowledgeEdge:
    base: dict[str, Any] = {
        "edge_id": "e-1",
        "project_id": "p",
        "source_id": "a",
        "target_id": "b",
        "relation_type": "frobs",
    }
    return KnowledgeEdge(**{**base, **kw})


def _batch(**kw: Any) -> tw.WriteBatch:
    base: dict[str, Any] = {
        "graph_id": "g",
        "project_id": "p",
        "writer": "w",
        "origin_actor": "agent",
    }
    return tw.WriteBatch(**{**base, **kw})


def _store_with_registry(
    conn: _Conn, *, mode: str = "enforce", graph_id: str = "g"
) -> KnowledgeStore:
    store = KnowledgeStore(_Pool(conn))
    store._snapshots.put(("p", graph_id), reg.bundled_snapshot(mode=mode))
    return store


# ── hermetic ─────────────────────────────────────────────────────────────────


class _CountingClaimPool(_ClaimPool):
    def __init__(self, connection: _FakeConnection) -> None:
        super().__init__(connection)
        self.acquisitions = 0

    def acquire(self) -> Any:
        self.acquisitions += 1
        return super().acquire()


async def _exercise_claim_store(store: ClaimStore) -> None:
    predecessor = await _exercise_claim_create_transition(store)
    await _exercise_claim_supersede_retract(store, predecessor)


async def _exercise_claim_create_transition(store: ClaimStore) -> Claim:
    created = await store.create(_claim("claim-1", lifecycle="candidate"))
    assert created.lifecycle == "candidate"
    assert await store.read_claim("project-a", "claim-1") == created

    activated = await store.transition_claim("project-a", "claim-1", "current")
    assert activated.lifecycle == "current"
    current = await store.current_claim(
        "project-a", "graph-a", "sample-1", "r4:temperature"
    )
    assert current == activated
    assert await store.list_claims("project-a", "graph-a") == [activated]
    return activated


async def _exercise_claim_supersede_retract(store: ClaimStore, predecessor: Claim) -> None:
    replacement = await store.supersede(
        "project-a", "claim-1", _claim("claim-2", value=11)
    )
    assert replacement.revision_of == "claim-1"
    predecessor = await store.get_claim("project-a", "claim-1")
    assert predecessor is not None
    assert predecessor.lifecycle == "superseded"
    assert predecessor.superseded_by == "claim-2"

    retracted = await store.retract("project-a", "claim-2")
    assert retracted.lifecycle == "retracted"


def test_connection_bound_claim_store_uses_caller_transaction() -> None:
    async def run() -> None:
        connection = _FakeConnection()
        _seed_claim_nodes(connection)
        store = ClaimStore(conn=connection)
        assert store._pool is None  # No pool exists to acquire on the bound path.

        async with connection.transaction():
            await _exercise_claim_store(store)
            assert connection.commits == 0
            assert connection.rollbacks == 0
        assert connection.commits == 1

        with pytest.raises(RuntimeError, match="caller rollback"):
            async with connection.transaction():
                await store.create_claim(_claim("claim-3", lifecycle="candidate"))
                raise RuntimeError("caller rollback")
        assert await store.get_claim("project-a", "claim-3") is None
        assert connection.commits == 1
        assert connection.rollbacks == 1

        with pytest.raises(ValueError, match="exactly one"):
            ClaimStore()
        with pytest.raises(ValueError, match="exactly one"):
            ClaimStore(_ClaimPool(connection), conn=connection)

    asyncio.run(run())


def test_pool_bound_claim_store_transaction_regression() -> None:
    async def run() -> None:
        connection = _FakeConnection()
        _seed_claim_nodes(connection)
        pool = _CountingClaimPool(connection)
        await _exercise_claim_store(ClaimStore(pool))
        assert pool.acquisitions == 8
        assert connection.commits == 4
        assert connection.rollbacks == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    ("batch", "needle"),
    [
        (_batch(origin_actor="loop"), "loop"),
        (_batch(graph_id=""), "graph_id"),
        (_batch(nodes=(_node(project_id="q"),)), "n-1"),
        (_batch(nodes=(_node(graph_id="other"),)), "n-1"),
        (_batch(edges=(_edge(project_id="q"),)), "e-1"),
    ],
)
def test_malformed_batch_is_refused_before_any_read(batch, needle):
    conn = _Conn(typed=True, seeded=True)
    with pytest.raises(ValueError, match=needle):
        asyncio.run(KnowledgeStore(_Pool(conn)).upsert_typed(batch))
    assert conn.executed == []


@pytest.mark.parametrize(
    "contents",
    [
        ({"text": "same"}, {"text": "same"}),
        ({"text": "first"}, {"text": "second"}),
        ({"text": "second"}, {"text": "first"}),
    ],
    ids=["identical", "differing", "differing-reversed"],
)
def test_duplicate_row_identity_rejects_repeated_node_id_before_database(contents):
    conn = _Conn(typed=True, seeded=True)
    batch = _batch(
        nodes=[
            _node(node_id="n-duplicate", content=content) for content in contents
        ]
    )
    with pytest.raises(ValueError, match="n-duplicate"):
        asyncio.run(KnowledgeStore(_Pool(conn)).upsert_typed(batch))
    assert conn.executed == []
    assert conn.fetched == []


@pytest.mark.parametrize(
    "contents",
    [
        ({"text": "same"}, {"text": "same"}),
        ({"text": "first"}, {"text": "second"}),
        ({"text": "second"}, {"text": "first"}),
    ],
    ids=["identical", "differing", "differing-reversed"],
)
def test_duplicate_row_identity_rejects_repeated_edge_id_before_database(contents):
    conn = _Conn(typed=True, seeded=True)
    batch = _batch(
        edges=[
            _edge(edge_id="e-duplicate", content=content) for content in contents
        ]
    )
    with pytest.raises(ValueError, match="e-duplicate"):
        asyncio.run(KnowledgeStore(_Pool(conn)).upsert_typed(batch))
    assert conn.executed == []
    assert conn.fetched == []


def test_duplicate_row_identity_allows_distinct_node_and_edge_ids():
    tw.check_batch(
        _batch(
            nodes=[_node(node_id="n-1"), _node(node_id="n-2")],
            edges=[_edge(edge_id="e-1"), _edge(edge_id="e-2")],
        )
    )


def test_untyped_node_takes_the_legacy_statement_without_a_probe():
    conn = _Conn(typed=True, seeded=True)
    asyncio.run(KnowledgeStore(_Pool(conn)).upsert_node(_node()))
    assert [sql for sql, _ in conn.executed] == [store_mod._UPSERT_NODE_SQL]
    assert store_mod._typed_probes == {}


def test_untyped_edge_takes_the_legacy_statement():
    conn = _Conn(typed=True, seeded=True)
    asyncio.run(KnowledgeStore(_Pool(conn)).upsert_edge(_edge()))
    sql, params = conn.executed[0]
    assert "relation_class" not in sql and params[4] == "frobs"


def test_typed_node_without_0147_is_written_untyped_with_attrs_kept():
    conn = _Conn(typed=False, seeded=True)
    node = _node(node_class="image", attrs={"pixel_size": 1}, content={"kind": "image"})
    asyncio.run(KnowledgeStore(_Pool(conn)).upsert_node(node))
    sql, params = conn.executed[-1]
    assert sql == store_mod._UPSERT_NODE_SQL
    assert params[4] == {"kind": "image", "undeclared": {"pixel_size": 1}}


def test_typed_node_with_an_unseeded_registry_is_written_untyped():
    conn = _Conn(typed=True, seeded=False)
    asyncio.run(KnowledgeStore(_Pool(conn)).upsert_node(_node(node_class="image")))
    assert [sql for sql, _ in conn.executed] == [store_mod._UPSERT_NODE_SQL]


def test_typed_edge_with_an_unseeded_registry_is_written_untyped():
    conn = _Conn(typed=True, seeded=False)
    asyncio.run(KnowledgeStore(_Pool(conn)).upsert_edge(_edge(relation_class="r4:cites")))
    sql, _ = conn.executed[-1]
    assert sql.lstrip().startswith("INSERT INTO knowledge_edges") and "relation_class" not in sql


def test_batch_with_an_unseeded_registry_writes_untyped_rows_and_no_audit():
    conn = _Conn(typed=True, seeded=False)
    batch = _batch(nodes=(_node(node_class="image", attrs={"x": 1}),), edges=(_edge(),))
    result = asyncio.run(KnowledgeStore(_Pool(conn)).upsert_typed(batch))
    assert result is None
    sqls = [sql for sql, _ in conn.executed]
    assert sqls[0] == store_mod._UPSERT_NODE_SQL
    assert conn.executed[0][1][9] == "g"  # '' graph -> the batch graph
    assert not any("knowledge_write_batches" in s for s in sqls)


def _assert_no_insert_or_update(conn: _Conn) -> None:
    assert not any(
        sql.lstrip().upper().startswith(("INSERT", "UPDATE")) for sql, _ in conn.executed
    )


def test_typed_edge_rejects_endpoint_from_another_graph():
    assert "graph_id = $3" in tw.NODE_CLASSES_SQL
    conn = _Conn(
        typed=True,
        seeded=True,
        nodes=(
            ("n-source", "p", "g", "r4:Document"),
            ("n-target", "p", "g-other", "r4:Document"),
        ),
    )
    with pytest.raises(OntologyViolationError) as caught:
        asyncio.run(
            _store_with_registry(conn).upsert_edge(
                _edge(
                    graph_id="g",
                    source_id="n-source",
                    target_id="n-target",
                    relation_class="r4:relatedTo",
                )
            )
        )
    assert [v.code for v in caught.value.violations] == ["class_missing"]
    assert conn.fetched == [(["n-source", "n-target"], "p", "g", False)]
    _assert_no_insert_or_update(conn)


def test_typed_batch_rejects_cross_graph_endpoint():
    conn = _Conn(
        typed=True,
        seeded=True,
        nodes=(
            ("n-source", "p", "g", "r4:Document"),
            ("n-target", "p", "g-other", "r4:Document"),
            ("n-other", "p", "g-other", "r4:Document"),
        ),
    )
    batch = _batch(
        nodes=(_node(node_id="n-new", node_class="r4:Document"),),
        edges=(
            _edge(
                source_id="n-source",
                target_id="n-target",
                relation_class="r4:relatedTo",
            ),
            _edge(
                edge_id="e-2",
                source_id="n-source",
                target_id="n-other",
                relation_class="r4:relatedTo",
            ),
        ),
    )
    with pytest.raises(OntologyViolationError) as caught:
        asyncio.run(_store_with_registry(conn).upsert_typed(batch))
    assert [v.code for v in caught.value.violations] == ["class_missing", "class_missing"]
    assert conn.fetched == [(["n-other", "n-source", "n-target"], "p", "g", False)]
    _assert_no_insert_or_update(conn)


def test_typed_edge_rejects_cross_graph_endpoint_in_warn_mode():
    conn = _Conn(
        typed=True,
        seeded=True,
        nodes=(
            ("n-source", "p", "g", "r4:Document"),
            ("n-target", "p", "g-other", "r4:Document"),
        ),
    )
    with pytest.raises(OntologyViolationError) as caught:
        asyncio.run(
            _store_with_registry(conn, mode="warn").upsert_edge(
                _edge(
                    graph_id="g",
                    source_id="n-source",
                    target_id="n-target",
                    relation_class="r4:relatedTo",
                )
            )
        )
    assert [v.code for v in caught.value.violations] == ["class_missing"]
    assert conn.fetched == [(["n-source", "n-target"], "p", "g", False)]
    _assert_no_insert_or_update(conn)


def test_typed_edge_accepts_legacy_endpoints_in_the_default_graph():
    graph_id = tw.default_graph_id("p")
    conn = _Conn(
        typed=True,
        seeded=True,
        nodes=(
            ("n-source", "p", "", "r4:Document"),
            ("n-target", "p", "", "r4:Document"),
        ),
    )
    asyncio.run(
        _store_with_registry(conn, graph_id=graph_id).upsert_edge(
            _edge(
                graph_id="",
                source_id="n-source",
                target_id="n-target",
                relation_class="r4:relatedTo",
            )
        )
    )
    assert conn.fetched == [(["n-source", "n-target"], "p", graph_id, True)]
    assert len(conn.executed) == 1
    assert conn.executed[0][0].lstrip().startswith("INSERT INTO knowledge_edges")


@pytest.mark.parametrize("blank", ["", " \t"])
@pytest.mark.parametrize("endpoint", ["source_id", "target_id"])
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batch"])
def test_typed_edges_reject_blank_endpoint_ids(blank, endpoint, batched):
    graph_id = tw.default_graph_id("p")
    conn = _Conn(
        typed=True,
        seeded=True,
        nodes=(
            (blank, "p", "", None),
            ("n-source", "p", "", "r4:Document"),
            ("n-target", "p", "", "r4:Document"),
        ),
    )
    endpoint_ids = {"source_id": "n-source", "target_id": "n-target"}
    endpoint_ids[endpoint] = blank
    edge = _edge(graph_id="", relation_class="r4:relatedTo", **endpoint_ids)
    store = _store_with_registry(conn, graph_id=graph_id)

    with pytest.raises(OntologyViolationError) as caught:
        if batched:
            asyncio.run(store.upsert_typed(_batch(graph_id=graph_id, edges=(edge,))))
        else:
            asyncio.run(store.upsert_edge(edge))

    assert [v.code for v in caught.value.violations] == ["class_missing"]
    assert caught.value.violations[0].subject_id == "e-1"
    assert conn.fetched == []
    _assert_no_insert_or_update(conn)


# ── composed (bundled vocabulary + typing rules) ──────────────────────────────────────


def _core_ctx() -> TypingContext:
    return TypingContext.from_snapshot(reg.bundled_snapshot())


def test_bundled_core_context_resolves_legacy_slugs():
    ctx = _core_ctx()
    assert ctx.resolve("part_of", "relation").term_id == "r4:partOf"  # type: ignore[union-attr]
    assert ctx.resolve("document", "class").term_id == "r4:Document"  # type: ignore[union-attr]
    assert ctx.is_a("r4:Paper", "prov:Entity")


def test_raw_mint_classes_agree_with_prepare_row():
    ctx = _core_ctx()
    doc = prepare_row(ctx, NodeDraft("d", "file", mint.MINT_DOC_CLASS))
    chunk = prepare_row(ctx, NodeDraft("c", "entity", mint.MINT_CHUNK_CLASS))
    part = prepare_edge(
        ctx, EdgeDraft("e", "part_of"), source_class=chunk.node_class, target_class=doc.node_class
    )
    assert (doc.node_class, doc.node_type, doc.violations) == (mint.MINT_DOC_CLASS, "file", ())
    assert (chunk.node_class, chunk.node_type, chunk.violations) == (
        mint.MINT_CHUNK_CLASS,
        "entity",
        (),
    )
    assert (part.relation_class, part.violations) == (mint.MINT_PART_OF_RELATION, ())


def _pg_url() -> str | None:
    explicit = os.environ.get("UMRS_TEST_DB_URL")
    host = os.environ.get("POSTGRES_HOST")
    if explicit or not host:
        return explicit or None
    user = os.environ.get("POSTGRES_USER", "test")
    secret = os.environ.get("POSTGRES_PASSWORD", "test")
    port = os.environ.get("POSTGRES_PORT", "5432")
    name = os.environ.get("POSTGRES_DB", "umrs_test")
    return f"postgresql://{user}:{secret}@{host}:{port}/{name}"


needs_pg = pytest.mark.skipif(
    not _pg_url(), reason="needs UMRS_TEST_DB_URL or the CI job's POSTGRES_*"
)


def _seed_bundled(url: str) -> None:
    """Apply the bundled seed (idempotent), as the seed migration does."""
    import psycopg2

    docs = bundled_by_ref()
    terms = [t for d in docs.values() for t in d.terms]
    sql = render_seed_sql(
        list(docs.values()), build_closure(terms), {ref: admitted_set(ref, docs) for ref in docs}
    )
    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
    finally:
        conn.close()


async def _codecs(conn: Any) -> None:
    for typename in ("json", "jsonb"):
        await conn.set_type_codec(
            typename, encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
        )


async def _pool(url: str) -> Any:
    import asyncpg

    return await asyncpg.create_pool(url, min_size=1, max_size=2, init=_codecs)


async def _cleanup(pool: Any, project: str) -> None:
    for table in ("knowledge_edges", "knowledge_nodes"):
        await pool.execute(f"DELETE FROM {table} WHERE project_id = $1", project)
    await pool.execute("DELETE FROM knowledge_write_batches WHERE project_id = $1", project)
    await pool.execute("DELETE FROM knowledge_graphs WHERE project_id = $1", project)


async def _warn_batch(url: str, project: str) -> dict[str, Any]:
    pool = await _pool(url)
    graph = f"g-{project}"
    try:
        result = await KnowledgeStore(pool).upsert_typed(
            tw.WriteBatch(
                graph_id=graph,
                project_id=project,
                writer="test.kn_s7",
                origin_actor="agent",
                nodes=(
                    KnowledgeNode(
                        f"img-{project}",
                        project,
                        "frame",
                        "entity",
                        content={"kind": "image"},
                        node_class="image",
                        attrs={"pixel_size": 0.3, "colour": "red"},
                    ),
                    KnowledgeNode(
                        f"doc-{project}", project, "paper", "file", node_class="r4:Document"
                    ),
                ),
                edges=(
                    KnowledgeEdge(
                        f"e1-{project}", project, f"img-{project}", f"doc-{project}", "frobs"
                    ),
                    KnowledgeEdge(
                        f"e2-{project}", project, f"img-{project}", f"doc-{project}", "part_of"
                    ),
                ),
            )
        )
        nodes = {
            r["node_id"]: dict(r)
            for r in await pool.fetch(
                "SELECT node_id, node_class, node_type, attrs, content FROM knowledge_nodes "
                "WHERE project_id = $1",
                project,
            )
        }
        edges = {
            r["edge_id"]: dict(r)
            for r in await pool.fetch(
                "SELECT edge_id, relation_type, relation_class, content FROM knowledge_edges "
                "WHERE project_id = $1",
                project,
            )
        }
        gaps = {
            (r["kind"], r["value"])
            for r in await pool.fetch(
                "SELECT kind, value FROM knowledge_vocab_gaps WHERE graph_id = $1", graph
            )
        }
        batch = await pool.fetchrow(
            "SELECT origin_actor, counts FROM knowledge_write_batches WHERE batch_id = $1",
            result.batch_id if result else "",
        )
        return {"result": result, "nodes": nodes, "edges": edges, "gaps": gaps, "batch": batch}
    finally:
        await pool.execute("DELETE FROM knowledge_vocab_gaps WHERE graph_id = $1", graph)
        await _cleanup(pool, project)
        await pool.close()


@pytest.fixture(scope="module")
def warn_batch() -> dict[str, Any]:
    if not _pg_url():
        pytest.skip("needs UMRS_TEST_DB_URL or the CI job's POSTGRES_*")
    _seed_bundled(_pg_url() or "")
    project = f"p-kns7-{uuid.uuid4().hex[:8]}"
    return {**asyncio.run(_warn_batch(_pg_url() or "", project)), "project": project}


@needs_pg
def test_warn_batch_types_nodes_and_moves_undeclared_attrs(warn_batch):
    img = warn_batch["nodes"][f"img-{warn_batch['project']}"]
    assert (img["node_class"], img["node_type"]) == ("r4:Image", "file")
    assert img["attrs"] == {"r4:pixelSize": 0.3}
    assert img["content"] == {"kind": "image", "undeclared": {"colour": "red"}}


@needs_pg
def test_warn_batch_unknown_relation_falls_back_to_related_to(warn_batch):
    project = warn_batch["project"]
    unknown, part = warn_batch["edges"][f"e1-{project}"], warn_batch["edges"][f"e2-{project}"]
    assert (unknown["relation_class"], unknown["relation_type"]) == ("r4:relatedTo", "frobs")
    assert unknown["content"]["rel_raw"] == "frobs"
    assert part["relation_class"] == "r4:partOf"


@needs_pg
def test_warn_batch_counts_gaps_and_audits_the_actor(warn_batch):
    assert {("attribute", "colour"), ("relation", "frobs")} <= warn_batch["gaps"]
    assert warn_batch["batch"]["origin_actor"] == "agent"
    assert warn_batch["batch"]["counts"] == {"edges": 2, "nodes": 2}  # the pool decodes jsonb
    assert (warn_batch["result"].mode, warn_batch["result"].ontology_ref) == ("warn", "r4-core@2")


async def _enforce(url: str, project: str) -> dict[str, Any]:
    pool = await _pool(url)
    graph = f"g-{project}"
    store = KnowledgeStore(pool)
    try:
        await pool.execute(
            "INSERT INTO knowledge_graphs (graph_id, name, project_id, ontology_id, "
            "ontology_version, ontology_mode) VALUES ($1, $1, $2, 'r4-core', '2', 'enforce')",
            graph,
            project,
        )
        bad = tw.WriteBatch(
            graph,
            project,
            "test.kn_s7",
            "user",
            nodes=(
                KnowledgeNode(f"ok-{project}", project, "ok", "file", node_class="r4:Document"),
                KnowledgeNode(f"bad-{project}", project, "bad", "entity", node_class="ex:Nope"),
            ),
        )
        refused = None
        try:
            await store.upsert_typed(bad)
        except OntologyViolationError as exc:
            refused = exc
        written = await pool.fetchval(
            "SELECT count(*) FROM knowledge_nodes WHERE project_id = $1", project
        )
        version_after_refusal = await pool.fetchval(
            "SELECT graph_version FROM knowledge_graphs WHERE graph_id = $1", graph
        )
        await store.upsert_typed(
            tw.WriteBatch(
                graph,
                project,
                "test.kn_s7",
                "user",
                nodes=(
                    KnowledgeNode(f"ok-{project}", project, "ok", "file", node_class="r4:Document"),
                ),
            )
        )
        version_after_write = await pool.fetchval(
            "SELECT graph_version FROM knowledge_graphs WHERE graph_id = $1", graph
        )
        return {
            "refused": refused,
            "written": written,
            "v0": version_after_refusal,
            "v1": version_after_write,
        }
    finally:
        await _cleanup(pool, project)
        await pool.close()


@needs_pg
def test_enforce_graph_refuses_the_whole_batch_and_keeps_its_version():
    _seed_bundled(_pg_url() or "")
    project = f"p-kns7-{uuid.uuid4().hex[:8]}"
    seen = asyncio.run(_enforce(_pg_url() or "", project))
    assert isinstance(seen["refused"], OntologyViolationError)
    assert [v.code for v in seen["refused"].violations] == ["class_unknown"]
    assert seen["written"] == 0 and seen["v0"] == 0
    assert seen["v1"] == 1


async def _legacy_and_typed(url: str, project: str) -> dict[str, Any]:
    pool = await _pool(url)
    store = KnowledgeStore(pool)
    try:
        await store.upsert_node(KnowledgeNode(f"old-{project}", project, "old", "concept"))
        await store.upsert_edge(
            KnowledgeEdge(
                f"e-{project}",
                project,
                f"old-{project}",
                f"old-{project}",
                "frobs",
                relation_class="frobs",
            )
        )
        rows = await pool.fetch(
            "SELECT node_class, attrs FROM knowledge_nodes WHERE project_id = $1", project
        )
        edge = await pool.fetchrow(
            "SELECT relation_class, content FROM knowledge_edges WHERE project_id = $1", project
        )
        return {"rows": [dict(r) for r in rows], "edge": dict(edge)}
    finally:
        await _cleanup(pool, project)
        await pool.close()


@needs_pg
def test_legacy_rows_stay_valid_and_a_single_typed_edge_falls_back():
    _seed_bundled(_pg_url() or "")
    project = f"p-kns7-{uuid.uuid4().hex[:8]}"
    seen = asyncio.run(_legacy_and_typed(_pg_url() or "", project))
    assert seen["rows"] == [{"node_class": None, "attrs": {}}]
    assert seen["edge"]["relation_class"] == "r4:relatedTo"
    assert seen["edge"]["content"] == {"rel_raw": "frobs"}


# ── Review of KN-S7 (2026-11-27) ─────────────────────────────────────────────


def _seed_over_a_registered_coordinate(url: str) -> dict[str, Any]:
    """Replay the seed on a database where an owner had registered a global
    ``std@1`` before the upgrade (the bundled record removed first, inside a
    rolled-back transaction)."""
    import psycopg2
    from umrs.knowledge.ontologies.__main__ import bundled_seed_sql

    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM knowledge_ontologies WHERE record_id = 'bundled:std@1'")
            cur.execute(
                "INSERT INTO knowledge_ontologies (record_id, ontology_id, version, "
                "entity_types, relation_types, owner_id) "
                "VALUES ('onto:std:1:mine', 'std', '1', '[]', '[]', 'owner')"
            )
            cur.execute(bundled_seed_sql())
            cur.execute(
                "SELECT record_id, retired_at IS NULL, status FROM knowledge_ontologies "
                "WHERE ontology_id = 'std' AND version = '1' ORDER BY record_id"
            )
            rows = cur.fetchall()
            cur.execute(
                "SELECT count(*) FROM knowledge_ontology_terms WHERE record_id = 'bundled:std@1'"
            )
            return {"rows": rows, "admitted": cur.fetchone()[0]}
    finally:
        conn.rollback()
        conn.close()


@needs_pg
def test_seed_applies_when_an_owner_already_registered_the_coordinate():
    """A global record at std@1 / r4-core@2 made the seed's ontology insert
    a silent no-op and its admitted-set rows then failed the foreign key, so
    the migration (and the front's start) failed. The bundled record now
    lands retired beside the owner's live one."""
    _seed_bundled(_pg_url() or "")
    seen = _seed_over_a_registered_coordinate(_pg_url() or "")
    assert seen["rows"] == [
        ("bundled:std@1", False, "retired"),
        ("onto:std:1:mine", True, "active"),
    ]
    assert seen["admitted"] > 0


def _chunk(node_id: str, project: str, md5: str, text: str | None) -> KnowledgeNode:
    return KnowledgeNode(
        node_id,
        project,
        "chunk 0",
        "entity",
        content={"kind": "chunk", "chunk_md5": md5},
        search_text=text,
        node_class="r4:TextChunk",
    )


async def _rechunk(url: str, project: str) -> dict[str, Any]:
    pool = await _pool(url)
    store = KnowledgeStore(pool)
    node_id = f"chunk-{project}"
    read = "SELECT search_text FROM knowledge_nodes WHERE node_id = $1"
    try:
        await store.upsert_node(_chunk(node_id, project, "aaa", "old words"))
        await store.upsert_node(_chunk(node_id, project, "aaa", None))
        kept = await pool.fetchval(read, node_id)
        await store.upsert_node(_chunk(node_id, project, "bbb", None))
        return {"kept": kept, "after": await pool.fetchval(read, node_id)}
    finally:
        await _cleanup(pool, project)
        await pool.close()


@needs_pg
def test_typed_rechunk_drops_the_stale_search_text():
    """ADR-093 D-6 (data-deploy-5): a chunk's stored search_text survives a
    re-upsert only while its chunk_md5/header are unchanged. The typed upsert
    kept it through a re-chunk (coalesce), so lexical lanes ranked old words."""
    _seed_bundled(_pg_url() or "")
    project = f"p-kns7-{uuid.uuid4().hex[:8]}"
    seen = asyncio.run(_rechunk(_pg_url() or "", project))
    assert seen["kept"] == "old words"
    assert seen["after"] is None


async def _long_gap(url: str, project: str, key: str) -> dict[str, Any]:
    pool = await _pool(url)
    graph = f"g-{project}"
    node = KnowledgeNode(
        f"n-{project}", project, "n", "file", graph_id=graph,
        node_class="r4:Document", attrs={key: 1},
    )  # fmt: skip
    try:
        await KnowledgeStore(pool).upsert_node(node)
        content = await pool.fetchval(
            "SELECT content FROM knowledge_nodes WHERE node_id = $1", node.node_id
        )
        gap = await pool.fetchval(
            "SELECT length(value) FROM knowledge_vocab_gaps WHERE graph_id = $1", graph
        )
        return {"content": content, "gap_len": gap}
    finally:
        await pool.execute("DELETE FROM knowledge_vocab_gaps WHERE graph_id = $1", graph)
        await _cleanup(pool, project)
        await pool.close()


@needs_pg
def test_a_huge_undeclared_attribute_key_never_fails_a_warn_write():
    """The gap value is part of knowledge_vocab_gaps' btree primary key; a
    multi-kB writer-given key overflowed the index row and aborted the whole
    warn-mode write. The gap row now holds a bounded value; the node keeps
    the full key under content.undeclared."""
    _seed_bundled(_pg_url() or "")
    project = f"p-kns7-{uuid.uuid4().hex[:8]}"
    key = "".join(uuid.uuid4().hex for _ in range(120))  # ~3.8 kB, incompressible
    seen = asyncio.run(_long_gap(_pg_url() or "", project, key))
    assert seen["content"]["undeclared"] == {key: 1}
    assert seen["gap_len"] == reg.GAP_VALUE_MAX
