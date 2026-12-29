"""Tests for PgGraphSink (pg_graph_sink.py).

Unit tests with mocked asyncpg pool cover:
  - Regenerate creates nodes and edges from IRs
  - Two runs with same input → deterministic (identical row sets)
  - Truncate then recompile restores nodes/edges
  - IR without extracted nodes → 0 nodes/edges created
  - Empty IR list → 0 nodes returned
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from umrs.knowledge.edge_typing import prepare_edge
from umrs.knowledge.ir import EXTRACTOR_VERSION, build_knowledge_ir
from umrs.knowledge.node_typing import prepare_row
from umrs.knowledge.ontology import Ontology
from umrs.knowledge.pg_graph_sink import PgGraphSink
from umrs.knowledge.store import KnowledgeIRRow, KnowledgeStore
from umrs.knowledge.term_registry import bundled_snapshot
from umrs.knowledge.term_types import (
    EdgeDraft,
    NodeDraft,
    RegistrySnapshot,
    TermSpec,
    TypingContext,
)

# -- Mock pool helpers (mirrors test_store.py) --


def _make_pool(
    execute_return: str = "DELETE 3",
    fetchval_result: Any = None,
    fetchrow_result: Any = None,
    fetch_result: list | None = None,
) -> MagicMock:
    """Build a mock asyncpg Pool with configured method results."""
    call_counter = [0]

    async def _execute_side_effect(*args, **kwargs):
        call_counter[0] += 1
        return execute_return

    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=fetchval_result)
    conn.execute = AsyncMock(side_effect=_execute_side_effect)
    conn.fetchrow = AsyncMock(return_value=fetchrow_result)
    conn.fetch = AsyncMock(return_value=fetch_result or [])

    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=conn)
    ctx.__aexit__ = AsyncMock(return_value=None)

    pool = MagicMock()
    pool.acquire = MagicMock(return_value=ctx)
    return pool


def _make_ir_row(
    ir_id: str,
    artifact_id: str,
    artifact_type: str,
    content: dict[str, Any],
) -> KnowledgeIRRow:
    """Build a mock KnowledgeIRRow for testing."""
    return KnowledgeIRRow(
        ir_id=ir_id,
        artifact_id=artifact_id,
        version=1,
        ir_type="code",
        content=content,
        content_hash="hash1",
        status="current",
    )


def _make_ir(
    artifact_id: str,
    *,
    filename: str,
    content: bytes,
    extracted: dict[str, Any] | None = None,
) -> Any:
    """Build a KnowledgeIR for testing."""
    payload: dict[str, Any] = {
        "artifact_id": artifact_id,
        "artifact_type": "code",
        "filename": filename,
    }
    if extracted:
        payload.update(extracted)
    return build_knowledge_ir(
        project_id="proj-1",
        artifact_id=artifact_id,
        artifact_type="code",
        content=content,
        extracted=payload,
        extractor_version=EXTRACTOR_VERSION,
    )


def test_base_edges_declare_core_relation_classes():
    store = KnowledgeStore(_make_pool())
    sink = PgGraphSink(store)
    ir = _make_ir_row(
        ir_id="ir-relations",
        artifact_id="art-relations",
        artifact_type="code",
        content={
            "artifact_id": "art-relations",
            "artifact_type": "code",
            "extracted": {
                "dependencies": ["numpy"],
                "citations": ["paper-ref"],
                "algorithms": ["gradient_descent"],
            },
        },
    )

    async def _generate():
        store.list_ir_by_ids = AsyncMock(return_value=[ir])
        store.upsert_node = AsyncMock()  # type: ignore[assignment]
        store.upsert_edge = AsyncMock()  # type: ignore[assignment]
        await sink.generate(store, "proj-relations", [ir.ir_id])

    asyncio.run(_generate())

    edges = [call.args[0] for call in store.upsert_edge.await_args_list]
    assert [
        (
            edge.edge_id,
            edge.source_id,
            edge.target_id,
            edge.relation_type,
            edge.relation_class,
        )
        for edge in edges
    ] == [
        (
            "edge:ir-relations:depends_on:numpy",
            "node:ir-relations",
            "dep::numpy",
            "depends_on",
            "r4:dependsOn",
        ),
        (
            "edge:ir-relations:cites:paper-ref",
            "node:ir-relations",
            "dep:paper:paper-ref",
            "cites",
            "r4:cites",
        ),
        (
            "edge:ir-relations:implements:gradient_descent",
            "node:ir-relations",
            "algo:gradient_descent",
            "implements",
            "r4:implements",
        ),
    ]


async def _capture_generate_writes(sink, store, irs, project_id):
    """Run the normal sink path and return the DTOs handed to the store."""
    nodes = []
    edges = []
    store.list_ir_by_ids = AsyncMock(return_value=irs)
    store.truncate_nodes = AsyncMock()
    store.truncate_edges = AsyncMock()
    store.upsert_node = AsyncMock(side_effect=lambda node: nodes.append(node))
    store.upsert_edge = AsyncMock(side_effect=lambda edge: edges.append(edge))
    await sink.generate(store, project_id, [ir.ir_id for ir in irs])
    return nodes, edges


def _assert_resolved_nodes(nodes, context, expected_classes):
    assert nodes
    for node in nodes:
        assert node.node_class == node.node_type
        prepared = prepare_row(
            context,
            NodeDraft(node.node_id, node.node_type, node.node_class),
        )
        assert prepared.node_class == expected_classes[node.node_type]
        assert prepared.violations == ()


def _assert_resolved_edges(edges, context, relation_alias, relation_curie):
    assert edges
    assert {edge.relation_type for edge in edges} == {relation_alias}
    for edge in edges:
        assert edge.relation_class == relation_alias
        prepared = prepare_edge(
            context,
            EdgeDraft(edge.edge_id, edge.relation_type, edge.relation_class),
        )
        assert prepared.relation_class == relation_curie
        assert prepared.violations == ()


def test_artifact_nodes_and_extension_edges_declare_core_classes(monkeypatch):
    """Artifact and extension DTOs use aliases admitted by the active registry."""
    core_ontology = Ontology(
        ontology_id="r4-default",
        version="1",
        entity_types={"class", "concept"},
        relation_types={"uses"},
        extraction_fields=(("concepts", "uses"),),
    )
    custom_ontology = Ontology(
        ontology_id="ex-custom",
        version="1",
        entity_types={"concept"},
        relation_types={"validated_by"},
        extraction_fields=(("reviewers", "validated_by"),),
    )
    core_irs = [
        _make_ir_row(
            ir_id="ir-core-class",
            artifact_id="art-core-class",
            artifact_type="code",
            content={
                "artifact_id": "art-core-class",
                "artifact_type": "code",
                "extracted": {"filename": "core.py", "concepts": ["typing"]},
            },
        ),
        _make_ir_row(
            ir_id="ir-core-concept",
            artifact_id="art-core-concept",
            artifact_type="paper",
            content={
                "artifact_id": "art-core-concept",
                "artifact_type": "paper",
                "extracted": {"title": "Core paper", "concepts": ["typing"]},
            },
        ),
    ]
    custom_irs = [
        _make_ir_row(
            ir_id="ir-custom",
            artifact_id="art-custom",
            artifact_type="paper",
            content={
                "artifact_id": "art-custom",
                "artifact_type": "paper",
                "extracted": {"title": "Custom paper", "reviewers": ["reviewer-a"]},
            },
        )
    ]

    async def _generate():
        sink = PgGraphSink(MagicMock())
        monkeypatch.setattr(
            sink,
            "_resolve_ontology",
            MagicMock(side_effect=[core_ontology, custom_ontology]),
        )
        core = await _capture_generate_writes(sink, MagicMock(), core_irs, "proj-core")
        custom = await _capture_generate_writes(
            sink, MagicMock(), custom_irs, "proj-custom"
        )
        return core, custom

    (core_nodes, core_edges), (custom_nodes, custom_edges) = (
        asyncio.get_event_loop().run_until_complete(_generate())
    )
    core_context = TypingContext.from_snapshot(bundled_snapshot())
    custom_context = TypingContext.from_snapshot(
        RegistrySnapshot(
            ontology_ref="ex-custom@1",
            mode="enforce",
            terms=(
                TermSpec(
                    "ex:Concept",
                    "urn:ex:Concept",
                    "class",
                    "Concept",
                    bucket="concept",
                    aliases=("concept",),
                ),
                TermSpec(
                    "ex:validatedBy",
                    "urn:ex:validatedBy",
                    "relation",
                    "validated by",
                    aliases=("validated_by",),
                ),
            ),
            closure=(),
        )
    )

    cases = (
        (
            core_nodes,
            core_edges,
            core_context,
            {"class": "r4:CodeClass", "concept": "r4:Concept"},
            "uses",
            "r4:used",
        ),
        (
            custom_nodes,
            custom_edges,
            custom_context,
            {"concept": "ex:Concept"},
            "validated_by",
            "ex:validatedBy",
        ),
    )
    for nodes, edges, context, expected_classes, relation_alias, relation_curie in cases:
        _assert_resolved_nodes(nodes, context, expected_classes)
        _assert_resolved_edges(edges, context, relation_alias, relation_curie)

    # ``file`` is also a canonical core alias, independently of the legacy
    # artifact-type classifier's current facets.
    file_node = prepare_row(core_context, NodeDraft("file-node", "file", "file"))
    assert file_node.node_class == "r4:SourceFile"
    assert file_node.violations == ()


# -- Fixtures --


@pytest.fixture
def mock_pool() -> MagicMock:
    """Mock asyncpg pool that returns DELETE counts."""
    return _make_pool(execute_return="DELETE 3")


@pytest.fixture
def store(mock_pool: MagicMock) -> KnowledgeStore:
    """KnowledgeStore backed by mock pool."""
    return KnowledgeStore(mock_pool)


@pytest.fixture
def sink(store: KnowledgeStore) -> PgGraphSink:
    return PgGraphSink(store)


class TestGenerateCreatesNodesAndEdges:
    """PgGraphSink.generate() creates nodes and edges from IR content."""

    def test_regenerate_creates_nodes_and_edges(self, sink: PgGraphSink, store: KnowledgeStore):
        irs = [
            _make_ir_row(
                ir_id="ir-001",
                artifact_id="art-001",
                artifact_type="code",
                content={
                    "artifact_id": "art-001",
                    "artifact_type": "code",
                    "extracted": {
                        "filename": "solver.py",
                        "dependencies": ["numpy", "scipy"],
                        "algorithms": ["gradient_descent"],
                    },
                },
            ),
            _make_ir_row(
                ir_id="ir-002",
                artifact_id="art-002",
                artifact_type="paper",
                content={
                    "artifact_id": "art-002",
                    "artifact_type": "paper",
                    "extracted": {
                        "filename": "paper.md",
                        "title": "Deep Learning Survey",
                        "citations": ["smith2020", "doe2021"],
                    },
                },
            ),
        ]

        async def _run():
            store.list_ir_by_ids = AsyncMock(return_value=irs)
            return await sink.generate(store, "proj-1", ["ir-001", "ir-002"])

        result = asyncio.get_event_loop().run_until_complete(_run())

        assert result == 2  # 2 nodes created

    def test_regenerate_creates_dep_edges(self, sink: PgGraphSink, store: KnowledgeStore):
        irs = [
            _make_ir_row(
                ir_id="ir-001",
                artifact_id="art-001",
                artifact_type="code",
                content={
                    "artifact_id": "art-001",
                    "artifact_type": "code",
                    "extracted": {
                        "filename": "solver.py",
                        "dependencies": ["numpy"],
                        "algorithms": ["gradient_descent"],
                        "citations": [],
                    },
                },
            )
        ]

        async def _run():
            store.list_ir_by_ids = AsyncMock(return_value=irs)
            store.upsert_node = AsyncMock()  # type: ignore[assignment]
            store.upsert_edge = AsyncMock()  # type: ignore[assignment]
            return await sink.generate(store, "proj-1", ["ir-001"])

        asyncio.get_event_loop().run_until_complete(_run())

        # Verify upsert_node and upsert_edge were called
        assert store.upsert_node.call_count == 1  # type: ignore[attr-defined]
        assert store.upsert_edge.call_count == 2  # type: ignore[attr-defined]  # 1 dep + 1 algo


class TestDeterministic:
    """Two runs with identical IRs → identical node/edge row sets."""

    def test_regenerate_deterministic(self, sink: PgGraphSink, store: KnowledgeStore):
        irs = [
            _make_ir_row(
                ir_id="ir-a",
                artifact_id="art-a",
                artifact_type="code",
                content={
                    "artifact_id": "art-a",
                    "artifact_type": "code",
                    "extracted": {
                        "filename": "module_a.py",
                        "dependencies": ["pkg_x", "pkg_y"],
                        "algorithms": ["train_model"],
                    },
                },
            ),
        ]

        async def _collect(run_num: int):
            store.list_ir_by_ids = AsyncMock(return_value=irs)
            node_calls = []
            edge_calls = []

            async def _track_node(node):
                node_calls.append(
                    {
                        "node_id": node.node_id,
                        "content_hash": node.content_hash,
                    }
                )
                return None

            async def _track_edge(edge):
                edge_calls.append(
                    {
                        "edge_id": edge.edge_id,
                        "content": edge.content,
                    }
                )
                return None

            store.upsert_node = AsyncMock(side_effect=_track_node)
            store.upsert_edge = AsyncMock(side_effect=_track_edge)

            await sink.generate(store, "proj-determ", ["ir-a"])
            return run_num, node_calls, edge_calls

        _, nodes1, edges1 = asyncio.get_event_loop().run_until_complete(_collect(1))
        _, nodes2, edges2 = asyncio.get_event_loop().run_until_complete(_collect(2))

        # Identical row sets (node_ids, edge_ids, content)
        assert nodes1 == nodes2, "Nodes differ between runs"
        assert edges1 == edges2, "Edges differ between runs"


class TestTruncateThenRecompile:
    """Truncate deletes existing nodes/edges, recompile restores them."""

    def test_truncate_then_recompile_restores_nodes(self, sink: PgGraphSink, store: KnowledgeStore):
        irs = [
            _make_ir_row(
                ir_id="ir-t1",
                artifact_id="art-t1",
                artifact_type="code",
                content={
                    "artifact_id": "art-t1",
                    "artifact_type": "code",
                    "extracted": {
                        "filename": "test.py",
                        "dependencies": [],
                        "algorithms": [],
                        "citations": [],
                    },
                },
            ),
        ]

        async def _run():
            store.list_ir_by_ids = AsyncMock(return_value=irs)
            store.upsert_node = AsyncMock()
            store.upsert_edge = AsyncMock()

            # First run: populate
            n1 = await sink.generate(store, "proj-trunc", ["ir-t1"])

            # Second run: truncate + recompile (same IRs)
            n2 = await sink.generate(store, "proj-trunc", ["ir-t1"])

            return n1, n2

        n1, n2 = asyncio.get_event_loop().run_until_complete(_run())

        assert n1 == n2 == 1, "Both runs should produce 1 node"
        assert store.upsert_node.call_count == 2, "Two upserts total (pre+post truncate)"


class TestEmptyIRContent:
    """IRs without extracted nodes/edges create 0 nodes and 0 edges."""

    def test_ir_without_extracted_nodes(self, sink: PgGraphSink, store: KnowledgeStore):
        """IR with empty extracted nodes list → 0 nodes."""
        irs = [
            _make_ir_row(
                ir_id="ir-empty",
                artifact_id="art-empty",
                artifact_type="code",
                content={
                    "artifact_id": "art-empty",
                    "artifact_type": "code",
                    "extracted": {
                        "filename": "empty.py",
                        "nodes": [],  # Empty nodes list
                        "dependencies": [],
                        "algorithms": [],
                        "citations": [],
                    },
                },
            )
        ]

        async def _run():
            store.list_ir_by_ids = AsyncMock(return_value=irs)
            return await sink.generate(store, "proj-empty", ["ir-empty"])

        result = asyncio.get_event_loop().run_until_complete(_run())
        # Node is still created (node per IR), just no dependencies
        assert result == 1

    def test_ir_no_extracted_field(self, sink: PgGraphSink, store: KnowledgeStore):
        """IR with missing extracted → handles gracefully, 0 edges."""
        irs = [
            _make_ir_row(
                ir_id="ir-no-ext",
                artifact_id="art-no-ext",
                artifact_type="code",
                content={
                    "artifact_id": "art-no-ext",
                    "artifact_type": "code",
                },
            )
        ]

        async def _run():
            store.list_ir_by_ids = AsyncMock(return_value=irs)
            return await sink.generate(store, "proj-no-ext", ["ir-no-ext"])

        result = asyncio.get_event_loop().run_until_complete(_run())
        # Node created, no edges
        assert result == 1

    def test_empty_ir_list_returns_zero(self, sink: PgGraphSink, store: KnowledgeStore):
        """No IRs → 0 nodes returned."""

        async def _run():
            store.list_ir_by_ids = AsyncMock(return_value=[])
            return await sink.generate(store, "proj-0", [])

        result = asyncio.get_event_loop().run_until_complete(_run())
        assert result == 0
