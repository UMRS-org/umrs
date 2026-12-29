"""PgGraphSink — Postgres-backed knowledge graph persistence sink.

Phase 1 of the knowledge persistence layer.  PgGraphSink implements the
KnowledgeSink protocol so the KnowledgeRouter can compile derived indexes
into Postgres tables (knowledge_nodes / knowledge_edges).

Determinism guarantee:
  Two generate() calls with the same set of IRs produce *identical row sets*
  (same node_ids, edge_ids, content_hash values).  Timestamps (created_at)
  may differ because the store uses ``datetime.now(timezone.utc)`` inside
  upsert_node — this does not affect graph topology.

CRITICAL: No imports from ``umrs.api`` or ``umrs.server``.
Only stdlib + knowledge/store.py + knowledge/ir.py imports.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from umrs.metrics import METRICS

from .graph_registry import default_graph_id
from .ir import KnowledgeIR
from .ontology import Ontology, ontology_for_graph, validate_graph_payload
from .store import KnowledgeEdge, KnowledgeIRRow, KnowledgeNode, KnowledgeStore

logger = logging.getLogger(__name__)


# ── Protocol ────────────────────────────────────────────────────────────────


@runtime_checkable
class KnowledgeSink(Protocol):
    """A derived index that can be rebuilt from canonical ``KnowledgeIR`` records.

    The ``generate`` method performs a *truncate-and-recompile* over Postgres
    nodes/edges.  It is the database-backed analogue of the
    ``LocalGraphSink.compile`` method that writes JSON.
    """

    name: str

    def generate(
        self,
        store: KnowledgeStore,
        project_id: str,
        ir_ids: list[str],
    ) -> int:
        """Truncate project nodes/edges, recompile from IRs, return node count.

        *Deterministic*: two runs with identical IRs → identical row sets
        (node_ids, edge_ids, content values).

        Args:
            store: Postgres-backed KnowledgeStore.
            project_id: Scopes the truncate and upsert to one project.
            ir_ids: Canonical IR ids to load and compile from.

        Returns:
            Number of nodes created/upserted.
        """
        ...


# ── Implementation ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RegenerateResult:
    """Outcome of a Postgres graph regeneration."""

    sink: str
    nodes: int
    edges: int

    def to_dict(self) -> dict[str, Any]:
        return {"sink": self.sink, "nodes": self.nodes, "edges": self.edges}


class PgGraphSink:
    """Postgres-backed knowledge-graph sink.

    Truncates derived nodes/edges for a project, loads the canonical IRs,
    extracts nodes/edges from IR content, and upserts them into Postgres.
    """

    name = "pg_graph"

    def __init__(self, store: KnowledgeStore) -> None:
        """Initialize with a Postgres-backed KnowledgeStore."""
        self._store = store

    def _ontology_pool(self) -> Any | None:
        """The SYNC pool the ontology registry reads ride (None without PG).

        The async KnowledgeStore owns the asyncpg pool; the registry reads
        ride the satellite sync pool (shared pattern). None when Postgres is
        not configured — the inline legacy path then resolves instead.
        """
        try:
            from ..shared.pg import get_default_sync_pool, pg_configured_from_env

            if not pg_configured_from_env():
                return None
            return get_default_sync_pool()
        except Exception:  # noqa: BLE001 — registry unavailability degrades to legacy
            return None

    def _resolve_ontology(
        self, graph: Mapping[str, Any] | None, project_id: str | None = None
    ) -> Ontology:
        """ontology_for_graph with the live registry on a pooled connection.

        The registry store needs a connection, not the pool: it was handed
        the ThreadedConnectionPool itself, whose missing ``cursor()`` raised
        AttributeError on every registry lookup. The connection is taken
        with getconn and always returned with putconn (the pattern of
        api/knowledge_query._ontology_registry_for). A graph mapping without
        ``project_id`` is read in the project being generated, so a
        project-scoped record of that project resolves (and no other's).
        """
        from .ontology_registry import OntologyRegistryStore

        if graph is not None and not graph.get("project_id") and project_id:
            graph = {**graph, "project_id": project_id}
        pool = self._ontology_pool()
        conn = _pool_conn(pool)
        if conn is None:
            return ontology_for_graph(graph)
        try:
            return ontology_for_graph(graph, registry=OntologyRegistryStore(conn))
        finally:
            _return_conn(pool, conn)

    async def generate(
        self,
        store: KnowledgeStore | None = None,
        project_id: str | None = None,
        ir_ids: list[str] | None = None,
        graph_id: str | None = None,
        graph: Mapping[str, Any] | None = None,
    ) -> int:
        """Truncate and recompile the Postgres knowledge graph.

        Args:
            store: KnowledgeStore (defaults to the one from __init__).
            project_id: Project scope (defaults to the one from __init__).
            ir_ids: IR ids to load (defaults to the list from __init__).
            graph_id: Target graph (defaults to the project's deterministic
                default graph — no registry lookup needed on the write path).
            graph: Registry row / meta mapping for the target graph. Determines
                the binding ontology (ontology_for_graph); absent ⇒
                DEFAULT_ONTOLOGY. The compiled payload is validated against it
                BEFORE any rows are truncated. When the caller also passes a
                ``registry_pool``, the live ontology REGISTRY (0091) is
                consulted before the inline-provenance legacy path (ADR-049
                Leg A resolution order).

        Returns:
            Number of nodes created/upserted.
        """
        t0 = time.monotonic()
        outcome = "ok"
        nodes_written = 0
        try:
            store = self._resolve_store(store, project_id, ir_ids)
            gid = graph_id or default_graph_id(project_id)
            ontology = self._resolve_ontology(graph, project_id)
            nodes_written = await self._regenerate(
                store, project_id, gid, ir_ids, ontology
            )
            return nodes_written
        except Exception:
            outcome = "error"
            raise
        finally:
            # X1 metrics: failure-isolated — metric outage never breaks generate().
            try:
                METRICS.graph_sink_generate(
                    self.name, outcome, time.monotonic() - t0, nodes_written
                )
            except Exception:  # noqa: BLE001
                pass

    def _resolve_store(
        self,
        store: KnowledgeStore | None,
        project_id: str | None,
        ir_ids: list[str] | None,
    ) -> KnowledgeStore:
        """Validate generate() inputs and resolve the store."""
        if project_id is None or ir_ids is None:
            raise ValueError("project_id and ir_ids are required for generate()")
        return store or self._store

    async def _regenerate(
        self,
        store: KnowledgeStore,
        project_id: str,
        graph_id: str,
        ir_ids: list[str],
        ontology: Ontology,
    ) -> int:
        """Truncate graph-scope rows and recompile nodes/edges from IRs.

        IRs are loaded and ontology-validated BEFORE truncation: a failed or
        invalid compile leaves the existing graph rows intact. An empty IR
        list preserves the legacy clear-graph behavior (truncate, write 0).
        """
        # 1. Load canonical IRs by id
        irs = await store.list_ir_by_ids(ir_ids)

        # 2. Ontology check — fail fast, existing graph untouched on violation
        if irs:
            _validate_against_ontology(ontology, irs)

        # 3. Truncate derived nodes/edges for the graph
        await store.truncate_nodes(project_id, graph_id=graph_id)
        await store.truncate_edges(project_id=project_id, graph_id=graph_id)

        if not irs:
            logger.info("No IRs found for project %s — no nodes created", project_id)
            return 0

        # 4. Extract nodes/edges from IRs
        nodes_written = 0
        for ir in irs:
            await self._upsert_node(store, ir, project_id, graph_id)
            nodes_written += 1
            await self._upsert_edges(store, ir, project_id, graph_id, ontology)
        return nodes_written

    async def _upsert_node(
        self,
        store: KnowledgeStore,
        ir: KnowledgeIRRow,
        project_id: str,
        graph_id: str,
    ) -> None:
        """Create and upsert a single knowledge-graph node from one IR."""
        content = ir.content or {}
        extracted = content.get("extracted", {}) or {}
        artifact_id = content.get("artifact_id", "")
        artifact_type = content.get("artifact_type", "")
        filename = extracted.get("filename", "")

        node_id = _node_id_from_ir(ir)
        node_type = _classify_type(artifact_type, extracted)
        label = _extract_label(extracted)
        node = KnowledgeNode(
            node_id=node_id,
            project_id=project_id,
            label=label,
            node_type=node_type,
            node_class=node_type,
            content={
                "artifact_id": artifact_id,
                "artifact_type": artifact_type,
                "filename": filename,
            },
            content_hash=_content_hash_for_node(ir, node_type, label),
            source_ir=ir.ir_id,
            graph_id=graph_id,
        )
        await store.upsert_node(node)

    async def _upsert_edges(
        self,
        store: KnowledgeStore,
        ir: KnowledgeIRRow,
        project_id: str,
        graph_id: str,
        ontology: Ontology | None = None,
    ) -> None:
        """Create and upsert edges from one IR's extracted knowledge.

        ADR-049 Leg D: when the binding ontology declares
        ``extraction_fields``, edges are also emitted additively for those
        (content-key, canonical relation) pairs — the base
        dependencies/citations/algorithms loops ride unchanged. Extension
        relations must be self-consistent with the ontology's own
        ``relation_types`` declaration or the compile fails LOUD here
        (same check exists at the fail-fast stage in
        :func:`_validate_against_ontology`).
        """
        await self._upsert_base_edges(store, ir, project_id, graph_id)
        # ADR-049 Leg D: ontology-declared extension fields (additive on top
        # of the base loops; self-consistency is enforced at the gate).
        if ontology is None or not ontology.extraction_fields:
            return
        await self._upsert_extension_edges(store, ir, project_id, graph_id, ontology)

    async def _upsert_base_edges(
        self,
        store: KnowledgeStore,
        ir: KnowledgeIRRow,
        project_id: str,
        graph_id: str,
    ) -> None:
        """The three base extraction loops (dependencies/citations/implements)."""
        node_id = _node_id_from_ir(ir)
        content = ir.content or {}
        extracted = content.get("extracted", {}) or {}

        # Edges from dependencies
        for dep_name in extracted.get("dependencies", []) or []:
            edge = KnowledgeEdge(
                edge_id=_dep_edge_id(ir, dep_name),
                project_id=project_id,
                source_id=node_id,
                target_id=_node_id_for_dep(dep_name, ""),
                relation_type="depends_on",
                relation_class="r4:dependsOn",
                content={"dep_name": dep_name, "ir_id": ir.ir_id},
                graph_id=graph_id,
            )
            await store.upsert_edge(edge)

        # Edges from citations
        for citation in extracted.get("citations", []) or []:
            edge = KnowledgeEdge(
                edge_id=_cite_edge_id(ir, citation),
                project_id=project_id,
                source_id=node_id,
                target_id=_node_id_for_dep(citation, "paper"),
                relation_type="cites",
                relation_class="r4:cites",
                content={"citation": citation, "ir_id": ir.ir_id},
                graph_id=graph_id,
            )
            await store.upsert_edge(edge)

        # Edges from implements (code → algorithm)
        for algo in extracted.get("algorithms", []) or []:
            edge = KnowledgeEdge(
                edge_id=_impl_edge_id(ir, algo),
                project_id=project_id,
                source_id=node_id,
                target_id=_algo_node_id(algo),
                relation_type="implements",
                relation_class="r4:implements",
                content={"algorithm": algo, "ir_id": ir.ir_id},
                graph_id=graph_id,
            )
            await store.upsert_edge(edge)

        # (base loops continue in _upsert_extension_edges helpers)

    async def _upsert_extension_edges(
        self,
        store: KnowledgeStore,
        ir: KnowledgeIRRow,
        project_id: str,
        graph_id: str,
        ontology: Ontology,
    ) -> None:
        """Ontology-declared extension loops, additive on the base set."""
        node_id = _node_id_from_ir(ir)
        content = ir.content or {}
        extracted = content.get("extracted", {}) or {}
        base_fields = {field for field, _ in _EXTRACTION_RELATIONS}
        for field, relation in ontology.extraction_fields:
            if field in base_fields:
                continue  # base loop owns this field (never double-emit)
            for value in extracted.get(field, []) or []:
                edge = KnowledgeEdge(
                    edge_id=_ext_edge_id(ir, relation, value),
                    project_id=project_id,
                    source_id=node_id,
                    target_id=_node_id_for_dep(value, ""),
                    relation_type=relation,
                    relation_class=relation,
                    content={
                        "dep_name": value,
                        "ir_id": ir.ir_id,
                        "extraction_field": field,
                    },
                    graph_id=graph_id,
                )
                await store.upsert_edge(edge)


# ── Ontology validation ─────────────────────────────────────────────────────

# extracted-content key → canonical relation produced by the extraction loops
_EXTRACTION_RELATIONS: tuple[tuple[str, str], ...] = (
    ("dependencies", "depends_on"),
    ("citations", "cites"),
    ("algorithms", "implements"),
)


def _pool_conn(pool: Any) -> Any | None:
    """A connection from a psycopg2-shaped pool; None when unavailable."""
    if pool is None or not hasattr(pool, "getconn"):
        return None
    try:
        return pool.getconn()
    except Exception:  # registry unavailability degrades to the legacy path
        logger.warning("ontology registry connection unavailable", exc_info=True)
        return None


def _return_conn(pool: Any, conn: Any) -> None:
    try:
        pool.putconn(conn)
    except Exception:  # returning the conn must not mask the result
        logger.warning("ontology registry connection not returned", exc_info=True)


def _validate_against_ontology(ontology: Ontology, irs: list[KnowledgeIRRow]) -> None:
    """Fail fast when the compiled payload violates the graph's ontology."""
    # Leg D: self-consistency gate BEFORE truncation — a mis-declared
    # extraction map must trip here, not at the edge loop after rows are cut.
    inconsistent = [
        (field, relation)
        for field, relation in ontology.extraction_fields
        if relation not in ontology.relation_types
    ]
    if inconsistent:
        raise ValueError(
            f"ontology '{ontology.ontology_id}' v{ontology.version} mis-declares "
            f"extraction fields {inconsistent}: every extraction relation must "
            "belong to its own relation_types declaration"
        )
    node_types: list[str] = []
    relation_types: list[str] = []
    for ir in irs:
        content = ir.content or {}
        extracted = content.get("extracted", {}) or {}
        node_types.append(_classify_type(content.get("artifact_type", ""), extracted))
        relation_types.extend(
            relation for key, relation in _EXTRACTION_RELATIONS if extracted.get(key)
        )
    validate_graph_payload(
        ontology, node_types=node_types, relation_types=relation_types
    )


# ── Deterministic id generators ────────────────────────────────────────────


def _node_id_from_ir(ir: KnowledgeIR) -> str:
    """Deterministic node id from ir_id — one node per IR."""
    return f"node:{ir.ir_id}"


def _content_hash_for_node(ir: KnowledgeIR, node_type: str, label: str) -> str:
    """Content hash for node dedup (type + label + ir_id)."""
    seed = f"{ir.ir_id}:{node_type}:{label}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _ext_edge_id(ir: KnowledgeIR, relation: str, value: str) -> str:
    """Deterministic id for ontology-declared extension edges (ADR-049 Leg D)."""
    return f"edge:{ir.ir_id}:{relation}:{value}"


def _dep_edge_id(ir: KnowledgeIR, dep_name: str) -> str:
    return f"edge:{ir.ir_id}:depends_on:{dep_name}"


def _cite_edge_id(ir: KnowledgeIR, citation: str) -> str:
    return f"edge:{ir.ir_id}:cites:{citation}"


def _impl_edge_id(ir: KnowledgeIR, algo: str) -> str:
    return f"edge:{ir.ir_id}:implements:{algo}"


def _node_id_for_dep(dep_name: str, dep_type: str) -> str:
    """Derived node id for a dependency (no IR record needed)."""
    return f"dep:{dep_type}:{dep_name}"


def _algo_node_id(algo: str) -> str:
    return f"algo:{algo}"


# ── Content extractors ─────────────────────────────────────────────────────


def _classify_type(artifact_type: str, extracted: dict[str, Any]) -> str:
    """Map artifact_type → knowledge graph node_type."""
    mapping = {
        "code": "class",
        "paper": "concept",
        "notebook": "entity",
        "document": "concept",
        "schema": "class",
    }
    return mapping.get(artifact_type, "entity")


def _extract_label(extracted: dict[str, Any]) -> str:
    """Derive a human-readable label from extracted knowledge."""
    if not extracted:
        return "unnamed"
    return extracted.get("title", extracted.get("filename", "unnamed"))
