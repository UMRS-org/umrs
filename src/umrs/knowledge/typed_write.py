"""Typed writes through the knowledge store (ADR-081 D-4/D-5/D-9, KN-S7).

The store's thin methods (``KnowledgeStore.upsert_node`` / ``upsert_edge``
for typed rows, ``KnowledgeStore.upsert_typed`` for a batch) call into this
module. A row is *typed* when the writer gives a class (``node_class``,
``attrs`` or ``natural_key`` on a node; ``relation_class`` on an edge) or
writes through ``upsert_typed``. Untyped legacy writes keep the exact
pre-W2a statements (they migrate writer by writer in later slices; the CI
insert fence keeps new raw INSERTs typed).

Order of one typed write: resolve the graph's :class:`TypingContext` (cached
per store), run the pure ``prepare_row`` / ``prepare_edge``, refuse the
whole write with :class:`OntologyViolationError` on an enforce-mode graph
with any violation (nothing written), else write the rows, count the gaps
and (batches) append the ``knowledge_write_batches`` row and bump
``graph_version`` — all in the caller's transaction.

When the registry is not seeded (a database before the seed migration) the
rows are written untyped; attrs then land in ``content["undeclared"]`` so
nothing a writer gave is lost.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Any

from .actors import keep_established_sql, row_written
from .claim_store import Claim, ClaimStore, _prepare_new
from .edge_typing import prepare_edge
from .graph_registry import default_graph_id
from .node_typing import prepare_row
from .term_registry import SnapshotCache, record_batch, record_gaps
from .term_types import (
    ORIGIN_ACTORS,
    UNDECLARED_KEY,
    EdgeDraft,
    Gap,
    NodeDraft,
    OntologyViolationError,
    PreparedEdge,
    PreparedNode,
    TypingContext,
    Violation,
)

if TYPE_CHECKING:
    from .store import KnowledgeEdge, KnowledgeNode

__all__ = [
    "TYPED_COLUMNS_PROBE_SQL",
    "WriteBatch",
    "WriteBatchResult",
    "is_typed_edge",
    "is_typed_node",
]

#: Does migration 0147 (``knowledge_nodes.node_class``) exist?
TYPED_COLUMNS_PROBE_SQL = (
    "SELECT EXISTS (SELECT 1 FROM pg_attribute "
    "WHERE attrelid = to_regclass('knowledge_nodes') AND attname = 'node_class' "
    "AND NOT attisdropped)"
)

# D-6 (W2a part): a typed re-upsert merges attrs, keeps a stored class unless
# the new one is a real class (not the warn fallback), keeps the facet with
# the class, and never touches status (still INSERT-only, D-35).
_KEEP_CLASS = "EXCLUDED.node_class IS NULL OR EXCLUDED.node_class = 'r4:Unclassified'"
# ADR-093 D-6 (0120), the same rule as store._UPSERT_NODE_TEXT_SQL: a stored
# search_text survives a re-upsert without one only while the chunk it was
# verified against (chunk_md5, header, header_chars) is unchanged; a re-chunk
# clears it (review 2026-11-27: a coalesce kept the old words).
_KEEP_SEARCH_TEXT = " AND ".join(
    f"knowledge_nodes.content->'{key}' IS NOT DISTINCT FROM EXCLUDED.content->'{key}'"
    for key in ("chunk_md5", "header", "header_chars")
)
# A chunk's content is a complete snapshot, just as it is for the legacy
# chunk upsert. In particular, a person's reindex must not retain an agent's
# origin_actor/job_id from the previous snapshot. Keep review metadata, but
# do not merge the rest of the old chunk into the new one.
_CHUNK_CONTENT_SQL = (
    "CASE WHEN EXCLUDED.content->>'kind' = 'chunk'"
    " THEN EXCLUDED.content || (SELECT coalesce(jsonb_object_agg(k.key,"
    " knowledge_nodes.content -> k.key), '{}'::jsonb)"
    " FROM unnest(ARRAY['review', 'aliases_reviewed']) AS k(key)"
    " WHERE knowledge_nodes.content ? k.key AND NOT EXCLUDED.content ? k.key)"
    " ELSE knowledge_nodes.content || EXCLUDED.content END"
)
UPSERT_TYPED_NODE_SQL = f"""INSERT INTO knowledge_nodes
   (node_id, project_id, label, node_type, content, content_hash,
    source_ir, created_at, updated_at, graph_id, status, confidence,
    node_class, attrs, natural_key, search_text)
   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
   ON CONFLICT (node_id) DO UPDATE
   SET content = CASE WHEN jsonb_typeof(EXCLUDED.content) = 'object'
                       AND jsonb_typeof(knowledge_nodes.content) = 'object'
                     THEN {_CHUNK_CONTENT_SQL}
                      ELSE EXCLUDED.content END,
       content_hash = $6, source_ir = $7, updated_at = $9,
       node_class = CASE WHEN {_KEEP_CLASS}
                         THEN coalesce(knowledge_nodes.node_class, EXCLUDED.node_class)
                         ELSE EXCLUDED.node_class END,
       node_type = CASE WHEN ({_KEEP_CLASS}) AND knowledge_nodes.node_class IS NOT NULL
                        THEN knowledge_nodes.node_type ELSE EXCLUDED.node_type END,
       label = CASE WHEN EXCLUDED.label <> '' THEN EXCLUDED.label
                    ELSE knowledge_nodes.label END,
       attrs = knowledge_nodes.attrs || EXCLUDED.attrs,
       natural_key = coalesce(EXCLUDED.natural_key, knowledge_nodes.natural_key),
       search_text = CASE WHEN $16::text IS NOT NULL THEN $16::text
                          WHEN {_KEEP_SEARCH_TEXT} THEN knowledge_nodes.search_text END
   {keep_established_sql("knowledge_nodes")}"""

UPSERT_TYPED_EDGE_SQL = f"""INSERT INTO knowledge_edges
   (edge_id, project_id, source_id, target_id, relation_type, content,
    graph_id, status, confidence, relation_class)
   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
   ON CONFLICT (edge_id) DO UPDATE
   SET content = $6, relation_class = EXCLUDED.relation_class
   {keep_established_sql("knowledge_edges")}"""

# Endpoint classes for the relation domain/range check: the caller's project
# and graph only, so another scope's row never informs (or leaks into) a decision.
NODE_CLASSES_SQL = (
    "SELECT node_id, node_class FROM knowledge_nodes "
    "WHERE node_id = ANY($1::text[]) AND project_id = $2 "
    "AND (graph_id = $3 OR (graph_id = '' AND $4))"
)


@dataclass(frozen=True)
class WriteBatch:
    """One audited typed write into one graph (ADR-081 D-9).

    Every node and edge must name ``project_id`` and either ``graph_id`` or
    ``''`` (which means this batch's graph); anything else is refused with
    ValueError before a write. ``origin_actor`` is one of ``ORIGIN_ACTORS``:
    the actor that triggered the write (KN-1), not the writer module.
    """

    graph_id: str
    project_id: str
    writer: str
    origin_actor: str
    nodes: Sequence[KnowledgeNode] = ()
    edges: Sequence[KnowledgeEdge] = ()
    batch_id: str = ""


@dataclass(frozen=True)
class WriteBatchResult:
    """What a typed batch wrote and found."""

    batch_id: str
    ontology_ref: str
    mode: str
    counts: Mapping[str, int]
    violations: tuple[Violation, ...] = ()
    gaps: int = 0
    missing_required: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def is_typed_node(node: KnowledgeNode) -> bool:
    """The writer gave a class, attrs or a natural key."""
    return bool(node.node_class or node.attrs or node.natural_key)


def is_typed_edge(edge: KnowledgeEdge) -> bool:
    """The writer gave a relation class."""
    return bool(edge.relation_class)


def node_graph(node: KnowledgeNode) -> str:
    """The graph a node's typing resolves against ('' = project default)."""
    return node.graph_id or default_graph_id(node.project_id)


def _draft(node: KnowledgeNode) -> NodeDraft:
    return NodeDraft(
        node_id=node.node_id,
        node_type=node.node_type,
        node_class=node.node_class,
        attrs=dict(node.attrs),
        content=dict(node.content) if isinstance(node.content, Mapping) else {},
    )


def _edge_draft(edge: KnowledgeEdge) -> EdgeDraft:
    return EdgeDraft(
        edge_id=edge.edge_id,
        relation_type=edge.relation_type,
        relation_class=edge.relation_class,
        content=dict(edge.content) if isinstance(edge.content, Mapping) else {},
    )


def _prepare_typed_edge(
    ctx: TypingContext, edge: KnowledgeEdge, classes: Mapping[str, str | None]
) -> PreparedEdge:
    """Prepare an edge, treating an endpoint outside its graph as missing."""
    missing = tuple(
        Violation("class_missing", edge.edge_id, node_id)
        for node_id in (edge.source_id, edge.target_id)
        if node_id not in classes
    )
    draft = _edge_draft(edge)
    if missing:
        return PreparedEdge(
            relation_class=draft.relation_class or draft.relation_type,
            content=draft.content,
            violations=missing,
        )
    prepared = prepare_edge(
        ctx,
        draft,
        source_class=classes.get(edge.source_id),
        target_class=classes.get(edge.target_id),
    )
    return prepared


def _refuse_blank_endpoints(edges: Iterable[KnowledgeEdge]) -> None:
    """Refuse blank ids before endpoint lookup can resolve a legacy row."""
    violations = tuple(
        Violation("class_missing", edge.edge_id, node_id)
        for edge in edges
        for node_id in (edge.source_id, edge.target_id)
        if not node_id.strip()
    )
    if violations:
        raise OntologyViolationError(violations)


def _refuse_missing_endpoints(
    edges: Iterable[PreparedEdge], violations: Iterable[Violation]
) -> None:
    """Refuse graph-ownership failures in either mode, after preparation."""
    if any(v.code == "class_missing" for edge in edges for v in edge.violations):
        raise OntologyViolationError(tuple(violations))


def untyped_fallback(node: KnowledgeNode) -> KnowledgeNode:
    """The node for an unseeded registry: no class, attrs kept in content."""
    if not node.attrs or not isinstance(node.content, Mapping):
        return replace(node, node_class=None, attrs={}, natural_key=None)
    content = dict(node.content)
    held = content.get(UNDECLARED_KEY)
    content[UNDECLARED_KEY] = {
        **(held if isinstance(held, Mapping) else {}),
        **node.attrs,
    }
    return replace(node, node_class=None, attrs={}, natural_key=None, content=content)


def typed_node_params(node: KnowledgeNode, prepared: PreparedNode) -> list[Any]:
    """Parameters of :data:`UPSERT_TYPED_NODE_SQL`."""
    ts = datetime.now(timezone.utc)
    return [
        node.node_id,
        node.project_id,
        node.label,
        prepared.node_type,
        dict(prepared.content),
        node.content_hash,
        node.source_ir,
        node.created_at or ts,
        ts,
        node.graph_id,
        node.status,
        node.confidence,
        prepared.node_class,
        dict(prepared.attrs),
        node.natural_key,
        node.search_text,
    ]


_CLAIM_CLASS = "r4:Claim"
# The first name is the canonical prepared-attribute name; the others are
# legacy names retained in content.undeclared by prepare_row.
_CLAIM_ATTRIBUTES = {
    "kind": ("kind",),
    "subject": ("subject",),
    "property": ("property",),
    "qualifier": ("qualifier",),
    "value": ("value",),
    "unit": ("unit",),
    "polarity": ("polarity",),
    "statement": ("statement",),
    "stated_at": ("r4:statedAt", "stated_at"),
    "source_section": ("source_section",),
    "source_span": ("source_span",),
    "method": ("method",),
    "lifecycle": ("lifecycle",),
    "superseded_by": ("superseded_by",),
    "revision_of": ("revision_of",),
    "evidence_refs": ("evidence_refs",),
    "created_by": ("created_by",),
}


def _claim_stated_at(value: Any) -> datetime:
    """Convert the ontology's date value to the claim table's timestamp."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            parsed_date = date.fromisoformat(value)
        except ValueError:
            parsed_date = None
        if parsed_date is not None:
            return datetime(
                parsed_date.year, parsed_date.month, parsed_date.day, tzinfo=timezone.utc
            )
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("Claim stated_at must be an ISO date or datetime") from exc
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    raise TypeError("Claim stated_at must be an ISO date or datetime")


def _claim_from_prepared(node: KnowledgeNode, prepared: PreparedNode) -> Claim:
    """Build the existing Claim model from declared and legacy attributes."""
    attrs = dict(prepared.content.get(UNDECLARED_KEY, {}))
    attrs.update(prepared.attrs)
    values = {
        target: next(attrs[name] for name in names if name in attrs)
        for target, names in _CLAIM_ATTRIBUTES.items()
        if any(name in attrs for name in names)
    }
    _require_claim_values(values, node.node_id)
    values["stated_at"] = _claim_stated_at(values["stated_at"])
    values.update(
        claim_id=node.node_id,
        project_id=node.project_id,
        graph_id=node_graph(node),
        node_id=node.node_id,
        kind=values.get("kind") or prepared.node_class,
    )
    # Validate before the node UPSERT as well as in create_claim: a direct
    # caller may not have opened the transaction that KnowledgeStore uses.
    return _prepare_new(Claim(**values))


def _require_claim_values(values: dict[str, Any], node_id: str) -> None:
    missing = [name for name in ("subject", "property", "stated_at") if not values.get(name)]
    if missing:
        raise ValueError(f"Claim {node_id!r} is missing {', '.join(missing)}")


def _claim_json_value(value: Any) -> Any:
    """Make a Claim date/datetime safe for the pool's bare ``json.dumps``."""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _normalize_claim_prepared(prepared: PreparedNode) -> PreparedNode:
    """Keep normalized Claim timestamps in the node JSON as well as the Claim."""
    attrs = {
        key: _claim_json_value(value) if key in ("r4:statedAt", "stated_at") else value
        for key, value in prepared.attrs.items()
    }
    content = dict(prepared.content)
    undeclared = content.get("undeclared")
    if isinstance(undeclared, Mapping):
        content["undeclared"] = {
            key: _claim_json_value(value) if key in ("r4:statedAt", "stated_at") else value
            for key, value in undeclared.items()
        }
    return replace(prepared, attrs=attrs, content=content)


def _typed_claim(
    node: KnowledgeNode, prepared: PreparedNode, ctx: TypingContext
) -> tuple[PreparedNode, Claim | None]:
    if not ctx.is_a(prepared.node_class, _CLAIM_CLASS):
        return prepared, None
    prepared = _normalize_claim_prepared(prepared)
    # The bundled ontology calls statedAt a date, while Claim and migration
    # 0184 require a timestamp.  Keep a caller's timezone-aware datetime out
    # of the date violation; the mapper below preserves its offset.
    stated_at = node.attrs.get("r4:statedAt", node.attrs.get("stated_at"))
    if isinstance(stated_at, (date, datetime)) or (
        isinstance(stated_at, str) and len(stated_at) > 10
    ):
        prepared = replace(
            prepared,
            violations=tuple(
                item
                for item in prepared.violations
                if not (
                    item.code == "attr_datatype"
                    and item.detail in {"r4:statedAt", "stated_at"}
                )
            ),
        )
    refuse_if_enforcing(ctx, prepared.violations)
    return prepared, _claim_from_prepared(node, prepared)


async def _write_typed_claim(db: Any, claim: Claim) -> None:
    """Insert a new Claim, while retaining the node upsert's idempotence."""
    store = ClaimStore(conn=db)
    existing = await store.get_claim(claim.project_id, claim.claim_id)
    if existing is not None and replace(
        existing, created_at=claim.created_at, updated_at=claim.updated_at
    ) == claim:
        return
    await store.create_claim(claim)


def typed_edge_params(edge: KnowledgeEdge, prepared: PreparedEdge) -> list[Any]:
    """Parameters of :data:`UPSERT_TYPED_EDGE_SQL`."""
    return [
        edge.edge_id,
        edge.project_id,
        edge.source_id,
        edge.target_id,
        edge.relation_type,
        dict(prepared.content),
        edge.graph_id,
        edge.status,
        edge.confidence,
        prepared.relation_class,
    ]


def refuse_if_enforcing(ctx: TypingContext, violations: Iterable[Violation]) -> None:
    """Raise :class:`OntologyViolationError` for an enforce-mode graph."""
    found = tuple(violations)
    if ctx.enforcing and found:
        raise OntologyViolationError(found)


async def context_for(
    cache: SnapshotCache, db: Any, *, project_id: str, graph_id: str
) -> TypingContext | None:
    """The graph's typing context, or None when the registry is not seeded."""
    snapshot = await cache.fetch(db, project_id=project_id, graph_id=graph_id)
    return None if snapshot is None else TypingContext.from_snapshot(snapshot)


async def endpoint_classes(
    db: Any,
    project_id: str,
    graph_id: str,
    node_ids: Iterable[str],
    known: Mapping[str, str | None],
) -> dict[str, str | None]:
    """``node_id -> node_class`` for edge endpoints: ``known`` first (rows of
    the same batch), then the graph's stored rows."""
    wanted = sorted({n for n in node_ids if n not in known})
    found = dict(known)
    if wanted:
        is_default = graph_id == default_graph_id(project_id)
        for row in await db.fetch(
            NODE_CLASSES_SQL, wanted, project_id, graph_id, is_default
        ):
            found[row["node_id"]] = row["node_class"]
    return found


async def write_typed_node(
    db: Any, cache: SnapshotCache, node: KnowledgeNode, *, writer: str
) -> bool | None:
    """One typed node (``upsert_node`` path): whether the row was written
    (False: ``keep_established_sql``). None = registry not seeded and the
    caller must write :func:`untyped_fallback` itself."""
    ctx = await context_for(
        cache, db, project_id=node.project_id, graph_id=node_graph(node)
    )
    if ctx is None:
        return None
    prepared = prepare_row(ctx, _draft(node))
    prepared, claim = _typed_claim(node, prepared, ctx)
    refuse_if_enforcing(ctx, prepared.violations)
    status = await db.execute(UPSERT_TYPED_NODE_SQL, *typed_node_params(node, prepared))
    if claim is not None and row_written(status):
        await _write_typed_claim(db, claim)
    await record_gaps(db, graph_id=node_graph(node), writer=writer, gaps=prepared.gaps)
    return row_written(status)


async def write_typed_edge(
    db: Any, cache: SnapshotCache, edge: KnowledgeEdge, *, writer: str
) -> bool | None:
    """One typed edge (``upsert_edge`` path); None as :func:`write_typed_node`."""
    _refuse_blank_endpoints((edge,))
    graph_id = edge.graph_id or default_graph_id(edge.project_id)
    ctx = await context_for(cache, db, project_id=edge.project_id, graph_id=graph_id)
    if ctx is None:
        return None
    classes = await endpoint_classes(
        db, edge.project_id, graph_id, (edge.source_id, edge.target_id), {}
    )
    prepared = _prepare_typed_edge(ctx, edge, classes)
    _refuse_missing_endpoints((prepared,), prepared.violations)
    refuse_if_enforcing(ctx, prepared.violations)
    status = await db.execute(UPSERT_TYPED_EDGE_SQL, *typed_edge_params(edge, prepared))
    await record_gaps(db, graph_id=graph_id, writer=writer, gaps=prepared.gaps)
    return row_written(status)


def _check_duplicate_row_identities(batch: WriteBatch) -> None:
    """Reject repeated node or edge ids within this batch."""
    for kind, row_ids in (
        ("node", (node.node_id for node in batch.nodes)),
        ("edge", (edge.edge_id for edge in batch.edges)),
    ):
        seen: set[str] = set()
        for row_id in row_ids:
            if row_id in seen:
                raise ValueError(f"duplicate {kind}_id in typed batch: {row_id}")
            seen.add(row_id)


def check_batch(batch: WriteBatch) -> None:
    """Refuse a malformed batch by name (ValueError) before any write."""
    if batch.origin_actor not in ORIGIN_ACTORS:
        raise ValueError(f"unknown origin_actor {batch.origin_actor!r}")
    if not batch.graph_id or not batch.project_id or not batch.writer:
        raise ValueError("a write batch names graph_id, project_id and writer")
    rows: list[Any] = [*batch.nodes, *batch.edges]
    for row in rows:
        if row.project_id != batch.project_id or row.graph_id not in (
            "",
            batch.graph_id,
        ):
            raise ValueError(
                f"row outside the batch graph: {getattr(row, 'node_id', '') or row.edge_id}"
            )
    _check_duplicate_row_identities(batch)


def _in_graph(row: Any, graph_id: str) -> Any:
    return row if row.graph_id else replace(row, graph_id=graph_id)


@dataclass
class _Prepared:
    nodes: list[tuple[KnowledgeNode, PreparedNode]] = field(default_factory=list)
    edges: list[tuple[KnowledgeEdge, PreparedEdge]] = field(default_factory=list)

    def _results(self) -> list[PreparedNode | PreparedEdge]:
        return [p for _, p in self.nodes] + [p for _, p in self.edges]

    def violations(self) -> tuple[Violation, ...]:
        return tuple(v for p in self._results() for v in p.violations)

    def gaps(self) -> tuple[Gap, ...]:
        return tuple(g for p in self._results() for g in p.gaps)


async def _prepare_batch(db: Any, ctx: TypingContext, batch: WriteBatch) -> _Prepared:
    _refuse_blank_endpoints(batch.edges)
    out = _Prepared()
    for node in batch.nodes:
        row = _in_graph(node, batch.graph_id)
        out.nodes.append((row, prepare_row(ctx, _draft(row))))
    known = {row.node_id: p.node_class for row, p in out.nodes}
    ends = [n for e in batch.edges for n in (e.source_id, e.target_id)]
    classes = await endpoint_classes(db, batch.project_id, batch.graph_id, ends, known)
    for edge in batch.edges:
        row = _in_graph(edge, batch.graph_id)
        prepared = _prepare_typed_edge(ctx, row, classes)
        out.edges.append((row, prepared))
    _refuse_missing_endpoints((p for _, p in out.edges), out.violations())
    return out


async def write_batch(
    db: Any, cache: SnapshotCache, batch: WriteBatch
) -> WriteBatchResult | None:
    """The typed batch (module docstring) in the caller's transaction. None
    = registry not seeded; the caller writes the rows untyped."""
    check_batch(batch)
    _refuse_blank_endpoints(batch.edges)
    ctx = await context_for(
        cache, db, project_id=batch.project_id, graph_id=batch.graph_id
    )
    if ctx is None:
        return None
    prepared = await _prepare_batch(db, ctx, batch)
    refuse_if_enforcing(ctx, prepared.violations())
    nodes = [
        row_written(await db.execute(UPSERT_TYPED_NODE_SQL, *typed_node_params(node, p)))
        for node, p in prepared.nodes
    ]
    edges = [
        row_written(await db.execute(UPSERT_TYPED_EDGE_SQL, *typed_edge_params(edge, pe)))
        for edge, pe in prepared.edges
    ]
    gaps = await record_gaps(
        db, graph_id=batch.graph_id, writer=batch.writer, gaps=prepared.gaps()
    )
    result = WriteBatchResult(
        batch_id=batch.batch_id or f"kwb-{uuid.uuid4().hex}",
        ontology_ref=ctx.ontology_ref,
        mode=ctx.mode,
        counts={"nodes": sum(nodes), "edges": sum(edges)},
        violations=prepared.violations(),
        gaps=gaps,
        missing_required={
            n.node_id: p.missing_required
            for n, p in prepared.nodes
            if p.missing_required
        },
    )
    await record_batch(
        db,
        batch_id=result.batch_id,
        graph_id=batch.graph_id,
        project_id=batch.project_id,
        writer=batch.writer,
        origin_actor=batch.origin_actor,
        ontology_ref=result.ontology_ref,
        mode=result.mode,
        counts=result.counts,
        violations=result.violations,
    )
    return result
