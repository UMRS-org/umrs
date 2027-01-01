"""Knowledge graph registry + graph-extension proposals (sync, psycopg2).

Phase 1/3 of the multi-graph capability
(docs/history/knowledge-graph-convergence-2026-08-14.md).

This module holds the *registry* (first-class graph identity) and the
*proposal* gate (staged, approval-required graph extensions). Storage
diversity note: ``KnowledgeStore`` (asyncpg) remains the write/derived-graph
authority for ``knowledge_nodes``/``knowledge_edges``; this module is sync
because the durable-jobs pool (psycopg2 ``ThreadedConnectionPool``) is the
sync resource available in API workers and matches the ``search_api`` sync
backend port used by the K3 facade.

CRITICAL: No imports from ``umrs.api`` or ``umrs.server``.
Only stdlib + logging imports (mirrored on the canonical store pool rule).
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from umrs.knowledge.agent_find import STATEMENT_TIMEOUT_MS
from umrs.scopes.visibility import NO_SCOPE, ReadScope

logger = logging.getLogger(__name__)

_CONTENT_READ_PREFIX = (
    "SET TRANSACTION READ ONLY; "
    f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}; "
)

GRAPH_STATUSES: frozenset[str] = frozenset({"active", "archived"})
PROPOSAL_STATUSES: frozenset[str] = frozenset(
    {"pending", "approved", "declined", "executed"}
)


def default_graph_id(project_id: str) -> str:
    """Deterministic default-graph id for a project.

    Pure function — no registry row lookup needed for the write path.
    Existing projects automatically project to this graph (backward compat).
    """
    return "g-" + hashlib.sha256(f"project:{project_id}".encode()).hexdigest()[:16]


def graph_id_is_default(graph_id: str, project_id: str | None) -> bool:
    """True when ``graph_id`` is the deterministic default for ``project_id``."""
    if not project_id:
        return False
    return graph_id == default_graph_id(project_id)


class GraphAccessChanged(Exception):
    """Raised when the access list is no longer the one the caller judged."""


def _access_list(value: Any) -> list[str]:
    """A stored access column as a list of entries; anything else is []."""
    if isinstance(value, str):
        value = json.loads(value)
    return [str(entry) for entry in value] if isinstance(value, list) else []


def _iso(value: Any) -> str | None:
    """Serialize a datetime-ish column value; None/str pass through safely."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _row_to_graph(row: dict[str, Any]) -> KnowledgeGraphMeta:
    data = dict(row)
    for key in ("provenance",):
        if isinstance(data.get(key), str):
            data[key] = json.loads(data[key])
    data["access"] = _access_list(data.get("access"))
    return KnowledgeGraphMeta(**data)


def _row_to_proposal(row: dict[str, Any]) -> GraphExtensionProposal:
    data = dict(row)
    for key in (
        "missing_information",
        "source_artifacts",
        "proposed_operations",
        "execution",
    ):
        if isinstance(data.get(key), str):
            data[key] = json.loads(data[key])
    return GraphExtensionProposal(**data)


@dataclass(frozen=True)
class KnowledgeGraphMeta:
    """Row from the knowledge_graphs registry table."""

    graph_id: str
    name: str
    description: str = ""
    owner_id: str = ""
    project_id: str | None = None
    kind: str = "project"
    status: str = "active"
    ontology_id: str | None = None
    ontology_version: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    access: list[str] = field(default_factory=list)
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "description": self.description,
            "owner_id": self.owner_id,
            "project_id": self.project_id,
            "kind": self.kind,
            "status": self.status,
            "ontology_id": self.ontology_id,
            "ontology_version": self.ontology_version,
            "provenance": self.provenance,
            "access": list(self.access),
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


@dataclass(frozen=True)
class GraphExtensionProposal:
    """Row from knowledge_graph_proposals — staged mutation request."""

    proposal_id: str
    target_graph_id: str
    reason: str = ""
    missing_information: list[Any] = field(default_factory=list)
    source_artifacts: list[Any] = field(default_factory=list)
    proposed_operations: list[Any] = field(default_factory=list)
    created_by: str = ""
    session_id: str = ""
    status: str = "pending"
    decided_by: str = ""
    decided_at: datetime | None = None
    execution: dict[str, Any] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "target_graph_id": self.target_graph_id,
            "reason": self.reason,
            "missing_information": self.missing_information,
            "source_artifacts": self.source_artifacts,
            "proposed_operations": self.proposed_operations,
            "created_by": self.created_by,
            "session_id": self.session_id,
            "status": self.status,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
            "execution": self.execution,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class _SyncPoolStore:
    """Shared psycopg2 pool plumbing (canonical store pool, mirrors the registry's contract)."""

    def __init__(self, db_pool: Any) -> None:
        self._pool = db_pool

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        conn = self._pool.getconn()
        try:
            with conn:
                yield conn
        finally:
            self._pool.putconn(conn)

    @contextmanager
    def _cursor(self) -> Iterator[Any]:
        from psycopg2.extras import RealDictCursor

        with self._conn() as conn:
            yield conn.cursor(cursor_factory=RealDictCursor)


_GRAPH_COLUMNS = (
    "graph_id, name, description, owner_id, project_id, kind, status, "
    "ontology_id, ontology_version, provenance, access, created_at, updated_at"
)


class GraphRegistryStore(_SyncPoolStore):
    """Registry of first-class knowledge graphs (migration 0069)."""

    def ensure_default_graph(
        self, project_id: str, owner_id: str = ""
    ) -> KnowledgeGraphMeta:
        """Idempotently materialize the default project graph row."""
        gid = default_graph_id(project_id)
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO knowledge_graphs "
                "(graph_id, name, description, owner_id, project_id, kind) "
                "VALUES (%s, %s, %s, %s, %s, 'project') "
                "ON CONFLICT (graph_id) DO NOTHING",
                (
                    gid,
                    project_id,
                    f"Default knowledge graph for project {project_id}",
                    owner_id,
                    project_id,
                ),
            )
        graph = self.get_graph(gid)
        assert graph is not None  # insert-on-conflict guarantees presence
        return graph

    def create_graph(
        self,
        name: str,
        *,
        description: str = "",
        owner_id: str = "",
        project_id: str | None = None,
        kind: str = "research",
        ontology_id: str | None = None,
        ontology_version: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> KnowledgeGraphMeta:
        """Create a named, independent knowledge graph."""
        graph_id = "g-" + uuid.uuid4().hex[:16]
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO knowledge_graphs "
                "(graph_id, name, description, owner_id, project_id, kind, "
                " ontology_id, ontology_version, provenance) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)",
                (
                    graph_id,
                    name,
                    description,
                    owner_id,
                    project_id,
                    kind,
                    ontology_id,
                    ontology_version,
                    json.dumps(provenance or {}),
                ),
            )
        graph = self.get_graph(graph_id)
        assert graph is not None
        return graph

    def get_graph(self, graph_id: str) -> KnowledgeGraphMeta | None:
        """Fetch one graph by id; None when absent."""
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs WHERE graph_id = %s",
                (graph_id,),
            )
            row = cur.fetchone()
        return _row_to_graph(row) if row else None

    def resolve_graph(self, identifier: str) -> KnowledgeGraphMeta | None:
        """Resolve by exact id, else exact case-insensitive name (active first)."""
        graph = self.get_graph(identifier)
        if graph is not None:
            return graph
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
                "WHERE lower(name) = lower(%s) "
                "ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, created_at "
                "LIMIT 1",
                (identifier,),
            )
            row = cur.fetchone()
        return _row_to_graph(row) if row else None

    def graph_candidates(self, identifier: str) -> list[KnowledgeGraphMeta]:
        """Every graph an identifier may name: the exact id, else every graph of
        that (case-insensitive) name, active first. Names are not unique across
        projects, so a caller takes the first candidate it may read — with
        ``resolve_graph``'s single match, another project's older graph of the
        same name hid the caller's own."""
        graph = self.get_graph(identifier)
        if graph is not None:
            return [graph]
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
                "WHERE lower(name) = lower(%s) "
                "ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, created_at",
                (identifier,),
            )
            rows = cur.fetchall()
        return [_row_to_graph(row) for row in rows]

    def graph_content(
        self,
        graph_id: str,
        *,
        node_limit: int = 200,
        edge_limit: int = 400,
        reads: ReadScope = NO_SCOPE,
    ) -> dict[str, Any]:
        """Bounded node+edge read for one registered graph (visualization).

        Legacy fallback: rows with ``graph_id = ''`` count as members of the
        owning project's default graph (same rule KnowledgeStore.list_nodes
        applies), so default graphs of pre-0069 projects still render.
        ``reads``: the caller's work-level scope (ADR-108 D-4).
        """
        with self._cursor() as cur:
            meta = self._content_graph(cur, graph_id)
            if meta is None:
                raise KeyError(f"Graph {graph_id} not found")
            legacy_default = bool(
                meta.project_id and graph_id_is_default(meta.graph_id, meta.project_id)
            )
            scope = (graph_id, legacy_default, meta.project_id)
            node_rows = self._content_nodes(cur, scope, node_limit + 1, reads)
            edge_rows = self._content_edges(cur, scope, edge_limit + 1, reads)
            return {
                "graph_id": meta.graph_id,
                "name": meta.name,
                "kind": meta.kind,
                "project_id": meta.project_id,
                "owner_id": meta.owner_id,
                "nodes": [_content_node_dict(row) for row in node_rows[:node_limit]],
                "edges": [_content_edge_dict(row) for row in edge_rows[:edge_limit]],
                "truncated": (
                    len(node_rows) > node_limit or len(edge_rows) > edge_limit
                ),
            }

    def _content_graph(self, cur: Any, identifier: str) -> KnowledgeGraphMeta | None:
        """Resolve a graph without leaving the content read transaction."""
        cur.execute(
            _CONTENT_READ_PREFIX
            + f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs WHERE graph_id = %s",
            (identifier,),
        )
        row = cur.fetchone()
        if row:
            return _row_to_graph(row)
        cur.execute(
            f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
            "WHERE lower(name) = lower(%s) "
            "ORDER BY CASE WHEN status = 'active' THEN 0 ELSE 1 END, created_at "
            "LIMIT 1",
            (identifier,),
        )
        row = cur.fetchone()
        return _row_to_graph(row) if row else None

    def _content_nodes(
        self,
        cur: Any,
        scope: tuple[str, bool, str | None],
        limit: int,
        reads: ReadScope,
    ) -> list[Any]:
        """Graph-scope (+ legacy default-fallback) node rows for graph_content."""
        visible, params = reads.rows()
        cur.execute(
            "SELECT node_id, project_id, label, node_type, created_at, graph_id, "
            "status, confidence "
            "FROM knowledge_nodes "
            "WHERE (graph_id = %s OR (%s AND graph_id = '' AND project_id = %s)) "
            f"AND {visible} ORDER BY created_at DESC LIMIT %s",
            (*scope, *params, limit),
        )
        return cur.fetchall()

    def _content_edges(
        self,
        cur: Any,
        scope: tuple[str, bool, str | None],
        limit: int,
        reads: ReadScope,
    ) -> list[Any]:
        """Graph-scope (+ legacy default-fallback) edge rows for graph_content."""
        visible, params = reads.edges()
        cur.execute(
            "SELECT edge_id, source_id, target_id, relation_type, created_at, graph_id, "
            "status, confidence "
            "FROM knowledge_edges "
            "WHERE (graph_id = %s OR (%s AND graph_id = '' AND project_id = %s)) "
            f"AND {visible} ORDER BY created_at DESC LIMIT %s",
            (*scope, *params, limit),
        )
        return cur.fetchall()

    def list_graphs(
        self,
        *,
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 200,
    ) -> list[KnowledgeGraphMeta]:
        """List graphs with optional project/status filters."""
        conditions, params = ["1=1"], []
        if project_id:
            conditions.append("project_id = %s")
            params.append(project_id)
        if status:
            conditions.append("status = %s")
            params.append(status)
        where = " AND ".join(conditions)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
                f"WHERE {where} ORDER BY created_at, graph_id LIMIT %s",
                (*params, limit),
            )
            rows = cur.fetchall()
        return [_row_to_graph(row) for row in rows]

    def list_brief_graphs(
        self,
        project_id: str,
        owner_id: str,
        *,
        status: str = "active",
        limit: int = 1000,
    ) -> list[KnowledgeGraphMeta]:
        """A project's graphs, the system graphs and one owner's unbound
        graphs, filtered in SQL (ADR-105 S4 agent brief: a global pre-filter
        cap understated the totals). Readability is still the caller's check."""
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
                "WHERE status = %s AND (project_id = %s OR ("
                "COALESCE(project_id, '') = '' AND (kind = 'system' OR owner_id = %s)"
                ")) ORDER BY created_at LIMIT %s",
                (status, project_id, owner_id, limit),
            )
            rows = cur.fetchall()
        return [_row_to_graph(row) for row in rows]

    def search_graphs(
        self,
        query: str,
        *,
        project_id: str | None = None,
        limit: int = 50,
    ) -> list[KnowledgeGraphMeta]:
        """Active graphs whose name/description match the query text."""
        pattern = f"%{query}%"
        base = (
            f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
            "WHERE status = 'active' "
            "AND (name ILIKE %s OR description ILIKE %s OR graph_id ILIKE %s)"
        )
        with self._cursor() as cur:
            if project_id:
                cur.execute(
                    base + " AND project_id = %s ORDER BY created_at LIMIT %s",
                    (pattern, pattern, pattern, project_id, limit),
                )
            else:
                cur.execute(
                    base + " ORDER BY created_at LIMIT %s",
                    (pattern, pattern, pattern, limit),
                )
            rows = cur.fetchall()
        return [_row_to_graph(row) for row in rows]

    def update_graph(
        self,
        graph_id: str,
        *,
        description: str | None = None,
        kind: str | None = None,
        ontology_id: str | None = None,
        ontology_version: str | None = None,
    ) -> KnowledgeGraphMeta | None:
        """Patch mutable metadata; returns the updated row (None if absent)."""
        sets, params = [], []
        for column, value in (
            ("description", description),
            ("kind", kind),
            ("ontology_id", ontology_id),
            ("ontology_version", ontology_version),
        ):
            if value is not None:
                sets.append(f"{column} = %s")
                params.append(value)
        if sets:
            with self._cursor() as cur:
                cur.execute(
                    f"UPDATE knowledge_graphs SET {', '.join(sets)}, "
                    "updated_at = now() WHERE graph_id = %s",
                    (*params, graph_id),
                )
        return self.get_graph(graph_id)

    def set_status(self, graph_id: str, status: str) -> KnowledgeGraphMeta | None:
        """Lifecycle transition (active|archived). Hard delete intentionally absent."""
        if status not in GRAPH_STATUSES:
            raise ValueError(f"invalid graph status {status!r}")
        with self._cursor() as cur:
            cur.execute(
                "UPDATE knowledge_graphs SET status = %s, updated_at = now() "
                "WHERE graph_id = %s",
                (status, graph_id),
            )
        return self.get_graph(graph_id)

    def list_shared_graphs(
        self,
        *,
        status: str | None = None,
        limit: int = 500,
    ) -> list[KnowledgeGraphMeta]:
        """Rows carrying a non-empty access list (ADR-080) — the candidates
        a caller may reach beyond their tier; the route filters by
        ``access_admits`` before anything is disclosed."""
        conditions, params = ["access != '[]'::jsonb"], []
        if status:
            conditions.append("status = %s")
            params.append(status)
        where = " AND ".join(conditions)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
                f"WHERE {where} ORDER BY created_at LIMIT %s",
                (*params, limit),
            )
            rows = cur.fetchall()
        return [_row_to_graph(row) for row in rows]

    def list_graphs_by_id(
        self, graph_ids: list[str], *, status: str | None = None
    ) -> list[KnowledgeGraphMeta]:
        """The rows of these ids; an id without a row is left out."""
        where = "graph_id = ANY(%s)"
        params: list[Any] = [graph_ids]
        if status:
            where += " AND status = %s"
            params.append(status)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_GRAPH_COLUMNS} FROM knowledge_graphs "
                f"WHERE {where} ORDER BY created_at",
                tuple(params),
            )
            rows = cur.fetchall()
        return [_row_to_graph(row) for row in rows]

    def set_access(
        self, graph_id: str, access: list[str], *, judged: list[str] | None = None
    ) -> KnowledgeGraphMeta | None:
        """Replace the row's ADR-080 access list (validated upstream).

        *judged* is the list the share gate read: when it was changed since,
        nothing is written and GraphAccessChanged is raised.
        """
        with self._cursor() as cur:
            if judged is not None:
                _check_judged_access(cur, graph_id, judged)
            cur.execute(
                "UPDATE knowledge_graphs SET access = %s::jsonb, updated_at = now() "
                "WHERE graph_id = %s",
                (json.dumps(list(access)), graph_id),
            )
        return self.get_graph(graph_id)


def _check_judged_access(cur: Any, graph_id: str, judged: list[str]) -> None:
    """Lock the graph row and compare its access list with *judged*."""
    cur.execute(
        "SELECT access FROM knowledge_graphs WHERE graph_id = %s FOR UPDATE",
        (graph_id,),
    )
    row = cur.fetchone()
    if row is not None and _access_list(row["access"]) != judged:
        raise GraphAccessChanged(graph_id)


_PROPOSAL_COLUMNS = (
    "proposal_id, target_graph_id, reason, missing_information, source_artifacts, "
    "proposed_operations, created_by, session_id, status, decided_by, decided_at, "
    "execution, created_at, updated_at"
)


#: Proposal counts per graph. ``declined`` includes the ones the retention pass
#: deleted (ADR-118 D-6), so a purge leaves the acceptance rate as it was.
PROPOSAL_COUNTS_SQL = (
    "SELECT g.graph_id AS target_graph_id,"
    " COUNT(*) FILTER (WHERE p.status IN ('approved','executed')) AS accepted,"
    " COUNT(*) FILTER (WHERE p.status = 'declined')"
    " + g.purged_declined_proposals AS declined,"
    " COUNT(*) FILTER (WHERE p.status = 'pending') AS pending"
    " FROM knowledge_graphs g"
    " LEFT JOIN knowledge_graph_proposals p ON p.target_graph_id = g.graph_id"
    " GROUP BY g.graph_id"
    " HAVING COUNT(p.proposal_id) + g.purged_declined_proposals > 0"
)


class ProposalStore(_SyncPoolStore):
    """Store for staged, approval-gated graph-extension proposals."""

    def _get(self, cur: Any, proposal_id: str) -> GraphExtensionProposal | None:
        cur.execute(
            f"SELECT {_PROPOSAL_COLUMNS} FROM knowledge_graph_proposals "
            "WHERE proposal_id = %s",
            (proposal_id,),
        )
        row = cur.fetchone()
        return _row_to_proposal(row) if row else None

    def create_proposal(
        self,
        target_graph_id: str,
        *,
        reason: str = "",
        missing_information: list[Any] | None = None,
        source_artifacts: list[Any] | None = None,
        proposed_operations: list[Any] | None = None,
        created_by: str = "",
        session_id: str = "",
    ) -> GraphExtensionProposal:
        """Stage a new pending proposal."""
        proposal_id = "gp-" + uuid.uuid4().hex[:16]
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO knowledge_graph_proposals "
                "(proposal_id, target_graph_id, reason, missing_information, "
                " source_artifacts, proposed_operations, created_by, session_id) "
                "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s)",
                (
                    proposal_id,
                    target_graph_id,
                    reason,
                    json.dumps(missing_information or []),
                    json.dumps(source_artifacts or []),
                    json.dumps(proposed_operations or []),
                    created_by,
                    session_id,
                ),
            )
            proposal = self._get(cur, proposal_id)
        assert proposal is not None
        return proposal

    def get_proposal(self, proposal_id: str) -> GraphExtensionProposal | None:
        """Fetch one proposal; None when absent."""
        with self._cursor() as cur:
            return self._get(cur, proposal_id)

    def list_proposals(
        self,
        *,
        target_graph_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[GraphExtensionProposal]:
        """List proposals with optional target/status filters."""
        conditions, params = ["1=1"], []
        if target_graph_id:
            conditions.append("target_graph_id = %s")
            params.append(target_graph_id)
        if status:
            conditions.append("status = %s")
            params.append(status)
        where = " AND ".join(conditions)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {_PROPOSAL_COLUMNS} FROM knowledge_graph_proposals "
                f"WHERE {where} ORDER BY created_at DESC LIMIT %s",
                (*params, limit),
            )
            rows = cur.fetchall()
        return [_row_to_proposal(row) for row in rows]

    def acceptance_stats(self, *, target_graph_id: str | None = None) -> dict:
        """Proposal acceptance rate (gap row D-44).

        accepted = approved + executed (executed proposals were decided yes and
        then applied); declined counts decided-no. rate = accepted /
        (accepted + declined) when anything was decided — 0-pending graphs
        report rate=None (an empty past is no signal, never a fake 100%).
        """
        with self._cursor() as cur:
            cur.execute(
                "SELECT SUM(accepted) AS accepted, SUM(declined) AS declined,"
                " SUM(pending) AS pending"
                f" FROM ({PROPOSAL_COUNTS_SQL}) c"
                " WHERE (%s::text IS NULL OR target_graph_id = %s)",
                (target_graph_id, target_graph_id),
            )
            # _cursor is a RealDictCursor: rows are mappings (indexing them by
            # position made the live route a 500 — TC-03).
            row = cur.fetchone() or {}
        accepted, declined, pending = (
            int(row.get(key) or 0) for key in ("accepted", "declined", "pending")
        )
        decided = accepted + declined
        return {
            "accepted": accepted,
            "declined": declined,
            "pending": pending,
            "decided": decided,
            "acceptance_rate": (accepted / decided) if decided else None,
        }

    def decide(
        self,
        proposal_id: str,
        *,
        approved: bool,
        decided_by: str,
    ) -> GraphExtensionProposal | None:
        """Persist an approval decision (pending-only).

        Returns the updated proposal, or the current row unchanged when it
        was already decided (callers surface 409 for mismatched re-decisions).
        """
        new_status = "approved" if approved else "declined"
        with self._cursor() as cur:
            cur.execute(
                "UPDATE knowledge_graph_proposals "
                "SET status = %s, decided_by = %s, decided_at = now(), "
                "    updated_at = now() "
                "WHERE proposal_id = %s AND status = 'pending'",
                (new_status, decided_by, proposal_id),
            )
            return self._get(cur, proposal_id)

    def mark_executed(
        self,
        proposal_id: str,
        execution: dict[str, Any],
    ) -> GraphExtensionProposal | None:
        """Record execution provenance after an approved mutation ran."""
        with self._cursor() as cur:
            cur.execute(
                "UPDATE knowledge_graph_proposals "
                "SET status = 'executed', execution = %s::jsonb, updated_at = now() "
                "WHERE proposal_id = %s AND status = 'approved'",
                (json.dumps(execution), proposal_id),
            )
            return self._get(cur, proposal_id)


def _content_node_dict(row: Any) -> dict[str, Any]:
    """Wire-shape node for graph_content (id/name/type aliases + provenance)."""
    return {
        "id": str(row["node_id"]),
        "node_id": str(row["node_id"]),
        "name": str(row.get("label") or row["node_id"]),
        "label": str(row.get("label") or row["node_id"]),
        "type": str(row.get("node_type") or "knowledge"),
        "project_id": str(row.get("project_id") or ""),
        "graph_id": str(row.get("graph_id") or ""),
        "created_at": _iso(row.get("created_at")),
        **_content_review_fields(row),
    }


def _content_edge_dict(row: Any) -> dict[str, Any]:
    """Wire-shape edge for graph_content (from/to/label/type aliases)."""
    return {
        "from": str(row["source_id"]),
        "to": str(row["target_id"]),
        "label": str(row.get("relation_type") or "related"),
        "type": str(row.get("relation_type") or "related"),
        "graph_id": str(row.get("graph_id") or ""),
        "created_at": _iso(row.get("created_at")),
        **_content_review_fields(row),
    }


def _content_review_fields(row: Any) -> dict[str, Any]:
    """Read review fields when present, retaining legacy row compatibility."""
    if "status" not in row and "confidence" not in row:
        return {}
    confidence = row.get("confidence")
    return {
        "status": row.get("status"),
        "confidence": float(confidence) if confidence is not None else None,
    }
