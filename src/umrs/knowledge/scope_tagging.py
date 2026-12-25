"""Tag the graph rows a scoped understand pass wrote (ADR-108 D-4, S-W3a).

The node and edge upserts (``KnowledgeStore.upsert_node``/``upsert_edge``,
four SQL shapes with typed and search-text variants) are left as they are.
A scoped pass writes its rows and then runs the two statements below **on
the same connection, inside the same transaction**
(``knowledge_adapters._write_scoped_rows``), so a row is never committed
proposed-but-untagged.

Only rows the pass **adds** are tagged (:func:`missing_rows`, asked before the
upserts): a stored row keeps its tag or its lack of one, so a scoped writer
never takes a row out of other callers' answers
(``umrs.scopes.visibility``).

A document is one artifact per project however many callers ingest its bytes.
:func:`widen_document` runs when a second caller does: the tags of the stored
proposal become the scope both share, none for a caller without a scope, and
:func:`document_scope` gives a pass that was still running the same answer.
:func:`share_document` does it after each understand pass, for the caller who
came first and whose pass ran last. All take the artifact's row lock first.

A document discarded with its scope (``umrs.knowledge.scope_decisions``) comes
back when its bytes are ingested again, with the tag of that caller alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

#: $1 project_id, $2 node ids (text[]), $3 scope path.
TAG_NODES_SQL = (
    "UPDATE knowledge_nodes SET scope_path = $3"
    " WHERE project_id = $1 AND node_id = ANY($2::text[])"
    " AND scope_path IS NULL AND status = 'proposed'"
)
#: $1 project_id, $2 edge ids (text[]), $3 scope path.
TAG_EDGES_SQL = (
    "UPDATE knowledge_edges SET scope_path = $3"
    " WHERE project_id = $1 AND edge_id = ANY($2::text[])"
    " AND scope_path IS NULL AND status = 'proposed'"
)


_STORED_NODES_SQL = (
    "SELECT node_id FROM knowledge_nodes WHERE node_id = ANY($1::text[])"
)
_STORED_EDGES_SQL = (
    "SELECT edge_id FROM knowledge_edges WHERE edge_id = ANY($1::text[])"
)

_DOCUMENT_SCOPE_SQL = (
    "SELECT tier, scope_path FROM knowledge_artifacts"
    " WHERE artifact_id = $1 AND project_id = $2 FOR SHARE"
)
_LOCK_DOCUMENT_SQL = (
    "SELECT tier, scope_path, discard_event FROM knowledge_artifacts"
    " WHERE artifact_id = $1 AND project_id = $2 FOR NO KEY UPDATE"
)
# A run's record of the artifact has the artifact's id in the default graph.
_DOCUMENT_NODES = (
    "SELECT d.node_id FROM knowledge_nodes d WHERE d.project_id = $2"
    " AND (d.content->>'artifact_id' = $1 OR d.node_id = $1)"
    " AND d.graph_id = ANY($3::text[])"
)
#: Table -> (tier column, the rows of one document: $1 artifact, $2 project,
#: $3 graphs). The artifact is one row for every graph.
_DOCUMENT_ROWS = {
    "knowledge_artifacts": (
        "tier",
        "artifact_id = $1 AND project_id = $2 AND $3::text[] IS NOT NULL",
    ),
    "knowledge_nodes": ("status", f"node_id IN ({_DOCUMENT_NODES})"),
    "knowledge_edges": (
        "status",
        f"source_id IN ({_DOCUMENT_NODES}) AND target_id IN ({_DOCUMENT_NODES})",
    ),
}


def common_scope(a: str | None, b: str | None) -> str | None:
    """The deepest scope that holds both paths; None (no scope) when either
    is None or they share no level."""
    if not a or not b:
        return None
    shared: list[str] = []
    for left, right in zip(a.split("/"), b.split("/")):
        if left != right:
            break
        shared.append(left)
    return "/".join(shared) or None


async def missing_rows(
    db: Any, node_ids: Sequence[str], edge_ids: Sequence[str]
) -> tuple[list[str], list[str]]:
    """The given ids that are not stored yet: the rows a pass adds."""
    nodes = {row[0] for row in await db.fetch(_STORED_NODES_SQL, list(node_ids))}
    edges = {row[0] for row in await db.fetch(_STORED_EDGES_SQL, list(edge_ids))}
    return (
        [i for i in node_ids if i not in nodes],
        [i for i in edge_ids if i not in edges],
    )


async def document_scope(
    db: Any, project_id: str, artifact_id: str, scope_path: str
) -> str | None:
    """The tag of the rows a pass under ``scope_path`` adds to a document:
    its own scope, or what is left of it when another caller ingested the
    same bytes since. Holds the artifact's row against a widening until the
    pass commits."""
    row = await db.fetchrow(_DOCUMENT_SCOPE_SQL, artifact_id, project_id)
    if row is None or row["tier"] != "proposed":
        return scope_path
    return common_scope(row["scope_path"], scope_path)


async def lock_document(db: Any, project_id: str, artifact_id: str) -> Any:
    """The artifact's ``(tier, scope_path, discard_event)``, locked: the first
    statement of every transaction that changes the rows of a stored document."""
    return await db.fetchrow(_LOCK_DOCUMENT_SQL, artifact_id, project_id)


async def share_document(
    db: Any,
    project_id: str,
    artifact_id: str,
    graph_ids: Sequence[str],
    scope_path: str | None,
) -> int:
    """:func:`widen_document` for a caller the artifact is already visible
    to, else nothing: a job may name any artifact of the project, and only an
    ingest shows that its caller holds the bytes."""
    row = await lock_document(db, project_id, artifact_id)
    if row is None or (
        row["tier"] == "proposed"
        and (
            row["discard_event"]
            or common_scope(row["scope_path"], scope_path) != row["scope_path"]
        )
    ):
        return 0
    return await widen_document(db, project_id, artifact_id, graph_ids, scope_path)


async def widen_document(
    db: Any,
    project_id: str,
    artifact_id: str,
    graph_ids: Sequence[str],
    scope_path: str | None,
) -> int:
    """A caller under ``scope_path`` (None: no scope) ingested bytes the
    project holds: the document's tagged proposals in ``graph_ids`` become
    visible to it too. They stay proposed. The caller owns the transaction;
    returns the rows changed."""
    where = (artifact_id, project_id, list(graph_ids))
    await lock_document(db, project_id, artifact_id)
    changed = await _take_back(db, where, scope_path)
    for table, (tier, rows) in _DOCUMENT_ROWS.items():
        tagged = f"{rows} AND {tier} = 'proposed' AND scope_path"
        for (stored,) in await db.fetch(
            f"SELECT DISTINCT scope_path FROM {table} WHERE {tagged} IS NOT NULL",
            *where,
        ):
            shared = common_scope(stored, scope_path)
            if shared != stored:
                changed += updated_count(
                    await db.execute(
                        f"UPDATE {table} SET scope_path = $4 WHERE {tagged} = $5",
                        *where,
                        shared,
                        stored,
                    )
                )
    return changed


async def _take_back(
    db: Any, where: tuple[str, str, list[str]], scope_path: str | None
) -> int:
    """The document's discarded rows are current again, for ``scope_path``: the
    scope that discarded them has no claim left. Returns the rows changed."""
    changed = 0
    for table, (tier, rows) in _DOCUMENT_ROWS.items():
        status = await db.execute(
            f"UPDATE {table} SET scope_path = $4::text, discard_event = NULL "
            f"WHERE {rows} AND {tier} = 'proposed' AND discard_event IS NOT NULL",
            *where,
            scope_path,
        )
        changed += updated_count(status)
    return changed


async def discard_rows(
    db: Any, node_ids: Sequence[str], edge_ids: Sequence[str], event_id: str | None
) -> None:
    """Rows added to a discarded document are discarded with it, by the same
    event: a re-embed may cut more chunks than before. Nothing without one."""
    if not event_id:
        return
    for table, key, ids in (
        ("knowledge_nodes", "node_id", node_ids),
        ("knowledge_edges", "edge_id", edge_ids),
    ):
        await db.execute(
            f"UPDATE {table} SET discard_event = $2 "
            f"WHERE {key} = ANY($1::text[]) AND status = 'proposed'",
            list(ids),
            event_id,
        )


def updated_count(status: Any) -> int:
    """The row count of an asyncpg command status (``"UPDATE 3"`` gives 3).

    Anything else (None, ``""``, a status whose last word is not a
    non-negative integer such as ``"UPDATE"`` or ``"UPDATE x"``) gives 0.
    Surrounding whitespace is ignored.
    """
    words = str(status or "").strip().split()
    if not words or not (words[-1].isascii() and words[-1].isdecimal()):
        return 0
    return int(words[-1])


async def tag_graph_rows(
    db: Any,
    project_id: str,
    node_ids: Sequence[str],
    edge_ids: Sequence[str],
    scope_path: str,
) -> tuple[int, int]:
    """Tag the given untagged proposed rows with ``scope_path``;
    ``(nodes tagged, edges tagged)``.

    ``db`` is an asyncpg connection (or anything with
    ``async execute(sql, *args) -> str``); the caller owns the transaction.
    Runs ``TAG_NODES_SQL`` with ``(project_id, list(node_ids), scope_path)``
    only when ``node_ids`` is non-empty, then ``TAG_EDGES_SQL`` with
    ``(project_id, list(edge_ids), scope_path)`` only when ``edge_ids`` is
    non-empty; an empty list sends no statement and counts 0. Counts come
    from :func:`updated_count` of each command status. An empty
    ``scope_path`` raises ``ValueError`` before any statement (the root
    scope is never written as a tag). Errors from ``db`` propagate.
    """
    if not scope_path:
        raise ValueError("scope_path must not be empty")

    nodes_tagged = 0
    edges_tagged = 0
    if node_ids:
        nodes_tagged = updated_count(
            await db.execute(TAG_NODES_SQL, project_id, list(node_ids), scope_path)
        )
    if edge_ids:
        edges_tagged = updated_count(
            await db.execute(TAG_EDGES_SQL, project_id, list(edge_ids), scope_path)
        )
    return nodes_tagged, edges_tagged


__all__ = [
    "TAG_EDGES_SQL",
    "TAG_NODES_SQL",
    "common_scope",
    "discard_rows",
    "document_scope",
    "lock_document",
    "missing_rows",
    "share_document",
    "tag_graph_rows",
    "updated_count",
    "widen_document",
]
