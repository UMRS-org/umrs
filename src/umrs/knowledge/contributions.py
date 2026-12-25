"""Artifact contributions: who added an artifact to which graph (K1.2).

Migration 0129. Artifacts are deduplicated per project, so the artifact row
cannot say who added it or to which graph; one contribution row per
(artifact, graph, contributor) can. Every artifact insert site records one,
including when the insert returned an existing (deduplicated) artifact.

The rows are also how the artifact listing (``GET /k2/artifacts``, K1.2),
the rag facade's document listing and corpus statistics (``GET
/rag/documents``, ``GET /rag/stats``, K1.3) and the artifact delete (review
of K1 part A, 2026-10-24) apply the
graph-readable predicate the retrieve verb uses
(``api.rag_retrieve.graph_hidden``): an artifact is readable through a
contribution in a graph the caller may read, so a member never lists or
deletes another member's personal-graph artifact. The delete also reads from
them who may delete what (ADR-118 D-4,
``artifact_delete.contribution_graphs``). Lineage and export do not
apply it yet (knowledge plan K2/K4). An artifact with no contribution row is
listed nowhere (fail closed); the backfill
(:mod:`umrs.knowledge.contribution_backfill`) gives legacy artifacts theirs.

An untraced placeholder (``user_id ''``) says that somebody nobody can name
holds the artifact, so adding the same bytes again keeps it, and writes the
missing ones (:data:`KEEP_UNTRACED_SQL`): otherwise a member became the sole
contributor of an artifact somebody else added, and could delete it.

The predicate is an allowlist: the caller's readable graphs are computed
first and the query keeps only contributions in them, so a contribution
written in between, in a graph the scope never saw, is not listed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from umrs.scopes.visibility import NO_SCOPE, ReadScope, current_sql

from .graph_registry import default_graph_id

logger = logging.getLogger(__name__)

#: Rows written for an artifact nobody can be named for. Only the upload that
#: wrote the artifact row replaces them (:attr:`Contribution.minted`).
PLACEHOLDER_ORIGIN = "unknown"


@dataclass(frozen=True)
class Contribution:
    """One (artifact, graph, contributor) row."""

    artifact_id: str
    graph_id: str
    project_id: str
    user_id: str = ""
    origin_actor: str = PLACEHOLDER_ORIGIN
    title: str = ""
    #: This upload wrote the artifact row, so nobody held the artifact before.
    #: Leave it False when that is not certain: the placeholders then stay.
    minted: bool = False

    def params(self) -> tuple[str, ...]:
        return (
            self.artifact_id,
            self.graph_id,
            self.project_id,
            self.user_id,
            self.origin_actor or PLACEHOLDER_ORIGIN,
            self.title[:500],
        )


@dataclass(frozen=True)
class ArtifactFilters:
    """``/k2/artifacts`` filters; ``None`` = no filter (status defaults active)."""

    kind: str | None = None
    status: str | None = "active"
    created_by: str | None = None
    since: datetime | None = None
    graph_id: str | None = None


def origin_for(spec_origin: Any, user_id: str) -> str:
    """The origin a write records: the request's actor when it named one
    (``user`` or ``agent``: :func:`umrs.knowledge.actors.normalize_actor`),
    else ``user`` for an attributed write and ``unknown`` otherwise."""
    from .actors import normalize_actor

    if str(spec_origin or "").strip():
        return normalize_actor(spec_origin)
    return "user" if user_id else PLACEHOLDER_ORIGIN


def title_for(metadata: Any, fallback: str = "") -> str:
    """A human title from artifact metadata (filename first), else *fallback*."""
    meta = metadata if isinstance(metadata, dict) else {}
    for key in ("filename", "source_name", "title", "name"):
        value = str(meta.get(key) or "").strip()
        if value:
            return value
    return fallback.rsplit("/", 1)[-1]


_INSERT_SQL = """INSERT INTO knowledge_artifact_contributions
       (artifact_id, graph_id, project_id, user_id, origin_actor, title)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (artifact_id, graph_id, user_id) DO NOTHING"""

_DROP_PLACEHOLDERS_SQL = """DELETE FROM knowledge_artifact_contributions
 WHERE artifact_id = $1 AND user_id = '' AND origin_actor = 'unknown'"""

#: A placeholder in every graph that holds nodes of the artifact (``$1``) and
#: no contribution (``$3``: the project's default graph, which also owns the
#: legacy '' rows). An artifact with neither nodes nor contributions gets one
#: in graph '', which no listing reads: its holder's graph is not known.
KEEP_UNTRACED_SQL = """INSERT INTO knowledge_artifact_contributions
       (artifact_id, graph_id, project_id, user_id, origin_actor, title)
WITH held AS (
    SELECT COALESCE(NULLIF(graph_id, ''), $3::text) AS graph_id
      FROM knowledge_artifact_contributions
     WHERE artifact_id = $1::text AND (graph_id <> '' OR user_id <> '')
), derived AS (
    SELECT COALESCE(NULLIF(graph_id, ''), $3::text) AS graph_id
      FROM knowledge_nodes
     WHERE project_id = $2::text AND content->>'artifact_id' = $1::text
), missing AS (
    SELECT graph_id FROM derived EXCEPT SELECT graph_id FROM held
    UNION ALL
    SELECT '' WHERE NOT EXISTS (SELECT 1 FROM derived) AND NOT EXISTS (
        SELECT 1 FROM knowledge_artifact_contributions WHERE artifact_id = $1::text)
)
SELECT $1::text, graph_id, $2::text, '', 'unknown', '' FROM missing
ON CONFLICT (artifact_id, graph_id, user_id) DO NOTHING"""

_ARTIFACT_STORED_SQL = "SELECT 1 FROM knowledge_artifacts WHERE artifact_id = $1"

#: False when a contributor removed the artifact from the graphs ``$2`` and
#: nobody has added it there since. An artifact or a graph without any
#: contribution row is not refused: no removal was recorded for it.
STILL_CONTRIBUTED_SQL = """SELECT EXISTS (
    SELECT 1 FROM knowledge_artifact_contributions
     WHERE artifact_id = $1 AND graph_id = ANY($2::text[])
) OR NOT EXISTS (
    SELECT 1 FROM knowledge_events
     WHERE artifact_id = $1 AND event_type = 'deleted'
       AND details->'graph_ids' ?| $2::text[]
)"""


async def artifact_stored(pool: Any, artifact_id: str) -> bool:
    """Whether a row of that id exists, in any project or status. A site whose
    artifact ids come from outside asks before it inserts; True when the read
    fails (:attr:`Contribution.minted` then stays False)."""
    try:
        async with pool.acquire() as conn:
            return bool(await conn.fetchval(_ARTIFACT_STORED_SQL, artifact_id))
    except Exception as exc:  # noqa: BLE001 — fail closed
        logger.warning("artifact %s: existing row unreadable: %s", artifact_id, exc)
        return True


async def record_contribution(conn: Any, contribution: Contribution) -> None:
    """Write one contribution on an asyncpg connection (idempotent). The
    untraced contributors stay beside it, unless this upload wrote the
    artifact row: a placeholder there is its own."""
    if not contribution.minted:
        await conn.execute(
            KEEP_UNTRACED_SQL,
            contribution.artifact_id,
            contribution.project_id,
            default_graph_id(contribution.project_id),
        )
    await conn.execute(_INSERT_SQL, *contribution.params())
    if contribution.minted and contribution.user_id:
        await conn.execute(_DROP_PLACEHOLDERS_SQL, contribution.artifact_id)


async def record_with_pool(pool: Any, contribution: Contribution) -> bool:
    """Best-effort write through an asyncpg pool; False (logged) on failure.

    A failed write never fails the artifact's own write: the artifact is
    then listed nowhere until the backfill or a later contribution names it
    (fail closed), and the warning says which."""
    try:
        async with pool.acquire() as conn:
            await record_contribution(conn, contribution)
        return True
    except Exception as exc:  # noqa: BLE001 — attribution never fails the write
        logger.warning(
            "contribution not recorded: artifact=%s graph=%s user=%s: %s",
            contribution.artifact_id,
            contribution.graph_id,
            contribution.user_id,
            exc,
        )
        return False


_SYNC_INSERT_SQL = """INSERT INTO knowledge_artifact_contributions
       (artifact_id, graph_id, project_id, user_id, origin_actor, title)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (artifact_id, graph_id, user_id) DO NOTHING"""


def record_contribution_sync(cur: Any, contribution: Contribution) -> None:
    """One row on a psycopg cursor (the caller's transaction): the untraced
    mints and the backfill, which names every row it writes itself."""
    cur.execute(_SYNC_INSERT_SQL, contribution.params())


def record_contribution_guarded_sync(cur: Any, contribution: Contribution) -> bool:
    """:func:`record_contribution_sync` inside a savepoint; False (logged)
    when it fails, and the caller's transaction goes on.

    The sync sites (the rag executor's mint, the legacy canonization) write
    inside the artifact's own transaction: an executor running against a
    database without 0129 rolled the whole mint back (review of K1 part A).
    The artifact is then listed nowhere until the backfill names it.
    """
    cur.execute("SAVEPOINT k1_contribution")
    try:
        record_contribution_sync(cur, contribution)
    except Exception as exc:  # noqa: BLE001 — attribution never fails the write
        cur.execute("ROLLBACK TO SAVEPOINT k1_contribution")
        logger.warning(
            "contribution not recorded: artifact=%s graph=%s: %s",
            contribution.artifact_id,
            contribution.graph_id,
            exc,
        )
        return False
    cur.execute("RELEASE SAVEPOINT k1_contribution")
    return True


# ── reads through the graph-readable predicate ──────────────────────────────

_READABLE_CTE = """WITH readable AS (
    SELECT c.artifact_id, c.graph_id, c.user_id, c.origin_actor, c.title,
           c.created_at
      FROM knowledge_artifact_contributions c
     WHERE c.project_id = $1 AND c.graph_id = ANY($2::text[])
), matched AS (
    SELECT r.artifact_id, MAX(r.created_at) AS last_added
      FROM readable r
     WHERE ($3::text IS NULL OR r.user_id = $3)
       AND ($4::text IS NULL OR r.graph_id = $4)
       AND ($5::timestamptz IS NULL OR r.created_at >= $5)
     GROUP BY r.artifact_id
)
"""

_MATCHED_ARTIFACTS = """FROM matched m
  JOIN knowledge_artifacts a ON a.artifact_id = m.artifact_id
 WHERE a.project_id = $1
   AND ($6::text IS NULL OR a.kind = $6)
   AND ($7::text IS NULL OR a.status = $7)
   AND {visible}"""

_LIST_SQL = (
    _READABLE_CTE
    + """SELECT a.artifact_id, a.content_hash, a.kind, a.project_id, a.source_ref,
       a.size_bytes, a.mime_type, a.status, a.metadata, a.created_at,
       a.updated_at, a.embedding_status, a.tier, a.scope_path, m.last_added
"""
    + _MATCHED_ARTIFACTS
    + "\n ORDER BY m.last_added DESC, a.artifact_id\n LIMIT $8 OFFSET $9"
)

_COUNT_SQL = _READABLE_CTE + "SELECT COUNT(*) " + _MATCHED_ARTIFACTS

# Attributed rows first: a document is named by its first titled row.
_CONTRIBUTIONS_SQL = """SELECT artifact_id, graph_id, user_id, origin_actor, title,
       created_at
  FROM knowledge_artifact_contributions
 WHERE project_id = $1 AND graph_id = ANY($2::text[])
   AND artifact_id = ANY($3::text[])
 ORDER BY artifact_id, (user_id = ''), created_at"""

_READABLE_IDS_SQL = """SELECT DISTINCT artifact_id
  FROM knowledge_artifact_contributions
 WHERE project_id = $1 AND graph_id = ANY($2::text[])
   AND ($3::text[] IS NULL OR artifact_id = ANY($3::text[]))"""


def _filter_params(filters: ArtifactFilters) -> tuple[Any, ...]:
    return (
        filters.created_by or None,
        filters.graph_id or None,
        filters.since,
        filters.kind or None,
        filters.status or None,
    )


#: A /save's metadata (``session_turns._metadata``): the saver's session
#: back-link and labels. An artifact is shared by content hash, so the first
#: saver's keys sit on a row other members may list through their own
#: contribution of the same bytes.
SAVE_METADATA_KEYS = (
    "session_id",
    "turn_ids",
    "roles",
    "saved_origin",
    "saved_by",
    "attested_by_client",
    "title",
    "tags",
    "source_name",
)


def public_metadata(row: dict[str, Any], viewer: str) -> dict[str, Any]:
    """*row*'s metadata as *viewer* may see it: a /save's keys only when the
    viewer saved it or can see the saver's contribution (review of K1 part
    B, 2026-10-24: a member who added identical bytes saw another member's
    session id, title and tags from a personal-graph save)."""
    raw = row.get("metadata")
    meta: dict[str, Any] = raw if isinstance(raw, dict) else {}
    if "saved_by" not in meta or str(meta["saved_by"] or "") in _seen_by(row, viewer):
        return meta
    return {k: v for k, v in meta.items() if k not in SAVE_METADATA_KEYS}


def _seen_by(row: dict[str, Any], viewer: str) -> set[str]:
    """The viewer and every contributor the viewer can see on *row*."""
    users = {str(c.get("user_id") or "") for c in row.get("contributions") or []}
    return ({viewer} | users) - {""}


async def list_readable_artifacts(
    pool: Any,
    project_id: str,
    readable_graph_ids: tuple[str, ...],
    filters: ArtifactFilters,
    *,
    page: int = 1,
    page_size: int = 25,
    viewer: str = "",
    reads: ReadScope = NO_SCOPE,
) -> tuple[list[dict[str, Any]], int]:
    """A page of the project's readable artifacts, newest contribution first,
    each with its readable contributions; plus the filtered total.
    *readable_graph_ids* is the allowlist (``_artifact_scope``); *viewer*
    (the caller's user id) decides which /save metadata shows
    (:func:`public_metadata`); *reads* is its work-level scope (ADR-108 D-4)."""
    head = (project_id, list(readable_graph_ids), *_filter_params(filters))
    counted, scope_params = reads.rows("a", first=8, tier="tier")
    listed_sql, _same = reads.rows("a", first=10, tier="tier")
    window = (page_size, (page - 1) * page_size)
    async with pool.acquire() as conn:
        total = int(
            await conn.fetchval(
                _COUNT_SQL.format(visible=counted), *head, *scope_params
            )
            or 0
        )
        rows = await conn.fetch(
            _LIST_SQL.format(visible=listed_sql), *head, *window, *scope_params
        )
        ids = [str(r["artifact_id"]) for r in rows]
        found = await conn.fetch(
            _CONTRIBUTIONS_SQL, project_id, list(readable_graph_ids), ids
        )
    by_artifact: dict[str, list[dict[str, Any]]] = {aid: [] for aid in ids}
    for row in found:
        entry = dict(row)
        by_artifact[str(entry.pop("artifact_id"))].append(entry)
    listed = [
        {**dict(r), "contributions": by_artifact[str(r["artifact_id"])]} for r in rows
    ]
    return [{**r, "metadata": public_metadata(r, viewer)} for r in listed], total


_ONE_SQL = """SELECT a.artifact_id, a.content_hash, a.kind, a.project_id, a.source_ref,
       a.size_bytes, a.mime_type, a.status, a.metadata, a.created_at,
       a.updated_at, a.embedding_status, a.tier, a.scope_path,
       (SELECT MAX(c.created_at) FROM knowledge_artifact_contributions c
         WHERE c.artifact_id = a.artifact_id AND c.project_id = $1
           AND c.graph_id = ANY($2::text[])) AS last_added
  FROM knowledge_artifacts a
 WHERE a.project_id = $1 AND a.artifact_id = $3 AND {visible}"""


async def readable_artifact(
    pool: Any,
    project_id: str,
    readable_graph_ids: tuple[str, ...],
    artifact_id: str,
    viewer: str = "",
    reads: ReadScope = NO_SCOPE,
) -> dict[str, Any] | None:
    """One artifact as the listing shows it (readable contributions, the
    viewer's metadata), or None when the caller may not read it."""
    graphs = list(readable_graph_ids)
    visible, scope_params = reads.rows("a", first=4, tier="tier")
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            _ONE_SQL.format(visible=visible),
            project_id,
            graphs,
            artifact_id,
            *scope_params,
        )
        found = await conn.fetch(_CONTRIBUTIONS_SQL, project_id, graphs, [artifact_id])
    if row is None or not found:
        return None
    entry = {**dict(row), "contributions": [dict(c) for c in found]}
    for contribution in entry["contributions"]:
        contribution.pop("artifact_id", None)
    return {**entry, "metadata": public_metadata(entry, viewer)}


async def readable_artifact_ids(
    pool: Any,
    project_id: str,
    readable_graph_ids: tuple[str, ...],
    artifact_ids: list[str] | None = None,
) -> set[str]:
    """The project's artifacts readable through a contribution in one of
    *readable_graph_ids* (optionally only among *artifact_ids*)."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            _READABLE_IDS_SQL, project_id, list(readable_graph_ids), artifact_ids
        )
    return {str(r["artifact_id"]) for r in rows}


# Chunks are written per graph (``node-chunk-{scope}{artifact}``): only the
# chunks in a readable graph (or the legacy '' graph) count, so a copy in
# another member's personal graph neither doubles nor leaks into the count
# (review of K1 part B, 2026-10-24).
_READABLE_CHUNK = """n.project_id = $1 AND n.content->>'kind' = 'chunk'
   AND (n.graph_id = ANY($2::text[]) OR n.graph_id = '')"""

_CHUNK_COUNTS_SQL = f"""SELECT n.content->>'artifact_id' AS artifact_id, COUNT(*) AS chunks
  FROM knowledge_nodes n
 WHERE {_READABLE_CHUNK}
   AND n.content->>'artifact_id' = ANY($3::text[]) AND {{visible}}
 GROUP BY 1"""


async def artifact_chunk_counts(
    pool: Any,
    project_id: str,
    artifact_ids: list[str],
    readable_graph_ids: tuple[str, ...] = (),
    reads: ReadScope = NO_SCOPE,
) -> dict[str, int]:
    """Chunk nodes per artifact in the readable graphs (the embed job writes
    them; 0 = not indexed yet). Only *artifact_ids* are counted: the caller
    has already applied the graph-readable predicate."""
    if not artifact_ids:
        return {}
    visible, scope_params = reads.rows("n", first=4)
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            _CHUNK_COUNTS_SQL.format(visible=visible),
            project_id,
            list(readable_graph_ids),
            artifact_ids,
            *scope_params,
        )
    return {str(r["artifact_id"]): int(r["chunks"]) for r in rows}


#: What :func:`stored_save_origins` answers for a text discarded with its scope.
DISCARDED = "discarded"
# The document's file node too: the artifact is one row for every graph.
_STORED_SAVE_ORIGINS_SQL = f"""SELECT DISTINCT CASE
         WHEN {current_sql("a", tier="tier")} AND NOT EXISTS (
              SELECT 1 FROM knowledge_nodes f
               WHERE f.project_id = $1 AND f.graph_id = ANY($4::text[])
                 AND f.node_type = 'file' AND f.content->>'artifact_id' = a.artifact_id
                 AND NOT {current_sql("f")})
         THEN c.origin_actor ELSE '{DISCARDED}' END AS origin_actor
  FROM knowledge_artifacts a
  JOIN knowledge_artifact_contributions c ON c.artifact_id = a.artifact_id
 WHERE a.project_id = $1 AND a.content_hash = $2 AND a.status = 'active'
   AND c.graph_id = $3"""


async def stored_save_origins(
    pool: Any, project_id: str, content_hash: str, graph_id: str
) -> set[str]:
    """The contribution origins already recorded in *graph_id* for the
    project's active artifact with *content_hash* (empty: not stored there;
    :data:`DISCARDED`: discarded with its scope, S-W3c).
    The /save route reads it before a vouch (``session_turns.vouch_refusal``)."""
    from .store import graph_members

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            _STORED_SAVE_ORIGINS_SQL,
            project_id,
            content_hash,
            graph_id,
            graph_members(project_id, graph_id),
        )
    return {str(r["origin_actor"]) for r in rows}


# K1.3: the corpus statistics ``GET /rag/stats`` answers from the spine,
# through the same allowlist as the listing (active artifacts only).
_STATS_SQL = """WITH ids AS (
    SELECT DISTINCT c.artifact_id
      FROM knowledge_artifact_contributions c
     WHERE c.project_id = $1 AND c.graph_id = ANY($2::text[])
), docs AS (
    SELECT a.artifact_id, a.embedding_status, a.embedding_model, a.embedding_dim
      FROM ids JOIN knowledge_artifacts a ON a.artifact_id = ids.artifact_id
     WHERE a.project_id = $1 AND a.status = 'active' AND {artifact_visible}
)
SELECT (SELECT COUNT(*) FROM docs) AS documents,
       (SELECT COUNT(*) FROM docs WHERE embedding_status = 'current') AS embedded,
       (SELECT COUNT(*) FROM knowledge_nodes n
         WHERE n.project_id = $1 AND n.content->>'kind' = 'chunk'
           AND (n.graph_id = ANY($2::text[]) OR n.graph_id = '')
           AND {node_visible}
           AND n.content->>'artifact_id' IN (SELECT artifact_id FROM docs)) AS chunks,
       (SELECT embedding_model FROM docs WHERE embedding_model <> ''
         GROUP BY embedding_model ORDER BY COUNT(*) DESC, embedding_model
         LIMIT 1) AS embedding_model,
       (SELECT MAX(embedding_dim) FROM docs WHERE embedding_model <> '') AS embedding_dim"""


async def readable_corpus_stats(
    pool: Any,
    project_id: str,
    readable_graph_ids: tuple[str, ...],
    reads: ReadScope = NO_SCOPE,
) -> dict[str, Any]:
    """Counts over the project's active artifacts readable through
    *readable_graph_ids*: documents, chunks, embedded documents, and the
    embedding model most of them carry."""
    artifact_visible, scope_params = reads.rows("a", first=3, tier="tier")
    node_visible, _same = reads.rows("n", first=3)
    sql = _STATS_SQL.format(
        artifact_visible=artifact_visible, node_visible=node_visible
    )
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            sql, project_id, list(readable_graph_ids), *scope_params
        )
    data = dict(row) if row else {}
    return {
        "documents": int(data.get("documents") or 0),
        "chunks": int(data.get("chunks") or 0),
        "embedded": int(data.get("embedded") or 0),
        "embedding_model": data.get("embedding_model") or "",
        "embedding_dimensions": data.get("embedding_dim"),
    }
