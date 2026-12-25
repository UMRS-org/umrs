"""Which graphs of a project a knowledge bundle copies.

A graph can hold rows of a project and still be one person's: a personal
graph, or a graph of another project. The retrieve verb leaves such a graph
out for everybody who may not read it (``api.rag_retrieve.graph_hidden``). A
bundle is one file that every member of the project can download, so it
copies the graphs that **every** member may read, whoever asks for it: the
same rule, asked for a member without a name. The owner's own personal graph
stays out too, because a bundle does not carry graphs: its rows would arrive
in the target project's default graph.

An artifact has no graph. Its contributions say which graphs hold it, as in the
artifact listing (``contributions``); one in a copied graph lets it travel.
Without a contribution the nodes made of it decide, and all of them must be in
copied graphs. With neither, nobody knows whose it is, and it stays out: the
contribution backfill names what an ingest job or a node can tell.

Nothing in the bundle counts or names what stayed out for this reason. The
server log counts the artifacts that nobody can place.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from umrs.shared.access_scopes import ResourceCaller, access_admits

from .access_scope import USER_PREFIX, CallerScope, graph_readable
from .contributions import SAVE_METADATA_KEYS
from .graph_registry import _access_list, default_graph_id

logger = logging.getLogger(__name__)

_GRAPHS_SQL = """SELECT h.graph_id, g.graph_id AS registered, g.kind, g.project_id,
       g.owner_id, g.access
  FROM (SELECT graph_id FROM knowledge_nodes WHERE project_id = $1
        UNION SELECT graph_id FROM knowledge_edges WHERE project_id = $1
        UNION SELECT graph_id FROM knowledge_artifact_contributions
               WHERE project_id = $1) h
  LEFT JOIN knowledge_graphs g ON g.graph_id = h.graph_id"""

# $2: the graphs that are copied; $3: the default graph, which owns the ''
# nodes. A contribution in graph '' says that its graph is not known. The ids
# of a node are those of ``knowledge_node_artifact`` (migration 0178), and the
# document id alone: a file node has no more.
_ARTIFACTS_SQL = """WITH contributed AS (
    SELECT artifact_id, bool_or(graph_id = ANY($2::text[])) AS shown,
           array_agg(user_id) FILTER (WHERE graph_id = ANY($2::text[])) AS savers
      FROM knowledge_artifact_contributions
     WHERE project_id = $1 AND graph_id <> '' GROUP BY artifact_id
), derived AS (
    SELECT k.artifact_id,
           bool_and(coalesce(nullif(n.graph_id, ''), $3::text) = ANY($2::text[])) AS shown
      FROM knowledge_nodes n
      LEFT JOIN knowledge_ir i ON i.ir_id = n.source_ir
     CROSS JOIN LATERAL (VALUES (n.content->>'artifact_id'), (i.artifact_id),
           (n.content->>'document_id'),
           ('artifact-rag-' || (n.content->>'document_id'))) k(artifact_id)
     WHERE n.project_id = $1 GROUP BY k.artifact_id
)
SELECT a.artifact_id, a.tier,
       NOT coalesce(c.shown, d.shown, FALSE) AS away,
       coalesce(c.shown, d.shown) IS NULL AND a.status = 'active' AS unknown,
       coalesce(a.metadata->>'saved_by' = ANY(c.savers), FALSE) AS saver_shown
  FROM knowledge_artifacts a
  LEFT JOIN contributed c ON c.artifact_id = a.artifact_id
  LEFT JOIN derived d ON d.artifact_id = a.artifact_id
 WHERE a.project_id = $1"""


def member_reads(graph: Mapping[str, Any], project_id: str) -> bool:
    """May every member of the project read this registered graph?"""
    user = project_id.removeprefix(USER_PREFIX)
    user = user if user != project_id else ""  # a personal project has one member
    member = CallerScope(user_id=user, project_id=project_id)
    return graph_readable(
        kind=str(graph.get("kind") or ""),
        project_id=graph.get("project_id"),
        owner_id=str(graph.get("owner_id") or ""),
        caller=member,
    ) or access_admits(
        _access_list(graph.get("access")), ResourceCaller(user, project_id)
    )


def _copied(row: Mapping[str, Any], project_id: str) -> bool:
    """A graph that the registry does not know follows the project."""
    return not row["registered"] or member_reads(row, project_id)


@dataclass(frozen=True)
class CopiedGraphs:
    """The graphs of one project that its bundle copies."""

    #: Their ids, with '' (the rows from before graphs had ids).
    graphs: list[str]
    #: The artifacts that stay with the other graphs.
    away: list[str] = field(default_factory=list)
    #: artifact id -> its tier.
    tiers: dict[str, str] = field(default_factory=dict)
    #: Artifacts whose saver is seen through a graph that is copied.
    _saver_shown: frozenset[str] = frozenset()

    def has(self, row: Any) -> bool:
        return row.graph_id in self.graphs

    def stamp(self, row: dict[str, Any]) -> None:
        """Put the tier on an artifact row, and take off what a member saved
        with it when that member is not seen (``contributions.public_metadata``)."""
        artifact_id = row["artifact_id"]
        if artifact_id in self.tiers:
            row["tier"] = self.tiers[artifact_id]
        metadata = row["metadata"] or {}
        if "saved_by" in metadata and artifact_id not in self._saver_shown:
            row["metadata"] = {
                key: value
                for key, value in metadata.items()
                if key not in SAVE_METADATA_KEYS
            }


def _log_unknown(project_id: str, rows: list[Any]) -> None:
    """For the operator only: the project's members are not told."""
    count = sum(bool(r["unknown"]) for r in rows)
    if count:
        logger.warning(
            "export of %s leaves out %d artifacts whose graph is not known; see "
            "python -m umrs.knowledge.contribution_backfill",
            project_id,
            count,
        )


async def copied_graphs(pool: Any, project_id: str) -> CopiedGraphs:
    """Read them. A failed read stops the export."""
    default = default_graph_id(project_id)
    found = [dict(r) for r in await pool.fetch(_GRAPHS_SQL, project_id)]
    ids = {str(r["graph_id"]) for r in found if _copied(r, project_id)}
    graphs = sorted(ids | {"", default})
    rows = await pool.fetch(_ARTIFACTS_SQL, project_id, graphs, default)
    _log_unknown(project_id, rows)
    return CopiedGraphs(
        graphs,
        sorted(r["artifact_id"] for r in rows if r["away"]),
        {r["artifact_id"]: r["tier"] for r in rows},
        frozenset(r["artifact_id"] for r in rows if r["saver_shown"]),
    )


__all__ = ["CopiedGraphs", "copied_graphs", "member_reads"]
