"""The proposals a knowledge bundle leaves out (ADR-108 D-4 and D-5).

A proposal tagged with a work level is read only inside that level, and a
discarded one nowhere (``umrs.scopes.visibility``). A level is a name in one
project of one installation, so neither goes into a bundle, whoever asks for
it; the manifest counts the tagged ones. What a bundle holds is therefore what
a reader without a scope sees. To carry a level's proposals, merge the level
or establish them first.

A catalog row describes a file, not a proposal. It stays out only when it is
linked to a node that was left out, or when its file exists for a left-out
document: the stored copy or the upload staged for it.
"""

from __future__ import annotations

from typing import Any

from umrs.scopes.visibility import current_sql, shared_sql

_TAGGED = "project_id = $1 AND scope_path IS NOT NULL"
COUNT_SQL = f"""SELECT
  (SELECT count(*) FROM knowledge_artifacts WHERE {_TAGGED} AND status = 'active'
      AND tier = 'proposed' AND {current_sql("", tier="tier")}) AS artifacts,
  (SELECT count(*) FROM knowledge_nodes WHERE {_TAGGED} AND status = 'proposed'
      AND {current_sql("")} AND invalid_reason IS DISTINCT FROM 'redacted') AS nodes,
  (SELECT count(*) FROM knowledge_edges WHERE {_TAGGED} AND status = 'proposed'
      AND {current_sql("")}) AS edges"""

CATALOG_SQL = f"""SELECT s3_key, project_id, state, summary,
       deterministic_summary, perception_summary, perception_model, tags,
       filename_signals, detected_modality, visibility, node_id, created_at,
       updated_at
  FROM catalog_objects c
 WHERE project_id = $1 AND visibility <> 'ambient'
   AND NOT EXISTS (
       SELECT 1 FROM knowledge_nodes n
        WHERE n.node_id = c.node_id AND NOT {shared_sql("n")})
   AND NOT EXISTS (
       SELECT 1 FROM knowledge_artifacts a
        WHERE a.project_id = $1 AND a.status = 'active'
          AND NOT {shared_sql("a", tier="tier")}
          AND (a.content_hash = ANY(string_to_array(c.s3_key, '/'))
               OR (c.s3_key LIKE 'knowledge-uploads/%'
                   AND right(a.metadata->>'staged_from', length(c.s3_key) + 1)
                       = '/' || c.s3_key)))
 ORDER BY created_at, s3_key"""


def counted(rows: list[dict[str, Any]]) -> dict[str, int]:
    """The answer of :data:`COUNT_SQL`; {} when it could not be read."""
    tables = ("artifacts", "nodes", "edges")
    return {name: int(rows[0].get(name) or 0) for name in tables} if rows else {}


__all__ = ["CATALOG_SQL", "COUNT_SQL", "counted"]
