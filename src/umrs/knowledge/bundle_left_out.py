"""What a knowledge bundle leaves out (ADR-108 D-4 and D-5).

A proposal tagged with a work level is read only inside that level, and a
discarded one nowhere (``umrs.scopes.visibility``). A level is a name in one
project of one installation, so neither goes into a bundle, whoever asks for
it; the manifest counts the tagged ones. What a bundle holds is therefore what
a reader without a scope sees. To carry a level's proposals, merge the level
or establish them first.

The rows of a graph that not every member may read stay out too, and are not
counted: ``bundle_graphs`` names the graphs that are copied and the artifacts
that stay with the others. The statements here take both lists.

A catalog row describes a file, not a proposal. It stays out only when it is
linked to a node that was left out, or when its file exists for a left-out
document: the stored copy or the upload staged for it.

A row that travels without its document names it in ``left_out_documents``, by
id and hash, without its name or text: an importer that erased those bytes on
request (ADR-118 D-6) must still know the row.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

from umrs.scopes.visibility import current_sql, shared_sql

from .artifact_delete import RAG_ARTIFACT_PREFIX

LEFT_OUT_DOCUMENTS = "left_out_documents"

# $2: the graphs that are copied; $3: the artifacts that stay with the others.
_TAGGED = "project_id = $1 AND scope_path IS NOT NULL"
_COPIED = "graph_id = ANY($2::text[])"
COUNT_SQL = f"""SELECT
  (SELECT count(*) FROM knowledge_artifacts WHERE {_TAGGED} AND status = 'active'
      AND tier = 'proposed' AND {current_sql("", tier="tier")}
      AND artifact_id <> ALL($3::text[])) AS artifacts,
  (SELECT count(*) FROM knowledge_nodes WHERE {_TAGGED} AND status = 'proposed'
      AND {_COPIED} AND {current_sql("")}
      AND invalid_reason IS DISTINCT FROM 'redacted') AS nodes,
  (SELECT count(*) FROM knowledge_edges WHERE {_TAGGED} AND status = 'proposed'
      AND {_COPIED} AND {current_sql("")}) AS edges,
  (SELECT count(*) FROM knowledge_edges e WHERE e.project_id = $1
      AND e.{_COPIED} AND {shared_sql("e")} AND EXISTS (
        SELECT 1 FROM knowledge_nodes n
         WHERE n.node_id IN (e.source_id, e.target_id) AND NOT {shared_sql("n")}
           AND n.invalid_reason IS DISTINCT FROM 'redacted')
      AND NOT EXISTS (
        SELECT 1 FROM knowledge_nodes n
         WHERE n.node_id IN (e.source_id, e.target_id)
           AND n.graph_id <> ALL($2::text[]))) AS edges_to_left_out"""

# The documents that a row of the bundle may come from and that the bundle
# does not tell: the document is not in it, or the row's text record is an
# older one of the document.
DOCUMENTS_SQL = f"""SELECT a.artifact_id, a.content_hash,
       coalesce(a.metadata->'ocr'->>'artifact_id', '') AS scan_id,
       coalesce(a.metadata->>'staged_from', '') AS staged_from,
       ARRAY(SELECT i.ir_id FROM knowledge_ir i
              WHERE i.artifact_id = a.artifact_id) AS ir_ids
  FROM knowledge_artifacts a
 WHERE a.project_id = $1
   AND (a.status <> 'active' OR NOT {shared_sql("a", tier="tier")}
        OR a.artifact_id = ANY($2::text[])
        OR EXISTS (SELECT 1 FROM knowledge_ir i
                    WHERE i.artifact_id = a.artifact_id
                      AND coalesce(i.status, 'current') <> 'current'))"""


def compiled_skill_sql(alias: str, away: str) -> str:
    """The skill is not an unreviewed one compiled from a left-out document:
    its name is text of the document. ``away`` is the placeholder of the
    artifacts that stay with a graph that is not copied."""
    return (
        f"({alias}.review_state->>'status' IS NOT DISTINCT FROM 'approved' "
        "OR NOT EXISTS (SELECT 1 FROM knowledge_artifacts a "
        f"WHERE a.project_id = {alias}.project_id "
        f"AND (NOT {shared_sql('a', tier='tier')} OR a.artifact_id = ANY({away}::text[])) "
        f"AND ({alias}.manifest->'source_artifact_ids' ? a.artifact_id "
        f"OR {alias}.review_state->'source_artifact_ids' ? a.artifact_id)))"
    )


CATALOG_SQL = f"""SELECT s3_key, project_id, state, summary,
       deterministic_summary, perception_summary, perception_model, tags,
       filename_signals, detected_modality, visibility, node_id, created_at,
       updated_at
  FROM catalog_objects c
 WHERE project_id = $1 AND visibility <> 'ambient'
   AND NOT EXISTS (
       SELECT 1 FROM knowledge_nodes n
        WHERE n.node_id = c.node_id
          AND (NOT {shared_sql("n")} OR n.graph_id <> ALL($2::text[])))
   AND NOT EXISTS (
       SELECT 1 FROM knowledge_artifacts a
        WHERE a.project_id = $1 AND a.status = 'active'
          AND (NOT {shared_sql("a", tier="tier")} OR a.artifact_id = ANY($3::text[]))
          AND (a.content_hash = ANY(string_to_array(c.s3_key, '/'))
               OR (c.s3_key LIKE 'knowledge-uploads/%'
                   AND right(a.metadata->>'staged_from', length(c.s3_key) + 1)
                       = '/' || c.s3_key)))
 ORDER BY created_at, s3_key"""


def counted(rows: list[dict[str, Any]]) -> dict[str, int]:
    """The answer of :data:`COUNT_SQL`; {} when it could not be read."""
    tables = ("artifacts", "nodes", "edges")
    return {name: int(rows[0].get(name) or 0) for name in tables} if rows else {}


def edges_to_left_out(rows: list[dict[str, Any]]) -> int:
    """The edges that would travel but for an end that was left out."""
    return int(rows[0].get("edges_to_left_out") or 0) if rows else 0


class Documents:
    """The answer of :data:`DOCUMENTS_SQL`, put on the rows that need it."""

    def __init__(self, rows: Iterable[Any], exported: Collection[str]) -> None:
        self._exported = exported
        self._by_id: dict[str, dict[str, str]] = {}
        self._by_ir: dict[str, str] = {}
        self._by_file: dict[str, list[str]] = {}
        for row in rows:
            name = str(row["artifact_id"])
            self._by_id[name] = {
                "artifact_id": name,
                "content_hash": str(row["content_hash"] or ""),
                "scan_id": str(row["scan_id"]),
            }
            self._by_ir |= dict.fromkeys(row["ir_ids"], name)
            file = str(row["staged_from"]).removeprefix("s3://").partition("/")[2]
            self._by_file.setdefault(file, []).append(name)

    def _away(self, names: Iterable[str]) -> list[str]:
        return sorted(n for n in names if n in self._by_id and n not in self._exported)

    def mark_node(self, row: dict[str, Any], ir_ids: Collection[str]) -> None:
        """A node whose IR is not in the bundle names none: the import would
        fail on it. It then names the document."""
        content = row["content"] if isinstance(row["content"], dict) else {}
        document = str(content.get("document_id") or "")
        named = {str(content.get("artifact_id") or ""), document}
        names = set(self._away(named | {f"{RAG_ARTIFACT_PREFIX}{document}"}))
        if row["source_ir"] not in ir_ids:
            names |= {self._by_ir.get(row["source_ir"], "")} & self._by_id.keys()
            row["source_ir"] = None
        if names:
            row[LEFT_OUT_DOCUMENTS] = [self._by_id[name] for name in sorted(names)]

    def mark_catalog(self, rows: list[dict[str, Any]]) -> None:
        """A row of a file that a left-out document was read from gets the
        hash of the file, and not who read it."""
        for row in rows:
            names = self._away(self._by_file.get(row["s3_key"], ()))
            found = [self._by_id[name] for name in names]
            if found:
                row[LEFT_OUT_DOCUMENTS] = [_hash_only(d) for d in found]


def _hash_only(document: dict[str, str]) -> dict[str, str]:
    digest = document["content_hash"]
    return {"content_hash": digest} if digest else document


def documents_of(row: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``(id, content hash, scan id)`` of the documents a bundle row names as
    left out. Without an id, the hash is the id."""
    listed = row.get(LEFT_OUT_DOCUMENTS)
    found = (
        [d for d in listed if isinstance(d, dict)] if isinstance(listed, list) else []
    )
    keys = ("artifact_id", "content_hash", "scan_id")
    parts = [tuple(str(d.get(key) or "") for key in keys) for d in found]
    return [(name or digest, digest, scan) for name, digest, scan in parts]


__all__ = [
    "CATALOG_SQL",
    "COUNT_SQL",
    "DOCUMENTS_SQL",
    "Documents",
    "compiled_skill_sql",
    "counted",
    "documents_of",
    "edges_to_left_out",
]
