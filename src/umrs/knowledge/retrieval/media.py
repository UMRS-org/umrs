"""The media lane: images (and later audio and video) that answer a text
question (ADR-083 amendment 2027-01-02).

Its hits are a list of their own beside the passages. They are never fused
with them: a cosine in the media space says nothing about one in the text
space, and a reader model takes text. Each modality's media-space null turns
``score`` into a calibrated sufficiency verdict (ADR-083 D-5, D-60.4).
"""

from __future__ import annotations

import logging
import time
from typing import Any

from umrs.knowledge import media_embedding
from umrs.knowledge.access_scope import artifact_alive_predicate

from . import ann, media_nulls, media_verdicts
from .dense import _exclude_clause, as_content, gate_clause, query_rows
from .types import RetrieveSpec

logger = logging.getLogger(__name__)

MEDIA_LIMIT = 4
_NULL_FAILURES = frozenset(
    {
        media_nulls.REASON_ENCODER_UNAVAILABLE,
        media_nulls.REASON_PROBE_ENCODER_FAILURE,
        media_nulls.REASON_UNTRUSTWORTHY_SPACE,
    }
)
_COLUMNS = (("e.node_id", "node_id"), ("n.content::text", "content"))
_SOURCES_SQL = (
    "SELECT n.node_id, a.metadata->>'source_name', a.source_ref FROM knowledge_nodes n "
    "JOIN knowledge_artifacts a ON a.artifact_id = n.content->>'artifact_id' "
    "AND a.project_id = n.project_id WHERE n.node_id = ANY(%s) AND {visible}"
)


def _where(spec: RetrieveSpec) -> tuple[str, list[Any]]:
    """The dense lane's scope, over media nodes."""
    gate, params = gate_clause(spec)
    exclude, exclude_params = _exclude_clause(spec)
    alive = artifact_alive_predicate("n")
    sql = f"{gate} AND n.content->>'kind' = 'media' AND {alive}{exclude}"
    return sql, [*params, *exclude_params]


def _nearest(
    pool: Any,
    spec: RetrieveSpec,
    limit: int,
    *,
    encoder: Any = None,
    space: Any = None,
) -> list[tuple[float, str, dict]]:
    """``(cosine, node id, content)``, best first, over the space's modalities."""
    if encoder is None:
        encoder = media_embedding.media_encoder(spec.project_id)
    if space is None:
        space = ann.query_space(pool, encoder.model)
    vector = encoder.encode_queries([spec.query], space.query_prefix)[0]
    where, params = _where(spec)
    found = []
    for modality in space.modalities:
        if modality == "text":
            continue
        sql, args = ann.ann_query(
            space,
            columns=_COLUMNS,
            where=where,
            where_params=params,
            vector=vector,
            k=limit,
            modality=modality,
        )
        found += [
            (1.0 - float(distance), str(node_id), as_content(content))
            for node_id, content, distance in query_rows(pool, sql, args)
        ]
    return sorted(found, key=lambda hit: (-hit[0], hit[1]))[:limit]


def _named(
    pool: Any, spec: RetrieveSpec, hits: list[tuple[float, str, dict]]
) -> list[dict[str, Any]]:
    visible, scope_params = spec.reads.rows("n")
    sql = _SOURCES_SQL.format(visible=visible)
    ids = [node_id for _score, node_id, _content in hits]
    rows = query_rows(pool, sql, (ids, *scope_params)) if ids else []
    names = {str(row[0]): (row[1], row[2]) for row in rows}
    out = []
    for score, node_id, content in hits:
        name, source_ref = names.get(node_id, (None, None))
        out.append(
            {
                "source_id": node_id,
                "artifact_id": str(content.get("artifact_id") or ""),
                "modality": content.get("modality"),
                "source_name": name or "",
                "source_ref": source_ref or "",
                "t_start": content.get("t_start"),
                "t_end": content.get("t_end"),
                "score": round(score, 4),
            }
        )
    return out


def _null_lane_failure(nulls: media_nulls.MediaNulls) -> str:
    """Return an encoder/space failure, leaving ordinary missing nulls scoped."""
    reasons = (nulls.reason, *nulls.reasons.values())
    return next((reason for reason in reasons if reason in _NULL_FAILURES), "")


def media_lane(
    pool: Any, spec: RetrieveSpec, *, limit: int = MEDIA_LIMIT
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """``(hits, lane report)``. A lane reports its failure, it never raises:
    an encoder that is down leaves the text answer as it is."""
    started = time.perf_counter()
    try:
        encoder = media_embedding.media_encoder(spec.project_id)
        space = ann.query_space(pool, encoder.model)
        hits = _named(
            pool, spec, _nearest(pool, spec, limit, encoder=encoder, space=space)
        )
        nulls = media_nulls.load_media_nulls(pool, spec, encoder, space=space)
        failure = _null_lane_failure(nulls)
        if failure:
            raise RuntimeError(failure)
        hits, report = media_verdicts.summarize_media_hits(
            hits, nulls.nulls, nulls.counts
        )
    except Exception as exc:  # noqa: BLE001 — reported, never raised
        logger.warning("media lane failed: %s", exc)
        hits, report = [], {"status": "unavailable", "reason": str(exc)[:300]}
    report["n"] = len(hits)
    report["ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    return hits, report
