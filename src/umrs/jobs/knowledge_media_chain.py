"""The media step of the durable ingest chain (ADR-083 amendment 2027-01-02).

With a media encoder named by the site (``knowledge.media_embedding``), an
image is no longer a failure of the understand job: :func:`passes_understand`
hands it on, and the embed job (:func:`embed_media`) encodes it. The vector
hangs on a ``media`` node that is ``part_of`` the artifact's file node, which
is the shape a clip of a longer recording takes too. A media node is not a
text chunk: no text lane reads it. Without an encoder nothing changes: the
image fails by name, as before.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from typing import Any

from umrs.knowledge import media_embedding
from umrs.knowledge.media_embedding import MediaEncoder, MediaEncoderError

logger = logging.getLogger(__name__)

MEDIA_KIND = "media"

_STAMP_SQL = (
    "UPDATE knowledge_artifacts SET embedding_model = $1, embedding_dim = $2, "
    "embedded_at = now(), embedding_status = 'current', updated_at = now(), "
    "metadata = (COALESCE(metadata, '{}'::jsonb) - 'embed_failed') "
    "|| jsonb_build_object('media_embedding', $1::text) WHERE artifact_id = $3"
)


def _modality(src: dict[str, Any]) -> str:
    return str(src.get("kind") or "")


def passes_understand(src: dict[str, Any]) -> bool:
    """Whether the embed job, not the understand job, handles this source."""
    return (
        _modality(src) in media_embedding.SERVED_MODALITIES
        and media_embedding.media_enabled()
    )


async def embed_media(
    store: Any,
    sources: list[dict[str, Any]],
    where: tuple[str, str],
    s3: tuple[Any, str],
    result: Any,
    job: Any,
) -> list[dict[str, Any]]:
    """Encode and write the media of *sources*; returns the other sources.
    ``where`` is ``(project_id, graph_id)``. A failure is recorded per
    artifact on *result*."""
    media = [src for src in sources if passes_understand(src)]
    if not media:
        return sources
    for src in media:
        artifact_id = str(src.get("artifact_id") or "")
        try:
            await _embed_one(store, src, where, s3, result, job)
        except Exception as exc:  # noqa: BLE001 — per-artifact isolation, named
            logger.error("media embed failed for %s: %s", artifact_id, exc)
            result.failed_items.append(
                {
                    "artifact_id": artifact_id,
                    "error": str(exc),
                    "permanent": bool(getattr(exc, "permanent", False)),
                }
            )
    return [src for src in sources if not passes_understand(src)]


async def _embed_one(
    store: Any,
    src: dict[str, Any],
    where: tuple[str, str],
    s3: tuple[Any, str],
    result: Any,
    job: Any,
) -> None:
    encoder = await asyncio.to_thread(media_embedding.media_encoder, where[0])
    content = await asyncio.to_thread(_read_whole, src, s3)
    vector = await asyncio.to_thread(encoder.encode_image, content)
    item = _MediaItem(_modality(src), hashlib.md5(content).hexdigest(), vector)
    kept = await _write_media(store, src, where, item, encoder, job)
    result.established_kept += kept
    result.nodes_embedded += 1 - kept


def _read_whole(src: dict[str, Any], s3: tuple[Any, str]) -> bytes:
    """The object's bytes, refused by name when larger than the encoder takes."""
    from umrs.jobs import knowledge_adapters as ka

    limit = media_embedding.MAX_MEDIA_BYTES
    source_ref = str(src.get("source_ref") or "")
    got = ka._fetch_artifact_prefix(*s3, source_ref, limit)
    if got is None:
        missing = ka._unreadable(src["artifact_id"], *s3, source_ref)
        raise MediaEncoderError(missing["error"], permanent=missing["permanent"])
    content, size = got
    if size > limit:
        raise MediaEncoderError(
            f"{_modality(src)} of {size} bytes is over the {limit} byte limit "
            "of the media encoder",
            permanent=True,
        )
    if not content:
        raise MediaEncoderError("empty object", permanent=True)
    return content


@dataclass(frozen=True)
class _MediaItem:
    modality: str
    md5: str
    vector: list[float]


def _file_node(target: Any) -> Any:
    from umrs.knowledge.rag_upload_mint import MINT_DOC_CLASS
    from umrs.knowledge.store import KnowledgeNode

    return KnowledgeNode(
        node_id=target.file_node_id,
        project_id=target.project_id,
        label=target.artifact_id,
        node_type="file",
        content={"artifact_id": target.artifact_id},
        content_hash=hashlib.sha256(
            f"file-{target.scope}{target.artifact_id}".encode()
        ).hexdigest(),
        graph_id=target.graph_id,
        node_class=MINT_DOC_CLASS,
    )


def _media_rows(target: Any, src: dict[str, Any], item: _MediaItem) -> tuple[Any, Any]:
    """The media node and its ``part_of`` edge. ``origin`` is the embed job's:
    the read lanes hide such a row once its artifact is gone."""
    from umrs.knowledge.rag_upload_mint import MINT_PART_OF_RELATION
    from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode

    name = str((src.get("metadata") or {}).get("source_name") or target.artifact_id)
    node_id = f"node-media-{target.scope}{target.artifact_id}-0"
    node = KnowledgeNode(
        node_id=node_id,
        project_id=target.project_id,
        label=f"{item.modality} {name}",
        node_type="entity",
        content={
            "kind": MEDIA_KIND,
            "modality": item.modality,
            "artifact_id": target.artifact_id,
            "segment_index": 0,
            "origin": "knowledge_embed",
        },
        content_hash=item.md5,
        graph_id=target.graph_id,
    )
    edge = KnowledgeEdge(
        edge_id=f"edge-{node_id}-part-of-{target.file_node_id}",
        project_id=target.project_id,
        source_id=node_id,
        target_id=target.file_node_id,
        relation_type="part_of",
        content={"kind": "part_of", "origin": "knowledge_embed"},
        graph_id=target.graph_id,
        relation_class=MINT_PART_OF_RELATION,
    )
    return node, edge


async def _resolved(conn: Any, wanted: Any) -> tuple[Any, list[Any]]:
    """The target with its file node's scope, and the file node to add when
    the artifact has none in the graph (the understand job builds none for
    media)."""
    from umrs.jobs import knowledge_adapters as ka

    if await ka._file_node_scopes(conn, wanted):
        return await ka._resolve_target(conn, wanted), []
    return wanted, [_file_node(wanted)]


async def _write_media(
    store: Any,
    src: dict[str, Any],
    where: tuple[str, str],
    item: _MediaItem,
    encoder: MediaEncoder,
    job: Any,
) -> int:
    """Node, edge, vector and stamp in one transaction; 1 when an established
    node was left alone (ADR-118 D-7), else 0."""
    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge.scope_tagging import discard_rows, missing_rows

    project_id, graph_id = where
    wanted = ka._ChunkTarget(
        src["artifact_id"],
        project_id,
        graph_id,
        ka._node_id_scope(project_id, graph_id),
        "",
    )
    async with store._pool.acquire() as conn, conn.transaction():
        await ka._require_artifact_row(conn, wanted)
        target, files = await _resolved(conn, wanted)
        rows = await ka._document_rows(conn, target, 0)
        tag, discarded = await ka._chunk_scope(conn, target, job, rows)
        node, edge = _media_rows(target, src, item)
        nodes, edges = [*files, node], [edge]
        stamp = ka._agent_stamp(job) or ka._stored_stamp(rows)
        if stamp:
            nodes, edges = ka._as_proposed_tier(nodes, edges, stamp=stamp)
        new = await missing_rows(conn, [n.node_id for n in nodes], [edge.edge_id])
        kept = await ka._upsert_rows(store, nodes, edges, conn=conn)
        await ka._tag_new_rows(conn, project_id, new, tag)
        await discard_rows(conn, *new, discarded)
        if kept[0]:
            return 1
        await store.upsert_node_embedding(
            node.node_id,
            encoder.model,
            item.vector,
            content_hash=item.md5,
            modality=item.modality,
            conn=conn,
        )
        await conn.execute(
            _STAMP_SQL, encoder.model, len(item.vector), target.artifact_id
        )
    return 0
