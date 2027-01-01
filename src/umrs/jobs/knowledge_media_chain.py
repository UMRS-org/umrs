"""The media step of the durable ingest chain (ADR-083 amendment 2027-01-02).

With a media encoder named by the site (``knowledge.media_embedding``), an
image or recording is no longer a failure of the understand job:
:func:`passes_understand` hands it on, and the embed job (:func:`embed_media`)
encodes it: an image whole, a recording clip by clip (``media_clips``). Each
vector hangs on a ``media`` node that is ``part_of`` the artifact's file node;
a clip's node names its seconds (``t_start``, ``t_end``). A media node is not
a text chunk: no text lane reads it. Without an encoder nothing changes: the
file fails by name, as before.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from umrs.knowledge import media_clips, media_embedding
from umrs.knowledge.media_embedding import MediaEncoder, MediaEncoderError

logger = logging.getLogger(__name__)

MEDIA_KIND = "media"

_STAMP_SQL = (
    "UPDATE knowledge_artifacts SET embedding_model = $1, embedding_dim = $2, "
    "embedded_at = now(), embedding_status = 'current', updated_at = now(), "
    "metadata = (COALESCE(metadata, '{}'::jsonb) - 'embed_failed') "
    "|| jsonb_build_object('media_embedding', $1::text, 'media_duration', $4::float8, "
    "'media_covered', $5::float8) WHERE artifact_id = $3"
)
_ESTABLISHED_SQL = (
    "SELECT count(*) FROM knowledge_nodes WHERE project_id = $1 "
    "AND content->>'kind' = 'media' AND content->>'artifact_id' = $2 "
    "AND status = 'established'"
)
# Clips of an earlier, longer cut; their edges and vectors go with them.
_DROP_CLIPS_SQL = (
    "DELETE FROM knowledge_nodes WHERE project_id = $1 AND graph_id = $2 "
    "AND content->>'kind' = 'media' AND content->>'artifact_id' = $3 "
    "AND NOT node_id = ANY($4::text[])"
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
    media = await asyncio.to_thread(_encoded, encoder, _modality(src), content)
    kept = await _write_media(store, src, where, media, encoder, job)
    result.established_kept += kept
    result.nodes_embedded += 0 if kept else len(media.items)


def _read_whole(src: dict[str, Any], s3: tuple[Any, str]) -> bytes:
    """The object's bytes, refused by name when larger than the encoder takes."""
    from umrs.jobs import knowledge_adapters as ka

    image = _modality(src) == "image"
    limit = media_embedding.MAX_MEDIA_BYTES if image else media_clips.MAX_SOURCE_BYTES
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
    md5: str
    vector: list[float]
    span: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Media:
    """What is written for one artifact; ``duration`` and ``covered`` are a
    recording's seconds and how many of them its clips hold."""

    modality: str
    items: list[_MediaItem]
    duration: float | None = None
    covered: float | None = None


def _encoded(encoder: MediaEncoder, modality: str, content: bytes) -> _Media:
    """The artifact's vectors: nothing is written until all of them exist."""
    if modality == "image":
        vector = encoder.encode_image(content)
        return _Media(modality, [_MediaItem(hashlib.md5(content).hexdigest(), vector)])
    made = media_clips.cut_isolated(content, modality)
    items = [
        _MediaItem(
            hashlib.md5(clip.content).hexdigest(),
            encoder.encode_clip(modality, clip.content, clip.mime),
            {"t_start": clip.t_start, "t_end": clip.t_end},
        )
        for clip in made.clips
    ]
    return _Media(modality, items, made.duration, made.covered)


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


def _clip_label(item: _MediaItem) -> str:
    if not item.span:
        return ""
    return f" {item.span['t_start']:.0f}-{item.span['t_end']:.0f} s"


def _media_rows(
    target: Any, src: dict[str, Any], modality: str, index: int, item: _MediaItem
) -> tuple[Any, Any]:
    """A media node and its ``part_of`` edge. ``origin`` is the embed job's:
    the read lanes hide such a row once its artifact is gone."""
    from umrs.knowledge.rag_upload_mint import MINT_PART_OF_RELATION
    from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode

    name = str((src.get("metadata") or {}).get("source_name") or target.artifact_id)
    node_id = f"node-media-{target.scope}{target.artifact_id}-{index}"
    node = KnowledgeNode(
        node_id=node_id,
        project_id=target.project_id,
        label=f"{modality} {name}{_clip_label(item)}",
        node_type="entity",
        content={
            "kind": MEDIA_KIND,
            "modality": modality,
            "artifact_id": target.artifact_id,
            "segment_index": index,
            **item.span,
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


def _all_rows(
    target: Any, src: dict[str, Any], media: _Media
) -> tuple[list[Any], list[Any]]:
    """The media nodes and their edges, one of each per item."""
    pairs = [
        _media_rows(target, src, media.modality, i, item)
        for i, item in enumerate(media.items)
    ]
    return [node for node, _edge in pairs], [edge for _node, edge in pairs]


async def _write_media(
    store: Any,
    src: dict[str, Any],
    where: tuple[str, str],
    media: _Media,
    encoder: MediaEncoder,
    job: Any,
) -> int:
    """Nodes, edges, vectors and stamp in one transaction; how many
    established nodes were left alone (ADR-118 D-7)."""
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
        own = ka._agent_stamp(job)
        established = await conn.fetchval(
            _ESTABLISHED_SQL, project_id, target.artifact_id
        )
        if own and established:  # an agent leaves a person's media whole
            return int(established)
        nodes, edges = _all_rows(target, src, media)
        ids = [node.node_id for node in nodes]
        nodes = [*files, *nodes]
        stamp = own or ka._stored_stamp(rows)
        if stamp:
            nodes, edges = ka._as_proposed_tier(nodes, edges, stamp=stamp)
        new = await missing_rows(
            conn, [n.node_id for n in nodes], [e.edge_id for e in edges]
        )
        await ka._upsert_rows(store, nodes, edges, conn=conn)
        await ka._tag_new_rows(conn, project_id, new, tag)
        await discard_rows(conn, *new, discarded)
        await _write_vectors(store, conn, ids, media, encoder.model)
        await conn.execute(
            _DROP_CLIPS_SQL, project_id, graph_id, target.artifact_id, ids
        )
        await conn.execute(
            _STAMP_SQL,
            encoder.model,
            len(media.items[0].vector),
            target.artifact_id,
            media.duration,
            media.covered,
        )
    return 0


async def _write_vectors(
    store: Any, conn: Any, ids: list[str], media: _Media, model: str
) -> None:
    for node_id, item in zip(ids, media.items, strict=True):
        await store.upsert_node_embedding(
            node_id,
            model,
            item.vector,
            content_hash=item.md5,
            modality=media.modality,
            conn=conn,
        )
