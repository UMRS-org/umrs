"""Canonical mint for RAG uploads (ADR-027 G5 / P1b wave 3).

Ownership (G1'): the rag upload EXECUTOR (``umrs.api.rag_service``) owns the
canonical write — only the executor holds the computed embeddings, so only
it can write node-keyed vectors into migration-0075 rows. The API proxy's
P1a mint (`api.rag._mint_knowledge_nodes`) stays in place for one release;
ids are identical and every write here is upsert-shaped, so the two paths
are idempotent under double-write during the transition.

Contract: best-effort. The caller wraps this in try/except and logs — a
mint failure must never fail an otherwise-successful upload (mirrors the
proxy's `_mint_knowledge_nodes_best_effort` contract).
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from umrs.knowledge.contributions import Contribution, record_contribution_guarded_sync
from umrs.knowledge.embedding_space_guard import require_writer_space_sync
from umrs.knowledge.embedding_space_site import site_embedding_spaces
from umrs.knowledge.graph_registry import default_graph_id

logger = logging.getLogger(__name__)

_MINT_CAP = 100  # mirror the proxy cap: oversized uploads mint the first N chunks

# ADR-081 W2a (KN-S7): the raw-SQL mint writes typed rows. Its rows are fixed
# core shapes with no attrs, so ``node_typing.prepare_row`` over the bundled
# r4-core@2 context maps them to exactly these classes (a test holds the two
# together). The class goes through a sub-select, so a database whose
# registry is not seeded yet stores NULL (a legacy-valid row) instead of
# failing the foreign key; the update keeps a stored class.
MINT_DOC_CLASS = "r4:Document"
MINT_CHUNK_CLASS = "r4:TextChunk"
MINT_PART_OF_RELATION = "r4:partOf"
_MINT_CLASSES = {"file": MINT_DOC_CLASS, "entity": MINT_CHUNK_CLASS}
_SEEDED_TERM = "(SELECT term_id FROM knowledge_terms WHERE term_id = %s)"


def _mint_class(node_type: str) -> str | None:
    """The core class of a minted row's facet (doc = file, chunk = entity)."""
    return _MINT_CLASSES.get(node_type)


def _iso_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _upsert_artifact(
    cur: Any,
    *,
    artifact_id: str,
    content_hash: str,
    project_id: str,
    document_id: str,
    filename: str,
    mime_type: str,
    origin: str = "rag.upload",
    extra_node_content: dict[str, Any] | None = None,
) -> None:
    import json

    ts = _iso_now()
    cur.execute(
        """
        INSERT INTO knowledge_artifacts
            (artifact_id, content_hash, kind, project_id, source_ref,
             size_bytes, mime_type, status, metadata, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, 'active', %s::jsonb, %s, %s)
        ON CONFLICT (artifact_id) DO UPDATE
        SET updated_at = %s, status = 'active'
        """,
        (
            artifact_id,
            content_hash,
            "document",
            project_id,
            f"rag://{document_id}",
            0,
            mime_type,
            json.dumps(
                {
                    "origin": origin,
                    "filename": filename,
                    "document_id": document_id,
                    **(extra_node_content or {}),
                }
            ),
            ts,
            ts,
            ts,
        ),
    )


def _upsert_node(
    cur: Any,
    *,
    node_id: str,
    project_id: str,
    label: str,
    node_type: str,
    content: dict[str, Any],
    content_hash: str,
    graph_id: str,
    node_class: str | None = None,
) -> None:
    import json

    ts = _iso_now()
    cur.execute(
        f"""
        INSERT INTO knowledge_nodes
            (node_id, project_id, label, node_type, content, content_hash,
             source_ir, created_at, updated_at, graph_id, node_class)
        VALUES (%s, %s, %s, %s, %s::jsonb, %s, NULL, %s, %s, %s, {_SEEDED_TERM})
        ON CONFLICT (node_id) DO UPDATE
        SET content = %s::jsonb, content_hash = %s, source_ir = NULL, updated_at = %s,
            node_class = coalesce(EXCLUDED.node_class, knowledge_nodes.node_class)
        """,
        (
            node_id,
            project_id,
            label,
            node_type,
            json.dumps(content),
            content_hash,
            ts,
            ts,
            graph_id,
            node_class or _mint_class(node_type),
            json.dumps(content),
            content_hash,
            ts,
        ),
    )


def _upsert_part_of_edge(
    cur: Any,
    *,
    chunk_id: str,
    doc_node_id: str,
    project_id: str,
    graph_id: str,
    origin: str = "rag.upload",
) -> None:
    import json

    cur.execute(
        f"""
        INSERT INTO knowledge_edges
            (edge_id, project_id, source_id, target_id, relation_type, content, graph_id,
             relation_class)
        VALUES (%s, %s, %s, %s, 'part_of', %s::jsonb, %s, {_SEEDED_TERM})
        ON CONFLICT (edge_id) DO UPDATE
        SET content = %s::jsonb,
            relation_class = coalesce(EXCLUDED.relation_class, knowledge_edges.relation_class)
        """,
        (
            f"{chunk_id}-part-of",
            project_id,
            chunk_id,
            doc_node_id,
            json.dumps({"kind": "part_of", "origin": origin}),
            graph_id,
            MINT_PART_OF_RELATION,
            json.dumps({"kind": "part_of", "origin": origin}),
        ),
    )


def _upsert_embedding(
    cur: Any,
    *,
    chunk_id: str,
    model_name: str,
    embedding: Any,
    content_hash: str,
    modality: str = "text",
) -> None:
    vector_literal = "[" + ",".join(repr(float(v)) for v in embedding) + "]"
    cur.execute(
        """
        INSERT INTO knowledge_node_embeddings
            (node_id, model_name, dimension, embedding, content_hash, modality)
        VALUES (%s, %s, %s, %s::vector, %s, %s)
        ON CONFLICT (node_id, model_name) DO UPDATE SET
            dimension    = EXCLUDED.dimension,
            embedding    = EXCLUDED.embedding,
            content_hash = EXCLUDED.content_hash,
            modality     = EXCLUDED.modality,
            updated_at   = now()
        """,
        (chunk_id, model_name, len(embedding), vector_literal, content_hash, modality),
    )


def mint_rag_upload(
    pool: Any,
    *,
    project_id: str,
    document_id: str,
    filename: str,
    mime_type: str,
    chunks: list[dict[str, Any]],
    embeddings: list[Any],
    model_name: str | None,
    modality: str = "text",
) -> int:
    """Mint artifact + doc node + chunk nodes/part_of edges + node vectors.

    Args:
        pool: sync psycopg2 pool against the CENTRAL umrs database (where the
              canonical 0055/0069/0075 tables live).
        chunks/embeddings: the same lists the executor just persisted into the
              rag corpus table — chunk-node content follows the proxy scheme.

    Returns the number of minted chunk nodes. Skips (returns 0) when the pool
    or model name is unavailable — the upload itself already succeeded.
    """
    if pool is None or not model_name:
        return 0

    gid = default_graph_id(project_id)
    doc_node_id = f"ragdoc-{document_id}"
    content_hash = hashlib.sha256(f"{document_id}:{filename}".encode()).hexdigest()[:16]
    artifact_id = f"artifact-rag-{document_id}"
    minted = 0

    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            if chunks and embeddings:
                # Refuse an unregistered vector before any mint write. The
                # caller preserves the upload's best-effort boundary.
                space = require_writer_space_sync(
                    conn, model_name, site_spaces=site_embedding_spaces, modality=modality
                )
                resolved_modality = space.modalities[space.modalities.index(modality)]
            _upsert_artifact(
                cur,
                artifact_id=artifact_id,
                content_hash=content_hash,
                project_id=project_id,
                document_id=document_id,
                filename=filename,
                mime_type=mime_type,
            )
            # K1.2: the executor does not know the uploader; it records an
            # untraced placeholder the same upload's attributed row replaces. In a
            # savepoint: a database without 0129 must not roll the mint back.
            record_contribution_guarded_sync(
                cur,
                Contribution(
                    artifact_id=artifact_id,
                    graph_id=gid,
                    project_id=project_id,
                    title=filename,
                ),
            )
            _upsert_node(
                cur,
                node_id=doc_node_id,
                project_id=project_id,
                label=filename,
                node_type="file",
                node_class=MINT_DOC_CLASS,
                content={
                    "kind": "document",
                    "document_id": document_id,
                    "filename": filename,
                    "origin": "rag.upload",
                    "artifact_id": artifact_id,
                },
                content_hash=content_hash,
                graph_id=gid,
            )
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                if i >= _MINT_CAP:
                    break
                chunk_id = f"{doc_node_id}-chunk{i}"
                chunk_md5 = str(chunk.get("md5") or "")
                _upsert_node(
                    cur,
                    node_id=chunk_id,
                    project_id=project_id,
                    label=f"chunk {i} of {filename}",
                    node_type="entity",
                    node_class=MINT_CHUNK_CLASS,
                    content={
                        "kind": "chunk",
                        "document_id": document_id,
                        "chunk_index": i,
                        "chunk_start": chunk.get("start"),
                        "chunk_end": chunk.get("end"),
                        "chunk_md5": chunk_md5,
                        "origin": "rag.upload",
                    },
                    content_hash=chunk_md5,
                    graph_id=gid,
                )
                _upsert_part_of_edge(
                    cur,
                    chunk_id=chunk_id,
                    doc_node_id=doc_node_id,
                    project_id=project_id,
                    graph_id=gid,
                )
                _upsert_embedding(
                    cur,
                    chunk_id=chunk_id,
                    model_name=model_name,
                    embedding=emb,
                    content_hash=chunk_md5,
                    modality=resolved_modality,
                )
                minted += 1
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)
    logger.info("minted %d canonical nodes (with vectors) for %s", minted, document_id)
    return minted
