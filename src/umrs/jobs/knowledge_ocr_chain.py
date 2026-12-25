"""The OCR step of the durable ingest chain (slice S-W5b, ADR-106 amendment).

An understand job that meets a PDF with no text at all calls
:func:`after_understand`. With an OCR model for the project it queues one
KNOWLEDGE_INGEST job per PDF whose source is ``{"kind": "scanned_pdf"}``;
without one the document is listed in ``skipped_stages`` with the reason, and
the understand job does not fail for it.

The ingest job reads the pages (:func:`text_source`) and stores the text as
an artifact of its own, ``<name>.ocr.md``, with ``metadata.ocr`` = the PDF's
artifact id, the model and the page numbers. The usual understand and embed
jobs follow, so retrieval reads the text like any other document. Its rows
are always ``proposed`` (:func:`row_actor`, :func:`chunk_stamp`): only a
person establishes them.

A PDF with text on any page is never sent to OCR. Pages of such a PDF that
are only scans stay unread, as before this step.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from umrs.knowledge import ocr_stage
from umrs.knowledge.actors import AGENT_ACTOR

logger = logging.getLogger(__name__)

SOURCE_KIND = "scanned_pdf"

_IS_OCR_TEXT_SQL = (
    "SELECT 'ocr' FROM knowledge_artifacts WHERE artifact_id = $1 AND metadata ? 'ocr'"
)
_ROW_JOB_SQL = "SELECT content->>'job_id' FROM knowledge_nodes WHERE node_id = $1"
# The PDF's active row in the job's own project, and its OCR text when an
# earlier job stored one.
_SCAN_SQL = """
SELECT a.source_ref, a.metadata->>'source_name' AS name,
       t.source_ref AS text_ref, t.metadata->'ocr' AS ocr
  FROM knowledge_artifacts a
  LEFT JOIN LATERAL (
       SELECT source_ref, metadata FROM knowledge_artifacts
        WHERE project_id = a.project_id AND status = 'active'
          AND metadata->'ocr'->>'artifact_id' = a.artifact_id
        LIMIT 1) t ON true
 WHERE a.artifact_id = $1 AND a.project_id = $2 AND a.status = 'active'
"""


# ── the understand job's side ────────────────────────────────────────────────


async def after_understand(
    job: Any,
    project_id: str,
    sources: list[dict[str, Any]],
    result: Any,
    s3: tuple[Any, str],
) -> None:
    """Move every scanned PDF from ``result.failed_items`` to ``ocr_jobs``
    (queued) or ``skipped_stages`` (no model)."""
    import asyncio

    from .knowledge_adapters import _NO_EXTRACTABLE_TEXT

    failed = {
        item.get("artifact_id")
        for item in result.failed_items
        if item.get("error") == _NO_EXTRACTABLE_TEXT
    }
    if failed:
        found = [src for src in sources if src.get("artifact_id") in failed]
        try:
            await asyncio.to_thread(_route, job, project_id, found, result, s3)
        except Exception as exc:  # noqa: BLE001 — the documents stay failed, by name
            logger.warning("scanned PDFs of job %s not sent to OCR: %s", job.job_id, exc)
        _unlist_settled(result)


def _route(
    job: Any, project_id: str, found: list[dict[str, Any]], result: Any, s3: tuple[Any, str]
) -> None:
    scans = [src for src in found if _is_pdf(src, s3)]
    if not scans:
        return
    try:
        ocr_stage.require_backend(project_id)
    except ocr_stage.OcrSkipped as exc:
        result.skipped_stages.extend(_skipped(src["artifact_id"], exc) for src in scans)
    else:
        for src in scans:
            job_id = _enqueue(job, project_id, src)
            result.ocr_jobs.append({"artifact_id": src["artifact_id"], "job_id": job_id})


def _unlist_settled(result: Any) -> None:
    settled = {item["artifact_id"] for item in (*result.skipped_stages, *result.ocr_jobs)}
    result.failed_items[:] = [
        item for item in result.failed_items if item.get("artifact_id") not in settled
    ]


def _is_pdf(src: dict[str, Any], s3: tuple[Any, str]) -> bool:
    """A deck without text has the same error; only a PDF goes to OCR."""
    from .knowledge_adapters import _fetch_artifact_prefix

    got = _fetch_artifact_prefix(*s3, str(src.get("source_ref") or ""), 5)
    return got is not None and got[0].startswith(b"%PDF")


def _skipped(artifact_id: str, exc: ocr_stage.OcrSkipped) -> dict[str, Any]:
    return {
        "artifact_id": artifact_id,
        "stage": "ocr",
        "skipped": exc.code,
        "role": ocr_stage.role_names(),
        "reason": exc.reason,
    }


def _enqueue(job: Any, project_id: str, src: dict[str, Any]) -> str:
    """One ingest job for one PDF, so that each retries on its own."""
    from .knowledge_adapters import _job_extract_mode, _run_scope_path
    from .models import JobType
    from .service import JobSubmission, get_job_service

    artifact_id = src["artifact_id"]
    name = str((src.get("metadata") or {}).get("source_name") or artifact_id)
    return get_job_service().submit_job(
        JobSubmission(
            project_id=project_id,
            user_id=getattr(job, "user_id", "") or "",
            job_type=JobType.KNOWLEDGE_INGEST,
            spec={
                "sources": [{"kind": SOURCE_KIND, "uri": name, "artifact_id": artifact_id}],
                "project_id": project_id,
                "parent_job_id": job.job_id,
                "graph_id": job.spec.get("graph_id", ""),
                "origin_actor": AGENT_ACTOR,
                "extract_mode": _job_extract_mode(job),
                **_run_scope_path(job),
            },
            priority=job.priority,
            max_attempts=3,
        )
    )


# ── the ingest job's side ────────────────────────────────────────────────────


def has_scans(sources: list[dict[str, Any]]) -> bool:
    return any(src.get("kind") == SOURCE_KIND for src in sources)


def text_source(
    job: Any, s3: tuple[Any, str], src_spec: dict[str, Any], result: Any
) -> dict[str, Any] | None:
    """The source with its text, ready to store, or None with the reason on
    ``result``. Only the artifact id is read from ``src_spec``: a client can
    submit one, so the PDF is looked up in the job's own project."""
    artifact_id = str(src_spec.get("artifact_id") or "")
    try:
        return _read_scan(job, s3, artifact_id, result)
    except ocr_stage.OcrSkipped as exc:
        result.skipped_stages.append(_skipped(artifact_id, exc))
    except Exception as exc:  # noqa: BLE001 — named per source; the job retries
        logger.warning("OCR of %s failed: %s", artifact_id, exc)
        result.failed_items.append(
            {"source": SOURCE_KIND, "artifact_id": artifact_id, "error": str(exc)}
        )
    return None


def _read_scan(
    job: Any, s3: tuple[Any, str], artifact_id: str, result: Any
) -> dict[str, Any]:
    from . import knowledge_adapters as ka

    project_id = ka.job_project(job)
    row = ka._run_coroutine_sync(_scan_row(artifact_id, project_id), "ocr-scan")
    if row is None:
        raise ocr_stage.OcrSkipped(
            "document_gone", "scanned PDF not read: it is no longer in the project"
        )
    name = str(row["name"] or artifact_id)
    if row["text_ref"]:  # read before: the chain only has to place it in this graph
        stored = ka._fetch_artifact_bytes(*s3, row["text_ref"])
        if stored is None:
            raise ocr_stage.OcrFailed("the stored OCR text is unreadable")
        return _source(name, stored.decode("utf-8"), dict(row["ocr"]))
    read = _transcribe_object(ocr_stage.require_backend(project_id), s3, row["source_ref"])
    if read.is_partial:
        result.skipped_stages.append(_skipped(artifact_id, _partial(name, read)))
    return _source(
        name,
        read.text,
        {
            "artifact_id": artifact_id,
            "model": read.model,
            "pages": list(read.pages),
            "pages_read": read.pages_read,
            "pages_total": read.pages_total,
        },
    )


async def _scan_row(artifact_id: str, project_id: str) -> Any:
    from .knowledge_adapters import _open_pool

    async with _open_pool() as pool:
        if pool is None:
            raise ocr_stage.OcrFailed("knowledge database unavailable")
        return await pool.fetchrow(_SCAN_SQL, artifact_id, project_id)


def _transcribe_object(backend: Any, s3: tuple[Any, str], source_ref: str) -> Any:
    """OCR of a stored PDF, kept on disk while it is read."""
    from . import knowledge_adapters as ka

    head = ka._fetch_artifact_prefix(*s3, source_ref, 5)
    if head is None:
        raise ocr_stage.OcrFailed("the PDF is unreadable in artifact storage")
    if not head[0].startswith(b"%PDF") or head[1] > ka._DOCUMENT_SPOOL_MAX:
        raise ocr_stage.OcrSkipped("not_a_pdf", "not read: not a PDF, or too large for OCR")
    with tempfile.TemporaryDirectory(dir=os.environ.get(ka._SPOOL_DIR_ENV) or None) as tmp:
        pdf = Path(tmp) / "scan.pdf"
        with pdf.open("wb") as spool:
            if not ka._spool_object(*s3, source_ref, spool):
                raise ocr_stage.OcrFailed("the PDF is unreadable in artifact storage")
        _refuse_text_layer(pdf)
        return ocr_stage.transcribe(pdf, Path(tmp), backend)


def _refuse_text_layer(pdf: Path) -> None:
    """The understand job extracts text only under a ``.pdf`` name, so a PDF
    with text can arrive here (a URL without a suffix, a client's own spec)."""
    from umrs.data_catalog.extract import extract_document_file

    with pdf.open("rb") as stream:
        text, _tags = extract_document_file("pdf", stream)
    if text.strip():
        raise ocr_stage.OcrSkipped(
            "has_text_layer",
            "OCR did not run: the PDF has text of its own. Upload it under a "
            "name that ends in .pdf to have that text read.",
        )


def _partial(name: str, read: ocr_stage.OcrText) -> ocr_stage.OcrSkipped:
    capped = read.pages_read >= ocr_stage.MAX_OCR_PAGES
    why = "the page limit" if capped else "the time limit"
    return ocr_stage.OcrSkipped(
        "page_cap" if capped else "time_budget",
        f"{name}: OCR read the first {read.pages_read} of {read.pages_total} pages "
        f"({why} for one document); split the PDF to read the rest",
    )


def _source(name: str, text: str, ocr: dict[str, Any]) -> dict[str, Any]:
    stored_name = f"{name}.ocr.md"
    return {
        "kind": SOURCE_KIND,
        "uri": stored_name,
        "content": text,
        "metadata": {"source_name": stored_name, "title": f"{name} (OCR text)", "ocr": ocr},
    }


# ── the tier of OCR text ─────────────────────────────────────────────────────


async def row_actor(store: Any, artifact_id: str, origin_actor: str) -> str:
    """``agent`` for an OCR text, whoever asked for this understand pass."""
    found = await store._pool.fetchval(_IS_OCR_TEXT_SQL, artifact_id)
    return AGENT_ACTOR if found == "ocr" else origin_actor


async def chunk_stamp(conn: Any, file_node_id: str) -> dict[str, Any]:
    """What the chunks of an OCR text record (they are written ``proposed``).
    The job id is the file node's, so a review establishes the document and
    its chunks as one run."""
    job_id = await conn.fetchval(_ROW_JOB_SQL, file_node_id)
    return {"origin_actor": AGENT_ACTOR, "job_id": job_id or ""}


# ── what `r4 job describe` prints ────────────────────────────────────────────


def stage_detail(attempt: Any) -> str | None:
    """The skipped stages and queued OCR jobs of a succeeded attempt."""
    stored = _stored_result(attempt)
    lines = list(dict.fromkeys(item["reason"] for item in stored.get("skipped_stages") or []))
    queued = [item["job_id"] for item in stored.get("ocr_jobs") or []]
    if queued:
        lines.append(f"{len(queued)} scanned PDF(s) sent to OCR: {', '.join(queued[:3])}")
    return "; ".join(lines) or None


def _stored_result(attempt: Any) -> dict[str, Any]:
    try:
        return json.loads((getattr(attempt, "metrics", None) or {}).get("result") or "{}")
    except (AttributeError, TypeError, ValueError):
        return {}
