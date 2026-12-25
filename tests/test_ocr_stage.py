"""OCR of scanned PDFs in the durable ingest chain (S-W5b, ADR-106 amendment).

The model is a local HTTP server that speaks chat completions, the pages are
really rendered, and the object store and the job service are in memory. The
tests that read rows back need the CI-shape Postgres.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from pypdf import PdfReader
from test_c3_knowledge_bounded_reads import _S3
from test_k1_contributions_pg import (  # noqa: F401 — sync_pool/world: fixtures
    _Acquired,
    _db_url,
    sync_pool,
    world,
)
from test_memfix_large_documents import _pdf, _pdf_with_figures
from umrs.jobs import knowledge_adapters as ka
from umrs.jobs import knowledge_ocr_chain as chain
from umrs.jobs.models import JobType
from umrs.jobs.store import DuplicateJobError
from umrs.knowledge import ocr_stage, service_roles
from umrs.knowledge.chunking import FIXED_V0, chunk_text

pytest.importorskip("pypdfium2")
Image = pytest.importorskip("PIL.Image")

needs_pg = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")
BUCKET = "kb"
MODEL = "ocr-model"


def _scan(pages: int = 1) -> bytes:
    """A PDF whose pages are only images."""
    images = [Image.new("RGB", (200, 280), (255, 255, 255 - n)) for n in range(pages)]
    out = io.BytesIO()
    images[0].save(out, "PDF", save_all=True, append_images=images[1:])
    return out.getvalue()


# ── the fake OCR service, object store and job service ─────────────────────


class _Ocr:
    """Answers call n with a sentence, nothing (n in ``blank``) or an error."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status = 200
        self.answer = "Porosity of sample {n} was 41 percent."
        self.blank: set[int] = set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.requests.append(json.loads(body))
                n = len(outer.requests)
                text = "" if n in outer.blank else outer.answer.format(n=n)
                reply = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_args: Any) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture()
def ocr():
    service = _Ocr()
    yield service
    service.server.shutdown()
    service.server.server_close()


@pytest.fixture()
def stage(monkeypatch, ocr):
    """The chain's surroundings: ``rows`` is the endpoint registry, ``jobs``
    what was submitted, ``s3`` the object store."""
    state = SimpleNamespace(rows=[_row(ocr.url)], jobs=[], s3=_S3({}), data_class="")
    for name in ("ENABLED", "BASE_URL", "MODEL", "API_KEY"):
        monkeypatch.delenv(f"KNOWLEDGE_OCR_{name}", raising=False)
    monkeypatch.setattr(service_roles, "load_site_config", lambda: SimpleNamespace(extra={}))
    monkeypatch.setattr(
        "umrs.orchestrator.registry_route.registry_rows", lambda *_a, **_k: state.rows
    )
    monkeypatch.setattr(
        "umrs.shared.endpoint_locality.project_data_class", lambda *_a, **_k: state.data_class
    )
    monkeypatch.setattr(
        "umrs.shared.endpoint_locality.project_allows_host", lambda *_a, **_k: False
    )
    monkeypatch.setattr(
        "umrs.jobs.service.get_job_service", lambda: SimpleNamespace(submit_job=_record(state.jobs))
    )
    monkeypatch.setattr(ka, "_build_s3_client", lambda _spec: (state.s3, BUCKET))
    monkeypatch.setattr(ka, "_bridge_a2l_ref", lambda *_a, **_k: None)
    monkeypatch.setattr(ka, "_derive_a2l_link", lambda *_a, **_k: None)
    return state


def _record(jobs: list[Any]) -> Any:
    """``submit_job``: a used idempotency key is refused, as the store does."""

    def submit(submission: Any) -> str:
        key = submission.idempotency_key
        keys = [getattr(job, "idempotency_key", None) for job in jobs]
        if key and key in keys:
            raise DuplicateJobError(f"job-{keys.index(key) + 1}")
        assert len(key or "") <= 64  # the column's width
        jobs.append(submission)
        return f"job-{len(jobs)}"

    return submit


def _row(url: str, *, locality: str = "private") -> Any:
    meta = {"model_type": "ocr", "locality": locality}
    return SimpleNamespace(project_id="p", model=MODEL, litellm_url=url, metadata=meta)


def _job(spec: dict[str, Any], project: str = "p", job_id: str = "job-parent") -> Any:
    return SimpleNamespace(
        job_id=job_id, project_id=project, user_id="alice", priority=0, spec=spec
    )


def _put(stage: Any, key: str, content: bytes) -> dict[str, Any]:
    stage.s3.objects[(BUCKET, key)] = content
    return {
        "artifact_id": key,
        "content_hash": "h",
        "kind": "document",
        "source_ref": key,
        "metadata": {"source_name": f"{key}.pdf"},
    }


# ── the understand job: queue, skip, or leave alone ────────────────────────


def _understand(stage: Any, monkeypatch: Any, sources: list[dict[str, Any]]) -> Any:
    """The understand loop up to each artifact's text."""

    async def one(_job, _attempt, src, _p, _g, _store, s3, bucket, result, **_k):
        content = ka._understand_bytes(s3, bucket, src, result)
        text, reason = ka._text_content(src, content)
        if text is None:
            result.failed_items.append({"artifact_id": src["artifact_id"], "error": reason})

    async def no_skills(*_args: Any, **_kw: Any) -> int:
        return 0

    async def no_rows(*_args: Any, **_kw: Any) -> None:
        return None

    monkeypatch.setattr(ka, "_understand_one_artifact", one)
    monkeypatch.setattr("umrs.knowledge.store.KnowledgeStore.share_document", no_rows)
    monkeypatch.setattr(ka, "_compile_skill_proposals", no_skills)
    job = _job({"graph_id": "g", "extract_mode": "off", "sources": sources})
    return asyncio.run(ka._run_understand(job, None, "p", sources, object(), stage.s3, BUCKET))


def test_a_scanned_pdf_is_queued_for_ocr_and_is_no_failure(stage, monkeypatch):
    result = _understand(stage, monkeypatch, [_put(stage, "scan", _scan())])
    assert result.failed_items == []
    assert result.ocr_jobs == [{"artifact_id": "scan", "job_id": "job-1"}]
    (queued,) = stage.jobs
    assert queued.job_type is JobType.KNOWLEDGE_INGEST
    assert (queued.project_id, queued.user_id, queued.max_attempts) == ("p", "alice", 3)
    assert queued.spec["sources"] == [
        {"kind": "scanned_pdf", "uri": "scan.pdf", "artifact_id": "scan"}
    ]
    assert (queued.spec["graph_id"], queued.spec["origin_actor"]) == ("g", "agent")


def test_a_retry_of_the_understand_job_queues_no_second_ocr_job(stage, monkeypatch):
    """A deck without text beside the scan fails the attempt, so it is retried."""
    deck = {**_put(stage, "deck", b"PK\x03\x04 no slides"), "metadata": {"source_name": "a.pptx"}}
    sources = [_put(stage, "scan", _scan()), deck]
    results = [_understand(stage, monkeypatch, sources) for _attempt in range(3)]
    assert len(stage.jobs) == 1
    assert [r.ocr_jobs for r in results] == [[{"artifact_id": "scan", "job_id": "job-1"}]] * 3
    assert [item["artifact_id"] for item in results[2].failed_items] == ["deck"]


def test_a_server_that_cannot_render_queues_nothing_and_says_so(stage, monkeypatch, ocr):
    monkeypatch.setattr(ocr_stage, "_can_render", lambda: False)
    result = _understand(stage, monkeypatch, [_put(stage, "scan", _scan())])
    assert (result.failed_items, stage.jobs, ocr.requests) == ([], [], [])
    (skip,) = result.skipped_stages
    assert skip["skipped"] == "no_renderer" and "pypdfium2 is not installed" in skip["reason"]


def test_a_client_may_not_submit_the_ocr_source():
    from umrs.server.job_tracking_handler import spec_save_refusal

    spec = {"sources": [{"kind": "scanned_pdf", "uri": "x", "artifact_id": "scan"}] * 50}
    refusal = spec_save_refusal(JobType.KNOWLEDGE_INGEST, spec)
    assert refusal and "scanned_pdf sources are queued by the understand job only" in refusal


def test_without_a_role_the_pdf_is_skipped_with_a_reason(stage, monkeypatch, ocr):
    stage.rows = []
    result = _understand(stage, monkeypatch, [_put(stage, "scan", _scan())])
    assert (result.failed_items, stage.jobs, ocr.requests) == ([], [], [])
    (skip,) = result.skipped_stages
    assert (skip["artifact_id"], skip["stage"]) == ("scan", "ocr")
    assert (skip["skipped"], skip["role"]) == ("role_unavailable", "knowledge_ocr")
    assert "no OCR model serves this project" in skip["reason"]


def test_a_skipped_pdf_does_not_fail_its_job_and_the_job_says_why(stage, monkeypatch):
    stage.rows = []
    attempt = SimpleNamespace(
        metrics={}, backend_ref="knowledge_understand|project=p|ir_ids=0|already=0|fail=0"
    )
    ka._write_result(attempt, _understand(stage, monkeypatch, [_put(stage, "scan", _scan())]))
    checked = asyncio.run(ka.KnowledgeUnderstandStatusChecker().check_status(attempt, None))
    assert checked.status == "succeeded"
    assert "no OCR model serves this project" in checked.status_detail


def test_a_sensitive_project_is_never_sent_to_a_public_model(stage, monkeypatch, ocr):
    stage.rows, stage.data_class = [_row(ocr.url, locality="public")], "sensitive"
    result = _understand(stage, monkeypatch, [_put(stage, "scan", _scan())])
    assert [skip["skipped"] for skip in result.skipped_stages] == ["source_class_refused"]
    assert "the document was not sent" in result.skipped_stages[0]["reason"]
    assert (stage.jobs, ocr.requests) == ([], [])


def test_a_pdf_with_text_on_any_page_never_goes_to_ocr(stage, monkeypatch, ocr):
    """Decision: OCR is for a PDF without any text. A PDF that mixes text
    pages and scans keeps the text it has; its scanned pages stay unread."""
    mixed = _mixed_pdf()
    assert [bool(page.extract_text()) for page in PdfReader(io.BytesIO(mixed)).pages] == [True, False]
    sources = [_put(stage, "text", _pdf(0)), _put(stage, "mixed", mixed)]
    result = _understand(stage, monkeypatch, sources)
    assert (result.failed_items, result.skipped_stages, result.ocr_jobs) == ([], [], [])
    assert (stage.jobs, ocr.requests) == ([], [])


def _mixed_pdf() -> bytes:
    """Page 1 has text, page 2 is only an image."""
    whole = _pdf_with_figures(2, 300)
    return whole.replace(b"page 2) Tj", b"      ) TX")


def test_a_deck_without_text_stays_a_failure(stage, monkeypatch):
    deck = {**_put(stage, "deck", b"PK\x03\x04 no slides"), "metadata": {"source_name": "a.pptx"}}
    result = _understand(stage, monkeypatch, [deck])
    assert [item["artifact_id"] for item in result.failed_items] == ["deck"]
    assert (result.skipped_stages, stage.jobs) == ([], [])


def test_a_failed_enqueue_leaves_the_pdf_failed_by_name(stage, monkeypatch):
    monkeypatch.setattr("umrs.jobs.service.get_job_service", lambda: None)
    result = _understand(stage, monkeypatch, [_put(stage, "scan", _scan())])
    assert [item["artifact_id"] for item in result.failed_items] == ["scan"]
    assert result.ocr_jobs == []


# ── the ingest job: read the pages ─────────────────────────────────────────


def _read(stage: Any, monkeypatch: Any, content: bytes | None, **stored: Any) -> tuple[Any, Any]:
    """``text_source`` for a PDF whose row the project holds (None: no row)."""
    row = None
    if content is not None:
        _put(stage, "scan", content)
        row = {"source_ref": "scan", "name": "scan.pdf", "text_ref": None, "ocr": None, **stored}

    async def scan_row(artifact_id: str, project_id: str) -> Any:
        assert (artifact_id, project_id) == ("scan", "p")
        return row

    monkeypatch.setattr(chain, "_scan_row", scan_row)
    result = ka.KnowledgeIngestResult()
    spec = {"kind": "scanned_pdf", "uri": "x", "artifact_id": "scan", "content": "client text"}
    return chain.text_source(_job({}), (stage.s3, BUCKET), spec, result), result


def test_the_text_records_its_pages_and_its_model(stage, monkeypatch, ocr):
    source, result = _read(stage, monkeypatch, _scan(2))
    assert source["content"] == (
        "## Page 1\n\nPorosity of sample 1 was 41 percent.\n\n"
        "## Page 2\n\nPorosity of sample 2 was 41 percent."
    )
    assert source["metadata"]["source_name"] == "scan.pdf.ocr.md"
    assert source["metadata"]["ocr"] == {
        "artifact_id": "scan",
        "model": MODEL,
        "pages": (1, 2),
        "page_starts": (0, source["content"].index("## Page 2")),
        "pages_unrendered": (),
        "pages_read": 2,
        "pages_total": 2,
        "stopped_by": "",
    }
    assert (result.failed_items, result.skipped_stages) == ([], [])
    image = ocr.requests[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert ocr.requests[0]["model"] == MODEL and image.startswith("data:image/png;base64,")


def test_the_page_cap_is_kept_and_named(stage, monkeypatch, ocr):
    monkeypatch.setattr(ocr_stage, "MAX_OCR_PAGES", 2)
    source, result = _read(stage, monkeypatch, _scan(5))
    assert len(ocr.requests) == 2
    assert source["metadata"]["ocr"]["pages_total"] == 5
    (skip,) = result.skipped_stages
    assert skip["skipped"] == "page_cap" and "first 2 of 5 pages" in skip["reason"]


def test_the_time_limit_keeps_the_pages_read_so_far(stage, monkeypatch, ocr):
    monkeypatch.setattr(ocr_stage, "OCR_BUDGET_S", -1.0)
    source, result = _read(stage, monkeypatch, _scan(3))
    assert source["metadata"]["ocr"]["pages"] == (1,) and len(ocr.requests) == 1
    assert [skip["skipped"] for skip in result.skipped_stages] == ["time_budget"]


def test_pages_that_gave_no_text_are_named(stage, monkeypatch, ocr):
    ocr.blank = {2, 4}
    source, result = _read(stage, monkeypatch, _scan(4))
    assert source["metadata"]["ocr"]["pages"] == (1, 3)
    (skip,) = result.skipped_stages
    assert skip["skipped"] == "pages_without_text"
    assert skip["reason"] == "scan.pdf: OCR found no text on pages 2, 4"


def _damage_page_3(pdf: bytes) -> bytes:
    """The page object is no page any more; the document still opens."""
    head, tail = pdf.rsplit(b"/Type /Page\n", 1)
    return head + b"/Type /Xxxx\n" + tail


def test_a_damaged_page_is_named_and_the_others_are_read(stage, monkeypatch, ocr):
    source, result = _read(stage, monkeypatch, _damage_page_3(_scan(3)))
    assert len(ocr.requests) == 2 and result.failed_items == []
    record = source["metadata"]["ocr"]
    assert (record["pages"], record["pages_unrendered"]) == ((1, 2), (3,))
    (skip,) = result.skipped_stages
    assert skip["skipped"] == "pages_not_renderable"
    assert "page 3 could not be rendered" in skip["reason"]


def test_a_missing_renderer_is_not_retried(monkeypatch, tmp_path):
    gone = SimpleNamespace(returncode=ocr_stage._NO_RENDERER_EXIT, stdout=b"", stderr=b"")
    monkeypatch.setattr(ocr_stage.subprocess, "run", lambda *_a, **_k: gone)
    with pytest.raises(ocr_stage.OcrSkipped) as skipped:
        ocr_stage.render_pages(tmp_path / "a.pdf", tmp_path, 1)
    assert skipped.value.code == "no_renderer"


def test_an_endpoint_error_fails_the_attempt_so_that_the_job_retries(stage, monkeypatch, ocr):
    ocr.status = 503
    source, result = _read(stage, monkeypatch, _scan())
    assert source is None and result.skipped_stages == []
    assert "OCR of page 1 failed: HTTP Error 503" in result.failed_items[0]["error"]
    attempt = SimpleNamespace(
        metrics={}, backend_ref="knowledge_ingest|project=p|artifacts=0|failed=1"
    )
    ka._write_result(attempt, result)
    checked = asyncio.run(ka.KnowledgeIngestStatusChecker().check_status(attempt, None))
    assert checked.status == "failed" and "HTTP Error 503" in checked.exit_reason


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (None, "document_gone"),
        (b"%PDF-1.7 damaged", "not_renderable"),
        (b"plain text", "not_a_pdf"),
        (_pdf(0), "has_text_layer"),
    ],
)
def test_what_a_retry_cannot_change_is_skipped_without_a_model_call(
    stage, monkeypatch, ocr, content, code
):
    source, result = _read(stage, monkeypatch, content)
    assert source is None and result.failed_items == []
    assert [skip["skipped"] for skip in result.skipped_stages] == [code]
    assert ocr.requests == []


def test_pages_without_text_are_skipped_not_stored(stage, monkeypatch, ocr):
    ocr.answer = " \x00 "
    source, result = _read(stage, monkeypatch, _scan())
    assert source is None
    assert [skip["skipped"] for skip in result.skipped_stages] == ["no_text"]


def test_a_text_read_before_is_used_again(stage, monkeypatch, ocr):
    stage.s3.objects[(BUCKET, "old")] = b"## Page 1\n\nstored"
    kept = _stored_record(pages_read=1, pages_total=1)
    source, result = _read(stage, monkeypatch, _scan(), text_ref="old", ocr=kept)
    assert source["content"] == "## Page 1\n\nstored" and source["metadata"]["ocr"] == kept
    assert (ocr.requests, result.skipped_stages) == ([], [])


def _stored_record(**fields: Any) -> dict[str, Any]:
    record = {"artifact_id": "scan", "model": "m", "pages": [1], "page_starts": [0]}
    return {**record, "pages_unrendered": [], "stopped_by": "", **fields}


def test_a_partial_text_used_again_still_names_what_is_missing(stage, monkeypatch, ocr):
    stage.s3.objects[(BUCKET, "old")] = b"## Page 1\n\nstored"
    kept = _stored_record(
        pages_read=3, pages_total=400, pages_unrendered=[2], stopped_by="time_budget"
    )
    _source, result = _read(stage, monkeypatch, _scan(), text_ref="old", ocr=kept)
    assert [(skip["skipped"], skip["reason"]) for skip in result.skipped_stages] == [
        (
            "time_budget",
            "scan.pdf: OCR read the first 3 of 400 pages (the time limit for one "
            "document); split the PDF to read the rest",
        ),
        ("pages_not_renderable", "scan.pdf: page 2 could not be rendered (damaged?)"),
        ("pages_without_text", "scan.pdf: OCR found no text on page 3"),
    ]
    assert ocr.requests == []


def test_each_chunk_records_the_pages_it_covers(stage, monkeypatch, ocr):
    """fixed-v0 windows: most hold no page heading, one spans two pages."""
    ocr.answer = "sample {n} " + "word " * 500
    ocr.blank = {2}
    source, _result = _read(stage, monkeypatch, _scan(4))
    record = source["metadata"]["ocr"]
    target = ka._ChunkTarget(
        "a", "p", "g", "", "fixed-v0", chain.OcrChunks({}, record["pages"], record["page_starts"])
    )
    chunks = chunk_text(source["content"], tokenizer=_words, max_tokens=256)
    contents = [ka._chunk_content(target, i, chunk)[0] for i, chunk in enumerate(chunks)]
    assert [list(content["pages"]) for content in contents] == [[1], [1, 3], [3], [3, 4], [4], [4]]
    assert [content["section"] for content in contents][:2] == ["Page 1", "Pages 1, 3"]


def _words(text: str, **_kw: Any) -> dict[str, Any]:
    """A tokenizer: one token per word."""
    spans = [match.span() for match in re.finditer(r"\S+", text)]
    return {"input_ids": list(range(len(spans))), "offset_mapping": spans}


def test_the_rendering_process_gets_no_server_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("POSTGRES_PASSWORD", "hidden")
    seen: list[dict[str, str]] = []

    def run(_command: Any, *, env: dict[str, str], **_kw: Any) -> Any:
        seen.append(env)
        return SimpleNamespace(returncode=0, stdout=b'{"pages": 0, "rendered": []}', stderr=b"")

    monkeypatch.setattr(ocr_stage.subprocess, "run", run)
    assert ocr_stage.render_pages(tmp_path / "a.pdf", tmp_path, 1) == ({}, 0)
    assert set(seen[0]) <= {"PYTHONPATH", "PATH", "LD_LIBRARY_PATH"}


# ── the whole chain on Postgres ────────────────────────────────────────────


class _Embedder:
    lane = "test"

    def chunk_and_embed(self, texts: list[str]) -> list[dict[str, Any]]:
        return [
            {"chunks": [{"text": t, "start": 0, "end": len(t)}], "vectors": [[0.1] * 768]}
            for t in texts
        ]


def _run_job(backend: Any, submission: Any, job_id: str) -> Any:
    job = _job(submission.spec, submission.project_id, job_id)
    attempt = SimpleNamespace(attempt_id=f"{job_id}-a", metrics={}, backend_ref="")
    attempt.backend_ref = asyncio.run(backend.submit_job(job, attempt))
    return json.loads(attempt.metrics["result"])


def _run_chain(stage: Any, w: Any, monkeypatch: Any) -> list[Any]:
    """Every queued job in order, each through its real backend."""
    ingest = ka.KnowledgeIngestBackend()
    ingest._s3_client, ingest._bucket = stage.s3, BUCKET
    backends = {
        JobType.KNOWLEDGE_INGEST: ingest,
        JobType.KNOWLEDGE_UNDERSTAND: ka.KnowledgeUnderstandBackend(),
        JobType.KNOWLEDGE_EMBED: ka.KnowledgeEmbedBackend(),
    }
    monkeypatch.setattr(ka, "_chunk_embedder_for_site", lambda: (_Embedder(), ""))
    done: list[Any] = []
    while len(done) < len(stage.jobs):
        submission = stage.jobs[len(done)]
        job_id = f"job-{w.project}-{len(done) + 1}"
        done.append((submission.job_type, _run_job(backends[submission.job_type], submission, job_id)))
    return done


def _upload(stage: Any, w: Any, content: bytes) -> str:
    """A PDF stored and understood as an upload is; its artifact id."""
    import hashlib

    digest = hashlib.sha256(content).hexdigest()
    desc = {**_put(stage, f"pdf-{w.project}", content), "content_hash": digest}
    ka._store_artifacts_in_db_sync(w.project, [desc])
    _submit_understand(stage, w, desc)
    return desc["artifact_id"]


def _submit_understand(stage: Any, w: Any, desc: dict[str, Any]) -> None:
    spec = {"sources": [desc], "graph_id": w.default, "extract_mode": "off"}
    stage.jobs.append(
        SimpleNamespace(job_type=JobType.KNOWLEDGE_UNDERSTAND, project_id=w.project, spec=spec)
    )


def _rows(sql: str, *args: Any) -> list[dict[str, Any]]:
    async def fetch() -> list[dict[str, Any]]:
        async with _Acquired() as conn:
            return [dict(row) for row in await conn.fetch(sql, *args)]

    return asyncio.run(fetch())


@needs_pg
def test_a_scan_becomes_proposed_chunks_with_its_pages_and_model(
    stage, world, monkeypatch, ocr  # noqa: F811
):
    scan = _upload(stage, world, _scan(2))
    done = _run_chain(stage, world, monkeypatch)
    assert [kind.value for kind, _ in done] == [
        "knowledge_understand",
        "knowledge_ingest",
        "knowledge_understand",
        "knowledge_embed",
    ]
    assert [result["failed_items"] for _kind, result in done] == [[]] * 4
    _assert_proposed_as_one_run(world)
    (text,) = _rows(
        "SELECT metadata FROM knowledge_artifacts WHERE project_id = $1 AND metadata ? 'ocr'",
        world.project,
    )
    assert text["metadata"]["ocr"]["artifact_id"] == scan
    assert (text["metadata"]["ocr"]["pages"], text["metadata"]["ocr"]["model"]) == ([1, 2], MODEL)


def _tiers(table: str, project: str) -> set[str]:
    rows = _rows(f"SELECT DISTINCT status FROM {table} WHERE project_id = $1", project)
    return {row["status"] for row in rows}


def _assert_proposed_as_one_run(world: Any) -> None:  # noqa: F811
    assert _tiers("knowledge_nodes", world.project) == {"proposed"}
    assert _tiers("knowledge_edges", world.project) == {"proposed"}
    nodes = _rows("SELECT * FROM knowledge_nodes WHERE project_id = $1", world.project)
    (chunk,) = [node for node in nodes if node["content"].get("kind") == "chunk"]
    assert "Porosity of sample 2" in chunk["content"]["excerpt"]
    assert (chunk["content"]["pages"], chunk["content"]["section"]) == ([1, 2], "Pages 1, 2")
    # One run for the review: the document and its chunks.
    assert {node["content"]["job_id"] for node in nodes} == {f"job-{world.project}-3"}


@needs_pg
def test_a_second_pass_calls_no_model_and_never_establishes_the_text(
    stage, world, monkeypatch, ocr  # noqa: F811
):
    scan = _scan()
    _upload(stage, world, scan)
    _run_chain(stage, world, monkeypatch)
    (text,) = _rows(
        "SELECT * FROM knowledge_artifacts WHERE project_id = $1 AND metadata ? 'ocr'",
        world.project,
    )
    stage.jobs.clear()
    _upload(stage, world, scan)
    # A person's own pass over the OCR text, into another graph.
    desc = {key: text[key] for key in ("artifact_id", "content_hash", "kind", "source_ref")}
    _submit_understand(stage, SimpleNamespace(project=world.project, default=world.shared), desc)
    _run_chain(stage, world, monkeypatch)
    assert len(ocr.requests) == 1
    nodes = _rows(
        "SELECT status, graph_id FROM knowledge_nodes WHERE project_id = $1", world.project
    )
    assert world.shared in {node["graph_id"] for node in nodes}
    assert {node["status"] for node in nodes} == {"proposed"}


@needs_pg
def test_a_second_caller_finds_the_ocr_text_a_loop_proposed(
    stage, world, monkeypatch, ocr  # noqa: F811
):
    """ADR-108 D-4: the text is tagged like the loop's other rows; a person
    who brings the same scan gets it, still proposed, without a second read."""
    tags = "SELECT DISTINCT scope_path FROM knowledge_nodes WHERE project_id = $1"
    for path in ("s-1/loop-a", None):
        stage.jobs.clear()
        _upload(stage, world, _scan())
        stage.jobs[-1].spec.update({"scope_path": path} if path else {})
        _run_chain(stage, world, monkeypatch)
        assert _rows(tags, world.project) == [{"scope_path": path}]
        assert _tiers("knowledge_nodes", world.project) == {"proposed"}
    assert len(ocr.requests) == 1


@needs_pg
def test_another_projects_pdf_is_not_read(stage, world, ocr):  # noqa: F811
    scan = _upload(stage, world, _scan())
    result = ka.KnowledgeIngestResult()
    spec = {"kind": "scanned_pdf", "uri": "x", "artifact_id": scan}
    assert chain.text_source(_job({}, "other"), (stage.s3, BUCKET), spec, result) is None
    assert [skip["skipped"] for skip in result.skipped_stages] == ["document_gone"]
    assert ocr.requests == []


@pytest.mark.parametrize(
    ("rows", "own", "expected"),
    [
        ([(True, "established")], {}, {"job_id": "job-ocr"}),
        ([(True, "proposed")], {"job_id": "job-agent"}, {"job_id": "job-ocr"}),
        ([(True, "established"), (False, "established")], {"job_id": "job-agent"}, None),
    ],
)
def test_ocr_chunks_stay_proposed_and_an_agent_keeps_established_ones(
    rows: list[tuple[bool, str]], own: dict[str, Any], expected: dict[str, Any] | None
) -> None:
    ocr = chain.OcrChunks({"job_id": "job-ocr"}, [1], [0])
    target = ka._ChunkTarget("art-1", "p1", "", "", FIXED_V0, ocr)
    stored = [(is_file, status, None, None, "node-1", None) for is_file, status in rows]
    tier = ka._chunk_tier(target, own, stored)
    assert (tier and tier.stamp) == expected
