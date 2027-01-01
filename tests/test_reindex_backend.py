"""KNOWLEDGE_REINDEX dispatcher wire-up tests (S10 follow-up)."""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from umrs.jobs import reindex
from umrs.jobs.models import JobType
from umrs.jobs.reindex import (
    KnowledgeReindexBackend,
    KnowledgeReindexStatusChecker,
    validate_knowledge_reindex_spec,
)
from umrs.knowledge.embedding_metadata import EmbeddingMetadataError
from umrs.knowledge.embedding_spaces import EmbeddingSpace

SPEC = {
    "target_model": "bge-m3",
    "index_name": "knowledge_items_v1_hnsw",
    "database": "umrs_db",
    "table": "knowledge_artifacts_embeddings",
    "embedding_dim": 1024,
    "batch_limit": 250,
}


@pytest.fixture(autouse=True)
def _single_modality_space(monkeypatch):
    monkeypatch.setattr(
        reindex.embedding_space_store,
        "list_spaces",
        lambda _conn: [
            EmbeddingSpace(
                space_id="bge_m3",
                model_name="/srv/models/bge-m3",
                dimension=1024,
                legacy_names=("bge-m3",),
            )
        ],
    )


# ── payload contract ──────────────────────────────────────────────────────


def test_spec_valid_full_zoo():
    out = validate_knowledge_reindex_spec(dict(SPEC))
    assert out["database"] == "umrs_db"
    assert out["target_model"] == "bge-m3"
    assert out["embedding_dim"] == 1024
    assert out["batch_limit"] == 250


@pytest.mark.parametrize(
    ("delta", "match"),
    [
        ({"database": ""}, "spec.database"),
        ({"table": " "}, "spec.table"),
        ({"target_model": " "}, "target_model"),
        ({"index_name": ""}, "index_name"),
        ({"embedding_dim": 0}, "embedding_dim"),
        ({"embedding_dim": -1}, "embedding_dim"),
        ({"batch_limit": 0}, "batch_limit"),
    ],
)
def test_spec_rejects_bad_fields(delta, match):
    bad = {**SPEC, **delta}
    with pytest.raises((EmbeddingMetadataError, Exception), match=match):
        validate_knowledge_reindex_spec(bad)


def test_spec_defaults_applied():
    out = validate_knowledge_reindex_spec(
        {"target_model": "m", "index_name": "i", "database": "d", "table": "t"}
    )
    assert out["batch_limit"] == 500
    assert out["embedding_dim"] is None


def test_reindex_spec_rejects_batch_limit_above_page_cap():
    assert reindex.KNOWLEDGE_REINDEX_MAX_BATCH_LIMIT == 10_000
    out = validate_knowledge_reindex_spec({**SPEC, "batch_limit": 10_000})
    assert out["batch_limit"] == 10_000

    with pytest.raises(EmbeddingMetadataError, match=r"batch_limit.*10000"):
        validate_knowledge_reindex_spec({**SPEC, "batch_limit": 10_001})


@pytest.mark.parametrize("field", ["target_model", "index_name", "database", "table"])
@pytest.mark.parametrize("value", [42, True, ["value"], {"name": "value"}])
def test_reindex_rejects_non_string_required_fields(field, value):
    with pytest.raises(EmbeddingMetadataError, match=rf"{field}.*string"):
        validate_knowledge_reindex_spec({**SPEC, field: value})


@pytest.mark.parametrize("field", ["project_id", "chunk_scheme"])
@pytest.mark.parametrize(
    "value",
    [False, True, 0, 1, 1.5, [], ["project"], {}, {"project": "p1"}],
)
def test_reindex_spec_rejects_non_text_scope_values(field, value):
    with pytest.raises(EmbeddingMetadataError, match=rf"{field}.*string"):
        validate_knowledge_reindex_spec({**SPEC, field: value})


def test_reindex_spec_preserves_omitted_and_null_scopes():
    for scope in (
        {},
        {"project_id": None},
        {"chunk_scheme": None},
        {"project_id": None, "chunk_scheme": None},
    ):
        out = validate_knowledge_reindex_spec({**SPEC, **scope})
        assert out["project_id"] is None
        assert out["chunk_scheme"] is None


def test_reindex_spec_normalizes_text_scope_values():
    out = validate_knowledge_reindex_spec(
        {**SPEC, "project_id": "  project-1  ", "chunk_scheme": "  SENT-V1  "}
    )

    assert out["project_id"] == "project-1"
    assert out["chunk_scheme"] == "sent-v1"


def test_reindex_sweep_selects_same_model_dimension_mismatch():
    cur = _Cur(rows=[("art-other-dim",)])
    spec = validate_knowledge_reindex_spec({**SPEC, "embedding_dim": 768})

    assert reindex._sweep(_Conn(cur), spec, None) == ["art-other-dim"]

    ((sql, params),) = cur.statements
    assert "OR (embedding_dim IS NULL OR embedding_dim <> %s)" in sql
    assert params == (
        "bge-m3",
        768,
        ["knowledge_embed", "knowledge_understand"],
        ["queued", "running"],
        "bge-m3",
        "fixed-v0",
        250,
    )


def test_reindex_sweep_without_dimension_keeps_model_sweep():
    spec = dict(SPEC)
    spec.pop("embedding_dim")
    cur = _Cur()

    reindex._sweep(_Conn(cur), validate_knowledge_reindex_spec(spec), None)

    ((sql, params),) = cur.statements
    assert "embedding_dim" not in sql
    assert params == (
        "bge-m3",
        ["knowledge_embed", "knowledge_understand"],
        ["queued", "running"],
        "bge-m3",
        "fixed-v0",
        250,
    )


def test_failed_skipped_forwards_embedding_dimension(monkeypatch):
    spec = validate_knowledge_reindex_spec(
        {**SPEC, "project_id": "p1", "chunk_scheme": "fixed-v0", "modality": "image"}
    )
    calls = []
    real_count = reindex.count_failed_artifacts

    def count_with_call(conn, target_model, **kwargs):
        calls.append(kwargs)
        return real_count(conn, target_model, **kwargs)

    monkeypatch.setattr(reindex, "count_failed_artifacts", count_with_call)
    count_cur = _Cur()
    assert reindex._failed_skipped(_Conn(count_cur), spec) == 1
    assert calls[-1] == {
        "chunk_scheme": "fixed-v0",
        "project_id": "p1",
        "embedding_dim": 1024,
        "modality": "image",
    }

    sweep_cur = _Cur()
    assert reindex._sweep(_Conn(sweep_cur), spec, None) == []
    count_sql, count_params = count_cur.statements[0]
    sweep_sql, sweep_params = sweep_cur.statements[0]
    dimension_predicate = "(embedding_dim IS NULL OR embedding_dim <> %s)"
    assert dimension_predicate in count_sql
    assert dimension_predicate in sweep_sql
    scope_params = (
        "bge-m3",
        1024,
        "fixed-v0",
        "fixed-v0",
        "fixed-v0",
        "fixed-v0",
        "p1",
        "p1",
        "image",
    )
    assert count_params == scope_params + ("bge-m3", "fixed-v0")
    assert sweep_params == scope_params + (
        ["knowledge_embed", "knowledge_understand"],
        ["queued", "running"],
        "bge-m3",
        "fixed-v0",
        250,
    )

    unscoped = dict(spec)
    unscoped.pop("embedding_dim")
    assert (reindex._failed_skipped(_Conn(_Cur()), unscoped), calls[-1]) == (
        1,
        {
            "chunk_scheme": "fixed-v0",
            "project_id": "p1",
            "modality": "image",
        },
    )


# ── backend execution ─────────────────────────────────────────────────────


class _Cur:
    """``rows`` answers every fetchall; ``batches`` answers successive ones."""

    def __init__(self, rows=(), rowcount=0, batches=None):
        self.statements: list[tuple] = []
        self._rows = list(rows)
        self._batches = [list(b) for b in batches] if batches else None
        self._rowcount = rowcount

    def execute(self, q, p=None):
        self.statements.append((" ".join(str(q).split()), p))

    def fetchall(self):
        if self._batches is not None:
            return self._batches.pop(0) if self._batches else []
        return list(self._rows)

    def fetchone(self):
        return (True,)  # the project's pass lock is free (wave F)

    @property
    def rowcount(self):
        return self._rowcount


class _Conn:
    def __init__(self, cur):
        self._cur = cur

    def cursor(self):
        return self._cur


@contextlib.contextmanager
def _conn_scope(cur):
    yield _Conn(cur)


async def _run_backend(backend, spec):
    job = SimpleNamespace(job_id="j-1", spec=spec, user_id="u-1", priority=0, project_id="p1")
    attempt = SimpleNamespace(attempt_id="a-1")
    return await backend.submit_job(job, attempt)


def _stub_compute(monkeypatch) -> dict:
    called = {}

    def _maintain(database, table, rebuild=False, index_name=None):
        called.update(database=database, table=table, rebuild=rebuild, index_name=index_name)
        return {"action": "rebuild", "index_name": "knowledge_items_v1_hnsw"}

    import umrs.shared.pgvector_index as server_sql  # canonical home post-ADR-053

    monkeypatch.setattr(server_sql, "maintain_pgvector_index", _maintain)
    return called


def _stub_job_service(monkeypatch) -> list:
    submitted: list = []

    class _Svc:
        def submit_job(self, submission):
            submitted.append(submission)
            return f"job-embed-{len(submitted)}"

    monkeypatch.setattr("umrs.jobs.service.get_job_service", lambda: _Svc())
    return submitted


def _run_reembed(monkeypatch):
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/bge-m3")
    cur = _Cur(
        batches=[
            [("art-1",), ("art-2",), ("art-3",)],
            [
                ("art-1", "p1", "k1", "document", {"source_name": "a.md"}),
                ("art-2", "p1", "k2", "document", None),
                ("art-3", "p1", "k3", "code", {}),
            ],
        ]
    )
    monkeypatch.setattr(reindex, "_artifact_conn", lambda: _conn_scope(cur))
    called = _stub_compute(monkeypatch)
    submitted = _stub_job_service(monkeypatch)
    ref = _sync(_run_backend(KnowledgeReindexBackend(), dict(SPEC)))
    return ref, cur, called, submitted


def test_submit_sweeps_reembeds_and_never_stamps(monkeypatch):
    """Until 2026-09-24 this job stamped swept artifacts current with the
    target model WITHOUT recomputing a vector. It now enqueues KNOWLEDGE_EMBED
    per project (the embed job stamps after writing) and issues no UPDATE."""
    ref, cur, called, _ = _run_reembed(monkeypatch)
    assert ("swept=3" in ref, "reembed_jobs=1" in ref, called["rebuild"]) == (True, True, True)
    assert "model=/srv/models/bge-m3" in ref  # resolved to the site embedder
    assert not [q for q, _ in cur.statements if q.startswith("UPDATE")]
    # sweep compares against the site model string the embed job stamps
    assert cur.statements[0][0].startswith("SELECT pg_try_advisory_xact_lock")
    assert cur.statements[1][1][0] == "/srv/models/bge-m3"


def test_reembed_jobs_stay_in_the_jobs_project_with_their_sources(monkeypatch):
    """One project per reindex job (review chunk-data-5): the sweep and the
    re-embed are the job's project's; each source is shaped as ingest
    shapes it (kind + metadata, review chunk-data-1)."""
    _, cur, _, submitted = _run_reembed(monkeypatch)
    by_project = {s.project_id: s for s in submitted}
    assert set(by_project) == {"p1"}
    assert {s.job_type for s in submitted} == {JobType.KNOWLEDGE_EMBED}
    assert by_project["p1"].spec["sources"] == [
        {"artifact_id": "art-1", "source_ref": "k1", "kind": "document",
         "metadata": {"source_name": "a.md"}},
        {"artifact_id": "art-2", "source_ref": "k2", "kind": "document", "metadata": {}},
        {"artifact_id": "art-3", "source_ref": "k3", "kind": "code", "metadata": {}},
    ]  # fmt: skip
    assert by_project["p1"].spec["reason"] == "knowledge_reindex"
    assert cur.statements[2][1] == (["art-1", "art-2", "art-3"], "p1")


def test_reindex_stops_when_sweep_makes_no_progress(monkeypatch):
    """A repeated full page is an error, not another embedding wave."""
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/bge-m3")
    page = [("art-1",), ("art-2",)]
    sources = [
        ("art-1", "p1", "k1", "document", {"source_name": "a.md"}),
        ("art-2", "p1", "k2", "document", {}),
    ]
    cur = _Cur(batches=[page, sources, [], page, sources, []])
    monkeypatch.setattr(reindex, "_artifact_conn", lambda: _conn_scope(cur))
    _stub_compute(monkeypatch)
    submitted = _stub_job_service(monkeypatch)

    with pytest.raises(EmbeddingMetadataError, match="sweep stalled.*did not advance"):
        _sync(_run_backend(KnowledgeReindexBackend(), dict(SPEC, batch_limit=2)))

    assert len(submitted) == 1
    sweep_statements = [
        q for q, _ in cur.statements if "SELECT artifact_id FROM knowledge_artifacts" in q
    ]
    assert len(sweep_statements) == 2


@pytest.mark.parametrize("site", ["", "/srv/models/e5-base-v2"])
def test_target_model_must_be_the_site_embedder(monkeypatch, site):
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", site)
    cur = _Cur(rows=[("art-1",)])
    monkeypatch.setattr(reindex, "_artifact_conn", lambda: _conn_scope(cur))
    with pytest.raises(EmbeddingMetadataError, match="not this site's embedder"):
        _sync(_run_backend(KnowledgeReindexBackend(), dict(SPEC)))
    assert cur.statements == []  # refused before any sweep


def test_submit_no_stale_ref_and_no_compute(monkeypatch):
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/bge-m3")
    cur = _Cur(rows=[], rowcount=0)
    monkeypatch.setattr(reindex, "_artifact_conn", lambda: _conn_scope(cur))
    import umrs.shared.pgvector_index as server_sql  # canonical home post-ADR-053

    def _boom(*_a, **_k):  # pragma: no cover - must never be called here
        raise AssertionError("maintain must not run with zero stale rows")

    monkeypatch.setattr(server_sql, "maintain_pgvector_index", _boom)
    ref = _sync(_run_backend(KnowledgeReindexBackend(), dict(SPEC)))
    assert "swept=0" in ref and "reembed_jobs=0" in ref


def _sync(coro):
    import asyncio

    return asyncio.run(coro)


# ── status checker ────────────────────────────────────────────────────────


def _make_attempt(ref):
    return (
        SimpleNamespace(attempt_id="a-1", backend_ref=ref),
        SimpleNamespace(job_id="j-1", spec={}),
    )


def test_checker_succeeds_on_valid_ref():
    attempt, job = _make_attempt(
        "knowledge_reindex|database=umrs_db|table=kae|index=ix|model=bge|swept=4|reembed_jobs=2"
    )
    result = _sync(KnowledgeReindexStatusChecker().check_status(attempt, job))
    assert result.status == "succeeded"
    assert (result.metrics["swept"], result.metrics["reembed_jobs"]) == ("4", "2")


def test_checker_reports_modality_scope():
    spec = validate_knowledge_reindex_spec({**SPEC, "modality": "image"})
    ref = reindex._backend_ref(
        spec, reindex._PassTotals(swept=4, enqueued=2, pages=1)
    )
    assert reindex._parse_ref(ref)["modality"] == "image"

    attempt, job = _make_attempt(ref)
    result = _sync(KnowledgeReindexStatusChecker().check_status(attempt, job))
    assert result.status == "succeeded"
    assert result.metrics == {
        "swept": "4",
        "reembed_jobs": "2",
        "pages": "1",
        "failed_skipped": "0",
        "modality": "image",
    }


def test_checker_fails_on_missing_or_malformed_ref():
    attempt, job = _make_attempt(None)
    assert _sync(KnowledgeReindexStatusChecker().check_status(attempt, job)).status == "failed"
    attempt, job = _make_attempt("custom|foo=bar")
    assert _sync(KnowledgeReindexStatusChecker().check_status(attempt, job)).status == "failed"


def test_checker_reports_permanently_skipped_artifacts():
    ref = (
        "knowledge_reindex|database=db|table=items|index=idx|model=model|"
        "scheme=fixed-v0|swept=12|reembed_jobs=2|pages=3|failed_skipped=9"
    )
    attempt, job = _make_attempt(ref)
    result = _sync(KnowledgeReindexStatusChecker().check_status(attempt, job))

    assert result.status == "succeeded"
    assert result.metrics == {
        "swept": "12",
        "reembed_jobs": "2",
        "pages": "3",
        "failed_skipped": "9",
    }

    legacy_attempt, legacy_job = _make_attempt(ref.replace("|failed_skipped=9", ""))
    legacy_result = _sync(
        KnowledgeReindexStatusChecker().check_status(legacy_attempt, legacy_job)
    )
    assert legacy_result.status == "succeeded"
    assert legacy_result.metrics == {
        "swept": "12",
        "reembed_jobs": "2",
        "pages": "3",
        "failed_skipped": "0",
    }


# ── wiring ────────────────────────────────────────────────────────────────


def test_not_submittable_over_the_job_lane():
    """Created server-side only; the ZMQ submit lane refuses the type."""
    from umrs.server.job_tracking_handler import VALID_JOB_TYPES

    assert JobType.KNOWLEDGE_REINDEX.value not in VALID_JOB_TYPES


def test_factory_and_checker_registered():
    src = (
        Path(__file__).resolve().parents[1] / "src" / "umrs" / "jobs" / "adapters.py"
    ).read_text()
    assert "KnowledgeReindexBackend" in src
    # The factory is a job-type table (2026-09-24 complexity paydown).
    assert "JobType.KNOWLEDGE_REINDEX: knowledge_reindex_backend" in src
    assert "KnowledgeReindexStatusChecker" in src
