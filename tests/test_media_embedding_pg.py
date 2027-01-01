"""An uploaded image is found by a text question, inside its own space and the
caller's scope (ADR-083 amendment 2027-01-02). Needs a migrated test database
(``UMRS_TEST_DB_URL``)."""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge import embedding_metadata, media_embedding
from umrs.knowledge.embedding_spaces import EmbeddingSpace
from umrs.knowledge.retrieval import media
from umrs.knowledge.retrieval.types import RetrieveSpec

_URL = os.environ.get("UMRS_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not _URL, reason="needs UMRS_TEST_DB_URL")
MODEL = "test-omni"
SPACE = EmbeddingSpace(
    space_id="test_omni",
    model_name=MODEL,
    dimension=3,
    modalities=("image", "audio", "video"),
    query_prefix="query: ",
)
VECTORS = {b"\x89PNG\r\n\x1a\ncat": [1.0, 0.0, 0.0], b"\x89PNG\r\n\x1a\ndog": [0.0, 1.0, 0.0]}


class _Encoder:
    model = MODEL

    def encode_image(self, content: bytes) -> list[float]:
        return VECTORS[content]

    def encode_queries(self, texts, prefix=""):
        assert prefix == SPACE.query_prefix
        return [[0.9, 0.1, 0.0] if "cat" in text else [0.1, 0.9, 0.0] for text in texts]


@pytest.fixture
def pool():
    from psycopg2.pool import ThreadedConnectionPool

    made = ThreadedConnectionPool(1, 2, _URL)
    yield made
    made.closeall()


def run_sql(pool, sql: str, *args: Any) -> list[tuple]:
    conn = pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(sql, args)
            return list(cur.fetchall()) if cur.description else []
    finally:
        pool.putconn(conn)


@pytest.fixture
def site(monkeypatch, pool):
    objects = dict(zip(("cat", "dog"), VECTORS, strict=True))
    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: _URL)
    monkeypatch.setattr(
        ka, "_chunk_embedder_for_site", lambda: (SimpleNamespace(lane="t", scheme="fixed-v0"), "")
    )
    monkeypatch.setattr(ka, "_build_s3_client", lambda _spec: (None, "bucket"))
    monkeypatch.setattr(
        ka, "_fetch_artifact_prefix", lambda _c, _b, ref, _n: (objects[ref], len(objects[ref]))
    )
    monkeypatch.setattr(media_embedding, "media_enabled", lambda: True)
    monkeypatch.setattr(media_embedding, "media_encoder", lambda _project: _Encoder())
    monkeypatch.setattr("umrs.knowledge.store.site_embedding_spaces", lambda: [SPACE])
    project = f"media-{uuid.uuid4().hex[:8]}"
    for name in objects:
        run_sql(
            pool,
            "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
            "source_ref, status, metadata) VALUES (%s, %s, 'image', %s, %s, 'active', %s)",
            f"{project}-{name}",
            f"{project}-{name}",
            project,
            name,
            json.dumps({"source_name": f"{name}.png"}),
        )
    yield project
    for table in ("knowledge_nodes", "knowledge_artifacts"):
        run_sql(pool, f"DELETE FROM {table} WHERE project_id = %s", project)
    run_sql(pool, "DELETE FROM knowledge_embedding_spaces WHERE space_id = 'test_omni'")


def embed(project: str, **spec: Any) -> tuple[str, list[dict[str, Any]]]:
    """Run an embed job over both images: its backend ref and failures."""
    spec["sources"] = [
        {"artifact_id": f"{project}-{n}", "source_ref": n, "kind": "image",
         "metadata": {"source_name": f"{n}.png"}}
        for n in ("cat", "dog")
    ]
    job = SimpleNamespace(job_id="job-embed", project_id=project, spec=spec)
    attempt = SimpleNamespace(attempt_id="att-1", metrics={})
    ref = asyncio.run(ka.KnowledgeEmbedBackend().submit_job(job, attempt))
    return ref, json.loads(attempt.metrics["result"])["failed_items"]


def ask(pool, project: str, text: str) -> tuple[list[dict], dict]:
    return media.media_lane(pool, RetrieveSpec(queries=(text,), project_id=project))


def test_a_text_question_finds_the_image(pool, site):
    ref, failed = embed(site)
    assert failed == [] and "|embedded=2|" in ref
    hits, report = ask(pool, site, "a cat")
    assert report["status"] == "ok", report
    assert [h["source_name"] for h in hits] == ["cat.png", "dog.png"]
    assert hits[0]["modality"] == "image" and hits[0]["score"] > 0.9
    assert ask(pool, site, "a dog")[0][0]["source_name"] == "dog.png"


def test_a_second_run_writes_the_same_rows(pool, site):
    embed(site)
    embed(site)
    count = "SELECT count(*) FROM knowledge_nodes WHERE project_id = %s"
    assert run_sql(pool, count, site) == [(4,)]  # two file nodes, two media nodes


def test_another_project_sees_nothing(pool, site):
    embed(site)
    hits, report = ask(pool, "some-other-project", "a cat")
    assert (hits, report["status"]) == ([], "ok")


def test_an_image_of_a_deleted_artifact_is_not_found(pool, site):
    embed(site)
    run_sql(pool, "DELETE FROM knowledge_artifacts WHERE artifact_id = %s", f"{site}-cat")
    assert [h["source_name"] for h in ask(pool, site, "a cat")[0]] == ["dog.png"]


def test_an_agents_image_lands_proposed_with_its_file_node(pool, site):
    embed(site, origin_actor="agent", parent_job_id="job-understand")
    rows = run_sql(
        pool,
        "SELECT DISTINCT status, content->>'job_id' FROM knowledge_nodes WHERE project_id = %s",
        site,
    )
    assert rows == [("proposed", "job-understand")]


def test_an_agent_leaves_an_established_image_alone(pool, site):
    embed(site)
    ref, _failed = embed(site, origin_actor="agent")
    assert "|embedded=0|" in ref and ref.endswith("|kept=2")
    statuses = run_sql(
        pool, "SELECT DISTINCT status FROM knowledge_nodes WHERE project_id = %s", site
    )
    assert statuses == [("established",)]


def test_a_text_sweep_passes_embedded_images_over(pool, site):
    def stale(**options: Any) -> list[str]:
        conn = pool.getconn()
        try:
            return embedding_metadata.select_stale_artifacts(
                conn, "e5-base-v2", project_id=site, **options
            )
        finally:
            pool.putconn(conn)

    assert len(stale(skip_media=True)) == 2  # not embedded yet
    embed(site)
    assert len(stale()) == 2 and stale(skip_media=True) == []
