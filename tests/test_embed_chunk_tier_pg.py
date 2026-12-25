"""ADR-118 D-7: the chunks of an agent's document are proposed, and no agent
rewrites a person's chunks.

A chunk holds the document's text. The understand job queued its embed job
without the actor, so an agent's text landed established beside its proposed
file node; and an embed job wrote whatever object its spec named over the
stored chunks. Needs a migrated test database (``UMRS_TEST_DB_URL``).
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.jobs import knowledge_adapters as ka

_URL = os.environ.get("UMRS_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not _URL, reason="needs UMRS_TEST_DB_URL")
AGENT = {"origin_actor": "agent"}


class _Lane:
    lane, scheme = "test", "fixed-v0"

    def chunk_and_embed(self, texts: list[str]) -> list[dict[str, Any]]:
        chunks = [[{"text": w, "start": 0, "end": len(w)} for w in t.split()] for t in texts]
        return [{"chunks": c, "vectors": [[1.0] + [0.0] * 767] * len(c)} for c in chunks]


async def _connect() -> Any:
    import asyncpg

    conn = await asyncpg.connect(_URL)
    await conn.set_type_codec(
        "jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
    )
    return conn


class _Doc:
    """One artifact and its file node; ``embed`` runs the chunk writer."""

    def __init__(self) -> None:
        self.project = f"tier-{uuid.uuid4().hex[:8]}"
        self.art = f"art-{self.project}"

    def sql(self, statement: str, *args: Any) -> list[Any]:
        async def go() -> list[Any]:
            conn = await _connect()
            try:
                return await conn.fetch(statement, *args)
            finally:
                await conn.close()

        return asyncio.run(go())

    def seed(
        self, status: str = "established", scope_path: str | None = None, **content: Any
    ) -> None:
        self.sql(
            "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
            "source_ref, status) VALUES ($1, $1, 'document', $2, 'own/key', 'active')",
            self.art,
            self.project,
        )
        self.sql(
            "INSERT INTO knowledge_nodes (node_id, project_id, label, node_type, content, "
            "content_hash, status, scope_path) VALUES ($1, $2, $1, 'file', $3, 'h', $4, $5)",
            f"node-file-{self.art}",
            self.project,
            {"artifact_id": self.art, **content},
            status,
            scope_path,
        )

    def embed(self, text: str, **spec: Any) -> str:
        """Run an embed job over *text*, one chunk per word; its backend ref."""
        self.stored_bytes = text.encode()
        spec["sources"] = [{"artifact_id": self.art, "source_ref": "any/key"}]
        job = SimpleNamespace(job_id="job-embed", project_id=self.project, spec=spec)
        attempt = SimpleNamespace(attempt_id="att-1", metrics={})
        ref = asyncio.run(ka.KnowledgeEmbedBackend().submit_job(job, attempt))
        assert json.loads(attempt.metrics["result"])["failed_items"] == []
        return ref

    def rows(self, table: str = "knowledge_nodes") -> list[tuple[Any, ...]]:
        """``(status, origin_actor, job_id, scope_path)`` of each chunk row."""
        kind = "chunk" if table == "knowledge_nodes" else "part_of"
        found = self.sql(
            "SELECT status, content->>'origin_actor', content->>'job_id', scope_path "
            f"FROM {table} WHERE project_id = $1 AND content->>'kind' = $2 ORDER BY 1, 2",
            self.project,
            kind,
        )
        return [tuple(row) for row in found]

    def establish(self, where: str = "true") -> None:
        """A person establishes the chunk nodes that match *where*."""
        self.sql(
            "UPDATE knowledge_nodes SET status = 'established' WHERE project_id = $1 "
            f"AND content->>'kind' = 'chunk' AND {where}",
            self.project,
        )

    def vectors_match(self) -> bool:
        """Whether each chunk has one vector, of the text it holds."""
        found = self.sql(
            "SELECT n.content_hash = e.content_hash AND md5(n.search_text) = n.content_hash "
            "FROM knowledge_nodes n LEFT JOIN knowledge_node_embeddings e USING (node_id) "
            "WHERE n.project_id = $1 AND n.content->>'kind' = 'chunk'",
            self.project,
        )
        return bool(found) and all(row[0] for row in found)

    def texts(self) -> list[str]:
        found = self.sql(
            "SELECT search_text FROM knowledge_nodes WHERE project_id = $1 "
            "AND content->>'kind' = 'chunk' ORDER BY node_id",
            self.project,
        )
        return [row[0] for row in found]


@pytest.fixture
def doc(monkeypatch):
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/e5-base-v2")
    monkeypatch.delenv("UMRS_KNOWLEDGE_CHUNK_SCHEME", raising=False)
    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: _URL)
    monkeypatch.setattr(ka, "_chunk_embedder_for_site", lambda: (_Lane(), ""))
    monkeypatch.setattr(ka, "_build_s3_client", lambda _spec: (None, "bucket"))
    made = _Doc()
    monkeypatch.setattr(
        ka,
        "read_chunked_bytes",
        lambda *_a: ka._Bounded(made.stored_bytes, len(made.stored_bytes)),
    )
    yield made
    for table in ("knowledge_nodes", "knowledge_artifacts"):
        made.sql(f"DELETE FROM {table} WHERE project_id = $1", made.project)


@pytest.mark.parametrize("spec", [AGENT, {"scope_path": "s-1/loop-2"}])
def test_an_agents_chunks_land_proposed_under_its_understand_job(doc, spec):
    doc.seed("proposed", spec.get("scope_path"), **AGENT)
    doc.embed("one two", parent_job_id="job-understand", **spec)
    row = ("proposed", "agent", "job-understand", spec.get("scope_path"))
    assert doc.rows() == doc.rows("knowledge_edges") == [row] * 2


def test_a_persons_chunks_land_established_as_before(doc):
    doc.seed()
    doc.embed("one", parent_job_id="job-understand")
    row = ("established", None, None, None)
    assert doc.rows() == doc.rows("knowledge_edges") == [row]


def test_an_agent_never_rewrites_established_chunks(doc):
    doc.seed()
    doc.embed("person text")
    ref = doc.embed("agent", **AGENT)
    assert doc.texts() == ["person", "text"]
    assert [row[:2] for row in doc.rows()] == [("established", None)] * 2
    assert "|embedded=0|skipped=1|" in ref


def test_an_agent_may_rewrite_its_own_proposed_chunks(doc):
    doc.seed("proposed", **AGENT)
    doc.embed("old tail", parent_job_id="job-1", **AGENT)
    doc.embed("new", parent_job_id="job-2", **AGENT)
    assert doc.texts() == ["new"]
    assert doc.rows() == [("proposed", "agent", "job-2", None)]


def test_a_reembed_keeps_the_tier_of_an_agents_document(doc):
    """A reindex names no actor, and its new cut has more chunks."""
    doc.seed("proposed", job_id="job-1", **AGENT)
    doc.embed("one", parent_job_id="job-1", **AGENT)
    doc.embed("one two", parent_job_id="job-reindex", reason="knowledge_reindex")
    assert doc.rows() == [("proposed", "agent", "job-1", None)] * 2


def test_an_agents_embed_waits_for_a_persons(doc):
    """Else both see a document without chunks, and the later one overwrites."""
    doc.seed()
    target = ka._ChunkTarget(doc.art, doc.project, "", "", "fixed-v0")

    async def go() -> bool:
        person, agent = await _connect(), await _connect()
        try:
            async with agent.transaction():
                async with person.transaction():
                    await ka._resolve_target(person, target)
                    waiting = asyncio.create_task(ka._resolve_target(agent, target))
                    await asyncio.sleep(0.3)
                    waited = not waiting.done()
                await waiting
                return waited
        finally:
            await person.close()
            await agent.close()

    assert asyncio.run(go())


@pytest.mark.parametrize("reviewed", ["true", "content->>'chunk_index' = '0'"])
def test_a_reindex_updates_established_chunks_of_an_agents_document(doc, reviewed):
    """Chunks written before they had a tier, or one a person established."""
    doc.seed("proposed", job_id="job-1", **AGENT)
    doc.embed("old1 old2", parent_job_id="job-1", **AGENT)
    doc.establish(reviewed)
    before = doc.rows()
    ref = doc.embed("new1 new2 new3", reason="knowledge_reindex")
    assert doc.texts() == ["new1", "new2", "new3"]
    assert doc.vectors_match()
    assert "|embedded=3|skipped=0|" in ref
    kept = sum(row[0] == "established" for row in before)
    agents = ("proposed", "agent", "job-1", None)
    assert doc.rows() == [("established", None, None, None)] * kept + [agents] * (3 - kept)
    assert doc.rows("knowledge_edges") == [agents] * 3


def test_a_chunk_the_store_keeps_keeps_its_vector(doc, monkeypatch):
    """The upsert has the last word, whatever tier the job read before."""
    doc.seed("proposed", **AGENT)
    doc.embed("old1 old2", parent_job_id="job-1", **AGENT)
    doc.establish("content->>'chunk_index' = '0'")
    as_read_before = ka._DOCUMENT_TIERS_SQL.replace("n.status", "'proposed'")
    monkeypatch.setattr(ka, "_DOCUMENT_TIERS_SQL", as_read_before)
    ref = doc.embed("new1 new2", parent_job_id="job-2", **AGENT)
    assert doc.texts() == ["old1", "new2"]
    assert doc.vectors_match()
    assert "|embedded=1|" in ref and ref.endswith("|kept=1")


def test_a_chunk_established_while_an_agents_job_writes(doc, monkeypatch):
    """The person waits for the job, so the chunk and its vector agree."""
    doc.seed("proposed", **AGENT)
    doc.embed("old1 old2", parent_job_id="job-1", **AGENT)
    write, person = ka._write_chunk, []

    async def with_a_person(*args: Any) -> Any:
        if not person:
            person.append(asyncio.create_task(asyncio.to_thread(doc.establish)))
            await asyncio.sleep(0.5)
        return await write(*args)

    monkeypatch.setattr(ka, "_write_chunk", with_a_person)
    doc.embed("new1 new2", parent_job_id="job-2", **AGENT)
    assert doc.texts() == ["new1", "new2"]
    assert doc.vectors_match()
    assert [row[0] for row in doc.rows()] == ["established"] * 2
