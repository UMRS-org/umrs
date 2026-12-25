"""ADR-118 D-7, ADR-084 D-2 and KN-1: an agent proposes. Its writes leave
established graph rows as they were, and the records of its runs land
proposed. Needs a migrated test database (``UMRS_TEST_DB_URL``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode, KnowledgeStore

_URL = os.environ.get("UMRS_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not _URL, reason="needs UMRS_TEST_DB_URL")
AGENT = {"origin_actor": "agent"}
SCOPED = {"scope_path": "s-1/loop-2"}


class _Graph:
    """One project; every call opens its own pool."""

    def __init__(self) -> None:
        self.project = f"keep-{uuid.uuid4().hex[:8]}"
        self.art = f"art-{self.project}"
        self.file = f"node-file-{self.art}"
        self.queued: list[Any] = []

    def run(self, steps: Any) -> Any:
        async def go() -> Any:
            async with ka._open_pool() as pool:
                return await steps(KnowledgeStore(pool))

        return asyncio.run(go())

    def sql(self, statement: str, *args: Any) -> list[Any]:
        return self.run(lambda store: store._pool.fetch(statement, *args))

    def node(self, node_id: str) -> Any:
        sql = (
            "SELECT status, content, content_hash, source_ir, label, scope_path "
            "FROM knowledge_nodes WHERE node_id = $1"
        )
        return dict(self.sql(sql, node_id)[0])

    def understand(self, data: bytes, **spec: Any) -> dict[str, Any]:
        """Run an understand job that reads *data* for the artifact."""
        self.stored_bytes = data
        source = {"artifact_id": self.art, "content_hash": "h", "source_ref": "any/key"}
        spec = {"sources": [{**source, "kind": "document"}], "extract_mode": "off", **spec}
        job = SimpleNamespace(
            job_id=f"job-{uuid.uuid4().hex[:6]}", project_id=self.project, user_id="u", spec=spec
        )
        attempt = SimpleNamespace(attempt_id="att-1", metrics={})
        self.ref = asyncio.run(ka.KnowledgeUnderstandBackend().submit_job(job, attempt))
        found = json.loads(attempt.metrics["result"])
        assert found["failed_items"] == []
        return found


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: _URL)
    monkeypatch.setattr(ka, "_build_s3_client", lambda _spec: (None, "bucket"))
    monkeypatch.setattr(ka, "_derive_a2l_link", lambda *_a, **_kw: None)
    made = _Graph()
    monkeypatch.setattr(ka, "_enqueue_embed_job", lambda *a: made.queued.extend(a[3]))
    monkeypatch.setattr(ka, "_understand_bytes", lambda *_a: made.stored_bytes)
    made.sql(
        "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
        "source_ref, status) VALUES ($1, $1, 'document', $2, 'own/key', 'active')",
        made.art,
        made.project,
    )
    yield made
    for table in ("knowledge_nodes", "knowledge_artifacts"):
        made.sql(f"DELETE FROM {table} WHERE project_id = $1", made.project)


def _rows(graph: _Graph, text: str, **kw: Any) -> tuple[KnowledgeNode, KnowledgeEdge]:
    content = {"excerpt": text, **kw.pop("content", {})}
    name = graph.project
    node = KnowledgeNode(f"n-{name}", name, text, "entity", content, text, **kw)
    edge = KnowledgeEdge(f"e-{name}", name, node.node_id, node.node_id, "mentions", content, **kw)
    return node, edge


def _typed(rows: tuple[Any, Any]) -> tuple[Any, Any]:
    node, edge = rows
    return (
        dataclasses.replace(node, node_class="r4:Document"),
        dataclasses.replace(edge, relation_class="r4:mentions"),
    )


def _chunk(rows: tuple[Any, Any]) -> tuple[Any, Any]:
    return dataclasses.replace(rows[0], search_text=rows[0].label), rows[1]


def _classes(graph: _Graph) -> list[str | None]:
    sql = "SELECT node_class FROM knowledge_nodes WHERE project_id = $1"
    return [row[0] for row in graph.sql(sql, graph.project)]


def _write(graph: _Graph, rows: tuple[Any, Any]) -> tuple[bool, bool]:
    async def steps(store: KnowledgeStore) -> tuple[bool, bool]:
        return await store.upsert_node(rows[0]), await store.upsert_edge(rows[1])

    return graph.run(steps)


def _texts(graph: _Graph) -> list[str]:
    sql = (
        "SELECT content->>'excerpt' FROM knowledge_nodes WHERE project_id = $1 UNION ALL "
        "SELECT content->>'excerpt' FROM knowledge_edges WHERE project_id = $1"
    )
    return [row[0] for row in graph.sql(sql, graph.project)]


@pytest.mark.parametrize("shape", [tuple, _typed, _chunk])
def test_the_store_keeps_an_established_row_from_an_agent(graph, shape):
    assert _write(graph, shape(_rows(graph, "person"))) == (True, True)
    agent = shape(_rows(graph, "agent", status="proposed", content=AGENT))
    assert _write(graph, agent) == (False, False)
    assert _texts(graph) == ["person"] * 2
    assert _classes(graph) == ["r4:Document" if shape is _typed else None]


@pytest.mark.parametrize(
    ("stored", "written"),
    [
        ({}, {}),  # a person's re-ingest, a reindex
        ({}, {"status": "proposed"}),  # a loop's finding
        ({}, {"status": "proposed", "content": {"origin_actor": "extracted"}}),
        ({"status": "proposed"}, {"status": "proposed", "content": AGENT}),
    ],
)
def test_every_other_write_still_updates(graph, stored, written):
    _write(graph, _rows(graph, "old", **stored))
    assert _write(graph, _rows(graph, "new", **written)) == (True, True)
    assert _texts(graph) == ["new"] * 2


def _current_irs(graph: _Graph) -> list[str]:
    sql = "SELECT ir_id FROM knowledge_ir WHERE artifact_id = $1 AND status = 'current'"
    return [row[0] for row in graph.sql(sql, graph.art)]


@pytest.mark.parametrize("actor", [AGENT, SCOPED])
def test_an_agents_job_leaves_an_established_document_alone(graph, monkeypatch, actor):
    """An older extractor's IR does not stop the job as "already understood"."""
    with monkeypatch.context() as older:
        older.setattr(ka, "_KNOWLEDGE_EXTRACTOR_VERSION", "1.1.0")
        graph.understand(b"the person's text")
    before, irs = graph.node(graph.file), _current_irs(graph)
    graph.queued.clear()
    found = graph.understand(b"the agent's text", **actor)
    assert graph.node(graph.file) == before
    assert _current_irs(graph) == irs == [before["source_ir"]]
    assert (found["established_kept"], found["nodes_created"]) == (1, 0)
    assert "established document" in found["kept_documents"][0]["reason"]
    assert graph.ref.endswith("|kept=1")
    assert graph.queued == []  # its embed job would bring the agent's bytes


def _in_graph(graph: _Graph, name: str) -> tuple[str, str]:
    """A named graph's id and the id of its file node of the artifact."""
    graph_id = f"g-{name}-{graph.project}"
    return graph_id, f"node-file-{graph_id}-{graph.art}"


@pytest.mark.parametrize("actor", [AGENT, SCOPED])
def test_an_agent_may_propose_the_document_in_another_graph(graph, monkeypatch, actor):
    """The person's document, its IR included, stays what it was."""
    with monkeypatch.context() as older:
        older.setattr(ka, "_KNOWLEDGE_EXTRACTOR_VERSION", "1.1.0")
        graph.understand(b"same text")
    before = graph.node(graph.file)
    graph.queued.clear()
    other, file_node = _in_graph(graph, "b")
    found = graph.understand(b"same text", graph_id=other, **actor)
    assert graph.node(file_node)["status"] == "proposed"
    assert graph.node(graph.file) == before
    assert _current_irs(graph) == [before["source_ir"]]
    assert "established_kept" not in found
    assert len(graph.queued) == 1


def test_a_stale_copy_elsewhere_does_not_stop_an_agent(graph, monkeypatch):
    with monkeypatch.context() as older:
        older.setattr(ka, "_KNOWLEDGE_EXTRACTOR_VERSION", "1.1.0")
        graph.understand(b"same text")
    graph.understand(b"same text", graph_id=_in_graph(graph, "b")[0])
    irs = _current_irs(graph)
    other, file_node = _in_graph(graph, "c")
    graph.understand(b"same text", graph_id=other, **AGENT)
    assert graph.node(file_node)["source_ir"] == irs[0]
    assert _current_irs(graph) == irs


def test_an_agent_leaves_a_document_a_person_is_adding(graph, monkeypatch):
    """The person's IR is stored, its file node is not: extraction runs."""
    extract, found = ka._nodes_edges_for_artifact, []

    def extracting(*args: Any, **kw: Any) -> Any:
        if not found:
            found.append({})
            found.append(graph.understand(b"the agent's text", **AGENT))
        return extract(*args, **kw)

    monkeypatch.setattr(ka, "_nodes_edges_for_artifact", extracting)
    graph.understand(b"the person's text")
    node = graph.node(graph.file)
    assert (node["status"], node["content"]["excerpt"]) == ("established", "the person's text")
    assert _current_irs(graph) == [node["source_ir"]]
    assert "not written it yet" in found[1]["kept_documents"][0]["reason"]


def test_an_agents_new_reading_of_its_own_document_becomes_current(graph, monkeypatch):
    with monkeypatch.context() as older:
        older.setattr(ka, "_KNOWLEDGE_EXTRACTOR_VERSION", "1.1.0")
        graph.understand(b"old", **AGENT)
    graph.understand(b"new", **AGENT)
    node = graph.node(graph.file)
    assert node["content"]["excerpt"] == "new"
    assert _current_irs(graph) == [node["source_ir"]]


def test_a_person_makes_an_agents_reading_current(graph):
    """An IR an agent's job stored as superseded is not stuck there."""
    graph.understand(b"the person's text")
    other, file_node = _in_graph(graph, "b")
    graph.understand(b"other text", graph_id=other, **AGENT)
    irs, agents = _current_irs(graph), graph.node(file_node)["source_ir"]
    assert irs == [graph.node(graph.file)["source_ir"]] != [agents]
    graph.understand(b"other text", graph_id=other)
    assert _current_irs(graph) == [agents]


def test_two_understand_jobs_decide_on_an_ir_one_after_the_other(graph):
    async def steps(store: KnowledgeStore) -> bool:
        async def second() -> None:
            async with ka._artifact_ir_lock(store, graph.art):
                pass

        async with ka._artifact_ir_lock(store, graph.art):
            waiting = asyncio.create_task(second())
            await asyncio.sleep(0.3)
            waited = not waiting.done()
        await waiting
        return waited

    assert graph.run(steps)


def test_a_persons_reingest_still_updates_the_document(graph, monkeypatch):
    with monkeypatch.context() as older:
        older.setattr(ka, "_KNOWLEDGE_EXTRACTOR_VERSION", "1.1.0")
        graph.understand(b"old text")
    found = graph.understand(b"new text")
    assert graph.node(graph.file)["content"]["excerpt"] == "new text"
    assert "established_kept" not in found


_GRAPH_JSON = b'{"nodes": [{"id": "a", "label": "A"}], "edges": []}'


@pytest.mark.parametrize("actor", [AGENT, SCOPED])
def test_an_established_row_of_an_agents_document_is_kept_and_counted(graph, actor):
    """A person established one row; the agent's job writes its rows again."""
    graph.understand(_GRAPH_JSON, **actor)
    graph.sql(
        "UPDATE knowledge_nodes SET status = 'established', label = 'reviewed', "
        "content = content || '{\"note\": \"mine\"}' "
        "WHERE project_id = $1 AND node_id LIKE 'node-sem-%'",
        graph.project,
    )
    graph.sql("DELETE FROM knowledge_nodes WHERE node_id = $1", graph.file)
    found = graph.understand(_GRAPH_JSON, **actor)
    kept = graph.sql(
        "SELECT content->>'note' FROM knowledge_nodes "
        "WHERE project_id = $1 AND status = 'established'",
        graph.project,
    )
    assert [row[0] for row in kept] == ["mine"]
    assert (found["established_kept"], found["nodes_created"]) == (1, 1)


def _record(graph: _Graph, monkeypatch: Any, kind: str, spec: dict[str, Any]) -> str:
    """Write a run's own graph records; the run's id."""
    monkeypatch.setattr(ka, "_fire_coroutine", lambda coro, _label: asyncio.run(coro))
    job = SimpleNamespace(
        job_id=f"run-{uuid.uuid4().hex[:8]}", project_id=graph.project, user_id="u", spec=spec
    )
    if kind == "failed":
        ka.enqueue_ingest_failure(job, attempt_no=1, exit_reason="boom")
        return job.job_id
    outputs = [{"artifact_id": graph.art, "kind": "document"}]
    where = (graph.project, "u", job, SimpleNamespace(attempt_id="t"), "wf", "st")
    ka._create_produced_by_edges(outputs, *where)
    return job.job_id


@pytest.mark.parametrize("kind", ["produced", "failed"])
@pytest.mark.parametrize("spec", [AGENT, SCOPED, {}])
def test_a_runs_records_inherit_who_caused_it(graph, monkeypatch, kind, spec):
    run = _record(graph, monkeypatch, kind, spec)
    want = ("proposed", "agent", run, spec.get("scope_path")) if spec else None
    for table, count in (("knowledge_nodes", 2), ("knowledge_edges", 1)):
        rows = graph.sql(
            "SELECT status, content->>'origin_actor', content->>'job_id', scope_path "
            f"FROM {table} WHERE project_id = $1",
            graph.project,
        )
        assert len(rows) == count
        if want:
            assert {tuple(row) for row in rows} == {want}
        else:
            assert {tuple(row)[:2] for row in rows} == {("established", None)}


@pytest.mark.parametrize("spec", [AGENT, SCOPED])
def test_an_agents_run_keeps_a_persons_artifact_node(graph, monkeypatch, spec):
    first = _record(graph, monkeypatch, "produced", {})
    _record(graph, monkeypatch, "produced", spec)
    node = graph.node(graph.art)
    assert (node["status"], node["content"]["produced_by_job_id"]) == ("established", first)


@pytest.mark.parametrize("spec", [AGENT, SCOPED])
def test_a_persons_run_establishes_the_artifact_node_it_replaces(graph, monkeypatch, spec):
    agents = _record(graph, monkeypatch, "produced", spec)
    run = _record(graph, monkeypatch, "produced", {})
    node = graph.node(graph.art)
    assert (node["status"], node["content"]["produced_by_job_id"]) == ("established", run)
    assert graph.node(f"prod-job-{agents}")["status"] == "proposed"
