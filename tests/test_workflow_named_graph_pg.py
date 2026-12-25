"""Knowledge-sharing plan K5: where the outputs of a run that names its graph
land, and what happens when the person lost the graph while the run went on.
Needs a migrated test database (``UMRS_TEST_DB_URL``).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from botocore.exceptions import ClientError
from s3_ranged import FakeS3
from umrs.jobs import knowledge_adapters as ka
from umrs.jobs.models import JobType
from umrs.knowledge.graph_registry import GraphRegistryStore, default_graph_id
from umrs.knowledge.run_graph import RunGraphRefused
from umrs.knowledge.store import KnowledgeStore
from umrs.scopes.visibility import ReadScope

_URL = os.environ.get("UMRS_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not _URL, reason="needs UMRS_TEST_DB_URL")
_TEXT = b"# Yield\n\nThe yield of batch 7 was 0.82.\n"
_HASH = hashlib.sha256(_TEXT).hexdigest()
_BACKENDS = {
    JobType.KNOWLEDGE_INGEST: ka.KnowledgeIngestBackend,
    JobType.KNOWLEDGE_UNDERSTAND: ka.KnowledgeUnderstandBackend,
    JobType.KNOWLEDGE_EMBED: ka.KnowledgeEmbedBackend,
}


class _S3(FakeS3):
    exceptions = SimpleNamespace(ClientError=ClientError)

    def list_buckets(self) -> dict[str, Any]:
        return {"Buckets": []}


class _Site:
    """One project with a named graph, and the jobs its runs queue."""

    def __init__(self, pool: Any) -> None:
        self.db_pool = pool
        self.project = f"wg-{uuid.uuid4().hex[:8]}"
        self.registry = GraphRegistryStore(pool)
        self.graph = self.registry.create_graph(
            "results", project_id=self.project, kind="project"
        ).graph_id
        self.default = default_graph_id(self.project)
        self.sent: list[Any] = []
        self.s3 = _S3()
        self.s3.put_object("b", "runs/r1/report.md", _TEXT)

    def submit_job(self, submission: Any) -> str:
        self.sent.append(submission)
        return f"job-{len(self.sent)}"

    def sql(self, statement: str, *args: Any) -> list[Any]:
        with self.registry._conn() as conn, conn.cursor() as cur:
            cur.execute(statement, args)
            return cur.fetchall() if cur.description else []

    def new_run(self, graph_id: str | None, **spec: Any) -> Any:
        spec |= {"graph_id": graph_id} if graph_id else {}
        return SimpleNamespace(
            job_id=f"run-{uuid.uuid4().hex[:8]}",
            project_id=self.project,
            user_id="alice",
            priority=0,
            spec=spec,
        )

    def finish_run(self, graph_id: str | None, **spec: Any) -> Any:
        return self.succeed(self.new_run(graph_id, **spec))

    def succeed(self, run: Any) -> Any:
        """A successful run hands its one output to the ingest."""
        ka.enqueue_knowledge_ingest(run, SimpleNamespace(attempt_id="t"), "wf", "*")
        return run

    def run_job(self, submission: Any) -> str:
        job = SimpleNamespace(
            job_id=f"job-{uuid.uuid4().hex[:8]}",
            project_id=submission.project_id,
            user_id=submission.user_id,
            priority=0,
            spec=submission.spec,
        )
        backend = _BACKENDS[submission.job_type]()
        return asyncio.run(
            backend.submit_job(job, SimpleNamespace(attempt_id="t", metrics={}))
        )

    def upload(self, artifact_id: str) -> None:
        """The run's bytes, stored before it under another artifact id."""
        self.sql(
            "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
            "created_at, updated_at) VALUES (%s, %s, 'document', %s, now()::text, now()::text)",
            artifact_id,
            _HASH,
            self.project,
        )

    def produced(self) -> list[tuple[str, str]]:
        """The artifact each produced_by edge of the named graph comes from,
        and the run it names; both ends have to be in that graph."""
        return self.sql(
            "SELECT a.content->>'artifact_id', r.content->>'job_id' FROM knowledge_edges e "
            "JOIN knowledge_nodes a ON a.node_id = e.source_id AND a.graph_id = e.graph_id "
            "JOIN knowledge_nodes r ON r.node_id = e.target_id AND r.graph_id = e.graph_id "
            "WHERE e.relation_type = 'produced_by' AND e.graph_id = %s",
            self.graph,
        )

    def artifact_ids(self) -> list[str]:
        where = "WHERE project_id = %s"
        rows = self.sql(f"SELECT artifact_id FROM knowledge_artifacts {where}", self.project)
        return [row[0] for row in rows]

    def drain(self) -> None:
        """Run the queued ingest and understand jobs, and those they queue."""
        while self.sent:
            submission = self.sent.pop(0)
            if submission.job_type != JobType.KNOWLEDGE_EMBED:
                self.run_job(submission)

    def graphs_of(self, table: str) -> set[str]:
        rows = self.sql(f"SELECT graph_id FROM {table} WHERE project_id = %s", self.project)
        return {row[0] or self.default for row in rows}

    def written(self) -> set[str]:
        """Every graph that holds a row of the project."""
        tables = ("knowledge_nodes", "knowledge_edges", "knowledge_artifact_contributions")
        return set().union(*(self.graphs_of(table) for table in tables))


@pytest.fixture
def site(monkeypatch):
    from psycopg2.pool import ThreadedConnectionPool

    pool = ThreadedConnectionPool(1, 4, _URL)
    made = _Site(pool)
    output = {
        "artifact_id": f"wfart-{made.project}",
        "content_hash": _HASH,
        "kind": "s3_uri",
        "source_ref": "s3://b/runs/r1/report.md",
    }
    monkeypatch.delenv("UMRS_PROJECT_MEMBERSHIP", raising=False)
    monkeypatch.setenv("UMRS_KNOWLEDGE_EXTRACT_AUTO_MODE", "off")
    monkeypatch.setenv("UMRS_DATA_S3_BUCKET", "b")
    monkeypatch.setattr("umrs.shared.hpc_user_work_access.user_is_admin", lambda _user: False)
    monkeypatch.setattr("umrs.jobs.service.get_job_service", lambda: made)
    monkeypatch.setattr(ka.boto3, "client", lambda *_a, **_k: made.s3)
    monkeypatch.setattr(ka, "_build_s3_client", lambda _spec: (made.s3, "b"))
    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: _URL)
    monkeypatch.setattr(ka, "_collect_artifact_ids", lambda _job: [dict(output)])
    monkeypatch.setattr(ka, "_fire_coroutine", lambda coro, _label: asyncio.run(coro))
    monkeypatch.setattr(ka, "_derive_a2l_link", lambda *_a, **_k: None)
    monkeypatch.setattr(ka, "_bridge_a2l_ref", lambda *_a, **_k: None)
    yield made
    for table in ("knowledge_edges", "knowledge_nodes", "knowledge_artifacts", "knowledge_graphs"):
        made.sql(f"DELETE FROM {table} WHERE project_id = %s", made.project)
    pool.closeall()


def test_the_outputs_land_in_the_named_graph_only(site):
    site.finish_run(site.graph)
    assert [job.job_type for job in site.sent] == [JobType.KNOWLEDGE_INGEST]
    site.drain()
    assert site.written() == {site.graph}
    files = site.sql(
        "SELECT count(*) FROM knowledge_nodes WHERE graph_id = %s AND node_type = 'file'", site.graph
    )
    assert files[0][0] == 1


def test_an_agents_run_only_proposes_in_the_graph_it_names(site):
    site.finish_run(site.graph, origin_actor="agent")
    site.drain()
    rows = site.sql(
        "SELECT DISTINCT graph_id, status FROM knowledge_nodes WHERE project_id = %s", site.project
    )
    assert rows == [(site.graph, "proposed")]


def test_a_run_without_a_graph_writes_the_default_graph(site):
    site.finish_run(None)
    assert all("run_graph" not in job.spec for job in site.sent)
    site.drain()
    assert site.written() == {site.default}


def test_bytes_the_project_already_holds_still_reach_the_named_graph(site):
    """They were left out as known, and the default graph's row of the same
    artifact was the one a second graph's run would have rewritten."""
    first = site.finish_run(None)
    site.drain()
    site.finish_run(site.graph)
    site.drain()
    assert site.written() == {site.default, site.graph}
    where = "WHERE project_id = %s AND label LIKE 'artifact:%%'"
    nodes = site.sql(
        f"SELECT graph_id, content->>'produced_by_job_id' FROM knowledge_nodes {where}",
        site.project,
    )
    assert ("", first.job_id) in nodes and len(nodes) == 2
    artifacts = site.sql(
        "SELECT count(*) FROM knowledge_artifacts WHERE project_id = %s", site.project
    )
    assert artifacts[0][0] == 1


def _assert_the_run_is_on_record(site: _Site, run: Any) -> None:
    """The edge, the contribution and the artifact row all name the run."""
    (aid,) = site.artifact_ids()
    assert site.produced() == [(aid, run.job_id)]
    rows = site.sql(
        "SELECT c.origin_actor, c.title, a.metadata->>'produced_by_job_id', "
        "a.metadata->>'workflow' FROM knowledge_artifact_contributions c "
        "JOIN knowledge_artifacts a USING (artifact_id) WHERE c.graph_id = %s",
        site.graph,
    )
    assert rows == [("workflow", "wf/*", run.job_id, "wf")]


def test_a_registry_unreadable_when_the_run_ends_loses_no_provenance(site, monkeypatch):
    def broken(*_a: Any) -> Any:
        raise RuntimeError("no connection")

    with monkeypatch.context() as down:
        down.setattr(GraphRegistryStore, "graph_candidates", broken)
        run = site.finish_run(site.graph)
    site.drain()
    _assert_the_run_is_on_record(site, run)


def test_a_retried_ingest_records_the_run_once(site):
    run = site.finish_run(site.graph)
    site.run_job(site.sent[0])
    site.drain()
    _assert_the_run_is_on_record(site, run)


def test_a_run_that_failed_before_has_no_edge_into_the_default_graph(site):
    run = site.new_run(site.graph)
    ka.enqueue_ingest_failure(run, attempt_no=1, exit_reason="boom")
    site.succeed(run)
    site.drain()
    _assert_the_run_is_on_record(site, run)


@pytest.mark.parametrize("named", [True, False])
def test_a_refused_ingest_is_not_recorded_in_the_default_graph(site, named):
    site.finish_run(site.graph if named else None)
    ingest = site.sent[0]
    site.sql("DELETE FROM knowledge_edges WHERE project_id = %s", site.project)
    site.sql("DELETE FROM knowledge_nodes WHERE project_id = %s", site.project)
    failed = SimpleNamespace(
        job_id="ingest-1", project_id=site.project, user_id="alice", spec=ingest.spec
    )
    ka.enqueue_ingest_failure(failed, attempt_no=3, exit_reason=f"graph {site.graph!r} is archived")
    assert site.graphs_of("knowledge_nodes") == (set() if named else {site.default})


def _lose(site: _Site, how: str) -> None:
    change = {"moved": "project_id = 'elsewhere'", "archived": "status = 'archived'"}[how]
    site.sql(f"UPDATE knowledge_graphs SET {change} WHERE graph_id = %s", site.graph)


@pytest.mark.parametrize(
    ("how", "code"),
    [("moved", "workflows.unknown_graph"), ("archived", "workflows.graph_not_active")],
)
def test_a_graph_lost_during_the_run_gets_nothing_and_the_ingest_job_says_so(site, how, code):
    _lose(site, how)
    run = site.finish_run(site.graph)
    (ingest,) = site.sent
    assert ingest.spec["parent_job_id"] == run.job_id  # on the run's receipt
    with pytest.raises(RunGraphRefused, match=f"{code}.*The run keeps its outputs"):
        site.run_job(ingest)
    assert site.written() == set()
    site.sql(
        "UPDATE knowledge_graphs SET project_id = %s, status = 'active' WHERE graph_id = %s",
        site.project,
        site.graph,
    )
    site.run_job(site.sent.pop(0))  # a retry once the person may write again
    site.drain()
    assert site.written() == {site.graph}
    _assert_the_run_is_on_record(site, run)
    site.sql("DELETE FROM knowledge_graphs WHERE graph_id = %s", site.graph)


@pytest.mark.parametrize("stage", [JobType.KNOWLEDGE_UNDERSTAND, JobType.KNOWLEDGE_EMBED])
def test_each_later_job_checks_again(site, stage):
    site.finish_run(site.graph)
    while site.sent[0].job_type != stage:
        site.run_job(site.sent.pop(0))
    before = site.sql("SELECT count(*) FROM knowledge_nodes WHERE graph_id = %s", site.graph)
    _lose(site, "archived")
    with pytest.raises(RunGraphRefused, match="graph_not_active"):
        site.run_job(site.sent[0])
    after = site.sql("SELECT count(*) FROM knowledge_nodes WHERE graph_id = %s", site.graph)
    assert after == before


@pytest.mark.parametrize("held", [True, False])
def test_deleting_the_artifact_leaves_only_the_runs_own_node(site, held):
    from umrs.knowledge.artifact_delete import delete_artifact_sync

    if held:
        site.upload(f"art-up-{site.project}")
    run = site.finish_run(site.graph)
    site.drain()
    (aid,) = site.artifact_ids()
    assert site.produced() == [(aid, run.job_id)]
    delete_artifact_sync(site.db_pool, aid, site.project, lambda: None)
    left = site.sql("SELECT label FROM knowledge_nodes WHERE project_id = %s", site.project)
    assert left == [(f"job:{run.job_id}",)]
    assert site.graphs_of("knowledge_edges") == set()


# ── runs of two work levels in one graph (ADR-108 D-4, S-W3b) ────────────────

_LOOP_A, _LOOP_B = ("s-1/loop-a", "s-1/loop-b")


def _runs_seen(site: _Site, path: str | None) -> set[str]:
    """The runs whose produced_by edge a caller under *path* sees."""

    async def go() -> list[Any]:
        async with ka._open_pool() as pool:
            reads = ReadScope(site.project, path)
            return await KnowledgeStore(pool, reads=reads).list_edges(site.project)

    edges = asyncio.run(go())
    return {e.edge_id.rsplit("-produced_by-", 1)[1] for e in edges if e.relation_type == "produced_by"}


@pytest.mark.parametrize("graph", ["graph", "default"])
@pytest.mark.parametrize("second", [{"scope_path": _LOOP_B}, {"origin_actor": "agent"}])
def test_a_second_run_with_the_same_output_sees_its_own_record(site, graph, second):
    """The artifact's node was the first loop's hidden proposal, and an edge
    needs both of its ends."""
    site.registry.ensure_default_graph(site.project)
    first = site.finish_run(getattr(site, graph), scope_path=_LOOP_A)
    site.drain()
    other = site.finish_run(getattr(site, graph), **second)
    site.drain()
    assert other.job_id in _runs_seen(site, second.get("scope_path"))
    assert first.job_id in _runs_seen(site, _LOOP_A)
    assert first.job_id not in _runs_seen(site, second.get("scope_path"))


@pytest.mark.parametrize("first", [{}, {"origin_actor": "agent"}, {"scope_path": _LOOP_A}])
def test_a_loop_whose_jobs_run_first_does_not_keep_the_document(site, first):
    """The first caller's understand job finds the document written and tagged
    by the loop that ingested the same bytes after it."""
    site.finish_run(site.graph, **first)
    site.run_job(site.sent.pop(0))
    waiting = site.sent.pop(0)
    site.finish_run(site.graph, scope_path=_LOOP_B)
    site.drain()
    site.run_job(waiting)
    rows = "SELECT DISTINCT scope_path FROM knowledge_nodes WHERE graph_id = %s AND node_type = 'file'"
    assert site.sql(rows, site.graph) == [("s-1" if "scope_path" in first else None,)]


def test_two_loops_that_record_the_same_output_at_once_both_see_theirs(site, monkeypatch):
    record, runs = ka._record_producer, []

    async def overtaken(job: Any, descs: list[Any]) -> None:
        if not runs:
            runs.append(site.new_run(site.graph, scope_path=_LOOP_B))
            site.succeed(runs[0])
            await asyncio.to_thread(site.run_job, site.sent.pop())
        await record(job, descs)

    monkeypatch.setattr(ka, "_record_producer", overtaken)
    first = site.finish_run(site.graph, scope_path=_LOOP_A)
    site.run_job(site.sent.pop(0))
    assert _runs_seen(site, _LOOP_A) == {first.job_id}
    assert _runs_seen(site, _LOOP_B) == {runs[0].job_id}


def test_a_loops_copy_of_an_established_document_in_another_graph_is_its_own(site):
    """The document's artifact is established: it lends the copy no scope."""
    site.finish_run(None, scope_path=_LOOP_A)
    site.drain()
    (aid,) = site.artifact_ids()

    async def establish() -> bool:
        async with ka._open_pool() as pool:
            store = KnowledgeStore(pool)
            return await store.establish_node(f"node-file-{aid}", established_by="alice")

    assert asyncio.run(establish())
    site.finish_run(site.graph, scope_path=_LOOP_B)
    site.drain()
    tier = "SELECT tier FROM knowledge_artifacts WHERE project_id = %s"
    assert site.sql(tier, site.project) == [("established",)]
    rows = "SELECT DISTINCT status, scope_path FROM knowledge_nodes WHERE graph_id = %s"
    assert site.sql(rows, site.graph) == [("proposed", _LOOP_B)]
