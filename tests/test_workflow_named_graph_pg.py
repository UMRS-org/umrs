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

    def finish_run(self, graph_id: str | None, **spec: Any) -> Any:
        """A successful run hands its one output to the ingest."""
        spec |= {"graph_id": graph_id} if graph_id else {}
        run = SimpleNamespace(
            job_id=f"run-{uuid.uuid4().hex[:8]}",
            project_id=self.project,
            user_id="alice",
            priority=0,
            spec=spec,
        )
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
    site.drain()  # a retry of the failed job once the person may write again
    assert site.written() == {site.graph}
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


def test_deleting_the_artifact_takes_its_node_in_the_named_graph(site):
    from umrs.knowledge import artifact_delete

    site.finish_run(site.graph)
    aid = f"wfart-{site.project}"
    rows = site.sql(
        artifact_delete.NODES_SQL.replace("$1", f"'{aid}'")
        .replace("$2", f"'{site.project}'")
        .replace("%", "%%")
    )
    assert any(row[0].endswith(aid) and row[0] != aid for row in rows)
