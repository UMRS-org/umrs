"""Scheduler service tests — periodic tick wiring (Wave 1).

Covers: disabled env prevents startup, double-start safety, tick execution +
isolation (failing executor never kills the loop), clean stop, and the shared
default-store seam that the API surfaces and tests rely on.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from umrs.connectors import ConnectorType, Document, DocumentStatus
from umrs.connectors.sync_state import InMemorySyncStateStore
from umrs.knowledge.graph_registry import default_graph_id
from umrs.knowledge.session_turns import tier_stamp
from umrs.scheduler import ScheduleSpec
from umrs.scheduler.connector_executor import TickSummary
from umrs.scheduler.service import (
    SchedulerService,
    _inline_text_source,
    _reset_for_tests,
    build_executor,
    get_default_schedule_store,
    get_scheduler_service,
    scheduler_enabled,
    start_scheduler,
    stop_scheduler,
    tick_interval_seconds,
)
from umrs.server.durable_job_runtime import DurableJobRuntime


@pytest.fixture(autouse=True)
def _clean_singletons():
    _reset_for_tests()
    yield
    _reset_for_tests()


class _FakeExecutor:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def tick(self, **_kw: object) -> TickSummary:
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return TickSummary(due=0)


class TestEnvGuards:
    def test_enabled_by_default(self, monkeypatch):
        monkeypatch.delenv("UMRS_SCHEDULER_ENABLED", raising=False)
        assert scheduler_enabled()

    def test_disabled_by_env(self, monkeypatch):
        monkeypatch.setenv("UMRS_SCHEDULER_ENABLED", "false")
        assert not scheduler_enabled()

    def test_interval_default(self, monkeypatch):
        monkeypatch.delenv("UMRS_SCHEDULER_TICK_SECONDS", raising=False)
        assert tick_interval_seconds() == 60

    def test_interval_custom_and_invalid(self, monkeypatch):
        monkeypatch.setenv("UMRS_SCHEDULER_TICK_SECONDS", "5")
        assert tick_interval_seconds() == 5.0
        monkeypatch.setenv("UMRS_SCHEDULER_TICK_SECONDS", "junk")
        assert tick_interval_seconds() == 60


class TestServiceLifecycle:
    def test_disabled_never_starts_thread(self, monkeypatch):
        monkeypatch.setenv("UMRS_SCHEDULER_ENABLED", "false")
        svc = SchedulerService(executor=_FakeExecutor())
        assert svc.start() is False
        assert svc._thread is None

    def test_start_tick_and_stop(self, monkeypatch):
        monkeypatch.delenv("UMRS_SCHEDULER_ENABLED", raising=False)
        fake = _FakeExecutor()
        svc = SchedulerService(executor=fake, interval=3600)
        assert svc.start() is True
        assert svc.start() is False  # double-start guard
        svc._tick_once()
        assert fake.calls >= 1
        assert svc.tick_count >= 1
        assert svc.last_summary is not None
        svc.stop()
        assert svc._thread is None

    def test_failing_executor_never_kills_service(self, monkeypatch):
        monkeypatch.delenv("UMRS_SCHEDULER_ENABLED", raising=False)
        svc = SchedulerService(executor=_FakeExecutor(fail=True), interval=3600)
        svc._tick_once()
        after_manual = svc.consecutive_errors
        assert after_manual == 1
        assert svc.start() is True  # still starts after an exception
        before = svc.consecutive_errors
        svc._tick_once()
        assert svc.consecutive_errors == before + 1
        svc.stop()

    def test_global_start_stop(self, monkeypatch):
        monkeypatch.setenv("UMRS_SCHEDULER_ENABLED", "false")
        assert start_scheduler() is False
        monkeypatch.setenv("UMRS_SCHEDULER_ENABLED", "true")
        svc = get_scheduler_service()
        svc._interval = 3600
        assert start_scheduler() is True
        stop_scheduler()


class TestAssembly:
    def test_default_store_is_shared_singleton(self):
        assert get_default_schedule_store() is get_default_schedule_store()

    def test_build_executor_uses_default_store(self):
        executor = build_executor()
        assert executor._store is get_default_schedule_store()


class _ConnectorBackend:
    def __init__(self, *, fail: bool = False, pool=None) -> None:
        self.fail = fail
        self.pool = pool
        self.submissions = []

    def submit_job(self, *, job_type, project_id, spec, user_id=""):
        self.submissions.append(
            (
                user_id,
                {
                    "job_type": job_type.value,
                    "project_id": project_id,
                    "spec": spec,
                },
            )
        )
        if self.fail:
            raise RuntimeError("ingest refused")
        return "job-1"

    @property
    def store_pool(self):
        return self.pool


class _ConnectorRuntime(DurableJobRuntime):
    def __init__(self, backend) -> None:
        super().__init__(db_pool=object(), service=backend)
        self._command_backend = backend


class _InlineStorage:
    def put_artifact(self, _project_id, content):
        return "hash-1", len(content), None

    def key(self, project_id, content_hash):
        return f"projects/{project_id}/knowledge/artifacts/{content_hash}"


class _ScheduledConnector:
    name = "scheduled-test"
    connector_type = ConnectorType.FILESYSTEM

    def __init__(self, documents) -> None:
        self.documents = documents

    def validate_config(self, _config):
        return []

    def fetch(self, _config, checkpoint=None):
        if checkpoint is not None:
            checkpoint.cursor = "cursor-1"
        return iter(self.documents)


class _ConnectorRegistry:
    def __init__(self, connector) -> None:
        self.connector = connector

    def __contains__(self, connector_type):
        return connector_type == ConnectorType.FILESYSTEM.value

    def get(self, _connector_type):
        return self.connector


def _due_connector_schedule(name: str, *, project_id: str = "project-a") -> ScheduleSpec:
    return ScheduleSpec(
        name=name,
        cron_expr="0 6 * * *",
        job_type="connector_sync",
        owner_id="owner-a",
        project_id=project_id,
        job_config={"type": "filesystem", "name": name},
    )


def _connector_document(source_id: str = "source-1") -> Document:
    return Document(
        doc_id="doc-1",
        source_id=source_id,
        source_type=ConnectorType.FILESYSTEM,
        title="Connector title",
        content="connector body",
        url="connector://source-1",
        status=DocumentStatus.FETCHED,
    )


def _assert_successful_ingest(summary, backend, sync_state):
    assert summary.syncs_ok == 1
    assert summary.syncs_error == 0
    _assert_ingest_payload(backend)
    assert sync_state.get("connector-with-documents").cursor == "cursor-1"


def _assert_ingest_payload(backend):
    assert len(backend.submissions) == 1
    owner_id, payload = backend.submissions[0]
    assert owner_id == "owner-a"
    assert payload["job_type"] == "knowledge_ingest"
    assert payload["project_id"] == "project-a"
    assert payload["spec"]["project_id"] == "project-a"
    assert payload["spec"]["graph_id"] == default_graph_id("project-a")
    assert payload["spec"]["origin_actor"] == "agent"
    proposed, _ = tier_stamp(payload["spec"], "job-1", "owner-a")
    assert proposed is True
    _assert_inline_source(payload["spec"]["sources"])


def _assert_inline_source(sources):
    assert len(sources) == 1
    source = sources[0]
    assert source["kind"] == "inline_text"
    assert source["content"] == "connector body"
    assert source["uri"] == "connector://source-1"
    assert source["metadata"]["connector_source_id"] == "source-1"
    assert source["metadata"]["connector_document_id"] == "doc-1"


def _assert_failed_ingest(summary, sync_state):
    assert summary.syncs_error == 1
    assert summary.results[0].report.docs_failed == 1
    assert "ingest refused" in summary.results[0].report.dead_letters[0]["error"]
    failed_state = sync_state.get("connector-with-failing-ingest")
    # A failed first ingest has no durable cursor to advance.
    assert failed_state.cursor is None
    assert failed_state.last_status == "ok"
    assert failed_state.dlq[0]["source_id"] == "source-2"


def test_build_executor_ingests_connector_documents_as_knowledge_jobs(monkeypatch):
    backend = _ConnectorBackend()
    runtime = _ConnectorRuntime(backend)
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: runtime)
    sync_state = InMemorySyncStateStore()
    monkeypatch.setattr("umrs.connectors.sync_state.build_default_store", lambda: sync_state)
    now = datetime(2026, 8, 1, 6, 0, tzinfo=timezone.utc)
    schedule = _due_connector_schedule("connector-with-documents")
    get_default_schedule_store().add(schedule)
    executor = build_executor()
    summary = executor.tick(
        registry=_ConnectorRegistry(_ScheduledConnector([_connector_document()])), now=now
    )

    _assert_successful_ingest(summary, backend, sync_state)

    get_default_schedule_store().remove(schedule.schedule_id)
    empty_schedule = _due_connector_schedule("connector-without-documents")
    get_default_schedule_store().add(empty_schedule)
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: None)
    empty_summary = executor.tick(registry=_ConnectorRegistry(_ScheduledConnector([])), now=now)
    assert empty_summary.syncs_ok == 1
    assert len(backend.submissions) == 1

    get_default_schedule_store().remove(empty_schedule.schedule_id)
    failing_backend = _ConnectorBackend(fail=True)
    failing_runtime = _ConnectorRuntime(failing_backend)
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: failing_runtime)
    failing_schedule = _due_connector_schedule("connector-with-failing-ingest")
    get_default_schedule_store().add(failing_schedule)
    failed_summary = executor.tick(
        registry=_ConnectorRegistry(_ScheduledConnector([_connector_document("source-2")])),
        now=now,
    )
    _assert_failed_ingest(failed_summary, sync_state)


def test_connector_inline_metadata_reaches_the_real_ingest_writer(monkeypatch):
    from umrs.jobs import knowledge_adapters as ka

    monkeypatch.setattr(ka, "_bridge_a2l_ref", lambda *_args: None)
    result = ka.KnowledgeIngestResult()
    descs = []
    ka._put_inline_text_sync(
        "job-1",
        "attempt-1",
        _InlineStorage(),
        "project-a",
        _inline_text_source(_connector_document()),
        "art-1",
        result,
        [],
        descs,
    )
    assert result.failed_items == []
    metadata = descs[0]["metadata"]
    assert metadata["source_name"] == "Connector title"
    assert metadata["connector_document_id"] == "doc-1"
    assert metadata["connector_source_id"] == "source-1"
    assert metadata["connector_source_type"] == "filesystem"


def test_connector_schedule_resolves_authorized_graph(monkeypatch):
    from umrs.knowledge.graph_registry import KnowledgeGraphMeta

    graph = KnowledgeGraphMeta(
        graph_id="graph-a", name="Graph A", owner_id="owner-a", project_id="project-a"
    )
    monkeypatch.setattr(
        "umrs.knowledge.graph_registry.GraphRegistryStore.graph_candidates",
        lambda _self, _ref: [graph],
    )
    backend = _ConnectorBackend(pool=object())
    runtime = _ConnectorRuntime(backend)
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: runtime)
    monkeypatch.setattr("umrs.connectors.sync_state.build_default_store", InMemorySyncStateStore)
    schedule = _due_connector_schedule("connector-with-graph")
    schedule.job_config["graph_id"] = "graph-a"
    get_default_schedule_store().add(schedule)
    summary = build_executor().tick(
        registry=_ConnectorRegistry(_ScheduledConnector([_connector_document()])),
        now=datetime(2026, 8, 1, 6, 0, tzinfo=timezone.utc),
    )
    assert summary.syncs_ok == 1
    assert backend.submissions[0][1]["spec"]["graph_id"] == "graph-a"


def test_connector_schedule_rejects_cross_project_writable_graph(monkeypatch):
    from umrs.knowledge.graph_registry import KnowledgeGraphMeta

    graph = KnowledgeGraphMeta(
        graph_id="graph-b",
        name="Other project graph",
        owner_id="owner-a",
        project_id="project-b",
        kind="user",
    )
    monkeypatch.setattr(
        "umrs.knowledge.graph_registry.GraphRegistryStore.graph_candidates",
        lambda _self, _ref: [graph],
    )
    backend = _ConnectorBackend(pool=object())
    runtime = _ConnectorRuntime(backend)
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: runtime)
    monkeypatch.setattr("umrs.connectors.sync_state.build_default_store", InMemorySyncStateStore)
    schedule = _due_connector_schedule("connector-with-cross-project-graph")
    schedule.job_config["graph_id"] = "graph-b"
    get_default_schedule_store().add(schedule)
    summary = build_executor().tick(
        registry=_ConnectorRegistry(_ScheduledConnector([_connector_document()])),
        now=datetime(2026, 8, 1, 6, 0, tzinfo=timezone.utc),
    )
    assert summary.syncs_error == 1
    assert "not authorized" in summary.results[0].report.dead_letters[0]["error"]
    assert backend.submissions == []


def test_connector_schedule_without_scope_fails_closed(monkeypatch):
    backend = _ConnectorBackend()
    runtime = _ConnectorRuntime(backend)
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: runtime)
    monkeypatch.setattr("umrs.connectors.sync_state.build_default_store", InMemorySyncStateStore)
    schedule = _due_connector_schedule("connector-without-project", project_id="")
    get_default_schedule_store().add(schedule)
    summary = build_executor().tick(
        registry=_ConnectorRegistry(_ScheduledConnector([_connector_document()])),
        now=datetime(2026, 8, 1, 6, 0, tzinfo=timezone.utc),
    )
    assert summary.syncs_error == 1
    assert (
        "missing its authorized project or owner"
        in summary.results[0].report.dead_letters[0]["error"]
    )
    assert backend.submissions == []
