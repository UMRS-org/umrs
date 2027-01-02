"""Terminal workflow artifacts persist linked vision knowledge and regions."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from catalog_store_fake import FakeCatalogMetaStore
from umrs.data_catalog.query import list_catalog_regions
from umrs.data_catalog.schema import CatalogObjectMeta
from umrs.jobs import knowledge_adapters as ka
from umrs.jobs import workflow_run as wr
from umrs.jobs.models import Job, JobAttempt, JobType
from umrs.jobs.monitor import AttemptCheckResult
from umrs.server.workflow_execution_registry import ExecutionRecord

_PROJECT = "project-a"
_IMAGE_KEY = f"{_PROJECT}/images/cells.png"
_IMAGE_SHA256 = "a" * 64
_OUTPUT_KEY = "run-1/vision/perception.json"
_BLOB_KEY = f"wf-runner-output/{_OUTPUT_KEY}"


class _FakeS3:
    def __init__(self) -> None:
        self.puts: list[dict[str, Any]] = []

    def put_object(self, **kwargs: Any) -> None:
        self.puts.append(kwargs)


class _FakeArtifactStore:
    def create(self, _artifact: Any) -> Any:
        return SimpleNamespace(id="registry-1")


class _FakeKnowledgeStore:
    def __init__(self) -> None:
        self.nodes: dict[str, Any] = {}

    async def upsert_node(self, node: Any, *, writer: str) -> bool:
        assert writer == "workflow_run.vision"
        self.nodes[node.node_id] = deepcopy(node)
        return True


class _WorkflowCatalogStore(FakeCatalogMetaStore):
    def anchor_node(self, project_id: str, s3_key: str, node_id: str) -> None:
        self.rows[(project_id, s3_key)].node_id = node_id

    def upsert_region(self, region: Any, project_id: str) -> None:
        rows = self.regions.setdefault((project_id, region.derived_from_key), [])
        for index, existing in enumerate(rows):
            if existing.region_id == region.region_id:
                rows[index] = deepcopy(region)
                return
        rows.append(deepcopy(region))


def _perception() -> dict[str, Any]:
    return {
        "objects": [{"label": "cell", "score": 0.9, "bbox": [10, 20, 110, 220]}],
        "image": {"sha256": _IMAGE_SHA256, "source": _IMAGE_KEY},
        "model": {"name": "sam3", "version": "1.2"},
        "meta": {"prompt": "find cells"},
    }


def _record(perception: Any = None) -> ExecutionRecord:
    results: dict[str, Any] = {"blobs": {_BLOB_KEY: json.dumps(perception or {}).encode("utf-8")}}
    if perception is not None:
        # This is the shape workflow_runner._serialise_step_extra writes.
        results["steps"] = {
            "vision": {
                "output_keys": [_OUTPUT_KEY],
                "extra": {"perception": perception},
            }
        }
    return ExecutionRecord(
        execution_id="execution-1",
        workflow_name="vision-workflow",
        user_id="user-a",
        status="succeeded",
        results=results,
    )


def _job() -> Any:
    return SimpleNamespace(
        job_id="job-1",
        project_id=_PROJECT,
        user_id="user-a",
        spec={"workflow_name": "vision-workflow"},
    )


def _attempt() -> Any:
    return SimpleNamespace(
        attempt_id="attempt-1",
        attempt_no=1,
        output_prefix="jobs/job-1/attempt_1",
    )


def _stores(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_FakeKnowledgeStore, _WorkflowCatalogStore]:
    knowledge = _FakeKnowledgeStore()
    catalog = _WorkflowCatalogStore()
    catalog.upsert(
        CatalogObjectMeta.pending(
            s3_key=_IMAGE_KEY,
            object_etag="etag-1",
            owner="user-a",
            acl_scope=_PROJECT,
        ),
        _PROJECT,
    )

    @asynccontextmanager
    async def _pool() -> Any:
        yield object()

    monkeypatch.setattr(ka, "_open_pool", _pool)
    monkeypatch.setattr("umrs.knowledge.store.KnowledgeStore", lambda _pool: knowledge)
    monkeypatch.setattr(
        "umrs.shared.catalog_store_access.get_optional_catalog_meta_store",
        lambda: catalog,
    )
    return knowledge, catalog


def _persist(record: ExecutionRecord) -> tuple[list[dict[str, Any]], _FakeS3]:
    s3 = _FakeS3()
    artifacts = wr._persist_run_artifacts(
        record=record,
        job=_job(),
        attempt=_attempt(),
        s3_client=s3,
        artifact_store=_FakeArtifactStore(),
    )
    return artifacts, s3


def _nodes(knowledge: _FakeKnowledgeStore, node_class: str) -> list[Any]:
    return [node for node in knowledge.nodes.values() if node.node_class == node_class]


def _assert_linked_rows(knowledge: _FakeKnowledgeStore, catalog: _WorkflowCatalogStore) -> None:
    asset = _nodes(knowledge, "r4:Asset")[0]
    segmentation = _nodes(knowledge, "r4:Segmentation")[0]
    assert catalog.rows[(_PROJECT, _IMAGE_KEY)].node_id == asset.node_id
    regions = list_catalog_regions(catalog, project_id=_PROJECT, s3_key=_IMAGE_KEY)
    assert len(regions) == 1
    assert regions[0].region_kind == "bbox"
    assert regions[0].bbox == [10.0, 20.0, 110.0, 220.0]
    assert regions[0].node_id == segmentation.node_id
    assert regions[0].derived_from_key == _IMAGE_KEY
    assert regions[0].content_sha256 == _IMAGE_SHA256


def test_workflow_vision_output_creates_linked_asset_and_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, catalog = _stores(monkeypatch)
    record = _record(_perception())

    artifacts, s3 = _persist(record)

    assert len(artifacts) == 1
    assert len(s3.puts) == 1
    _assert_linked_rows(knowledge, catalog)
    assert record.results["steps"]["vision"]["extra"]["perception"] == _perception()


def test_workflow_vision_retry_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, catalog = _stores(monkeypatch)
    record = _record(_perception())
    _persist(record)
    node_ids = set(knowledge.nodes)
    region_ids = {
        region.region_id
        for region in list_catalog_regions(catalog, project_id=_PROJECT, s3_key=_IMAGE_KEY)
    }

    _persist(record)

    assert set(knowledge.nodes) == node_ids
    assert {
        region.region_id
        for region in list_catalog_regions(catalog, project_id=_PROJECT, s3_key=_IMAGE_KEY)
    } == region_ids
    assert len(catalog.regions[(_PROJECT, _IMAGE_KEY)]) == 1


def test_workflow_without_perception_keeps_legacy_artifact_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UMRS_DATA_S3_BUCKET", "umrs-data")
    knowledge, catalog = _stores(monkeypatch)
    payload = json.dumps({}).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()

    artifacts, _ = _persist(_record())

    assert artifacts == [
        {
            "artifact_id": f"wfart-{digest[:16]}",
            "registry_id": "registry-1",
            "content_hash": digest,
            "kind": "s3_uri",
            "source_ref": f"s3://umrs-data/jobs/job-1/attempt_1/{_OUTPUT_KEY}",
            "name": _OUTPUT_KEY,
            "size_bytes": len(payload),
        }
    ]
    assert knowledge.nodes == {}
    assert catalog.rows[(_PROJECT, _IMAGE_KEY)].node_id is None
    assert catalog.list_regions(_PROJECT, _IMAGE_KEY) == []


def test_vision_requires_its_own_persisted_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, catalog = _stores(monkeypatch)
    record = _record(_perception())
    record.results["steps"]["vision"]["output_keys"] = ["run-1/other.json"]

    artifacts, _ = _persist(record)

    assert len(artifacts) == 1
    assert knowledge.nodes == {}
    assert catalog.list_regions(_PROJECT, _IMAGE_KEY) == []


def test_malformed_perception_does_not_change_artifact_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, catalog = _stores(monkeypatch)
    perception = _perception()
    perception["objects"] = {"not": "a list"}

    artifacts, _ = _persist(_record(perception))

    assert len(artifacts) == 1
    assert knowledge.nodes == {}
    assert catalog.rows[(_PROJECT, _IMAGE_KEY)].node_id is None
    assert catalog.list_regions(_PROJECT, _IMAGE_KEY) == []


def test_failed_projection_does_not_change_artifact_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    knowledge, catalog = _stores(monkeypatch)

    def _fail(**_kwargs: Any) -> Any:
        raise RuntimeError("projection failed")

    monkeypatch.setattr("umrs.jobs.workflow_vision.project_vision_result", _fail)
    artifacts, _ = _persist(_record(_perception()))

    assert len(artifacts) == 1
    assert knowledge.nodes == {}
    assert catalog.rows[(_PROJECT, _IMAGE_KEY)].node_id is None
    assert catalog.list_regions(_PROJECT, _IMAGE_KEY) == []


def test_unavailable_stores_do_not_change_artifact_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "umrs.shared.catalog_store_access.get_optional_catalog_meta_store", lambda: None
    )

    artifacts, _ = _persist(_record(_perception()))

    assert len(artifacts) == 1


def test_failed_store_write_does_not_change_artifact_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _knowledge, catalog = _stores(monkeypatch)

    def _fail(*_args: Any) -> None:
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(catalog, "anchor_node", _fail)
    artifacts, _ = _persist(_record(_perception()))

    assert len(artifacts) == 1
    assert catalog.rows[(_PROJECT, _IMAGE_KEY)].node_id is None


def test_terminal_job_result_is_unchanged_when_vision_persistence_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stores(monkeypatch)
    record = _record(_perception())
    record.results["blobs"] = {}
    monkeypatch.setattr(
        wr,
        "_persist_workflow_vision_outputs",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("store failed")),
    )

    class _Registry:
        def get(self, _execution_id: str) -> Any:
            return record

    monkeypatch.setattr(
        "umrs.shared.workflow_execution_access.get_execution_registry",
        lambda: _Registry(),
    )
    job = Job(
        job_id="job-1",
        project_id=_PROJECT,
        user_id="user-a",
        job_type=JobType.WORKFLOW_RUN,
        spec={"execution_id": "execution-1"},
        idempotency_key="workflow-vision-test",
    )
    attempt = JobAttempt(
        attempt_id="attempt-1", job_id=job.job_id, attempt_no=1, backend="workflow-run"
    )

    result = asyncio.run(wr.WorkflowRunStatusChecker().check_status(attempt, job))

    assert isinstance(result, AttemptCheckResult)
    assert result.status == "succeeded"
    assert result.exit_reason == "success"
    assert "artifacts" not in result.metrics
