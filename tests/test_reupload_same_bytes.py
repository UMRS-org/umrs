"""A second upload of the same bytes under the same key gets a ready row again.

The upload writes a pending row and queues an ingest. The ingest job's key is
a hash of project, user, bucket, key and ETag, so a repeat was refused as a
duplicate of the finished job and its row stayed pending for good.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from catalog_store_fake import FakeCatalogMetaStore
from test_c2_k2_reingest_fresh_pass import _db_url, _set_status, needs_pg
from test_data_catalog_ingest import _CatalogS3Client
from umrs.data_catalog import triggers
from umrs.data_catalog.schema import CatalogState
from umrs.jobs.data_ingestion import DataIngestionBackend
from umrs.jobs.store import DuplicateJobError, JobStore

PROJECT = "proj-a"
KEY = f"{PROJECT}/uploads/notes.txt"
ETAG = "abc"  # what _CatalogS3Client answers for every object


class _Jobs:
    """The job store's key rule: one job for each (project, key), for good."""

    def __init__(self) -> None:
        self.keys: dict[tuple[str, str], str] = {}
        self.queue: list[SimpleNamespace] = []

    def create_job(
        self, *, project_id: str, user_id: str, spec: dict, idempotency_key: str, **_kw: Any
    ) -> str:
        if (project_id, idempotency_key) in self.keys:
            raise DuplicateJobError(self.keys[project_id, idempotency_key])
        job_id = self.keys[project_id, idempotency_key] = f"job-{len(self.keys) + 1}"
        self.queue.append(
            SimpleNamespace(job_id=job_id, project_id=project_id, user_id=user_id, spec=spec)
        )
        return job_id

    def enqueue_job(self, job_id: str) -> None:
        assert self.queue[-1].job_id == job_id


class Site:
    """Uploads, the catalog and the ingest worker, over fakes of the stores."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, jobs: Any) -> None:
        import umrs.api.catalog_store as catalog_store
        import umrs.api.jobs as jobs_api
        import umrs.jobs.data_ingestion as worker
        import umrs.shared.catalog_store_access as access

        self.jobs = jobs
        self.catalog = FakeCatalogMetaStore()
        self.s3 = _CatalogS3Client({KEY: b"some notes"})
        self.triggered: list[dict] = []
        monkeypatch.setattr(jobs_api, "get_job_store", lambda: jobs)
        monkeypatch.setattr(catalog_store, "get_optional_catalog_meta_store", lambda: self.catalog)
        monkeypatch.setattr(access, "get_catalog_meta_store", lambda: self.catalog)
        monkeypatch.setattr(worker, "_ingest_s3_client", lambda *_a: self.s3)
        monkeypatch.setattr(
            triggers, "_dispatch_workflow_triggers", lambda **kw: self.triggered.append(kw)
        )

    def upload(self, owner: str = "alice", etag: str = ETAG, project: str = PROJECT) -> str | None:
        return triggers.trigger_post_upload_ingestion(
            None, "site-a", s3_key=KEY, object_etag=etag, project_id=project, owner=owner
        )

    def work(self) -> list[str]:
        """Run the queued jobs; what each did."""
        done = []
        while self.jobs.queue:
            done.append(self.run(self.jobs.queue.pop(0)))
        return done

    def run(self, job: Any) -> str:
        ref = asyncio.run(DataIngestionBackend().submit_job(job, None))
        return ref.rsplit("action=", 1)[1]

    def row(self) -> tuple[CatalogState, str]:
        meta = self.catalog.get(PROJECT, KEY)
        return meta.state, meta.owner


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Site:
    return Site(monkeypatch, _Jobs())


def test_the_same_bytes_again_end_ready_and_trigger_once(site: Site) -> None:
    site.upload()
    site.work()
    assert site.upload() == "job-2"
    assert site.row()[0] == CatalogState.PENDING
    assert site.work() == ["ingested"]
    assert site.row()[0] == CatalogState.READY
    assert len(site.triggered) == 1


def test_a_row_already_stuck_heals_at_the_next_upload(site: Site) -> None:
    site.upload()
    site.work()
    site.catalog.rows[PROJECT, KEY].state = CatalogState.PENDING
    site.upload()
    site.work()
    assert site.row()[0] == CatalogState.READY


def test_a_job_that_had_written_its_row_but_not_ended(site: Site) -> None:
    """The first job is not marked completed yet when the stub replaces its row."""
    site.upload()
    site.run(site.jobs.queue[0])
    site.jobs.queue.clear()
    site.upload()
    site.work()
    assert site.row()[0] == CatalogState.READY


def test_two_uploads_before_the_first_ingest(site: Site) -> None:
    site.upload()
    site.upload()
    assert site.work() == ["ingested", "skipped"]
    assert (site.row()[0], len(site.triggered)) == (CatalogState.READY, 1)


def test_the_same_bytes_after_a_delete(site: Site) -> None:
    site.upload()
    site.work()
    site.catalog.delete(PROJECT, KEY)
    site.upload()
    site.work()
    assert site.row()[0] == CatalogState.READY


def test_first_bytes_restored_after_another_version(site: Site) -> None:
    for etag in (ETAG, "other", ETAG):
        site.upload(etag=etag)
        site.work()
    assert site.row()[0] == CatalogState.READY


def test_two_users_in_turn(site: Site) -> None:
    for owner in ("alice", "bob", "alice"):
        site.upload(owner=owner)
        site.work()
    assert site.row() == (CatalogState.READY, "alice")


def test_a_failed_first_ingest_is_tried_again(site: Site) -> None:
    content = site.s3.objects.pop(KEY)
    site.upload()
    with pytest.raises(RuntimeError):
        site.work()
    site.s3.objects[KEY] = content
    site.upload()
    site.work()
    assert site.row()[0] == CatalogState.READY


def test_a_repeat_never_breaks_the_upload(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(**_kw: Any) -> str:
        raise DuplicateJobError("job-1")

    monkeypatch.setattr(site.jobs, "create_job", refuse)
    assert site.upload() is None
    assert site.triggered == []


@needs_pg
@pytest.mark.parametrize("status", ["queued", "running", "completed", "failed", "cancelled"])
def test_the_real_job_store_queues_the_repeat(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    from psycopg2.pool import SimpleConnectionPool

    pool = SimpleConnectionPool(1, 2, _db_url())
    project = f"reup-{uuid.uuid4().hex[:8]}"
    site = Site(monkeypatch, JobStore(pool))
    try:
        first = site.upload(project=project)
        _set_status(pool, first, status)
        second = site.upload(project=project)
        assert second not in (None, first)
        job = site.jobs.get_job(second)
        assert (job.status.value, job.spec) == ("queued", site.jobs.get_job(first).spec)
        assert len(site.triggered) == 1
    finally:
        conn = pool.getconn()
        with conn.cursor() as cur:
            cur.execute("DELETE FROM jobs WHERE project_id = %s", (project,))
        conn.commit()
        pool.putconn(conn)
        pool.closeall()
