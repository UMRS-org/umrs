"""Wave S-5 on PostgreSQL: the queued graph, the sealed read under the
worker's role (migration 0172), and one import from job row to provenance."""

from __future__ import annotations

import asyncio
import io
import json
import os
import types
import uuid
from contextlib import closing
from dataclasses import replace
from urllib.parse import urlsplit, urlunsplit

import psycopg2
import pytest
import source_import_site
from source_import_site import DATA, KEY, SHA, bound_source
from test_intake_complete_verify import FINAL_ETAG
from umrs.admin import account_cascade as cascade
from umrs.api import _intake_janitor as janitor
from umrs.data_catalog import provenance
from umrs.data_catalog.intake_uploads import PgIntakeUploadStore
from umrs.jobs import source_import as lane
from umrs.jobs.models import JobStatus, JobType
from umrs.jobs.monitor import AttemptMonitor
from umrs.jobs.store import InvalidTransitionError, JobStore
from umrs.migrations import apply_migrations
from umrs.shared.pg import BlockingThreadedConnectionPool
from umrs.transfer.importer import ImportFailed, import_file
from umrs.transfer.store import TransferSourceStore

site = source_import_site.site
pytestmark = pytest.mark.skipif(
    os.environ.get("UMRS_TEST_DB_URL") is None, reason="UMRS_TEST_DB_URL is not set"
)


def _admin(url: str, statement: str) -> None:
    with closing(psycopg2.connect(url)) as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(statement)


@pytest.fixture(scope="module")
def database_url():
    """A migrated scratch database on the test server."""
    server = os.environ["UMRS_TEST_DB_URL"]
    name = f"source_import_{uuid.uuid4().hex[:10]}"
    _admin(server, f"CREATE DATABASE {name}")
    url = urlunsplit(urlsplit(server)._replace(path=f"/{name}"))
    with closing(psycopg2.connect(url)) as conn:
        apply_migrations(conn)
    yield url
    _admin(server, f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def pg(site, database_url):
    """The worker of ``source_import_site`` with every row in PostgreSQL."""
    pool = BlockingThreadedConnectionPool(1, 8, dsn=database_url)
    _admin(
        database_url,
        "TRUNCATE data_sources, jobs, intake_upload_manifests, object_provenance CASCADE",
    )
    worker = site.worker
    worker.pool, worker.jobs = pool, JobStore(pool)
    worker.sources, worker.uploads = TransferSourceStore(pool), PgIntakeUploadStore(pool)
    record, sealed = bound_source(site.public)
    worker.sources.insert(record, sealed)
    provenance.set_provenance_pool(pool)
    site.queue = worker.jobs
    site.database_url = database_url
    yield site
    pool.closeall()


def _queued(site) -> tuple[str, str]:
    """An import as the route queues it, its one child dispatched."""
    jobs = site.worker.jobs
    parent = jobs.create_fan_out_graph(
        project_id="proj-a",
        user_id="alice",
        parent_job_type=JobType.SOURCE_IMPORT,
        parent_spec={"source_id": "src-1", "files": 1},
        children=[{"job_type": "source_import", "spec": dict(site.job.spec)}],
    )
    child = jobs.get_job(*jobs.get_job(parent).fan_out_child_job_ids)
    assert (child.job_type, child.status) == (JobType.SOURCE_IMPORT, JobStatus.QUEUED)
    return child.job_id, jobs.create_attempt(child.job_id, "source_import")


def test_a_queued_import_ends_as_a_verifying_object(pg):
    found = import_file(pg.worker, *_queued(pg))
    assert (found["state"], found["sha256"], found["size"]) == ("verifying", SHA, len(DATA))
    manifest = pg.worker.uploads.get(found["manifest_id"])
    assert (manifest.status, manifest.sha256_declared) == ("verifying", SHA)
    assert manifest.is_server_lane
    ref = ("alice-data", KEY)
    row = provenance.lookup_many_best_effort(pg.worker.pool, [(*ref, "")])[ref]
    assert row.source_ref["lane"] == "server"
    verify = pg.worker.jobs.list_jobs(project_id="proj-a", job_type=JobType.OBJECT_VERIFY)
    assert len(verify) == 1


def _verify(site, upload_id: str, *, sha256: str = SHA) -> provenance.VerifyOutcome:
    """``OBJECT_VERIFY`` of one upload over the bytes that are stored now."""
    client = types.SimpleNamespace(
        head_object=site.s3.head_object,
        get_object=lambda **_kw: {"Body": io.BytesIO(DATA)},
    )
    return provenance.verify_object_pooled(
        site.worker.pool,
        client,
        "alice-data",
        KEY,
        declared_sha256=sha256,
        expected_etag=FINAL_ETAG,
        upload_id=upload_id,
    )


def _row(site) -> provenance.ObjectProvenance:
    ref = ("alice-data", KEY)
    return provenance.lookup_many_best_effort(site.worker.pool, [(*ref, "")])[ref]


def _pass(site) -> None:
    janitor.run_pass(site.worker.uploads, site.worker.pool, site.worker.default_store)


def test_the_same_bytes_imported_again_get_a_verdict_of_their_own(pg):
    """One row holds both: a mismatch of the first import deleted the object
    of the second."""
    first = import_file(pg.worker, *_queued(pg))["manifest_id"]
    assert _verify(pg, first, sha256="a" * 64).sha256_state == "mismatch"
    _pass(pg)
    assert (pg.worker.uploads.get(first).status, KEY in pg.s3.objects) == ("mismatch", False)
    second = import_file(pg.worker, *_queued(pg))["manifest_id"]
    row = _row(pg)
    assert (row.sha256_state, row.sha256, row.source_ref["intake_upload"]) == (
        "pending",
        None,
        second,
    )
    _pass(pg)
    assert (pg.worker.uploads.get(second).status, KEY in pg.s3.objects) == ("verifying", True)
    assert _verify(pg, second).sha256_state == "verified"
    with pytest.raises(provenance.ObjectUnreadable):  # the first job, run late
        _verify(pg, first, sha256="a" * 64)
    assert _row(pg).source_ref[provenance.UPLOAD_VERDICTS] == {second: "verified"}
    assert provenance.upload_verdict(_row(pg), second) == "verified"


@pytest.mark.parametrize("made_the_row", [True, False])
def test_a_repeated_completion_keeps_the_verdict_on_its_upload(pg, made_the_row):
    manifest_id = import_file(pg.worker, *_queued(pg))["manifest_id"]
    _verify(pg, manifest_id, sha256="a" * 64)
    row = _row(pg)
    ref = {**row.source_ref, "intake_upload": manifest_id if made_the_row else "ul-0"}
    with closing(psycopg2.connect(pg.database_url)) as conn, conn.cursor() as cur:
        cur.execute("UPDATE object_provenance SET source_ref = %s", (json.dumps(ref),))
        pending = replace(
            row, sha256=None, sha256_state="pending", source_ref={"intake_upload": manifest_id}
        )
        provenance.record_upload(conn, pending)
        conn.commit()
    assert provenance.upload_verdict(_row(pg), manifest_id) == "mismatch"


def test_completion_leaves_a_verified_row_alone(pg):
    manifest_id = import_file(pg.worker, *_queued(pg))["manifest_id"]
    _verify(pg, manifest_id)
    before = _row(pg)
    later = replace(
        before, sha256=None, sha256_state="pending", source_ref={"intake_upload": "ul-2"}
    )
    assert provenance.record_best_effort(pg.worker.pool, later, provenance.record_upload)
    assert _row(pg) == before
    assert provenance.upload_verdict(before, "ul-2") is None


def test_a_deleted_import_ends_and_is_fetched_again(pg):
    first = import_file(pg.worker, *_queued(pg))["manifest_id"]
    pg.s3.objects.clear()
    second = import_file(pg.worker, *_queued(pg))["manifest_id"]
    assert second != first
    _pass(pg)
    states = [pg.worker.uploads.get(name).status for name in (first, second)]
    assert states == ["aborted", "verifying"]
    assert _held(pg) == [second]


def _verify_jobs(site) -> list:
    return site.worker.jobs.list_jobs(project_id="proj-a", job_type=JobType.OBJECT_VERIFY)


def test_a_failed_verify_is_tried_again_and_then_ends_the_record(pg):
    manifest_id = import_file(pg.worker, *_queued(pg))["manifest_id"]
    for made in (1, 2, 3):
        (job,) = [one for one in _verify_jobs(pg) if one.status == JobStatus.QUEUED]
        assert (len(_verify_jobs(pg)), _held(pg)) == (made, [manifest_id])
        pg.worker.jobs.cancel_job(job.job_id)
        _pass(pg)
    found = pg.worker.uploads.get(manifest_id)
    assert (found.status, _held(pg), len(_verify_jobs(pg))) == ("aborted", [], 3)
    assert KEY not in pg.s3.objects


def _held(site) -> list[str]:
    """The uploads that hold reserved bytes."""
    uploads = site.worker.uploads.list(limit=50)
    return [found.manifest_id for found in uploads if found.reserved_bytes]


def _polled(site, monkeypatch, client, check) -> AttemptMonitor:
    """The real monitor over the real lane, with *client* as the worker."""
    monkeypatch.setattr(lane, "_view", lane._WorkerView())
    monkeypatch.setattr(lane, "configured_client", lambda: client)
    monkeypatch.setattr(lane, "_destination_check", check)
    monkeypatch.setattr(lane, "FRESH_SECONDS", 0.0)
    return AttemptMonitor(site.worker.jobs, lane.SourceImportStatusChecker())


def test_a_lookup_that_fails_costs_no_waiting_file_a_try(pg, monkeypatch):
    def check(*_a):
        raise psycopg2.OperationalError("too many clients")

    jobs = pg.worker.jobs
    _parent, children = _children(pg, 5)
    for child in children:
        jobs.mark_attempt_submitted(jobs.create_attempt(child, "source_import"), "ref")
    started: list[str] = []
    client = types.SimpleNamespace(
        attempts=lambda: ({}, 1), start=lambda job_id, _attempt: started.append(job_id)
    )
    asyncio.run(_polled(pg, monkeypatch, client, check)._poll_cycle())
    assert _states(pg, *children) == ["running"] * 5
    assert started == []


def test_an_attempt_of_a_cancelled_job_does_not_run(pg):
    job_id, attempt_id = _queued(pg)
    pg.worker.jobs.cancel_job(job_id)
    with pytest.raises(ImportFailed, match="superseded"):
        import_file(pg.worker, job_id, attempt_id)


def _children(site, count: int) -> tuple[str, list[str]]:
    jobs = site.worker.jobs
    specs = [{**site.job.spec, "key": f"{KEY}-{n}"} for n in range(count)]
    parent = jobs.create_fan_out_graph(
        project_id="proj-a",
        user_id="alice",
        parent_job_type=JobType.SOURCE_IMPORT,
        parent_spec={"source_id": "src-1", "files": count},
        children=[{"job_type": "source_import", "spec": spec} for spec in specs],
        max_attempts=1,
    )
    return parent, jobs.get_job(parent).fan_out_child_job_ids


def _states(site, *job_ids: str) -> list[str]:
    return [site.worker.jobs.get_job(job_id).status.value for job_id in job_ids]


def _end(site, job_id: str, *, well: bool) -> None:
    jobs = site.worker.jobs
    attempt = jobs.create_attempt(job_id, "source_import")
    jobs.mark_attempt_submitted(attempt, "ref")
    if well:
        jobs.mark_attempt_succeeded(attempt)
    else:
        jobs.mark_attempt_failed(attempt, exit_reason="source_import: x")


def test_cancelling_an_import_cancels_its_unfinished_files(pg):
    parent, children = _children(pg, 3)
    _end(pg, children[0], well=True)
    pg.worker.jobs.cancel_job(parent)
    assert _states(pg, parent, *children) == ["cancelled", "completed", "cancelled", "cancelled"]


def test_a_cascade_ends_every_file_however_many(pg, monkeypatch):
    """Only the newest page of running jobs was read, and an import's parent
    is older than its files."""
    monkeypatch.setattr(cascade, "_JOBS_PAGE", 3, raising=False)
    jobs = pg.worker.jobs
    ids = []
    for _ in range(3):
        parent, children = _children(pg, 4)
        ids += [parent, *children]
        for child in children:
            jobs.mark_attempt_submitted(jobs.create_attempt(child, "source_import"), "ref")
    assert jobs.import_owners(["running"]) == {("alice", "proj-a")}
    ended, left = cascade.cancel_owner_jobs(jobs, "alice", None, reason="gone", broadcast=False)
    assert (len(ended), left, set(_states(pg, *ids))) == (15, False, {"cancelled"})
    assert jobs.import_owners(["planned", "queued", "running"]) == set()


def test_a_running_file_that_ends_does_not_revive_a_cancelled_import(pg):
    parent, children = _children(pg, 2)
    for child in children:
        pg.worker.jobs.cancel_job(child)
    assert _states(pg, parent) == ["cancelled"]


def test_retrying_an_import_runs_only_what_did_not_succeed(pg):
    parent, children = _children(pg, 3)
    _end(pg, children[0], well=True)
    _end(pg, children[1], well=False)
    pg.worker.jobs.cancel_job(children[2])
    assert _states(pg, parent) == ["failed"]
    pg.worker.jobs.retry_job(parent)
    assert _states(pg, parent, *children) == ["running", "completed", "queued", "queued"]
    for child in children[1:]:
        _end(pg, child, well=True)
    assert _states(pg, parent) == ["all_complete"]
    with pytest.raises(InvalidTransitionError):
        pg.worker.jobs.retry_job(parent)


def test_only_the_workers_role_reads_the_sealed_columns(pg, database_url):
    def read_as(role: str) -> list:
        with closing(psycopg2.connect(database_url)) as conn, conn.cursor() as cur:
            cur.execute(f"SET ROLE {role}")
            cur.execute("SELECT ciphertext FROM data_sources")
            return cur.fetchall()

    assert len(read_as("umrs_transfer")) == 1
    with pytest.raises(psycopg2.errors.InsufficientPrivilege):
        read_as("umrs_api")
