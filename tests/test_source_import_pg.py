"""Wave S-5 on PostgreSQL: the queued graph, the sealed read under the
worker's role (migration 0167), and one import from job row to provenance."""

from __future__ import annotations

import os
import uuid
from contextlib import closing
from urllib.parse import urlsplit, urlunsplit

import psycopg2
import pytest
import source_import_site
from source_import_site import DATA, KEY, SHA, bound_source
from umrs.data_catalog import provenance
from umrs.data_catalog.intake_uploads import PgIntakeUploadStore
from umrs.jobs.models import JobStatus, JobType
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
    (child,) = [job for job in jobs.list_jobs(project_id="proj-a") if job.job_id != parent]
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
