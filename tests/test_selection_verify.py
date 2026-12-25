"""ADR-115 D-7: the never-hashed and ``pending`` objects of a selection are
verified on demand. A trigger and a commit queue the jobs and refuse
``selection.input_verifying``; a plan writes nothing; nothing ever runs on an
object that is not verified."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import uuid
from contextlib import closing
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import psycopg2
import pytest
from test_workflow_plans import _h
from test_workflow_selection import (
    _REFS_WF,
    BUCKET,
    SHA_A,
    _code,
    _commit,
    _plan,
    _post,
    _ref,
    routes,  # noqa: F401 - fixture
    world,  # noqa: F401 - fixture
)
from umrs.data_catalog import provenance
from umrs.jobs import data_ingestion
from umrs.jobs.models import TERMINAL_JOB_STATUSES, JobStatus, JobType, VerifyJobs
from umrs.jobs.object_verify import (
    VERIFY_ROUNDS,
    ObjectVerifyBackend,
    ObjectVerifyStatusChecker,
)
from umrs.jobs.store import JobStore
from umrs.migrations import apply_migrations
from umrs.server import intent_proposal, selection_verify, step_staging
from umrs.server import workflow_selection as sel
from umrs.shared.pg import BlockingThreadedConnectionPool

VERIFYING = (409, "selection.input_verifying")
UNVERIFIED = (409, "selection.input_unverified")
OLD = "cam_a/old.mp4"


# ── through the routes, on a fake job store ────────────────────────────────


REASON = "object_verify: no verdict: read broke off"


def _history(jobs: list[Any]) -> VerifyJobs:
    failed = [job.job_id for job in jobs if job.status is JobStatus.FAILED]
    return VerifyJobs(
        job_id=jobs[-1].job_id,
        is_open=jobs[-1].status not in TERMINAL_JOB_STATUSES,
        failures=len(failed),
        failed_job_id=failed[-1] if failed else "",
        failed_reason=REASON if failed else "",
    )


def _newest(store: Any):
    """``JobStore.newest_verify_jobs`` over the fake store's jobs."""

    def newest(_project, user, objects):
        found = {}
        for bucket, key, etag in objects:
            spec = {"bucket": bucket, "key": key, "etag": etag}
            jobs = [job for job in store.jobs.values() if (job.user_id, job.spec) == (user, spec)]
            if jobs:
                found[(bucket, key)] = _history(jobs)
        return found

    return newest


@pytest.fixture
def lane(routes, monkeypatch):  # noqa: F811
    """The routes with a legacy object, a provenance database and a job store
    that can say what is queued."""
    client, store, world, _ = routes  # noqa: F811
    store.site_name = "site-a"
    store.newest_verify_jobs = _newest(store)
    monkeypatch.setattr(provenance, "provenance_pool", lambda: object())
    world.replace(OLD, "e9", 9)
    return client, store, world


def _trigger(client: Any, *keys: str):
    return _post(client, "trigger", {"parameters": {"videos": [_ref(key) for key in keys]}})


def _verified(store: Any, world: Any) -> None:  # noqa: F811
    """Every queued job ends ``verified``."""
    for job in store.jobs.values():
        job.status = JobStatus.COMPLETED
        etag, size = world.objects[(job.spec["bucket"], job.spec["key"])]
        world.put(job.spec["key"], etag, size, SHA_A)


def _kinds(store: Any) -> list[JobType]:
    return [job.job_type for job in store.jobs.values()]


def test_a_trigger_queues_the_verification_and_starts_no_run(lane):
    client, store, _world = lane
    r = _trigger(client, OLD, "cam_a/v1.mp4")
    assert _code(r) == VERIFYING, r.text
    (job,) = store.jobs.values()
    assert (job.job_type, job.user_id, job.project_id) == (
        JobType.OBJECT_VERIFY,
        "alice",
        "proj-a",
    )
    assert job.spec == {"bucket": BUCKET, "key": OLD, "etag": "e9"}
    assert job.status is JobStatus.QUEUED


def test_the_refusal_names_the_jobs_and_what_to_do(lane):
    client, store, _world = lane
    r = _trigger(client, OLD, "cam_a/v1.mp4")
    (job,) = store.jobs.values()
    detail = r.json()["detail"]
    assert detail["verify_jobs"] == [{"job_id": job.job_id, "bucket": BUCKET, "key": OLD}]
    assert (detail["retryable"], detail["unverified"], detail["not_queued"]) == (True, 1, 0)
    assert job.job_id in detail["message"] and "send the same selection again" in detail["message"]
    assert r.headers["Retry-After"] == str(detail["retry_after_seconds"])


def test_the_structured_error_body_carries_the_jobs(lane):
    """What the server's own error handler answers (``details``)."""
    from umrs.api.error_responses import _detail_parts

    client, _store, _world = lane
    detail = _trigger(client, OLD).json()["detail"]
    message, details = _detail_parts(detail)
    assert message == detail["message"] and details["verify_jobs"] == detail["verify_jobs"]


def test_asking_again_reuses_the_open_job_and_runs_once_it_is_verified(lane):
    client, store, world = lane  # noqa: F811
    first, again = _trigger(client, OLD), _trigger(client, OLD)
    assert first.json()["detail"]["verify_jobs"] == again.json()["detail"]["verify_jobs"]
    assert len(store.jobs) == 1
    _verified(store, world)
    r = _trigger(client, OLD)
    assert r.status_code == 200, r.text
    assert _kinds(store) == [JobType.OBJECT_VERIFY, JobType.WORKFLOW_RUN]


def test_a_failed_verification_is_queued_anew(lane):
    client, store, _world = lane
    _trigger(client, OLD)
    store.jobs["job-001"].status = JobStatus.FAILED
    r = _trigger(client, OLD)
    detail = r.json()["detail"]
    (job,) = detail["verify_jobs"]
    assert job["job_id"] == "job-002" and detail["retryable"]
    assert job["last_failure"] == {"job_id": "job-001", "reason": REASON, "failures": 1}
    assert f"job-001: {REASON}" in detail["message"]


def _fail_every_round(client: Any, store: Any) -> None:
    for _ in range(VERIFY_ROUNDS):
        assert _code(_trigger(client, OLD)) == VERIFYING
        list(store.jobs.values())[-1].status = JobStatus.FAILED


def test_a_verification_that_always_fails_ends_in_a_final_refusal(lane):
    client, store, world = lane  # noqa: F811
    _fail_every_round(client, store)
    world.replace("cam_a/other.mp4", "e8", 3)
    r = _trigger(client, "cam_a/other.mp4", OLD)  # the other one is not queued either
    detail = r.json()["detail"]
    assert _code(r) == UNVERIFIED and len(store.jobs) == VERIFY_ROUNDS
    assert detail["retryable"] is False and "Retry-After" not in r.headers
    (failed,) = detail["failed_jobs"]
    assert (failed["job_id"], failed["key"], failed["reason"]) == ("job-003", OLD, REASON)
    assert f"job-003: {REASON}" in detail["message"]


def test_a_new_version_of_a_failed_object_is_queued(lane):
    client, store, world = lane  # noqa: F811
    _fail_every_round(client, store)
    world.replace(OLD, "e10", 9)
    assert _code(_trigger(client, OLD)) == VERIFYING


def test_a_project_that_requires_a_plan_gets_the_final_refusal_too(lane):
    client, store, _world = lane
    store.db_pool.policies["proj-a"] = (None, True)
    _fail_every_round(client, store)
    assert _code(_trigger(client, OLD)) == UNVERIFIED


@pytest.mark.parametrize("state", ["pending", "mismatch"])
def test_an_object_replaced_before_any_version_was_verified_is_queued(lane, state):
    client, store, world = lane  # noqa: F811
    world.put(OLD, "e1-multi", 9, SHA_A, state=state)
    world.replace(OLD, "e9", 9)
    assert _code(_trigger(client, OLD)) == VERIFYING
    (job,) = store.jobs.values()
    assert job.spec["etag"] == "e9"


def test_a_plan_queues_nothing_and_says_what_to_do(lane):
    client, store, _world = lane
    r = _plan(client, [_ref(OLD)])
    assert _code(r) == UNVERIFIED and store.jobs == {}
    assert "OBJECT_VERIFY" in r.json()["detail"] and "trigger" in r.json()["detail"]


def test_an_intent_proposal_queues_nothing(lane):
    client, store, _world = lane
    body = {"params": {"videos": [_ref(OLD)]}}
    r = client.post("/umrs/workflows/sel/intent-proposal", json=body, headers=_h())
    assert _code(r) == UNVERIFIED, r.text
    assert store.jobs == {}


def test_a_commit_queues_an_object_that_is_pending_since_the_plan(lane):
    client, store, world = lane  # noqa: F811
    plan = _plan(client, [_ref("cam_a/v1.mp4")]).json()
    world.put("cam_a/v1.mp4", "m-2", 10, SHA_A, state="pending")
    r = _commit(client, plan)
    assert _code(r) == VERIFYING and _kinds(store) == [JobType.OBJECT_VERIFY]
    _verified(store, world)  # another version than the one planned
    assert _code(_commit(client, plan)) == (409, "workflows.plan_stale")


def test_a_project_that_requires_a_plan_can_still_have_its_inputs_verified(lane):
    client, store, world = lane  # noqa: F811
    store.db_pool.policies["proj-a"] = (None, True)
    assert _code(_trigger(client, OLD)) == VERIFYING
    _verified(store, world)
    assert _code(_trigger(client, OLD)) == (403, "workflows.plan_required")
    r = _commit(client, _plan(client, [_ref(OLD)]).json())
    assert r.status_code == 200, r.text
    assert _kinds(store) == [JobType.OBJECT_VERIFY, JobType.WORKFLOW_RUN]


def test_such_a_project_answers_plan_required_for_any_other_defect(lane):
    client, store, _world = lane
    store.db_pool.policies["proj-a"] = (None, True)
    assert _code(_trigger(client, "cam_a/gone.mp4")) == (403, "workflows.plan_required")
    assert store.jobs == {}


@pytest.mark.parametrize("state", ["mismatch", "replaced"])
def test_a_selection_with_another_defect_queues_nothing(lane, state):
    client, store, world = lane  # noqa: F811
    if state == "mismatch":
        world.put("cam_a/v1.mp4", "e1", 10, SHA_A, state="mismatch")
        expected = UNVERIFIED
    else:
        world.replace("cam_a/v1.mp4", "e1-swapped", 10)
        expected = (409, "selection.input_changed")
    assert _code(_trigger(client, OLD, "cam_a/v1.mp4")) == expected
    assert store.jobs == {}


def test_an_object_out_of_the_callers_reach_is_never_queued(lane):
    client, store, world = lane  # noqa: F811
    world.replace("secret.mp4", "e8", 3, bucket="bob.p.b")
    r = _post(
        client,
        "trigger",
        {"parameters": {"videos": [_ref(OLD), _ref("secret.mp4", "bob.p.b")]}},
    )
    assert _code(r) == (403, "selection.bucket_denied") and store.jobs == {}


def test_a_selection_too_large_to_run_is_not_verified_first(lane, monkeypatch):
    client, store, _world = lane
    monkeypatch.setattr(step_staging, "DEFAULT_CAPS", step_staging.StageCaps(max_in_bytes=8))
    assert _code(_trigger(client, OLD)) == (413, "selection.too_large")
    assert store.jobs == {}


@pytest.mark.parametrize("missing", ["pool", "store"])
def test_a_server_that_cannot_queue_still_refuses(lane, monkeypatch, missing):
    client, store, _world = lane
    if missing == "pool":
        monkeypatch.setattr(provenance, "provenance_pool", lambda: None)
    else:
        monkeypatch.setattr(store, "newest_verify_jobs", None)
    r = _trigger(client, OLD)
    assert _code(r) == UNVERIFIED and "could not queue" in r.json()["detail"]
    assert store.jobs == {}


def test_a_zmq_run_queues_as_the_trigger_does(lane):
    from umrs.server.job_tracking_handler import DurableJobCommandBackend
    from umrs.server.workflow_registry_handler import _handle_run_workflow

    _client, store, _world = lane
    payload = json.dumps({"workflow_name": "sel", "params": {"videos": [_ref(OLD)]}})
    answer = json.loads(_handle_run_workflow("alice", payload, DurableJobCommandBackend(store)))
    assert answer["code"] == VERIFYING[1]
    (job,) = store.jobs.values()
    # No verified identity: never the project the payload claims.
    assert job.project_id == "default"
    assert answer["verification"]["verify_jobs"][0]["job_id"] == job.job_id


# ── the bounds ─────────────────────────────────────────────────────────────


def _refusal(world: Any, keys: list[str], **block: Any) -> sel.SelectionRefused:  # noqa: F811
    workflow = {"selection": {"param": "videos", "form": "refs", **block}}
    with pytest.raises(sel.SelectionRefused) as refused:
        sel.admit(workflow, {"videos": [_ref(key) for key in keys]}, world.reader)
    return refused.value


def _chunked_refusal(world: Any, count: int, size: int) -> sel.SelectionRefused:  # noqa: F811
    keys = [f"set/f{n}.mp4" for n in range(count)]
    for key in keys:
        world.replace(key, f"e-{key}", size)
    return _refusal(world, keys, mode="chunked")


def test_a_chunked_selection_names_every_object_to_verify(world):  # noqa: F811
    refused = _chunked_refusal(world, 3, 5)
    assert refused.code == UNVERIFIED[1]
    assert [key for _b, key, _e, _s in refused.unverified] == [f"set/f{n}.mp4" for n in range(3)]


@pytest.mark.parametrize(("limits", "queued"), [({"objects": 2}, 2), ({"bytes": 12}, 2), ({}, 5)])
def test_one_request_is_bounded_in_objects_and_bytes(world, monkeypatch, limits, queued):  # noqa: F811
    refused = _chunked_refusal(world, 5, 5)
    monkeypatch.setattr(selection_verify, "MAX_OBJECTS", limits.get("objects", 100))
    caps = step_staging.StageCaps(max_in_bytes=limits.get("bytes", 1000))
    monkeypatch.setattr(step_staging, "DEFAULT_CAPS", caps)
    monkeypatch.setattr(provenance, "provenance_pool", lambda: object())
    monkeypatch.setattr(
        "umrs.jobs.object_verify.queue_objects",
        lambda _store, _project, _user, objects: [
            VerifyJobs(f"j{n}", True) for n in range(len(objects))
        ],
    )
    found = selection_verify.queue_verification(refused, object(), owner="alice", project="proj-a")
    assert len(found.verification["verify_jobs"]) == queued
    assert found.verification["not_queued"] == 5 - queued
    assert ("are queued when you send it again" in str(found)) is (queued < 5)


# ── on PostgreSQL: from a legacy object to an admitted run ─────────────────

needs_pg = pytest.mark.skipif(
    os.environ.get("UMRS_TEST_DB_URL") is None, reason="UMRS_TEST_DB_URL is not set"
)
BODY = b"never hashed by the server"


def _admin(url: str, statement: str) -> None:
    with closing(psycopg2.connect(url)) as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(statement)


@pytest.fixture(scope="module")
def database_url():
    server = os.environ["UMRS_TEST_DB_URL"]
    name = f"selection_verify_{uuid.uuid4().hex[:10]}"
    _admin(server, f"CREATE DATABASE {name}")
    url = urlunsplit(urlsplit(server)._replace(path=f"/{name}"))
    with closing(psycopg2.connect(url)) as conn:
        apply_migrations(conn)
    yield url
    _admin(server, f"DROP DATABASE {name} WITH (FORCE)")


class _S3:
    """One object whose bytes the store holds under the MD5 ETag of *said*."""

    def __init__(self, body: bytes, said: bytes) -> None:
        self.body = body
        self.etag = hashlib.md5(said, usedforsecurity=False).hexdigest()

    def head_object(self, **_kw):
        return {"ETag": f'"{self.etag}"', "ContentLength": len(self.body)}

    def get_object(self, **_kw):
        return {"Body": io.BytesIO(self.body)}


@pytest.fixture
def pg(database_url, monkeypatch):
    pool = BlockingThreadedConnectionPool(1, 4, dsn=database_url)
    _admin(database_url, "TRUNCATE jobs, object_provenance CASCADE")
    monkeypatch.setattr(provenance, "provenance_pool", lambda: pool)
    monkeypatch.setattr(step_staging, "bucket_owned_by", lambda bucket, _user: bucket == BUCKET)

    def serve(body: bytes, said: bytes) -> None:
        s3 = _S3(body, said)
        monkeypatch.setattr(intent_proposal, "proposal_s3", lambda *_a: s3)
        monkeypatch.setattr(data_ingestion, "_ingest_s3_client", lambda *_a: s3)

    serve(BODY, BODY)
    yield SimpleNamespace(jobs=JobStore(pool, site_name="site-a"), serve=serve, pool=pool)
    pool.closeall()


def _admit(pg: Any, user: str = "alice") -> Any:
    """The run's parameters, or the refusal a trigger answers."""
    try:
        return sel.admit_run(_REFS_WF, {"videos": [_ref(OLD)]}, owner=user, project="proj-a")
    except sel.SelectionRefused as refused:
        return selection_verify.queue_verification(refused, pg.jobs, owner=user, project="proj-a")


def _job_of(refused: Any) -> str:
    (job,) = refused.verification["verify_jobs"]
    return job["job_id"]


def _run(pg: Any, job_id: str) -> str:
    """The queued job through its own lane; the state it reports."""

    async def scenario() -> Any:
        job = pg.jobs.get_job(job_id)
        attempt = SimpleNamespace(attempt_id=job_id, backend_ref="")
        attempt.backend_ref = await ObjectVerifyBackend().submit_job(job, attempt)
        for _ in range(300):
            result = await ObjectVerifyStatusChecker().check_status(attempt, job)
            if result.status != "running":
                return result
            await asyncio.sleep(0.01)
        raise AssertionError("the verify never settled")

    return asyncio.run(scenario()).metrics["sha256_state"]


def _end(pg: Any, job_id: str, status: str) -> None:
    with closing(psycopg2.connect(pg.pool._kwargs["dsn"])) as conn, conn, conn.cursor() as cur:
        cur.execute("UPDATE jobs SET status = %s WHERE job_id = %s", (status, job_id))


@needs_pg
def test_a_legacy_object_is_verified_then_admitted(pg):
    job_id = _job_of(_admit(pg))
    assert pg.jobs.get_job(job_id).status is JobStatus.QUEUED
    assert _run(pg, job_id) == "verified"
    (item,) = sel.manifest_of(_admit(pg))["items"]
    assert item["sha256"] == hashlib.sha256(BODY).hexdigest()


@needs_pg
def test_a_verified_legacy_object_that_is_replaced_is_input_changed(pg):
    _run(pg, _job_of(_admit(pg)))
    pg.serve(b"other bytes", b"other bytes")
    assert _admit(pg).code == "selection.input_changed"


@needs_pg
def test_a_mismatch_stays_a_refusal(pg):
    pg.serve(b"tampered", BODY)
    assert _run(pg, _job_of(_admit(pg))) == "mismatch"
    refused = _admit(pg)
    assert refused.code == UNVERIFIED[1] and not refused.verification
    assert pg.jobs.count_jobs(job_type=JobType.OBJECT_VERIFY) == 1


@needs_pg
@pytest.mark.parametrize("status", ["queued", "running"])
def test_an_open_job_is_reused_until_it_ends(pg, status):
    job_id = _job_of(_admit(pg))
    _end(pg, job_id, status)
    assert _job_of(_admit(pg)) == job_id
    _end(pg, job_id, "failed")
    again = _job_of(_admit(pg))
    assert again != job_id and _job_of(_admit(pg)) == again


@needs_pg
def test_a_job_queued_by_hand_is_reused_but_never_another_users(pg):
    by_hand = pg.jobs.create_job(
        "proj-a", "alice", JobType.OBJECT_VERIFY, {"bucket": BUCKET, "key": OLD}
    )
    held = _job_of(_admit(pg))
    assert held != by_hand  # created, never queued: it would not run
    _end(pg, held, "failed")
    pg.jobs.enqueue_job(by_hand)
    assert _job_of(_admit(pg)) == by_hand
    assert _job_of(_admit(pg, "bob")) not in (by_hand, held)


@needs_pg
def test_two_requests_at_once_make_one_job(pg, monkeypatch):
    """Both read "no job yet"; the second insert finds the first's."""
    first = _job_of(_admit(pg))
    monkeypatch.setattr(pg.jobs, "newest_verify_jobs", lambda *_a: {})
    assert _job_of(_admit(pg)) == first


def _fail(pg: Any, job_id: str, reason: str) -> None:
    """The job's only try, failed as the monitor records it."""
    _end(pg, job_id, "queued")
    attempt = pg.jobs.create_attempt(job_id, "object_verify")
    pg.jobs.mark_attempt_failed(attempt, reason)
    _end(pg, job_id, "failed")


def _fail_every_round_pg(pg: Any) -> None:
    for n in range(VERIFY_ROUNDS):
        _fail(pg, _job_of(_admit(pg)), f"read {n} broke off")


@needs_pg
def test_failed_rounds_end_in_a_refusal_with_the_last_reason(pg):
    _fail_every_round_pg(pg)
    refused = _admit(pg)
    (failed,) = refused.verification["failed_jobs"]
    assert refused.code == UNVERIFIED[1] and not refused.verification["retryable"]
    assert failed["failures"] == VERIFY_ROUNDS and "read 2 broke off" in failed["reason"]
    assert pg.jobs.count_jobs(job_type=JobType.OBJECT_VERIFY) == VERIFY_ROUNDS
    assert _admit(pg, "bob").code == VERIFYING[1]  # another user's rounds are their own


@needs_pg
def test_a_verification_by_hand_still_settles_a_failed_object(pg):
    _fail_every_round_pg(pg)
    assert not _admit(pg).verification["retryable"]
    by_hand = pg.jobs.create_job(
        "proj-a", "alice", JobType.OBJECT_VERIFY, {"bucket": BUCKET, "key": OLD}
    )
    pg.jobs.enqueue_job(by_hand)
    assert _job_of(_admit(pg)) == by_hand
    assert _run(pg, by_hand) == "verified"
    assert sel.manifest_of(_admit(pg))["items"]


@needs_pg
def test_a_failed_job_that_names_no_version_is_no_round(pg):
    """It may have read an older version."""
    spec = {"bucket": BUCKET, "key": OLD}
    for n in range(VERIFY_ROUNDS):
        job_id = pg.jobs.create_job(
            "proj-a", "alice", JobType.OBJECT_VERIFY, spec, idempotency_key=f"hand-{n}"
        )
        _end(pg, job_id, "failed")
    assert _admit(pg).code == VERIFYING[1]
