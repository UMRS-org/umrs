"""Acceptance coverage for the registered step-image check job (ADR-110 I2d)."""

from __future__ import annotations

import asyncio
import hashlib
import io
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from umrs.jobs.store import DuplicateJobError
from umrs.step_images.archive import ArchiveResult
from umrs.step_images.check_job import StepImageCheckBackend, enqueue_check, run_check
from umrs.step_images.store import InMemoryStepImageStore


class _Objects:
    def __init__(
        self, data: bytes, *, version: str = "v1", reported_size: int | None = None
    ) -> None:
        self.data = data
        self.version = version
        self.reported_size = reported_size
        self.failures = 0
        self.get_calls = 0

    def head_object(self, **_: Any) -> dict[str, Any]:
        if self.failures:
            self.failures -= 1
            raise RuntimeError("temporary object-store outage")
        return {
            "ContentLength": len(self.data) if self.reported_size is None else self.reported_size,
            "VersionId": self.version,
            "ETag": '"etag-1"',
        }

    def get_object(self, **_: Any) -> dict[str, Any]:
        self.get_calls += 1
        return {"Body": io.BytesIO(self.data)}


def _job(*, name: str = "demo", version: str = "v1", size: int = 12) -> dict[str, Any]:
    return {
        "owner": "alice",
        "name": name,
        "tag": "one",
        "bucket": "alice.bucket",
        "key": "images/demo.tar",
        "version": f"s3-version:{version}",
        "size_bytes": size,
        "project_id": "project",
    }


def _pending(store: InMemoryStepImageStore, data: bytes, *, name: str = "demo") -> None:
    store.register("alice", name, "one", "", "s3-version:v1", [], None, len(data))


def _verified(path: str, *_args: Any) -> ArchiveResult:
    assert Path(path).is_file()
    return ArchiveResult(
        status="verified",
        image_id="a" * 64,
        diff_ids=["sha256:" + "b" * 64],
        architecture="amd64",
        size=Path(path).stat().st_size,
    )


def _run(
    store: InMemoryStepImageStore,
    objects: _Objects,
    tmp_path: Path,
    *,
    name: str = "demo",
    checker: Callable[..., ArchiveResult] = _verified,
    **kwargs: Any,
) -> dict[str, Any]:
    return run_check(
        _job(name=name, size=len(objects.data)),
        image_store=store,
        object_store=objects,
        checker=checker,
        platform_diff_ids=[[]],
        architecture="amd64",
        temp_dir=tmp_path,
        **kwargs,
    )


def _assert_no_temporary_files(tmp_path: Path) -> None:
    assert list(tmp_path.glob("umrs-step-image-*")) == []


def _assert_verified_and_idempotent(
    store: InMemoryStepImageStore, objects: _Objects, tmp_path: Path, data: bytes
) -> None:
    verified = _run(store, objects, tmp_path)
    assert verified["status"] == "verified"
    assert verified["archive_sha256"] == hashlib.sha256(data).hexdigest()
    assert verified["size_bytes"] == len(data)
    assert verified["reasons"] == []
    assert verified["diff_ids"] == ["sha256:" + "b" * 64]
    _assert_no_temporary_files(tmp_path)

    # A second run is a no-op, including no second object read.
    assert _run(store, objects, tmp_path) == verified
    assert objects.get_calls == 1


def _assert_measured_rejection(
    row: dict[str, Any], objects: _Objects, reason: str
) -> None:
    assert row["status"] == "rejected"
    assert reason in row["reasons"]
    assert row["archive_sha256"] == hashlib.sha256(objects.data).hexdigest()
    assert row["size_bytes"] == len(objects.data)


def _assert_changed_and_oversized(tmp_path: Path) -> None:
    data = b"archive bytes"
    changed_store = InMemoryStepImageStore()
    changed_objects = _Objects(b"replacement", version="v2")
    _pending(changed_store, data, name="changed")
    changed = _run(changed_store, changed_objects, tmp_path, name="changed")
    _assert_measured_rejection(changed, changed_objects, "object_changed")
    _assert_no_temporary_files(tmp_path)

    large_store = InMemoryStepImageStore()
    large_objects = _Objects(b"0123456789")
    _pending(large_store, large_objects.data, name="large")
    large = _run(large_store, large_objects, tmp_path, name="large", max_image_bytes=4)
    _assert_measured_rejection(large, large_objects, "size_cap")
    _assert_no_temporary_files(tmp_path)

    streamed_store = InMemoryStepImageStore()
    streamed_objects = _Objects(b"0123456789", reported_size=4)
    _pending(streamed_store, streamed_objects.data, name="streamed")
    streamed = _run(
        streamed_store, streamed_objects, tmp_path, name="streamed", max_image_bytes=4
    )
    _assert_measured_rejection(streamed, streamed_objects, "size_cap")
    _assert_no_temporary_files(tmp_path)


def _assert_retry_and_rejections(tmp_path: Path) -> None:
    data = b"archive bytes"
    retry_store = InMemoryStepImageStore()
    retry_objects = _Objects(data)
    retry_objects.failures = 1
    _pending(retry_store, data, name="retry")
    with pytest.raises(RuntimeError, match="temporary object-store outage"):
        _run(retry_store, retry_objects, tmp_path, name="retry")
    assert retry_store.get("alice", "retry", "one")["status"] == "pending"
    assert _run(retry_store, retry_objects, tmp_path, name="retry")["status"] == "verified"
    _assert_no_temporary_files(tmp_path)

    rejected_store = InMemoryStepImageStore()
    rejected_objects = _Objects(data)
    _pending(rejected_store, data, name="rejected")

    def reject_checker(_path: str, *_args: Any) -> ArchiveResult:
        return ArchiveResult(status="rejected", reasons=["manifest"])

    rejected = _run(
        rejected_store, rejected_objects, tmp_path, name="rejected", checker=reject_checker
    )
    assert rejected["status"] == "rejected"
    assert rejected["reasons"] == ["manifest"]
    _assert_no_temporary_files(tmp_path)

    error_store = InMemoryStepImageStore()
    error_objects = _Objects(data)
    _pending(error_store, data, name="error")

    def fail_checker(_path: str, *_args: Any) -> ArchiveResult:
        raise RuntimeError("checker unavailable")

    with pytest.raises(RuntimeError, match="checker unavailable"):
        _run(error_store, error_objects, tmp_path, name="error", checker=fail_checker)
    assert error_store.get("alice", "error", "one")["status"] == "pending"
    _assert_no_temporary_files(tmp_path)


def test_check_job_verifies_rejects_and_retries(tmp_path: Path) -> None:
    data = b"archive bytes"
    store = InMemoryStepImageStore()
    objects = _Objects(data)
    _pending(store, data)
    _assert_verified_and_idempotent(store, objects, tmp_path, data)
    _assert_changed_and_oversized(tmp_path)
    _assert_retry_and_rejections(tmp_path)


class _Jobs:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.enqueued: list[str] = []

    def create_job(self, **kwargs: Any) -> str:
        if self.created:
            raise DuplicateJobError("job-1")
        self.created.append(kwargs)
        return "job-1"

    def enqueue_job(self, job_id: str) -> None:
        self.enqueued.append(job_id)


class _SubmissionStore(_Jobs):
    db_pool = None
    create_fan_out_graph = _Jobs.create_job


@pytest.fixture
def generic_jobs(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, _SubmissionStore]:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from umrs.api.jobs import get_job_store, router

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", "step-image-check-test-secret")
    monkeypatch.setattr("umrs.api.jobs._autopin_catalog", lambda *_args: None)
    store = _SubmissionStore()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_job_store] = lambda: store
    return TestClient(app), store


def _submission_headers(admin: bool) -> dict[str, str]:
    from umrs_protocol.handshake_hmac import sign_claims

    user = "ops" if admin else "alice"
    secret = "step-image-check-test-secret"
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": "project-a",
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(secret, user, "project-a", admin),
    }


def _submission_body(fan_out: bool) -> dict[str, Any]:
    spec = {
        "owner": "bob",
        "name": "demo",
        "tag": "one",
        "bucket": "bob.bucket",
        "key": "images/demo.tar",
        "version": "v1",
        "size_bytes": 12,
    }
    body: dict[str, Any] = {
        "project_id": "project-a",
        "user_id": "alice",
        "job_type": "step_image_check",
        "spec": spec,
        "enqueue_immediately": False,
    }
    if fan_out:
        body.update(
            job_type="knowledge_ingest",
            spec={"project_id": "project-a"},
            fan_out_jobs=[
                {"name": "check", "job_type": "step_image_check", "spec": spec}
            ],
        )
    return body


def test_lost_backend_task_is_a_retryable_failure() -> None:
    backend = StepImageCheckBackend()
    attempt = SimpleNamespace(
        attempt_id="attempt-1", backend_ref="step_image_check|attempt_id=attempt-1"
    )
    result = asyncio.run(backend.check_status(attempt, SimpleNamespace()))
    assert result.status == "failed"
    assert "retried" in (result.exit_reason or "")


def test_registration_queues_one_idempotent_job() -> None:
    jobs = _Jobs()
    kwargs = {
        "owner": "alice",
        "name": "demo",
        "tag": "one",
        "bucket": "alice.bucket",
        "key": "images/demo.tar",
        "version": "s3-version:v1",
        "size_bytes": 12,
        "job_store": jobs,
    }
    assert enqueue_check(**kwargs) == "job-1"
    assert enqueue_check(**kwargs) == "job-1"
    assert len(jobs.created) == 1
    assert jobs.enqueued == ["job-1", "job-1"]


def test_register_route_queues_once_and_keeps_project(monkeypatch: pytest.MonkeyPatch) -> None:
    from umrs.api import jobs as jobs_api
    from umrs.api import step_images as api

    store = InMemoryStepImageStore()
    objects = _Objects(b"archive bytes")
    jobs = _Jobs()
    monkeypatch.setattr(
        api, "bucket_store", lambda *_args: SimpleNamespace(get_client=lambda: objects)
    )
    monkeypatch.setattr(api, "_require_owned_bucket", lambda *_args: None)
    monkeypatch.setattr(jobs_api, "get_optional_job_store", lambda: jobs)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(step_image_store=store)))
    body = api.RegisterStepImage(
        name="demo", tag="one", bucket="alice.bucket", key="images/demo.tar"
    )
    caller = SimpleNamespace(user_id="alice")
    for _ in range(2):
        api._register(request, body, caller, "project-a", None)
    assert len(jobs.created) == 1
    assert jobs.created[0]["project_id"] == "project-a"


def test_verified_registration_remains_idempotent() -> None:
    store = InMemoryStepImageStore()
    store.register(
        "alice", "demo", "one", "", "s3-version:v1", [], None, 12,
        object_version="s3-version:v1",
    )
    store.set_status("alice", "demo", "one", "verified", [], archive_sha256="a" * 64)
    repeated = store.register(
        "alice", "demo", "one", "", "s3-version:v1", [], None, 12,
        object_version="s3-version:v1",
    )
    assert repeated["status"] == "verified"
    assert repeated["archive_sha256"] == "a" * 64
    assert repeated["object_version"] == "s3-version:v1"
    legacy_call = store.register("alice", "demo", "one", "", "s3-version:v1", [], None, 12)
    assert legacy_call == repeated


def test_registration_without_queue_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException
    from umrs.api import jobs as jobs_api
    from umrs.api import step_images as api

    monkeypatch.setattr(jobs_api, "get_optional_job_store", lambda: None)
    with pytest.raises(HTTPException) as raised:
        api._queue_check(
            owner="alice", project_id="project-a",
            body=api.RegisterStepImage(
                name="demo", tag="one", bucket="alice.bucket", key="images/demo.tar"
            ),
            version="s3-version:v1", size_bytes=12,
        )
    assert raised.value.status_code == 503


@pytest.mark.parametrize("fan_out", [False, True], ids=["parent", "fan-out-child"])
@pytest.mark.parametrize("admin", [False, True], ids=["user", "admin"])
def test_generic_step_image_check_submission_is_route_only(
    generic_jobs: tuple[Any, _SubmissionStore], fan_out: bool, admin: bool
) -> None:
    client, store = generic_jobs
    response = client.post(
        "/umrs/jobs",
        json=_submission_body(fan_out),
        headers=_submission_headers(admin),
    )
    assert response.status_code == 403, response.text
    assert "POST /umrs/step-images" in response.text
    assert store.created == []
