"""I3 tests — resumable/batch intake upload routes (the legacy form).

Route-level (TestClient) with an in-memory manifest store and a fake
S3 client recording parts; the post-ingestion trigger is stubbed out.

Wave I-3 (2026-12-20): the legacy complete leg (temp-file assembly, charge
at complete) is removed, and with it its tests (``TestCompleteFlow``,
``TestCompleteLaneMetering``). Completion of upload records is tested in
``test_intake_complete_verify.py``.
"""

from __future__ import annotations

import io

import pytest
from botocore.exceptions import ClientError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.intake_uploads import router
from umrs.data_catalog.intake_uploads import InMemoryIntakeUploadStore

TEST_BUCKET = "test-bucket"


class FakeS3Client:
    """Minimal S3 stand-in: single-bucket object dict."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}
        self.put_calls: list[tuple[str, bytes]] = []
        self.buckets_seen: set[str] = set()

    def _check_bucket(self, bucket: str) -> None:
        self.buckets_seen.add(bucket)
        assert bucket == TEST_BUCKET, f"unexpected bucket {bucket}"

    def head_object(self, *, Bucket: str, Key: str):
        self._check_bucket(Bucket)
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        body = self.objects[Key]
        return {
            "ContentLength": len(body),
            "ETag": self.etags.get(Key, '"etag-default"'),
        }

    def get_object(self, *, Bucket: str, Key: str):
        self._check_bucket(Bucket)
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, *, Bucket: str, Key: str, Body, **_kwargs):
        self._check_bucket(Bucket)
        data = Body.read() if hasattr(Body, "read") else Body
        self.objects[Key] = data
        self.etags[Key] = '"final-etag"'
        self.put_calls.append((Key, data))
        return {"ETag": '"final-etag"'}

    def delete_object(self, *, Bucket: str, Key: str):
        self._check_bucket(Bucket)
        self.objects.pop(Key, None)
        self.etags.pop(Key, None)


class _FakeConfig:
    bucket = TEST_BUCKET

    def __init__(self, client: FakeS3Client) -> None:
        self._client = client

    def get_client(self) -> FakeS3Client:
        return self._client


def _headers() -> dict[str, str]:
    return {
        "X-User-ID": "alice",
        "X-Project-ID": "proj-a",
        "X-Verified-Project-ID": "proj-a",
    }


@pytest.fixture
def s3() -> FakeS3Client:
    return FakeS3Client()


@pytest.fixture
def store() -> InMemoryIntakeUploadStore:
    return InMemoryIntakeUploadStore()


@pytest.fixture
def client(store, s3, monkeypatch) -> TestClient:
    import umrs.api.intake_uploads as mod
    import umrs.data_catalog.triggers as triggers_mod

    # mvp is an explicit dev opt-in since B12 (strict is the default); these
    # tests exercise the mvp verified-header path without HMAC signing.
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(
        mod,
        "get_s3_config",
        lambda: _FakeConfig(s3),
    )
    triggered: list[dict] = []
    monkeypatch.setattr(
        triggers_mod,
        "trigger_post_upload_ingestion",
        lambda *_a, **kw: triggered.append(kw) or "job-1",
    )
    app = FastAPI()
    app.include_router(router, dependencies=[])
    app.state.triggered = triggered
    return TestClient(app)


def _create(client: TestClient, parts: int = 2) -> str:
    resp = client.post(
        "/umrs/uploads/manifests",
        json={
            "target_key": "proj-a/inputs/big-dataset.tiff",
            "expected_parts": parts,
        },
        headers=_headers(),
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["manifest"]["manifest_id"]


def test_legacy_manifest_uses_project_bound_store(client, s3, monkeypatch):
    import umrs.api.intake_uploads as mod

    bound_s3 = FakeS3Client()
    bound_s3._check_bucket = lambda bucket: bound_s3.buckets_seen.add(bucket)
    bound = _FakeConfig(bound_s3)
    bound.bucket = "project-bucket"
    monkeypatch.setattr(mod, "bucket_store", lambda *_args: bound)

    created = client.post(
        "/umrs/uploads/manifests",
        json={"target_key": "proj-a/inputs/big-dataset.tiff", "expected_parts": 1},
        headers=_headers(),
    )

    assert created.status_code == 200, created.text
    manifest = created.json()["manifest"]
    assert manifest["target_bucket"] == "project-bucket"
    assert created.json()["status"] == "ok"

    fetched = client.get(
        f"/umrs/uploads/manifests/{manifest['manifest_id']}", headers=_headers()
    )
    assert fetched.status_code == 200, fetched.text
    assert fetched.json()["manifest"]["target_bucket"] == "project-bucket"
    assert s3.buckets_seen == set()


def test_legacy_manifest_refuses_unreadable_project_store(client, store, monkeypatch):
    import umrs.api.intake_uploads as mod
    from umrs.shared.storage.project_storage import ProjectStorageUnavailable

    def unreadable(bucket, project, default):
        raise ProjectStorageUnavailable("registry unreadable")

    monkeypatch.setattr(mod, "bucket_store", unreadable)
    response = client.post(
        "/umrs/uploads/manifests",
        json={"target_key": "proj-a/inputs/big-dataset.tiff", "expected_parts": 1},
        headers=_headers(),
    )

    assert response.status_code == 503
    assert response.headers["x-platform-error-code"] == "projects.unavailable"
    assert store._manifests == {}


class TestManifestLifecycle:
    def test_create_and_fetch(self, client):
        manifest_id = _create(client, parts=3)
        resp = client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
        payload = resp.json()["manifest"]
        assert payload["expected_parts"] == 3
        assert payload["missing_parts"] == [1, 2, 3]
        assert payload["status"] == "uploading"

    def test_get_unknown_is_404(self, client):
        resp = client.get("/umrs/uploads/manifests/ul-nope", headers=_headers())
        assert resp.status_code == 404

    def test_the_presign_route_is_gone(self, client):
        """Wave I-2 (ADR-115 D-5): no presigned part URL is handed out."""
        manifest_id = _create(client)
        resp = client.post(
            f"/umrs/uploads/manifests/{manifest_id}/parts/1/presign",
            headers=_headers(),
        )
        assert resp.status_code == 404
        assert "url" not in resp.text

    def test_a_legacy_manifest_takes_no_relay_parts(self, client, s3):
        """Wave I-2: client-confirmed parts are gone (POST is 405), and the
        relay PUT needs an upload record (declared size and SHA-256)."""
        manifest_id = _create(client)
        path = f"/umrs/uploads/manifests/{manifest_id}/parts/1"
        confirm = client.post(path, json={"etag": "e1", "size_bytes": 8}, headers=_headers())
        assert confirm.status_code == 405
        put = client.put(path, content=b"x", headers={**_headers(), "X-Part-SHA256": "0" * 64})
        assert put.status_code == 409
        assert s3.put_calls == []

    def test_a_legacy_manifest_cannot_be_completed(self, client, s3):
        """Wave I-3: temp-file assembly is gone; a legacy manifest (its parts
        came through the presign route removed in wave I-2) is 409, and
        nothing is written to the store."""
        manifest_id = _create(client)
        target = "proj-a/inputs/big-dataset.tiff"
        for n in (1, 2):
            s3.objects[f"{target}.__parts/{manifest_id}/part-{n:05d}"] = b"chunk"
        resp = client.post(f"/umrs/uploads/manifests/{manifest_id}/complete", headers=_headers())
        assert resp.status_code == 409
        assert "legacy manifest" in resp.text
        assert (s3.put_calls, client.app.state.triggered) == ([], [])
        state = client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
        assert state.json()["manifest"]["status"] == "uploading"
