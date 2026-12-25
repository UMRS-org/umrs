"""ADR-110 I2c: owner-scoped step-image registration routes."""

from __future__ import annotations

import pytest
from botocore.exceptions import ClientError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import files as files_api
from umrs.api import step_images as api
from umrs.server import step_staging
from umrs.step_images.store import InMemoryStepImageStore


class _S3:
    def __init__(self) -> None:
        self.objects = {
            ("alice.bucket", "images/demo.tar"): {
                "ContentLength": 10,
                "VersionId": "version-1",
                "ETag": '"etag-1"',
            },
            ("alice.bucket", "images/other.tar"): {
                "ContentLength": 10,
                "VersionId": "other-version-1",
                "ETag": '"other-etag-1"',
            },
            ("bob.bucket", "images/demo.tar"): {
                "ContentLength": 10,
                "VersionId": "bob-version-1",
                "ETag": '"bob-etag-1"',
            },
            ("bob.bucket", "images/other.tar"): {
                "ContentLength": 10,
                "VersionId": "bob-other-version-1",
                "ETag": '"bob-other-etag-1"',
            },
        }
        self.head_calls: list[tuple[str, str]] = []
        self.delete_calls: list[tuple[str, str]] = []

    def head_object(self, *, Bucket: str, Key: str) -> dict:
        self.head_calls.append((Bucket, Key))
        try:
            return dict(self.objects[(Bucket, Key)])
        except KeyError as exc:
            raise ClientError(
                {"Error": {"Code": "404", "Message": "not found"}}, "HeadObject"
            ) from exc

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        self.delete_calls.append((Bucket, Key))
        self.objects.pop((Bucket, Key), None)


class _S3Config:
    def __init__(self, s3: _S3) -> None:
        self.s3 = s3

    def get_client(self) -> _S3:
        return self.s3


class _Jobs:
    def create_job(self, **_kwargs):
        return "step-image-job"

    def enqueue_job(self, _job_id):
        return None


def _headers(user: str) -> dict[str, str]:
    return {"X-User-ID": user, "X-Verified-Project-ID": "project"}


@pytest.fixture
def client_setup(monkeypatch):
    s3 = _S3()
    store = InMemoryStepImageStore(max_user_bytes=100)
    app = FastAPI()
    app.include_router(api.router)
    app.state.step_image_store = store
    app.dependency_overrides[files_api.get_project_id] = lambda: "project"
    app.dependency_overrides[files_api.get_s3_config] = lambda: _S3Config(s3)
    monkeypatch.setattr(
        step_staging,
        "bucket_owned_by",
        lambda bucket, user: bucket == f"{user}.bucket",
    )
    monkeypatch.setattr("umrs.api.jobs.get_optional_job_store", lambda: _Jobs())
    return TestClient(app), store, s3


def _body(
    bucket: str = "alice.bucket", tag: str = "one", name: str = "demo"
) -> dict[str, str]:
    return {"name": name, "tag": tag, "bucket": bucket, "key": f"images/{name}.tar"}


def _create(client, user="alice", **body):
    response = client.post(
        "/umrs/step-images", json=_body(**body), headers=_headers(user)
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_register_list_show_pin_and_delete_are_owner_scoped(client_setup):
    """Short required-name smoke test; detailed route checks live below."""
    client, _, s3 = client_setup
    _create(client)
    assert client.get("/umrs/step-images", headers=_headers("alice")).status_code == 200
    assert client.get("/umrs/step-images/demo/one", headers=_headers("alice")).status_code == 200
    assert client.put("/umrs/step-images/demo/one/pin", headers=_headers("alice")).status_code == 200
    assert client.delete("/umrs/step-images/demo/one/pin", headers=_headers("alice")).status_code == 200
    assert client.delete("/umrs/step-images/demo/one", headers=_headers("alice")).status_code == 204
    assert s3.delete_calls == []


def test_unauthenticated_call_is_refused(client_setup):
    client, _, _ = client_setup
    anonymous = client.get("/umrs/step-images")
    assert anonymous.status_code == 401
    assert anonymous.headers["x-platform-error-code"] == "verified.unauthorized"


def test_register_route_stores_pending_row_and_repeats_version(client_setup):
    client, _, s3 = client_setup
    row = _create(client)
    assert (
        row["owner"],
        row["status"],
        row["reasons"],
        row["archive_sha256"],
        row["size_bytes"],
        row["pinned"],
    ) == ("alice", "pending", [], "s3-version:version-1", 10, False)
    assert s3.head_calls == [("alice.bucket", "images/demo.tar")]

    again = client.post("/umrs/step-images", json=_body(), headers=_headers("alice"))
    assert again.status_code == 201
    assert again.json()["created_at"] == row["created_at"]


def test_register_route_rejects_unreadable_bucket_and_missing_object(client_setup):
    client, store, _ = client_setup
    denied = client.post("/umrs/step-images", json=_body("bob.bucket"), headers=_headers("alice"))
    assert denied.status_code == 403
    assert denied.headers["x-platform-error-code"] == "files.bucket_denied"
    assert store.list("alice") == []

    missing_body = {**_body(), "key": "images/missing.tar"}
    missing = client.post("/umrs/step-images", json=missing_body, headers=_headers("alice"))
    assert missing.status_code == 404
    assert missing.headers["x-platform-error-code"] == "files.not_found"


def test_register_route_rejects_tag_with_other_bytes(client_setup):
    client, _, s3 = client_setup
    _create(client)
    s3.objects[("alice.bucket", "images/demo.tar")]["VersionId"] = "version-2"
    conflict = client.post("/umrs/step-images", json=_body(), headers=_headers("alice"))
    assert conflict.status_code == 409
    assert conflict.headers["x-platform-error-code"] == "models.conflict"


def test_register_route_distinguishes_null_versioned_objects_by_etag(client_setup):
    client, _, s3 = client_setup
    head = s3.objects[("alice.bucket", "images/demo.tar")]
    head["VersionId"] = "null"
    row = _create(client)
    assert row["archive_sha256"] == "s3-etag:etag-1"

    head["ETag"] = '"etag-2"'
    conflict = client.post("/umrs/step-images", json=_body(), headers=_headers("alice"))
    assert conflict.status_code == 409
    assert conflict.headers["x-platform-error-code"] == "models.conflict"


def test_list_route_returns_only_callers_images(client_setup):
    client, _, _ = client_setup
    _create(client)
    _create(client, "bob", bucket="bob.bucket")
    mine = client.get("/umrs/step-images", headers=_headers("alice"))
    assert mine.status_code == 200
    assert [item["owner"] for item in mine.json()["images"]] == ["alice"]
    bob_images = client.get("/umrs/step-images", headers=_headers("bob")).json()["images"]
    assert [item["owner"] for item in bob_images] == ["bob"]


def test_show_route_returns_reasons_and_hides_foreign_rows(client_setup):
    client, _, _ = client_setup
    _create(client)
    _create(client, "bob", bucket="bob.bucket")
    _create(client, "bob", bucket="bob.bucket", name="other")
    shown = client.get("/umrs/step-images/demo/one", headers=_headers("alice"))
    assert shown.status_code == 200
    assert shown.json()["reasons"] == []
    assert client.get("/umrs/step-images/demo/one", headers=_headers("bob")).status_code == 200
    assert client.get("/umrs/step-images/other/one", headers=_headers("alice")).status_code == 404
    assert client.get("/umrs/step-images/other/one", headers=_headers("bob")).status_code == 200
    assert client.get("/umrs/step-images/demo/missing", headers=_headers("alice")).status_code == 404


def test_pin_route_sets_and_clears_callers_pin(client_setup):
    client, _, _ = client_setup
    _create(client)
    pinned = client.put("/umrs/step-images/demo/one/pin", headers=_headers("alice"))
    assert (pinned.status_code, pinned.json()["pinned"]) == (200, True)
    cleared = client.delete("/umrs/step-images/demo/one/pin", headers=_headers("alice"))
    assert (cleared.status_code, cleared.json()["pinned"]) == (200, False)


def test_delete_route_removes_row_but_leaves_uploaded_object(client_setup):
    client, _, s3 = client_setup
    _create(client)
    removed = client.delete("/umrs/step-images/demo/one", headers=_headers("alice"))
    assert removed.status_code == 204
    assert client.get("/umrs/step-images/demo/one", headers=_headers("alice")).status_code == 404
    assert ("alice.bucket", "images/demo.tar") in s3.objects
    assert s3.delete_calls == []


def test_foreign_image_mutations_return_404(client_setup):
    client, _, _ = client_setup
    _create(client, "bob", bucket="bob.bucket", name="other")
    assert client.delete("/umrs/step-images/other/one", headers=_headers("alice")).status_code == 404
    assert client.put("/umrs/step-images/other/one/pin", headers=_headers("alice")).status_code == 404
    assert client.get("/umrs/step-images/other/one", headers=_headers("bob")).status_code == 200


def test_register_refuses_caps_and_request_owner(client_setup):
    client, store, s3 = client_setup
    store.max_images_per_user = 1
    assert client.post("/umrs/step-images", json=_body(), headers=_headers("alice")).status_code == 201
    cap = client.post(
        "/umrs/step-images", json=_body(name="other"), headers=_headers("alice")
    )
    assert cap.status_code == 429
    assert cap.headers["x-platform-error-code"] == "quota.active_projects_exceeded"
    assert "count cap" in cap.json()["detail"]

    with_owner = {**_body(tag="three"), "owner": "bob"}
    assert client.post("/umrs/step-images", json=with_owner, headers=_headers("alice")).status_code == 422
    assert s3.delete_calls == []
