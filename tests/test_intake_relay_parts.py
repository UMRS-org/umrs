"""Wave I-2 (alpha plan 2026-12-20): relay parts into native S3 multipart.

``PUT /umrs/uploads/manifests/{id}/parts/{n}`` with ``X-Part-SHA256`` (the
r4 ``FilesClient.upload_part`` and r4-web ``uploadMissingParts`` request)
streams the part through UMRS into an S3 multipart upload in the record's own
bucket. A wrong hash, an oversize part or a part of the wrong size reaches
neither S3 nor the record; a repeated part is not uploaded twice; the record
keeps the ETag S3 returned; GET shows received and missing parts for resume;
DELETE aborts the S3 upload and releases the reservation. The presign route
is gone and no intake answer carries an object-store URL.

Hermetic: a recording S3 stand-in, the in-memory manifest store and the fake
ledger database of the wave I-1 tests.
"""

from __future__ import annotations

import dataclasses
import hashlib

import pytest
from botocore.exceptions import ClientError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_intake_upload_record import OWNED, SHA, _FakeDb, _headers, _NoBindings
from umrs.data_catalog.intake_uploads import InMemoryIntakeUploadStore

ERROR_HEADER = "x-platform-error-code"
#: A small part size for the tests: the 5 MiB S3 minimum is lowered with it.
PART = 1024
PARTS = [bytes([n]) * PART for n in range(1, 5)] + [b"\x05" * 100]
WHOLE = b"".join(PARTS)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeS3:
    """Records the multipart calls; part bodies are read like boto3 does."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.open: set[str] = set()
        self.parts: dict[tuple[str, int], bytes] = {}
        self.fail: dict[str, str] = {}

    def _maybe_fail(self, op: str) -> None:
        if op in self.fail:
            raise ClientError({"Error": {"Code": self.fail[op]}}, op)

    def create_multipart_upload(self, *, Bucket, Key, **extra):
        self._maybe_fail("create")
        upload_id = f"s3-upload-{len(self.open) + 1}"
        self.open.add(upload_id)
        self.calls.append(("create", Bucket, Key, extra.get("ContentType")))
        return {"UploadId": upload_id, "Bucket": Bucket, "Key": Key}

    def upload_part(self, *, Bucket, Key, UploadId, PartNumber, Body, ContentLength):
        self._maybe_fail("upload_part")
        data = Body.read()
        assert len(data) == ContentLength
        self.parts[(UploadId, PartNumber)] = data
        self.calls.append(("upload_part", Bucket, Key, UploadId, PartNumber))
        return {"ETag": f'"s3-etag-{PartNumber}-{_sha(data)[:8]}"'}

    def abort_multipart_upload(self, *, Bucket, Key, UploadId):
        self._maybe_fail("abort")
        self.calls.append(("abort", Bucket, Key, UploadId))
        if UploadId not in self.open:
            raise ClientError({"Error": {"Code": "NoSuchUpload"}}, "AbortMultipartUpload")
        self.open.discard(UploadId)

    def ops(self, name: str) -> list[tuple]:
        return [call for call in self.calls if call[0] == name]


class _Config:
    bucket = "server-default"

    def __init__(self, s3: FakeS3) -> None:
        self._s3 = s3

    def get_client(self) -> FakeS3:
        return self._s3


@pytest.fixture
def s3() -> FakeS3:
    return FakeS3()


@pytest.fixture
def store() -> InMemoryIntakeUploadStore:
    return InMemoryIntakeUploadStore()


@pytest.fixture
def db() -> _FakeDb:
    return _FakeDb()


@pytest.fixture
def client(store, s3, db, tmp_path, monkeypatch) -> TestClient:
    import umrs.api._intake_record as record_mod
    import umrs.api.intake_uploads as mod
    import umrs.server.step_staging as staging
    from umrs.orchestrator.site_config import reset_site_config
    from umrs.shared.storage import project_storage

    site = tmp_path / "site.yaml"
    site.write_text("name: intake-test\n", encoding="utf-8")
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(site))
    reset_site_config()
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(1 << 30))
    monkeypatch.setattr(record_mod, "MIN_PART_SIZE", 16)
    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(mod, "get_s3_config", lambda: _Config(s3))
    monkeypatch.setattr(staging, "bucket_owned_by", lambda b, u: (b, u) in OWNED)
    project_storage.set_project_storage_resolver(_NoBindings())
    app = FastAPI()
    app.include_router(mod.router)
    app.state.umrs_db_pool = db
    yield TestClient(app)
    project_storage.set_project_storage_resolver(None)
    reset_site_config()


def _create(client) -> str:
    body = {
        "bucket": "alice-data",
        "key": "intake/local/root/cam-a/clip.mp4",
        "size": len(WHOLE),
        "sha256_declared": _sha(WHOLE),
        "part_size": PART,
        "content_type": "video/mp4",
        "client_relpath": "cam-a/clip.mp4",
        "root_label": "root",
    }
    resp = client.post("/umrs/uploads/manifests", json=body, headers=_headers())
    assert resp.status_code == 200, resp.text
    assert resp.json()["manifest"]["expected_parts"] == len(PARTS)
    return resp.json()["manifest"]["manifest_id"]


def _put(client, manifest_id: str, n: int, data: bytes, sha: str | None = None, user="alice"):
    headers = {**_headers(user), "Content-Type": "application/octet-stream"}
    headers["X-Part-SHA256"] = _sha(data) if sha is None else sha
    return client.put(
        f"/umrs/uploads/manifests/{manifest_id}/parts/{n}", content=data, headers=headers
    )


def _state(client, manifest_id: str) -> dict:
    resp = client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert resp.status_code == 200, resp.text
    return resp.json()["manifest"]


# -- the relay into S3 multipart -------------------------------------------------------


def test_a_part_goes_into_s3_multipart_in_the_records_bucket(client, s3):
    manifest_id = _create(client)
    resp = _put(client, manifest_id, 1, PARTS[0])
    assert resp.status_code == 200, resp.text
    key = "intake/local/root/cam-a/clip.mp4"
    assert s3.ops("create") == [("create", "alice-data", key, "video/mp4")]
    assert s3.ops("upload_part") == [("upload_part", "alice-data", key, "s3-upload-1", 1)]
    assert s3.parts[("s3-upload-1", 1)] == PARTS[0]


def test_the_record_keeps_the_etag_s3_returned_size_and_sha256(client, store):
    manifest_id = _create(client)
    answer = _put(client, manifest_id, 2, PARTS[1]).json()
    detail = _state(client, manifest_id)["parts_detail"]["2"]
    expected_etag = f"s3-etag-2-{_sha(PARTS[1])[:8]}"
    assert (detail["etag"], detail["size_bytes"], detail["sha256"]) == (
        expected_etag,
        PART,
        _sha(PARTS[1]),
    )
    assert answer["etag"] == expected_etag and answer["received_parts"] == [2]
    assert store.get(manifest_id).s3_upload_id == "s3-upload-1"


def _send(client, manifest_id: str, numbers) -> list[int]:
    return [_put(client, manifest_id, n, PARTS[n - 1]).status_code for n in numbers]


def test_a_resume_sends_only_the_missing_parts(client, s3):
    manifest_id = _create(client)
    assert _send(client, manifest_id, (1, 2, 3)) == [200, 200, 200]
    state = _state(client, manifest_id)
    assert (state["received_parts"], state["missing_parts"]) == ([1, 2, 3], [4, 5])
    assert _send(client, manifest_id, state["missing_parts"]) == [200, 200]
    assert _state(client, manifest_id)["missing_parts"] == []
    assert len(s3.ops("create")) == 1
    assert [call[4] for call in s3.ops("upload_part")] == [1, 2, 3, 4, 5]


# -- integrity and limits -----------------------------------------------------------------


def test_a_wrong_part_sha256_is_400_and_nothing_is_recorded(client, s3):
    manifest_id = _create(client)
    resp = _put(client, manifest_id, 1, PARTS[0], sha="0" * 64)
    assert resp.status_code == 400
    assert resp.headers[ERROR_HEADER] == "intake.part_sha256_mismatch"
    assert s3.calls == []
    assert _state(client, manifest_id)["received_parts"] == []


@pytest.mark.parametrize("header", ["", "xyz", SHA[:63]])
def test_a_missing_or_malformed_part_sha256_is_400(client, s3, header):
    manifest_id = _create(client)
    resp = _put(client, manifest_id, 1, PARTS[0], sha=header)
    assert resp.status_code == 400
    assert s3.calls == []


def test_an_oversize_part_is_413(client, s3):
    manifest_id = _create(client)
    big = PARTS[0] + b"!"
    resp = _put(client, manifest_id, 1, big)
    assert resp.status_code == 413
    assert resp.headers[ERROR_HEADER] == "intake.part_too_large"
    assert s3.calls == []


def test_an_oversize_streamed_part_is_413(client, s3):
    """No Content-Length: the stream is cut at the first byte too many."""
    manifest_id = _create(client)
    headers = {**_headers(), "X-Part-SHA256": SHA}
    chunks = iter([PARTS[0], b"more"])
    resp = client.put(
        f"/umrs/uploads/manifests/{manifest_id}/parts/1", content=chunks, headers=headers
    )
    assert resp.status_code == 413
    assert s3.calls == []


@pytest.mark.parametrize(
    ("n", "data"),
    [(1, PARTS[0][:-1]), (3, b"short"), (5, PARTS[4] + b"x"), (5, PARTS[4][:-1])],
)
def test_a_part_of_the_wrong_size_is_400(client, s3, n, data):
    manifest_id = _create(client)
    resp = _put(client, manifest_id, n, data)
    assert resp.status_code == 400
    assert resp.headers[ERROR_HEADER] == "intake.part_size_mismatch"
    assert s3.calls == []


@pytest.mark.parametrize("n", [0, 6, 10001])
def test_a_part_number_outside_the_record_is_400(client, s3, n):
    manifest_id = _create(client)
    assert _put(client, manifest_id, n, PARTS[0]).status_code == 400
    assert s3.calls == []


# -- repeats, owners, states ----------------------------------------------------------------


def test_a_repeated_part_is_answered_without_a_second_upload(client, s3):
    manifest_id = _create(client)
    first = _put(client, manifest_id, 1, PARTS[0]).json()
    again = _put(client, manifest_id, 1, PARTS[0])
    assert again.status_code == 200
    assert again.json()["already_received"] is True
    assert again.json()["etag"] == first["etag"]
    assert len(s3.ops("upload_part")) == 1


def test_the_same_part_with_other_bytes_is_409(client, s3):
    manifest_id = _create(client)
    _put(client, manifest_id, 1, PARTS[0])
    other = bytes([9]) * PART
    resp = _put(client, manifest_id, 1, other)
    assert resp.status_code == 409
    assert len(s3.ops("upload_part")) == 1
    assert _state(client, manifest_id)["parts_detail"]["1"]["sha256"] == _sha(PARTS[0])


def test_only_the_owner_sends_parts(client, s3):
    manifest_id = _create(client)
    assert _put(client, manifest_id, 1, PARTS[0], user="bob").status_code == 404
    admin = {**_headers("root", admin=True), "X-Part-SHA256": _sha(PARTS[0])}
    resp = client.put(
        f"/umrs/uploads/manifests/{manifest_id}/parts/1", content=PARTS[0], headers=admin
    )
    assert resp.status_code == 404
    assert s3.calls == []


def test_an_aborted_record_takes_no_parts(client, s3):
    manifest_id = _create(client)
    client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert _put(client, manifest_id, 1, PARTS[0]).status_code == 409
    assert s3.calls == []


def test_a_store_failure_is_503_and_nothing_is_recorded(client, s3):
    manifest_id = _create(client)
    s3.fail["upload_part"] = "InternalError"
    resp = _put(client, manifest_id, 1, PARTS[0])
    assert resp.status_code == 503
    assert resp.headers[ERROR_HEADER] == "intake.store_unavailable"
    assert _state(client, manifest_id)["received_parts"] == []


def test_a_lost_race_for_the_upload_id_aborts_its_own_upload(client, store, s3):
    from umrs.api._intake_parts import multipart_upload_id

    manifest_id = _create(client)
    stale = dataclasses.replace(store.get(manifest_id))
    assert store.claim_upload_id(manifest_id, "s3-upload-winner") == "s3-upload-winner"
    assert multipart_upload_id(store, stale, s3) == "s3-upload-winner"
    assert s3.ops("abort") == [
        ("abort", "alice-data", "intake/local/root/cam-a/clip.mp4", "s3-upload-1")
    ]


# -- abort ------------------------------------------------------------------------------------


def test_abort_aborts_the_s3_upload_and_releases(client, s3, db):
    manifest_id = _create(client)
    _put(client, manifest_id, 1, PARTS[0])
    resp = client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert resp.status_code == 200, resp.text
    assert resp.json()["released_bytes"] == len(WHOLE)
    assert s3.ops("abort") == [
        ("abort", "alice-data", "intake/local/root/cam-a/clip.mp4", "s3-upload-1")
    ]
    assert s3.open == set()
    assert db.state.reservations == {}


def test_an_abort_the_store_refuses_keeps_the_record(client, s3, db):
    manifest_id = _create(client)
    _put(client, manifest_id, 1, PARTS[0])
    s3.fail["abort"] = "InternalError"
    resp = client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert resp.status_code == 503
    assert _state(client, manifest_id)["status"] == "uploading"
    assert db.reserved_by("alice") == len(WHOLE)


def test_an_abort_before_any_part_touches_no_store(client, s3, db):
    manifest_id = _create(client)
    resp = client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert resp.status_code == 200
    assert s3.calls == []
    assert db.state.reservations == {}


# -- no presign, no URL -------------------------------------------------------------------------


def test_the_presign_route_is_404(client, s3):
    manifest_id = _create(client)
    resp = client.post(f"/umrs/uploads/manifests/{manifest_id}/parts/1/presign", headers=_headers())
    assert resp.status_code == 404
    assert s3.calls == []


def _no_store_url(resp) -> None:
    text = resp.text.lower()
    for marker in ("http://", "https://", "x-amz-", "signature="):
        assert marker not in text, (resp.request.url, resp.text)


def test_no_intake_answer_carries_an_object_store_url(client):
    manifest_id = _create(client)
    path = f"/umrs/uploads/manifests/{manifest_id}"
    answers = [
        client.get("/umrs/uploads/manifests", headers=_headers()),
        client.get(path, headers=_headers()),
        client.post(f"{path}/parts/1/presign", headers=_headers()),
        _put(client, manifest_id, 1, PARTS[0]),
        _put(client, manifest_id, 1, PARTS[0]),
        _put(client, manifest_id, 2, PARTS[1], sha="0" * 64),
        client.delete(path, headers=_headers()),
    ]
    for resp in answers:
        _no_store_url(resp)


# -- the Postgres store ---------------------------------------------------------------------------


class _Cursor:
    def __init__(self, calls: list, row) -> None:
        self._calls, self._row = calls, row

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def execute(self, sql, params=()):
        self._calls.append((" ".join(sql.split()), params))

    def fetchone(self):
        return self._row


class _Pool:
    def __init__(self, row) -> None:
        self.calls: list = []
        self.row = row

    def getconn(self):
        return self

    def putconn(self, _conn):
        return None

    def cursor(self):
        return _Cursor(self.calls, self.row)

    def commit(self):
        return None


def test_the_pg_store_adds_a_part_in_one_guarded_update():
    from umrs.data_catalog.intake_uploads import PgIntakeUploadStore

    pool = _Pool(("ul-1",))
    detail = {"etag": "e", "size_bytes": 3, "sha256": SHA}
    assert PgIntakeUploadStore(pool).record_part("ul-1", 2, detail) is True
    sql, params = pool.calls[0]
    assert "status = 'uploading'" in sql and "NOT (parts_detail ? %s)" in sql
    assert params[0] == "2" and params[2:] == (2, "ul-1", "2")
    pool.row = None
    assert PgIntakeUploadStore(pool).record_part("ul-1", 2, detail) is False


def test_the_pg_store_sets_the_upload_id_once():
    from umrs.data_catalog.intake_uploads import PgIntakeUploadStore

    pool = _Pool(("s3-upload-first",))
    assert PgIntakeUploadStore(pool).claim_upload_id("ul-1", "s3-upload-2") == "s3-upload-first"
    sql, params = pool.calls[0]
    assert "COALESCE(s3_upload_id, %s)" in sql and params == ("s3-upload-2", "ul-1")
