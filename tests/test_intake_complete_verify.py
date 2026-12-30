"""Wave I-3 (alpha plan 2026-12-20): complete, verify, ingest; the janitor.

``POST /umrs/uploads/manifests/{id}/complete`` on an upload record completes
the S3 multipart upload with the part ETags S3 returned, writes a pending
provenance row, queues ``OBJECT_VERIFY`` with the declared SHA-256 and
answers ``verifying``. The verdict (the provenance row ``OBJECT_VERIFY``
writes) settles the reservation and ingests on ``verified`` (no per-file
``on: ingest`` trigger for a record with a ``batch_id``), or deletes the
object and releases the reservation on ``mismatch``. The janitor expires
idle uploads. Every step is idempotent across repeats and restarts.

Hermetic: the recording S3 stand-in and the fake ledger database of the
wave I-1/I-2 tests (here also holding provenance rows), the in-memory
manifest store, a stub job store and stubbed ingestion/trigger seams.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from test_intake_relay_parts import PART, PARTS, WHOLE, FakeS3, _Config, _sha
from test_intake_upload_record import OWNED, _FakeDb, _headers, _NoBindings
from umrs.api import _intake_janitor as janitor_mod
from umrs.api.disk_ledger import DiskLedger
from umrs.data_catalog import provenance
from umrs.data_catalog.intake_uploads import (
    InMemoryIntakeUploadStore,
    IntakeUploadManifest,
    PgIntakeUploadStore,
)
from umrs.jobs.models import JobStatus, JobType
from umrs.jobs.store import DuplicateJobError, InvalidTransitionError

KEY = "intake/local/root/cam-a/clip.mp4"
FINAL_ETAG = "final-etag-5"
SHA = _sha(WHOLE)


# -- stand-ins ------------------------------------------------------------------------


class S3(FakeS3):
    """FakeS3 plus completion, HEAD and DELETE of whole objects."""

    def __init__(self) -> None:
        super().__init__()
        self.objects: dict[str, dict] = {}
        self.metadata: dict[str, dict] = {}

    def create_multipart_upload(self, *, Bucket, Key, **extra):
        created = super().create_multipart_upload(Bucket=Bucket, Key=Key, **extra)
        self.metadata[created["UploadId"]] = dict(extra.get("Metadata") or {})
        return created

    def complete_multipart_upload(self, *, Bucket, Key, UploadId, MultipartUpload):
        self._maybe_fail("complete")
        named = [(p["PartNumber"], p["ETag"]) for p in MultipartUpload["Parts"]]
        self.calls.append(("complete", Bucket, Key, UploadId, named))
        if UploadId not in self.open:
            raise ClientError({"Error": {"Code": "NoSuchUpload"}}, "CompleteMultipartUpload")
        self.open.discard(UploadId)
        self.objects[Key] = {"ETag": f'"{FINAL_ETAG}"', "Metadata": self.metadata[UploadId]}
        return {"ETag": f'"{FINAL_ETAG}"'}

    def head_object(self, *, Key, **_kw):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return dict(self.objects[Key])

    def delete_object(self, *, Bucket, Key):
        self.calls.append(("delete", Bucket, Key))
        self.objects.pop(Key, None)


class Db(_FakeDb):
    """The I-1 fake ledger database, with provenance rows by version."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: dict[tuple, list] = {}

    def _handlers(self):
        return (
            ("etag) DO UPDATE", self._insert_upload),
            ("INSERT INTO object_provenance", self._insert_row),
            ("UPDATE object_provenance", self._adopt_legacy),
            ("FROM object_provenance", self._select_rows),
            *super()._handlers()[1:],
        )

    def _adopt_legacy(self, params):
        """``provenance.adopt_legacy``: only a legacy row takes the origin."""
        kind, ref, uploader, project, *version = params
        found = self.rows.get(tuple(version))
        if found is not None and found[7] == "legacy":
            merged = {**json.loads(found[8]), **json.loads(ref)}
            found[7:11] = [kind, json.dumps(merged), found[9] or uploader, found[10] or project]
        return []

    def attested_legacy(self, upload: str, key: str = KEY) -> None:
        """What OBJECT_VERIFY writes for an object with no provenance row."""
        values = ["alice-data", key, FINAL_ETAG, len(WHOLE), SHA, "verified", "video/mp4"]
        said = {provenance.UPLOAD_VERDICTS: {upload: "verified"}}
        ref = json.dumps({"verified_by": "object_verify", "reason": None, **said})
        # ... uploader, project_id, execution_id, step, derivative_of
        self.rows[tuple(values[:3])] = [*values, "legacy", ref, None, None, None, None, None]

    def _insert_row(self, params):
        values = list(params[: len(provenance._COLUMNS)])
        self.rows.setdefault(tuple(values[:3]), values)
        return []

    def _insert_upload(self, params):
        """``provenance.record_upload``: a stale mismatch starts over."""
        values = list(params[: len(provenance._COLUMNS)])
        held = self.rows.setdefault(tuple(values[:3]), values)
        if held[5] == "mismatch" and self._of_another_upload(held, values):
            held[:] = values
        return []

    @staticmethod
    def _of_another_upload(held, values) -> bool:
        old, upload = json.loads(held[8]), json.loads(values[8]).get("intake_upload")
        judged = old.get(provenance.UPLOAD_VERDICTS) or {}
        return old.get("intake_upload") != upload and upload not in judged

    def _select_rows(self, params):
        if isinstance(params[0], list):
            requested = set(zip(params[0], params[1], params[2], strict=True))
            wanted = lambda b, k, e: (b, k, e) in requested or (b, k, "") in requested  # noqa: E731
        else:
            wanted = lambda b, k, e: (b, k) == params[:2] and params[2] in ("", e)  # noqa: E731
        return [tuple(row) for ref, row in self.rows.items() if wanted(*ref)]

    def row(self, key: str = KEY) -> dict:
        return dict(
            zip(provenance._COLUMNS, self.rows[("alice-data", key, FINAL_ETAG)], strict=True)
        )

    def verdict(self, state: str, sha256: str = SHA, key: str = KEY, upload: str = "") -> None:
        """What OBJECT_VERIFY writes on the object version's row: the verdict
        on *upload*, by default the one that made the row."""
        found = self.rows[("alice-data", key, FINAL_ETAG)]
        found[4], found[5] = sha256, state
        ref = json.loads(found[8])
        said = ref.setdefault(provenance.UPLOAD_VERDICTS, {})
        said[upload or ref["intake_upload"]] = state
        found[8] = json.dumps(ref)


class Jobs:
    """The durable job store's create/enqueue contract."""

    def __init__(self) -> None:
        self.created: list[tuple] = []
        self.enqueued: list[str] = []
        self.keys: dict[str, str] = {}
        self.status: dict[str, JobStatus] = {}  # of a job that is not queued
        self.down = False

    def create_job(self, *, project_id, user_id, job_type, spec, idempotency_key, **_kw):
        if self.down:
            raise RuntimeError("job store down")
        if idempotency_key in self.keys:
            raise DuplicateJobError(self.keys[idempotency_key])
        job_id = self.keys[idempotency_key] = f"verify-{len(self.created) + 1}"
        self.created.append((job_type, spec, project_id, user_id))
        return job_id

    def get_job_by_idempotency_key(self, _project_id, key):
        job_id = self.keys.get(key)
        status = self.status.get(job_id, JobStatus.QUEUED)
        return job_id and SimpleNamespace(job_id=job_id, status=status)

    def enqueue_job(self, job_id):
        if job_id in self.enqueued:
            raise InvalidTransitionError("queued already")
        self.enqueued.append(job_id)


class Ingest:
    """The ingestion seams of ``trigger_post_upload_ingestion``; a repeat of
    the same object version is a duplicate job, as in the real job store."""

    def __init__(self) -> None:
        self.jobs: list[dict] = []
        self.dispatched: list[dict] = []

    def enqueue(self, *, repeat=False, **kw):
        if repeat:
            return "ingest-again"
        if kw in self.jobs:
            raise DuplicateJobError("ingest-1")
        self.jobs.append(kw)
        return "ingest-1"

    def dispatch(self, **kw):
        self.dispatched.append(kw)


# -- the app ----------------------------------------------------------------------------


@pytest.fixture
def s3() -> S3:
    return S3()


@pytest.fixture
def store() -> InMemoryIntakeUploadStore:
    return InMemoryIntakeUploadStore()


@pytest.fixture
def db() -> Db:
    return Db()


@pytest.fixture
def jobs(monkeypatch) -> Jobs:
    import umrs.api._intake_complete as complete_mod

    found = Jobs()
    monkeypatch.setattr(complete_mod, "job_store", lambda: found)
    return found


@pytest.fixture
def ingest(monkeypatch) -> Ingest:
    import umrs.api.catalog_store as catalog_store
    import umrs.data_catalog.triggers as triggers

    found = Ingest()
    monkeypatch.setattr(triggers, "_enqueue_ingestion_job", found.enqueue)
    monkeypatch.setattr(triggers, "_dispatch_workflow_triggers", found.dispatch)
    monkeypatch.setattr(catalog_store, "get_optional_catalog_meta_store", lambda: None)
    return found


def _site(tmp_path: Path, monkeypatch) -> None:
    from umrs.orchestrator.site_config import reset_site_config

    site = tmp_path / "site.yaml"
    site.write_text("name: intake-test\n", encoding="utf-8")
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(site))
    reset_site_config()


@pytest.fixture
def client(store, s3, db, jobs, ingest, tmp_path, monkeypatch) -> TestClient:
    import umrs.api._intake_record as record_mod
    import umrs.api.intake_uploads as mod
    import umrs.server.step_staging as staging
    from umrs.orchestrator.site_config import reset_site_config
    from umrs.shared.storage import project_storage

    _site(tmp_path, monkeypatch)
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


def _create(client, **overrides) -> str:
    body = {
        "bucket": "alice-data",
        "key": KEY,
        "size": len(WHOLE),
        "sha256_declared": SHA,
        "part_size": PART,
        "content_type": "video/mp4",
        "client_relpath": "cam-a/clip.mp4",
        "root_label": "root",
        **overrides,
    }
    resp = client.post("/umrs/uploads/manifests", json=body, headers=_headers())
    assert resp.status_code == 200, resp.text
    return resp.json()["manifest"]["manifest_id"]


def _send(client, manifest_id: str, numbers=range(1, len(PARTS) + 1)) -> None:
    for n in numbers:
        headers = {**_headers(), "X-Part-SHA256": _sha(PARTS[n - 1])}
        path = f"/umrs/uploads/manifests/{manifest_id}/parts/{n}"
        assert client.put(path, content=PARTS[n - 1], headers=headers).status_code == 200


def _complete(client, manifest_id: str):
    return client.post(f"/umrs/uploads/manifests/{manifest_id}/complete", headers=_headers())


def _uploaded(client, **overrides) -> str:
    """A record with every part sent and completed."""
    manifest_id = _create(client, **overrides)
    _send(client, manifest_id)
    resp = _complete(client, manifest_id)
    assert resp.status_code == 200, resp.text
    return manifest_id


def _pass(store, db, s3, now: float | None = None) -> dict:
    return janitor_mod.run_pass(store, db, _Config(s3), now=now)


# -- complete ---------------------------------------------------------------------------


def test_complete_names_each_part_by_the_etag_s3_returned(client, store, s3):
    manifest_id = _create(client)
    _send(client, manifest_id)
    recorded = store.get(manifest_id).parts_detail
    assert _complete(client, manifest_id).status_code == 200
    named = [(n, f'"{recorded[str(n)]["etag"]}"') for n in range(1, len(PARTS) + 1)]
    assert s3.ops("complete") == [("complete", "alice-data", KEY, "s3-upload-1", named)]
    assert s3.objects[KEY]["Metadata"] == {"upload_manifest_id": manifest_id}


def test_complete_answers_verifying_and_queues_object_verify(client, store, db, jobs, ingest):
    manifest_id = _create(client)
    _send(client, manifest_id)
    body = _complete(client, manifest_id).json()
    assert (body["status"], body["etag"], body["verify_job_id"]) == (
        "verifying",
        FINAL_ETAG,
        "verify-1",
    )
    spec = {"bucket": "alice-data", "key": KEY, "sha256": SHA}
    job_type, sent, _project, user = jobs.created[0]
    assert (job_type, {k: sent[k] for k in spec}, user) == (JobType.OBJECT_VERIFY, spec, "alice")
    assert (jobs.enqueued, store.get(manifest_id).status) == (["verify-1"], "verifying")
    assert db.reserved_by("alice") == len(WHOLE)
    assert ingest.jobs == []


def test_complete_writes_a_pending_local_upload_row(client, db):
    manifest_id = _uploaded(client)
    row = db.row()
    assert (row["sha256"], row["sha256_state"], row["source_kind"]) == (
        None,
        "pending",
        "local_upload",
    )
    assert (row["size"], row["uploader"], row["content_type"]) == (len(WHOLE), "alice", "video/mp4")
    assert '"intake_upload": "' + manifest_id in row["source_ref"]


def test_an_origin_makes_a_source_import_row_with_its_lane(client, db):
    origin = {"kind": "webdav", "source_id": "nc-1", "remote_path": "/cam-a/clip.mp4"}
    _uploaded(client, origin=origin)
    row = db.row()
    assert row["source_kind"] == "source_import"
    for fragment in ('"kind": "webdav"', '"source_id": "nc-1"', '"lane": "client"'):
        assert fragment in row["source_ref"]


ORIGIN_KEYS = ("kind", "source_id", "lane", "remote_path", "remote_version", "remote_checksum")


def test_source_ref_holds_every_origin_key(client, db):
    """Wave S-2: the ADR-131 D-4 shape, null where the origin was silent."""
    manifest_id = _uploaded(client, origin={"kind": "webdav", "remote_path": "/cam-a/c.mp4"})
    ref = json.loads(db.row()["source_ref"])
    assert {key: ref[key] for key in ORIGIN_KEYS} == {
        "kind": "webdav",
        "source_id": None,
        "lane": "client",
        "remote_path": "/cam-a/c.mp4",
        "remote_version": None,
        "remote_checksum": None,
    }
    assert ref["intake_upload"] == manifest_id


def test_a_server_lane_record_takes_nothing_from_its_owner(client, store, db):
    """A record whose origin says ``server`` (only the transfer worker makes
    one) takes no part and no completion from its owner, who could otherwise
    put their own bytes under the server's word (wave S-5). They may abort it."""
    manifest_id = _create(client, origin={"kind": "webdav", "remote_path": "/c.mp4"})
    _send(client, manifest_id)
    manifest = store.get(manifest_id)
    manifest.origin = {**manifest.origin, "lane": "server"}
    store.save(manifest)
    path = f"/umrs/uploads/manifests/{manifest_id}"
    headers = {**_headers(), "X-Part-SHA256": _sha(PARTS[0])}
    refused = client.put(f"{path}/parts/1", content=PARTS[0], headers=headers)
    assert (refused.status_code, _complete(client, manifest_id).status_code) == (409, 409)
    assert db.rows == {}
    assert client.delete(path, headers=_headers()).status_code == 200


def test_a_caller_cannot_make_a_server_lane_record(client, store):
    resp = client.post(
        "/umrs/uploads/manifests",
        json={
            "bucket": "alice-data",
            "key": KEY,
            "size": len(WHOLE),
            "sha256_declared": SHA,
            "origin": {"kind": "webdav", "lane": "server", "remote_path": "/c.mp4"},
        },
        headers=_headers(),
    )
    assert resp.status_code == 403, resp.text
    assert resp.headers["x-platform-error-code"] == "intake.server_lane_refused"
    assert store.list() == []


def test_a_lost_pending_row_still_leaves_the_origin(client, store, s3, db, ingest, monkeypatch):
    """Wave S-2: completion's provenance write is best effort. When it was
    lost, OBJECT_VERIFY attests the object as legacy; the ingest that
    follows the verdict gives that row the record's origin."""
    import umrs.api._intake_complete as complete_mod

    monkeypatch.setattr(complete_mod, "record_best_effort", lambda *_a: False)
    origin = {"kind": "webdav", "source_id": "nc-1", "remote_path": "/cam-a/clip.mp4"}
    manifest_id = _uploaded(client, origin=origin)
    db.attested_legacy(manifest_id)
    _pass(store, db, s3)
    row = db.row()
    assert (store.get(manifest_id).status, row["source_kind"]) == ("verified", "source_import")
    ref = json.loads(row["source_ref"])
    assert {k: ref[k] for k in ("kind", "source_id", "lane", "remote_path")} == {
        **origin,
        "lane": "client",
    }
    assert (ref["verified_by"], ref["intake_upload"], row["uploader"]) == (
        "object_verify",
        manifest_id,
        "alice",
    )
    assert len(ingest.jobs) == 1


def test_a_fault_keeping_the_origin_does_not_strand_a_verified_upload(
    client, store, s3, db, ingest, monkeypatch
):
    """Keeping the origin runs after the settle; a database fault there is
    logged and the verified upload still ingests."""
    import umrs.api._intake_verify as verify_mod

    def broken(_conn, _row):
        raise RuntimeError("database went away")

    monkeypatch.setattr(verify_mod, "adopt_legacy", broken)
    manifest_id = _uploaded(client, origin={"kind": "webdav", "remote_path": "/c.mp4"})
    db.verdict("verified")
    _pass(store, db, s3)
    assert (store.get(manifest_id).status, len(ingest.jobs)) == ("verified", 1)


def test_the_verdict_keeps_the_origin_of_the_pending_row(client, store, s3, db):
    _uploaded(client, origin={"kind": "webdav", "remote_path": "/c.mp4"})
    db.verdict("verified")
    _pass(store, db, s3)
    _pass(store, db, s3)
    assert db.row()["source_kind"] == "source_import"
    assert json.loads(db.row()["source_ref"])["remote_path"] == "/c.mp4"


@pytest.mark.parametrize(("batch_id", "dispatched"), [(None, 1), ("batch-7", 0)])
def test_an_origin_changes_no_batch_or_trigger_rule(
    client, store, s3, db, ingest, batch_id, dispatched
):
    """ADR-131 D-4: batches and on: ingest triggers whatever the origin."""
    overrides = {"batch_id": batch_id} if batch_id else {}
    _uploaded(client, origin={"kind": "webdav", "remote_path": "/c.mp4"}, **overrides)
    db.verdict("verified")
    _pass(store, db, s3)
    assert (len(ingest.jobs), len(ingest.dispatched)) == (1, dispatched)


def test_complete_twice_answers_the_same_state(client, s3, jobs):
    manifest_id = _uploaded(client)
    again = _complete(client, manifest_id)
    assert again.status_code == 200
    assert (again.json()["status"], again.json()["idempotent"]) == ("verifying", True)
    assert (len(s3.ops("complete")), len(jobs.created)) == (1, 1)


def test_complete_with_missing_parts_is_409_listing_them(client, store, s3):
    manifest_id = _create(client)
    _send(client, manifest_id, (1, 2, 4))
    resp = _complete(client, manifest_id)
    assert resp.status_code == 409
    assert resp.json()["detail"]["missing_parts"] == [3, 5]
    assert (s3.ops("complete"), store.get(manifest_id).status) == ([], "uploading")


def test_a_complete_that_stopped_before_its_answer_is_finished_by_a_repeat(client, store, jobs):
    """S3 completed, then the job store failed: the record stays uploading
    (503), and the repeat finds the object by its metadata."""
    manifest_id = _create(client)
    _send(client, manifest_id)
    jobs.down = True
    assert _complete(client, manifest_id).status_code == 503
    assert store.get(manifest_id).status == "uploading"
    jobs.down = False
    resp = _complete(client, manifest_id)
    assert (resp.status_code, resp.json()["status"], resp.json()["etag"]) == (
        200,
        "verifying",
        FINAL_ETAG,
    )


def test_a_completed_record_cannot_be_aborted(client, db):
    manifest_id = _uploaded(client)
    resp = client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert resp.status_code == 409
    assert db.reserved_by("alice") == len(WHOLE)


# -- the verdict ---------------------------------------------------------------------------


def test_verified_settles_once_and_fires_the_trigger(client, store, s3, db, ingest):
    manifest_id = _uploaded(client)
    db.verdict("verified")
    assert _pass(store, db, s3)["verdicts"] == 1
    _pass(store, db, s3)
    assert (
        client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers()).status_code == 200
    )
    assert (db.state.usage, db.state.reservations) == ({"alice": len(WHOLE)}, {})
    assert (store.get(manifest_id).status, store.get(manifest_id).reserved_bytes) == ("verified", 0)
    assert [job["object_etag"] for job in ingest.jobs] == [FINAL_ETAG]
    assert [d["s3_key"] for d in ingest.dispatched] == [KEY]


def test_reading_the_record_takes_up_the_verdict(client, db, ingest):
    manifest_id = _uploaded(client)
    db.verdict("verified")
    state = client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers()).json()
    assert state["manifest"]["status"] == "verified"
    assert len(ingest.dispatched) == 1


def test_a_batch_record_fires_no_per_file_trigger(client, store, s3, db, ingest):
    manifest_id = _uploaded(client, batch_id="batch-7")
    db.verdict("verified")
    _pass(store, db, s3)
    assert store.get(manifest_id).status == "verified"
    assert (len(ingest.jobs), ingest.dispatched) == (1, [])


def test_mismatch_deletes_the_object_and_releases(client, store, s3, db, ingest):
    manifest_id = _uploaded(client)
    db.verdict("mismatch", sha256="c" * 64)
    _pass(store, db, s3)
    assert (s3.ops("delete"), KEY in s3.objects) == ([("delete", "alice-data", KEY)], False)
    assert (db.state.reservations, db.state.usage) == ({}, {})
    assert store.get(manifest_id).status == "mismatch"
    assert db.row()["sha256_state"] == "mismatch"
    assert (ingest.jobs, ingest.dispatched) == ([], [])


def test_a_mismatch_leaves_a_newer_version_in_place(client, store, s3, db):
    manifest_id = _uploaded(client)
    s3.objects[KEY]["ETag"] = '"someone-elses"'
    db.verdict("mismatch", sha256="c" * 64)
    _pass(store, db, s3)
    assert (s3.ops("delete"), store.get(manifest_id).status) == ([], "mismatch")


def test_a_record_replaced_before_its_verdict_ends_and_releases(client, store, s3, db, ingest):
    """No verdict can come for a version that is gone: the record stayed
    ``verifying`` with its bytes reserved for good."""
    manifest_id = _uploaded(client)
    s3.objects[KEY]["ETag"] = '"someone-elses"'
    _pass(store, db, s3)
    assert (store.get(manifest_id).status, db.reserved_by("alice")) == ("aborted", 0)
    assert (s3.ops("delete"), ingest.jobs) == ([], [])


def test_a_record_deleted_before_its_verdict_ends_and_releases(client, store, s3, db, ingest):
    """OBJECT_VERIFY has nothing to read then, so nothing ended the record."""
    manifest_id = _uploaded(client)
    s3.objects.clear()
    _pass(store, db, s3)
    found = store.get(manifest_id)
    assert (found.status, found.reserved_bytes, db.reserved_by("alice")) == ("aborted", 0, 0)
    assert "deleted" in found.error_note
    assert ingest.jobs == []


@pytest.mark.parametrize("code", ["503", "InternalError", "AccessDenied"])
def test_a_store_that_cannot_say_ends_no_record(client, store, s3, db, monkeypatch, code):
    manifest_id = _uploaded(client)

    def head(**_kw):
        raise ClientError({"Error": {"Code": code}}, "HeadObject")

    monkeypatch.setattr(s3, "head_object", head)
    _pass(store, db, s3)
    assert (store.get(manifest_id).status, db.reserved_by("alice")) == ("verifying", len(WHOLE))


def _state(client, manifest_id: str) -> str:
    """As a client polls it: the read takes up a verdict that is there."""
    got = client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    return got.json()["manifest"]["status"]


def test_an_earlier_mismatch_does_not_judge_the_same_bytes_sent_again(
    client, store, s3, db, ingest
):
    """The first upload declared a wrong hash. The second one of the same
    bytes has the same ETag, and so the same provenance row: its first read
    deleted the good object."""
    first = _uploaded(client, sha256_declared="a" * 64)
    db.verdict("mismatch")
    assert (_state(client, first), KEY in s3.objects) == ("mismatch", False)
    second = _uploaded(client)
    assert (_state(client, second), KEY in s3.objects) == ("verifying", True)
    assert (db.row()["sha256_state"], db.row()["sha256"]) == ("pending", None)
    db.verdict("verified", upload=second)
    assert (_state(client, second), len(ingest.jobs)) == ("verified", 1)


def test_a_verdict_on_a_replaced_upload_leaves_the_newer_one_alone(client, store, s3, db):
    """Both are verifying: the earlier upload's verdict is neither the later
    one's, nor a reason to delete its object."""
    first = _uploaded(client, sha256_declared="a" * 64)
    second = _uploaded(client)
    db.verdict("mismatch", upload=first)
    _pass(store, db, s3)
    assert (store.get(first).status, store.get(second).status) == ("mismatch", "verifying")
    assert (KEY in s3.objects, db.reserved_by("alice")) == (True, len(WHOLE))


def test_an_upload_the_same_bytes_replaced_ends(client, store, s3, db):
    first, second = _uploaded(client), _uploaded(client)
    _pass(store, db, s3)
    assert (store.get(first).status, store.get(second).status) == ("aborted", "verifying")


def test_a_repeated_complete_keeps_the_verdict_on_its_own_upload(client, store, s3, db):
    """The job was fast and the first complete stopped before its state move."""
    manifest_id = _uploaded(client, sha256_declared="a" * 64)
    db.verdict("mismatch")
    found = store.get(manifest_id)
    found.status, found.final_etag = "uploading", None
    store.save(found)
    assert _complete(client, manifest_id).status_code == 200
    assert _state(client, manifest_id) == "mismatch"


def test_a_verdict_of_an_older_server_counts_for_the_upload_that_made_the_row(client, db):
    """It wrote the row's state alone."""
    manifest_id = _uploaded(client)
    db.rows[("alice-data", KEY, FINAL_ETAG)][4:6] = [SHA, "verified"]
    assert _state(client, manifest_id) == "verified"


@pytest.mark.parametrize("ended", [JobStatus.FAILED, JobStatus.CANCELLED])
def test_a_verify_job_that_ended_without_a_verdict_is_queued_again(
    client, store, s3, db, jobs, ingest, ended
):
    """The record stayed ``verifying`` with its bytes reserved for good."""
    manifest_id = _uploaded(client)
    for queued in (2, 3):
        jobs.status[jobs.enqueued[-1]] = ended
        _pass(store, db, s3)
        _pass(store, db, s3)  # one open job is enough
        assert (len(jobs.enqueued), _state(client, manifest_id)) == (queued, "verifying")
    jobs.status[jobs.enqueued[-1]] = ended
    _pass(store, db, s3)
    found = store.get(manifest_id)
    assert (found.status, found.reserved_bytes, db.reserved_by("alice")) == ("aborted", 0, 0)
    assert "could not verify" in found.error_note
    assert (KEY in s3.objects, len(jobs.enqueued), ingest.jobs) == (False, 3, [])


def test_a_verify_queued_again_can_still_verify_the_file(client, store, s3, db, jobs, ingest):
    manifest_id = _uploaded(client)
    jobs.status["verify-1"] = JobStatus.FAILED
    _pass(store, db, s3)
    db.verdict("verified")
    _pass(store, db, s3)
    assert (store.get(manifest_id).status, len(ingest.jobs)) == ("verified", 1)


def test_a_verify_job_that_was_never_queued_is_queued(client, store, s3, db, jobs):
    _uploaded(client)
    jobs.status[jobs.enqueued.pop()] = JobStatus.PLANNED
    _pass(store, db, s3)
    assert (jobs.enqueued, len(jobs.created)) == (["verify-1"], 1)


def test_a_lost_accounts_file_waits_until_the_account_is_back(
    client, store, s3, db, jobs, monkeypatch
):
    """Verifying it would start an ingest and workflows in the owner's name."""
    from umrs.admin import account_cascade

    lost = ["account_disabled"]
    monkeypatch.setattr(account_cascade, "standing_now", lambda *_a, **_kw: lost[0])
    manifest_id = _uploaded(client)
    jobs.status["verify-1"] = JobStatus.CANCELLED
    for _ in range(4):
        _pass(store, db, s3)
    assert (store.get(manifest_id).status, len(jobs.created)) == ("verifying", 1)
    lost[0] = None
    _pass(store, db, s3)
    assert (store.get(manifest_id).status, len(jobs.created)) == ("verifying", 2)


def test_records_that_wait_do_not_keep_the_others_from_their_verdict(
    client, store, s3, db, monkeypatch
):
    monkeypatch.setattr(janitor_mod, "BATCH", 1)
    first = _uploaded(client)
    other = KEY.replace("clip", "other")
    second = _uploaded(client, key=other)
    db.verdict("verified")
    monkeypatch.setattr(janitor_mod.verify, "why_gone", lambda *_a: None)
    for _ in range(2):
        _pass(store, db, s3)
    assert [store.get(name).status for name in (first, second)] == ["verified", "verifying"]
    third = _uploaded(client, key=KEY.replace("clip", "third"))
    db.verdict("verified", key=other)
    for _ in range(3):
        _pass(store, db, s3)
    assert [store.get(name).status for name in (second, third)] == ["verified", "verifying"]


def test_no_verdict_yet_leaves_the_record_verifying(client, store, s3, db, ingest):
    manifest_id = _uploaded(client)
    assert _pass(store, db, s3)["verdicts"] == 0
    db.verdict("verified", sha256="d" * 64)  # an older row with other bytes
    _pass(store, db, s3)
    assert (store.get(manifest_id).status, db.reserved_by("alice")) == ("verifying", len(WHOLE))
    assert ingest.jobs == []


def test_a_restart_after_the_settle_settles_once(client, store, s3, db, ingest, monkeypatch):
    """The settle committed, the process stopped before the state move: the
    next pass settles nothing more and fires the trigger once."""
    manifest_id = _uploaded(client)
    db.verdict("verified")
    real = store.transition
    monkeypatch.setattr(store, "transition", lambda *_a, **_kw: 1 / 0)
    _pass(store, db, s3)
    assert store.get(manifest_id).status == "verifying"
    monkeypatch.setattr(store, "transition", real)
    _pass(store, db, s3)
    assert (db.state.usage, db.state.reservations) == ({"alice": len(WHOLE)}, {})
    assert (store.get(manifest_id).status, len(ingest.dispatched)) == ("verified", 1)


# -- the ledger ----------------------------------------------------------------------------


def test_settle_and_release_twice_are_no_ops(db):
    ledger = DiskLedger(db)
    ledger.reserve("alice", reservation_id="ul-1", byte_size=100)
    assert (
        ledger.settle("alice", reservation_id="ul-1", content_hash="h1", byte_size=90)["charged"]
        == 90
    )
    second = ledger.settle("alice", reservation_id="ul-1", content_hash="h2", byte_size=90)
    assert (second["charged"], ledger.usage("alice")) == (0, 90)
    ledger.reserve("alice", reservation_id="ul-2", byte_size=50)
    assert (ledger.release("ul-2"), ledger.release("ul-2")) == (50, 0)
    late = ledger.settle("alice", reservation_id="ul-2", content_hash="h3", byte_size=50)
    assert (late["charged"], ledger.usage("alice")) == (0, 90)


def test_a_charge_counts_open_reservations_and_settle_does_not(db, monkeypatch):
    """The upload lanes ignored bytes an open intake upload held."""
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "100")
    ledger = DiskLedger(db)
    ledger.charge("alice", content_hash="h1", byte_size=30)
    ledger.reserve("alice", reservation_id="ul-1", byte_size=60)
    with pytest.raises(HTTPException) as refused:
        ledger.charge("alice", content_hash="h2", byte_size=11)
    assert "current=90 extra=11 limit=100" in str(refused.value.detail)
    assert ledger.charge("alice", content_hash="h1", byte_size=30)["charged"] == 0
    assert ledger.charge("alice", content_hash="h3", byte_size=10)["usage"] == 40
    ledger.settle("alice", reservation_id="ul-1", content_hash="h4", byte_size=60)
    assert (ledger.usage("alice"), ledger.reserved("alice")) == (100, 0)


# -- the TTL janitor -----------------------------------------------------------------------


def test_the_janitor_expires_an_idle_upload(client, store, s3, db, monkeypatch):
    monkeypatch.setenv(janitor_mod.TTL_ENV, "1")
    manifest_id = _create(client)
    _send(client, manifest_id, (1, 2))
    assert _pass(store, db, s3, now=time.time() + 2 * 3600)["expired"] == 1
    assert s3.ops("abort") == [("abort", "alice-data", KEY, "s3-upload-1")]
    assert (db.state.reservations, store.get(manifest_id).status) == ({}, "expired")
    assert store.get(manifest_id).reserved_bytes == 0
    assert _complete(client, manifest_id).status_code == 409


def test_the_janitor_leaves_an_active_upload(client, store, s3, db):
    manifest_id = _create(client)
    _send(client, manifest_id, (1,))
    assert _pass(store, db, s3, now=time.time() + 71 * 3600)["expired"] == 0
    assert (store.get(manifest_id).status, s3.ops("abort")) == ("uploading", [])


def test_an_upload_s3_forgot_expires_too(client, store, s3, db):
    manifest_id = _create(client)
    _send(client, manifest_id, (1,))
    s3.open.clear()  # the store's lifecycle rule aborted it already
    _pass(store, db, s3, now=time.time() + 73 * 3600)
    assert (store.get(manifest_id).status, db.state.reservations) == ("expired", {})


def test_a_failed_expiry_cleanup_is_finished_by_a_later_pass(client, store, s3, db):
    manifest_id = _create(client)
    _send(client, manifest_id, (1,))
    s3.fail["abort"] = "InternalError"
    _pass(store, db, s3, now=time.time() + 73 * 3600)
    assert (store.get(manifest_id).status, db.reserved_by("alice")) == ("expired", len(WHOLE))
    del s3.fail["abort"]
    assert _pass(store, db, s3)["expired_cleaned"] == 1
    assert (db.state.reservations, store.get(manifest_id).reserved_bytes) == ({}, 0)


def _expired(store, db, name: str, *, at: float, held: int = 0, upload: str | None = None):
    """An expired record last touched at *at*, with *held* bytes reserved."""
    store.create(
        IntakeUploadManifest(
            manifest_id=name,
            project_id="proj-a",
            owner="alice",
            target_key=name,
            target_bucket="alice-data",
            expected_parts=1,
            status="expired",
            reserved_bytes=held,
            created_at=at,
            updated_at=at,
            s3_upload_id=upload,
        )
    )
    if held:
        DiskLedger(db).reserve("alice", reservation_id=name, byte_size=held)


def test_an_old_leftover_is_cleaned_behind_many_newer_expired_records(store, s3, db):
    """The pass read the 100 newest expired records and never saw it."""
    _expired(store, db, "ul-old", at=1.0, held=500)
    for index in range(janitor_mod.BATCH + 1):
        _expired(store, db, f"ul-{index}", at=10.0 + index)
    assert _pass(store, db, s3)["expired_cleaned"] == 1
    assert (db.state.reservations, store.get("ul-old").reserved_bytes) == ({}, 0)


def test_leftovers_that_fail_again_do_not_hold_up_the_others(store, s3, db, monkeypatch):
    monkeypatch.setattr(janitor_mod, "BATCH", 2)
    for index in range(2):
        _expired(store, db, f"ul-bad{index}", at=1.0 + index, held=10, upload="gone-store")
    _expired(store, db, "ul-good", at=5.0, held=500)
    s3.fail["abort"] = "InternalError"
    assert [_pass(store, db, s3)["expired_cleaned"] for _ in range(2)] == [0, 1]
    assert sorted(db.state.reservations) == ["ul-bad0", "ul-bad1"]


def test_the_ttl_falls_back_to_72_hours(monkeypatch):
    for value, hours in (("", 72), ("junk", 72), ("-1", 72), ("0.5", 0.5)):
        monkeypatch.setenv(janitor_mod.TTL_ENV, value)
        assert janitor_mod.ttl_seconds() == hours * 3600


# -- wiring ---------------------------------------------------------------------------------


def test_the_orchestrator_janitor_runs_injected_passes():
    import asyncio

    from umrs.orchestrator.janitor import Janitor, JanitorConfig

    janitor, ran = Janitor(config=JanitorConfig()), []
    janitor.add_periodic_pass("broken", lambda: 1 / 0)
    janitor.add_periodic_pass("intake", lambda: ran.append("intake"))
    asyncio.run(janitor._run_periodic_passes())
    assert ran == ["intake"]


def test_wire_janitor_registers_the_intake_pass(monkeypatch, store, s3, db):
    import umrs.api.intake_uploads as mod

    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(mod, "get_s3_config", lambda: _Config(s3))
    passes: dict = {}
    fake = type("J", (), {"add_periodic_pass": lambda _s, n, w: passes.update({n: w})})()
    janitor_mod.wire_janitor(fake, lambda: db)
    assert passes["intake_uploads"]() == {
        "expired": 0,
        "expired_cleaned": 0,
        "verdicts": 0,
        "reservations_dropped": 0,
    }


# -- schema and stores ----------------------------------------------------------------------


def test_source_import_is_a_provenance_kind_by_migration():
    from umrs import migrations

    sql = next(migrations.MIGRATIONS_DIR.glob("0159_*.sql")).read_text(encoding="utf-8")
    for kind in ("source_import", "local_upload", "nextcloud", "step_output", "legacy"):
        assert f"'{kind}'" in sql
    assert "source_import" in provenance.SOURCE_KINDS


class _Pool:
    def __init__(self) -> None:
        self.calls: list = []

    def getconn(self):
        return self

    def putconn(self, _conn) -> None:
        return None

    def cursor(self):
        pool = self

        class _Cur:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def execute(self, sql, params=()):
                pool.calls.append((" ".join(sql.split()), params))

            def fetchone(self):
                return ("ul-1",)

        return _Cur()

    def commit(self) -> None:
        return None


def test_the_pg_transition_is_one_guarded_update():
    pool = _Pool()
    assert PgIntakeUploadStore(pool).transition("ul-1", "uploading", status="expired") is True
    sql, params = pool.calls[0]
    assert sql.endswith("WHERE manifest_id = %s AND status = %s RETURNING manifest_id")
    assert params == ("expired", "ul-1", "uploading")
    with pytest.raises(TypeError):
        PgIntakeUploadStore(pool).transition("ul-1", "uploading", owner="mallory")
