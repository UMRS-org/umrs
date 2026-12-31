"""Wave I-4 (alpha plan 2026-12-20): ``POST /umrs/uploads/lookup``.

The r4 CLI (``r4 intake tree --lookup``, ``push``) and r4-web
(``lookupUploads``) send ``{bucket, root_label, batch_id, items: [{rel_path,
size, sha256}]}`` and read one of four states per item under ``items``. The
route did not exist before this wave (404).

Hermetic: in-memory record store, a fake provenance database that counts its
queries, a fake bucket-ownership rule.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.data_catalog.intake_uploads import (
    STATUS_ABORTED,
    STATUS_UPLOADING,
    STATUS_VERIFYING,
    InMemoryIntakeUploadStore,
    IntakeUploadManifest,
)

MIB = 1 << 20
SHA = "a" * 64
OTHER_SHA = "b" * 64
ERROR_HEADER = "x-platform-error-code"
OWNED = {
    ("alice-data", "alice"),
    ("bob-data", "bob"),
    ("shared-data", "alice"),
    ("shared-data", "bob"),
}
URL = "/umrs/uploads/lookup"


# -- fakes ------------------------------------------------------------------------------


class _Cursor:
    def __init__(self, db: _Provenance) -> None:
        self._db = db
        self._rows: list[tuple] = []

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._db.queries.append(" ".join(sql.split()))
        buckets, keys, etags = params
        requested = set(zip(buckets, keys, etags, strict=True))
        self._rows = [
            r
            for r in self._db.rows
            if (r[0], r[1], r[2]) in requested or (r[0], r[1], "") in requested
        ]

    def fetchall(self) -> list[tuple]:
        return self._rows


class _Provenance:
    """A pool whose one connection answers ``object_provenance`` SELECTs."""

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.queries: list[str] = []

    def getconn(self) -> _Provenance:
        return self

    def putconn(self, _conn) -> None:
        return None

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def rollback(self) -> None:
        return None

    def add(self, bucket, key, sha256, size, state="verified", kind="local_upload"):
        self.rows.insert(
            0,
            # ... execution_id, step, derivative_of (alpha M-2)
            (bucket, key, "etag-1", size, sha256, state, None, kind, "{}", "x", "p", None, None, None),
        )


class _CountingStore(InMemoryIntakeUploadStore):
    def __init__(self) -> None:
        super().__init__()
        self.lists = 0

    def list(self, **kwargs: Any) -> list[IntakeUploadManifest]:
        self.lists += 1
        return super().list(**kwargs)


@pytest.fixture
def db() -> _Provenance:
    return _Provenance()


@pytest.fixture
def store() -> _CountingStore:
    return _CountingStore()


@pytest.fixture
def client(store, db, monkeypatch) -> TestClient:
    import umrs.api.intake_uploads as mod
    import umrs.server.step_staging as staging

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(staging, "bucket_owned_by", lambda b, u: (b, u) in OWNED)
    app = FastAPI()
    app.include_router(mod.router)
    app.state.umrs_db_pool = db
    return TestClient(app)


def _headers(user: str = "alice") -> dict[str, str]:
    return {"X-User-ID": user, "X-Project-ID": "proj-a", "X-Verified-Project-ID": "proj-a"}


def _item(rel_path: str = "cam-a/clip.mp4", size: int = 10, sha256: str = SHA) -> dict:
    return {"rel_path": rel_path, "size": size, "sha256": sha256}


def _lookup(client, items, user="alice", **body):
    payload = {"bucket": "alice-data", "root_label": "root", "batch_id": None, "items": items}
    payload.update(body)
    return client.post(URL, json=payload, headers=_headers(user))


def _states(resp) -> list[str]:
    assert resp.status_code == 200, resp.text
    return [item["state"] for item in resp.json()["items"]]


def _key(rel_path: str = "cam-a/clip.mp4", root: str = "root") -> str:
    return f"intake/local/{root}/{rel_path}"


def _record(store, rel_path="cam-a/clip.mp4", **fields) -> IntakeUploadManifest:
    values = {
        "manifest_id": f"ul-{len(store.list(limit=10000)) + 1}",
        "project_id": "proj-a",
        "owner": "alice",
        "target_bucket": "alice-data",
        "target_key": _key(rel_path),
        "expected_parts": 3,
        "received_parts": [2],
        "size_declared": 10,
        "sha256_declared": SHA,
        "part_size": 4,
        "status": STATUS_UPLOADING,
    }
    values.update(fields)
    manifest = IntakeUploadManifest(**values)
    store.create(manifest)
    store.lists = 0
    return manifest


# -- the four states ----------------------------------------------------------------------


def test_present_verified_for_the_same_bytes(client, db):
    db.add("alice-data", _key(), SHA, 10)
    resp = _lookup(client, [_item()])
    assert _states(resp) == ["present_verified"]
    item = resp.json()["items"][0]
    assert (item["rel_path"], item["key"], item["size"], item["sha256"]) == (
        "cam-a/clip.mp4",
        _key(),
        10,
        SHA,
    )


@pytest.mark.parametrize(("sha256", "size"), [(OTHER_SHA, 10), (SHA, 11)])
def test_present_changed_for_another_hash_or_size(client, db, sha256, size):
    db.add("alice-data", _key(), sha256, size)
    resp = _lookup(client, [_item()])
    assert _states(resp) == ["present_changed"]
    assert resp.json()["items"][0]["current_size"] == size


def test_in_progress_carries_what_a_resume_needs(client, store):
    manifest = _record(store)
    resp = _lookup(client, [_item()])
    assert _states(resp) == ["in_progress"]
    item = resp.json()["items"][0]
    assert (item["manifest_id"], item["received_parts"], item["missing_parts"]) == (
        manifest.manifest_id,
        [2],
        [1, 3],
    )


def test_absent_when_nothing_is_known(client):
    assert _states(_lookup(client, [_item()])) == ["absent"]


def test_states_keep_the_request_order(client, db, store):
    db.add("alice-data", _key("v.mp4"), SHA, 10)
    db.add("alice-data", _key("c.mp4"), OTHER_SHA, 10)
    _record(store, "p.mp4")
    items = [_item(name) for name in ("a.mp4", "p.mp4", "c.mp4", "v.mp4")]
    assert _states(_lookup(client, items)) == [
        "absent",
        "in_progress",
        "present_changed",
        "present_verified",
    ]


# -- edges of the states --------------------------------------------------------------------


def test_a_verifying_record_is_in_progress(client, db, store):
    db.add("alice-data", _key(), None, 10, state="pending")
    _record(store, status=STATUS_VERIFYING, received_parts=[1, 2, 3])
    assert _states(_lookup(client, [_item()])) == ["in_progress"]


def test_verified_bytes_win_over_an_open_record(client, db, store):
    db.add("alice-data", _key(), SHA, 10)
    _record(store)
    assert _states(_lookup(client, [_item()])) == ["present_verified"]


def test_a_record_of_other_bytes_or_closed_is_not_in_progress(client, store):
    _record(store, sha256_declared=OTHER_SHA)
    _record(store, status=STATUS_ABORTED)
    assert _states(_lookup(client, [_item()])) == ["absent"]


def test_a_mismatch_row_is_no_object(client, db):
    db.add("alice-data", _key(), OTHER_SHA, 10, state="mismatch")
    assert _states(_lookup(client, [_item()])) == ["absent"]


def test_the_batch_filter_narrows_the_records(client, store):
    _record(store, batch_id="batch-1")
    assert _states(_lookup(client, [_item()], batch_id="batch-1")) == ["in_progress"]
    assert _states(_lookup(client, [_item()], batch_id="batch-2")) == ["absent"]
    assert _states(_lookup(client, [_item()])) == ["in_progress"]


def test_the_root_label_names_the_key(client, db):
    db.add("alice-data", _key(root="cams"), SHA, 10)
    assert _states(_lookup(client, [_item()], root_label="cams")) == ["present_verified"]
    assert _states(_lookup(client, [_item()])) == ["absent"]


def test_no_database_reads_nothing_as_present(client, store):
    client.app.state.umrs_db_pool = None
    _record(store, "p.mp4")
    assert _states(_lookup(client, [_item(), _item("p.mp4")])) == ["absent", "in_progress"]


# -- limits and access -----------------------------------------------------------------------


def test_more_than_1000_items_is_422(client, db, store):
    items = [_item(f"f{n}.mp4") for n in range(1001)]
    assert _lookup(client, items).status_code == 422
    assert (db.queries, store.lists) == ([], 0)
    assert len(_states(_lookup(client, items[:1000]))) == 1000


def test_many_items_cost_one_provenance_query(client, db, store):
    for n in range(0, 50, 5):
        db.add("alice-data", _key(f"f{n}.mp4"), SHA, 10)
    states = _states(_lookup(client, [_item(f"f{n}.mp4") for n in range(50)]))
    assert states.count("present_verified") == 10
    assert len(db.queries) == 1
    assert store.lists == 2  # one per open status, never one per item


def test_a_bucket_the_caller_cannot_read_never_leaks(client, db, store):
    db.add("bob-data", _key(), SHA, 10)
    _record(store, owner="bob", target_bucket="bob-data")
    resp = _lookup(client, [_item()], bucket="bob-data")
    assert (resp.status_code, resp.headers[ERROR_HEADER]) == (403, "files.bucket_denied")
    assert "items" not in resp.text
    assert (db.queries, store.lists) == ([], 0)


def test_another_users_record_in_a_shared_bucket_is_not_in_progress(client, store):
    _record(store, owner="bob", target_bucket="shared-data")
    assert _states(_lookup(client, [_item()], bucket="shared-data")) == ["absent"]
    assert _states(_lookup(client, [_item()], user="bob", bucket="shared-data")) == ["in_progress"]


def test_a_caller_without_a_user_is_refused(client):
    resp = client.post(
        URL,
        json={"bucket": "alice-data", "items": [_item()]},
        headers={"X-Project-ID": "proj-a"},
    )
    assert (resp.status_code, resp.headers[ERROR_HEADER]) == (403, "intake.forbidden")


@pytest.mark.parametrize(
    "item",
    [
        _item("../escape.mp4"),
        _item("/abs.mp4"),
        _item("a/../../b.mp4"),
        _item(sha256="A" * 64),
        _item(size=-1),
    ],
)
def test_a_malformed_item_is_422(client, item):
    assert _lookup(client, [item]).status_code == 422


@pytest.mark.parametrize("root_label", ["a/b", "..", "."])
def test_a_root_label_is_one_segment(client, root_label):
    assert _lookup(client, [_item()], root_label=root_label).status_code == 422
