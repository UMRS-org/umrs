"""Wave I-1 (alpha plan 2026-12-20): the intake upload record.

``POST /umrs/uploads/manifests`` takes the body the r4 and r4-web clients
send, writes only into a bucket the caller owns, answers ``already_present``
for bytes provenance already holds, reserves the declared size in the disk
ledger (decision A6), refuses a transfer mode the site does not allow
(ADR-128 D-2) and keeps an origin (ADR-131 D-4). ``GET``/``DELETE`` are the
owner's; abort releases the reservation.

Hermetic: in-memory manifest store, a fake ledger/provenance database, a
fake site config file, a fake bucket-ownership rule.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.disk_ledger import DiskLedger
from umrs.data_catalog.intake_uploads import (
    InMemoryIntakeUploadStore,
    IntakeUploadManifest,
    PgIntakeUploadStore,
)

MIB = 1 << 20
SHA = "a" * 64
OTHER_SHA = "b" * 64
OWNED = {("alice-data", "alice"), ("alice-data-output", "alice"), ("bob-data", "bob")}
ERROR_HEADER = "x-platform-error-code"


# -- a fake ledger + provenance database ------------------------------------------


class _State:
    def __init__(self) -> None:
        self.usage: dict[str, int] = {}
        self.objects: set[tuple[str, str]] = set()
        self.reservations: dict[str, tuple[str, int]] = {}


class _Cursor:
    def __init__(self, db: _FakeDb) -> None:
        self._db = db
        self._rows: list[tuple] = []
        self.rowcount = 0

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def execute(self, sql: str, params: tuple = ()) -> None:
        self._rows = self._db.run(" ".join(sql.split()), tuple(params or ()))

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    def fetchall(self):
        rows, self._rows = self._rows, []
        return rows


class _FakeDb:
    """psycopg2-shaped: one connection, commit/rollback over a snapshot."""

    def __init__(self) -> None:
        self.state = _State()
        self._committed = copy.deepcopy(self.state)
        self.provenance: list[tuple] = []
        self.returned = 0

    # pool
    def getconn(self) -> _FakeDb:
        return self

    def putconn(self, _conn) -> None:
        self.returned += 1

    # connection
    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self._committed = copy.deepcopy(self.state)

    def rollback(self) -> None:
        self.state = copy.deepcopy(self._committed)

    def run(self, sql: str, params: tuple) -> list[tuple]:
        for marker, handler in self._handlers():
            if marker in sql:
                return handler(params)
        return []

    def _handlers(self):
        return (
            ("FROM object_provenance", lambda _p: list(self.provenance)),
            ("pg_advisory_xact_lock", lambda _p: []),
            ("SELECT bytes_used FROM user_disk_usage", self._usage),
            ("FROM user_disk_reservations WHERE user_id", self._reserved),
            ("INSERT INTO user_disk_reservations", self._reserve),
            ("DELETE FROM user_disk_reservations", self._release),
            ("SELECT 1 FROM user_disk_objects", self._charged),
            ("INSERT INTO user_disk_usage", self._add_usage),
            ("INSERT INTO user_disk_objects", self._add_object),
        )

    def _usage(self, params):
        user = params[0]
        return [(self.state.usage[user],)] if user in self.state.usage else []

    def _reserved(self, params):
        return [(sum(b for u, b in self.state.reservations.values() if u == params[0]),)]

    def _reserve(self, params):
        rid, user, size = params
        self.state.reservations.setdefault(rid, (user, size))
        return []

    def _release(self, params):
        found = self.state.reservations.pop(params[0], None)
        return [(found[1],)] if found else []

    def _charged(self, params):
        return [(1,)] if (params[0], params[1]) in self.state.objects else []

    def _add_usage(self, params):
        user, size, _again = params
        self.state.usage[user] = self.state.usage.get(user, 0) + size
        return []

    def _add_object(self, params):
        self.state.objects.add((params[0], params[1]))
        return []

    def reserved_by(self, user: str) -> int:
        return sum(b for u, b in self.state.reservations.values() if u == user)


def _provenance(bucket, key, sha256, size, state="verified") -> tuple:
    return (
        bucket,
        key,
        "etag-1",
        size,
        sha256,
        state,
        None,
        "local_upload",
        "{}",
        "alice",
        "proj-a",
        None,
        None,
        None,  # derivative_of (alpha M-2)
    )


# -- the app ------------------------------------------------------------------------


class _FakeConfig:
    bucket = "server-default"

    def get_client(self):
        raise AssertionError("I-1 create never touches the store")


class _NoBindings:
    def s3_locator(self, _project_id, **_kwargs):
        return None


@pytest.fixture
def site_yaml(tmp_path: Path, monkeypatch):
    from umrs.orchestrator.site_config import reset_site_config

    path = tmp_path / "site.yaml"
    path.write_text("name: intake-test\n", encoding="utf-8")
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))
    reset_site_config()
    yield path
    reset_site_config()


@pytest.fixture
def db() -> _FakeDb:
    return _FakeDb()


@pytest.fixture
def store() -> InMemoryIntakeUploadStore:
    return InMemoryIntakeUploadStore()


@pytest.fixture
def client(store, db, site_yaml, monkeypatch) -> TestClient:
    import umrs.api.intake_uploads as mod
    import umrs.server.step_staging as staging
    from umrs.shared.storage import project_storage

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(1024 * MIB))
    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(mod, "get_s3_config", _FakeConfig)
    monkeypatch.setattr(staging, "bucket_owned_by", lambda b, u: (b, u) in OWNED)
    project_storage.set_project_storage_resolver(_NoBindings())
    app = FastAPI()
    app.include_router(mod.router)
    app.state.umrs_db_pool = db
    yield TestClient(app)
    project_storage.set_project_storage_resolver(None)


def _headers(user: str = "alice", admin: bool = False) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Project-ID": "proj-a",
        "X-Verified-Project-ID": "proj-a",
        "X-Verified-Is-Admin": "true" if admin else "false",
    }


def _client_body(**overrides) -> dict:
    """The body r4 ``intake_push._create_metadata`` and r4-web
    ``createUploadManifest`` send (parent repo, 2026-12-20)."""
    body = {
        "bucket": "alice-data",
        "key": "intake/local/root/cam-a/clip.mp4",
        "size": 150 * MIB,
        "sha256_declared": SHA,
        "client_relpath": "cam-a/clip.mp4",
        "root_label": "root",
        "client_mtime": 1766200000.5,
    }
    body.update(overrides)
    return body


def _create(client, user: str = "alice", **overrides):
    return client.post(
        "/umrs/uploads/manifests", json=_client_body(**overrides), headers=_headers(user)
    )


# -- create ---------------------------------------------------------------------------


def test_the_clients_create_body_is_accepted(client, db):
    resp = _create(client, batch_id="batch-1")
    assert resp.status_code == 200, resp.text
    manifest = resp.json()["manifest"]
    expected = {
        "bucket": "alice-data",
        "key": "intake/local/root/cam-a/clip.mp4",
        "size": 150 * MIB,
        "sha256_declared": SHA,
        "part_size": 64 * MIB,
        "expected_parts": 3,
        "missing_parts": [1, 2, 3],
        "received_parts": [],
        "status": "uploading",
        "state": "uploading",
        "owner": "alice",
        "mode": "relay",
        "client_relpath": "cam-a/clip.mp4",
        "root_label": "root",
        "batch_id": "batch-1",
        "reserved_bytes": 150 * MIB,
    }
    assert {name: manifest[name] for name in expected} == expected


@pytest.mark.parametrize(
    ("size", "part_size", "status", "parts"),
    [
        (10 * MIB, 1 * MIB, 400, None),  # below 5 MiB with more than one part
        (1000, 1 * MIB, 200, 1),  # a single part may be small
        (0, None, 200, 1),  # an empty file is one part
        (10 * MIB, 5 * MIB, 200, 2),
        (10001 * 5 * MIB, 5 * MIB, 400, None),  # more than 10000 parts
    ],
)
def test_part_size_rules(client, monkeypatch, size, part_size, status, parts):
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "0")  # uncapped
    resp = _create(client, size=size, part_size=part_size)
    assert resp.status_code == status, resp.text
    if parts is not None:
        assert resp.json()["manifest"]["expected_parts"] == parts


def test_part_size_above_64_mib_is_refused(client):
    assert _create(client, part_size=64 * MIB + 1).status_code == 422


def test_a_mixed_or_partial_body_is_refused(client):
    assert _create(client, target_key="x", expected_parts=1).status_code == 422
    body = _client_body()
    del body["sha256_declared"]
    resp = client.post("/umrs/uploads/manifests", json=body, headers=_headers())
    assert resp.status_code == 422


def test_a_bucket_the_caller_cannot_write_is_403_and_nothing_is_kept(client, store, db):
    resp = _create(client, bucket="bob-data")
    assert resp.status_code == 403
    assert resp.headers[ERROR_HEADER] == "files.bucket_denied"
    assert store.list() == []
    assert db.state.reservations == {}


def test_the_server_default_bucket_is_not_an_intake_target(client, store):
    assert _create(client, bucket="server-default").status_code == 403
    assert store.list() == []


def test_protected_prefixes_are_refused(client, store):
    runs = _create(client, bucket="alice-data-output", key="runs/r1/out.bin")
    reviews = _create(client, bucket="alice-data-output", key="reviews/r.json")
    assert (runs.status_code, reviews.status_code) == (403, 403)
    assert reviews.headers[ERROR_HEADER] == "files.prefix_write_denied"
    assert store.list() == []


def test_a_traversal_key_is_refused(client):
    assert _create(client, key="intake/../../etc/passwd").status_code == 400


def test_a_caller_without_a_user_is_refused(client):
    resp = client.post(
        "/umrs/uploads/manifests", json=_client_body(), headers={"X-Project-ID": "proj-a"}
    )
    assert resp.status_code == 403


# -- already present ------------------------------------------------------------------


def test_verified_bytes_answer_already_present_and_no_manifest(client, store, db):
    body = _client_body()
    db.provenance = [_provenance(body["bucket"], body["key"], SHA, body["size"])]
    resp = _create(client)
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["status"] == "already_present"
    assert payload["already_present"] is True
    assert "manifest" not in payload
    assert store.list() == []
    assert db.state.reservations == {}


@pytest.mark.parametrize(
    ("sha256", "size_delta", "state"),
    [(OTHER_SHA, 0, "verified"), (SHA, 1, "verified"), (SHA, 0, "pending")],
)
def test_other_bytes_or_an_unverified_row_still_need_an_upload(
    client, db, sha256, size_delta, state
):
    body = _client_body()
    db.provenance = [
        _provenance(body["bucket"], body["key"], sha256, body["size"] + size_delta, state)
    ]
    resp = _create(client)
    assert resp.status_code == 200
    assert resp.json()["manifest"]["status"] == "uploading"


# -- the reservation (decision A6) ----------------------------------------------------


def test_create_reserves_the_declared_size(client, db):
    _create(client)
    assert db.reserved_by("alice") == 150 * MIB


def test_a_create_over_quota_is_refused_at_create(client, store, db, monkeypatch):
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(100 * MIB))
    resp = _create(client, size=101 * MIB)
    assert resp.status_code == 503
    assert resp.headers[ERROR_HEADER] == "quota.disk_bytes_exceeded"
    assert store.list() == []
    assert db.state.reservations == {}


def test_open_reservations_count_against_the_next_create(client, db, monkeypatch):
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(200 * MIB))
    assert _create(client, size=150 * MIB).status_code == 200
    second = _create(
        client, size=60 * MIB, key="intake/local/root/b.bin", sha256_declared=OTHER_SHA
    )
    assert second.status_code == 503
    assert db.reserved_by("alice") == 150 * MIB


def test_delete_aborts_and_releases_the_reservation(client, db, monkeypatch):
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(200 * MIB))
    manifest_id = _create(client).json()["manifest"]["manifest_id"]
    resp = client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "aborted"
    assert resp.json()["released_bytes"] == 150 * MIB
    assert resp.json()["manifest"]["reserved_bytes"] == 0
    assert db.state.reservations == {}
    # the room is free again, and a second DELETE releases nothing more
    again = client.delete(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers())
    assert again.json()["released_bytes"] == 0
    other = _create(client, size=190 * MIB, key="intake/local/root/c.bin")
    assert other.status_code == 200


def test_a_repeated_create_resumes_without_a_second_reservation(client, db):
    first = _create(client).json()["manifest"]["manifest_id"]
    again = _create(client)
    assert again.json()["resumed"] is True
    assert again.json()["manifest"]["manifest_id"] == first
    assert db.reserved_by("alice") == 150 * MIB


def test_an_unreachable_ledger_refuses_the_create(client, store, db, monkeypatch):
    def broken(*_a, **_kw):
        raise RuntimeError("database down")

    monkeypatch.setattr(DiskLedger, "reserve", broken)
    resp = _create(client)
    assert resp.status_code == 503
    assert resp.headers[ERROR_HEADER] == "quota.unavailable"
    assert store.list() == []


# -- transfer mode (ADR-128 D-2) --------------------------------------------------------


def test_direct_mode_is_refused_on_a_relay_only_site(client, store, db):
    resp = _create(client, mode="direct")
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "intake.transfer_mode_not_allowed"
    assert resp.json()["detail"]["modes_allowed"] == ["relay"]
    assert store.list() == []
    assert db.state.reservations == {}


def test_direct_mode_is_recorded_where_the_site_allows_it(client, site_yaml):
    from umrs.orchestrator.site_config import reset_site_config

    site_yaml.write_text(
        "name: intake-test\ndata_transfer:\n  modes_allowed: [relay, direct]\n"
        "  default_mode: relay\n",
        encoding="utf-8",
    )
    reset_site_config()
    assert _create(client, mode="direct").json()["manifest"]["mode"] == "direct"


def test_relay_is_refused_by_name_on_a_direct_only_site(client, site_yaml):
    from umrs.orchestrator.site_config import reset_site_config

    site_yaml.write_text(
        "name: intake-test\ndata_transfer:\n  modes_allowed: [direct]\n  default_mode: direct\n",
        encoding="utf-8",
    )
    reset_site_config()
    resp = _create(client)
    assert resp.status_code == 409
    assert resp.headers[ERROR_HEADER] == "intake.transfer_mode_not_allowed"


def test_an_unknown_mode_is_422(client):
    assert _create(client, mode="carrier-pigeon").status_code == 422


# -- origin (ADR-131 D-4) -----------------------------------------------------------------


def test_the_origin_is_kept(client, store):
    origin = {
        "kind": "webdav",
        "source_id": "src-1",
        "lane": "client",
        "remote_path": "/projects/cam-a/clip.mp4",
        "remote_version": "v7",
        "remote_checksum": "sha256:" + SHA,
    }
    resp = _create(client, origin=origin)
    assert resp.status_code == 200, resp.text
    assert resp.json()["manifest"]["origin"] == origin
    (kept,) = store.list()
    assert kept.origin == origin


def _origin(**overrides) -> dict:
    return {"kind": "webdav", "remote_path": "/cam-a/clip.mp4", **overrides}


@pytest.mark.parametrize(
    "origin",
    [
        _origin(password="x"),  # unknown key
        _origin(lane="sideways"),
        {"kind": ""},
        {"source_id": "src-1"},  # no kind
        _origin(remote_version="v" * 300),
    ],
)
def test_a_malformed_origin_is_422(client, origin):
    assert _create(client, origin=origin).status_code == 422


@pytest.mark.parametrize(
    "origin",
    [
        {"kind": "webdav"},  # no remote path
        _origin(remote_path=""),
        _origin(remote_path="C:\\data\\clip.mp4"),
        _origin(remote_path="C:/data/clip.mp4"),
        _origin(remote_path="cam-a\\clip.mp4"),
        _origin(remote_path="~/clip.mp4"),
        _origin(remote_path="file:///home/alice/clip.mp4"),
        _origin(remote_path="https://dav.example.org/clip.mp4"),
        _origin(remote_path="/cam-a/../../etc/passwd"),
        _origin(remote_path="./cam-a/clip.mp4"),
        _origin(remote_path="/cam-a/clip\x00.mp4"),
        _origin(remote_path="/" + "a" * 1024),
        _origin(kind="WebDAV"),
        _origin(kind="web dav"),
        _origin(source_id="nc/lab"),
        _origin(source_id="nc lab"),
        _origin(source_id=""),
        _origin(lane="Client"),
        _origin(lane=None),
        _origin(remote_version="v1\nX-Injected: 1"),
        _origin(remote_checksum=""),
    ],
)
def test_an_origin_that_is_not_a_remote_file_is_422_and_nothing_is_kept(client, store, db, origin):
    """Wave S-2: strict origin. Before it, each of these was kept."""
    resp = _create(client, origin=origin)
    assert resp.status_code == 422, resp.text
    assert (store.list(), db.state.reservations) == ([], {})


def test_a_refused_remote_path_says_why(client):
    resp = _create(client, origin=_origin(remote_path="C:\\clip.mp4"))
    assert resp.status_code == 422
    assert "remote_path contains a backslash" in resp.text


@pytest.mark.parametrize(
    "path",
    ["/cam-a/clip.mp4", "cam-a/clip.mp4", "/My Data/clip (1).mp4", "/a/b:c.mp4", "/ü/x.mp4"],
)
def test_a_path_on_the_source_is_accepted(client, path):
    resp = _create(client, origin=_origin(remote_path=path))
    assert resp.status_code == 200, resp.text
    assert resp.json()["manifest"]["origin"]["remote_path"] == path


@pytest.mark.parametrize("admin", [False, True])
def test_a_caller_may_not_claim_the_server_lane(client, store, db, admin):
    """Wave S-4: ``lane: server`` says the site's transfer worker fetched the
    bytes. Before it, any caller's claim was kept and written to provenance."""
    resp = client.post(
        "/umrs/uploads/manifests",
        json=_client_body(origin=_origin(lane="server")),
        headers=_headers("alice", admin=admin),
    )
    assert resp.status_code == 403, resp.text
    assert resp.headers[ERROR_HEADER] == "intake.server_lane_refused"
    detail = resp.json()["detail"]
    assert (detail["error"], detail["lane"]) == ("server_lane_refused", "server")
    assert (store.list(), db.state.reservations) == ([], {})


def test_the_client_lane_is_unchanged(client, store, db):
    """Stated or not, ``client`` creates the record and reserves as before."""
    stated = _create(client, origin=_origin(lane="client"))
    second = {"key": "intake/local/root/b.mp4", "sha256_declared": OTHER_SHA}
    silent = _create(client, origin=_origin(), **second)
    plain = _create(client, key="intake/local/root/c.mp4", sha256_declared="c" * 64)
    assert [r.status_code for r in (stated, silent, plain)] == [200, 200, 200]
    kept = {**_origin(), "lane": "client"}
    assert [r.json()["manifest"]["origin"] for r in (stated, silent)] == [kept, kept]
    assert plain.json()["manifest"].get("origin") is None
    assert len(store.list()) == 3
    assert db.reserved_by("alice") == 3 * 150 * MIB


def test_an_origin_without_a_lane_is_kept_as_client(client, store):
    resp = _create(client, origin=_origin())
    assert resp.status_code == 200, resp.text
    assert resp.json()["manifest"]["origin"] == {**_origin(), "lane": "client"}
    (kept,) = store.list()
    assert kept.origin["lane"] == "client"


def test_the_origin_does_not_enter_deduplication(client, store, db):
    """The same bytes from another origin resume the open record (SHA-256
    and size decide), and verified bytes answer already_present."""
    first = _create(client, origin=_origin(source_id="nc-1")).json()["manifest"]
    again = _create(client, origin=_origin(source_id="nc-2", remote_path="/b.mp4"))
    assert (again.json()["resumed"], len(store.list())) == (True, 1)
    assert again.json()["manifest"]["manifest_id"] == first["manifest_id"]
    body = _client_body()
    db.provenance = [_provenance(body["bucket"], body["key"], SHA, body["size"])]
    present = _create(client, key=body["key"], origin=_origin(source_id="nc-3"))
    assert present.json()["status"] == "already_present"


# -- owner-only reads, list, abort ------------------------------------------------------


def test_another_user_cannot_see_or_abort_the_record(client):
    manifest_id = _create(client).json()["manifest"]["manifest_id"]
    path = f"/umrs/uploads/manifests/{manifest_id}"
    assert client.get(path, headers=_headers("bob")).status_code == 404
    assert client.delete(path, headers=_headers("bob")).status_code == 404
    assert client.post(f"{path}/complete", headers=_headers("bob")).status_code == 404
    assert client.get(path, headers=_headers("alice")).status_code == 200


def test_an_admin_may_read_but_not_abort(client):
    manifest_id = _create(client).json()["manifest"]["manifest_id"]
    path = f"/umrs/uploads/manifests/{manifest_id}"
    admin = _headers("root", admin=True)
    got = client.get(path, headers=admin)
    assert got.status_code == 200
    assert got.json()["manifest"]["part_size"] == 64 * MIB
    assert client.delete(path, headers=admin).status_code == 404


def test_get_returns_the_resume_state(client):
    manifest_id = _create(client).json()["manifest"]["manifest_id"]
    manifest = client.get(f"/umrs/uploads/manifests/{manifest_id}", headers=_headers()).json()[
        "manifest"
    ]
    assert manifest["state"] == "uploading"
    assert manifest["received_parts"] == []
    assert manifest["missing_parts"] == [1, 2, 3]
    assert manifest["part_size"] == 64 * MIB


def test_the_list_shows_the_callers_records_only(client):
    _create(client, key="intake/local/root/a.bin", batch_id="b1")
    _create(client, key="intake/local/root/b.bin", sha256_declared=OTHER_SHA)
    _create(client, user="bob", bucket="bob-data")

    def listed(params, user="alice"):
        resp = client.get("/umrs/uploads/manifests", params=params, headers=_headers(user))
        assert resp.status_code == 200, resp.text
        return sorted(m["key"] for m in resp.json()["manifests"])

    assert listed({}) == ["intake/local/root/a.bin", "intake/local/root/b.bin"]
    assert listed({"batch_id": "b1"}) == ["intake/local/root/a.bin"]
    assert listed({"bucket": "alice-data", "prefix": "intake/local/root/b"}) == [
        "intake/local/root/b.bin"
    ]
    assert listed({"status": "aborted"}) == []
    assert listed({}, user="bob") == ["intake/local/root/cam-a/clip.mp4"]


def test_an_admin_may_list_another_users_records(client):
    _create(client)
    resp = client.get(
        "/umrs/uploads/manifests", params={"owner": "alice"}, headers=_headers("root", True)
    )
    assert len(resp.json()["manifests"]) == 1
    mine = client.get("/umrs/uploads/manifests", params={"owner": "alice"}, headers=_headers("bob"))
    assert mine.json()["manifests"] == []


# -- the disk ledger ------------------------------------------------------------------------


def test_settle_turns_the_reservation_into_a_charge(db, monkeypatch):
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "1000")
    ledger = DiskLedger(db)
    ledger.reserve("alice", reservation_id="ul-1", byte_size=600)
    settled = ledger.settle("alice", reservation_id="ul-1", content_hash="h1", byte_size=590)
    assert settled["charged"] == 590 and settled["released"] == 600
    assert db.state.reservations == {}
    assert ledger.usage("alice") == 590
    # the same bytes again: the reservation goes, nothing more is charged
    ledger.reserve("alice", reservation_id="ul-2", byte_size=300)
    again = ledger.settle("alice", reservation_id="ul-2", content_hash="h1", byte_size=590)
    assert again["charged"] == 0 and ledger.usage("alice") == 590


def test_a_settle_charges_admitted_bytes_over_a_lowered_limit(db, monkeypatch):
    # The reservation admitted the bytes; lowering the limit afterwards must
    # not leave the reservation held for ever (it did before 2026-12-20).
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "1000")
    ledger = DiskLedger(db)
    ledger.reserve("alice", reservation_id="ul-1", byte_size=600)
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", "100")
    settled = ledger.settle("alice", reservation_id="ul-1", content_hash="h1", byte_size=600)
    assert settled["charged"] == 600
    assert db.state.reservations == {}
    assert ledger.usage("alice") == 600


def test_reserve_is_once_per_id_and_release_reports_the_bytes(db):
    ledger = DiskLedger(db)
    ledger.reserve("alice", reservation_id="ul-1", byte_size=10)
    ledger.reserve("alice", reservation_id="ul-1", byte_size=10)
    assert ledger.reserved("alice") == 10
    assert ledger.release("ul-1") == 10
    assert ledger.release("ul-1") == 0


# -- the Postgres store row -------------------------------------------------------------------


class _RowCursor:
    def __init__(self, sink: list) -> None:
        self._sink = sink
        self.rowcount = 1

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def execute(self, sql, params=()):
        self._sink.append((sql, params))

    def fetchone(self):
        return None


class _RowPool:
    def __init__(self) -> None:
        self.calls: list = []

    def getconn(self):
        return self

    def putconn(self, _conn):
        return None

    def cursor(self):
        return _RowCursor(self.calls)

    def commit(self):
        return None


def _sample_record() -> IntakeUploadManifest:
    return IntakeUploadManifest(
        manifest_id="ul-1",
        project_id="proj-a",
        target_key="intake/local/root/a.bin",
        expected_parts=2,
        owner="alice",
        target_bucket="alice-data",
        received_parts=[1],
        size_declared=100,
        sha256_declared=SHA,
        part_size=64 * MIB,
        content_type="video/mp4",
        batch_id="b1",
        mode="relay",
        origin={"kind": "webdav", "lane": "client"},
        reserved_bytes=100,
        client_relpath="a.bin",
        root_label="root",
        client_mtime=1.5,
    )


def test_the_pg_store_inserts_every_record_column():
    record = _sample_record()
    pool = _RowPool()
    PgIntakeUploadStore(pool).create(record)
    sql, params = pool.calls[0]
    columns = [c.strip() for c in sql.split("(", 1)[1].split(")", 1)[0].split(",")]
    inserted = dict(zip(columns, params, strict=True))
    wanted = (
        "size_declared",
        "sha256_declared",
        "part_size",
        "content_type",
        "batch_id",
        "mode",
        "reserved_bytes",
        "client_relpath",
        "root_label",
        "client_mtime",
    )
    assert {c: inserted[c] for c in wanted} == {c: getattr(record, c) for c in wanted}
    assert json.loads(inserted["origin"]) == record.origin


def test_a_pg_row_reads_back_as_the_record():
    from umrs.data_catalog.intake_uploads import _COLUMNS, _manifest_from_row

    record = _sample_record()
    encoded = {"received_parts", "parts_detail", "origin"}
    row = tuple(
        json.dumps(getattr(record, c)) if c in encoded else getattr(record, c) for c in _COLUMNS
    )
    assert _manifest_from_row(row) == record


def test_the_pg_list_filters_by_owner_bucket_and_prefix():
    pool = _RowPool()
    pool.cursor = lambda: _ListCursor(pool.calls)
    PgIntakeUploadStore(pool).list(owner="alice", bucket="alice-data", key_prefix="intake/")
    sql, params = pool.calls[0]
    assert "owner = %s" in sql and "target_bucket = %s" in sql
    assert "left(target_key, length(%s)) = %s" in sql
    assert params == ("alice", "alice-data", "intake/", "intake/", 50)


class _ListCursor(_RowCursor):
    def fetchall(self):
        return []
