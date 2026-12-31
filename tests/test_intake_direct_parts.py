"""A5d (ADR-128 D-2): part capabilities of a ``mode: direct`` intake upload.

``POST /umrs/uploads/manifests/{id}/parts/{n}/capability`` answers one
presigned ``UploadPart`` URL: bucket, key, the multipart upload the server
created, the part number and the part's exact size are signed, for the
client address of the site file, for 30 to 900 seconds. The client gets URLs,
never a credential, and no URL is logged. Completion stays the server's: it
lists the parts the store holds and refuses when one is missing or the
stored sizes do not sum to the declared (reserved) size, before anything is
completed, queued or settled; ``OBJECT_VERIFY`` decides ``verified``.

Hermetic: a site file in a scratch directory, the recording S3 stand-in of
the wave I-2/I-3 tests (here also a store that checks a part URL's signature
before it takes the bytes), real SigV4 signing (no network).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from botocore.exceptions import ClientError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_intake_complete_verify import KEY, SHA, Db, Ingest, Jobs
from test_intake_complete_verify import S3 as CompletingS3
from test_intake_relay_parts import PART, PARTS, WHOLE, _sha
from test_intake_upload_record import OWNED, _headers, _NoBindings
from umrs.api import _intake_direct as direct_mod
from umrs.api import _intake_janitor as janitor_mod
from umrs.data_catalog.intake_uploads import InMemoryIntakeUploadStore, IntakeUploadManifest
from umrs.orchestrator.site_config import reset_site_config

ERROR_CODE = "x-platform-error-code"
STORE_SECRET = "store-secret-key"
BOUND_SECRET = "bound-store-secret-key"
REGION = "us-east-1"
SERVER_SIDE = "http://store.internal:8333"
CLIENT_HOST = "store.site-a.example"
ENDPOINT = f"https://{CLIENT_HOST}"
BOUND_BUCKET = "alice-data-output"
UPLOAD = "s3-upload-1"
NUMBERS = range(1, len(PARTS) + 1)


def _site_text(endpoint: str | None = ENDPOINT, modes: str = "[relay, direct]") -> str:
    text = f"name: site-a\ndata_transfer:\n  modes_allowed: {modes}\n  default_mode: relay\n"
    return text if endpoint is None else text + f'  client_endpoint: "{endpoint}"\n'


# -- the signature, checked as a store checks it ----------------------------------------


def _signature_is_valid(
    url: str, method: str, length: int | None, secret: str = STORE_SECRET
) -> bool:
    """Whether *url*'s SigV4 query signature is the one for *method* with a
    ``Content-Length`` of *length* (the headers the URL names as signed)."""
    parts = urlsplit(url)
    query = parse_qs(parts.query)
    sent = {"host": parts.netloc, "content-length": str(length)}
    signed = query["X-Amz-SignedHeaders"][0]
    pairs = [p for p in parts.query.split("&") if not p.startswith("X-Amz-Signature=")]
    request = "\n".join(
        [method, parts.path, "&".join(sorted(pairs))]
        + [f"{name}:{sent.get(name, '')}" for name in signed.split(";")]
        + ["", signed, "UNSIGNED-PAYLOAD"]
    )
    scope = query["X-Amz-Credential"][0].split("/", 1)[1]
    to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            query["X-Amz-Date"][0],
            scope,
            hashlib.sha256(request.encode()).hexdigest(),
        ]
    )
    key = f"AWS4{secret}".encode()
    for piece in scope.split("/"):
        key = hmac.new(key, piece.encode(), hashlib.sha256).digest()
    expected = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, query["X-Amz-Signature"][0])


class S3(CompletingS3):
    """The I-3 stand-in, plus ``ListParts`` and a ``PUT`` by presigned URL."""

    def __init__(self) -> None:
        super().__init__()
        self.after_list = None

    @staticmethod
    def etag(n: int, data: bytes) -> str:
        return f'"s3-etag-{n}-{_sha(data)[:8]}"'

    def put_by_url(self, url: str, data: bytes) -> str:
        """What the store does with a part URL: 403 unless the signature is
        the one for ``PUT`` and this body's length, else the part is kept."""
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        if not _signature_is_valid(url, "PUT", len(data)):
            raise ClientError({"Error": {"Code": "SignatureDoesNotMatch"}}, "UploadPart")
        upload_id, number = query["uploadId"][0], int(query["partNumber"][0])
        if upload_id not in self.open:
            raise ClientError({"Error": {"Code": "NoSuchUpload"}}, "UploadPart")
        self.parts[(upload_id, number)] = data
        self.calls.append(("direct_put", parts.path, upload_id, number))
        return self.etag(number, data)

    def _listed(self, upload_id: str, n: int) -> dict:
        data = self.parts[(upload_id, n)]
        return {"PartNumber": n, "ETag": self.etag(n, data), "Size": len(data)}

    def _held_after(self, upload_id: str, marker: int) -> list[int]:
        return sorted(n for (upload, n) in self.parts if upload == upload_id and n > marker)

    def list_parts(self, *, Bucket, Key, UploadId, PartNumberMarker=0, MaxParts=1000):
        self._maybe_fail("list_parts")
        self.calls.append(("list_parts", Bucket, Key, UploadId, PartNumberMarker))
        if UploadId not in self.open:
            raise ClientError({"Error": {"Code": "NoSuchUpload"}}, "ListParts")
        rest = self._held_after(UploadId, PartNumberMarker)
        page = [self._listed(UploadId, n) for n in rest[:MaxParts]]
        if self.after_list:
            self.after_list()
        marker = max(rest[:MaxParts], default=0)
        truncated = len(rest) > MaxParts
        return {"Parts": page, "IsTruncated": truncated, "NextPartNumberMarker": marker}

    def complete_multipart_upload(self, *, Bucket, Key, UploadId, MultipartUpload):
        for part in MultipartUpload["Parts"]:
            held = self.parts.get((UploadId, part["PartNumber"]))
            if UploadId in self.open and (
                held is None or self.etag(part["PartNumber"], held) != part["ETag"]
            ):
                raise ClientError({"Error": {"Code": "InvalidPart"}}, "CompleteMultipartUpload")
        return super().complete_multipart_upload(
            Bucket=Bucket, Key=Key, UploadId=UploadId, MultipartUpload=MultipartUpload
        )


class _SiteStore:
    """The site's own store, as the server reaches it."""

    access_key = "store-access-key"
    secret_key = STORE_SECRET
    region = REGION
    endpoint_url = SERVER_SIDE
    presign_endpoint = None
    bucket = "server-default"

    def __init__(self, s3: S3) -> None:
        self._s3 = s3

    def get_client(self) -> S3:
        return self._s3


def _bound_store(s3: S3):
    """A project-bound store (ADR-077), built without a registry."""
    from umrs.shared.storage.project_storage import ProjectS3Config

    store = ProjectS3Config.__new__(ProjectS3Config)
    store.locator = object()
    store.endpoint_url = "https://bound.site-b.example"
    store.presign_endpoint = store.endpoint_url
    store.access_key, store.secret_key, store.region = "bound-key", BOUND_SECRET, REGION
    store.bucket = BOUND_BUCKET
    store.get_client = lambda: s3
    return store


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


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Write the site file a test names; direct with the address until it does."""
    path = tmp_path / "site.yaml"
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))

    def write(text: str) -> None:
        path.write_text(text, encoding="utf-8")
        reset_site_config()

    write(_site_text())
    yield write
    reset_site_config()


@pytest.fixture
def client(store, s3, db, jobs, ingest, site, monkeypatch) -> TestClient:
    import umrs.api._intake_record as record_mod
    import umrs.api.intake_uploads as mod
    import umrs.server.step_staging as staging
    from umrs.api import files as files_mod
    from umrs.shared.storage import project_storage, s3_config

    own, bound = _SiteStore(s3), _bound_store(s3)

    def store_of(bucket, _project_id, default):
        return bound if bucket == BOUND_BUCKET else default

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(1 << 30))
    monkeypatch.setenv("S3_PRESIGN_ENDPOINT", "http://compute-side.internal:8333")
    monkeypatch.setenv("S3_ENDPOINT_URL", SERVER_SIDE)
    monkeypatch.setattr(record_mod, "MIN_PART_SIZE", 16)
    monkeypatch.setattr(mod, "_store", store)
    monkeypatch.setattr(mod, "get_s3_config", lambda: own)
    monkeypatch.setattr(s3_config, "_s3_config", own)
    monkeypatch.setattr(files_mod, "bucket_store", store_of)
    monkeypatch.setattr(staging, "bucket_owned_by", lambda b, u: (b, u) in OWNED)
    project_storage.set_project_storage_resolver(_NoBindings())
    app = FastAPI()
    app.include_router(mod.router)
    app.state.umrs_db_pool = db
    yield TestClient(app)
    project_storage.set_project_storage_resolver(None)


def _path(manifest_id: str, tail: str = "") -> str:
    return f"/umrs/uploads/manifests/{manifest_id}{tail}"


def _create(client, mode: str | None = "direct", **overrides) -> str:
    body = {
        "bucket": "alice-data",
        "key": KEY,
        "size": len(WHOLE),
        "sha256_declared": SHA,
        "part_size": PART,
        "content_type": "video/mp4",
        **({"mode": mode} if mode else {}),
        **overrides,
    }
    resp = client.post("/umrs/uploads/manifests", json=body, headers=_headers())
    assert resp.status_code == 200, resp.text
    return resp.json()["manifest"]["manifest_id"]


def _capability(client, manifest_id: str, n: int = 1, user: str = "alice", **kw):
    headers = _headers(user) | kw.pop("headers", {})
    path = _path(manifest_id, f"/parts/{n}/capability") + kw.pop("query", "")
    return client.post(path, headers=headers, **kw)


def _url(client, manifest_id: str, n: int = 1) -> str:
    resp = _capability(client, manifest_id, n)
    assert resp.status_code == 200, resp.text
    return resp.json()["url"]


def _send_direct(client, s3: S3, manifest_id: str, numbers=NUMBERS) -> None:
    for n in numbers:
        s3.put_by_url(_url(client, manifest_id, n), PARTS[n - 1])


def _complete(client, manifest_id: str):
    return client.post(_path(manifest_id, "/complete"), headers=_headers())


def _state(client, manifest_id: str) -> dict:
    resp = client.get(_path(manifest_id), headers=_headers())
    assert resp.status_code == 200, resp.text
    return resp.json()["manifest"]


def _no_url(resp) -> None:
    for marker in ("X-Amz-", "uploadId", CLIENT_HOST, "https://", STORE_SECRET):
        assert marker not in resp.text, resp.text


def _refused(resp, status: int, code: str, s3: S3 | None = None) -> dict:
    assert resp.status_code == status, resp.text
    assert resp.headers[ERROR_CODE] == code
    _no_url(resp)
    if s3 is not None:
        assert s3.calls == []
    return resp.json()["detail"]


# -- what a create with ``mode: direct`` does ---------------------------------------------


def test_a_direct_create_reserves_and_opens_nothing_in_the_store(client, store, s3, db):
    manifest_id = _create(client)
    held = store.get(manifest_id)
    assert (held.mode, held.s3_upload_id, held.reserved_bytes) == ("direct", None, len(WHOLE))
    assert db.state.reservations[manifest_id] == ("alice", len(WHOLE))
    assert s3.calls == []


# -- the capability -------------------------------------------------------------------------


def test_the_capability_is_one_upload_part_url_for_the_client_address(client, store, s3):
    manifest_id = _create(client)
    url = urlsplit(_url(client, manifest_id, 2))
    query = parse_qs(url.query)

    assert (url.scheme, url.netloc, url.path) == ("https", CLIENT_HOST, f"/alice-data/{KEY}")
    assert (query["uploadId"], query["partNumber"]) == ([UPLOAD], ["2"])
    assert query["X-Amz-SignedHeaders"] == ["content-length;host"]
    assert query["X-Amz-Expires"] == ["300"]
    assert _signature_is_valid(url.geturl(), "PUT", PART)
    assert store.get(manifest_id).s3_upload_id == UPLOAD
    assert s3.ops("create") == [("create", "alice-data", KEY, "video/mp4")]


def test_the_answer_names_the_part_and_what_to_send(client):
    manifest_id = _create(client)
    resp = _capability(client, manifest_id, 2)
    body = resp.json()

    assert resp.status_code == 200, resp.text
    assert (body["mode"], body["method"], body["part"]) == ("direct", "PUT", 2)
    assert (body["size_bytes"], body["ttl_sec"]) == (PART, 300)
    assert body["headers"] == {"Content-Length": str(PART)}
    assert body["manifest_id"] == manifest_id
    assert resp.headers["Cache-Control"] == "private, no-store"


def test_the_server_creates_one_multipart_upload_for_all_parts(client, s3):
    manifest_id = _create(client)
    ids = {parse_qs(urlsplit(_url(client, manifest_id, n)).query)["uploadId"][0] for n in NUMBERS}
    assert ids == {UPLOAD}
    assert len(s3.ops("create")) == 1


def test_the_last_part_is_signed_for_the_rest(client):
    manifest_id = _create(client)
    body = _capability(client, manifest_id, len(PARTS)).json()
    assert body["size_bytes"] == len(PARTS[-1])
    assert _signature_is_valid(body["url"], "PUT", len(PARTS[-1]))
    assert not _signature_is_valid(body["url"], "PUT", PART)


@pytest.mark.parametrize("method", ["GET", "DELETE", "POST", "HEAD"])
def test_the_signature_covers_put_only(client, method):
    url = _url(client, _create(client), 2)
    assert _signature_is_valid(url, "PUT", PART)
    assert not _signature_is_valid(url, method, PART)


_OTHER_TARGETS = {
    "another part": ("partNumber=2", "partNumber=3"),
    "another upload": (UPLOAD, "s3-upload-2"),
    "another key": ("clip.mp4", "other.mp4"),
    "another bucket": ("/alice-data/", "/bob-data/"),
    "another host": (CLIENT_HOST, "evil.example"),
    "a longer life": ("Expires=300", "Expires=900"),
}


@pytest.mark.parametrize("swap", _OTHER_TARGETS.values(), ids=_OTHER_TARGETS.keys())
def test_the_signature_covers_this_part_of_this_upload_only(client, swap):
    url = _url(client, _create(client), 2)
    assert swap[0] in url
    assert not _signature_is_valid(url.replace(*swap), "PUT", PART)


@pytest.mark.parametrize("length", [0, PART - 1, PART + 1, 64 << 20, None])
def test_the_signature_covers_the_exact_size(client, length):
    url = _url(client, _create(client), 2)
    assert not _signature_is_valid(url, "PUT", length)
    assert not _signature_is_valid(url, "PUT", PART, secret=BOUND_SECRET)


def test_the_store_refuses_more_bytes_than_the_part_was_signed_for(client, s3):
    manifest_id = _create(client)
    url = _url(client, manifest_id, 1)
    with pytest.raises(ClientError, match="SignatureDoesNotMatch"):
        s3.put_by_url(url, PARTS[0] + b"x")
    assert s3.ops("direct_put") == []


def test_the_client_receives_no_credential(client):
    manifest_id = _create(client)
    resp = _capability(client, manifest_id)
    assert STORE_SECRET not in resp.text
    assert "secret" not in resp.text.lower()
    assert set(resp.json()) == {
        "status",
        "mode",
        "method",
        "url",
        "headers",
        "manifest_id",
        "part",
        "size_bytes",
        "ttl_sec",
        "expires_at",
    }


def test_neither_server_side_address_is_ever_signed_for(client):
    url = _url(client, _create(client))
    assert "internal" not in url
    assert "8333" not in url


_FORGED_HEADERS = [
    {"Host": "evil.example"},
    {"X-Forwarded-Host": "evil.example", "X-Forwarded-Proto": "http"},
    {"Forwarded": "host=evil.example;proto=http"},
    {"Origin": "https://evil.example", "X-Client-Endpoint": "https://evil.example"},
]


@pytest.mark.parametrize("forged", _FORGED_HEADERS)
def test_no_request_header_chooses_the_signed_host(client, forged):
    resp = _capability(client, _create(client), headers=forged)
    assert resp.status_code == 200, resp.text
    assert urlsplit(resp.json()["url"]).netloc == CLIENT_HOST
    assert "evil.example" not in resp.text


@pytest.mark.parametrize(
    "field", ["endpoint", "client_endpoint", "host", "upload_id", "key", "bucket", "size"]
)
def test_no_body_field_chooses_what_is_signed(client, s3, field):
    resp = _capability(client, _create(client), json={field: "https://evil.example"})
    assert resp.status_code == 422, resp.text
    assert s3.calls == []


def test_a_query_parameter_chooses_nothing(client):
    query = "?endpoint=https://evil.example&uploadId=other&partNumber=9&key=x"
    url = urlsplit(_capability(client, _create(client), query=query).json()["url"])
    assert url.netloc == CLIENT_HOST
    assert parse_qs(url.query)["uploadId"] == [UPLOAD]
    assert parse_qs(url.query)["partNumber"] == ["1"]


# -- the lifetime -------------------------------------------------------------------------


@pytest.mark.parametrize("ttl", [-1, 0, 1, 29, 901, 3600, 86400, 2**40])
def test_a_life_outside_30_to_900_seconds_is_refused(client, s3, ttl):
    resp = _capability(client, _create(client), json={"ttl_sec": ttl})
    assert resp.status_code == 422, resp.text
    assert s3.calls == []


@pytest.mark.parametrize("ttl", [30, 900])
def test_the_bounds_of_the_life_are_signed_as_asked(client, ttl):
    body = _capability(client, _create(client), json={"ttl_sec": ttl}).json()
    assert parse_qs(urlsplit(body["url"]).query)["X-Amz-Expires"] == [str(ttl)]
    assert body["ttl_sec"] == ttl
    assert _signature_is_valid(body["url"], "PUT", PART)


# -- who gets one ---------------------------------------------------------------------------


def test_another_owners_upload_reads_as_not_found(client, s3):
    manifest_id = _create(client)
    other = _capability(client, manifest_id, user="bob")
    unknown = _capability(client, "ul-nope", user="bob")
    admin = client.post(
        _path(manifest_id, "/parts/1/capability"), headers=_headers("root", admin=True)
    )

    for resp in (other, unknown, admin):
        _refused(resp, 404, "intake.not_found", s3)
    assert other.json()["detail"].replace(manifest_id, "X") == unknown.json()["detail"].replace(
        "ul-nope", "X"
    )


@pytest.mark.parametrize("n", [0, -1, len(PARTS) + 1, 10000, 10001, 2**40])
def test_a_part_number_outside_the_plan_is_refused(client, s3, n):
    _refused(_capability(client, _create(client), n), 400, "intake.bad_request", s3)


def test_a_relay_record_gets_no_capability(client, s3):
    for mode in (None, "relay"):
        manifest_id = _create(client, mode, key=f"intake/{mode}.bin")
        detail = _refused(_capability(client, manifest_id), 409, "intake.conflict", s3)
        assert (detail["error"], detail["mode"]) == ("not_a_direct_upload", "relay")


def test_a_relay_only_site_refuses_by_name(client, site, s3):
    manifest_id = _create(client)
    site(_site_text(ENDPOINT, modes="[relay]"))
    detail = _refused(_capability(client, manifest_id), 409, "intake.transfer_mode_not_allowed", s3)
    assert detail["modes_allowed"] == ["relay"]
    create = client.post(
        "/umrs/uploads/manifests",
        json={"bucket": "alice-data", "key": "x", "size": 1, "sha256_declared": SHA}
        | {"mode": "direct"},
        headers=_headers(),
    )
    assert create.headers[ERROR_CODE] == "intake.transfer_mode_not_allowed"


def test_a_site_without_the_address_answers_409_and_opens_nothing(client, site, s3):
    manifest_id = _create(client)
    site(_site_text(None))
    detail = _refused(_capability(client, manifest_id), 409, "files.direct_not_configured", s3)
    assert detail["use_mode"] == "relay"


def test_a_bound_store_project_gets_no_capability(client, s3):
    """The site address does not name a project's own store, and the
    registry row's address is never signed for."""
    manifest_id = _create(client, bucket=BOUND_BUCKET)
    resp = _capability(client, manifest_id)
    _refused(resp, 409, "files.direct_not_configured", s3)
    assert "bound.site-b.example" not in resp.text


def test_bound_part_signing_honors_tls_verification(monkeypatch):
    import boto3
    from umrs.shared.storage.project_storage import ProjectS3Config, parse_s3_url
    from umrs.shared.storage.s3_config import S3Config

    signer = MagicMock()
    client_factory = MagicMock(return_value=signer)
    monkeypatch.setattr(boto3, "client", client_factory)
    disabled = ProjectS3Config(
        parse_s3_url(
            f"https://bound-key:{BOUND_SECRET}@bound-store.example/bound-store?verify=false"
        )
    )
    default = ProjectS3Config(
        parse_s3_url(f"https://bound-key:{BOUND_SECRET}@bound-store.example/bound-store")
    )
    monkeypatch.setenv("S3_USE_SSL", "true")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://site-store.example")
    ordinary = S3Config()

    for store in (disabled, default, ordinary):
        assert direct_mod._signing_client(store, store.endpoint_url) is signer

    assert [call.kwargs["verify"] for call in client_factory.call_args_list] == [
        False,
        True,
        True,
    ]


def test_the_transfer_workers_record_gets_no_capability(client, store, s3):
    record = IntakeUploadManifest(
        manifest_id="ul-server",
        project_id="proj-a",
        owner="alice",
        target_key=KEY,
        target_bucket="alice-data",
        expected_parts=1,
        size_declared=PART,
        part_size=PART,
        mode="direct",
        origin={"kind": "webdav", "lane": "server", "remote_path": "/a"},
    )
    store.create(record)
    _refused(_capability(client, "ul-server"), 409, "intake.conflict", s3)


def test_a_legacy_manifest_gets_no_capability(client, s3):
    resp = client.post(
        "/umrs/uploads/manifests",
        json={"target_key": "data/x.bin", "expected_parts": 2},
        headers=_headers(),
    )
    manifest_id = resp.json()["manifest"]["manifest_id"]
    _refused(_capability(client, manifest_id), 409, "intake.conflict", s3)


# -- after abort and expiry -----------------------------------------------------------------


def test_after_abort_no_capability_and_the_old_url_is_dead(client, s3, db):
    manifest_id = _create(client)
    url = _url(client, manifest_id, 1)
    assert client.delete(_path(manifest_id), headers=_headers()).status_code == 200

    assert s3.ops("abort") == [("abort", "alice-data", KEY, UPLOAD)]
    _refused(_capability(client, manifest_id), 409, "intake.conflict")
    assert len(s3.ops("create")) == 1
    with pytest.raises(ClientError, match="NoSuchUpload"):
        s3.put_by_url(url, PARTS[0])
    assert db.state.reservations == {}


def test_after_expiry_no_capability_and_the_old_url_is_dead(client, store, s3, db):
    manifest_id = _create(client)
    url = _url(client, manifest_id, 1)
    later = time.time() + janitor_mod.ttl_seconds() + 60
    assert janitor_mod.run_pass(store, db, _SiteStore(s3), now=later)["expired"] == 1

    assert store.get(manifest_id).status == "expired"
    _refused(_capability(client, manifest_id), 409, "intake.conflict")
    with pytest.raises(ClientError, match="NoSuchUpload"):
        s3.put_by_url(url, PARTS[0])
    assert db.state.reservations == {}


def test_a_capability_counts_as_activity_for_the_ttl(client, store, s3, db):
    """Direct parts never touch the record; asking for a URL does."""
    manifest_id = _create(client)
    _url(client, manifest_id, 1)
    store.get(manifest_id).updated_at = time.time() - janitor_mod.ttl_seconds() - 60
    _url(client, manifest_id, 2)
    assert janitor_mod.run_pass(store, db, _SiteStore(s3))["expired"] == 0
    assert store.get(manifest_id).status == "uploading"


def test_an_abort_that_wins_while_signing_gets_no_url(client, store, monkeypatch):
    manifest_id = _create(client)
    real = direct_mod.sign_part

    def abort_then_sign(*args):
        store.transition(manifest_id, "uploading", status="aborted")
        return real(*args)

    monkeypatch.setattr(direct_mod, "sign_part", abort_then_sign)
    _refused(_capability(client, manifest_id), 409, "intake.conflict")


def test_a_completed_upload_gets_no_capability(client, s3):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    assert _complete(client, manifest_id).status_code == 200
    _refused(_capability(client, manifest_id), 409, "intake.conflict")


# -- completion stays the server's ----------------------------------------------------------


def test_complete_lists_the_parts_itself(client, store, s3, db, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    assert store.get(manifest_id).parts_detail == {}

    resp = _complete(client, manifest_id)
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "verifying"
    _no_url(resp)
    named = [(n, S3.etag(n, PARTS[n - 1])) for n in NUMBERS]
    assert s3.ops("complete") == [("complete", "alice-data", KEY, UPLOAD, named)]
    assert s3.ops("list_parts")[0][:4] == ("list_parts", "alice-data", KEY, UPLOAD)


def test_object_verify_decides_verified_and_settles(client, s3, db, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    assert _complete(client, manifest_id).status_code == 200
    assert jobs.created[0][1]["sha256"] == SHA
    assert _state(client, manifest_id)["state"] == "verifying"
    assert db.state.reservations[manifest_id] == ("alice", len(WHOLE))

    db.verdict("verified")
    assert _state(client, manifest_id)["state"] == "verified"
    assert db.state.reservations == {}
    assert db.state.usage["alice"] == len(WHOLE)


def test_a_mismatch_verdict_is_not_verified(client, s3, db):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    assert _complete(client, manifest_id).status_code == 200
    db.verdict("mismatch", sha256="f" * 64)
    assert _state(client, manifest_id)["state"] == "mismatch"
    assert db.state.reservations == {}
    assert db.state.usage.get("alice", 0) == 0
    assert ("delete", "alice-data", KEY) in s3.calls


def _nothing_completed(client, s3, db, jobs, manifest_id: str) -> None:
    assert s3.ops("complete") == []
    assert jobs.created == []
    assert db.rows == {}
    assert db.state.reservations[manifest_id] == ("alice", len(WHOLE))
    assert db.state.usage.get("alice", 0) == 0
    assert _state(client, manifest_id)["state"] == "uploading"


def test_more_bytes_than_reserved_are_refused_before_settle(client, s3, db, jobs):
    """A store that did not hold a part to its signed size: the sum decides."""
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    s3.parts[(UPLOAD, 2)] = b"\x02" * (PART * 50)

    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict")
    assert detail["error"] == "stored_size_mismatch"
    assert detail["exceeds_reservation"] is True
    assert (detail["declared_bytes"], detail["stored_bytes"]) == (
        len(WHOLE),
        len(WHOLE) + PART * 49,
    )
    _nothing_completed(client, s3, db, jobs, manifest_id)


def test_fewer_bytes_than_declared_are_refused(client, s3, db, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    s3.parts[(UPLOAD, len(PARTS))] = b"\x05"

    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict")
    assert (detail["error"], detail["exceeds_reservation"]) == ("stored_size_mismatch", False)
    _nothing_completed(client, s3, db, jobs, manifest_id)


def test_a_wrong_part_can_be_sent_again_and_then_completes(client, s3):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    s3.parts[(UPLOAD, 2)] = b"\x02" * (PART + 1)
    assert _complete(client, manifest_id).status_code == 409
    _send_direct(client, s3, manifest_id, [2])
    assert _complete(client, manifest_id).json()["status"] == "verifying"


def test_a_missing_part_is_named_from_the_stores_list(client, s3, db, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id, [1, 3])
    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict")
    assert detail["missing_parts"] == [2, 4, 5]
    _nothing_completed(client, s3, db, jobs, manifest_id)


def test_complete_before_any_capability_names_every_part(client, s3, db, jobs):
    manifest_id = _create(client)
    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict", s3)
    assert detail["missing_parts"] == list(NUMBERS)


def test_a_part_beyond_the_plan_is_refused(client, s3, db, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    s3.parts[(UPLOAD, len(PARTS) + 1)] = b""
    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict")
    assert (detail["error"], detail["parts"]) == ("unexpected_parts", [len(PARTS) + 1])
    _nothing_completed(client, s3, db, jobs, manifest_id)


def test_a_store_that_reports_no_size_is_a_mismatch(client, s3, db, jobs, monkeypatch):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    listed = s3.list_parts

    def without_sizes(**kw):
        page = listed(**kw)
        page["Parts"] = [{k: v for k, v in p.items() if k != "Size"} for p in page["Parts"]]
        return page

    monkeypatch.setattr(s3, "list_parts", without_sizes)
    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict")
    assert detail["error"] == "stored_size_mismatch"
    _nothing_completed(client, s3, db, jobs, manifest_id)


def test_a_part_replaced_after_the_listing_is_refused_by_the_store(client, s3, db, jobs):
    """A URL still alive while complete runs: the listed ETag no longer
    names the part, so the store refuses the completion."""
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    url = _url(client, manifest_id, 2)
    s3.after_list = lambda: s3.put_by_url(url, b"\xff" * PART)

    detail = _refused(_complete(client, manifest_id), 409, "intake.conflict")
    assert (detail["error"], detail["code"]) == ("parts_refused", "InvalidPart")
    assert jobs.created == []
    assert db.state.reservations[manifest_id] == ("alice", len(WHOLE))


def test_a_url_is_dead_once_the_upload_is_completed(client, s3):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    url = _url(client, manifest_id, 1)
    assert _complete(client, manifest_id).status_code == 200
    with pytest.raises(ClientError, match="NoSuchUpload"):
        s3.put_by_url(url, PARTS[0])


def test_a_repeated_complete_after_a_lost_answer_finishes(client, s3, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    jobs.down = True
    assert _complete(client, manifest_id).status_code == 503
    jobs.down = False

    resp = _complete(client, manifest_id)
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "verifying"
    assert len(s3.ops("complete")) == 1
    assert _complete(client, manifest_id).json()["idempotent"] is True


def test_a_store_that_does_not_list_is_503_and_changes_nothing(client, s3, db, jobs):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    s3.fail["list_parts"] = "InternalError"
    _refused(_complete(client, manifest_id), 503, "intake.store_unavailable")
    _nothing_completed(client, s3, db, jobs, manifest_id)


def test_another_owner_cannot_complete(client, s3):
    manifest_id = _create(client)
    _send_direct(client, s3, manifest_id)
    resp = client.post(_path(manifest_id, "/complete"), headers=_headers("bob"))
    _refused(resp, 404, "intake.not_found")
    assert s3.ops("complete") == []


def test_relay_parts_of_a_direct_record_complete_from_the_stores_list(client, s3):
    """The relay is the fallback a direct record keeps (no address, a client
    that cannot reach the store); the store's list covers both kinds."""
    manifest_id = _create(client)
    headers = {**_headers(), "X-Part-SHA256": _sha(PARTS[0])}
    put = client.put(_path(manifest_id, "/parts/1"), content=PARTS[0], headers=headers)
    assert put.status_code == 200, put.text
    _send_direct(client, s3, manifest_id, list(NUMBERS)[1:])
    assert _complete(client, manifest_id).json()["status"] == "verifying"


def test_a_relay_record_still_completes_from_its_recorded_parts(client, s3):
    manifest_id = _create(client, None)
    for n in NUMBERS:
        headers = {**_headers(), "X-Part-SHA256": _sha(PARTS[n - 1])}
        client.put(_path(manifest_id, f"/parts/{n}"), content=PARTS[n - 1], headers=headers)
    assert _complete(client, manifest_id).json()["status"] == "verifying"
    assert s3.ops("list_parts") == []


def test_every_page_of_the_stores_list_is_read(s3, monkeypatch):
    monkeypatch.setattr(direct_mod, "_LIST_PAGE", 2)
    s3.open.add(UPLOAD)
    for n in NUMBERS:
        s3.parts[(UPLOAD, n)] = PARTS[n - 1]
    record = IntakeUploadManifest(
        manifest_id="ul-pages",
        project_id="proj-a",
        target_key=KEY,
        target_bucket="alice-data",
        expected_parts=len(PARTS),
        size_declared=len(WHOLE),
        s3_upload_id=UPLOAD,
        mode="direct",
    )
    listed = direct_mod.parts_to_complete(s3, record)
    assert [part["PartNumber"] for part in listed] == list(NUMBERS)
    assert [call[4] for call in s3.ops("list_parts")] == [0, 2, 4]


# -- the URL is not written anywhere ------------------------------------------------------


@pytest.fixture
def logged(client, s3, caplog) -> tuple[str, str]:
    """One capability's URL and everything logged from create to complete,
    at DEBUG, where the signing library writes what it signs."""
    with caplog.at_level(logging.DEBUG):
        manifest_id = _create(client)
        url = _url(client, manifest_id, 1)
        _send_direct(client, s3, manifest_id)
        assert _complete(client, manifest_id).status_code == 200
    records = [repr(vars(record)) for record in caplog.records]
    return url, caplog.text + "".join(records)


def test_the_url_reaches_no_log_at_any_level(logged):
    url, text = logged
    assert "Issued a part capability" in text
    assert parse_qs(urlsplit(url).query)["X-Amz-Signature"][0] not in text
    assert url not in text
    assert STORE_SECRET not in text


@pytest.mark.parametrize(
    "part", ["X-Amz-Signature", "X-Amz-Credential", "CanonicalRequest", "StringToSign"]
)
def test_no_part_of_the_signed_request_is_logged(logged, part):
    assert part not in logged[1]


def test_no_url_is_stored_on_the_record_or_in_another_answer(client, store, s3):
    manifest_id = _create(client)
    url = _url(client, manifest_id, 1)
    signature = parse_qs(urlsplit(url).query)["X-Amz-Signature"][0]
    assert signature not in repr(vars(store.get(manifest_id)))
    answers = [
        client.get("/umrs/uploads/manifests", headers=_headers()),
        client.get(_path(manifest_id), headers=_headers()),
        _complete(client, manifest_id),
        client.delete(_path(manifest_id), headers=_headers()),
    ]
    for resp in answers:
        _no_url(resp)
