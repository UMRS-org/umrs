"""The site's transfer policy on the files routes that hand out store URLs
(ADR-128 D-2).

``POST /umrs/files/presign``, ``/presign/batch`` and
``/download-capability`` answer only where ``site.yaml`` ``data_transfer``
allows ``direct``; without the block the site is relay only. The download
capability is one presigned ``GET`` for one object the caller may read
through ``/umrs/files/download``, refused as the relay refuses it.

Hermetic: a site file in a scratch directory, an in-memory store, real
SigV4 signing (no network), signed identity headers.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import boto3
import pytest
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.orchestrator.site_config import reset_site_config

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "direct-transfer-test-secret"
STORE_SECRET = "store-secret-key"
REGION = "us-east-1"
CLIENT_HOST = "store.site-a.example.test"
ERROR_CODE = "x-platform-error-code"
RELAY_ONLY = "name: site-a\n"
RELAY_NAMED = "name: site-a\ndata_transfer:\n  modes_allowed: [relay]\n"
BOTH = "name: site-a\ndata_transfer:\n  modes_allowed: [relay, direct]\n  default_mode: relay\n"
CAPABILITY = "/umrs/files/download-capability"


def _headers(user: str = "alice", project: str = "proj-a") -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, False),
    }


class _S3:
    """Objects by ``(bucket, key)``; every call is recorded."""

    def __init__(self) -> None:
        self.objects = {
            ("proj-store", "proj-a/data/x.bin"): b"alice-bytes",
            ("proj-store", "proj-b/data/x.bin"): b"other-project",
            ("alice-data", "raw/y.bin"): b"alice-owned",
            ("bob-data", "raw/y.bin"): b"bob-owned",
        }
        self.calls: list[tuple[str, str, str]] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        self.calls.append(("head", Bucket, Key))
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        body = self.objects[(Bucket, Key)]
        return {"ContentLength": len(body), "ETag": '"etag-1"'}

    def get_object(self, Bucket: str, Key: str, **_kw) -> dict:
        self.calls.append(("get", Bucket, Key))
        raise AssertionError("these tests never read a body")


class _Config:
    default_ttl = 3600
    max_ttl = 86400
    presign_endpoint = None
    access_key = "store-access-key"
    secret_key = STORE_SECRET
    region = REGION
    endpoint_url = "http://store.internal:8333"

    def __init__(self, bucket: str, s3: _S3) -> None:
        self.bucket = bucket
        self._s3 = s3

    def get_client(self) -> _S3:
        return self._s3


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write the site file a test names; relay only until it does."""
    path = tmp_path / "site.yaml"
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(path))

    def write(text: str) -> None:
        path.write_text(text, encoding="utf-8")
        reset_site_config()

    write(RELAY_ONLY)
    yield write
    reset_site_config()


@pytest.fixture
def s3() -> _S3:
    return _S3()


@pytest.fixture
def signed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the presign helpers of the legacy routes; record their use."""
    from umrs.api import files as files_mod

    used: list[str] = []

    def fake(kind: str):
        def sign(*_a, **_k) -> str:
            used.append(kind)
            return f"http://store.internal/{kind}"

        return sign

    monkeypatch.setattr(files_mod, "generate_presigned_put", fake("put"))
    monkeypatch.setattr(files_mod, "generate_presigned_get", fake("get"))
    return used


@pytest.fixture
def client(site, s3: _S3, signed, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from umrs.api import files as files_mod
    from umrs.server import step_staging

    owners = {("alice-data", "alice"), ("bob-data", "bob")}
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.delenv("S3_DOWNLOAD_EXTRA_BUCKETS", raising=False)
    monkeypatch.setattr(files_mod, "get_s3_config", lambda: _Config("site-default", s3))
    monkeypatch.setattr(files_mod, "bucket_store", lambda *_a: _Config("site-default", s3))
    monkeypatch.setattr(
        step_staging, "bucket_owned_by", lambda bucket, uid: (bucket, uid) in owners
    )
    app = FastAPI()
    app.include_router(files_mod.router)
    app.dependency_overrides[files_mod.get_project_s3_config] = lambda: _Config("proj-store", s3)
    return TestClient(app)


@pytest.fixture
def client_host(monkeypatch: pytest.MonkeyPatch) -> str:
    """A site that names the store address its clients use."""
    from umrs.api import _direct_download

    monkeypatch.setattr(
        _direct_download, "client_signing_endpoint", lambda _store: f"https://{CLIENT_HOST}"
    )
    return CLIENT_HOST


def _refused_by_policy(resp) -> None:
    assert resp.status_code == 409, resp.text
    assert resp.headers[ERROR_CODE] == "intake.transfer_mode_not_allowed"
    detail = resp.json()["detail"]
    assert detail["mode"] == "direct"
    assert detail["modes_allowed"] == ["relay"]
    assert "url" not in resp.text


def _capability(client: TestClient, key: str = "data/x.bin", **extra):
    user = extra.pop("user", "alice")
    project = extra.pop("project", "proj-a")
    return client.post(CAPABILITY, json={"key": key, **extra}, headers=_headers(user, project))


# -- a relay-only site issues no store URL on any route ---------------------------------


@pytest.mark.parametrize("site_text", [RELAY_ONLY, RELAY_NAMED])
@pytest.mark.parametrize("operation", ["upload", "download"])
def test_presign_is_refused_on_a_relay_only_site(
    client, site, s3, signed, site_text, operation
) -> None:
    site(site_text)
    resp = client.post(
        "/umrs/files/presign",
        json={"operation": operation, "key": "data/x.bin"},
        headers=_headers(),
    )
    _refused_by_policy(resp)
    assert signed == []
    assert s3.calls == []


@pytest.mark.parametrize("site_text", [RELAY_ONLY, RELAY_NAMED])
def test_presign_batch_is_refused_whole_on_a_relay_only_site(
    client, site, signed, site_text
) -> None:
    site(site_text)
    resp = client.post(
        "/umrs/files/presign/batch",
        json={"requests": [{"operation": "download", "key": "data/x.bin"}]},
        headers=_headers(),
    )
    _refused_by_policy(resp)
    assert "results" not in resp.json()
    assert signed == []


@pytest.mark.parametrize("site_text", [RELAY_ONLY, RELAY_NAMED])
def test_download_capability_is_refused_on_a_relay_only_site(
    client, site, s3, client_host, site_text
) -> None:
    site(site_text)
    _refused_by_policy(_capability(client))
    assert s3.calls == []


def test_the_relay_still_answers_on_a_relay_only_site(client, s3) -> None:
    resp = client.head("/umrs/files/download/data/x.bin", headers=_headers())
    assert resp.status_code == 200, resp.text
    assert s3.calls == [("head", "proj-store", "proj-a/data/x.bin")]


def test_an_unauthenticated_caller_gets_no_capability(client, site, client_host, s3) -> None:
    site(BOTH)
    assert client.post(CAPABILITY, json={"key": "data/x.bin"}).status_code == 401
    forged = _headers("alice", "proj-a") | {"X-Verified-Project-ID": "proj-b"}
    assert client.post(CAPABILITY, json={"key": "data/x.bin"}, headers=forged).status_code == 401
    assert s3.calls == []


# -- a site that allows direct ----------------------------------------------------------


def test_presign_answers_where_the_site_allows_direct(client, site, signed) -> None:
    site(BOTH)
    one = client.post(
        "/umrs/files/presign",
        json={"operation": "download", "key": "data/x.bin"},
        headers=_headers(),
    )
    batch = client.post(
        "/umrs/files/presign/batch",
        json={"requests": [{"operation": "upload", "key": "data/new.bin"}]},
        headers=_headers(),
    )
    assert (one.status_code, batch.status_code) == (200, 200), one.text + batch.text
    assert one.json()["method"] == "GET"
    assert [r["method"] for r in batch.json()["results"]] == ["PUT"]
    assert signed == ["get", "put"]


@pytest.fixture
def really_signed(client, site, s3, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The legacy routes on a direct site, signing for real (no network)."""
    from umrs.api import files as files_mod
    from umrs.shared.storage import s3_presign

    monkeypatch.setenv("S3_PRESIGN_ENDPOINT", "")
    monkeypatch.setattr(s3_presign, "_get_presign_endpoint", lambda **_k: "")
    signer = boto3.client(
        "s3",
        endpoint_url="http://store.internal:8333",
        aws_access_key_id="store-access-key",
        aws_secret_access_key=STORE_SECRET,
        region_name=REGION,
        config=BotoConfig(signature_version="s3v4"),
    )

    def with_signer(sign):
        return lambda _s3, *args, **kwargs: sign(signer, *args, **kwargs)

    for name in ("generate_presigned_get", "generate_presigned_put"):
        monkeypatch.setattr(files_mod, name, with_signer(getattr(s3_presign, name)))
    # The metadata branch uses the route's own client rather than a helper.
    monkeypatch.setattr(
        s3, "generate_presigned_url", signer.generate_presigned_url, raising=False
    )
    site(BOTH)
    return client


def _lifetime(answer: dict) -> int:
    """The signed lifetime, after checking the answer states the same one."""
    signed_for = int(parse_qs(urlsplit(answer["url"]).query)["X-Amz-Expires"][0])
    assert answer["ttl_sec"] == signed_for
    stated = answer["expires_at"].removesuffix("Z").removesuffix("+00:00")
    expires = datetime.fromisoformat(stated).replace(tzinfo=timezone.utc)
    left = expires - datetime.now(timezone.utc)
    assert timedelta(seconds=signed_for - 60) < left <= timedelta(seconds=signed_for)
    return signed_for


@pytest.mark.parametrize(
    ("operation", "asked", "given"),
    [
        ("download", None, 900),  # the server's default is 3600
        ("download", 901, 900),
        ("download", 86400, 900),
        ("download", 900, 900),
        ("download", 60, 60),
        ("upload", None, 3600),
        ("upload", 86400, 86400),
    ],
)
def test_a_presigned_download_lives_no_longer_than_a_capability(
    really_signed, operation, asked, given
) -> None:
    item = {"operation": operation, "key": "data/x.bin"}
    if asked is not None:
        item["ttl_sec"] = asked
    one = really_signed.post("/umrs/files/presign", json=item, headers=_headers())
    batch = really_signed.post(
        "/umrs/files/presign/batch", json={"requests": [item]}, headers=_headers()
    )
    assert (one.status_code, batch.status_code) == (200, 200), one.text + batch.text
    assert batch.json()["errors"] == []
    assert _lifetime(one.json()) == given
    assert _lifetime(batch.json()["results"][0]) == given


def test_a_presigned_expiry_is_an_iso_8601_time(really_signed) -> None:
    """It was ``...+00:00Z``, two zones, which a parser refuses."""
    resp = really_signed.post(
        "/umrs/files/presign",
        json={"operation": "download", "key": "data/x.bin"},
        headers=_headers(),
    )
    assert datetime.strptime(resp.json()["expires_at"], "%Y-%m-%dT%H:%M:%SZ")


def test_a_shorter_server_maximum_still_wins(really_signed, monkeypatch) -> None:
    monkeypatch.setattr(_Config, "max_ttl", 120)
    resp = really_signed.post(
        "/umrs/files/presign",
        json={"operation": "download", "key": "data/x.bin", "ttl_sec": 3600},
        headers=_headers(),
    )
    assert _lifetime(resp.json()) == 120


def _assert_no_signed_request_in_log(caplog, *answers) -> None:
    """Check both formatted records and their original logging arguments."""
    captured = [caplog.text]
    captured.extend(repr(vars(record)) for record in caplog.records)
    for answer in answers:
        url = answer["url"]
        signature = parse_qs(urlsplit(url).query)["X-Amz-Signature"][0]
        for text in captured:
            assert signature not in text
            assert "CanonicalRequest" not in text
            assert url not in text


def test_presign_download_does_not_log_its_signed_request(really_signed, caplog) -> None:
    caplog.clear()
    with caplog.at_level(logging.DEBUG), caplog.at_level(
        logging.DEBUG, logger="botocore.auth"
    ):
        resp = really_signed.post(
            "/umrs/files/presign",
            json={"operation": "download", "key": "data/x.bin"},
            headers=_headers(),
        )
    assert resp.status_code == 200, resp.text
    assert "Generated presigned download URL" in caplog.text
    _assert_no_signed_request_in_log(caplog, resp.json())


def test_presign_upload_does_not_log_its_signed_request(really_signed, caplog) -> None:
    caplog.clear()
    with caplog.at_level(logging.DEBUG), caplog.at_level(
        logging.DEBUG, logger="botocore.auth"
    ):
        resp = really_signed.post(
            "/umrs/files/presign",
            json={"operation": "upload", "key": "data/new.bin"},
            headers=_headers(),
        )
    assert resp.status_code == 200, resp.text
    _assert_no_signed_request_in_log(caplog, resp.json())


def test_presign_upload_with_metadata_does_not_log_its_signed_request(
    really_signed, caplog
) -> None:
    caplog.clear()
    with caplog.at_level(logging.DEBUG), caplog.at_level(
        logging.DEBUG, logger="botocore.auth"
    ):
        resp = really_signed.post(
            "/umrs/files/presign",
            json={
                "operation": "upload",
                "key": "data/new.bin",
                "metadata": {"owner": "alice"},
            },
            headers=_headers(),
        )
    assert resp.status_code == 200, resp.text
    _assert_no_signed_request_in_log(caplog, resp.json())


def test_presign_batch_does_not_log_either_signed_request(really_signed, caplog) -> None:
    caplog.clear()
    with caplog.at_level(logging.DEBUG), caplog.at_level(
        logging.DEBUG, logger="botocore.auth"
    ):
        resp = really_signed.post(
            "/umrs/files/presign/batch",
            json={
                "requests": [
                    {"operation": "download", "key": "data/x.bin"},
                    {"operation": "upload", "key": "data/new.bin"},
                ]
            },
            headers=_headers(),
        )
    assert resp.status_code == 200, resp.text
    answer = resp.json()
    assert answer["errors"] == []
    assert len(answer["results"]) == 2
    _assert_no_signed_request_in_log(caplog, *answer["results"])


def test_botocore_auth_debug_outside_signing_is_still_logged(really_signed, caplog) -> None:
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="botocore.auth"):
        logging.getLogger("botocore.auth").debug("outside signing marker")
    assert "outside signing marker" in caplog.text


def test_no_client_address_means_no_capability(client, site, s3) -> None:
    """Direct is allowed, but the site names no store address for clients."""
    site(BOTH)
    resp = _capability(client)
    assert resp.status_code == 409, resp.text
    assert resp.headers[ERROR_CODE] == "files.direct_not_configured"
    assert resp.json()["detail"]["use_mode"] == "relay"
    assert "url" not in resp.json()["detail"]
    assert s3.calls == []


def _signature_is_valid(url: str, method: str) -> bool:
    """Whether *url*'s SigV4 query signature is the one for *method*."""
    parts = urlsplit(url)
    pairs = [p for p in parts.query.split("&") if not p.startswith("X-Amz-Signature=")]
    query = parse_qs(parts.query)
    scope = query["X-Amz-Credential"][0].split("/", 1)[1]
    request = "\n".join(
        [method, parts.path, "&".join(sorted(pairs)), f"host:{parts.netloc}\n", "host"]
        + ["UNSIGNED-PAYLOAD"]
    )
    to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            query["X-Amz-Date"][0],
            scope,
            hashlib.sha256(request.encode()).hexdigest(),
        ]
    )
    key = f"AWS4{STORE_SECRET}".encode()
    for piece in scope.split("/"):
        key = hmac.new(key, piece.encode(), hashlib.sha256).digest()
    expected = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, query["X-Amz-Signature"][0])


@pytest.fixture
def issued(client, site, client_host, caplog):
    """One capability for the caller's own object on a direct site."""
    site(BOTH)
    with caplog.at_level(logging.DEBUG):
        resp = _capability(client)
    assert resp.status_code == 200, resp.text
    return resp


def test_a_capability_names_the_object_and_the_client_host(issued, client_host) -> None:
    body = issued.json()
    url = urlsplit(body["url"])
    where = (url.scheme, url.netloc, url.path)

    assert (body["mode"], body["method"]) == ("direct", "GET")
    assert (body["bucket"], body["key"]) == ("proj-store", "proj-a/data/x.bin")
    assert (body["size"], body["etag"]) == (len(b"alice-bytes"), "etag-1")
    assert where == ("https", client_host, "/proj-store/proj-a/data/x.bin")


def test_a_capability_is_short_lived_and_an_attachment(issued) -> None:
    body = issued.json()
    query = parse_qs(urlsplit(body["url"]).query)

    assert query["X-Amz-Expires"] == ["300"]
    assert body["ttl_sec"] == 300
    assert query["X-Amz-SignedHeaders"] == ["host"]
    assert query["response-content-disposition"] == ['attachment; filename="x.bin"']


@pytest.mark.parametrize("method", ["PUT", "DELETE", "POST", "HEAD"])
def test_a_capability_is_signed_for_get_of_one_key_only(issued, method) -> None:
    url = issued.json()["url"]
    other_key = url.replace("proj-a/data/x.bin", "proj-b/data/x.bin")

    assert _signature_is_valid(url, "GET")
    assert not _signature_is_valid(url, method)
    assert not _signature_is_valid(other_key, "GET")


def test_a_capability_is_not_logged_or_cached_and_carries_no_secret(issued, s3, caplog) -> None:
    assert STORE_SECRET not in issued.text
    assert issued.headers["Cache-Control"] == "private, no-store"
    assert s3.calls == [("head", "proj-store", "proj-a/data/x.bin")]
    assert "X-Amz-Signature" not in caplog.text


def test_a_capability_for_an_owned_bucket_keeps_the_raw_key(client, site, client_host) -> None:
    site(BOTH)
    resp = _capability(client, "raw/y.bin", bucket="alice-data", ttl_sec=60)
    assert resp.status_code == 200, resp.text
    assert urlsplit(resp.json()["url"]).path == "/alice-data/raw/y.bin"
    assert resp.json()["ttl_sec"] == 60


@pytest.mark.parametrize(
    "body",
    [
        {"key": "data/x.bin", "ttl_sec": 901},
        {"key": "data/x.bin", "ttl_sec": 86400},
        {"key": "data/x.bin", "ttl_sec": 0},
        {"key": "data/x.bin", "operation": "upload"},
        {"key": "data/x.bin", "method": "PUT"},
        {"key": ""},
        {"keys": ["data/x.bin", "data/z.bin"]},
        {"key": "data/x.bin", "prefix": "data/"},
    ],
)
def test_a_longer_life_or_another_shape_is_refused(client, site, client_host, s3, body) -> None:
    site(BOTH)
    resp = client.post(CAPABILITY, json=body, headers=_headers())
    assert resp.status_code == 422, resp.text
    assert s3.calls == []


# -- what the relay refuses, the capability refuses the same way ------------------------

_REFUSED = [
    # another user's bucket
    ("raw/y.bin", "bob-data", "alice", "proj-a"),
    # a bucket nobody registered
    ("raw/y.bin", "site-default-other", "alice", "proj-a"),
    # another project's object in the shared project store: re-namespaced, absent
    ("proj-b/data/x.bin", None, "alice", "proj-a"),
    # the caller's own bucket through another user's identity
    ("raw/y.bin", "alice-data", "bob", "proj-b"),
    # traversal, in the project store and in an owned bucket
    ("../proj-b/data/x.bin", None, "alice", "proj-a"),
    ("raw/../../y.bin", "alice-data", "alice", "proj-a"),
    # an absent object
    ("data/absent.bin", None, "alice", "proj-a"),
    ("raw/absent.bin", "alice-data", "alice", "proj-a"),
]


@pytest.mark.parametrize(("key", "bucket", "user", "project"), _REFUSED)
def test_the_capability_refuses_exactly_as_the_relay_does(
    client, site, client_host, key, bucket, user, project
) -> None:
    site(BOTH)
    params = {"bucket": bucket} if bucket else {}
    extra = {"bucket": bucket} if bucket else {}
    path = key.replace("..", "%2E%2E")  # the test client would resolve dot segments
    relay = client.request(
        "HEAD", f"/umrs/files/download/{path}", params=params, headers=_headers(user, project)
    )
    direct = _capability(client, key, user=user, project=project, **extra)

    assert relay.status_code in (400, 403, 404)
    assert direct.status_code == relay.status_code, direct.text
    assert direct.headers[ERROR_CODE] == relay.headers[ERROR_CODE]
    assert "X-Amz-Signature" not in direct.text
