"""``data_transfer.client_endpoint``: the host a download capability is signed
for (ADR-128 D-2).

The site file names the one ``https`` origin its clients use for the site's
own object store. ``POST /umrs/files/download-capability`` signs for that
origin and for nothing a request can send; a project-bound store (ADR-077)
and a site without the setting answer 409 and the client relays.

Hermetic: a site file in a scratch directory, an in-memory store, real
SigV4 signing (no network), signed identity headers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from botocore.exceptions import ClientError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.orchestrator.site_config import load_site_config, reset_site_config

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "client-endpoint-test-secret"
STORE_SECRET = "store-secret-key"
BOUND_SECRET = "bound-store-secret-key"
REGION = "us-east-1"
SERVER_SIDE = "http://store.internal:8333"
CLIENT_HOST = "store.site-a.example"
ENDPOINT = f"https://{CLIENT_HOST}"
ERROR_CODE = "x-platform-error-code"
CAPABILITY = "/umrs/files/download-capability"
SCHEMA = Path(__file__).resolve().parents[1] / "src/umrs/orchestrator/site-config.schema.json"
DIRECT = "name: site-a\ndata_transfer:\n  modes_allowed: [relay, direct]\n  default_mode: relay\n"


def _site_text(endpoint: str | None = ENDPOINT, modes: str = "[relay, direct]") -> str:
    text = f"name: site-a\ndata_transfer:\n  modes_allowed: {modes}\n  default_mode: relay\n"
    return text if endpoint is None else text + f"  client_endpoint: {json.dumps(endpoint)}\n"


# -- the setting, at config load --------------------------------------------------------


def _load(tmp_path: Path, text: str):
    path = tmp_path / "site.yaml"
    path.write_text(text, encoding="utf-8")
    return load_site_config(str(path))


ACCEPTED = [
    "https://store.site-a.example",
    "https://store.site-a.example:8443",
    "https://s3-1.dc2.site-b.example:443",
    "https://8.8.8.8",
    "https://[2001:4860:4860::8888]:8443",
]

REFUSED = {
    "plain http": "http://store.site-a.example",
    "no scheme": "store.site-a.example",
    "another scheme": "s3://store.site-a.example",
    "private address 10/8": "https://10.0.0.5",
    "private address 192.168/16": "https://192.168.1.20:9000",
    "private address 172.16/12": "https://172.16.0.9",
    "loopback": "https://127.0.0.1",
    "metadata address": "https://169.254.169.254",
    "unspecified": "https://0.0.0.0",
    "carrier-grade NAT": "https://100.64.0.1",
    "loopback v6": "https://[::1]",
    "unique local v6": "https://[fd00::1]:8443",
    "mapped private v6": "https://[::ffff:10.0.0.5]",
    "decimal address": "https://2130706433",
    "short address": "https://127.1",
    "hex address": "https://0x7f.1",
    "localhost": "https://localhost",
    "a localhost name": "https://store.localhost",
    "one label": "https://store",
    "trailing slash": "https://store.site-a.example/",
    "a path": "https://store.site-a.example/bucket",
    "a path after a port": "https://store.site-a.example:8443/x",
    "a query": "https://store.site-a.example?x=1",
    "a fragment": "https://store.site-a.example#x",
    "a user": "https://user@store.site-a.example",
    "a user and password": "https://user:pw@store.site-a.example",
    "a host hidden behind a user": "https://store.site-a.example@other.example",
    "upper-case host": "https://Store.Site-A.example",
    "upper-case scheme": "HTTPS://store.site-a.example",
    "international name": "https://st\u00f6re.site-a.example",
    "cyrillic look-alike": "https://st\u043ere.site-a.example",
    "fullwidth look-alike": "https://store\uff0esite-a.example",
    "punycode look-alike": "https://xn--stre-55d.site-a.example",
    "backslash": "https://store.site-a.example\\@other.example",
    "encoded": "https://store.site-a.example%2f",
    "wildcard": "https://*.site-a.example",
    "two hosts": "https://store.site-a.example,other.example",
    "trailing dot": "https://store.site-a.example.",
    "empty port": "https://store.site-a.example:",
    "port zero": "https://store.site-a.example:0",
    "port too large": "https://store.site-a.example:65536",
    "port not a number": "https://store.site-a.example:https",
    "surrounding space": " https://store.site-a.example",
    "a line break": "https://store.site-a.example\nother.example",
    "empty": "",
}


@pytest.mark.parametrize("endpoint", ACCEPTED)
def test_an_https_origin_is_kept_as_written(tmp_path, endpoint) -> None:
    cfg = _load(tmp_path, _site_text(endpoint))
    assert cfg.data_transfer.client_endpoint == endpoint


@pytest.mark.parametrize("endpoint", REFUSED.values(), ids=REFUSED.keys())
def test_anything_else_refuses_to_load_by_name(tmp_path, endpoint) -> None:
    with pytest.raises(ValueError, match=r"^site\.yaml data_transfer\.client_endpoint "):
        _load(tmp_path, _site_text(endpoint))


@pytest.mark.parametrize("value", ["[https://store.site-a.example]", "443", "true", "{a: b}"])
def test_a_value_that_is_not_text_refuses_to_load(tmp_path, value) -> None:
    text = _site_text(None) + f"  client_endpoint: {value}\n"
    with pytest.raises(ValueError, match=r"^site\.yaml data_transfer\.client_endpoint "):
        _load(tmp_path, text)


def test_direct_without_an_address_still_loads(tmp_path) -> None:
    cfg = _load(tmp_path, _site_text(None))
    assert cfg.data_transfer.allows("direct")
    assert cfg.data_transfer.client_endpoint is None
    assert _load(tmp_path, "name: site-a\n").data_transfer.client_endpoint is None
    null = _load(tmp_path, _site_text(None) + "  client_endpoint: null\n")
    assert null.data_transfer.client_endpoint is None


def test_the_schema_reads_the_setting_as_the_loader_does() -> None:
    rule = json.loads(SCHEMA.read_text())["$defs"]["data_transfer"]["properties"]["client_endpoint"]
    pattern = re.compile(rule["pattern"])
    assert rule["type"] == "string"
    assert all(pattern.search(value) for value in ACCEPTED)
    shape = ["plain http", "a path", "trailing slash", "a user", "upper-case host", "a query"]
    assert not any(pattern.search(REFUSED[name]) for name in shape)


# -- the route --------------------------------------------------------------------------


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
            ("bound-store", "proj-bound/data/x.bin"): b"bound-bytes",
            ("alice-data", "raw/y.bin"): b"alice-owned",
            ("bob-data", "raw/y.bin"): b"bob-owned",
        }
        self.calls: list[tuple[str, str, str]] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        self.calls.append(("head", Bucket, Key))
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)]), "ETag": '"etag-1"'}


class _SiteStore:
    """The site's own store, as the server reaches it."""

    default_ttl = 3600
    max_ttl = 86400
    presign_endpoint = None
    access_key = "store-access-key"
    secret_key = STORE_SECRET
    region = REGION
    endpoint_url = SERVER_SIDE
    bucket = "proj-store"

    def __init__(self, s3: _S3) -> None:
        self._s3 = s3

    def get_client(self) -> _S3:
        return self._s3


def _bound_store(s3: _S3):
    """A project-bound store (ADR-077), built without a registry."""
    from umrs.shared.storage.project_storage import ProjectS3Config

    store = ProjectS3Config.__new__(ProjectS3Config)
    store.locator = object()
    store.endpoint_url = "https://bound.site-b.example"
    store.presign_endpoint = store.endpoint_url
    store.access_key, store.secret_key, store.region = "bound-key", BOUND_SECRET, REGION
    store.bucket, store.default_ttl, store.max_ttl = "bound-store", 3600, 86400
    store.get_client = lambda: s3
    return store


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
def s3() -> _S3:
    return _S3()


@pytest.fixture
def client(site, s3: _S3, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from umrs.api import files as files_mod
    from umrs.server import step_staging
    from umrs.shared.storage import s3_config

    owners = {("alice-data", "alice"), ("bob-data", "bob")}
    own, bound = _SiteStore(s3), _bound_store(s3)

    def store_of(_bucket, project_id, _default=None):
        return bound if project_id == "proj-bound" else own

    def project_store(project_id: str = files_mod.Depends(files_mod.get_project_id)):
        return store_of(None, project_id)

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.delenv("S3_DOWNLOAD_EXTRA_BUCKETS", raising=False)
    monkeypatch.setenv("S3_PRESIGN_ENDPOINT", "http://compute-side.internal:8333")
    monkeypatch.setenv("S3_ENDPOINT_URL", SERVER_SIDE)
    monkeypatch.setattr(s3_config, "_s3_config", own)
    monkeypatch.setattr(files_mod, "bucket_store", store_of)
    monkeypatch.setattr(
        step_staging, "bucket_owned_by", lambda bucket, uid: (bucket, uid) in owners
    )
    app = FastAPI()
    app.include_router(files_mod.router)
    app.dependency_overrides[files_mod.get_project_s3_config] = project_store
    return TestClient(app)


def _capability(client: TestClient, key: str = "data/x.bin", **extra):
    user = extra.pop("user", "alice")
    project = extra.pop("project", "proj-a")
    headers = _headers(user, project) | extra.pop("headers", {})
    return client.post(CAPABILITY, json={"key": key, **extra}, headers=headers)


def _signature_is_valid(url: str, method: str, secret: str = STORE_SECRET) -> bool:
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
    key = f"AWS4{secret}".encode()
    for piece in scope.split("/"):
        key = hmac.new(key, piece.encode(), hashlib.sha256).digest()
    expected = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, query["X-Amz-Signature"][0])


def _refused_unconfigured(resp, s3: _S3) -> None:
    assert resp.status_code == 409, resp.text
    assert resp.headers[ERROR_CODE] == "files.direct_not_configured"
    assert resp.json()["detail"]["use_mode"] == "relay"
    assert "X-Amz-" not in resp.text
    assert CLIENT_HOST not in resp.text
    assert s3.calls == []


def test_the_capability_is_signed_for_the_address_in_the_site_file(client, s3) -> None:
    resp = _capability(client)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    url = urlsplit(body["url"])

    assert (url.scheme, url.netloc) == ("https", CLIENT_HOST)
    assert url.path == "/proj-store/proj-a/data/x.bin"
    assert (body["mode"], body["method"], body["ttl_sec"]) == ("direct", "GET", 300)
    assert (body["bucket"], body["key"]) == ("proj-store", "proj-a/data/x.bin")
    assert _signature_is_valid(body["url"], "GET")
    assert resp.headers["Cache-Control"] == "private, no-store"
    assert s3.calls == [("head", "proj-store", "proj-a/data/x.bin")]


@pytest.mark.parametrize(
    "endpoint",
    ["https://store.site-a.example:8443", "https://[2001:4860:4860::8888]:8443"],
)
def test_a_port_in_the_site_file_is_part_of_the_signed_host(client, site, endpoint) -> None:
    site(_site_text(endpoint))
    url = _capability(client).json()["url"]
    assert url.startswith(endpoint + "/proj-store/")
    assert _signature_is_valid(url, "GET")


def test_neither_server_side_address_is_ever_signed_for(client) -> None:
    url = _capability(client).json()["url"]
    assert "internal" not in url
    assert "8333" not in url


_FORGED_HEADERS = [
    {"Host": "evil.example"},
    {"X-Forwarded-Host": "evil.example", "X-Forwarded-Proto": "http"},
    {"X-Forwarded-Server": "evil.example", "X-Forwarded-Port": "8080"},
    {"Forwarded": "host=evil.example;proto=http"},
    {"X-Original-Host": "evil.example", "X-Host": "evil.example"},
    {"Origin": "https://evil.example", "Referer": "https://evil.example/"},
    {"X-Client-Endpoint": "https://evil.example"},
]


@pytest.mark.parametrize("forged", _FORGED_HEADERS)
def test_no_request_header_chooses_the_signed_host(client, forged) -> None:
    resp = _capability(client, headers=forged)
    assert resp.status_code == 200, resp.text
    assert urlsplit(resp.json()["url"]).netloc == CLIENT_HOST
    assert "evil.example" not in resp.text


@pytest.mark.parametrize(
    "field", ["endpoint", "client_endpoint", "host", "endpoint_url", "url", "store"]
)
def test_no_body_field_chooses_the_signed_host(client, s3, field) -> None:
    resp = _capability(client, **{field: "https://evil.example"})
    assert resp.status_code == 422, resp.text
    assert s3.calls == []


def test_a_query_parameter_does_not_choose_the_signed_host(client) -> None:
    resp = client.post(
        CAPABILITY + "?endpoint=https://evil.example&client_endpoint=https://evil.example",
        json={"key": "data/x.bin"},
        headers=_headers(),
    )
    assert urlsplit(resp.json()["url"]).netloc == CLIENT_HOST


def test_a_bound_store_project_gets_no_capability_and_relays(client, s3) -> None:
    """The site address does not name a project's own store, and the
    registry row's address is never signed for."""
    resp = _capability(client, user="carol", project="proj-bound")
    _refused_unconfigured(resp, s3)
    assert "bound.site-b.example" not in resp.text

    relay = client.head("/umrs/files/download/data/x.bin", headers=_headers("carol", "proj-bound"))
    assert relay.status_code == 200, relay.text
    assert s3.calls == [("head", "bound-store", "proj-bound/data/x.bin")]


def test_bound_download_signing_honors_tls_verification(monkeypatch) -> None:
    import boto3
    from umrs.api import _direct_download as direct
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
        assert direct._signing_client(store, store.endpoint_url) is signer

    assert [call.kwargs["verify"] for call in client_factory.call_args_list] == [
        False,
        True,
        True,
    ]


def test_a_site_without_the_address_answers_409_not_a_start_failure(client, site, s3) -> None:
    site(DIRECT)
    _refused_unconfigured(_capability(client), s3)


def test_the_address_alone_does_not_allow_direct(client, site, s3) -> None:
    site(_site_text(ENDPOINT, modes="[relay]"))
    resp = _capability(client)
    assert resp.status_code == 409, resp.text
    assert resp.headers[ERROR_CODE] == "intake.transfer_mode_not_allowed"
    assert s3.calls == []


def test_only_the_site_store_is_signed_for(client, s3) -> None:
    from umrs.api._direct_download import client_signing_endpoint

    own, bound = _SiteStore(s3), _bound_store(s3)
    elsewhere, other_key, unknown = _SiteStore(s3), _SiteStore(s3), _SiteStore(s3)
    elsewhere.endpoint_url = "http://another-store.internal:8333"
    other_key.access_key = "another-access-key"
    unknown.locator = object()

    assert client_signing_endpoint(own) == ENDPOINT
    assert client_signing_endpoint(bound) is None
    assert client_signing_endpoint(elsewhere) is None
    assert client_signing_endpoint(other_key) is None
    assert client_signing_endpoint(unknown) is None


# -- one key, GET, a bounded life --------------------------------------------------------


@pytest.mark.parametrize("method", ["PUT", "DELETE", "POST", "HEAD"])
def test_the_signature_covers_get_of_one_key_on_one_host(client, method) -> None:
    url = _capability(client).json()["url"]

    assert _signature_is_valid(url, "GET")
    assert not _signature_is_valid(url, method)
    assert not _signature_is_valid(url.replace("proj-a/data", "proj-b/data"), "GET")
    assert not _signature_is_valid(url.replace("/proj-store/", "/bob-data/"), "GET")
    assert not _signature_is_valid(url.replace(CLIENT_HOST, "evil.example"), "GET")
    assert not _signature_is_valid(url.replace("X-Amz-Expires=300", "X-Amz-Expires=900"), "GET")
    assert not _signature_is_valid(url, "GET", secret=BOUND_SECRET)


_REFUSED_ASKS = [
    # traversal: in the project store and in an owned bucket
    ("a/../b", None, 400),
    ("../proj-b/data/x.bin", None, 400),
    ("raw/../../y.bin", "alice-data", 400),
    # a key in another bucket: another user's, one nobody registered
    ("raw/y.bin", "bob-data", 403),
    ("data/x.bin", "bound-store", 403),
    ("raw/y.bin", "unregistered", 403),
    # another project's object: re-namespaced into the caller's, absent
    ("proj-b/data/x.bin", None, 404),
]


@pytest.mark.parametrize(("key", "bucket", "status"), _REFUSED_ASKS)
def test_a_key_the_relay_refuses_gets_no_url(client, key, bucket, status) -> None:
    extra = {"bucket": bucket} if bucket else {}
    resp = _capability(client, key, **extra)
    assert resp.status_code == status, resp.text
    assert "X-Amz-" not in resp.text
    assert CLIENT_HOST not in resp.text


@pytest.mark.parametrize("ttl", [-1, 0, 1, 29, 901, 3600, 86400, 2**40])
def test_a_life_outside_30_to_900_seconds_is_refused(client, s3, ttl) -> None:
    resp = _capability(client, ttl_sec=ttl)
    assert resp.status_code == 422, resp.text
    assert s3.calls == []


@pytest.mark.parametrize("ttl", [30, 900])
def test_the_bounds_of_the_life_are_signed_as_asked(client, ttl) -> None:
    body = _capability(client, ttl_sec=ttl).json()
    assert parse_qs(urlsplit(body["url"]).query)["X-Amz-Expires"] == [str(ttl)]
    assert body["ttl_sec"] == ttl
    assert _signature_is_valid(body["url"], "GET")


# -- the URL is not written anywhere ----------------------------------------------------


@pytest.fixture
def logged(client, caplog) -> tuple[str, str]:
    """The URL of one capability and everything logged while it was issued,
    at DEBUG, where the signing library writes what it signs."""
    with caplog.at_level(logging.DEBUG):
        resp = _capability(client)
    assert resp.status_code == 200, resp.text
    records = [repr(vars(record)) for record in caplog.records]
    return resp.json()["url"], caplog.text + "".join(records)


def test_the_url_reaches_no_log_at_any_level(logged) -> None:
    url, text = logged
    assert "Issued a download capability" in text
    assert parse_qs(urlsplit(url).query)["X-Amz-Signature"][0] not in text
    assert url not in text
    assert STORE_SECRET not in text


@pytest.mark.parametrize(
    "part", ["X-Amz-Signature", "X-Amz-Credential", "CanonicalRequest", "StringToSign"]
)
def test_no_part_of_the_signed_request_is_logged(logged, part) -> None:
    assert part not in logged[1]


def test_signing_elsewhere_is_logged_as_before(caplog) -> None:
    """Only a capability's signing is silent, not the library."""
    import boto3

    signer = boto3.client(
        "s3",
        endpoint_url=SERVER_SIDE,
        aws_access_key_id="k",
        aws_secret_access_key="s",
        region_name=REGION,
    )
    with caplog.at_level(logging.DEBUG, logger="botocore.auth"):
        signer.generate_presigned_url("get_object", Params={"Bucket": "b", "Key": "k"})
    assert "StringToSign" in caplog.text
