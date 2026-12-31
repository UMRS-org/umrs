"""Regression tests for presigned-URL client caching (per-user credentials).

Bug: ``_get_presign_client`` cached the external-endpoint boto3 client keyed
by endpoint alone.  The first user to trigger presigning "won" the cache and
every subsequent user's presigned URLs were signed with the first user's
credentials, producing HTTP 403 on their own buckets.
"""

from types import SimpleNamespace

import umrs.shared.storage.s3_presign as s3_presign


def _fake_s3_client(access_key: str, secret_key: str, session_token: str | None = None):
    creds = SimpleNamespace(
        access_key=access_key,
        secret_key=secret_key,
        token=session_token,
    )
    return SimpleNamespace(_request_signer=SimpleNamespace(_credentials=creds))


def test_presign_client_is_cached_per_user(monkeypatch):
    monkeypatch.setattr(s3_presign, "_presign_clients", {})

    created = []

    def fake_boto3_client(_service, **kwargs):
        created.append(kwargs["aws_access_key_id"])
        return SimpleNamespace(access_key=kwargs["aws_access_key_id"])

    monkeypatch.setattr(s3_presign.boto3, "client", fake_boto3_client)

    endpoint = "http://minio-host:19000"
    user_a = _fake_s3_client("user_a", "secret_a")
    user_b = _fake_s3_client("user_b", "secret_b")

    client_a = s3_presign._get_presign_client(user_a, endpoint_override=endpoint)
    client_b = s3_presign._get_presign_client(user_b, endpoint_override=endpoint)

    # Each user must get a client signed with their own credentials.
    assert client_a.access_key == "user_a"
    assert client_b.access_key == "user_b"
    assert created == ["user_a", "user_b"]

    # Same user + endpoint hits the cache (no new client).
    client_a2 = s3_presign._get_presign_client(user_a, endpoint_override=endpoint)
    assert client_a2 is client_a
    assert created == ["user_a", "user_b"]


def test_presign_client_refreshes_rotated_credentials_and_preserves_session_tokens(monkeypatch):
    monkeypatch.setattr(s3_presign, "_presign_clients", {})

    created = []

    def fake_boto3_client(_service, **kwargs):
        created.append(kwargs)
        return SimpleNamespace(session_token=kwargs["aws_session_token"])

    monkeypatch.setattr(s3_presign.boto3, "client", fake_boto3_client)
    endpoint = "https://s3.external.example"
    user = _fake_s3_client("user_a", "secret_a", "token_one")

    first = s3_presign._get_presign_client(user, endpoint_override=endpoint)
    assert first.session_token == "token_one"
    assert s3_presign._get_presign_client(user, endpoint_override=endpoint) is first
    assert len(created) == 1

    # Rotate only the temporary token; the other credentials stay identical.
    user._request_signer._credentials.token = "token_two"
    second = s3_presign._get_presign_client(user, endpoint_override=endpoint)

    assert second is not first
    assert created[1]["aws_session_token"] == second.session_token == "token_two"
    assert len(created) == 2

    # The complete rotated credential tuple now has its own stable cache entry.
    assert s3_presign._get_presign_client(user, endpoint_override=endpoint) is second
    assert len(created) == 2


def test_presign_client_no_endpoint_returns_original(monkeypatch):
    monkeypatch.setattr(s3_presign, "_presign_clients", {})
    monkeypatch.delenv("S3_PRESIGN_ENDPOINT", raising=False)
    monkeypatch.setattr(s3_presign, "_get_presign_endpoint", lambda endpoint_override=None: "")

    user_a = _fake_s3_client("user_a", "secret_a")
    assert s3_presign._get_presign_client(user_a) is user_a
