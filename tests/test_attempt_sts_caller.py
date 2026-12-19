"""D-37: attempt credential routes are not user-JWT client APIs."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.jobs import CallerIdentity, get_caller_identity, get_job_store, router
from umrs.jobs.attempt_credentials import mint_attempt_credentials

JOB_ID = "job-1"
ATTEMPT_ID = "att-1"
KEY = "jobs/job-1/attempt_1/result.txt"


def _jwt(subject: str, *, admin: bool = False) -> str:
    """Make a signed HS256-shaped user token without external JWT dependencies."""
    header = _b64({"alg": "HS256", "typ": "JWT"})
    payload = _b64({"sub": subject, "roles": ["admin" if admin else "user"]})
    signing_input = f"{header}.{payload}"
    signature = (
        base64.urlsafe_b64encode(
            hmac.new(b"test-only-jwt-key", signing_input.encode(), hashlib.sha256).digest()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"{signing_input}.{signature}"


def _b64(value: dict[str, object]) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()


def _store() -> MagicMock:
    store = MagicMock()
    store.get_job.return_value = SimpleNamespace(
        job_id=JOB_ID, project_id="proj-1", user_id="owner"
    )
    store.get_attempts_for_job.return_value = [SimpleNamespace(attempt_id=ATTEMPT_ID, attempt_no=1)]
    store.get_attempt_credentials.return_value = mint_attempt_credentials(
        JOB_ID, ATTEMPT_ID, 1
    ).to_dict()
    return store


def _client(store: MagicMock, *, admin: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_job_store] = lambda: store
    app.dependency_overrides[get_caller_identity] = lambda: CallerIdentity(
        user_id="owner", project_id="proj-1", is_admin=admin
    )
    return TestClient(app)


def _post(client: TestClient, route: str, token: str):
    headers = {"Authorization": f"Bearer {token}"}
    if route == "sts":
        return client.post(
            f"/umrs/jobs/{JOB_ID}/attempts/{ATTEMPT_ID}/credentials/sts",
            headers=headers,
        )
    return client.post(
        f"/umrs/jobs/{JOB_ID}/attempts/{ATTEMPT_ID}/presign",
        headers=headers,
        json={"key": KEY, "method": "get"},
    )


@pytest.mark.parametrize("route", ["sts", "presign"])
@pytest.mark.parametrize("admin", [False, True])
def test_user_jwt_gets_403_before_job_or_secret_access(route: str, admin: bool) -> None:
    store = _store()
    response = _post(_client(store, admin=admin), route, _jwt("owner", admin=admin))

    assert response.status_code == 403
    store.get_job.assert_not_called()
    store.get_attempt_credentials.assert_not_called()


def test_opaque_attempt_token_can_still_mint_sts() -> None:
    store = _store()
    config = SimpleNamespace(
        bucket="bucket",
        endpoint_url="https://objects.example.test",
        access_key="runtime-access",
        secret_key="runtime-secret",
        sts_role_arn="arn:example:iam::role/attempt",
    )
    federated = {
        "access_key_id": "temporary-access",
        "secret_access_key": "temporary-secret",
        "session_token": "temporary-session",
        "expiration": "2026-12-20T05:00:00+00:00",
    }
    with (
        patch("umrs.shared.storage.s3_config.get_s3_config", return_value=config),
        patch("umrs.jobs.sts_federation.assume_role_for_attempt", return_value=federated),
    ):
        response = _post(_client(store), "sts", "opaque-attempt-token")

    assert response.status_code == 200
    assert response.json()["credentials"]["session_token"] == "temporary-session"


def test_opaque_attempt_token_can_still_presign() -> None:
    store = _store()
    config = MagicMock(bucket="bucket")
    with (
        patch("umrs.shared.storage.s3_config.get_s3_config", return_value=config),
        patch(
            "umrs.shared.storage.s3_presign.generate_presigned_get",
            return_value="https://objects.example.test/presigned",
        ),
    ):
        response = _post(_client(store), "presign", "opaque-attempt-token")

    assert response.status_code == 200
    assert response.json()["url"] == "https://objects.example.test/presigned"
