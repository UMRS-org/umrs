"""Route tests for recording and reading model certification evidence."""

import json
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.models import (
    CERTIFICATION_NOTES_MAX_BYTES,
    CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES,
    CERTIFICATION_SMOKE_MESSAGE_LIMIT,
    CERTIFICATION_SMOKE_PROMPT_MAX_BYTES,
    get_model_store,
    router,
)
from umrs.model_registry.certification import CertificationResult
from umrs.model_registry.models import ModelEntry, ModelScope
from umrs.model_registry.store import HiddenModelError, ModelNotFoundError


class _FakeModelStore:
    def __init__(self) -> None:
        self.models = {
            "mdl-alice": ModelEntry(
                model_id="mdl-alice",
                name="alice-model",
                scope=ModelScope.USER,
                owner_id="alice",
            ),
            "mdl-bob": ModelEntry(
                model_id="mdl-bob",
                name="bob-model",
                scope=ModelScope.USER,
                owner_id="bob",
            ),
        }
        self.certifications: dict[tuple[str, str], CertificationResult] = {}
        self.certification_reads = 0
        self.certification_list_reads = 0
        self.certification_list_calls = []

    def get_model(self, model_id, ctx):
        model = self.models.get(model_id)
        if model is None:
            raise ModelNotFoundError(model_id)
        if not ctx.is_admin and model.owner_id != ctx.user_id:
            raise HiddenModelError(model_id, ctx.user_id)
        return model

    def record_certification(self, result):
        result.cert_id = result.cert_id or "cert-recorded"
        result.certified_at = result.certified_at or datetime.now(timezone.utc).isoformat()
        self.certifications[(result.model_id, result.cert_id)] = result
        return result

    def get_certification(self, model_id, cert_id):
        self.certification_reads += 1
        return self.certifications.get((model_id, cert_id))

    def list_certifications(
        self,
        model_id,
        limit=100,
        offset=0,
        active_only=False,
        launcher_fingerprint=None,
    ):
        self.certification_list_reads += 1
        self.certification_list_calls.append(
            (model_id, limit, offset, active_only, launcher_fingerprint)
        )
        records = sorted(
            (
                result
                for (record_model_id, _), result in self.certifications.items()
                if record_model_id == model_id
                and (
                    launcher_fingerprint is None
                    or result.launcher_fingerprint == launcher_fingerprint
                )
            ),
            key=lambda result: (result.certified_at, result.cert_id),
            reverse=True,
        )
        if active_only:
            records = [result for result in records if result.is_active]
        return records[offset : offset + limit]

    def invalidate_certification(self, model_id, cert_id, reason):
        result = self.certifications.get((model_id, cert_id))
        if result is not None and result.invalidated_at is None:
            result.invalidate(reason)
        return result


def _client(store) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_model_store] = lambda: store
    return TestClient(app)


def _certification_payload() -> dict:
    return {
        "launcher_fingerprint": "launcher-sha256",
        "sif_version": "v4",
        "sif_sha256": "abc123",
        "certified_config": {
            "tool_call_parser": "glm47",
            "validated_topologies": {"default": {"tp": 2, "ctx": 8192}},
        },
        "smoke_test_passed": True,
        "smoke_test_duration_ms": 123.5,
        "smoke_test_output_hash": "0123456789abcdef",
        "smoke_test_prompt": "What is 2+2?",
        "smoke_test_messages": [{"role": "assistant", "content": "4"}],
        "tester": "operator",
        "notes": "Recorded from an external smoke-test run",
    }


def test_failed_smoke_test_is_not_valid_for_launcher():
    failed = CertificationResult(
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=False,
        certified_at=datetime.now(timezone.utc).isoformat(),
    )
    assert not failed.is_valid_for("launcher-sha256")

    passed = CertificationResult(
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
        certified_at=datetime.now(timezone.utc).isoformat(),
    )
    assert passed.is_valid_for("launcher-sha256")
    assert not passed.is_valid_for("different-launcher")

    passed.invalidated_at = "2026-01-02T00:00:00+00:00"
    assert not passed.is_valid_for("launcher-sha256")


def test_expired_certification_is_not_valid_for_launcher():
    now = datetime.now(timezone.utc)
    expired = CertificationResult(
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
        certified_at=now.isoformat(),
        expires_at=(now - timedelta(seconds=1)).isoformat(),
    )
    assert not expired.is_valid_for("launcher-sha256")

    non_expiring = CertificationResult(
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
        certified_at=now.isoformat(),
    )
    assert non_expiring.is_valid_for("launcher-sha256")

    future = CertificationResult(
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
        certified_at=now.isoformat(),
        expires_at=(now + timedelta(hours=1)).isoformat(),
    )
    assert future.is_valid_for("launcher-sha256")
    future.invalidated_at = now.isoformat()
    assert not future.is_valid_for("launcher-sha256")


def test_future_certification_is_not_valid_for_launcher():
    now = datetime.now(timezone.utc)
    for expires_at in (None, (now + timedelta(hours=1)).isoformat()):
        future = CertificationResult(
            launcher_fingerprint="launcher-sha256",
            smoke_test_passed=True,
            certified_at=(now + timedelta(hours=1)).isoformat(),
            expires_at=expires_at,
        )
        current = CertificationResult(
            launcher_fingerprint="launcher-sha256",
            smoke_test_passed=True,
            certified_at=(now - timedelta(seconds=1)).isoformat(),
            expires_at=expires_at,
        )

        assert future.is_valid_for("launcher-sha256") is False
        assert current.is_valid_for("launcher-sha256") is True


def test_malformed_certification_timestamps_fail_closed():
    now = datetime.now(timezone.utc)
    for field_name in ("certified_at", "expires_at"):
        result = CertificationResult(
            launcher_fingerprint="launcher-sha256",
            smoke_test_passed=True,
            certified_at=now.isoformat(),
            expires_at=(now + timedelta(hours=1)).isoformat(),
        )
        setattr(result, field_name, "not-a-timestamp")

        assert result.is_valid_for("launcher-sha256") is False
        assert result.is_active is False


def test_certification_rejects_blank_launcher_fingerprint():
    store = _FakeModelStore()

    def unexpected_store_call(*args, **kwargs):
        raise AssertionError("blank launcher fingerprint reached the model store")

    store.get_model = unexpected_store_call
    store.record_certification = unexpected_store_call
    with _client(store) as client:
        for fingerprint in ("", " ", "\t\r\n", "\u2003"):
            payload = _certification_payload()
            payload["launcher_fingerprint"] = fingerprint
            response = client.post(
                "/umrs/models/mdl-alice/certifications",
                params={"user_id": "admin", "is_admin": "true"},
                json=payload,
            )
            assert response.status_code == 422, (fingerprint, response.text)
            errors = response.json()["detail"]
            assert any(
                error["loc"][-1] == "launcher_fingerprint" for error in errors
            )

    assert store.certifications == {}


def test_record_certification_rejects_non_boolean_smoke_passed():
    store = _FakeModelStore()
    now = datetime.now(timezone.utc).isoformat()

    def unexpected_store_call(*args, **kwargs):
        raise AssertionError("malformed smoke evidence reached the model store")

    store.get_model = unexpected_store_call
    store.record_certification = unexpected_store_call
    with _client(store) as client:
        for value in ("false", "true", 0, 1, [], {}, None):
            payload = _certification_payload()
            payload["smoke_test_passed"] = value
            response = client.post(
                "/umrs/models/mdl-alice/certifications",
                params={"user_id": "admin", "is_admin": "true"},
                json=payload,
            )
            assert response.status_code == 422, (value, response.text)

    for value in ("false", "true", 0, 1, [], {}, None):
        result = CertificationResult(
            launcher_fingerprint="launcher-sha256",
            smoke_test_passed=value,
            certified_at=now,
        )
        assert result.smoke_test_passed is False
        assert result.is_valid_for("launcher-sha256") is False

    passed = CertificationResult(
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
        certified_at=now,
    )
    assert passed.smoke_test_passed is True
    assert passed.is_valid_for("launcher-sha256") is True


def test_certification_request_bounds_smoke_evidence():
    store = _FakeModelStore()

    def unexpected_store_call(*args, **kwargs):
        raise AssertionError("oversized smoke evidence reached the model store")

    store.get_model = unexpected_store_call
    store.record_certification = unexpected_store_call
    oversized_fields = (
        (
            "smoke_test_prompt",
            "p" * (CERTIFICATION_SMOKE_PROMPT_MAX_BYTES + 1),
            CERTIFICATION_SMOKE_PROMPT_MAX_BYTES,
        ),
        (
            "smoke_test_messages",
            [{"role": "user", "content": "message"}] * (CERTIFICATION_SMOKE_MESSAGE_LIMIT + 1),
            CERTIFICATION_SMOKE_MESSAGE_LIMIT,
        ),
        (
            "notes",
            "n" * (CERTIFICATION_NOTES_MAX_BYTES + 1),
            CERTIFICATION_NOTES_MAX_BYTES,
        ),
    )

    with _client(store) as client:
        for field_name, value, limit in oversized_fields:
            payload = _certification_payload()
            payload[field_name] = value
            response = client.post(
                "/umrs/models/mdl-alice/certifications",
                params={"user_id": "admin", "is_admin": "true"},
                json=payload,
            )
            assert response.status_code == 422, response.text
            assert str(limit) in response.text

        payload = _certification_payload()
        payload["smoke_test_prompt"] = "p" * CERTIFICATION_SMOKE_PROMPT_MAX_BYTES
        payload["smoke_test_messages"] = [
            {
                "role": "user",
                "content": "m" * (CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES // 2),
            }
        ]
        payload["notes"] = "n" * CERTIFICATION_NOTES_MAX_BYTES
        response = client.post(
            "/umrs/models/mdl-alice/certifications",
            params={"user_id": "admin", "is_admin": "true"},
            json=payload,
        )
        assert response.status_code == 422, response.text
        assert str(CERTIFICATION_SMOKE_EVIDENCE_MAX_BYTES) in response.text


def test_certification_rejects_non_finite_or_negative_duration():
    store = _FakeModelStore()

    def unexpected_store_call(*args, **kwargs):
        raise AssertionError("invalid smoke-test duration reached the model store")

    store.get_model = unexpected_store_call
    store.record_certification = unexpected_store_call
    with _client(store) as client:
        for duration in (-1.0, float("nan"), float("inf")):
            payload = _certification_payload()
            payload["smoke_test_duration_ms"] = duration
            response = client.post(
                "/umrs/models/mdl-alice/certifications",
                params={"user_id": "admin", "is_admin": "true"},
                content=json.dumps(payload),
                headers={"content-type": "application/json"},
            )
            assert response.status_code == 422, (duration, response.text)

    assert store.certifications == {}

    store = _FakeModelStore()
    with _client(store) as client:
        for duration in (0.0, 123.5):
            payload = _certification_payload()
            payload["smoke_test_duration_ms"] = duration
            response = client.post(
                "/umrs/models/mdl-alice/certifications",
                params={"user_id": "admin", "is_admin": "true"},
                json=payload,
            )
            assert response.status_code == 201, (duration, response.text)
            body = response.json()
            stored = store.certifications[("mdl-alice", body["cert_id"])]
            assert stored.smoke_test_duration_ms == duration


def test_admin_can_record_and_read_a_certification():
    store = _FakeModelStore()
    with _client(store) as client:
        recorded = client.post(
            "/umrs/models/mdl-alice/certifications",
            params={"user_id": "admin", "is_admin": "true"},
            json=_certification_payload(),
        )
        assert recorded.status_code == 201, recorded.text
        body = recorded.json()
        stored = store.certifications[("mdl-alice", body["cert_id"])]
        expected = CertificationResult(
            cert_id=body["cert_id"],
            model_id="mdl-alice",
            model_name="alice-model",
            certified_at=body["certified_at"],
            **_certification_payload(),
        )
        assert stored == expected
        assert body == expected.to_dict()
        assert body["cert_id"].startswith("cert-")
        assert body["certified_at"]
        assert body["expires_at"] is None

        read = client.get(
            f"/umrs/models/mdl-alice/certifications/{body['cert_id']}",
            params={"user_id": "alice"},
        )
        assert read.status_code == 200, read.text
        assert read.json() == body


def test_admin_can_record_and_read_certification_expiry():
    store = _FakeModelStore()
    payload = _certification_payload()
    payload["expires_at"] = "2030-01-02T03:04:05+05:30"
    with _client(store) as client:
        recorded = client.post(
            "/umrs/models/mdl-alice/certifications",
            params={"user_id": "admin", "is_admin": "true"},
            json=payload,
        )
        assert recorded.status_code == 201, recorded.text
        body = recorded.json()
        assert body["expires_at"] == payload["expires_at"]
        stored = store.certifications[("mdl-alice", body["cert_id"])]
        assert stored.expires_at == payload["expires_at"]

        read = client.get(
            f"/umrs/models/mdl-alice/certifications/{body['cert_id']}",
            params={"user_id": "alice"},
        )
        assert read.status_code == 200, read.text
        assert read.json()["expires_at"] == payload["expires_at"]


def test_certification_response_includes_smoke_test_messages():
    store = _FakeModelStore()
    with _client(store) as client:
        for messages in ([{"role": "assistant", "content": "4"}], None):
            payload = _certification_payload()
            if messages is None:
                payload.pop("smoke_test_messages")
            else:
                payload["smoke_test_messages"] = messages
            expected_messages = [] if messages is None else messages
            recorded = client.post(
                "/umrs/models/mdl-alice/certifications",
                params={"user_id": "admin", "is_admin": "true"},
                json=payload,
            )
            assert recorded.status_code == 201, recorded.text

            read = client.get(
                f"/umrs/models/mdl-alice/certifications/{recorded.json()['cert_id']}",
                params={"user_id": "alice"},
            )
            assert read.status_code == 200, read.text
            assert read.json()["smoke_test_messages"] == expected_messages


def _seed_certification_history(store):
    records = [
        CertificationResult(
            cert_id="cert-oldest",
            model_id="mdl-alice",
            model_name="alice-model",
            launcher_fingerprint="launcher-v1",
            certified_at="2026-01-01T00:00:00+00:00",
        ),
        CertificationResult(
            cert_id="cert-newest",
            model_id="mdl-alice",
            model_name="alice-model",
            launcher_fingerprint="launcher-v3",
            certified_at="2026-03-01T00:00:00+00:00",
        ),
        CertificationResult(
            cert_id="cert-invalidated",
            model_id="mdl-alice",
            model_name="alice-model",
            launcher_fingerprint="launcher-v2",
            certified_at="2026-02-01T00:00:00+00:00",
            invalidated_at="2026-02-02T00:00:00+00:00",
            invalidated_reason="launcher stack changed",
        ),
        CertificationResult(
            cert_id="cert-other-model",
            model_id="mdl-bob",
            model_name="bob-model",
            launcher_fingerprint="launcher-v4",
            certified_at="2026-04-01T00:00:00+00:00",
        ),
    ]
    for result in records:
        store.certifications[(result.model_id, result.cert_id)] = result


def _assert_certification_page(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert [result["cert_id"] for result in body] == [
        "cert-newest",
        "cert-invalidated",
        "cert-oldest",
    ]
    assert body[1]["invalidated_at"] == "2026-02-02T00:00:00+00:00"
    assert body[1]["invalidated_reason"] == "launcher stack changed"
    assert all(result["model_id"] == "mdl-alice" for result in body)


def _assert_certification_pagination_and_isolation(client):
    page = client.get(
        "/umrs/models/mdl-alice/certifications",
        params={"user_id": "alice", "limit": 1, "offset": 1},
    )
    assert page.status_code == 200, page.text
    assert [result["cert_id"] for result in page.json()] == ["cert-invalidated"]

    other_model = client.get("/umrs/models/mdl-bob/certifications", params={"user_id": "bob"})
    assert other_model.status_code == 200, other_model.text
    assert [result["cert_id"] for result in other_model.json()] == ["cert-other-model"]


def _assert_certification_list_validation_and_acl(client, store):
    for params in ({"limit": 0}, {"limit": 1001}, {"offset": -1}):
        invalid = client.get(
            "/umrs/models/mdl-alice/certifications",
            params={"user_id": "alice", **params},
        )
        assert invalid.status_code == 422

    reads_before_denied_requests = store.certification_list_reads
    hidden = client.get("/umrs/models/mdl-alice/certifications", params={"user_id": "bob"})
    _assert_error(hidden, 404, "Model not found: mdl-alice")
    missing = client.get("/umrs/models/mdl-missing/certifications", params={"user_id": "alice"})
    _assert_error(missing, 404, "Model not found: mdl-missing")
    assert store.certification_list_reads == reads_before_denied_requests


def test_list_model_certifications():
    store = _FakeModelStore()
    _seed_certification_history(store)
    with _client(store) as client:
        response = client.get("/umrs/models/mdl-alice/certifications", params={"user_id": "alice"})
        _assert_certification_page(response)
        _assert_certification_pagination_and_isolation(client)
        _assert_certification_list_validation_and_acl(client, store)


def test_certification_list_can_request_only_active_evidence():
    store = _FakeModelStore()
    _seed_certification_history(store)
    with _client(store) as client:
        response = client.get(
            "/umrs/models/mdl-alice/certifications",
            params={
                "user_id": "alice",
                "active_only": "true",
                "limit": 2,
                "offset": 1,
            },
        )
        assert response.status_code == 200, response.text
        assert store.certification_list_calls == [("mdl-alice", 2, 1, True, None)]

        denied = client.get(
            "/umrs/models/mdl-alice/certifications",
            params={"user_id": "bob", "active_only": "true"},
        )
        assert denied.status_code == 404
        assert store.certification_list_calls == [("mdl-alice", 2, 1, True, None)]


def _seed_launcher_certification_history(store):
    now = datetime.now(timezone.utc)
    records = (
        ("cert-other-active", "launcher-other", 0, False),
        ("cert-target-active-new", "launcher-target", 1, False),
        ("cert-target-invalidated", "launcher-target", 2, True),
        ("cert-target-active-old", "launcher-target", 3, False),
    )
    for cert_id, fingerprint, days_old, invalidated in records:
        result = CertificationResult(
            cert_id=cert_id,
            model_id="mdl-alice",
            model_name="alice-model",
            launcher_fingerprint=fingerprint,
            certified_at=(now - timedelta(days=days_old)).isoformat(),
            smoke_test_passed=True,
            invalidated_at=now.isoformat() if invalidated else None,
        )
        store.certifications[(result.model_id, result.cert_id)] = result


def test_certification_list_filters_by_launcher_fingerprint():
    store = _FakeModelStore()
    _seed_launcher_certification_history(store)
    with _client(store) as client:
        history = client.get(
            "/umrs/models/mdl-alice/certifications",
            params={
                "user_id": "alice",
                "launcher_fingerprint": "launcher-target",
                "limit": 1,
                "offset": 1,
            },
        )
        assert history.status_code == 200, history.text
        assert [result["cert_id"] for result in history.json()] == [
            "cert-target-invalidated"
        ]

        active = client.get(
            "/umrs/models/mdl-alice/certifications",
            params={
                "user_id": "alice",
                "launcher_fingerprint": "launcher-target",
                "active_only": "true",
                "limit": 1,
                "offset": 1,
            },
        )
        assert active.status_code == 200, active.text
        assert [result["cert_id"] for result in active.json()] == [
            "cert-target-active-old"
        ]

    assert store.certification_list_calls == [
        ("mdl-alice", 1, 1, False, "launcher-target"),
        ("mdl-alice", 1, 1, True, "launcher-target"),
    ]


def test_non_admin_cannot_record_and_inaccessible_model_is_not_a_certification_oracle():
    store = _FakeModelStore()
    store.certifications[("mdl-alice", "cert-existing")] = CertificationResult(
        cert_id="cert-existing",
        model_id="mdl-alice",
        model_name="alice-model",
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
    )
    with _client(store) as client:
        refused = client.post(
            "/umrs/models/mdl-bob/certifications",
            params={"user_id": "bob"},
            json=_certification_payload(),
        )
        assert refused.status_code == 403
        assert set(store.certifications) == {("mdl-alice", "cert-existing")}

        for cert_id in ("cert-existing", "cert-missing"):
            response = client.get(
                f"/umrs/models/mdl-alice/certifications/{cert_id}",
                params={"user_id": "bob"},
            )
            assert response.status_code == 404
            assert response.json() == {"detail": "Model not found: mdl-alice"}
        assert store.certification_reads == 0


def _assert_invalidation_response(response, reason, invalidated_at=None):
    assert response.status_code == 200
    body = response.json()
    assert body["invalidated_at"]
    assert body["invalidated_reason"] == reason
    if invalidated_at is not None:
        assert body["invalidated_at"] == invalidated_at
    return body


def _assert_error(response, status_code, detail):
    assert response.status_code == status_code
    assert response.json() == {"detail": detail}


def _assert_original_invalidation(store, invalidated_at):
    result = store.certifications[("mdl-alice", "cert-existing")]
    assert result.invalidated_at == invalidated_at
    assert result.invalidated_reason == "launcher stack changed"


def test_admin_can_invalidate_certification_evidence():
    store = _FakeModelStore()
    store.certifications[("mdl-alice", "cert-existing")] = CertificationResult(
        cert_id="cert-existing",
        model_id="mdl-alice",
        model_name="alice-model",
        launcher_fingerprint="launcher-sha256",
        smoke_test_passed=True,
    )
    path = "/umrs/models/mdl-alice/certifications/cert-existing/invalidate"
    admin = {"user_id": "admin", "is_admin": "true"}

    with _client(store) as client:
        response = client.post(
            path,
            params=admin,
            json={"reason": "launcher stack changed"},
        )
        body = _assert_invalidation_response(response, "launcher stack changed")
        invalidated_at = body["invalidated_at"]

        read_back = client.get(
            "/umrs/models/mdl-alice/certifications/cert-existing",
            params=admin,
        )
        _assert_invalidation_response(read_back, "launcher stack changed", invalidated_at)

        repeated = client.post(
            path,
            params=admin,
            json={"reason": "a later reason must not replace the first"},
        )
        _assert_invalidation_response(repeated, "launcher stack changed", invalidated_at)

        blank_reason = client.post(path, params=admin, json={"reason": "   "})
        assert blank_reason.status_code == 422

        refused = client.post(
            path,
            params={"user_id": "alice"},
            json={"reason": "not an administrator"},
        )
        _assert_error(refused, 403, "Only administrators can invalidate model certifications")
        _assert_original_invalidation(store, invalidated_at)

        missing_certification = client.post(
            "/umrs/models/mdl-alice/certifications/cert-missing/invalidate",
            params=admin,
            json={"reason": "missing evidence"},
        )
        _assert_error(missing_certification, 404, "Certification not found: cert-missing")

        missing_model = client.post(
            "/umrs/models/mdl-missing/certifications/cert-existing/invalidate",
            params=admin,
            json={"reason": "missing model"},
        )
        _assert_error(missing_model, 404, "Model not found: mdl-missing")

        def hidden_model_lookup(model_id, ctx):
            raise HiddenModelError(model_id, ctx.user_id)

        store.get_model = hidden_model_lookup
        hidden_model = client.post(
            "/umrs/models/mdl-alice/certifications/cert-existing/invalidate",
            params=admin,
            json={"reason": "hidden model"},
        )
        _assert_error(hidden_model, 404, "Model not found: mdl-alice")
