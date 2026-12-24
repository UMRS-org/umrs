"""Route tests for recording and reading model certification evidence."""

from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.models import get_model_store, router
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

        read = client.get(
            f"/umrs/models/mdl-alice/certifications/{body['cert_id']}",
            params={"user_id": "alice"},
        )
        assert read.status_code == 200, read.text
        assert read.json() == body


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
