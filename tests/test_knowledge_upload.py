"""WP-15 dual-corpus dwell pins: central upload + facade switch (fail-without-change)."""

from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.files import get_project_id
from umrs.api.knowledge_upload import router


class _FakeS3Client:
    def __init__(self, fail: bool = False):
        self.puts: list[dict] = []
        self.fail = fail

    def put_object(self, **kwargs):
        if self.fail:
            raise RuntimeError("minio wedged")
        self.puts.append(kwargs)

    def upload_fileobj(self, fileobj, bucket, key, ExtraArgs=None):  # noqa: N803 — boto3's name
        # Staging streams since cycle-3 N4; recorded in put_object's shape.
        body = b"".join(iter(lambda: fileobj.read(65536), b""))
        self.put_object(Bucket=bucket, Key=key, Body=body, **(ExtraArgs or {}))


class _ProvenanceS3Client(_FakeS3Client):
    def head_object(self, *, Bucket, Key):
        del Bucket
        body = next(put["Body"] for put in self.puts if put["Key"] == Key)
        return {
            "ETag": hashlib.md5(body, usedforsecurity=False).hexdigest(),
            "ContentLength": len(body),
        }


_RUNTIME_CALLS: list[dict] = []


def _app(monkeypatch, *, s3=None, runtime=None):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_project_id] = lambda: "proj-9"

    fake_config = SimpleNamespace(
        bucket="umrs-files",
        get_client=lambda: s3 or _FakeS3Client(),
    )
    monkeypatch.setattr("umrs.api.knowledge_upload.get_s3_config", lambda: fake_config)
    monkeypatch.setattr("umrs.api.knowledge_upload.project_s3_config", lambda _project_id: None)
    monkeypatch.setattr(
        "umrs.api.knowledge_upload._resolve_ingest_target", lambda *a, **k: "graph-default"
    )
    monkeypatch.setattr(
        "umrs.api.knowledge_upload.enforce_graph_mutation_authorization",
        lambda *a, **k: None,
    )
    monkeypatch.setattr("umrs.api.knowledge_upload.guard_ingest", lambda *a, **k: None)

    class _Runtime:
        def __init__(self):
            self.calls = []

        async def submit_job_sync(self, **kwargs):
            self.calls.append(kwargs)
            _RUNTIME_CALLS.append(kwargs)
            return runtime or "job-central-1"

    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: _Runtime())
    return app


def _post(app, monkeypatch, filename="note.pdf", data=b"hello-bytes"):
    client = TestClient(app, raise_server_exceptions=False)
    return client.post(
        "/umrs/knowledge/upload",
        files={"file": (filename, io.BytesIO(data), "application/pdf")},
        headers={"x-user-id": "u-1"},
    )


def test_path_traversal_sanitized_and_staged_under_prefix(monkeypatch):
    s3 = _FakeS3Client()
    _post(_app(monkeypatch, s3=s3), monkeypatch, filename="../../etc/passwd")
    assert s3.puts, "no staging call"
    key = s3.puts[0]["Key"]
    assert key.startswith("knowledge-uploads/proj-9/")
    assert "../" not in key.split("/", 3)[-1]  # suffix segment carries no traversal
    assert key.endswith("passwd")


def test_ingest_spec_carries_s3_uri_and_graph(monkeypatch):
    s3 = _FakeS3Client()
    resp = _post(_app(monkeypatch, s3=s3), monkeypatch)
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["job_id"] == "job-central-1"
    assert body["s3_key"].startswith("knowledge-uploads/proj-9/")
    assert body["graph_id"] == "graph-default"
    assert body["dwell_contract"].startswith("central")


def test_central_upload_records_verified_provenance(monkeypatch):
    from umrs.api import files as files_api
    from umrs.api import knowledge_upload as knowledge_upload_api

    body = b"hello-provenance"
    s3 = _ProvenanceS3Client()
    app = _app(monkeypatch, s3=s3)
    pool = MagicMock()
    pool.getconn.return_value = MagicMock()
    app.state.umrs_db_pool = pool

    async def no_erased_bytes(*args, **kwargs):
        return None

    monkeypatch.setattr(knowledge_upload_api, "_refuse_erased", no_erased_bytes)
    monkeypatch.setattr("umrs.api.disk_ledger.DiskLedger.charge", lambda *_args, **_kwargs: {})

    recorded = []
    real_record_best_effort = files_api.record_best_effort

    def capture_row(pool, row):
        recorded.append(row)
        return real_record_best_effort(pool, row)

    monkeypatch.setattr(files_api, "record_best_effort", capture_row)
    _RUNTIME_CALLS.clear()
    resp = _post(app, monkeypatch, data=body)

    assert resp.status_code == 202, resp.text
    assert len(recorded) == 1
    row = recorded[0]
    staged = s3.puts[0]
    assert (
        row.source_kind,
        row.bucket,
        row.key,
        row.sha256,
        row.sha256_state,
        row.uploader,
        row.project_id,
    ) == (
        "local_upload",
        staged["Bucket"],
        staged["Key"],
        hashlib.sha256(body).hexdigest(),
        "verified",
        "u-1",
        "proj-9",
    )
    assert staged["Bucket"] == "umrs-files"
    assert len(_RUNTIME_CALLS) == 1
    assert _RUNTIME_CALLS[0]["spec"]["sources"][0]["uri"] == (f"s3://{row.bucket}/{row.key}")


def test_upload_uses_project_bound_storage(monkeypatch):
    from umrs.api import files as files_api
    from umrs.api import knowledge_upload as knowledge_upload_api

    body = b"project-bound-upload"
    default_s3 = _ProvenanceS3Client()
    bound_s3 = _ProvenanceS3Client()
    app = _app(monkeypatch, s3=default_s3)
    app.state.umrs_db_pool = MagicMock()
    bound_config = SimpleNamespace(bucket="bound-bucket", get_client=lambda: bound_s3)
    default_config = SimpleNamespace(bucket="default-bucket", get_client=lambda: default_s3)
    binding_projects = []
    default_calls = []

    def resolve_binding(project_id):
        binding_projects.append(project_id)
        return bound_config

    def default_config_factory():
        default_calls.append(True)
        return default_config

    monkeypatch.setattr(knowledge_upload_api, "project_s3_config", resolve_binding)
    monkeypatch.setattr(knowledge_upload_api, "get_s3_config", default_config_factory)

    async def no_erased_bytes(*args, **kwargs):
        return None

    monkeypatch.setattr(knowledge_upload_api, "_refuse_erased", no_erased_bytes)
    monkeypatch.setattr("umrs.api.disk_ledger.DiskLedger.charge", lambda *_args, **_kwargs: {})
    recorded = []
    monkeypatch.setattr(
        files_api,
        "record_best_effort",
        lambda _pool, row: recorded.append(row) or True,
    )
    _RUNTIME_CALLS.clear()

    resp = _post(app, monkeypatch, data=body)

    assert (
        resp.status_code,
        binding_projects,
        default_calls,
        default_s3.puts,
        len(bound_s3.puts),
    ) == (202, ["proj-9"], [], [], 1), resp.text
    staged = bound_s3.puts[0]
    assert len(recorded) == len(_RUNTIME_CALLS) == 1
    row = recorded[0]
    runtime_call = _RUNTIME_CALLS[0]
    assert (
        staged["Bucket"],
        row.bucket,
        row.key,
        row.sha256,
        row.sha256_state,
    ) == (
        "bound-bucket",
        "bound-bucket",
        staged["Key"],
        hashlib.sha256(body).hexdigest(),
        "verified",
    )
    assert (
        runtime_call["project_id"],
        runtime_call["spec"]["sources"][0]["uri"],
    ) == (
        "proj-9",
        f"s3://bound-bucket/{staged['Key']}",
    )


def test_upload_uses_default_storage_for_unbound_project(monkeypatch):
    from umrs.api import knowledge_upload as knowledge_upload_api

    default_s3 = _FakeS3Client()
    app = _app(monkeypatch, s3=default_s3)
    default_config = SimpleNamespace(bucket="default-bucket", get_client=lambda: default_s3)
    default_calls = []
    monkeypatch.setattr(knowledge_upload_api, "project_s3_config", lambda _project_id: None)

    def default_config_factory():
        default_calls.append(True)
        return default_config

    monkeypatch.setattr(knowledge_upload_api, "get_s3_config", default_config_factory)
    _RUNTIME_CALLS.clear()

    resp = _post(app, monkeypatch)

    assert resp.status_code == 202, resp.text
    assert default_calls == [True]
    assert len(default_s3.puts) == 1
    assert default_s3.puts[0]["Bucket"] == "default-bucket"
    assert resp.json()["status"] == "queued"
    assert resp.json()["job_id"] == "job-central-1"


def test_upload_binding_failure_is_storage_503_without_default_write(monkeypatch):
    from umrs.api import knowledge_upload as knowledge_upload_api
    from umrs.shared.storage.project_storage import ProjectStorageUnavailable

    default_s3 = _FakeS3Client()
    app = _app(monkeypatch, s3=default_s3)

    def unavailable(_project_id):
        raise ProjectStorageUnavailable("binding registry unavailable")

    monkeypatch.setattr(knowledge_upload_api, "project_s3_config", unavailable)
    _RUNTIME_CALLS.clear()

    resp = _post(app, monkeypatch)

    assert resp.status_code == 503
    assert resp.json()["detail"] == "S3 storage unavailable"
    assert default_s3.puts == []
    assert _RUNTIME_CALLS == []


def test_provenance_client_failure_still_queues_ingest(monkeypatch):
    from umrs.api import knowledge_upload as knowledge_upload_api

    s3 = _FakeS3Client()
    app = _app(monkeypatch, s3=s3)
    client_calls = 0

    def get_client():
        nonlocal client_calls
        client_calls += 1
        if client_calls == 3:
            raise RuntimeError("provenance client unavailable")
        return s3

    config = SimpleNamespace(bucket="umrs-files", get_client=get_client)
    monkeypatch.setattr(knowledge_upload_api, "get_s3_config", lambda: config)
    _RUNTIME_CALLS.clear()
    resp = _post(app, monkeypatch)

    assert resp.status_code == 202, resp.text
    assert len(_RUNTIME_CALLS) == 1


def test_ingest_job_is_owned_by_the_uploader(monkeypatch):
    """An ownerless job was invisible to `r4 job list` and 403 on describe (2026-10-09)."""
    _RUNTIME_CALLS.clear()
    resp = _post(_app(monkeypatch), monkeypatch)
    assert resp.status_code == 202, resp.text
    assert _RUNTIME_CALLS[-1]["user_id"] == "u-1"


def test_s3_fault_is_503_never_silent_fallback(monkeypatch):
    resp = _post(_app(monkeypatch, s3=_FakeS3Client(fail=True)), monkeypatch)
    assert resp.status_code == 503


def test_oversize_is_413(monkeypatch):
    resp = _post(
        _app(monkeypatch),
        monkeypatch,
        filename="big.bin",
        data=b"x" * (512 * 1024 * 1024 + 1),
    )
    assert resp.status_code == 413


def test_missing_filename_is_400(monkeypatch):
    from io import BytesIO

    app = _app(monkeypatch)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/umrs/knowledge/upload",
        files={"file": ("", BytesIO(b"x"), "application/octet-stream")},
        headers={"x-user-id": "u-1"},
    )
    assert resp.status_code in (400, 422)


# ---------------------------------------------------------------------------
# rag facade switch — dual-corpus dwell defaulting to central
# ---------------------------------------------------------------------------


class TestRagFacadeDwell:
    def _file(self, name="x.pdf"):
        return io.BytesIO(b"bytes"), {"file": (name, io.BytesIO(b"bytes"), "application/pdf")}

    def test_default_routes_to_central(self, monkeypatch):
        monkeypatch.delenv("UMRS_RAG_UPLOAD_FACADE", raising=False)
        from umrs.api import rag

        called = {}

        async def fake_knowledge_upload(*, request, file, graph_id, provenance, project_id):
            called["graph_id"] = graph_id
            called["project_id"] = project_id
            return {"job_id": "job-central-1"}

        monkeypatch.setattr("umrs.api.rag._require_rag_scope", lambda *_a, **_k: ("u-1", "proj-9"))
        # Facade's inner "from .knowledge_upload import knowledge_upload"
        # resolves the attribute on this module — patch there.
        monkeypatch.setattr("umrs.api.knowledge_upload.knowledge_upload", fake_knowledge_upload)

        import asyncio

        resp = asyncio.run(
            rag.upload_document(MagicMock(), MagicMock(filename="x.pdf"), registry=None)
        )
        assert called["project_id"] == "proj-9"
        assert resp.document_id == "job-central-1"
        assert resp.status == "queued-central"

    def test_endpoint_optin_keeps_legacy(self, monkeypatch):
        monkeypatch.setenv("UMRS_RAG_UPLOAD_FACADE", "endpoint")
        from umrs.api import rag

        monkeypatch.setattr("umrs.api.rag._require_rag_scope", lambda *_a, **_k: ("u-1", "proj-9"))
        monkeypatch.setattr(
            "umrs.api.rag._discover_rag_endpoint", lambda *_a, **_k: "http://rag-svc"
        )

        class _FakeClientCls:
            def __init__(self, *a, **k):
                self.responses = []

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, **kwargs):
                resp = MagicMock(status_code=200)
                resp.json = lambda: {"document_id": "doc-1", "chunks": 3}
                return resp

        monkeypatch.setattr("umrs.api.rag.httpx.AsyncClient", _FakeClientCls)

        import asyncio
        from unittest.mock import AsyncMock

        request = MagicMock()
        file = MagicMock(filename="x.pdf", content_type="application/pdf")
        file.read = AsyncMock(return_value=b"bytes")
        resp = asyncio.run(rag.upload_document(request, file, registry=None))
        assert resp.document_id == "doc-1"


def test_rag_upload_through_the_real_central_upload_is_accepted(monkeypatch):
    """POST /umrs/rag/upload → _upload_via_central → the REAL knowledge_upload.

    The facade called knowledge_upload as a plain function without
    ``provenance``, so the FastAPI ``Form(None)`` default object reached
    ``json.loads`` and every rag upload was a 500 (tutorial dry run
    2026-11-23). The facade test above monkeypatches knowledge_upload,
    which hid it; this one does not.
    """
    from umrs.api import rag
    from umrs.orchestrator.endpoint_registry import EndpointRegistry, get_registry

    monkeypatch.delenv("UMRS_RAG_UPLOAD_FACADE", raising=False)
    _app(monkeypatch)  # installs the S3/graph/governance/runtime fakes
    monkeypatch.setattr(rag, "_require_rag_scope", lambda *_a, **_k: ("u-1", "proj-9"))
    app = FastAPI()
    app.include_router(rag.router)
    app.dependency_overrides[get_registry] = EndpointRegistry
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/umrs/rag/upload",
        files={"file": ("note.pdf", io.BytesIO(b"hello"), "application/pdf")},
        headers={"x-user-id": "u-1"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "queued-central"
    assert resp.json()["document_id"] == "job-central-1"


def test_form_provenance_ignores_a_non_string():
    from umrs.api.knowledge_upload import _form_provenance

    assert _form_provenance(object()) is None  # type: ignore[arg-type]
    assert _form_provenance("") is None
