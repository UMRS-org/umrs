"""D-40 transport: POST /umrs/knowledge/import (bundle bytes → caller's project)
and the export's project guard + archive publish."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.bundle_restore import router as restore_router

from umrs_protocol.errors import ERROR_CODE_HEADER


def _archive(manifest: dict | None = None, extra=None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = json.dumps(manifest or {"project_id": "origin-proj"}).encode()
        info = tarfile.TarInfo("bundle/manifest.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        if extra:
            extra(tar)
    return buf.getvalue()


@pytest.fixture
def engine(monkeypatch):
    import umrs.api._asyncpg_pool as pool_mod
    import umrs.knowledge.bundle_import as bundle_import

    seen = {}
    eng = MagicMock()

    async def _import(bundle_dir, **kwargs):
        seen["manifest"] = json.loads((Path(bundle_dir) / "manifest.json").read_text())
        seen["bundle_dir"] = bundle_dir
        seen.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {"node_count": 1, "verified": False})

    eng.import_project = AsyncMock(side_effect=_import)
    monkeypatch.setattr(pool_mod, "knowledge_asyncpg_pool", AsyncMock(return_value=object()))
    monkeypatch.setattr(bundle_import, "KnowledgeImportEngine", lambda **_kw: eng)
    eng.seen = seen
    return eng


def test_raw_writer_uses_project_storage_binding(monkeypatch):
    from umrs.api import bundle_restore
    from umrs.shared.storage.project_storage import ProjectS3Config

    client = MagicMock()
    bound = MagicMock(spec=ProjectS3Config)
    bound.bucket = "bound-ingest"
    bound.get_client.return_value = client
    resolve = MagicMock(return_value=bound)
    default_builder = MagicMock(return_value=(MagicMock(), "default-ingest"))
    storage = MagicMock()
    storage.put_artifact.return_value = ("digest", 4, None)
    storage.key.return_value = "bound-key"
    storage_type = MagicMock(return_value=storage)
    monkeypatch.setattr("umrs.shared.storage.project_storage.project_s3_config", resolve)
    monkeypatch.setattr("umrs.jobs.knowledge_adapters._build_s3_client", default_builder)
    monkeypatch.setattr("umrs.knowledge.artifact_storage.ArtifactStorage", storage_type)

    writer = bundle_restore._raw_object_writer()

    assert writer("target-project", b"data") == "bound-key"
    resolve.assert_called_once_with("target-project")
    bound.get_client.assert_called_once_with()
    storage_type.assert_called_once_with(client, "bound-ingest")
    storage.put_artifact.assert_called_once_with("target-project", b"data")
    storage.key.assert_called_once_with("target-project", "digest")
    default_builder.assert_not_called()


def test_raw_writer_refuses_an_unreadable_binding(monkeypatch):
    from umrs.api import bundle_restore
    from umrs.shared.storage.project_storage import ProjectStorageUnavailable

    resolve = MagicMock(side_effect=ProjectStorageUnavailable("registry unreadable"))
    default_builder = MagicMock(return_value=(MagicMock(), "default-ingest"))
    storage_type = MagicMock()
    monkeypatch.setattr("umrs.shared.storage.project_storage.project_s3_config", resolve)
    monkeypatch.setattr("umrs.jobs.knowledge_adapters._build_s3_client", default_builder)
    monkeypatch.setattr("umrs.knowledge.artifact_storage.ArtifactStorage", storage_type)

    writer = bundle_restore._raw_object_writer()

    with pytest.raises(ProjectStorageUnavailable, match="registry unreadable"):
        writer("target-project", b"data")
    resolve.assert_called_once_with("target-project")
    default_builder.assert_not_called()
    storage_type.assert_not_called()


def test_raw_writer_keeps_the_default_store_for_an_unbound_project(monkeypatch):
    from umrs.api import bundle_restore

    client = MagicMock()
    resolve = MagicMock(return_value=None)
    default_builder = MagicMock(return_value=(client, "default-ingest"))
    storage = MagicMock()
    storage.put_artifact.return_value = ("digest", 4, None)
    storage.key.return_value = "default-key"
    storage_type = MagicMock(return_value=storage)
    monkeypatch.setattr("umrs.shared.storage.project_storage.project_s3_config", resolve)
    monkeypatch.setattr("umrs.jobs.knowledge_adapters._build_s3_client", default_builder)
    monkeypatch.setattr("umrs.knowledge.artifact_storage.ArtifactStorage", storage_type)

    writer = bundle_restore._raw_object_writer()

    assert writer("unbound-project", b"data") == "default-key"
    resolve.assert_called_once_with("unbound-project")
    default_builder.assert_called_once_with({})
    storage_type.assert_called_once_with(client, "default-ingest")
    storage.put_artifact.assert_called_once_with("unbound-project", b"data")


def test_raw_writer_does_not_share_bound_storage_between_projects(monkeypatch):
    from umrs.api import bundle_restore
    from umrs.shared.storage.project_storage import ProjectS3Config

    clients = {"project-a": MagicMock(), "project-b": MagicMock()}
    bindings = {}
    for project_id, client in clients.items():
        bound = MagicMock(spec=ProjectS3Config)
        bound.bucket = f"{project_id}-ingest"
        bound.get_client.return_value = client
        bindings[project_id] = bound
    resolve = MagicMock(side_effect=bindings.__getitem__)
    default_builder = MagicMock(return_value=(MagicMock(), "default-ingest"))
    storages = [MagicMock(), MagicMock()]
    for index, storage in enumerate(storages):
        storage.put_artifact.return_value = (f"digest-{index}", 1, None)
        storage.key.side_effect = lambda project_id, digest: f"{project_id}/{digest}"
    storage_type = MagicMock(side_effect=storages)
    monkeypatch.setattr("umrs.shared.storage.project_storage.project_s3_config", resolve)
    monkeypatch.setattr("umrs.jobs.knowledge_adapters._build_s3_client", default_builder)
    monkeypatch.setattr("umrs.knowledge.artifact_storage.ArtifactStorage", storage_type)

    writer = bundle_restore._raw_object_writer()

    assert writer("project-a", b"first") == "project-a/digest-0"
    assert writer("project-b", b"second") == "project-b/digest-1"
    assert writer("project-a", b"again") == "project-a/digest-0"
    assert storage_type.call_args_list == [
        call(clients["project-a"], "project-a-ingest"),
        call(clients["project-b"], "project-b-ingest"),
    ]
    assert storages[0].put_artifact.call_args_list == [
        call("project-a", b"first"),
        call("project-a", b"again"),
    ]
    storages[1].put_artifact.assert_called_once_with("project-b", b"second")
    default_builder.assert_not_called()


def _client():
    app = FastAPI()
    app.include_router(restore_router)
    return TestClient(app, raise_server_exceptions=False)


def _post(archive: bytes, **params):
    return _client().post(
        "/umrs/knowledge/import",
        files={"file": ("shared.kb.tar.gz", archive, "application/gzip")},
        params=params,
        headers={"X-Project-ID": "caller-proj"},
    )


def test_import_lands_in_the_callers_project_verified(engine):
    resp = _post(_archive())
    assert resp.status_code == 200, resp.text
    assert resp.json()["project_id"] == "caller-proj"
    seen = engine.seen
    assert (seen["target_project_id"], seen["verify"], seen["allow_unsigned"]) == (
        "caller-proj",
        True,
        False,
    )
    assert seen["manifest"] == {"project_id": "origin-proj"}  # unpacked from the bytes
    assert not Path(seen["bundle_dir"]).exists()  # private temp dir cleaned up


def test_allow_unsigned_is_an_explicit_opt_out(engine):
    assert _post(_archive(), allow_unsigned="true").status_code == 200
    assert engine.seen["allow_unsigned"] is True


def test_hostile_archive_refused_typed_before_import(engine):
    def evil(tar):
        info = tarfile.TarInfo("../../etc/cron.d/x")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))

    resp = _post(_archive(extra=evil))
    assert (resp.status_code, resp.headers.get(ERROR_CODE_HEADER)) == (400, "bundle.bad_request")
    engine.import_project.assert_not_called()


def test_garbage_bytes_refused(engine):
    resp = _post(b"definitely not a tarball")
    assert resp.status_code == 400
    engine.import_project.assert_not_called()


_AGENT = {"x-r4-actor": "agent", "x-r4-session-id": "s"}


def test_agent_import_needs_a_proposal(engine):
    resp = _client().post(
        "/umrs/knowledge/import",
        files={"file": ("b.kb.tar.gz", _archive(), "application/gzip")},
        headers={"X-Project-ID": "caller-proj", **_AGENT},
    )
    assert resp.status_code == 409, resp.text
    assert "proposal_required" in resp.text
    engine.import_project.assert_not_called()


@pytest.mark.parametrize(("headers", "expected"), [({}, True), (_AGENT, False)])
def test_only_a_person_brings_rows_in_as_established(engine, monkeypatch, headers, expected):
    """An approved proposal lets an agent add rows; it is not a review of them."""
    from umrs.api import bundle_restore
    from umrs.knowledge import bundle_import

    made = MagicMock(return_value=engine)
    monkeypatch.setattr(bundle_import, "KnowledgeImportEngine", made)
    for check in ("enforce_graph_mutation_authorization", "mark_proposal_executed"):
        monkeypatch.setattr(bundle_restore, check, MagicMock())
    resp = _client().post(
        "/umrs/knowledge/import",
        files={"file": ("b.kb.tar.gz", _archive(), "application/gzip")},
        headers={"X-Project-ID": "caller-proj", **headers},
    )
    assert resp.status_code == 200, resp.text
    assert made.call_args.kwargs["may_establish"] is expected


# ── export: caller's project only; archive published under its prefix ───────


def _export_client(monkeypatch):
    from umrs.api import knowledge as kmod

    runtime = SimpleNamespace(submit_job_sync=AsyncMock(return_value="job-9"))
    monkeypatch.setattr("umrs.server.durable_job_runtime.get_runtime", lambda: runtime)
    monkeypatch.setenv("UMRS_SECRET_KEY", "test-bundle-signing-key")
    app = FastAPI()
    app.include_router(kmod.router)
    return TestClient(app, raise_server_exceptions=False), runtime


def test_export_without_a_signing_key_is_refused_before_any_job(monkeypatch):
    """ops-watch #521: the job was queued and the engine refused it on every
    attempt; the route now says so, typed, and queues nothing."""
    client, runtime = _export_client(monkeypatch)
    monkeypatch.delenv("UMRS_SECRET_KEY")
    resp = client.post(
        "/umrs/knowledge/export",
        json={"project_id": "caller-proj"},
        headers={"X-Project-ID": "caller-proj"},
    )
    assert (resp.status_code, resp.headers.get(ERROR_CODE_HEADER)) == (
        503,
        "knowledge.unavailable",
    )
    assert "UMRS_SECRET_KEY" in resp.text and "allow_unsigned" in resp.text
    runtime.submit_job_sync.assert_not_called()


def test_an_unsigned_export_is_still_an_explicit_opt_out(monkeypatch):
    client, runtime = _export_client(monkeypatch)
    monkeypatch.delenv("UMRS_SECRET_KEY")
    resp = client.post(
        "/umrs/knowledge/export",
        json={"project_id": "caller-proj", "allow_unsigned": True},
        headers={"X-Project-ID": "caller-proj"},
    )
    assert resp.status_code == 200, resp.text
    assert runtime.submit_job_sync.call_args.kwargs["spec"]["allow_unsigned"] is True


def test_export_of_another_project_refused(monkeypatch):
    client, runtime = _export_client(monkeypatch)
    resp = client.post(
        "/umrs/knowledge/export",
        json={"project_id": "someone-else"},
        headers={"X-Project-ID": "caller-proj"},
    )
    assert (resp.status_code, resp.headers.get(ERROR_CODE_HEADER)) == (
        409,
        "knowledge.project_mismatch",
    )
    runtime.submit_job_sync.assert_not_called()


def test_export_returns_the_download_key(monkeypatch):
    client, _runtime = _export_client(monkeypatch)
    resp = client.post(
        "/umrs/knowledge/export",
        json={"project_id": "caller-proj"},
        headers={"X-Project-ID": "caller-proj"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["archive_key"] == "caller-proj/knowledge-exports/job-9.kb.tar.gz"


def _export_result(tmp_path, **over):
    from umrs.knowledge.bundle_export import KnowledgeExportResult

    bundle = tmp_path / "proj-a"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}")
    return KnowledgeExportResult(bundle_path=str(bundle), project_id="proj-a", **over)


def test_publish_uploads_under_the_project_prefix(tmp_path, monkeypatch):
    from umrs.jobs.knowledge_adapters import KnowledgeExportBackend

    uploads = []
    client = SimpleNamespace(upload_file=lambda _path, bucket, key: uploads.append((bucket, key)))
    config = SimpleNamespace(bucket="umrs", get_client=lambda: client)
    monkeypatch.setattr("umrs.shared.storage.s3_config.get_s3_config", lambda: config)
    result = _export_result(tmp_path)
    KnowledgeExportBackend._publish_archive(result, "job-9")
    assert uploads == [("umrs", "proj-a/knowledge-exports/job-9.kb.tar.gz")]
    assert (result.archive_key, result.degraded) == (
        "proj-a/knowledge-exports/job-9.kb.tar.gz",
        False,
    )


def test_publish_failure_is_named_degraded(tmp_path, monkeypatch):
    from umrs.jobs.knowledge_adapters import KnowledgeExportBackend

    def boom():
        raise RuntimeError("s3 down")

    monkeypatch.setattr(
        "umrs.shared.storage.s3_config.get_s3_config",
        lambda: SimpleNamespace(bucket="b", get_client=boom),
    )
    result = _export_result(tmp_path)
    KnowledgeExportBackend._publish_archive(result, "job-9")
    assert (result.archive_key, result.degraded) == ("", True)
    assert "archive publish failed: s3 down" in result.degraded_reason


def test_publish_skips_a_degraded_export(tmp_path):
    from umrs.jobs.knowledge_adapters import KnowledgeExportBackend

    result = _export_result(tmp_path, degraded=True, degraded_reason="pool down")
    KnowledgeExportBackend._publish_archive(result, "job-9")
    assert (result.archive_key, result.degraded_reason) == ("", "pool down")


def test_repeat_exports_get_distinct_specs(monkeypatch):
    """The spec-derived idempotency key deduped every later export of a
    project onto its first one ("Job already exists", live 2026-09-24)."""
    client, runtime = _export_client(monkeypatch)
    for _ in range(2):
        resp = client.post(
            "/umrs/knowledge/export",
            json={"project_id": "caller-proj"},
            headers={"X-Project-ID": "caller-proj"},
        )
        assert resp.status_code == 200, resp.text
    specs = [c.kwargs["spec"] for c in runtime.submit_job_sync.call_args_list]
    assert specs[0]["request_id"] != specs[1]["request_id"]


# ── raw materials (ADR-032 amendment 2026-09-24): gated before the job ──────


class _FactsPool:
    def __init__(self, row):
        self._row = row

    def getconn(self):
        row = self._row
        cur = SimpleNamespace(execute=lambda *_a: None, fetchone=lambda: row)
        return SimpleNamespace(cursor=lambda: cur)

    def putconn(self, _conn):
        pass


def _raw_export(monkeypatch, row, user, **body):
    client, runtime = _export_client(monkeypatch)
    client.app.state.umrs_db_pool = _FactsPool(row)
    headers = {"X-Project-ID": "caller-proj"}
    if user:
        headers.update({"X-User-ID": user, "X-Verified-Project-ID": "caller-proj"})
    resp = client.post(
        "/umrs/knowledge/export",
        json={"project_id": "caller-proj", "include_raw": True, **body},
        headers=headers,
    )
    return resp, runtime


def test_raw_export_without_a_verified_caller_is_refused(monkeypatch):
    resp, runtime = _raw_export(monkeypatch, ("alice", "non_sensitive", "MIT"), None)
    assert resp.status_code == 401
    runtime.submit_job_sync.assert_not_called()


def test_raw_export_by_a_non_owner_is_refused(monkeypatch):
    resp, runtime = _raw_export(monkeypatch, ("alice", "non_sensitive", "MIT"), "bob")
    assert (resp.status_code, resp.headers.get(ERROR_CODE_HEADER)) == (
        403,
        "knowledge.raw_forbidden",
    )
    runtime.submit_job_sync.assert_not_called()


def test_owner_raw_export_carries_the_acknowledgement_into_the_spec(monkeypatch):
    resp, runtime = _raw_export(
        monkeypatch, ("alice", "sensitive", "CC-BY-4.0"), "alice", acknowledge_sensitive=True
    )
    assert resp.status_code == 200, resp.text
    spec = runtime.submit_job_sync.call_args.kwargs["spec"]
    assert spec["include_raw"] is True
    assert spec["raw_acknowledgement"]["by"] == "alice"


def test_plain_export_carries_no_raw(monkeypatch):
    client, runtime = _export_client(monkeypatch)
    client.post(
        "/umrs/knowledge/export",
        json={"project_id": "caller-proj"},
        headers={"X-Project-ID": "caller-proj"},
    )
    spec = runtime.submit_job_sync.call_args.kwargs["spec"]
    assert (spec["include_raw"], spec["raw_acknowledgement"]) == (False, {})
