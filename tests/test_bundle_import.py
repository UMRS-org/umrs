"""K4 tests — bundle import/restore engine and route.

Engine tests use a recording fake store; route tests use TestClient
with a fake app-state pool. Integrity checks run against real bundles
written by the export writer when a secret is involved.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.bundle_restore import router as restore_router
from umrs.knowledge.bundle_import import (
    BundleFormatError,
    KnowledgeImportEngine,
)

_SECRET = "test-secret"


# ── Fakes ─────────────────────────────────────────────────────────────────


class _FakeConn:
    def __init__(self, parent):
        self._parent = parent

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def execute(self, sql, *params):
        self._parent.executed.append((sql, params))
        return "INSERT 0 1"

    async def fetchval(self, _sql, *_params):
        return None

    async def fetchrow(self, _sql, *_params):
        return {"id": 1}

    async def fetch(self, sql, *params):
        """Batch lookups: no stored row collides; every artifact an A2L row
        names is a row of the target project (its uuid = the reference)."""
        if "id::text AS id" in sql:
            return [{"id": ref, "artifact_id": ref} for ref in params[1]]
        return []


class _FakePool:
    def __init__(self) -> None:
        self.executed: list = []

    def acquire(self):
        return _FakeConn(self)

    async def fetch(self, _sql, *_params):
        return []


class _FakeStore:
    """Recording stand-in for KnowledgeStore write methods."""

    def __init__(self) -> None:
        self._pool = _FakePool()
        self.artifacts: list[dict] = []
        self.irs: list[dict] = []
        self.nodes: list = []
        self.edges: list = []
        self.a2l_links: list[dict] = []
        self.a2l_refs: list[dict] = []
        self.existing_hashes: set[str] = set()
        self.stored_ids: dict[str, str] = {}

    async def insert_artifact(self, **kwargs) -> str:
        """The id that holds the bytes (KnowledgeStore's contract since wave F)."""
        held = self.stored_ids.get(kwargs["content_hash"])
        if held:
            return held
        self.existing_hashes.add(kwargs["content_hash"])
        self.stored_ids[kwargs["content_hash"]] = kwargs["artifact_id"]
        self.artifacts.append(kwargs)
        return kwargs["artifact_id"]

    async def insert_ir(self, **kwargs) -> bool:
        self.irs.append(kwargs)
        return True

    async def upsert_node(self, node) -> None:
        self.nodes.append(node)

    async def upsert_edge(self, edge) -> None:
        self.edges.append(edge)

    async def insert_knowledge_a2l_link(self, **kwargs) -> bool:
        self.a2l_links.append(kwargs)
        return True

    async def insert_a2l_ref(self, **kwargs) -> bool:
        self.a2l_refs.append(kwargs)
        return True


# ── Bundle writer helper ──────────────────────────────────────────────────


def _stamp_modern_table_digests(
    bundle: Path, manifest: dict, *, with_signature: bool, version: str
) -> None:
    """Pin table contents before signing a modern synthetic bundle."""
    if not with_signature or version not in ("1.2", "1.3"):
        return
    for entry in manifest["tables"].values():
        entry["sha256"] = hashlib.sha256((bundle / entry["file"]).read_bytes()).hexdigest()


def _write_bundle(
    root: Path,
    *,
    project_id: str = "proj-a",
    with_signature: bool = False,
    corrupt: bool = False,
    version: str = "1.2",
    fmt: str = "r4-kb",
    skills: list | None = None,
    mcp_configs: list | None = None,
) -> Path:
    bundle = root / "bundle"
    bundle.mkdir()

    manifest = {
        "format": fmt,
        "version": version,
        "project_id": project_id,
        "exported_at": "2026-08-02T00:00:00+00:00",
        "skills": skills or [],
        "mcp_configs": mcp_configs or [],
        "tables": {
            "artifacts": {"count": 2, "file": "artifacts.jsonl"},
            "documents": {"count": 2, "file": "documents.jsonl"},
            "nodes": {"count": 1, "file": "nodes.jsonl"},
            "edges": {"count": 1, "file": "edges.jsonl"},
            "embeddings": {"count": 1, "file": "embeddings.jsonl"},
            "catalog": {"count": 1, "file": "catalog.jsonl"},
            "a2l_links": {"count": 1, "file": "a2l_links.jsonl"},
            "a2l_refs": {"count": 1, "file": "a2l_refs.jsonl"},
        },
    }

    artifacts = [
        {
            "artifact_id": f"art-{i}",
            "content_hash": f"hash-{i}",
            "kind": "document",
            "size_bytes": 100,
            "metadata": {"n": i},
        }
        for i in range(2)
    ]
    documents = [
        {
            "ir_id": f"ir-{i}",
            "artifact_id": f"art-{i}",
            "ir_type": "document",
            "version": 1,
            "content": {"text": f"doc-{i}"},
            "content_hash": f"ir-hash-{i}",
        }
        for i in range(2)
    ]
    nodes = [
        {
            "node_id": "node-1",
            "project_id": project_id,
            "label": "Concept",
            "node_type": "concept",
            "content": {},
            "content_hash": "node-hash",
            "source_ir": "ir-0",
        }
    ]
    edges = [
        {
            "edge_id": "edge-1",
            "project_id": project_id,
            "source_id": "node-1",
            "target_id": "node-1",
            "relation_type": "related_to",
            "content": {},
        }
    ]
    embeddings = [{"vector": [0.1, 0.2], "metadata": {}, "document_id": "art-0"}]
    catalog = [{"name": "row-1", "project_id": project_id, "metadata": {}}]
    a2l_links = [
        {
            "knowledge_artifact_id": "art-0",
            "a2l_artifact_id": "a2l-1",
            "job_id": "j-1",
            "attempt_id": "att-1",
            "edge_kind": "derived",
        }
    ]
    a2l_refs = [{"artifact_id": "art-0", "a2l_hash": "h1", "a2l_id": "a2l-1", "source": "auto"}]

    rows_map = {
        "artifacts.jsonl": artifacts,
        "documents.jsonl": documents,
        "nodes.jsonl": nodes,
        "edges.jsonl": edges,
        "embeddings.jsonl": embeddings,
        "catalog.jsonl": catalog,
        "a2l_links.jsonl": a2l_links,
        "a2l_refs.jsonl": a2l_refs,
    }
    for name, rows in rows_map.items():
        (bundle / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    _stamp_modern_table_digests(
        bundle, manifest, with_signature=with_signature, version=version
    )

    manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest["hash"] = hashlib.sha256(manifest_bytes).hexdigest()
    manifest["signature"] = hmac.new(
        _SECRET.encode("utf-8"), manifest_bytes, hashlib.sha256
    ).hexdigest()
    if corrupt:
        manifest["signature"] = "bad-signature"
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if with_signature:
        (bundle / "signature.sig").write_text(manifest["signature"], encoding="utf-8")
    return bundle


# ── Engine tests ──────────────────────────────────────────────────────────


class TestManifestChecks:
    async def test_missing_manifest_raises(self, tmp_path):
        engine = KnowledgeImportEngine(store=_FakeStore())
        with pytest.raises(BundleFormatError, match="manifest.json"):
            await engine.import_project(tmp_path / "absent")

    async def test_wrong_format_raises(self, tmp_path):
        bundle = _write_bundle(tmp_path, fmt="other")
        engine = KnowledgeImportEngine(store=_FakeStore())
        with pytest.raises(BundleFormatError, match="format"):
            await engine.import_project(bundle)

    async def test_wrong_version_raises(self, tmp_path):
        bundle = _write_bundle(tmp_path, version="0.9")
        engine = KnowledgeImportEngine(store=_FakeStore())
        with pytest.raises(BundleFormatError, match="version"):
            await engine.import_project(bundle)

    async def test_corrupt_signature_detected(self, tmp_path):
        bundle = _write_bundle(tmp_path, with_signature=True, corrupt=True)
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key=_SECRET)
        with pytest.raises(BundleFormatError, match="integrity"):
            await engine.import_project(bundle)


@pytest.mark.parametrize(
    "manifest_json",
    ['["r4-kb"]', '"r4-kb"', "42", "true", "null"],
    ids=["list", "string", "number", "boolean", "null"],
)
@pytest.mark.asyncio
async def test_import_rejects_non_object_manifest(tmp_path, manifest_json):
    bundle = _write_bundle(tmp_path)
    (bundle / "manifest.json").write_text(manifest_json, encoding="utf-8")
    store = _FakeStore()
    catalog_store = MagicMock()
    raw_writer = AsyncMock()
    engine = KnowledgeImportEngine(
        store=store, catalog_store=catalog_store, raw_writer=raw_writer
    )

    with pytest.raises(BundleFormatError, match="manifest.*JSON object"):
        await engine.import_project(bundle, allow_unsigned=True)

    assert store.artifacts == []
    assert store.irs == []
    assert store.nodes == []
    assert store.edges == []
    assert store._pool.executed == []
    catalog_store.register_from_bundle.assert_not_called()
    raw_writer.assert_not_awaited()


class TestRestoreFlow:
    async def test_restore_core_tables(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        store = _FakeStore()
        engine = KnowledgeImportEngine(store=store)

        result = await engine.import_project(bundle, verify=False, allow_unsigned=True)

        assert result.project_id == "proj-a"
        assert result.artifact_count == 2
        assert result.document_count == 2
        assert result.node_count == 1
        assert result.edge_count == 1
        assert result.skipped_count == 0

    async def test_restore_aux_tables(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        store = _FakeStore()
        engine = KnowledgeImportEngine(store=store)

        result = await engine.import_project(bundle, verify=False, allow_unsigned=True)

        assert result.catalog_count == 1
        assert result.a2l_link_count == 1
        assert result.a2l_ref_count == 1

    async def test_legacy_embeddings_are_reported_not_imported(self, tmp_path):
        """The bundle's one legacy embeddings.jsonl row is not imported, and
        the result says so (N1): no per-project table holds it."""
        bundle = _write_bundle(tmp_path)
        store = _FakeStore()
        engine = KnowledgeImportEngine(store=store)

        result = await engine.import_project(bundle, verify=False, allow_unsigned=True)

        assert (result.embedding_count, result.legacy_embeddings_skipped) == (0, 1)
        assert result.degraded
        assert "embeddings not included" in result.degraded_reason
        assert not [q for q, _ in store._pool.executed if "memory_vectors" in q]

    async def test_retarget_rewrites_project_scope(self, tmp_path):
        bundle = _write_bundle(tmp_path, project_id="old-project")
        store = _FakeStore()
        engine = KnowledgeImportEngine(store=store)

        result = await engine.import_project(
            bundle, target_project_id="new-project", verify=False, allow_unsigned=True
        )

        assert result.project_id == "new-project"
        assert all(a["project_id"] == "new-project" for a in store.artifacts)
        assert all(n.project_id == "new-project" for n in store.nodes)
        # SQL tables carry the new scope in their bound params.
        # catalog:    (name, project, metadata)
        for _sql, params in store._pool.executed:
            assert "new-project" in params

    async def test_rerun_is_idempotently_skipped(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        store = _FakeStore()
        engine = KnowledgeImportEngine(store=store)

        await engine.import_project(bundle, verify=False, allow_unsigned=True)
        # The identity lookup now finds the first run's rows (same id, same hash).
        store._pool = _ConflictPool(
            {f"knowledge_artifacts:{a['artifact_id']}": a["content_hash"] for a in store.artifacts}
        )
        second = await engine.import_project(bundle, verify=False, allow_unsigned=True)

        # Same identity + same hash: skipped, and the rows stay theirs.
        assert second.artifact_count == 0
        assert second.skipped_count == 2
        assert second.deduped_artifacts == {}
        assert second.document_count == 2  # write-once API allows re-insert here

    async def test_integrity_verification_with_secret(self, tmp_path):
        bundle = _write_bundle(tmp_path, with_signature=False, corrupt=False)
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key=_SECRET)
        # Unsigned bundle is refused fail-closed even with a key configured.
        with pytest.raises(BundleFormatError, match="unsigned"):
            await engine.import_project(bundle)

    async def test_verified_bundle_passes_and_marks_flag(self, tmp_path):
        bundle = _write_bundle(tmp_path, with_signature=True)
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key=_SECRET)
        result = await engine.import_project(bundle)
        assert result.verified is True


class _ConflictConn(_FakeConn):
    """FakeConn that resolves identity lookups from a seeded map."""

    async def fetchrow(self, sql, *params):
        parent = self._parent
        if not hasattr(parent, "existing_hashes"):
            return None
        table = sql.split("FROM ", 1)[1].split(" ", 1)[0]
        existing = parent.existing_hashes.get(f"{table}:{params[0]}")
        if existing is None:
            return None
        return {"content_hash": existing, "kind": "document", "label": "L", "size_bytes": 1}


class _ConflictPool(_FakePool):
    def __init__(self, existing: dict) -> None:
        super().__init__()
        self.existing_hashes = existing

    def acquire(self):
        return _ConflictConn(self)


class TestCollisionAbort:
    """ADR-032 #4 (WP-17): same identity + different content_hash aborts."""

    def _engine(self, hash_map: dict) -> KnowledgeImportEngine:
        store = _FakeStore()
        store._pool = _ConflictPool(hash_map)
        return KnowledgeImportEngine(store=store)

    async def test_artifact_hash_conflict_aborts(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        engine = self._engine({"knowledge_artifacts:art-0": "different-hash-00000000"})
        with pytest.raises(BundleFormatError) as excinfo:
            await engine.import_project(bundle, allow_unsigned=True)
        msg = str(excinfo.value)
        assert '"knowledge_artifacts"' in msg and '"art-0"' in msg
        assert "different-hash-00000000"[:12] in msg

    async def test_node_hash_conflict_aborts(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        engine = self._engine({"knowledge_nodes:node-1": "other-hash-11111111"})
        with pytest.raises(BundleFormatError) as excinfo:
            await engine.import_project(bundle, allow_unsigned=True)
        assert '"knowledge_nodes"' in str(excinfo.value)
        assert '"node-1"' in str(excinfo.value)

    async def test_same_hash_identity_skips_and_restores_rest(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        store = _FakeStore()
        store._pool = _ConflictPool({"knowledge_artifacts:art-0": "hash-0"})
        engine = KnowledgeImportEngine(store=store)
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.artifact_count == 1  # art-0 skipped, art-1 restored
        assert len(store.artifacts) == 1
        assert store.artifacts[0]["content_hash"] == "hash-1"


class TestCrossStoreRoundTrip:
    """G-P2-6 (this round's leg): export from store A → import into store B.

    Engine-level cross-store round-trip; a live two-site probe is queued in
    Phase-2 live checks.
    """

    async def test_export_from_a_then_import_into_b(self, tmp_path):
        from umrs.knowledge.bundle_export import KnowledgeExportEngine

        store_a = MagicMock()
        store_a.list_artifacts = AsyncMock(
            return_value=(
                [
                    SimpleNamespace(
                        artifact_id="a1",
                        content_hash="h1",
                        kind="document",
                        project_id="x",
                        source_ref="s",
                        size_bytes=1,
                        mime_type="text/plain",
                        status="active",
                        metadata={},
                        created_at=None,
                        updated_at=None,
                    )
                ],
                1,
            )
        )
        store_a.list_irs = AsyncMock(return_value=[])
        store_a.list_nodes = AsyncMock(
            return_value=[
                SimpleNamespace(
                    node_id="n1",
                    project_id="x",
                    label="L",
                    node_type="concept",
                    content={},
                    content_hash="nh1",
                    source_ir="",
                    graph_id="",
                    status="established",
                    confidence=0.0,
                    created_at=None,
                    updated_at=None,
                )
            ]
        )
        store_a.list_edges = AsyncMock(return_value=[])
        store_a._pool = _FakePool()

        exporter = KnowledgeExportEngine(
            store=store_a, output_dir=tmp_path, secret_key=_SECRET, allow_unsigned=False
        )
        result_a = await exporter.export_project("x")
        assert result_a.signature

        store_b = _FakeStore()
        store_b._pool = _ConflictPool({})
        importer = KnowledgeImportEngine(store=store_b, secret_key=_SECRET)
        result_b = await importer.import_project(tmp_path / "x", allow_unsigned=False)

        assert result_b.verified is True
        assert store_b.artifacts and store_b.artifacts[0]["artifact_id"] == "a1"
        assert any(n.node_id == "n1" for n in store_b.nodes)


class _RaiseConn(_FakeConn):
    async def fetchrow(self, _sql, *_params):
        raise RuntimeError("pool probe exploded")


class _RaisePool(_FakePool):
    def acquire(self):
        return _RaiseConn(self)


class TestCollisionDegradationMarker:
    """Degraded identity lookup is operator-visible (WP-18 review item)."""

    async def test_degraded_lookup_marks_result(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        store = _FakeStore()
        store._pool = _RaisePool()
        engine = KnowledgeImportEngine(store=store)
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.collision_checks_degraded == 2  # artifacts + nodes, per table
        assert result.to_dict()["collision_checks_degraded"] == 2


class TestUnsignedPolicy:
    """G-P2-3 fail-closed rules (ADR-032 amendment 2026-09)."""

    async def test_unsigned_refused_without_optout(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        engine = KnowledgeImportEngine(store=_FakeStore())
        with pytest.raises(BundleFormatError, match="unsigned"):
            await engine.import_project(bundle)

    async def test_unsigned_restored_with_optout(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.unsigned is True
        assert result.verified is False

    async def test_signed_without_key_refused_without_optout(self, tmp_path):
        bundle = _write_bundle(tmp_path, with_signature=True)
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key="")
        with pytest.raises(BundleFormatError, match="cannot verify"):
            await engine.import_project(bundle)

    async def test_signed_without_key_restored_with_optout(self, tmp_path):
        bundle = _write_bundle(tmp_path, with_signature=True)
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key="")
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.unsigned is True


class TestLegacyVersions:
    """Readers accept 1.0/1.1 bundles; writers only emit 1.2 (G-P2-4)."""

    async def test_legacy_1_1_accepted(self, tmp_path):
        bundle = _write_bundle(tmp_path, version="1.1")
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.project_id == "proj-a"
        assert result.embedding_pin is False

    async def test_v1_2_embedding_pin_reported(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        manifest_path = bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["embedding"] = {
            "model": "intfloat/e5-base-v2",
            "model_path": "/models/e5-base-v2",
            "revision": "",
            "dimensions": 1024,
            "distance": "cosine",
            "normalization": "unknown",
            "pending": False,
        }
        manifest_path.write_text(json.dumps(manifest))
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.embedding_pin is True


# ── Route tests ───────────────────────────────────────────────────────────

# Server-path restore is admin-only in every mode (H-1, 2026-10-17): these
# tests used to call it anonymously, which mvp mode let through. They now send
# the mvp admin headers (legacy trust; strict needs the gateway HMAC).
_ADMIN = {
    "X-User-ID": "ops",
    "X-Verified-Project-ID": "ops",
    "X-Verified-Is-Admin": "true",
}


@pytest.fixture
def app(tmp_path, monkeypatch) -> FastAPI:
    app = FastAPI()
    app.include_router(restore_router)
    app.state.umrs_db_pool = _FakePool()
    app.state.umrs_knowledge_asyncpg_pool = _FakePool()
    monkeypatch.delenv("UMRS_SECRET_KEY", raising=False)
    return app


class TestRestoreRoute:
    def test_503_without_pool(self, monkeypatch):
        # Hermetic "no DSN" state: the DSN resolver builds a component DSN
        # from POSTGRES_* / DB_* env when present (CI sets them deliberately).
        for var in (
            "UMRS_DATA_CATALOG_DB",
            "DATABASE_URL",
            "DB_HOST",
            "DB_PORT",
            "UMRS_JOBS_DB",
            "POSTGRES_PORT",
            "POSTGRES_DB",
            "DB_SUPERUSER",
            "DB_SUPERUSER_PASSWORD",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
        ):
            monkeypatch.delenv(var, raising=False)
        bare = FastAPI()
        bare.include_router(restore_router)
        client = TestClient(bare)
        resp = client.post("/umrs/knowledge/restore", json={"bundle_dir": "/tmp/x"}, headers=_ADMIN)
        assert resp.status_code == 503

    def test_route_happy_path(self, app, tmp_path):
        bundle = _write_bundle(tmp_path)
        client = TestClient(app)
        resp = client.post(
            "/umrs/knowledge/restore",
            json={"bundle_dir": str(bundle), "allow_unsigned": True},
            headers=_ADMIN,
        )
        assert resp.status_code == 200, resp.text
        payload = resp.json()["restore"]
        assert payload["artifact_count"] == 2
        assert payload["node_count"] == 1

    def test_route_maps_format_error_to_400(self, app, tmp_path):
        bad = _write_bundle(tmp_path, version="0.1")
        client = TestClient(app)
        resp = client.post(
            "/umrs/knowledge/restore",
            json={"bundle_dir": str(bad), "allow_unsigned": True},
            headers=_ADMIN,
        )
        assert resp.status_code == 400


# ── V-05 / D-23: reference consumption (skills + mcp_configs) ────────────


class _FakeSkillStore:
    def __init__(self, have: set | None = None):
        self.rows = have if have is not None else set()
        self.registered = []

    def get_skill_by_name(self, name, scope, owner_id, project_id=None):
        del owner_id, project_id  # cross-project lookup: test_h10b_followups.py
        return object() if (scope.value, name) in self.rows else None

    def register_skill(
        self, *, name, version, scope, owner_id, project_id, skill_md, manifest, enabled
    ):
        del owner_id, skill_md
        self.registered.append(
            {
                "name": name,
                "version": version,
                "scope": scope.value,
                "project_id": project_id,
                "manifest": manifest,
                "enabled": enabled,
            }
        )
        self.rows.add((scope.value, name))


class _FakeMCPStore:
    from umrs.mcp.store import MCPServerNotFoundError as _NotFound

    def __init__(self, present: set | None = None):
        self.present = present or set()

    def get_server_by_name(self, name):
        if name not in self.present:
            raise self._NotFound(name)
        return object()


_REFS = [
    {"ref": "project:rag-literature", "version_pin": "1.0.0", "scope": "project"},
    {"ref": "system:hpc", "version_pin": "2.1.0", "scope": "system"},
]
_MCPS = [
    {"ref": "microscope-ctl", "version_pin": "0.3.0"},
    {"ref": "unknown-tool", "version_pin": ""},
]


class TestReferenceConsumption:
    """An import tells the install which skills it owns and which MCP
    servers Hatchling still has to fetch (D-23) — never silently."""

    async def test_skill_refs_registered_as_disabled_stubs(self, tmp_path):
        bundle = _write_bundle(tmp_path, skills=_REFS)
        skills = _FakeSkillStore()
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key="", skill_store=skills)
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.skill_refs_imported == 2
        stubs = {s["name"]: s for s in skills.registered}
        assert stubs["rag-literature"]["project_id"] == "proj-a"
        assert stubs["rag-literature"]["version"] == "1.0.0"
        assert stubs["rag-literature"]["enabled"] is False
        assert stubs["rag-literature"]["manifest"]["_bundle_ref"] is True

    async def test_existing_skill_rows_never_stomped(self, tmp_path):
        bundle = _write_bundle(tmp_path, skills=_REFS)
        skills = _FakeSkillStore(have={("project", "rag-literature")})
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key="", skill_store=skills)
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.skill_refs_imported == 1  # only system:hpc
        assert result.skill_refs_existing == 1
        assert [s["name"] for s in skills.registered] == ["hpc"]

    async def test_mcp_refs_resolved_and_missing_reported(self, tmp_path):
        bundle = _write_bundle(tmp_path, mcp_configs=_MCPS)
        mcps = _FakeMCPStore(present={"microscope-ctl"})
        engine = KnowledgeImportEngine(store=_FakeStore(), secret_key="", mcp_store=mcps)
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.mcp_refs_present == 1
        assert result.mcp_refs_missing == ["unknown-tool"]

    async def test_missing_stores_defers_never_crashes(self, tmp_path):
        bundle = _write_bundle(tmp_path, skills=_REFS, mcp_configs=_MCPS)
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.reference_stores_deferred is True
        assert result.skill_refs_imported == 0

    async def test_result_dict_carries_reference_counts(self, tmp_path):
        bundle = _write_bundle(tmp_path, skills=_REFS, mcp_configs=_MCPS)
        engine = KnowledgeImportEngine(
            store=_FakeStore(),
            skill_store=_FakeSkillStore(),
            mcp_store=_FakeMCPStore(),
        )
        result = await engine.import_project(bundle, allow_unsigned=True)
        d = result.to_dict()
        assert d["skill_refs_imported"] == 2
        assert d["mcp_refs_missing"] == ["microscope-ctl", "unknown-tool"]


# ── D-40/D-39 tie: catalog row round-trip ────────────────────────────────


class _FakeCatalogStore:
    def __init__(self):
        self.registered: list[dict] = []

    def register_from_bundle(self, spec, *, owner_id):
        self.registered.append({"spec": spec, "owner_id": owner_id})
        return {"catalog_id": "scat-x"}


class TestCatalogRoundTrip:
    async def test_catalog_block_registers_row(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        import json as _json

        manifest_path = bundle / "manifest.json"
        manifest = _json.loads(manifest_path.read_text())
        manifest["catalog"] = {
            "name": "mof-defects",
            "version": "0.3.0",
            "licence": "CC-BY-4.0",
            "contributors": ["alice"],
            "description": "defect catalog",
        }
        manifest_path.write_text(_json.dumps(manifest))
        catalogs = _FakeCatalogStore()
        engine = KnowledgeImportEngine(store=_FakeStore(), catalog_store=catalogs)
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.catalog_registered is True
        spec, owner = catalogs.registered[0]["spec"], catalogs.registered[0]["owner_id"]
        assert spec["name"] == "mof-defects"
        assert spec["version"] == "0.3.0"
        assert spec["licence"] == "CC-BY-4.0"
        assert spec["contributors"] == ["alice"]
        assert owner == "bundle-import"

    async def test_no_block_or_store_is_quiet_noop(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.catalog_registered is False
        assert result.to_dict()["catalog_registered"] is False

    async def test_store_fault_never_crash_restore(self, tmp_path):
        bundle = _write_bundle(tmp_path)
        import json as _json

        manifest_path = bundle / "manifest.json"
        manifest = _json.loads(manifest_path.read_text())
        manifest["catalog"] = {"name": "broken"}
        manifest_path.write_text(_json.dumps(manifest))

        class _Boom:
            def register_from_bundle(self, spec, *, owner_id):
                del spec, owner_id
                raise RuntimeError("db down")

        engine = KnowledgeImportEngine(store=_FakeStore(), catalog_store=_Boom())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.catalog_registered is False


# ── D-41: 1.x -> 1.2 transforming upgrade ────────────────────────────────


class TestLegacyUpgrade:
    async def test_1_1_bundle_restores_with_backfill(self, tmp_path):
        bundle = _write_bundle(tmp_path, version="1.1")
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.upgraded_from == "1.1"
        assert result.to_dict()["upgraded_from"] == "1.1"
        # manifest.json untouched without write_upgrade
        import json as _json

        manifest = _json.loads((bundle / "manifest.json").read_text())
        assert manifest["version"] == "1.1"

    async def test_1_2_bundle_reports_no_upgrade(self, tmp_path):
        bundle = _write_bundle(tmp_path, version="1.2")
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True)
        assert result.upgraded_from == ""

    async def test_write_upgrade_rewrites_manifest_and_drops_signature(self, tmp_path):
        import json as _json

        bundle = _write_bundle(tmp_path, version="1.0", with_signature=True)
        (bundle / "signature.sig").write_text("stale", encoding="utf-8")
        engine = KnowledgeImportEngine(store=_FakeStore())
        result = await engine.import_project(bundle, allow_unsigned=True, write_upgrade=True)
        assert result.upgraded_from == "1.0"
        manifest = _json.loads((bundle / "manifest.json").read_text())
        rewritten = {k: manifest.get(k) for k in ("version", "unsigned", "skills", "mcp_configs")}
        assert rewritten == {"version": "1.2", "unsigned": True, "skills": [], "mcp_configs": []}
        # signature dropped; back-filled blocks present for the consume legs
        assert {"hash", "signature"}.isdisjoint(manifest)
        assert {"ownership", "embedding"} <= set(manifest)
        assert not (bundle / "signature.sig").exists()
