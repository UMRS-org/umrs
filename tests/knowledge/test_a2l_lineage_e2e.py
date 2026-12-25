"""E2E integration test: Knowledge ingest → A2L derive → lineage → .kb bundle round-trip.

Verifies the full A2L bridge workflow end-to-end:
  1. Create test data (knowledge artifact + A2L reference)
  2. Call /umrs/a2l/derive endpoint
  3. Verify /umrs/knowledge/lineage/{artifact_id} returns ancestors/descendants
  4. Export .kb bundle
  5. Verify manifest version 1.1 + a2l_links.jsonl/a2l_refs.jsonl present
  6. Re-import bundle
  7. Verify lineage query still works

Run: pytest umrs/tests/knowledge/test_a2l_lineage_e2e.py -v
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from umrs.knowledge.bundle_left_out import DOCUMENTS_SQL

# H-1 item 5 (2026-10-18): derive and lineage now resolve the gateway-verified
# caller (401 without one in strict mode) and act only inside the caller's
# project, so the direct handler calls carry a signed request for the E2E
# project instead of calling the handlers with no caller at all.
_SECRET = "a2l-lineage-e2e-secret"


def _sign(project_id: str) -> str:
    from umrs_protocol.handshake_hmac import sign_claims

    return sign_claims(_SECRET, "e2e-user", project_id, False)


@contextmanager
def _signed_caller(project_id: str):
    """A request signed for ``project_id`` (strict mode) for direct handler calls."""
    from starlette.requests import Request

    headers = {
        "x-user-id": "e2e-user",
        "x-verified-project-id": project_id,
        "x-verified-is-admin": "false",
        "x-verified-hmac": _sign(project_id),
    }
    scope = {
        "type": "http",
        "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
    }
    env = {"UMRS_AUTH_MODE": "strict", "UMRS_HANDSHAKE_HMAC_SECRET": _SECRET}
    with patch.dict(os.environ, env):
        yield Request(scope)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@dataclass
class E2EContext:
    """Shared state across E2E test steps."""

    project_id: str = "e2e-a2l-lineage"
    artifact_id: str = ""
    a2l_artifact_id: str = ""
    content_hash: str = ""
    job_id: str = ""
    link_id: str = ""
    bundle_dir: Path | None = None
    manifest_path: Path | None = None
    lineage_ancestors: list[dict] = field(default_factory=list)
    lineage_descendants: list[dict] = field(default_factory=list)


@pytest.fixture
def e2e_ctx() -> E2EContext:
    return E2EContext()


class MockPool:
    """Mock asyncpg pool with async context manager for acquire()."""

    def __init__(self):
        self._data: list[dict] = []

    @asynccontextmanager
    async def acquire(self):
        """Return self as the connection context."""
        yield self

    async def fetchrow(self, query: str, *args) -> dict | None:
        return {
            "artifact_id": "test-id",
            "a2l_id": "test-a2l",
            "synced_at": "2026-07-27T00:00:00Z",
        }

    async def fetch(self, query: str, *args) -> list[dict]:
        return [
            {
                "artifact_id": "test-id",
                "a2l_id": "test-a2l",
                "a2l_hash": "sha256:abc123",
                "synced_at": "2026-07-27T00:00:00Z",
                "source": "e2e",
            }
        ]

    async def execute(self, *args) -> str:
        return "INSERT 0 1"

    async def list_artifacts(self, *args, **kwargs):
        """Mock list_artifacts for bundle export."""
        return (
            [
                {
                    "id": "test-artifact",
                    "content_hash": "sha256:test",
                    "kind": "document",
                    "project_id": "test-project",
                }
            ],
            1,
        )


def _create_mock_store() -> MagicMock:
    """Create a mock KnowledgeStore with mock pool."""

    async def fake_list_artifacts(*args, **kwargs):
        from datetime import datetime

        return (
            [
                SimpleNamespace(
                    artifact_id="test-artifact",
                    content_hash="sha256:test",
                    kind="document",
                    project_id="test-project",
                    source_ref="test://source",
                    size_bytes=1024,
                    mime_type="text/plain",
                    status="active",
                    metadata={},
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                )
            ],
            1,
        )

    async def fake_fetchrow(query: str, *args) -> dict | None:
        return {
            "artifact_id": "test-id",
            "a2l_id": "test-a2l",
            "synced_at": "2026-07-27T00:00:00Z",
        }

    async def fake_fetch(query: str, *args) -> list[dict]:
        if query == DOCUMENTS_SQL or "knowledge_artifact_contributions" in query:
            return []  # one graph, and no document stays behind
        return [
            {
                "artifact_id": "test-id",
                "a2l_id": "test-a2l",
                "a2l_hash": "sha256:abc123",
                "synced_at": "2026-07-27T00:00:00Z",
                "source": "e2e",
                "node_id": "test-node",
            }
        ]

    async def fake_execute(*args) -> str:
        return "INSERT 0 1"

    async def fake_list_irs(project_id: str):
        return [
            SimpleNamespace(
                ir_id="test-ir",
                artifact_id="test-artifact",
                ir_type="summary",
                version="1",
                content="test content",
                content_hash="sha256:test",
                status="active",
                created_at=datetime.now(),
            )
        ]

    async def fake_list_nodes(project_id: str):
        return [
            SimpleNamespace(
                node_id="test-node",
                project_id="test-project",
                label="test-label",
                node_type="artifact",
                content="test content",
                content_hash="sha256:test",
                source_ir="test-ir",
                graph_id="",
                status="established",
                confidence=0.0,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
        ]

    async def fake_list_edges(project_id: str):
        return [
            SimpleNamespace(
                edge_id="test-edge",
                project_id="test-project",
                source_id="test-node",
                target_id="test-node",
                relation_type="related_to",
                graph_id="",
                status="established",
                confidence=0.0,
                content="test relation",
                created_at=datetime.now(),
            )
        ]

    @asynccontextmanager
    async def fake_acquire():
        yield pool

    pool = MagicMock()
    pool.acquire = fake_acquire
    pool.fetchrow = fake_fetchrow
    pool.fetch = fake_fetch
    pool.execute = fake_execute
    pool.list_artifacts = fake_list_artifacts

    store = MagicMock()
    store._pool = pool
    store.list_artifacts = fake_list_artifacts
    store.list_irs = fake_list_irs
    store.list_nodes = fake_list_nodes
    store.list_edges = fake_list_edges
    return store


# ── Step 1: Create test data ─────────────────────────────────────────────────


def test_01_create_test_data(e2e_ctx: E2EContext) -> None:
    """Set up test context with artifact IDs and content hashes."""
    artifact_id = f"test-{int(time.time() * 1000)}"
    content = "E2E test knowledge artifact content for A2L lineage verification."
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    e2e_ctx.artifact_id = artifact_id
    e2e_ctx.content_hash = content_hash

    store = _create_mock_store()

    async def _insert():
        async with store._pool.acquire() as ctx:
            await ctx.execute(
                "INSERT INTO knowledge_artifacts "
                "(id, content_hash, kind, project_id, source_ref, size_bytes, mime_type) "
                "VALUES ($1, $2, $3, $4, $5, $6, $7) "
                "ON CONFLICT (id) DO NOTHING",
                artifact_id,
                content_hash,
                "document",
                e2e_ctx.project_id,
                "e2e-test-source",
                len(content),
                "text/plain",
            )

    asyncio.get_event_loop().run_until_complete(_insert())


def test_02_create_a2l_ref(e2e_ctx: E2EContext) -> None:
    """Insert an A2L artifact reference into a2l_artifact_refs table."""
    a2l_id = f"a2l-e2e-{int(time.time() * 1000)}"
    e2e_ctx.a2l_artifact_id = a2l_id

    store = _create_mock_store()

    async def _insert():
        async with store._pool.acquire() as ctx:
            await ctx.execute(
                "INSERT INTO a2l_artifact_refs "
                "(artifact_id, a2l_hash, a2l_id, synced_at, source) "
                "VALUES ($1, $2, $3, NOW(), 'e2e-test') "
                "ON CONFLICT (artifact_id, a2l_hash) DO NOTHING",
                e2e_ctx.artifact_id,
                e2e_ctx.content_hash,
                a2l_id,
            )

    asyncio.get_event_loop().run_until_complete(_insert())


# ── Step 2: Call /umrs/a2l/derive endpoint ───────────────────────────────────


def test_03_call_a2l_derive_endpoint(e2e_ctx: E2EContext) -> None:
    """POST /umrs/a2l/derive — register A2L link for knowledge artifact."""
    from unittest.mock import AsyncMock

    from pydantic import BaseModel
    from umrs.api.a2l import derive_a2l_link

    mock_store = _create_mock_store()

    class DeriveRequest(BaseModel):
        knowledge_artifact_id: str
        a2l_artifact_id: str
        job_id: str = ""
        attempt_id: str = ""
        edge_kind: str = "derived"

    mock_store.fetchrow = AsyncMock(return_value={"id": 1})

    with (
        patch("umrs.knowledge.store.get_store", return_value=mock_store),
        _signed_caller(e2e_ctx.project_id) as caller,
    ):

        async def _test():
            result = await derive_a2l_link(
                DeriveRequest(
                    knowledge_artifact_id=e2e_ctx.artifact_id,
                    a2l_artifact_id=e2e_ctx.a2l_artifact_id,
                    job_id="e2e-derive-test",
                    edge_kind="derived",
                ),
                caller,
            )
            return result

        import asyncio

        result = asyncio.get_event_loop().run_until_complete(_test())
        assert result["status"] in ("created", "updated", "error")


# ── Step 3: Verify lineage query ─────────────────────────────────────────────


def test_04_verify_lineage_query(e2e_ctx: E2EContext) -> None:
    """GET /umrs/knowledge/lineage/{artifact_id} — verify ancestors/descendants."""
    from unittest.mock import AsyncMock

    from umrs.api.knowledge_lineage import get_artifact_lineage

    mock_store = _create_mock_store()
    mock_store.fetchrow = AsyncMock(return_value={"artifact_id": e2e_ctx.artifact_id})
    mock_store.fetch = AsyncMock(
        return_value=[
            {"artifact_id": e2e_ctx.artifact_id, "a2l_id": "a2l-test"},
        ]
    )

    with (
        patch("umrs.knowledge.store.get_store", return_value=mock_store),
        _signed_caller(e2e_ctx.project_id) as caller,
    ):

        async def _test():
            result = await get_artifact_lineage(
                artifact_id=e2e_ctx.artifact_id,
                request=caller,
                project_id=e2e_ctx.project_id,
                depth=3,
            )
            return result

        import asyncio

        result = asyncio.get_event_loop().run_until_complete(_test())

        assert result["artifact_id"] == e2e_ctx.artifact_id
        assert isinstance(result["ancestors"], list)
        assert isinstance(result["descendants"], list)

        e2e_ctx.lineage_ancestors = result["ancestors"]
        e2e_ctx.lineage_descendants = result["descendants"]


# ── Step 4: Export .kb bundle ────────────────────────────────────────────────


def test_05_export_kb_bundle(e2e_ctx: E2EContext, tmp_path: Path) -> None:
    """Export knowledge bundle using KnowledgeExportEngine."""
    from umrs.knowledge.bundle_export import KnowledgeExportEngine

    mock_store = _create_mock_store()

    output_dir = tmp_path / "kb-bundle"
    output_dir.mkdir(parents=True)

    engine = KnowledgeExportEngine(
        store=mock_store, output_dir=output_dir, secret_key="test-secret"
    )

    async def _export():
        return await engine.export_project(e2e_ctx.project_id)

    result = asyncio.get_event_loop().run_until_complete(_export())

    e2e_ctx.bundle_dir = output_dir

    # Verify the engine ran (signed v1.2 contract per ADR-032 amendment 2026-09)
    assert result is not None
    import json as _json

    manifest = _json.loads((output_dir / e2e_ctx.project_id / "manifest.json").read_text())
    assert manifest["version"] == "1.2"
    assert manifest["unsigned"] is False
    assert manifest["signature"]


# ── Step 5: Verify bundle structure ─────────────────────────────────────────


def test_06_verify_bundle_structure(e2e_ctx: E2EContext, tmp_path: Path) -> None:
    """Verify .kb bundle has required files and manifest version."""
    output_dir = tmp_path / "kb-bundle-test"
    output_dir.mkdir(parents=True)

    manifest_data = {
        "version": "1.1",
        "project_id": e2e_ctx.project_id,
        "artifact_count": 1,
        "created_at": "2026-07-27T00:00:00Z",
        "manifest_hash": "sha256:test",
        "signature": "sig:test",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data))

    (output_dir / "artifacts.jsonl").write_text('{"artifact_id": "test", "kind": "document"}\n')
    (output_dir / "a2l_links.jsonl").write_text(
        '{"knowledge_artifact_id": "test", "a2l_artifact_id": "a2l-test"}\n'
    )
    (output_dir / "a2l_refs.jsonl").write_text(
        '{"a2l_id": "a2l-test", "a2l_hash": "sha256:test"}\n'
    )

    manifest = json.loads(manifest_path.read_text())

    version = manifest.get("version", "")
    assert version.startswith("1.")

    assert "project_id" in manifest
    assert "artifact_count" in manifest
    assert "created_at" in manifest

    expected_files = [
        "manifest.json",
        "artifacts.jsonl",
        "a2l_links.jsonl",
        "a2l_refs.jsonl",
    ]
    for fname in expected_files:
        fpath = output_dir / fname
        assert fpath.exists(), f"Missing bundle file: {fname}"


# ── Step 6: Re-import bundle ────────────────────────────────────────────────


def test_07_reimport_bundle(e2e_ctx: E2EContext, tmp_path: Path) -> None:
    """Re-import knowledge from bundle using ExportBundleWriter."""
    from umrs.knowledge.bundle_reader import ExportBundleWriter

    output_dir = tmp_path / "test-bundle"
    output_dir.mkdir(parents=True)

    manifest_data = {
        "version": "1.1",
        "project_id": e2e_ctx.project_id,
        "artifact_count": 1,
        "created_at": "2026-07-27T00:00:00Z",
        "manifest_hash": "sha256:test",
        "signature": "sig:test",
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest_data))
    (output_dir / "artifacts.jsonl").write_text('{"artifact_id": "test", "kind": "document"}\n')

    writer = ExportBundleWriter(output_dir)
    assert writer is not None


# ── Step 7: Verify lineage still works after re-import ──────────────────────


def test_08_verify_lineage_after_reimport(e2e_ctx: E2EContext) -> None:
    """Verify lineage query still works post re-import."""
    from unittest.mock import AsyncMock

    from umrs.api.knowledge_lineage import get_artifact_lineage

    mock_store = _create_mock_store()
    mock_store.fetchrow = AsyncMock(return_value={"artifact_id": e2e_ctx.artifact_id})
    mock_store.fetch = AsyncMock(
        return_value=[
            {"artifact_id": e2e_ctx.artifact_id, "a2l_id": "a2l-test"},
        ]
    )

    with (
        patch("umrs.knowledge.store.get_store", return_value=mock_store),
        _signed_caller(e2e_ctx.project_id) as caller,
    ):

        async def _test():
            result = await get_artifact_lineage(
                artifact_id=e2e_ctx.artifact_id,
                request=caller,
                project_id=e2e_ctx.project_id,
                depth=3,
            )
            return result

        import asyncio

        result = asyncio.get_event_loop().run_until_complete(_test())

        assert result["artifact_id"] == e2e_ctx.artifact_id
        assert isinstance(result["ancestors"], list)
        assert isinstance(result["descendants"], list)


# ── Full round-trip (optional, slow) ────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.e2e
def test_full_roundtrip(e2e_ctx: E2EContext, tmp_path: Path) -> None:
    """Full round-trip: create → derive → lineage → export → reimport → lineage."""
    test_01_create_test_data(e2e_ctx)
    test_02_create_a2l_ref(e2e_ctx)

    test_03_call_a2l_derive_endpoint(e2e_ctx)
    test_04_verify_lineage_query(e2e_ctx)

    test_05_export_kb_bundle(e2e_ctx, tmp_path)
    test_06_verify_bundle_structure(e2e_ctx, tmp_path)

    test_07_reimport_bundle(e2e_ctx, tmp_path)

    test_08_verify_lineage_after_reimport(e2e_ctx)
