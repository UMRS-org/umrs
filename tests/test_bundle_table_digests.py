"""Bundle integrity covers table CONTENTS (2026-09-24).

Before, the HMAC signature covered only manifest.json (table names + counts),
so a signed bundle whose artifacts/nodes/edges rows were edited still
verified. The signed manifest now pins each table file's sha256.
"""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest
from umrs.knowledge.bundle_collisions import BundleFormatError
from umrs.knowledge.bundle_export import (
    stamp_table_digests,
    tables_pinned,
    verify_bundle_integrity,
)
from umrs.knowledge.bundle_import import KnowledgeImportEngine

_KEY = "k"


def _signed_bundle(tmp_path, *, pin=True, file_name="nodes.jsonl", count=1):
    bundle = tmp_path / "b"
    bundle.mkdir()
    (bundle / "nodes.jsonl").write_text('{"node_id": "n1", "label": "true"}\n')
    manifest = {
        "format": "r4-kb",
        "version": "1.2",
        "project_id": "p",
        "tables": {"nodes": {"count": count, "file": file_name}},
    }
    if pin:
        stamp_table_digests(manifest, bundle)
    body = json.dumps(manifest, sort_keys=True).encode()
    manifest["hash"] = hashlib.sha256(body).hexdigest()
    manifest["signature"] = hmac.new(_KEY.encode(), body, hashlib.sha256).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    (bundle / "signature.sig").write_text(manifest["signature"])
    return bundle


def test_signed_bundle_with_pinned_tables_verifies(tmp_path):
    bundle = _signed_bundle(tmp_path)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert tables_pinned(manifest)
    assert verify_bundle_integrity(bundle, _KEY) is True


def test_an_edited_table_row_fails_verification(tmp_path):
    bundle = _signed_bundle(tmp_path)
    (bundle / "nodes.jsonl").write_text('{"node_id": "n1", "label": "forged"}\n')
    assert verify_bundle_integrity(bundle, _KEY) is False


def test_a_missing_table_file_fails_verification(tmp_path):
    bundle = _signed_bundle(tmp_path)
    (bundle / "nodes.jsonl").unlink()
    assert verify_bundle_integrity(bundle, _KEY) is False


def test_pre_digest_bundles_still_verify_but_are_not_pinned(tmp_path):
    bundle = _signed_bundle(tmp_path, pin=False)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert not tables_pinned(manifest)
    assert verify_bundle_integrity(bundle, _KEY) is True


def test_a_pinned_entry_naming_a_path_fails(tmp_path):
    bundle = _signed_bundle(tmp_path)
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["tables"]["nodes"]["file"] = "../nodes.jsonl"
    manifest.pop("hash")
    manifest.pop("signature")
    body = json.dumps(manifest, sort_keys=True).encode()
    manifest["hash"] = hashlib.sha256(body).hexdigest()
    manifest["signature"] = hmac.new(_KEY.encode(), body, hashlib.sha256).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    (bundle / "signature.sig").write_text(manifest["signature"])
    assert verify_bundle_integrity(bundle, _KEY) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [0, 2], ids=["fewer", "more"])
async def test_declared_table_count_mismatch_is_refused(tmp_path, declared):
    bundle = _signed_bundle(tmp_path, count=declared)

    class _Store:
        _pool = None

        def __getattr__(self, name):
            raise AssertionError(f"import reached store.{name} before refusal")

    engine = KnowledgeImportEngine(store=_Store(), secret_key=_KEY)
    with pytest.raises(BundleFormatError, match=r"row count.*nodes\.jsonl"):
        await engine.import_project(bundle)


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["true", "false"])
async def test_signed_manifest_rejects_boolean_table_count(tmp_path, declared):
    bundle = _signed_bundle(tmp_path, count=declared)

    class _Store:
        @property
        def _pool(self):
            raise AssertionError("import reached store before boolean-count refusal")

        def __getattr__(self, name):
            raise AssertionError(f"import reached store.{name} before refusal")

    engine = KnowledgeImportEngine(store=_Store(), secret_key=_KEY)
    with pytest.raises(BundleFormatError, match=r"row count.*nodes\.jsonl"):
        await engine.import_project(bundle)


@pytest.mark.asyncio
@pytest.mark.parametrize("matching_last", [False, True], ids=["matching-first", "matching-last"])
async def test_signed_manifest_rejects_ambiguous_table_schema(tmp_path, matching_last):
    bundle = _signed_bundle(tmp_path)
    manifest = json.loads((bundle / "manifest.json").read_text())
    matching = manifest["tables"]["nodes"]
    mismatched_count = {**matching, "count": 2}
    entries = [("edges", mismatched_count), ("nodes", matching)]
    if not matching_last:
        entries.reverse()
    manifest["tables"] = dict(entries)
    manifest.pop("hash")
    manifest.pop("signature")
    body = json.dumps(manifest, sort_keys=True).encode()
    manifest["hash"] = hashlib.sha256(body).hexdigest()
    manifest["signature"] = hmac.new(_KEY.encode(), body, hashlib.sha256).hexdigest()
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    (bundle / "signature.sig").write_text(manifest["signature"])
    assert verify_bundle_integrity(bundle, _KEY) is True

    class _Store:
        @property
        def _pool(self):
            raise AssertionError("import reached store before schema refusal")

        def __getattr__(self, name):
            raise AssertionError(f"import reached store.{name} before schema refusal")

    engine = KnowledgeImportEngine(store=_Store(), secret_key=_KEY)
    with pytest.raises(BundleFormatError) as raised:
        await engine.import_project(bundle)
    assert str(raised.value) == (
        "bundle manifest has ambiguous table schema (refused before any write): "
        "table file(s) named by multiple logical tables: nodes.jsonl"
    )


@pytest.mark.asyncio
async def test_verified_import_rejects_unpinned_empty_table_file(tmp_path):
    bundle = _signed_bundle(tmp_path)
    (bundle / "edges.jsonl").write_bytes(b"")
    assert verify_bundle_integrity(bundle, _KEY) is True

    class _Store:
        @property
        def _pool(self):
            raise AssertionError("import reached store before empty-table refusal")

        def __getattr__(self, name):
            raise AssertionError(f"import reached store.{name} before refusal")

    engine = KnowledgeImportEngine(store=_Store(), secret_key=_KEY)
    with pytest.raises(BundleFormatError) as raised:
        await engine.import_project(bundle)
    assert str(raised.value) == (
        "bundle carries table file(s) its signed manifest does not cover "
        "(refused before any write): edges.jsonl"
    )
