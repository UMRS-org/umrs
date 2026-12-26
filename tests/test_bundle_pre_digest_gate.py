"""Regression tests for refusing verified bundles without table digests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fixtures.bundles import generate as fx
from umrs.knowledge import bundle_collisions
from umrs.knowledge.bundle_collisions import BundleFormatError
from umrs.knowledge.bundle_import import KnowledgeImportEngine


class _Store:
    """A store that must not be reached when the integrity gate refuses."""

    _pool = None

    def __getattr__(self, name: str):
        raise AssertionError(f"import reached store.{name} before refusing the bundle")


def _files(manifest: dict) -> list[str]:
    return [entry["file"] for entry in manifest["tables"].values()]


@pytest.mark.asyncio
async def test_verified_pre_digest_manifest_is_refused(tmp_path: Path) -> None:
    bundle = fx.build("1.0", tmp_path / "bundle")
    manifest = json.loads((bundle / "manifest.json").read_text())
    files = _files(manifest)

    with pytest.raises(
        BundleFormatError, match=r"no table sha256 pins.*before any write"
    ):
        bundle_collisions.require_table_integrity(bundle, manifest, files, verified=True)

    # The explicit unsigned path remains available for the same bundle.
    bundle_collisions.require_table_integrity(bundle, manifest, files, verified=False)

    engine = KnowledgeImportEngine(store=_Store(), secret_key=fx.SECRET)
    with pytest.raises(
        BundleFormatError, match=r"no table sha256 pins.*before any write"
    ):
        await engine.import_project(bundle)


def test_pre_digest_manifest_remains_accepted_when_not_verified(tmp_path: Path) -> None:
    bundle = fx.build("1.1", tmp_path / "bundle")
    manifest = json.loads((bundle / "manifest.json").read_text())
    bundle_collisions.require_table_integrity(
        bundle, manifest, _files(manifest), verified=False
    )
