"""The all-planes round-trip gate of the bundle import (D-41, S-D41a,
DEC-D41-032), on the CI-shape Postgres (migrated ``umrs_test``).

For each accepted version (1.0, 1.1, 1.2, 1.3) a generated fixture
(``tests/fixtures/bundles/generate.py``) is imported, exported again and
compared plane by plane. On every plane: an identical re-import writes
nothing, a differing row aborts with the plane and key named and leaves the
database unchanged, and a row the bundle's signature or digest does not
cover never reaches the database.

Before this gate only artifacts and nodes had a collision decision: a
differing document, vector, catalog or A2L row was silently dropped, an
edge (or a node without a content hash) silently overwrote the stored row
of any project, and a bundle with A2L rows or a dangling document failed
half-way with the rows before it already written.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from tests.fixtures.bundles import generate as fx
from umrs.knowledge import bundle_collisions
from umrs.knowledge.bundle_collisions import BundleCollisionError, BundleFormatError
from umrs.knowledge.bundle_export import KnowledgeExportEngine, verify_bundle_integrity
from umrs.knowledge.bundle_import import KnowledgeImportEngine, KnowledgeImportResult
from umrs.knowledge.embedding_spaces import COLUMNS, TABLE, EmbeddingSpace, space_to_row
from umrs.knowledge.store import KnowledgeStore
from umrs.knowledge.text_embedder import TEXT_EMBEDDER_ENV

_FIXTURES = Path(fx.__file__).parent
VERSIONS = fx.VERSIONS
DST = "d41fx-dst"
OTHER = "d41fx-other"
DEST_MODEL = "/srv/dest/d41fx-embedder"
Rows = list[dict[str, Any]]
Mutate = Callable[[Rows], None]


def _db_url() -> str | None:
    host = os.environ.get("POSTGRES_HOST")
    if not host:
        return None
    return (
        f"postgresql://{os.environ.get('POSTGRES_USER', 'test')}:"
        f"{os.environ.get('POSTGRES_PASSWORD', 'test')}@{host}:"
        f"{os.environ.get('POSTGRES_PORT', '5432')}/{os.environ.get('POSTGRES_DB', 'umrs_test')}"
    )


needs_db = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

# Every row a fixture can write carries the ``d41fx`` prefix in a key.
_SCOPES = {
    "knowledge_artifacts": ("artifact_id", "artifact_id LIKE 'd41fx-%' OR project_id LIKE 'd41fx-%'"),
    "knowledge_ir": ("ir_id", "ir_id LIKE 'd41fx-%'"),
    "knowledge_nodes": ("node_id", "node_id LIKE 'd41fx-%' OR project_id LIKE 'd41fx-%'"),
    "knowledge_edges": ("edge_id", "edge_id LIKE 'd41fx-%' OR project_id LIKE 'd41fx-%'"),
    "knowledge_node_embeddings": ("node_id, model_name", "node_id LIKE 'd41fx-%'"),
    "catalog_objects": ("project_id, s3_key", "project_id LIKE 'd41fx-%'"),
    "knowledge_a2l_links": ("a2l_artifact_id", "a2l_artifact_id LIKE 'd41fx-%'"),
    "a2l_artifact_refs": ("a2l_hash", "a2l_hash LIKE 'd41fx-%'"),
    "knowledge_artifact_contributions": ("artifact_id, graph_id", "artifact_id LIKE 'd41fx-%'"),
    "projects": ("project_id", "project_id LIKE 'd41fx-%'"),
}
_PURGE_ORDER = (
    "knowledge_edges",
    "knowledge_nodes",
    "knowledge_artifacts",
    "catalog_objects",
    "projects",
)


async def _codecs(conn: Any) -> None:
    for typename in ("json", "jsonb"):
        await conn.set_type_codec(
            typename, encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
        )


async def _purge(pool: Any) -> None:
    async with pool.acquire() as conn:
        await conn.execute("DELETE FROM knowledge_embedding_spaces WHERE space_id = 'd41fx'")
        for table in _PURGE_ORDER:
            await conn.execute(f"DELETE FROM {table} WHERE {_SCOPES[table][1]}")


async def _register_destination_space(pool: Any) -> None:
    space = EmbeddingSpace(space_id="d41fx", model_name=DEST_MODEL, dimension=4)
    placeholders = ", ".join(f"${i}" for i in range(1, len(COLUMNS) + 1))
    async with pool.acquire() as conn:
        await conn.execute(
            f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES ({placeholders})",
            *space_to_row(space),
        )


@pytest_asyncio.fixture()
async def pool(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Any]:
    import asyncpg

    monkeypatch.setenv(TEXT_EMBEDDER_ENV, DEST_MODEL)
    # The export consumes the reconciliation snapshot (ADR-032 #5) whenever
    # a DSN is set, as on a deployed server: it is set here on purpose.
    monkeypatch.setenv("UMRS_DB_URL", str(_db_url()))
    db = await asyncpg.create_pool(_db_url(), min_size=1, max_size=3, init=_codecs)
    try:
        await _purge(db)
        await _register_destination_space(db)
        yield db
        await _purge(db)
    finally:
        await db.close()


async def _snapshot(pool: Any) -> dict[str, list[str]]:
    """Every fixture-scoped row of every plane's table, all columns."""
    out = {}
    async with pool.acquire() as conn:
        for table, (order, where) in _SCOPES.items():
            rows = await conn.fetch(
                f"SELECT row_to_json(t)::text AS row FROM {table} t "
                f"WHERE {where} ORDER BY {order}"
            )
            out[table] = [r["row"] for r in rows]
    return out


async def _fetch(pool: Any, sql: str, *args: Any) -> list[Any]:
    async with pool.acquire() as conn:
        return await conn.fetch(sql, *args)


def _bundle(tmp_path: Path, version: str, name: str = "bundle") -> Path:
    """A private copy of the committed fixture of ``version``."""
    dest = tmp_path / name
    shutil.copytree(_FIXTURES / f"v{version}", dest)
    return dest


def _rows(bundle: Path, file: str) -> Rows:
    path = bundle / file
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_rows(bundle: Path, file: str, rows: Rows) -> None:
    (bundle / file).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _resign(bundle: Path, edit: Callable[[dict[str, Any]], None] | None = None) -> None:
    """Re-count and re-pin every table and sign again, as a key holder would."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    for entry in manifest["tables"].values():
        entry["count"] = len(_rows(bundle, entry["file"]))
        if "sha256" in entry:
            entry["sha256"] = hashlib.sha256((bundle / entry["file"]).read_bytes()).hexdigest()
    if edit is not None:
        edit(manifest)
    fx.write_signed(bundle, manifest)


def _edited(bundle: Path, file: str, mutate: Mutate) -> Path:
    """Change one table's rows in place and re-sign the bundle."""
    rows = _rows(bundle, file)
    mutate(rows)
    _write_rows(bundle, file, rows)
    _resign(bundle)
    return bundle


async def _import(
    pool: Any, bundle: Path, target: str = DST, **options: Any
) -> KnowledgeImportResult:
    engine = KnowledgeImportEngine(store=KnowledgeStore(pool), secret_key=fx.SECRET)
    return await engine.import_project(bundle, target_project_id=target, **options)


async def _export(pool: Any, out: Path, version: str, project: str = DST) -> Path:
    chunk_text = version == "1.3"
    if chunk_text:
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO projects (project_id, owner_id, data_class) "
                "VALUES ($1, 'd41fx-owner', 'non_sensitive') ON CONFLICT DO NOTHING",
                project,
            )
    engine = KnowledgeExportEngine(
        store=KnowledgeStore(pool),
        output_dir=out,
        secret_key=fx.SECRET,
        chunk_text=chunk_text,
    )
    await engine.export_project(project)
    return out / project


# ── What a plane's rows are compared on ────────────────────────────────────


def _pick(row: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: row.get(name) for name in names}


def _artifact(row: dict[str, Any]) -> dict[str, Any]:
    return _pick(row, "artifact_id", "content_hash", "kind", "size_bytes", "mime_type")


def _document(row: dict[str, Any]) -> dict[str, Any]:
    return _pick(row, "ir_id", "artifact_id", "ir_type", "version", "content", "content_hash")


def _node(row: dict[str, Any]) -> dict[str, Any]:
    names = ("node_id", "label", "node_type", "content", "content_hash", "source_ir", "text")
    return _pick(row, *names)


def _edge(row: dict[str, Any]) -> dict[str, Any]:
    return _pick(row, "edge_id", "source_id", "target_id", "relation_type", "content")


def _vector(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **_pick(row, "node_id", "dimension", "content_hash"),
        "embedding": bundle_collisions.float32(row["embedding"]),
    }


def _catalog(row: dict[str, Any]) -> dict[str, Any]:
    """A 1.0/1.1 row (``name`` + ``metadata``) carries only its key: the
    described fields then hold the table's defaults."""
    return {
        "key": row.get("s3_key") or row["name"],
        "summary": row.get("summary") or "",
        "deterministic_summary": row.get("deterministic_summary") or "",
        "tags": row.get("tags") or [],
        "detected_modality": row.get("detected_modality") or "unknown",
    }


def _a2l_link(row: dict[str, Any]) -> dict[str, Any]:
    ref = row.get("artifact_ref") or row["knowledge_artifact_id"]
    return {"artifact": ref, **_pick(row, "a2l_artifact_id", "job_id", "attempt_id", "edge_kind")}


def _a2l_ref(row: dict[str, Any]) -> dict[str, Any]:
    ref = row.get("artifact_ref") or row["artifact_id"]
    return {"artifact": ref, **_pick(row, "a2l_hash", "a2l_id", "source")}


_PLANES: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = {
    "artifacts": ("artifacts.jsonl", _artifact),
    "documents": ("documents.jsonl", _document),
    "nodes": ("nodes.jsonl", _node),
    "edges": ("edges.jsonl", _edge),
    "node_embeddings": ("node_embeddings.jsonl", _vector),
    "catalog": ("catalog.jsonl", _catalog),
    "a2l_links": ("a2l_links.jsonl", _a2l_link),
    "a2l_refs": ("a2l_refs.jsonl", _a2l_ref),
}


def _plane(bundle: Path, plane: str) -> list[str]:
    file, compared = _PLANES[plane]
    return sorted(json.dumps(compared(row), sort_keys=True) for row in _rows(bundle, file))


def _planes(bundle: Path) -> dict[str, list[str]]:
    return {plane: _plane(bundle, plane) for plane in _PLANES}


def _snapshot_gate(bundle: Path) -> tuple[bool, int]:
    """(snapshot consumed, nodes it excluded) of an exported bundle."""
    snapshot = json.loads((bundle / "manifest.json").read_text())["reconciliation_snapshot"]
    return snapshot["consumed"], snapshot["excluded_node_count"]


def _trust(result: KnowledgeImportResult) -> tuple[bool, bool, str]:
    return result.verified, result.tables_verified, result.upgraded_from


def _expected_trust(version: str) -> tuple[bool, bool, str]:
    """Modern signed fixtures verify their tables; legacy fixtures use the
    explicit unsigned path and are upgraded on read."""
    if version in ("1.2", "1.3"):
        return True, True, ""
    return False, False, version


def _fixture_import_options(version: str) -> dict[str, bool]:
    """Legacy signed fixtures have no table pins, so only the explicit
    unsigned path can exercise their round trip."""
    if version in ("1.0", "1.1"):
        return {"verify": False, "allow_unsigned": True}
    return {}


# ── The fixtures themselves ────────────────────────────────────────────────


def test_committed_fixtures_are_what_the_script_writes(tmp_path: Path) -> None:
    assert fx.drift(tmp_path) == []


@pytest.mark.parametrize("version", VERSIONS)
def test_each_fixture_states_its_version_and_verifies(version: str, tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, version)
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["version"] == version
    assert verify_bundle_integrity(bundle, fx.SECRET) is True
    pinned = all("sha256" in entry for entry in manifest["tables"].values())
    assert pinned is (version in ("1.2", "1.3"))


# ── Round trip, per version, plane by plane ────────────────────────────────


@needs_db
@pytest.mark.parametrize("version", VERSIONS)
async def test_each_version_round_trips_every_plane(
    version: str, tmp_path: Path, pool: Any
) -> None:
    bundle = _bundle(tmp_path, version)
    result = await _import(pool, bundle, **_fixture_import_options(version))
    assert _trust(result) == _expected_trust(version)
    assert (result.skipped_count, result.a2l_rows_unbound) == (0, 0)
    assert result.legacy_embeddings_skipped == len(_rows(bundle, "embeddings.jsonl"))

    exported = await _export(pool, tmp_path / "out", version)
    assert verify_bundle_integrity(exported, fx.SECRET) is True
    assert _snapshot_gate(exported) == (True, 0)
    assert _planes(exported) == _planes(bundle)
    assert _rows(exported, "embeddings.jsonl") == []


@needs_db
@pytest.mark.parametrize("version", VERSIONS)
async def test_an_identical_reimport_writes_nothing(
    version: str, tmp_path: Path, pool: Any
) -> None:
    bundle = _bundle(tmp_path, version)
    options = _fixture_import_options(version)
    await _import(pool, bundle, **options)
    before = await _snapshot(pool)
    again = await _import(pool, bundle, **options)
    assert await _snapshot(pool) == before
    written = (again.artifact_count, again.node_count, again.edge_count)
    assert (*written, again.a2l_link_count, again.a2l_ref_count) == (0, 0, 0, 0, 0)
    assert _not_all_identical(again.plane_decisions) == []


@needs_db
@pytest.mark.parametrize("version", ["1.2", "1.3"])
async def test_the_exported_bundle_reimports_as_identical(
    version: str, tmp_path: Path, pool: Any
) -> None:
    await _import(pool, _bundle(tmp_path, version))
    exported = await _export(pool, tmp_path / "out", version)
    before = await _snapshot(pool)
    again = await _import(pool, exported)
    assert again.tables_verified is True
    assert await _snapshot(pool) == before


@needs_db
@pytest.mark.parametrize(
    ("given", "stored"), [(None, "document"), ("cuda", "code"), ("no-such-type", "document")]
)
async def test_a_document_row_with_no_allowed_ir_type_is_restored(
    given: str | None, stored: str, tmp_path: Path, pool: Any
) -> None:
    """Such a row broke the ir_type CHECK (0055) and aborted the import; a
    second import still finds it identical."""
    bundle = _edited(_bundle(tmp_path, "1.2"), "documents.jsonl", _set(0, "ir_type", given))
    assert (await _import(pool, bundle)).document_count == 2
    rows = await _fetch(pool, "SELECT ir_type FROM knowledge_ir WHERE ir_id = 'd41fx-ir-1'")
    assert [r["ir_type"] for r in rows] == [stored]
    again = await _import(pool, bundle)
    assert _not_all_identical(again.plane_decisions) == []


def _not_all_identical(decisions: dict[str, dict[str, int]]) -> list[str]:
    """Planes where the gate found a row that is not already stored."""
    return [
        plane
        for plane, counts in decisions.items()
        if (counts["new"], counts["identical"]) != (0, counts["rows"])
    ]


# ── A differing row aborts: plane and key named, database unchanged ────────


def _set(index: int, field: str, value: Any) -> Mutate:
    def mutate(rows: Rows) -> None:
        rows[index][field] = value

    return mutate


def _set_content(index: int, key: str, value: Any) -> Mutate:
    def mutate(rows: Rows) -> None:
        rows[index]["content"] = {**rows[index]["content"], key: value}

    return mutate


# plane -> (file, change to one row, key the refusal names, first version)
_COLLISIONS: dict[str, tuple[str, Mutate, str, str]] = {
    "artifacts": ("artifacts.jsonl", _set(0, "content_hash", "d41fx-other-bytes"), "d41fx-art-1", "1.0"),
    "documents": ("documents.jsonl", _set_content(1, "title", "Changed"), "d41fx-ir-2", "1.0"),
    "nodes": ("nodes.jsonl", _set(2, "content_hash", "d41fx-other-node"), "d41fx-node-concept", "1.0"),
    "edges": ("edges.jsonl", _set_content(1, "weight", 0.5), "d41fx-edge-about", "1.0"),
    "catalog": ("catalog.jsonl", _set(0, "summary", "another summary"), "d41fx/data/one.txt", "1.0"),
    "a2l_links": ("a2l_links.jsonl", _set(0, "edge_kind", "copied"), "d41fx-a2l-1", "1.1"),
    "a2l_refs": ("a2l_refs.jsonl", _set(0, "a2l_id", "d41fx-a2l-9"), "d41fx-a2l-hash-2", "1.1"),
    "node_embeddings": (
        "node_embeddings.jsonl",
        _set(0, "content_hash", "d41fx-other-text"),
        "d41fx-node-chunk",
        "1.2",
    ),
}


def _collision_cases() -> list[Any]:
    return [
        pytest.param(version, plane, id=f"{version}-{plane}")
        for version in VERSIONS
        for plane, case in _COLLISIONS.items()
        if version >= case[3]
    ]


def _add_new_node(bundle: Path) -> None:
    """A row the import would write: proof that an abort rolls it back."""
    rows = _rows(bundle, "nodes.jsonl")
    rows.append(
        {
            "node_id": "d41fx-node-extra",
            "label": "extra",
            "node_type": "concept",
            "content": {},
            "content_hash": "d41fx-node-hash-extra",
        }
    )
    _write_rows(bundle, "nodes.jsonl", rows)


@needs_db
@pytest.mark.parametrize(("version", "plane"), _collision_cases())
async def test_a_differing_row_aborts_and_changes_nothing(
    version: str, plane: str, tmp_path: Path, pool: Any
) -> None:
    options = _fixture_import_options(version)
    await _import(pool, _bundle(tmp_path, version), **options)
    before = await _snapshot(pool)
    file, mutate, key, _since = _COLLISIONS[plane]
    changed = _bundle(tmp_path, version, "changed")
    _add_new_node(changed)
    _edited(changed, file, mutate)

    with pytest.raises(BundleCollisionError) as refusal:
        await _import(pool, changed, **options)

    (collision,) = refusal.value.collisions
    assert collision["plane"] == plane and key in collision["id"]
    assert f"- {plane} " in str(refusal.value) and key in str(refusal.value)
    assert await _snapshot(pool) == before


async def _refusal(pool: Any, bundle: Path) -> BundleCollisionError:
    with pytest.raises(BundleCollisionError) as refusal:
        await _import(pool, bundle)
    return refusal.value


def _collided_planes(refusal: BundleCollisionError) -> list[str]:
    return [collision["plane"] for collision in refusal.collisions]


def _weight(value: float) -> str:
    return hashlib.sha256(json.dumps({"weight": value}).encode()).hexdigest()[:12]


@needs_db
async def test_the_refusal_lists_every_collision_in_a_stable_order(
    tmp_path: Path, pool: Any
) -> None:
    await _import(pool, _bundle(tmp_path, "1.2"))
    changed = _bundle(tmp_path, "1.2", "changed")
    for plane in ("edges", "documents", "catalog"):
        file, mutate, _key, _since = _COLLISIONS[plane]
        _edited(changed, file, mutate)

    first = await _refusal(pool, changed)
    second = await _refusal(pool, changed)

    assert str(first) == str(second)
    assert _collided_planes(first) == ["catalog", "documents", "edges"]
    lines = str(first).splitlines()
    assert lines[0].endswith("3 collision(s)")
    assert lines[1] == (
        "- catalog s3_key=d41fx/data/one.txt (catalog_objects): "
        "summary: existing 'document one' / incoming 'another summary'"
    )
    assert lines[2].startswith("- documents ir_id=d41fx-ir-2 (knowledge_ir): content: existing 'sha256:")
    assert lines[2].endswith("(differs in ['title'])")
    assert lines[3] == (
        "- edges edge_id=d41fx-edge-about (knowledge_edges): content: existing "
        f"'sha256:{_weight(0.75)} (1 item(s))' / incoming "
        f"'sha256:{_weight(0.5)} (1 item(s))' (differs in ['weight'])"
    )


@needs_db
async def test_a_row_postgres_refuses_mid_restore_rolls_everything_back(
    tmp_path: Path, pool: Any
) -> None:
    """A document of an artifact the bundle does not carry fails its foreign
    key after the artifacts were written: nothing stays."""
    bundle = _bundle(tmp_path, "1.2")
    _edited(bundle, "documents.jsonl", _set(1, "artifact_id", "d41fx-art-missing"))
    with pytest.raises(BundleFormatError, match="nothing was written"):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


# ── Rows the signature or digest does not cover ────────────────────────────


@needs_db
@pytest.mark.parametrize("version", ["1.2", "1.3"])
async def test_a_row_changed_after_the_digest_is_refused_before_any_write(
    version: str, tmp_path: Path, pool: Any
) -> None:
    bundle = _bundle(tmp_path, version)
    rows = _rows(bundle, "nodes.jsonl")
    rows[0]["label"] = "forged"
    _write_rows(bundle, "nodes.jsonl", rows)
    with pytest.raises(BundleFormatError, match="integrity verification failed"):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


@needs_db
async def test_a_digest_mismatch_is_refused_even_with_the_unsigned_opt_out(
    tmp_path: Path, pool: Any
) -> None:
    bundle = _bundle(tmp_path, "1.2")
    rows = _rows(bundle, "edges.jsonl")
    rows[0]["relation_type"] = "forged"
    _write_rows(bundle, "edges.jsonl", rows)
    (bundle / "signature.sig").unlink()
    with pytest.raises(BundleFormatError, match=r"manifest digest.*edges\.jsonl"):
        await _import(pool, bundle, allow_unsigned=True)
    assert not any((await _snapshot(pool)).values())


@needs_db
@pytest.mark.parametrize(
    ("version", "file", "row", "refusal"),
    [
        ("1.0", "a2l_links.jsonl", {"knowledge_artifact_id": "d41fx-art-1", "a2l_artifact_id": "d41fx-a2l-x"}, "no table sha256 pins"),
        ("1.0", "node_embeddings.jsonl", {"node_id": "d41fx-node-concept", "model_name": "d41fx-embedder", "dimension": 2, "embedding": [1.0, 0.0]}, "no table sha256 pins"),
        ("1.2", "raw_objects.jsonl", {"artifact_id": "d41fx-art-1", "content_hash": "0" * 64}, "does not cover.*raw_objects.jsonl"),
    ],
)
async def test_a_table_added_after_signing_is_refused(
    version: str, file: str, row: dict[str, Any], refusal: str, tmp_path: Path, pool: Any
) -> None:
    bundle = _bundle(tmp_path, version)
    _write_rows(bundle, file, [row])
    with pytest.raises(BundleFormatError, match=refusal):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


@needs_db
@pytest.mark.parametrize(
    ("version", "refusal"),
    [("1.0", "no table sha256 pins"), ("1.2", "does not match the manifest digest")],
)
async def test_a_table_file_that_leads_out_of_the_bundle_is_refused(
    version: str, refusal: str, tmp_path: Path, pool: Any
) -> None:
    """A table file is content of the bundle directory: a link to a file
    elsewhere is not read, whatever that file holds."""
    bundle = _bundle(tmp_path, version)
    outside = tmp_path / "elsewhere.jsonl"
    outside.write_bytes((bundle / "edges.jsonl").read_bytes())
    (bundle / "edges.jsonl").unlink()
    (bundle / "edges.jsonl").symlink_to(outside)
    with pytest.raises(BundleFormatError, match=refusal):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


def _unpin(name: str) -> Callable[[dict[str, Any]], None]:
    def edit(manifest: dict[str, Any]) -> None:
        manifest["tables"][name].pop("sha256")

    return edit


def _rename(name: str, file: str) -> Callable[[dict[str, Any]], None]:
    def edit(manifest: dict[str, Any]) -> None:
        manifest["tables"][name] = {"count": 0, "file": file}

    return edit


@needs_db
@pytest.mark.parametrize(
    "edit", [_unpin("edges"), _rename("edges", "edges-v2.jsonl")], ids=["unpinned", "renamed"]
)
async def test_a_signed_manifest_that_leaves_one_table_uncovered_is_refused(
    edit: Callable[[dict[str, Any]], None], tmp_path: Path, pool: Any
) -> None:
    """Even a key holder's manifest: every table read is pinned, or none."""
    bundle = _bundle(tmp_path, "1.2")
    (bundle / "edges-v2.jsonl").write_text("")
    _resign(bundle, edit)
    with pytest.raises(BundleFormatError, match=r"does not cover.*edges\.jsonl"):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


@needs_db
async def test_a_version_field_cannot_select_the_unpinned_path(
    tmp_path: Path, pool: Any
) -> None:
    """Calling a 1.2 bundle 1.0 and dropping its digests breaks the
    signature; without the signature it is an unsigned bundle."""
    bundle = _bundle(tmp_path, "1.2")
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["version"] = "1.0"
    for entry in manifest["tables"].values():
        entry.pop("sha256")
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    rows = _rows(bundle, "nodes.jsonl")
    rows[0]["label"] = "forged"
    _write_rows(bundle, "nodes.jsonl", rows)

    with pytest.raises(BundleFormatError, match="integrity verification failed"):
        await _import(pool, bundle)
    (bundle / "signature.sig").unlink()
    with pytest.raises(BundleFormatError, match="unsigned"):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())

    opted_out = await _import(pool, bundle, allow_unsigned=True)
    assert (opted_out.unsigned, opted_out.verified, opted_out.tables_verified) == (True, False, False)


@needs_db
async def test_a_pre_digest_signed_bundle_is_refused_before_any_write(
    tmp_path: Path, pool: Any
) -> None:
    """A legacy signature covers no table bytes, so it cannot authorize an
    import, even when the table was changed after signing."""
    bundle = _bundle(tmp_path, "1.0")
    rows = _rows(bundle, "nodes.jsonl")
    rows[2]["label"] = "changed after signing"
    _write_rows(bundle, "nodes.jsonl", rows)
    with pytest.raises(BundleFormatError, match=r"no table sha256 pins.*before any write"):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


# ── A key repeated inside one bundle ───────────────────────────────────────


def _repeat(index: int, **changes: Any) -> Mutate:
    def mutate(rows: Rows) -> None:
        rows.append({**rows[index], **changes})

    return mutate


_DUPLICATES: dict[str, tuple[str, dict[str, Any]]] = {
    "artifacts": ("artifacts.jsonl", {"content_hash": "d41fx-second-bytes"}),
    "documents": ("documents.jsonl", {"content": {"title": "second"}}),
    "nodes": ("nodes.jsonl", {"content_hash": "d41fx-second-node"}),
    "edges": ("edges.jsonl", {"relation_type": "second"}),
    "node_embeddings": ("node_embeddings.jsonl", {"content_hash": "d41fx-second-text"}),
    "catalog": ("catalog.jsonl", {"summary": "second"}),
    "a2l_links": ("a2l_links.jsonl", {"edge_kind": "second"}),
    "a2l_refs": ("a2l_refs.jsonl", {"a2l_id": "d41fx-second"}),
}


@needs_db
@pytest.mark.parametrize("plane", sorted(_DUPLICATES))
async def test_a_key_repeated_with_other_content_is_refused(
    plane: str, tmp_path: Path, pool: Any
) -> None:
    file, changes = _DUPLICATES[plane]
    bundle = _edited(_bundle(tmp_path, "1.2"), file, _repeat(0, **changes))
    with pytest.raises(BundleCollisionError) as refusal:
        await _import(pool, bundle)
    (collision,) = refusal.value.collisions
    assert (collision["plane"], collision["kind"]) == (plane, "duplicate_key_in_bundle")
    assert collision["lines"] == [1, len(_rows(bundle, file))]
    assert not any((await _snapshot(pool)).values())


@needs_db
@pytest.mark.parametrize(
    ("file", "changes"),
    [("a2l_links.jsonl", {"edge_kind": "second"}), ("a2l_refs.jsonl", {"a2l_id": "d41fx-second"})],
)
async def test_an_a2l_key_repeated_with_other_content_rolls_back(
    file: str, changes: dict[str, Any], tmp_path: Path, pool: Any
) -> None:
    bundle = _edited(_bundle(tmp_path, "1.2"), file, _repeat(0, **changes))
    with pytest.raises(BundleCollisionError):
        await _import(pool, bundle)
    assert not any((await _snapshot(pool)).values())


@needs_db
async def test_a_key_repeated_with_the_same_content_is_restored_once(
    tmp_path: Path, pool: Any
) -> None:
    bundle = _bundle(tmp_path, "1.2")
    for file in ("nodes.jsonl", "edges.jsonl", "documents.jsonl", "a2l_links.jsonl"):
        _edited(bundle, file, _repeat(0))
    result = await _import(pool, bundle)
    assert result.plane_decisions["edges"] == {"rows": 3, "new": 2, "identical": 0, "duplicates": 1}
    assert (result.node_count, result.a2l_link_count) == (3, 1)
    exported = await _export(pool, tmp_path / "out", "1.2")
    assert _plane(exported, "edges") == _plane(_bundle(tmp_path, "1.2", "clean"), "edges")


# ── Rows of another project ────────────────────────────────────────────────


@needs_db
async def test_an_edge_never_overwrites_another_projects_edge(
    tmp_path: Path, pool: Any
) -> None:
    """Edge ids are installation-global and the restore upserts: a bundle
    imported into one project rewrote the content of another's edge."""
    await _import(pool, _bundle(tmp_path, "1.2"))
    before = await _snapshot(pool)
    forged = _edited(
        _bundle(tmp_path, "1.2", "forged"), "edges.jsonl", _set_content(1, "weight", 0.01)
    )
    with pytest.raises(BundleCollisionError) as refusal:
        await _import(pool, forged, target=OTHER)
    text = str(refusal.value)
    assert "edges edge_id=d41fx-edge-about" in text
    assert "held by another project (values withheld)" in text and "0.75" not in text
    assert await _snapshot(pool) == before


@needs_db
async def test_a_node_without_a_hash_never_overwrites_a_stored_node(
    tmp_path: Path, pool: Any
) -> None:
    """A node row with no content_hash skipped the identity check and the
    upsert replaced the stored row's content, in any project."""
    await _import(pool, _bundle(tmp_path, "1.2"))
    before = await _snapshot(pool)
    forged = _bundle(tmp_path, "1.2", "forged")
    _edited(forged, "nodes.jsonl", _set(2, "content_hash", ""))
    _edited(forged, "nodes.jsonl", _set_content(2, "definition", "forged"))
    for target in (DST, OTHER):
        with pytest.raises(BundleCollisionError, match="nodes node_id=d41fx-node-concept"):
            await _import(pool, forged, target=target)
    assert await _snapshot(pool) == before


def _only(bundle: Path, keep: dict[str, Rows]) -> Path:
    """A bundle that carries only ``keep`` (every other table emptied)."""
    for file, _compared in _PLANES.values():
        if (bundle / file).exists():
            _write_rows(bundle, file, keep.get(file, []))
    _resign(bundle)
    return bundle


@needs_db
async def test_rows_never_attach_to_another_projects_rows(
    tmp_path: Path, pool: Any
) -> None:
    """A document and a node for an artifact, a vector for a node and A2L
    rows for an artifact that another project holds: none is written."""
    await _import(pool, _bundle(tmp_path, "1.2"))
    await _fetch(
        pool,
        "DELETE FROM knowledge_node_embeddings WHERE node_id = 'd41fx-node-concept' "
        "RETURNING node_id",
    )
    before = await _snapshot(pool)
    clean = _bundle(tmp_path, "1.2", "clean")
    document = {**_rows(clean, "documents.jsonl")[0], "ir_id": "d41fx-ir-forged", "version": 7}
    vector = _rows(clean, "node_embeddings.jsonl")[1]
    node = {**_rows(clean, "nodes.jsonl")[0], "node_id": "d41fx-node-forged", "source_ir": None}
    link = {**_rows(clean, "a2l_links.jsonl")[0], "a2l_artifact_id": "d41fx-a2l-forged"}
    stored_uuid = (
        await _fetch(
            pool, "SELECT id::text AS id FROM knowledge_artifacts WHERE artifact_id = 'd41fx-art-1'"
        )
    )[0]["id"]
    by_uuid = {"knowledge_artifact_id": stored_uuid, "a2l_artifact_id": "d41fx-a2l-forged-2"}
    forged = _only(
        _bundle(tmp_path, "1.2", "forged"),
        {
            "documents.jsonl": [document],
            "nodes.jsonl": [node],
            "node_embeddings.jsonl": [vector],
            "a2l_links.jsonl": [link, by_uuid],
        },
    )

    result = await _import(pool, forged, target=OTHER)

    assert await _snapshot(pool) == before
    written = (result.document_count, result.node_count, result.node_embedding_count)
    assert written == (0, 0, 0)
    assert (result.a2l_link_count, result.a2l_rows_unbound) == (0, 2)
    assert result.rows_skipped_deduped == 3


# ── The gate's own rules (no database) ─────────────────────────────────────


def test_table_integrity_names_the_changed_and_the_uncovered_file(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path, "1.2")
    manifest = json.loads((bundle / "manifest.json").read_text())
    files = ["nodes.jsonl", "edges.jsonl", "extra.jsonl"]
    bundle_collisions.require_table_integrity(bundle, manifest, files, verified=True)

    (bundle / "extra.jsonl").write_text('{"a": 1}\n')
    assert bundle_collisions.uncovered_tables(bundle, manifest, files) == ["extra.jsonl"]
    bundle_collisions.require_table_integrity(bundle, manifest, files, verified=False)

    (bundle / "nodes.jsonl").write_text('{"node_id": "forged"}\n')
    assert bundle_collisions.mismatched_tables(bundle, manifest) == ["nodes.jsonl"]
    with pytest.raises(BundleFormatError, match=r"manifest digest.*nodes\.jsonl"):
        bundle_collisions.require_table_integrity(bundle, manifest, files, verified=False)


async def test_duplicate_keys_are_found_without_a_database(tmp_path: Path) -> None:
    """A store with no pool still refuses a bundle that contradicts itself."""

    class _Store:
        _pool = None

    bundle = _edited(_bundle(tmp_path, "1.2"), "edges.jsonl", _repeat(1, target_id="elsewhere"))
    (bundle / "signature.sig").unlink()
    engine = KnowledgeImportEngine(store=_Store())
    with pytest.raises(BundleCollisionError, match="lines 2 and 3 of the bundle differ"):
        await engine.import_project(bundle, allow_unsigned=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("plane", "file", "changes", "key"),
    [
        ("a2l_links", "a2l_links.jsonl", {"edge_kind": "second"}, "d41fx-a2l-1"),
        ("a2l_refs", "a2l_refs.jsonl", {"a2l_id": "d41fx-second"}, "d41fx-a2l-hash-2"),
    ],
)
async def test_a2l_duplicate_rows_collide_before_writes(
    plane: str, file: str, changes: dict[str, Any], key: str, tmp_path: Path
) -> None:
    """Signed A2L duplicates are refused by preflight without a database."""

    class _Store:
        _pool = None

    bundle = _edited(_bundle(tmp_path, "1.2"), file, _repeat(0, **changes))
    engine = KnowledgeImportEngine(store=_Store(), secret_key=fx.SECRET)
    with pytest.raises(BundleCollisionError) as refusal:
        await engine.import_project(bundle)
    (collision,) = refusal.value.collisions
    assert collision["plane"] == plane
    assert collision["kind"] == "duplicate_key_in_bundle"
    assert key in collision["id"]
    assert f"- {plane} " in str(refusal.value) and key in str(refusal.value)


async def test_a_table_line_that_is_not_a_json_object_refuses_the_bundle(tmp_path: Path) -> None:
    class _Store:
        _pool = None

    bundle = _bundle(tmp_path, "1.0")
    (bundle / "edges.jsonl").write_text('{"edge_id": "e"}\n[1, 2]\n')
    (bundle / "signature.sig").unlink()
    with pytest.raises(BundleFormatError, match=r"edges\.jsonl: line 2 is not a JSON object"):
        await KnowledgeImportEngine(store=_Store()).import_project(bundle, allow_unsigned=True)
