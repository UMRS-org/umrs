"""Generate the per-version ``r4-kb`` bundle fixtures (1.0, 1.1, 1.2, 1.3).

Each ``v<version>/`` directory next to this file is the output of
:func:`build`: a small, signed bundle with the layout an exporter of that
version wrote. The fixtures are committed so a reader can see them, and
``tests/test_bundle_upgrade_all_planes.py`` fails when a committed file is
not what this script writes — edit the script, never a fixture.

    python tests/fixtures/bundles/generate.py          # rewrite the fixtures
    python tests/fixtures/bundles/generate.py --check  # exit 1 on drift

What differs by version:

- 1.0: six tables (artifacts, documents, nodes, edges, embeddings, catalog);
  catalog rows of the older ``name`` + ``metadata`` shape; one legacy
  document-keyed ``embeddings.jsonl`` row; the signature covers the manifest
  only (no table digests).
- 1.1: 1.0 + ``a2l_links`` / ``a2l_refs`` (the artifact named by its id in
  the table's own key field).
- 1.2: the v1.2 manifest blocks, ``node_embeddings``, ``catalog_objects``
  rows, a ``canonical_identity`` per artifact, A2L rows with
  ``artifact_ref``, and every table's sha256 under the signature.
- 1.3: 1.2 + ``chunk_text``: the chunk node carries its full ``text``.

Only the standard library is used: the fixtures state each version's layout
independently of the exporter under test.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
from pathlib import Path
from typing import Any

VERSIONS = ("1.0", "1.1", "1.2", "1.3")
PROJECT = "d41fx-src"
_SECRET = "bundle-fixture-secret"
SECRET = _SECRET
MODEL = "/models/d41fx-embedder"
EXPORTED_AT = "2026-08-02T00:00:00+00:00"
HERE = Path(__file__).resolve().parent

# One asset the plane reconciler calls complete (a document node, its chunk,
# the chunk's vector from 1.2 on, a catalogue row of the same object name):
# an export gated by the reconciliation snapshot (ADR-032 #5) keeps it.
DOCUMENT = "d41fx-doc-1"
OBJECT = "d41fx/data/one.txt"
CHUNK_TEXT = "The gate compares every plane of a bundle."
_ROW_UUIDS = {
    "d41fx-art-1": "0d41f000-0000-4000-8000-000000000001",
    "d41fx-art-2": "0d41f000-0000-4000-8000-000000000002",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _modern(version: str) -> bool:
    return version in ("1.2", "1.3")


def _artifacts(version: str) -> list[dict[str, Any]]:
    rows = []
    for n, name in ((1, "one.txt"), (2, "two.txt")):
        row: dict[str, Any] = {
            "artifact_id": f"d41fx-art-{n}",
            "content_hash": f"d41fx-bytes-{n}",
            "kind": "document",
            "project_id": PROJECT,
            "source_ref": f"s3://site-a/d41fx/{name}",
            "size_bytes": 40 + n,
            "mime_type": "text/plain",
            "status": "active",
            "metadata": {"source_name": name},
        }
        if _modern(version):
            row["canonical_identity"] = {
                "contract": "cid-1",
                "normalization": "text-v1",
                "identity": _sha(f"d41fx-text-{n}"),
                "document_id": "kdoc-" + _sha(f"d41fx-text-{n}"),
            }
        rows.append(row)
    return rows


def _documents() -> list[dict[str, Any]]:
    return [
        {
            "ir_id": f"d41fx-ir-{n}",
            "artifact_id": f"d41fx-art-{n}",
            "ir_type": "document",
            "version": 1,
            "content": {"title": f"Document {n}", "sections": [{"n": n, "w": 0.5}]},
            "content_hash": f"d41fx-ir-hash-{n}",
            "status": "current",
            "created_at": EXPORTED_AT,
        }
        for n in (1, 2)
    ]


def _chunk_node(version: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "node_id": "d41fx-node-chunk",
        "project_id": PROJECT,
        "label": "one.txt#0",
        "node_type": "entity",
        "content": {
            "kind": "chunk",
            "artifact_id": "d41fx-art-1",
            "document_id": DOCUMENT,
            "s3_object": OBJECT,
            "chunk_start": 0,
            "chunk_end": len(CHUNK_TEXT),
            "chunk_md5": hashlib.md5(
                CHUNK_TEXT.encode("utf-8"), usedforsecurity=False
            ).hexdigest(),
            "excerpt": CHUNK_TEXT[:20],
        },
        "content_hash": "d41fx-node-hash-chunk",
        "source_ir": "d41fx-ir-1",
    }
    if version == "1.3":
        row["text"] = CHUNK_TEXT
    return row


def _nodes(version: str) -> list[dict[str, Any]]:
    return [
        {
            "node_id": "d41fx-node-doc",
            "project_id": PROJECT,
            "label": "one.txt",
            "node_type": "file",
            "content": {
                "kind": "document",
                "artifact_id": "d41fx-art-1",
                "document_id": DOCUMENT,
            },
            "content_hash": "d41fx-node-hash-doc",
            "source_ir": "d41fx-ir-1",
        },
        _chunk_node(version),
        {
            "node_id": "d41fx-node-concept",
            "project_id": PROJECT,
            "label": "collision gate",
            "node_type": "concept",
            "content": {"definition": "abort on a differing row"},
            "content_hash": "d41fx-node-hash-concept",
            "source_ir": None,
        },
    ]


def _edges() -> list[dict[str, Any]]:
    return [
        {
            "edge_id": "d41fx-edge-part",
            "project_id": PROJECT,
            "source_id": "d41fx-node-chunk",
            "target_id": "d41fx-node-doc",
            "relation_type": "part_of",
            "content": {},
        },
        {
            "edge_id": "d41fx-edge-about",
            "project_id": PROJECT,
            "source_id": "d41fx-node-doc",
            "target_id": "d41fx-node-concept",
            "relation_type": "mentions",
            "content": {"weight": 0.75},
        },
    ]


def _legacy_embeddings(version: str) -> list[dict[str, Any]]:
    if _modern(version):
        return []
    return [{"vector": [0.1, 0.2], "metadata": {}, "document_id": "d41fx-art-1"}]


def _catalog(version: str) -> list[dict[str, Any]]:
    if not _modern(version):
        return [{"name": OBJECT, "project_id": PROJECT, "metadata": {}}]
    return [
        {
            "id": OBJECT,
            "name": OBJECT,
            "s3_key": OBJECT,
            "project_id": PROJECT,
            "state": "ready",
            "summary": "document one",
            "deterministic_summary": "text, 1 chunk",
            "perception_summary": None,
            "perception_model": None,
            "tags": ["gate"],
            "filename_signals": [],
            "detected_modality": "text",
            "visibility": "project",
            "created_at": EXPORTED_AT,
            "updated_at": EXPORTED_AT,
        }
    ]


def _a2l_links(version: str) -> list[dict[str, Any]]:
    row: dict[str, Any] = {
        "knowledge_artifact_id": "d41fx-art-1",
        "a2l_artifact_id": "d41fx-a2l-1",
        "job_id": "d41fx-job-1",
        "attempt_id": "d41fx-attempt-1",
        "edge_kind": "derived",
    }
    if _modern(version):
        row = {
            "artifact_ref": "d41fx-art-1",
            **row,
            "knowledge_artifact_id": _ROW_UUIDS["d41fx-art-1"],
            "link_status": "active",
            "derived_at": EXPORTED_AT,
        }
    return [row]


def _a2l_refs(version: str) -> list[dict[str, Any]]:
    row: dict[str, Any] = {
        "artifact_id": "d41fx-art-2",
        "a2l_hash": "d41fx-a2l-hash-2",
        "a2l_id": "d41fx-a2l-2",
        "source": "auto",
    }
    if _modern(version):
        row = {
            "artifact_ref": "d41fx-art-2",
            **row,
            "artifact_id": _ROW_UUIDS["d41fx-art-2"],
            "synced_at": EXPORTED_AT,
        }
    return [row]


def _node_embeddings() -> list[dict[str, Any]]:
    return [
        {
            "node_id": node_id,
            "model_name": MODEL,
            "dimension": 4,
            "embedding": vector,
            "content_hash": f"{node_id}-text",
        }
        for node_id, vector in (
            ("d41fx-node-chunk", [0.5, 0.25, -0.125, 1.0]),
            ("d41fx-node-concept", [0.0, 0.75, 0.5, -1.0]),
        )
    ]


def tables(version: str) -> dict[str, tuple[str, list[dict[str, Any]]]]:
    """table name -> (file, rows) for one version, in manifest order."""
    out: dict[str, tuple[str, list[dict[str, Any]]]] = {
        "artifacts": ("artifacts.jsonl", _artifacts(version)),
        "documents": ("documents.jsonl", _documents()),
        "nodes": ("nodes.jsonl", _nodes(version)),
        "edges": ("edges.jsonl", _edges()),
        "embeddings": ("embeddings.jsonl", _legacy_embeddings(version)),
        "catalog": ("catalog.jsonl", _catalog(version)),
    }
    if version != "1.0":
        out["a2l_links"] = ("a2l_links.jsonl", _a2l_links(version))
        out["a2l_refs"] = ("a2l_refs.jsonl", _a2l_refs(version))
    if _modern(version):
        out["node_embeddings"] = ("node_embeddings.jsonl", _node_embeddings())
    return out


def _modern_blocks(version: str) -> dict[str, Any]:
    blocks: dict[str, Any] = {
        "generator": "umrs",
        "generator_version": "fixture",
        "unsigned": False,
        "skills": [],
        "mcp_configs": [],
        "catalog": {},
        "ownership": {"contributors": [], "licence": ""},
        "collision_policy": "abort",
        "provenance_canonical": False,
        "identity": {"contract": "cid-1", "normalizations": {"text-v1": 2}},
        "reconciliation_snapshot": None,
        "embedding": {
            "model": "d41fx-embedder",
            "model_path": MODEL,
            "revision": "",
            "dimensions": 4,
            "distance": "cosine",
            "normalization": "unknown",
            "pending": False,
        },
        "raw": {"included": False},
    }
    if version == "1.3":
        blocks["chunk_text"] = True
        blocks["chunk_text_summary"] = {"chunks": 1, "search_text": 1, "max_chars": 4096}
    return blocks


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def sign(manifest: dict[str, Any], secret: str = SECRET) -> dict[str, Any]:
    """The manifest with ``hash`` and ``signature`` (the exporter's rule:
    both cover the sorted-key JSON of the manifest without those fields)."""
    body = {k: v for k, v in manifest.items() if k not in ("hash", "signature")}
    payload = json.dumps(body, sort_keys=True).encode("utf-8")
    return {
        **body,
        "hash": hashlib.sha256(payload).hexdigest(),
        "signature": hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest(),
    }


def write_signed(dest: Path, manifest: dict[str, Any], secret: str = SECRET) -> None:
    """Write ``manifest.json`` + ``signature.sig`` for a (re)signed manifest."""
    signed = sign(manifest, secret)
    (dest / "manifest.json").write_text(
        json.dumps(signed, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (dest / "signature.sig").write_text(signed["signature"], encoding="utf-8")


def build(version: str, dest: Path) -> Path:
    """Write the fixture bundle of ``version`` into ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "format": "r4-kb",
        "version": version,
        "project_id": PROJECT,
        "exported_at": EXPORTED_AT,
        "tables": {},
    }
    if _modern(version):
        manifest.update(_modern_blocks(version))
    for name, (file, rows) in tables(version).items():
        text = _jsonl(rows)
        (dest / file).write_text(text, encoding="utf-8")
        entry: dict[str, Any] = {"count": len(rows), "file": file}
        if _modern(version):
            entry["sha256"] = _sha(text)
        manifest["tables"][name] = entry
    write_signed(dest, manifest)
    return dest


def files(version: str, scratch: Path) -> dict[str, bytes]:
    """file name -> bytes of one version's fixture (built into ``scratch``)."""
    built = build(version, scratch / f"v{version}")
    return {p.name: p.read_bytes() for p in sorted(built.iterdir())}


def drift(scratch: Path) -> list[str]:
    """Committed fixture files that are not what :func:`build` writes."""
    out = []
    for version in VERSIONS:
        committed = HERE / f"v{version}"
        expected = files(version, scratch)
        have = {p.name: p.read_bytes() for p in sorted(committed.glob("*"))}
        out.extend(
            f"v{version}/{name}"
            for name in sorted({*expected, *have})
            if expected.get(name) != have.get(name)
        )
    return out


def main(argv: list[str]) -> int:
    if "--check" in argv:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            stale = drift(Path(tmp))
        for name in stale:
            print(f"stale fixture: {name}")
        return 1 if stale else 0
    for version in VERSIONS:
        print(build(version, HERE / f"v{version}"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
