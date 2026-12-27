"""All-planes gate of the knowledge bundle import (ADR-032 #4, DEC-D41-032).

Three checks run before the restore writes anything, and the restore itself
runs in one transaction (``bundle_transaction``):

1. **Table coverage** (:func:`require_table_integrity`): a table file whose
   content does not match the sha256 its manifest pins is refused, signed or
   not; under a verified signature every table file the importer reads must
   be named by the signed manifest and pinned (a file added, or left
   unpinned, after signing is refused), and each pinned table's nonblank
   JSONL row count must equal its signed count. A verified manifest with no
   table pins at all is refused too: its signature covers no table bytes.
2. **Collision decisions** (:func:`preflight`): every row of every plane is
   compared with the row the destination already holds under the same key,
   and with the other rows of the bundle that carry the same key.
3. **Foreign parents**: a document or node of an artifact, a node of an IR
   and a vector of a node that another project holds are named, so the
   restore leaves them out (they would attach bundle data to that
   project's row).

The decision is the same on every plane: an identical row is skipped (an
idempotent re-import writes nothing), a differing row aborts the import
before any write, and nothing is ever replaced. What "identical" compares:

=================  ========================  ================================
plane              key                       compared
=================  ========================  ================================
artifacts          artifact_id               content_hash (ADR-032 #4)
documents          ir_id                     artifact_id, ir_type, version,
                                             content, content_hash
documents          artifact_id + version     ir_id (the table's second key)
nodes              node_id                   content_hash; a row without one
                                             on either side: label,
                                             node_type, content (without its
                                             review), source_ir
edges              edge_id                   source_id, target_id,
                                             relation_type, content (without
                                             its review)
node_embeddings    node_id (+ destination    content_hash; without one on
                   model)                    either side: dimension and the
                                             vector at float32 precision
catalog            s3_key (+ target          summary, deterministic_summary,
                   project)                  perception_summary,
                                             perception_model, tags,
                                             filename_signals,
                                             detected_modality
a2l_links         artifact + a2l_artifact_id job_id, attempt_id, edge_kind
a2l_refs          artifact + a2l_hash       a2l_id, source
=================  ========================  ================================

ADR-032 decides abort for the identity planes (artifacts, nodes); it is
silent on the others, which take the same rule here. Not compared, on
purpose: deployment-local fields (``source_ref``, timestamps, ``status``,
the catalog row's ``state``), the review state (``tier``, ``confidence``,
``content.review``: a stored row keeps its own, and a row that was reviewed
after the last import is still the same row) and node vectors the destination's embedder
does not trust (those are never imported). ``embeddings.jsonl`` (legacy) is
never imported and raw objects are content-addressed, so neither can
collide. A2L timestamps and status are deployment-local; their restored
identity fields are checked here before the restore transaction.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import struct
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Rows looked up per query.
BATCH = 500
#: Collisions spelled out in a refusal (the total is always stated).
MAX_LISTED = 20
_KEY_SEP = "\x1f"
_ROW_ERRORS = (KeyError, TypeError, ValueError, OverflowError, struct.error)


class BundleFormatError(ValueError):
    """Raised for integrity or format violations during restore."""


class BundleCollisionError(BundleFormatError):
    """A bundle row differs from the row already held under its key."""

    def __init__(self, collisions: list[dict[str, Any]]) -> None:
        self.collisions = sorted(collisions, key=_collision_order)
        super().__init__(collision_message(self.collisions))


# ── Table coverage ─────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _entries(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The manifest's ``tables`` entries by file, refusing ambiguous names."""
    tables = manifest.get("tables")
    if not isinstance(tables, dict):
        return {}
    entries: dict[str, dict[str, Any]] = {}
    ambiguous: set[str] = set()
    for entry in tables.values():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("file") or "")
        if name in entries:
            ambiguous.add(name)
        else:
            entries[name] = entry
    if ambiguous:
        raise BundleFormatError(
            "bundle manifest has ambiguous table schema (refused before any write): "
            "table file(s) named by multiple logical tables: "
            + ", ".join(sorted(ambiguous))
        )
    return entries


def _contained(bundle_path: Path, name: str) -> Path | None:
    """The real path of one bundle file, or None when it resolves outside
    the bundle directory (a link, or a name with a path in it)."""
    root = os.path.realpath(bundle_path)
    full = os.path.realpath(os.path.join(root, name))
    if not full.startswith(root + os.sep):
        return None
    return Path(full)


def table_file(bundle_path: Path, name: str) -> Path:
    """The path of one table file; a file that is not inside the bundle
    directory refuses the bundle."""
    path = _contained(Path(bundle_path), name)
    if path is None:
        raise BundleFormatError(
            f"{name}: table file is outside the bundle directory "
            "(refused before any write)"
        )
    return path


def _entry_matches(bundle_path: Path, name: str, entry: dict[str, Any]) -> bool:
    """A pinned entry names a plain file of the bundle with the pinned
    content."""
    if not name or Path(name).name != name:
        return False
    path = _contained(bundle_path, name)
    if path is None or not path.is_file():
        return False
    return _sha256(path) == entry.get("sha256")


def mismatched_tables(bundle_path: Path, manifest: dict[str, Any]) -> list[str]:
    """Files whose content is not what the manifest's sha256 pins."""
    return sorted(
        name or "(unnamed)"
        for name, entry in _entries(manifest).items()
        if entry.get("sha256") and not _entry_matches(bundle_path, name, entry)
    )


def _mismatched_counts(bundle_path: Path, manifest: dict[str, Any]) -> list[str]:
    """Pinned tables whose nonblank JSONL rows disagree with their count."""
    mismatched = []
    for name, entry in sorted(_entries(manifest).items()):
        if not entry.get("sha256"):
            continue
        path = table_file(bundle_path, name)
        with path.open(encoding="utf-8") as handle:
            actual = sum(1 for line in handle if line.strip())
        declared = entry.get("count")
        if type(declared) is not int or declared < 0 or actual != declared:
            mismatched.append(
                f"{name or '(unnamed)'} (declared {declared!r}, found {actual})"
            )
    return mismatched


def uncovered_tables(
    bundle_path: Path, manifest: dict[str, Any], files: list[str]
) -> list[str]:
    """Table files a signed manifest does not cover: not named in ``tables``
    at all, or unpinned while the manifest pins another table."""
    entries = _entries(manifest)
    pins = any(entry.get("sha256") for entry in entries.values())
    out = []
    for name in sorted(set(files)):
        path = table_file(bundle_path, name)
        if not path.is_file():
            continue
        entry = entries.get(name)
        if entry is None or (pins and not entry.get("sha256")):
            out.append(name)
    return out


def require_table_integrity(
    bundle_path: Path, manifest: dict[str, Any], files: list[str], *, verified: bool
) -> None:
    """Refuse, before any write, a bundle whose table content is not what its
    manifest states (always) or not covered by its signature (``verified``).
    A verified signature without any table pins authenticates no table bytes.
    """
    changed = mismatched_tables(bundle_path, manifest)
    if changed:
        raise BundleFormatError(
            "bundle table content does not match the manifest digest "
            f"(refused before any write): {', '.join(changed)}"
        )
    if not verified:
        return
    entries = _entries(manifest)
    if not any(entry.get("sha256") for entry in entries.values()):
        raise BundleFormatError(
            "verified bundle manifest has no table sha256 pins; table content "
            "is not covered by the signature (refused before any write)"
        )
    uncovered = uncovered_tables(bundle_path, manifest, files)
    if uncovered:
        raise BundleFormatError(
            "bundle carries table file(s) its signed manifest does not cover "
            f"(refused before any write): {', '.join(uncovered)}"
        )
    counts = _mismatched_counts(bundle_path, manifest)
    if counts:
        raise BundleFormatError(
            "bundle table row count does not match the manifest count "
            "(refused before any write): " + ", ".join(counts)
        )


# ── Planes ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Incoming:
    """One bundle row as the import would write it."""

    key: str
    identity: dict[str, Any]
    parents: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Normalisers:
    """The import's own row normalisers: the gate compares what the restore
    would write, so the two cannot drift."""

    artifact: Callable[[dict[str, Any]], dict[str, Any]]
    document: Callable[[dict[str, Any]], dict[str, Any]]
    node: Callable[[dict[str, Any]], Any]
    edge: Callable[[dict[str, Any]], Any]
    catalog: Callable[[dict[str, Any]], tuple[Any, ...]]
    trusted_vector: Callable[[dict[str, Any]], bool]


@dataclass(frozen=True)
class PlaneView:
    """One key of one plane: how a bundle row and a stored row compare.

    ``sql`` selects ``key``, ``holder`` (the owning project) and ``fields``
    for ``$1`` (text[], from ``lookup``) and, when ``scope`` is set, ``$2``.
    """

    name: str
    file: str
    table: str
    key_name: str
    fields: tuple[str, ...]
    sql: str
    incoming: Callable[[dict[str, Any]], Incoming | None]
    scope: str | None = None
    hash_decides: bool = False
    lookup: Callable[[list[str]], list[str]] = list
    #: False for a plane's second key: its rows are counted once.
    counted: bool = True
    decode: Callable[[dict[str, Any]], dict[str, Any]] | None = None


def float32(vector: list[Any]) -> list[float]:
    """A vector at the precision pgvector stores it."""
    return list(
        struct.unpack(f"{len(vector)}f", struct.pack(f"{len(vector)}f", *vector))
    )


def _vector_text(value: Any) -> list[float]:
    if isinstance(value, list):
        return float32(value)
    text = str(value or "").strip().strip("[]")
    return float32([float(part) for part in text.split(",") if part.strip()])


#: What a review writes into ``content`` (``store.establish_node`` / ``_edge``).
REVIEW_KEYS = ("review", "aliases_reviewed")


def unreviewed(content: Any) -> Any:
    """``content`` without what a review wrote into it."""
    content = _decoded(content)
    if not isinstance(content, dict):
        return content
    return {key: value for key, value in content.items() if key not in REVIEW_KEYS}


def _decode_reviewed(identity: dict[str, Any]) -> dict[str, Any]:
    return {**identity, "content": unreviewed(identity.get("content"))}


def _decode_vector(identity: dict[str, Any]) -> dict[str, Any]:
    return {**identity, "embedding": _vector_text(identity.get("embedding"))}


def _artifact_view(n: Normalisers) -> PlaneView:
    def incoming(row: dict[str, Any]) -> Incoming:
        kw = n.artifact(row)
        return Incoming(kw["artifact_id"], {"content_hash": kw["content_hash"]})

    return PlaneView(
        name="artifacts",
        file="artifacts.jsonl",
        table="knowledge_artifacts",
        key_name="artifact_id",
        fields=("content_hash",),
        sql="SELECT artifact_id AS key, project_id AS holder, content_hash "
        "FROM knowledge_artifacts WHERE artifact_id = ANY($1::text[])",
        incoming=incoming,
    )


_IR_JOIN = (
    "FROM knowledge_ir i LEFT JOIN knowledge_artifacts a "
    "ON a.artifact_id = i.artifact_id "
)


def _document_view(n: Normalisers) -> PlaneView:
    fields = ("artifact_id", "ir_type", "version", "content", "content_hash")

    def incoming(row: dict[str, Any]) -> Incoming:
        kw = n.document(row)
        return Incoming(
            kw["ir_id"],
            {name: kw[name] for name in fields},
            (("artifact", kw["artifact_id"]),),
        )

    return PlaneView(
        name="documents",
        file="documents.jsonl",
        table="knowledge_ir",
        key_name="ir_id",
        fields=fields,
        sql="SELECT i.ir_id AS key, a.project_id AS holder, i.artifact_id, "
        f"i.ir_type, i.version, i.content, i.content_hash {_IR_JOIN}"
        "WHERE i.ir_id = ANY($1::text[])",
        incoming=incoming,
    )


def _document_version_view(n: Normalisers) -> PlaneView:
    """``knowledge_ir`` is also unique on (artifact_id, version): another
    ir_id there made the insert a silent "duplicate"."""

    def incoming(row: dict[str, Any]) -> Incoming:
        kw = n.document(row)
        key = f"{kw['artifact_id']}{_KEY_SEP}{kw['version']}"
        return Incoming(key, {"ir_id": kw["ir_id"]})

    def artifact_ids(keys: list[str]) -> list[str]:
        return sorted({key.split(_KEY_SEP, 1)[0] for key in keys})

    return PlaneView(
        name="documents",
        file="documents.jsonl",
        table="knowledge_ir",
        key_name="artifact_id+version",
        fields=("ir_id",),
        sql=f"SELECT i.artifact_id || E'\\x1f' || i.version::text AS key, "
        f"a.project_id AS holder, i.ir_id {_IR_JOIN}"
        "WHERE i.artifact_id = ANY($1::text[])",
        incoming=incoming,
        lookup=artifact_ids,
        counted=False,
    )


def _node_parents(node: Any) -> tuple[tuple[str, str], ...]:
    """The IR a node cites and the artifact its content names."""
    content = node.content if isinstance(node.content, dict) else {}
    refs = (("ir", node.source_ir), ("artifact", content.get("artifact_id")))
    return tuple((kind, str(ref)) for kind, ref in refs if ref)


def _node_view(n: Normalisers) -> PlaneView:
    def incoming(row: dict[str, Any]) -> Incoming:
        node = n.node(row)
        parents = _node_parents(node)
        return Incoming(
            node.node_id,
            {
                "content_hash": node.content_hash,
                "label": node.label,
                "node_type": node.node_type,
                "content": unreviewed(node.content),
                "source_ir": node.source_ir,
            },
            parents,
        )

    return PlaneView(
        name="nodes",
        file="nodes.jsonl",
        table="knowledge_nodes",
        key_name="node_id",
        fields=("content_hash", "label", "node_type", "content", "source_ir"),
        sql="SELECT node_id AS key, project_id AS holder, content_hash, label, "
        "node_type, content, source_ir FROM knowledge_nodes "
        "WHERE node_id = ANY($1::text[])",
        incoming=incoming,
        hash_decides=True,
        decode=_decode_reviewed,
    )


def _edge_view(n: Normalisers) -> PlaneView:
    def incoming(row: dict[str, Any]) -> Incoming:
        edge = n.edge(row)
        return Incoming(
            edge.edge_id,
            {
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "relation_type": edge.relation_type,
                "content": unreviewed(edge.content),
            },
        )

    return PlaneView(
        name="edges",
        file="edges.jsonl",
        table="knowledge_edges",
        key_name="edge_id",
        fields=("source_id", "target_id", "relation_type", "content"),
        sql="SELECT edge_id AS key, project_id AS holder, source_id, target_id, "
        "relation_type, content FROM knowledge_edges "
        "WHERE edge_id = ANY($1::text[])",
        incoming=incoming,
        decode=_decode_reviewed,
    )


def _vector_view(n: Normalisers, dest_model: str) -> PlaneView:
    def incoming(row: dict[str, Any]) -> Incoming | None:
        if not n.trusted_vector(row):
            return None  # never imported: left for the destination to embed
        node_id = str(row["node_id"])
        return Incoming(
            node_id,
            {
                "content_hash": str(row.get("content_hash") or ""),
                "dimension": len(row["embedding"]),
                "embedding": float32(row["embedding"]),
            },
            (("node", node_id),),
        )

    return PlaneView(
        name="node_embeddings",
        file="node_embeddings.jsonl",
        table="knowledge_node_embeddings",
        key_name="node_id",
        fields=("content_hash", "dimension", "embedding"),
        sql="SELECT e.node_id AS key, n.project_id AS holder, e.content_hash, "
        "e.dimension, e.embedding::text AS embedding "
        "FROM knowledge_node_embeddings e "
        "JOIN knowledge_nodes n ON n.node_id = e.node_id "
        "WHERE e.node_id = ANY($1::text[]) AND e.model_name = $2",
        incoming=incoming,
        scope=dest_model,
        hash_decides=True,
        decode=_decode_vector,
    )


_CATALOG_FIELDS = (
    "summary",
    "deterministic_summary",
    "perception_summary",
    "perception_model",
    "tags",
    "filename_signals",
    "detected_modality",
)


def _catalog_view(n: Normalisers, project_id: str) -> PlaneView:
    def incoming(row: dict[str, Any]) -> Incoming:
        params = n.catalog(row)
        # (project, key, state, *compared fields): the state is local.
        return Incoming(
            str(params[1]), dict(zip(_CATALOG_FIELDS, params[3:], strict=True))
        )

    return PlaneView(
        name="catalog",
        file="catalog.jsonl",
        table="catalog_objects",
        key_name="s3_key",
        fields=_CATALOG_FIELDS,
        sql=f"SELECT s3_key AS key, project_id AS holder, {', '.join(_CATALOG_FIELDS)} "
        "FROM catalog_objects WHERE s3_key = ANY($1::text[]) AND project_id = $2",
        incoming=incoming,
        scope=project_id,
    )


def _a2l_view(plane: Any, project_id: str) -> PlaneView:
    """Preflight one A2L table using the restore's portable artifact key."""
    fields = tuple(name for name, _default in plane.defaults)

    def incoming(row: dict[str, Any]) -> Incoming:
        ref = plane.reference(row)
        second = str(row.get(plane.second_key) or "")
        return Incoming(f"{ref}{_KEY_SEP}{second}", plane.values(row))

    def refs(keys: list[str]) -> list[str]:
        return sorted({key.split(_KEY_SEP, 1)[0] for key in keys})

    return PlaneView(
        name=plane.name,
        file=f"{plane.name}.jsonl",
        table=plane.table,
        key_name=f"artifact+{plane.second_key}",
        fields=fields,
        sql=(
            f"SELECT refs.ref || E'\\x1f' || l.{plane.second_key} AS key, "
            f"a.project_id AS holder, {', '.join('l.' + name for name in fields)} "
            f"FROM {plane.table} l "
            f"JOIN knowledge_artifacts a ON a.id = l.{plane.artifact_column} "
            "CROSS JOIN LATERAL (VALUES (a.artifact_id), (a.id::text)) AS refs(ref) "
            "WHERE refs.ref = ANY($1::text[]) AND a.project_id = $2"
        ),
        incoming=incoming,
        scope=project_id,
        lookup=refs,
    )


def plane_views(n: Normalisers, project_id: str, dest_model: str) -> list[PlaneView]:
    """Every pre-checked key of every plane, in restore order."""
    from . import bundle_a2l

    return [
        _artifact_view(n),
        _document_view(n),
        _document_version_view(n),
        _node_view(n),
        _edge_view(n),
        _vector_view(n, dest_model),
        _catalog_view(n, project_id),
        _a2l_view(bundle_a2l.LINKS, project_id),
        _a2l_view(bundle_a2l.REFS, project_id),
    ]


# ── Comparison and the readable diff ───────────────────────────────────────


def _decoded(value: Any) -> Any:
    """A JSON column read through a pool without the JSON codec."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _same(incoming: Any, stored: Any) -> bool:
    """Equal values; two empty values (None, '', {}, []) are equal."""
    if not isinstance(incoming, str):
        stored = _decoded(stored)
    return incoming == stored or (not incoming and not stored)


def differing_fields(
    view: PlaneView, incoming: dict[str, Any], stored: dict[str, Any]
) -> list[str]:
    """The compared fields on which two rows of one key differ."""
    hashes = incoming.get("content_hash"), stored.get("content_hash")
    fields: tuple[str, ...] = view.fields
    if view.hash_decides and all(hashes):
        fields = ("content_hash",)
    return [name for name in fields if not _same(incoming[name], stored.get(name))]


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _brief(value: Any) -> Any:
    """A value short enough to read in a refusal."""
    value = _decoded(value)
    if isinstance(value, (dict, list)):
        return f"sha256:{_digest(value)[:12]} ({len(value)} item(s))"
    if isinstance(value, str) and len(value) > 64:
        return value[:64] + "…"
    return value


def _field_diff(incoming: Any, stored: Any, withheld: bool) -> dict[str, Any]:
    """One field's two sides; a row another project holds shows no value."""
    diff: dict[str, Any] = {"incoming": _brief(incoming)}
    if withheld:
        return diff
    stored = _decoded(stored)
    diff["existing"] = _brief(stored)
    if isinstance(incoming, dict) and isinstance(stored, dict):
        diff["keys"] = sorted(
            key
            for key in {*incoming, *stored}
            if not _same(incoming.get(key), stored.get(key))
        )[:10]
    return diff


def _display_key(key: str) -> str:
    return key.replace(_KEY_SEP, " v")


def _existing_collision(
    view: PlaneView,
    item: Incoming,
    stored: dict[str, Any],
    fields: list[str],
    withheld: bool,
) -> dict[str, Any]:
    collision: dict[str, Any] = {
        "plane": view.name,
        "table": view.table,
        "key": view.key_name,
        "id": _display_key(item.key),
        "kind": "existing_row_differs",
        "fields": {
            name: _field_diff(item.identity[name], stored.get(name), withheld)
            for name in fields
        },
    }
    if withheld:
        collision["existing"] = "held by another project (values withheld)"
    return collision


def _collision_order(collision: dict[str, Any]) -> tuple[Any, ...]:
    return (
        collision.get("plane", ""),
        collision.get("key", ""),
        collision.get("id", ""),
        collision.get("kind", ""),
    )


def _field_text(name: str, diff: dict[str, Any]) -> str:
    if "existing" not in diff:
        return f"{name}: incoming {diff['incoming']!r}"
    keys = f" (differs in {diff['keys']})" if diff.get("keys") else ""
    return (
        f"{name}: existing {diff['existing']!r} / incoming {diff['incoming']!r}{keys}"
    )


def _collision_line(collision: dict[str, Any]) -> str:
    where = (
        f"- {collision['plane']} {collision['key']}={collision['id']} "
        f"({collision['table']})"
    )
    if collision["kind"] == "duplicate_key_in_bundle":
        first, second = collision["lines"]
        return f"{where}: lines {first} and {second} of the bundle differ"
    fields = "; ".join(
        _field_text(name, diff) for name, diff in sorted(collision["fields"].items())
    )
    note = f" [{collision['existing']}]" if "existing" in collision else ""
    return f"{where}{note}: {fields}"


def collision_message(collisions: list[dict[str, Any]]) -> str:
    """The deterministic refusal: one readable line per collision (at most
    :data:`MAX_LISTED`), then the same diff as JSON."""
    listed = collisions[:MAX_LISTED]
    lines = [_collision_line(c) for c in listed]
    if len(collisions) > len(listed):
        lines.append(f"- … and {len(collisions) - len(listed)} more")
    return (
        "knowledge identity collision — import aborted per ADR-032 #4 "
        "(nothing was written; resolve the mismatch and retry): "
        f"{len(collisions)} collision(s)\n"
        + "\n".join(lines)
        + "\ndiff: "
        + json.dumps(listed, sort_keys=True, default=str, ensure_ascii=False)
    )


# ── Preflight ──────────────────────────────────────────────────────────────


@dataclass
class Decisions:
    """What the gate decided for one bundle and one target project."""

    target: str
    #: plane -> counts of ``rows`` / ``new`` / ``identical`` / ``duplicates``.
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    #: plane -> keys whose stored row is identical (nothing to write).
    identical: dict[str, set[str]] = field(default_factory=dict)
    collisions: list[dict[str, Any]] = field(default_factory=list)
    #: ids referenced by bundle rows, by kind (artifact / ir / node).
    parents: dict[str, set[str]] = field(default_factory=dict)
    #: the referenced ids another project holds, by kind.
    foreign: dict[str, set[str]] = field(default_factory=dict)
    _seen: dict[tuple[str, str], dict[str, tuple[int, str, str]]] = field(
        default_factory=dict
    )

    def is_identical(self, plane: str, key: str) -> bool:
        return key in self.identical.get(plane, ())

    def foreign_ids(self, kind: str) -> set[str]:
        return self.foreign.get(kind, set())

    def summary(self) -> dict[str, dict[str, int]]:
        """Per-plane counts for the import result."""
        return {plane: dict(counts) for plane, counts in sorted(self.counts.items())}

    def _count(self, view: PlaneView, what: str) -> None:
        if not view.counted:
            return
        counts = self.counts.setdefault(
            view.name, {"rows": 0, "new": 0, "identical": 0, "duplicates": 0}
        )
        counts[what] += 1

    def repeated(self, view: PlaneView, item: Incoming, line: int) -> bool:
        """True when an earlier row of the bundle carries this key (the row
        is then a duplicate: identical → dropped, differing → collision)."""
        self._count(view, "rows")
        for kind, ref in item.parents:
            self.parents.setdefault(kind, set()).add(ref)
        seen = self._seen.setdefault((view.name, view.key_name), {})
        mine = (
            line,
            str(item.identity.get("content_hash") or ""),
            _digest(item.identity),
        )
        first = seen.setdefault(item.key, mine)
        if first is mine:
            return False
        self._count(view, "duplicates")
        if not _same_row(view, first, mine):
            self.collisions.append(
                {
                    "plane": view.name,
                    "table": view.table,
                    "key": view.key_name,
                    "id": _display_key(item.key),
                    "kind": "duplicate_key_in_bundle",
                    "lines": [first[0], line],
                }
            )
        return True

    def decide(self, view: PlaneView, item: Incoming, stored: Any) -> None:
        """Record new / identical / collision for one row against the
        destination's row of the same key (``stored``: None = no such row)."""
        if stored is None:
            self._count(view, "new")
            return
        identity, holder = stored
        fields = differing_fields(view, item.identity, identity)
        if not fields:
            self._count(view, "identical")
            self.identical.setdefault(view.name, set()).add(item.key)
            return
        withheld = bool(holder) and holder != self.target
        self.collisions.append(
            _existing_collision(view, item, identity, fields, withheld)
        )


def _same_row(
    view: PlaneView, first: tuple[int, str, str], second: tuple[int, str, str]
) -> bool:
    if view.hash_decides and first[1] and second[1]:
        return first[1] == second[1]
    return first[2] == second[2]


def numbered_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """``(line number, row)`` of a JSONL table; a line that is not a JSON
    object refuses the bundle."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise BundleFormatError(
                    f"{path.name}: line {number} is not JSON ({exc})"
                ) from exc
            if not isinstance(row, dict):
                raise BundleFormatError(
                    f"{path.name}: line {number} is not a JSON object"
                )
            yield number, row


def _batches(
    rows: Iterator[tuple[int, dict[str, Any]]],
) -> Iterator[list[tuple[int, dict[str, Any]]]]:
    batch: list[tuple[int, dict[str, Any]]] = []
    for item in rows:
        batch.append(item)
        if len(batch) >= BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def _incoming(view: PlaneView, row: dict[str, Any]) -> Incoming | None:
    """The row as the import would write it; None for a row the import
    skips as malformed."""
    try:
        return view.incoming(row)
    except _ROW_ERRORS:
        return None


async def _stored_rows(
    view: PlaneView, conn: Any, keys: list[str]
) -> dict[str, tuple[dict[str, Any], str]]:
    """key -> (compared fields, holder project) of the destination's rows."""
    if not keys:
        return {}
    args: list[Any] = [view.lookup(keys)]
    if view.scope is not None:
        args.append(view.scope)
    found: dict[str, tuple[dict[str, Any], str]] = {}
    for record in await conn.fetch(view.sql, *args):
        identity = {name: record[name] for name in view.fields}
        if view.decode is not None:
            identity = view.decode(identity)
        found[str(record["key"])] = (identity, str(record["holder"] or ""))
    return found


Degraded = Callable[[str, str], None]


async def _scan(
    view: PlaneView, path: Path, conn: Any, decisions: Decisions, degraded: Degraded
) -> None:
    """Decide every row of one plane key, a batch of lookups at a time."""
    usable = True
    for batch in _batches(numbered_rows(path)):
        fresh = [
            item
            for line, row in batch
            if (item := _incoming(view, row)) is not None
            and not decisions.repeated(view, item, line)
        ]
        if not usable:
            continue
        try:
            stored = await _stored_rows(view, conn, [item.key for item in fresh])
        except Exception as exc:  # noqa: BLE001 — WP-18: the run goes on, marked degraded
            degraded(view.table, str(exc))
            usable = False
            continue
        for item in fresh:
            decisions.decide(view, item, stored.get(item.key))


_OWNER_SQL = {
    "artifact": "SELECT artifact_id AS id, project_id FROM knowledge_artifacts "
    "WHERE artifact_id = ANY($1::text[])",
    "ir": "SELECT i.ir_id AS id, a.project_id FROM knowledge_ir i "
    "JOIN knowledge_artifacts a ON a.artifact_id = i.artifact_id "
    "WHERE i.ir_id = ANY($1::text[])",
    "node": "SELECT node_id AS id, project_id FROM knowledge_nodes "
    "WHERE node_id = ANY($1::text[])",
}


async def _find_foreign(conn: Any, decisions: Decisions, degraded: Degraded) -> None:
    """The referenced parents another project holds: a bundle row must not
    attach a document, a node's provenance or a vector to one of those."""
    for kind, sql in _OWNER_SQL.items():
        refs = sorted(decisions.parents.get(kind, ()))
        held: set[str] = set()
        try:
            for start in range(0, len(refs), BATCH):
                rows = await conn.fetch(sql, refs[start : start + BATCH])
                held.update(
                    str(r["id"]) for r in rows if r["project_id"] != decisions.target
                )
        except Exception as exc:  # noqa: BLE001 — WP-18: marked degraded, not fatal
            degraded(f"{kind} owners", str(exc))
        decisions.foreign[kind] = held


async def preflight(
    bundle_path: Path,
    views: list[PlaneView],
    *,
    pool: Any,
    target: str,
    degraded: Degraded,
) -> Decisions:
    """Decide every plane before the first write; raises
    :class:`BundleCollisionError` naming each plane and key that collides.

    A store without a pool has no rows to collide with: only the bundle's
    own duplicate keys are checked."""
    decisions = Decisions(target)
    async with _lookup_connection(pool) as conn:
        for view in views:
            await _scan(
                view, table_file(bundle_path, view.file), conn, decisions, degraded
            )
        await _find_foreign(conn, decisions, degraded)
    if decisions.collisions:
        raise BundleCollisionError(decisions.collisions)
    return decisions


class _NoRows:
    """The lookup side of a store without a database."""

    async def fetch(self, *_args: Any) -> list[Any]:
        return []


@contextlib.asynccontextmanager
async def _lookup_connection(pool: Any) -> AsyncIterator[Any]:
    if pool is None:
        yield _NoRows()
        return
    async with pool.acquire() as conn:
        yield conn


__all__ = [
    "BundleCollisionError",
    "BundleFormatError",
    "Decisions",
    "Incoming",
    "Normalisers",
    "PlaneView",
    "collision_message",
    "differing_fields",
    "float32",
    "mismatched_tables",
    "numbered_rows",
    "plane_views",
    "preflight",
    "require_table_integrity",
    "table_file",
    "uncovered_tables",
]
