"""ADR-108 D-4 and D-5: a knowledge bundle holds no proposal of a work level.

The export read the whole project, so a bundle carried the proposals of every
level and the discarded ones, without their mark, and everybody saw them after
the import. The plane scan behind the export named their documents too, and so
did the review lists for a reader of another project. Needs a migrated
database; the world is the one of ``test_scope_visibility``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_k1_contributions_pg import _SECRET
from test_scope_visibility import (  # noqa: F401 — http, sync_pool: fixtures
    OWN,
    ROWS,
    SHARED,
    World,
    _db_url,
    _FetchPool,
    _get,
    _graph,
    _ok,
    http,
    sync_pool,
)
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge.bundle_export import KnowledgeExportEngine, verify_bundle_integrity
from umrs.knowledge.bundle_import import KnowledgeImportEngine
from umrs.knowledge.graph_registry import GraphRegistryStore
from umrs.knowledge.retrieval import lexical
from umrs.knowledge.store import KnowledgeStore

from umrs_protocol.handshake_hmac import sign_claims

pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

_KEY = "bundle-key"
#: The proposals of a level that are not discarded: a chunk, a fact and a
#: file node each.
TAGGED = {n for n, (tier, path) in ROWS.items() if tier == "proposed" and path} - {
    "foreign",
    "discarded",
}


class Project(World):
    """The world, with the rows that hang on a document."""

    def seed(self) -> None:
        for name in ROWS:
            if name != "foreign":
                self.catalogue(self.stored(name))
        super().seed()

    def document(self, name: str, tag: tuple[str, str | None]) -> None:
        super().document(name, tag)
        if name == "foreign":
            return
        self.run(
            "INSERT INTO knowledge_ir (ir_id, artifact_id, ir_type, content, content_hash) "
            "VALUES (%s, %s, 'document', %s::jsonb, 'h')",
            f"ir-{self.project}-{name}",
            self.art(name),
            json.dumps({"text": f"zeolite text {self.project}-{name}"}),
        )
        content = json.dumps({"kind": "document", "document_id": self.art(name)})
        self.node(f"file-{self.project}-{name}", name, content, tag, self.project)
        self.run(
            "UPDATE knowledge_nodes SET source_ir = %s WHERE node_id = %s",
            f"ir-{self.project}-{name}",
            f"fact-{self.project}-{name}",
        )

        # The catalog finds the document by its chunk's file: a COMPLETE one.
        self.run(
            "UPDATE knowledge_nodes SET content = content || jsonb_build_object('s3_object', "
            "%s::text) WHERE node_id = %s",
            self.stored(name),
            self.chunk(name),
        )

    def stored(self, name: str) -> str:
        return f"projects/{self.project}/knowledge/artifacts/{self.art(name)}"

    def catalogue(self, key: str, node_id: str | None = None) -> None:
        self.run(
            "INSERT INTO catalog_objects (project_id, s3_key, state, summary, node_id) "
            "VALUES (%s, %s, 'ready', %s, %s)",
            self.project,
            key,
            f"what {key} says",
            node_id,
        )

    def drop(self) -> None:
        self.run(
            "SELECT set_config('umrs.redacting', 'on', true); "
            "DELETE FROM knowledge_artifacts WHERE project_id = %s",
            self.project,
        )
        super().drop()
        for table in ("skills", "scientific_catalogs"):
            self.run(f"DELETE FROM {table} WHERE project_id = %s", self.project)
        self.run("DELETE FROM catalog_objects WHERE project_id = %s", self.project)


@pytest.fixture()
def world(sync_pool: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Project]:  # noqa: F811
    # The export takes its plane scan whenever a DSN is set, as on a server.
    monkeypatch.setenv("UMRS_DB_URL", str(_db_url()))
    w = Project(sync_pool)
    GraphRegistryStore(sync_pool).ensure_default_graph(w.project)
    lexical.clear_caches()
    w.seed()
    yield w
    w.drop()


class _ValuePool(_FetchPool):
    async def fetchval(self, sql: str, *params: Any) -> Any:
        row = await self.fetchrow(sql, *params)
        return row[0] if row else None


def _export(w: Project, root: Path) -> tuple[Path, Any]:
    """The bundle that the export job writes, and its answer."""
    engine = KnowledgeExportEngine(
        store=KnowledgeStore(_FetchPool()), output_dir=root, secret_key=_KEY
    )
    result = asyncio.run(engine.export_project(w.project))
    return Path(result.bundle_path), result


def _import(w: Project, bundle: Path) -> Any:
    engine = KnowledgeImportEngine(store=KnowledgeStore(_FetchPool()), secret_key=_KEY)
    return asyncio.run(engine.import_project(bundle, target_project_id=w.project))


def _rows(bundle: Path, table: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (bundle / f"{table}.jsonl").read_text().splitlines()]


def _manifest(bundle: Path) -> dict[str, Any]:
    return json.loads((bundle / "manifest.json").read_text())


def _files(bundle: Path) -> dict[str, str]:
    return {p.name: p.read_text() for p in bundle.iterdir() if p.is_file()}


def test_a_bundle_holds_what_a_reader_without_a_scope_sees(world: Project, tmp_path: Path) -> None:
    files = _files(_export(world, tmp_path)[0])
    named = {name: world.named(text) for name, text in files.items() if world.named(text)}
    assert set(named) >= {
        f"{table}.jsonl"
        for table in ("artifacts", "documents", "nodes", "edges", "node_embeddings", "catalog")
    } | {"a2l_links.jsonl"}
    assert {name: rows for name, rows in named.items() if rows - SHARED} == {}


def test_the_manifest_and_the_answer_count_what_was_left_out(
    world: Project, tmp_path: Path
) -> None:
    bundle, result = _export(world, tmp_path)
    # Three nodes each, and the edge of the sibling between shared nodes.
    left_out = {"artifacts": len(TAGGED), "nodes": 3 * len(TAGGED), "edges": 1}
    # The established edge from the hub to the chunk of each hidden document.
    edges = len(ROWS.keys() - SHARED)
    attempt = SimpleNamespace(metrics={})
    ka._write_result(attempt, result)
    for answer in (_manifest(bundle), json.loads(attempt.metrics["result"])):
        assert answer["work_level_proposals_left_out"] == left_out
        assert answer["edges_to_left_out_nodes"] == edges


def test_the_counts_and_the_signature_match_the_tables(world: Project, tmp_path: Path) -> None:
    bundle, result = _export(world, tmp_path)
    assert verify_bundle_integrity(bundle, _KEY)
    tables = _manifest(bundle)["tables"]
    assert {t: e["count"] for t, e in tables.items()} == {t: len(_rows(bundle, t)) for t in tables}
    assert result.artifact_count == len(SHARED)


def _values(bundle: Path, *columns: str) -> set[str]:
    """What the rows hold in the given ``table.column`` fields, if anything."""
    split = [column.split(".") for column in columns]
    return {row[key] for table, key in split for row in _rows(bundle, table)} - {None}


def test_no_row_names_one_that_was_left_out(world: Project, tmp_path: Path) -> None:
    fact = f"fact-{world.project}-sibling"
    world.run("UPDATE knowledge_nodes SET status = 'established' WHERE node_id = %s", fact)
    bundle, _result = _export(world, tmp_path)
    nodes = _values(bundle, "nodes.node_id")
    assert fact in nodes, "an established row travels, its document does not"
    ends = _values(bundle, "edges.source_id", "edges.target_id", "node_embeddings.node_id")
    assert ends <= nodes
    documents = _values(
        bundle, "documents.artifact_id", "a2l_links.artifact_ref", "a2l_refs.artifact_ref"
    )
    assert documents <= _values(bundle, "artifacts.artifact_id")
    assert _values(bundle, "nodes.source_ir") <= _values(bundle, "documents.ir_id")


def test_an_import_restores_the_bundle_and_nothing_else(world: Project, tmp_path: Path) -> None:
    """Also the established fact whose document stayed: naming its IR broke
    the foreign key and the whole import."""
    fact = f"fact-{world.project}-sibling"
    world.run("UPDATE knowledge_nodes SET status = 'established' WHERE node_id = %s", fact)
    bundle, result = _export(world, tmp_path)
    world.drop()
    restored = _import(world, bundle)
    assert (restored.verified, restored.node_count) == (True, result.node_count)
    stored = world.run("SELECT node_id FROM knowledge_nodes WHERE project_id = %s", world.project)
    assert world.named(" ".join(row[0] for row in stored)) == SHARED | {"sibling"}
    assert [row[0] for row in stored if "sibling" in row[0]] == [fact]


def test_a_catalog_row_stays_out_only_with_the_file_of_a_proposal(
    world: Project, tmp_path: Path
) -> None:
    staged = f"knowledge-uploads/{world.project}/u-1/report.pdf"
    shared = f"{world.project}/data/table.csv"
    for name, key in (("own", staged), ("sibling", shared)):
        world.run(
            "UPDATE knowledge_artifacts SET metadata = %s::jsonb WHERE artifact_id = %s",
            json.dumps({"staged_from": f"s3://bucket/{key}"}),
            world.art(name),
        )
        world.catalogue(key)
    world.catalogue("linked", node_id=f"file-{world.project}-discarded")
    world.catalogue("linked-shared", node_id=f"file-{world.project}-untagged")
    keys = {row["s3_key"] for row in _rows(_export(world, tmp_path)[0], "catalog")}
    # A level that read a file of the project does not take its catalog row away.
    assert keys == {shared, "linked-shared", *map(world.stored, SHARED)}


def test_the_working_copy_keeps_no_file_of_an_earlier_export(
    world: Project, tmp_path: Path
) -> None:
    """The archive packs the whole directory: an object that an earlier export
    carried went along with a bundle that does not list it."""
    raw = tmp_path / world.project / "raw"
    raw.mkdir(parents=True)
    (raw / ("0" * 64)).write_text("the file of a document that is discarded now")
    (raw.parent / "raw_objects.jsonl").write_text("{}\n")
    bundle, _result = _export(world, tmp_path)
    assert not raw.exists()
    assert not (bundle / "raw_objects.jsonl").exists()


# ── a document that the target erased ───────────────────────────────────────


def _from_ir(w: Project) -> str:
    return "sibling"


def _from_content(w: Project) -> str:
    w.run(
        "UPDATE knowledge_nodes SET source_ir = NULL, content = content || "
        "jsonb_build_object('artifact_id', %s::text) WHERE node_id = %s",
        w.art("sibling"),
        f"fact-{w.project}-sibling",
    )
    return "sibling"


def _from_an_older_ir(w: Project) -> str:
    """The document is in the bundle, the record the fact came from is not."""
    w.run("UPDATE knowledge_ir SET status = 'superseded' WHERE artifact_id = %s", w.art("untagged"))
    return "untagged"


def _tombstone(w: Project, name: str, state: str) -> None:
    """The same bytes under an id of the target, erased or held there."""
    w.run(
        "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
        "source_ref, tier, status, metadata) VALUES (%s, %s, 'document', %s, 'k', "
        "'established', %s, %s::jsonb)",
        f"art-{w.project}-local",
        w.art(name),
        w.project,
        "redacted" if state == "erased" else "active",
        json.dumps({"redacted": {"at": "2026-12-01"}}),
    )


@pytest.mark.parametrize("derived", [_from_ir, _from_content, _from_an_older_ir])
@pytest.mark.parametrize("state", ["erased", "held"])
def test_a_fact_of_an_erased_document_is_not_imported(
    world: Project, tmp_path: Path, derived: Any, state: str
) -> None:
    """The fact is established and travels; its document stays here, so only
    the fact's row can tell the target what it comes from."""
    name = derived(world)
    fact = f"fact-{world.project}-{name}"
    world.run("UPDATE knowledge_nodes SET status = 'established' WHERE node_id = %s", fact)
    world.edge("to-fact", world.hub, fact, ("established", None))
    world.run(
        "INSERT INTO knowledge_node_embeddings (node_id, model_name, dimension, embedding) "
        "SELECT %s, model_name, dimension, embedding FROM knowledge_node_embeddings "
        "WHERE node_id = %s",
        fact,
        world.chunk("untagged"),
    )
    bundle, _result = _export(world, tmp_path)
    assert fact in _values(bundle, "nodes.node_id") & _values(bundle, "node_embeddings.node_id")
    world.drop()
    _tombstone(world, name, state)
    _import(world, bundle)
    rows = "SELECT node_id FROM knowledge_nodes WHERE project_id = %s"
    stored = {row[0] for row in world.run(rows, world.project)}
    assert fact not in stored
    assert f"fact-{world.project}-promoted" in stored
    ends = "SELECT target_id FROM knowledge_edges WHERE project_id = %s"
    assert (fact,) not in world.run(ends, world.project)


def test_the_summary_of_an_erased_file_is_not_imported(world: Project, tmp_path: Path) -> None:
    """A level read a file of the project: the catalog row travels, with the
    hash of the file and not with the document of the level."""
    key = f"{world.project}/data/table.csv"
    world.run(
        "UPDATE knowledge_artifacts SET metadata = %s::jsonb, content_hash = %s "
        "WHERE artifact_id = %s",
        json.dumps({"staged_from": f"s3://bucket/{key}"}),
        "a" * 64,
        world.art("sibling"),
    )
    # The key of the stored copy ends in the hash, which is another one now.
    world.run("DELETE FROM catalog_objects WHERE s3_key = %s", world.stored("sibling"))
    world.catalogue(key)
    bundle, _result = _export(world, tmp_path)
    assert world.named((bundle / "catalog.jsonl").read_text()) == SHARED
    world.drop()
    _tombstone(world, "none", "erased")
    world.run(
        "SELECT set_config('umrs.redacting', 'on', true); "
        "UPDATE knowledge_artifacts SET content_hash = %s WHERE artifact_id = %s",
        "a" * 64,
        f"art-{world.project}-local",
    )
    _import(world, bundle)
    stored = world.run("SELECT s3_key FROM catalog_objects WHERE project_id = %s", world.project)
    assert {row[0] for row in stored} == set(map(world.stored, SHARED))


def test_the_export_stops_when_the_documents_cannot_be_read(
    world: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from umrs.knowledge import bundle_left_out

    monkeypatch.setattr(bundle_left_out, "DOCUMENTS_SQL", "SELECT $1::text FROM no_such_table")
    with pytest.raises(Exception, match="no_such_table"):
        _export(world, tmp_path)


# ── skills compiled from a document ─────────────────────────────────────────


def _skill(w: Project, name: str, status: str = "pending_review") -> str:
    """The row that the understand job registers for a document."""
    from umrs.knowledge.compiled_skill import CompiledSkill

    skill = CompiledSkill(
        f"skill-{w.project}-{name}",
        w.project,
        f"{w.project}-{name}: {status}",
        "",
        [],
        [],
        [],
        [f"ir-{w.project}-{name}"],
        [w.art(name)],
    )
    w.run(
        "INSERT INTO skills (skill_id, name, version, scope, owner_id, project_id, skill_md, "
        "manifest, review_state, enabled) VALUES (%s, %s, '1.0.0', 'project', 'compiler', %s, "
        "'', %s::jsonb, %s::jsonb, %s)",
        skill.skill_id,
        skill.title,
        w.project,
        json.dumps(ka._compiled_manifest(skill)),
        json.dumps(ka._proposal_review_state(skill) | {"status": status}),
        status == "approved",
    )
    return skill.skill_id


def test_the_manifest_names_no_unreviewed_skill_of_a_left_out_document(
    world: Project, tmp_path: Path
) -> None:
    ids = [_skill(world, name) for name in ROWS if name not in ("foreign", "ancestor")]
    ids.append(_skill(world, "ancestor", "approved"))
    world.run(
        "INSERT INTO scientific_catalogs (catalog_id, project_id, name, version, status, "
        "owner_id, skill_ids) VALUES (%s, %s, 'c', '1', 'active', 'alice', %s::jsonb)",
        f"cat-{world.project}",
        world.project,
        json.dumps(ids),
    )
    manifest = _manifest(_export(world, tmp_path)[0])
    listed = json.dumps(manifest["skills"])
    assert world.named(listed) == SHARED | {"ancestor"}
    members = json.dumps(manifest["catalog"]["members"])
    names = {n for n in ROWS if f"{world.project}-{n}: " in members}
    assert names == SHARED | {"ancestor"}


def test_no_skill_is_compiled_from_a_proposal_of_a_work_level(world: Project) -> None:
    for name in ROWS.keys() - {"foreign"}:
        world.run(
            "UPDATE knowledge_ir SET content = %s::jsonb WHERE artifact_id = %s",
            json.dumps({"objective": f"{world.project}-{name}", "methodology": "weigh it"}),
            world.art(name),
        )
    store = KnowledgeStore(_ValuePool())
    assert asyncio.run(ka._compile_skill_proposals(store, world.project)) == len(SHARED)
    rows = world.run("SELECT name FROM skills WHERE project_id = %s", world.project)
    assert world.named(" ".join(row[0] for row in rows)) == SHARED


# ── the same rows elsewhere ─────────────────────────────────────────────────


def test_the_plane_scan_names_only_what_its_caller_sees(
    http: Any,  # noqa: F811
    world: Project,
) -> None:
    for scope, seen in ((None, SHARED), (OWN, SHARED | {"ancestor", "own"})):
        report = _ok(http(scope).get("/umrs/knowledge/reconcile"))
        assert world.named(json.dumps(report)) == seen
        assert sum(report["counts"].values()) - report["orphaned_vector_rows"] == len(seen)


def test_a_document_with_unreviewed_chunks_is_not_reported_as_broken(world: Project) -> None:
    from umrs.knowledge.plane_reconciler import scan_project

    file = f"file-{world.project}-own"
    world.run("UPDATE knowledge_nodes SET status = 'established' WHERE node_id = %s", file)
    report = scan_project(world.pool, world.project)
    named = {a.document_id: a.chunk_count for a in report.assets}
    assert named == {world.art(name): 1 for name in SHARED | {"own"}}


@pytest.mark.parametrize("read", ["inbox", "documents", "stats"])
def test_a_reader_of_another_project_reviews_no_work_level(
    http: Any,  # noqa: F811
    world: Project,
    read: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A graph or corpus shared with a circle or a person opens what the
    project's own readers get outside a review."""
    from umrs.api import rag

    monkeypatch.setattr(rag, "shared_corpus_readable", lambda *_a: True)
    world.run(
        "UPDATE knowledge_graphs SET access = '[\"user:bob\"]' WHERE graph_id = %s", world.graph
    )
    client = http(None)
    client.headers.update(
        {
            "X-User-ID": "bob",
            "X-Verified-Project-ID": "site-b",
            "X-Verified-HMAC": sign_claims(_SECRET, "bob", "site-b", False),
        }
    )
    if read == "stats":
        stats = _ok(client.get("/umrs/rag/stats", params={"project_id": world.project}))
        assert (stats["documents"], stats["chunks"]) == (len(SHARED), len(SHARED))
    elif read == "documents":
        text = _get(client, "rag/documents", project_id=world.project)
        assert world.named(text) == SHARED
    else:
        assert world.named(_graph("proposed")(client, world)) == {"untagged"}
