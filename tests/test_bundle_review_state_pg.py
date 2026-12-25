"""A knowledge bundle keeps the review state and leaves private graphs out.

Before: the bundle had no tier, so a proposal came back as reviewed knowledge
(ADR-084); the export selected by project only, so a member's personal graph
travelled in an archive that every member can download; and the tables were
read one after another, so a change in between broke the import. Needs a
migrated database; the world is the one of ``test_bundle_work_levels_pg``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_bundle_work_levels_pg import (  # noqa: F401 — http, sync_pool, world: fixtures
    _KEY,
    Project,
    _export,
    _files,
    _manifest,
    _rows,
    http,
    sync_pool,
    world,
)
from test_scope_visibility import _db_url, _FetchPool, _ok
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge.bundle_export import KnowledgeExportEngine
from umrs.knowledge.bundle_import import KnowledgeImportEngine
from umrs.knowledge.graph_registry import GraphRegistryStore
from umrs.knowledge.store import KnowledgeStore

pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

REVIEW = {"established_by": "alice", "evidence_refs": ["run-1"]}


def _import(w: Project, bundle: Path, verify: bool = True, **options: Any) -> Any:
    engine = KnowledgeImportEngine(
        store=KnowledgeStore(_FetchPool()), secret_key=_KEY, imported_by="bob", **options
    )
    return asyncio.run(engine.import_project(bundle, target_project_id=w.project, verify=verify))


def _tiers(w: Project) -> dict[str, str]:
    """row id -> tier of every node, edge and artifact."""
    return {
        row[0]: row[1]
        for table, key, tier in (
            ("nodes", "node_id", "status"),
            ("edges", "edge_id", "status"),
            ("artifacts", "artifact_id", "tier"),
        )
        for row in w.run(
            f"SELECT {key}, {tier} FROM knowledge_{table} WHERE project_id = %s",
            w.project,
        )
    }


def _proposed(w: Project) -> set[str]:
    return {row for row, tier in _tiers(w).items() if tier == "proposed"}


def _content(w: Project, node: str) -> dict[str, Any]:
    ((content,),) = w.run("SELECT content FROM knowledge_nodes WHERE node_id = %s", node)
    return content


def _review(w: Project, node: str) -> None:
    w.run(
        "UPDATE knowledge_nodes SET confidence = 0.75, "
        "content = content || jsonb_build_object('review', %s::jsonb) WHERE node_id = %s",
        json.dumps(REVIEW),
        node,
    )


def _reseal(bundle: Path) -> None:
    """The digests of the edited tables; the signature no longer fits."""
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    for entry in manifest["tables"].values():
        entry["sha256"] = hashlib.sha256((bundle / entry["file"]).read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))


def _without_tiers(bundle: Path) -> Path:
    """The bundle as a server from before the field wrote it."""
    for table in ("nodes", "edges", "artifacts"):
        rows = [
            {k: v for k, v in row.items() if k not in ("tier", "confidence")}
            for row in _rows(bundle, table)
        ]
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (bundle / f"{table}.jsonl").write_text(text)
    _reseal(bundle)
    return bundle


# ── 1. the review state ─────────────────────────────────────────────────────


def test_a_round_trip_keeps_every_tier(world: Project, tmp_path: Path) -> None:  # noqa: F811
    before = _tiers(world)
    bundle, _result = _export(world, tmp_path)
    world.drop()
    result = _import(world, bundle)
    after = _tiers(world)
    assert after == {row: before[row] for row in after}
    names = {f"fact-{world.project}-untagged", world.chunk("untagged"), world.art("untagged")}
    assert names <= _proposed(world)
    state = result.to_dict()["review_state"]
    assert (state["proposed"], state["not_stated"]) == (len(_proposed(world)), 0)
    assert state["established"] == len(after) - state["proposed"]


def test_an_established_row_names_who_reviewed_it_and_who_let_it_in(
    world: Project,  # noqa: F811
    tmp_path: Path,
) -> None:
    fact, open_one = (f"fact-{world.project}-{name}" for name in ("promoted", "untagged"))
    for node in (fact, open_one):
        _review(world, node)
    bundle, _result = _export(world, tmp_path)
    world.drop()
    _import(world, bundle)
    assert _content(world, fact)["review"] == {**REVIEW, "imported_by": "bob"}
    assert "review" not in _content(world, open_one), "a proposal has no reviewer"
    ((confidence,),) = world.run("SELECT confidence FROM knowledge_nodes WHERE node_id = %s", fact)
    assert confidence == pytest.approx(0.75)


@pytest.mark.parametrize("old", [False, True])
def test_an_importer_who_may_not_establish_brings_only_proposals(
    world: Project,  # noqa: F811
    tmp_path: Path,
    old: bool,
) -> None:
    """Also from a bundle without tiers: leaving the field out is no way in."""
    _review(world, f"fact-{world.project}-promoted")
    bundle = _export(world, tmp_path)[0]
    bundle = _without_tiers(bundle) if old else bundle
    world.drop()
    result = _import(world, bundle, verify=not old, may_establish=False)
    assert _proposed(world) == set(_tiers(world))
    assert "review" not in _content(world, f"fact-{world.project}-promoted")
    assert result.review_state["established"] == result.review_state["not_stated"] == 0


def test_a_bundle_without_tiers_imports_as_before_and_says_so(
    world: Project,  # noqa: F811
    tmp_path: Path,
) -> None:
    bundle = _without_tiers(_export(world, tmp_path)[0])
    world.drop()
    result = _import(world, bundle, verify=False)
    rows = _tiers(world)
    assert _proposed(world) == set()
    assert result.review_state == {"established": 0, "proposed": 0, "not_stated": len(rows)}


def test_an_unknown_tier_is_no_review(world: Project, tmp_path: Path) -> None:  # noqa: F811
    bundle = _export(world, tmp_path)[0]
    path = bundle / "nodes.jsonl"
    path.write_text(path.read_text().replace('"established"', '"checked"'))
    _reseal(bundle)
    world.drop()
    _import(world, bundle, verify=False)
    assert f"fact-{world.project}-promoted" in _proposed(world)


def test_an_import_changes_no_stored_row(world: Project, tmp_path: Path) -> None:  # noqa: F811
    """The bundle is from before a review here, in both directions."""
    bundle = _export(world, tmp_path)[0]
    raised, lowered = (f"fact-{world.project}-{name}" for name in ("untagged", "promoted"))
    world.run("UPDATE knowledge_nodes SET status = 'established' WHERE node_id = %s", raised)
    _review(world, raised)
    world.run("UPDATE knowledge_nodes SET status = 'proposed' WHERE node_id = %s", lowered)
    edge = f"edge-{world.project}-untagged"
    world.run(
        'UPDATE knowledge_edges SET content = \'{"review": {"established_by": "alice"}}\' '
        "WHERE edge_id = %s",
        edge,
    )
    before = _tiers(world)
    _import(world, bundle)
    assert _tiers(world) == before
    assert _content(world, raised)["review"] == REVIEW
    ((content,),) = world.run("SELECT content FROM knowledge_edges WHERE edge_id = %s", edge)
    assert content == {"review": {"established_by": "alice"}}


def test_a_row_stored_since_the_check_stays_as_it_is(world: Project) -> None:  # noqa: F811
    """The write of an import never updates, whatever the check saw."""
    from dataclasses import replace

    from umrs.knowledge.bundle_transaction import one_transaction

    async def write() -> tuple[bool, bool]:
        store = KnowledgeStore(_FetchPool())
        node = (await store.list_nodes(project_id=world.project))[0]
        edge = (await store.list_edges(project_id=world.project))[0]
        async with one_transaction(store) as bound:
            return (
                await bound.upsert_node(replace(node, label="other")),
                await bound.upsert_edge(replace(edge, content={"n": 1})),
            )

    labels = world.run(
        "SELECT node_id, label FROM knowledge_nodes WHERE project_id = %s ORDER BY 1", world.project
    )
    assert asyncio.run(write()) == (False, False)
    assert labels == world.run(
        "SELECT node_id, label FROM knowledge_nodes WHERE project_id = %s ORDER BY 1", world.project
    )


@pytest.mark.parametrize(
    ("actor", "scoped", "expected"),
    [("user", False, True), ("agent", False, False), ("user", True, False)],
)
def test_only_a_person_without_a_work_level_may_establish(
    monkeypatch: pytest.MonkeyPatch, actor: str, scoped: bool, expected: bool
) -> None:
    from umrs.api import _scope_identity, bundle_restore, scope_tokens
    from umrs.knowledge.access_scope import CallerScope
    from umrs.scopes.visibility import NO_SCOPE, ReadScope

    caller = CallerScope(user_id="bob", project_id="p")
    reads = ReadScope("p", "wave/one") if scoped else NO_SCOPE
    monkeypatch.setattr(bundle_restore, "request_actor", lambda _r: actor)
    monkeypatch.setattr(_scope_identity, "request_caller_scope", lambda _r: caller)
    monkeypatch.setattr(scope_tokens, "read_scope", lambda _r: reads)
    request: Any = SimpleNamespace()
    assert bundle_restore._may_establish(request, "p") is expected
    assert bundle_restore._may_establish(request, "other") is False


# ── 2. private graphs ───────────────────────────────────────────────────────


class Private:
    """Alice's personal graph in the project: a document with all that hangs
    on it, and an edge to a shared node."""

    def __init__(self, w: Project) -> None:
        self.w = w
        self.name = f"{w.project}-diary"
        registry = GraphRegistryStore(w.pool)
        self.graph = registry.create_graph(
            f"notes-{w.project}", owner_id="alice", project_id=None, kind="personal"
        ).graph_id
        w.catalogue(w.stored("diary"))
        w.document("diary", ("proposed", None))
        w.run(
            "UPDATE knowledge_nodes SET graph_id = %s WHERE node_id LIKE %s",
            self.graph,
            f"%{self.name}%",
        )
        for table in ("knowledge_edges", "knowledge_artifact_contributions"):
            w.run(
                f"UPDATE {table} t SET graph_id = %s WHERE to_jsonb(t)::text LIKE %s",
                self.graph,
                f"%{self.name}%",
            )
        w.edge("to-diary", w.hub, w.chunk("diary"), ("established", None))
        w.run(
            "INSERT INTO skills (skill_id, name, version, scope, owner_id, project_id, "
            "manifest) VALUES (%s, %s, '1.0.0', 'project', 'alice', %s, %s::jsonb)",
            f"sk-{self.name}",
            f"do-{self.name}",
            w.project,
            json.dumps({"source_artifact_ids": [w.art("diary")]}),
        )

    def drop(self) -> None:
        self.w.run("DELETE FROM knowledge_graphs WHERE graph_id = %s", self.graph)


@pytest.fixture()
def private(world: Project) -> Any:  # noqa: F811
    found = Private(world)
    yield found
    found.drop()


def test_a_bundle_holds_nothing_of_a_personal_graph(private: Private, tmp_path: Path) -> None:
    w = private.w
    private_files = _files(_export(w, tmp_path / "with")[0])
    assert {n for n, text in private_files.items() if private.name in text} == set()
    assert {n for n, text in private_files.items() if private.graph in text} == set()


def test_the_counts_do_not_tell_of_a_personal_graph(private: Private, tmp_path: Path) -> None:
    """The manifest is the same without it."""
    w = private.w
    level = ("proposed", "someone/else")
    w.node(f"scoped-{private.name}", "x", "{}", level, w.project)
    w.run(
        "UPDATE knowledge_nodes SET graph_id = %s WHERE node_id = %s",
        private.graph,
        f"scoped-{private.name}",
    )
    told = _manifest(_export(w, tmp_path / "with")[0])
    w.run("DELETE FROM knowledge_edges WHERE edge_id = %s", f"edge-{w.project}-to-diary")
    w.run("DELETE FROM knowledge_nodes WHERE graph_id = %s", private.graph)
    w.run("DELETE FROM skills WHERE project_id = %s", w.project)
    w.run("DELETE FROM catalog_objects WHERE s3_key = %s", w.stored("diary"))
    w.run(
        "SELECT set_config('umrs.redacting', 'on', true); "
        "DELETE FROM knowledge_artifacts WHERE artifact_id = %s",
        w.art("diary"),
    )
    without = _manifest(_export(w, tmp_path / "without")[0])
    for manifest in (told, without):
        for key in ("exported_at", "hash", "signature"):
            manifest.pop(key, None)
        manifest["reconciliation_snapshot"] = _steady(manifest["reconciliation_snapshot"])
    assert told == without


def _forget_contribution(p: Private) -> None:
    p.w.run("DELETE FROM knowledge_artifact_contributions WHERE artifact_id = %s", p.w.art("diary"))


def _mark_unknown(p: Private) -> None:
    """What a later upload of the same bytes writes for the earlier holder."""
    p.w.run(
        "UPDATE knowledge_artifact_contributions SET graph_id = '', user_id = '', "
        "origin_actor = 'unknown' WHERE artifact_id = %s",
        p.w.art("diary"),
    )


@pytest.mark.parametrize("lose", [_forget_contribution, _mark_unknown])
@pytest.mark.parametrize("nodes", ["none", "from its text", "file"])
def test_a_document_whose_graph_is_not_recorded_stays_out(
    private: Private,
    tmp_path: Path,
    lose: Any,
    nodes: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    w = private.w
    lose(private)
    kept = {"none": "", "from its text": f"fact-{private.name}", "file": f"file-{private.name}"}
    w.run(
        "DELETE FROM knowledge_nodes WHERE graph_id = %s AND node_id <> %s",
        private.graph,
        kept[nodes],
    )
    files = _files(_export(w, tmp_path)[0])
    assert {n for n, text in files.items() if private.name in text} == set()
    assert ("leaves out 1 artifacts" in caplog.text) is (nodes == "none")


@pytest.mark.parametrize("evidence", ["text", "document_id", "rag upload"])
def test_a_shared_document_from_before_contributions_travels(
    world: Project,  # noqa: F811
    tmp_path: Path,
    evidence: str,
) -> None:
    """A node in a copied graph says where it is."""
    art = world.art("untagged")
    fact = f"fact-{world.project}-untagged"
    world.run("DELETE FROM knowledge_artifact_contributions WHERE artifact_id = %s", art)
    world.run(
        "DELETE FROM knowledge_nodes WHERE node_id = ANY(%s)",
        [world.chunk("untagged"), f"file-{world.project}-untagged"],
    )
    if evidence != "text":
        document = art
        if evidence == "rag upload":
            document = f"upload-{world.project}"
            art = f"artifact-rag-{document}"
            world.run(
                "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
                "source_ref) VALUES (%s, %s, 'document', %s, 'k')",
                art,
                document,
                world.project,
            )
        world.run(
            "UPDATE knowledge_nodes SET source_ir = NULL, "
            "content = jsonb_build_object('document_id', %s::text) WHERE node_id = %s",
            document,
            fact,
        )
    bundle, _result = _export(world, tmp_path)
    assert art in {row["artifact_id"] for row in _rows(bundle, "artifacts")}


def _diary_in_both(p: Private) -> None:
    """The document node of a shared copy, which has no chunk yet."""
    w = p.w
    content = json.dumps({"kind": "document", "document_id": w.art("diary")})
    w.node(f"copy-{w.project}", "copy", content, ("established", None), w.project)
    w.run(
        "INSERT INTO knowledge_artifact_contributions (artifact_id, graph_id, user_id, "
        "project_id) VALUES (%s, %s, 'bob', %s)",
        w.art("diary"),
        w.graph,
        w.project,
    )


def test_the_scan_describes_only_the_copy_that_is_read(private: Private, tmp_path: Path) -> None:
    """With and without the private copy, the manifest and the answer are the same."""
    from umrs.api.knowledge import _reconcile_payload
    from umrs.knowledge.plane_reconciler import scan_project

    w = private.w
    _diary_in_both(private)
    told = []
    for step in ("with", "without"):
        report = scan_project(w.pool, w.project, graphs=["", w.graph])
        snapshot = _manifest(_export(w, tmp_path / step)[0])["reconciliation_snapshot"]
        snapshot.pop("captured_at")
        told.append((snapshot, _reconcile_payload(report, sample_limit=50)))
        w.run("DELETE FROM knowledge_nodes WHERE graph_id = %s", private.graph)
    assert told[0] == told[1]
    (diary,) = [a for a in told[0][1]["assets"] if a["document_id"] == w.art("diary")]
    assert (diary["state"], diary["chunk_nodes"], diary["has_embeddings"]) == ("PARTIAL", 0, False)


def _steady(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The scan without its time and digest."""
    return {k: v for k, v in snapshot.items() if k not in ("captured_at", "content_hash")}


def test_a_document_in_a_shared_graph_too_travels(private: Private, tmp_path: Path) -> None:
    w = private.w
    w.run(
        "INSERT INTO knowledge_artifact_contributions (artifact_id, graph_id, user_id, "
        "project_id) VALUES (%s, %s, 'bob', %s)",
        w.art("diary"),
        w.graph,
        w.project,
    )
    saved = {"saved_by": "alice", "session_id": "s-1", "title": "my notes", "pages": 3}
    w.run(
        "UPDATE knowledge_artifacts SET metadata = %s::jsonb WHERE artifact_id = %s",
        json.dumps(saved),
        w.art("diary"),
    )
    bundle, _result = _export(w, tmp_path)
    rows = {row["artifact_id"]: row for row in _rows(bundle, "artifacts")}
    assert rows[w.art("diary")]["metadata"] == {"pages": 3}, "who saved it is not shown"
    assert w.chunk("diary") not in {row["node_id"] for row in _rows(bundle, "nodes")}


@pytest.mark.parametrize(
    ("graph", "expected"),
    [
        ({"kind": "project", "project_id": "p"}, True),
        ({"kind": "system", "project_id": None}, True),
        ({"kind": "personal", "project_id": None, "owner_id": "alice"}, False),
        ({"kind": "project", "project_id": "q"}, False),
        ({"kind": "project", "project_id": "q", "access": '["project:p"]'}, True),
        ({"kind": "personal", "project_id": None, "access": ["user:bob"]}, False),
    ],
)
def test_which_graphs_every_member_reads(graph: dict[str, Any], expected: bool) -> None:
    from umrs.knowledge.bundle_graphs import member_reads

    assert member_reads(graph, "p") is expected


def test_a_personal_project_exports_its_owners_graph() -> None:
    from umrs.knowledge.bundle_graphs import member_reads

    graph = {"kind": "personal", "project_id": None, "owner_id": "alice"}
    assert member_reads(graph, "user:alice")
    assert not member_reads(graph, "user:bob")


def test_the_plane_scan_does_not_name_a_personal_graph(
    http: Any,  # noqa: F811
    private: Private,
) -> None:
    client = http(None)
    client.headers.pop("X-User-ID", None)
    from test_k1_contributions_pg import _SECRET

    from umrs_protocol.handshake_hmac import sign_claims

    seen = {}
    for user in ("alice", "bob"):
        client.headers.update(
            {
                "X-User-ID": user,
                "X-Verified-Project-ID": private.w.project,
                "X-Verified-HMAC": sign_claims(_SECRET, user, private.w.project, False),
            }
        )
        report = _ok(client.get("/umrs/knowledge/reconcile"))
        seen[user] = (private.name in json.dumps(report), sum(report["counts"].values()))
    assert (seen["alice"][0], seen["bob"][0]) == (True, False)
    assert seen["alice"][1] - seen["bob"][1] == 1


# ── 3. one snapshot, one directory ──────────────────────────────────────────


def test_the_tables_are_of_one_moment(
    world: Project,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A node and its edge committed after the nodes were read: the edge
    without its node made the import abort."""
    read = KnowledgeStore.list_edges

    async def late(self: Any, **options: Any) -> Any:
        node = f"late-{world.project}"
        if not world.run("SELECT 1 FROM knowledge_nodes WHERE node_id = %s", node):
            world.node(node, "late", "{}", ("established", None), world.project)
            world.edge("late", world.hub, node, ("established", None))
        return await read(self, **options)

    seen: list[set[str]] = []
    write = KnowledgeExportEngine._serialize_edge

    def serialized(self: Any, edge: Any) -> Any:
        seen.append({edge.edge_id})
        return write(self, edge)

    monkeypatch.setattr(KnowledgeStore, "list_edges", late)
    monkeypatch.setattr(KnowledgeExportEngine, "_serialize_edge", serialized)
    bundle, result = _export(world, tmp_path)
    assert f"edge-{world.project}-late" not in {e for one in seen for e in one}
    assert "late" not in (bundle / "nodes.jsonl").read_text()
    assert result.node_count == len(_rows(bundle, "nodes"))
    world.drop()
    assert _import(world, bundle).edge_count == len(_rows(bundle, "edges"))


def test_no_connection_is_held_while_objects_are_read(
    world: Project,  # noqa: F811
    tmp_path: Path,
) -> None:
    held: list[int] = []
    world.run(
        "UPDATE knowledge_artifacts SET source_ref = 'projects/p/knowledge/artifacts/' || artifact_id "
        "WHERE project_id = %s",
        world.project,
    )

    class Pool(_FetchPool):
        open = 0

        def acquire(self) -> Any:
            return _counted(self, super().acquire())

    pool = Pool()

    def read(_ref: str) -> bytes:
        held.append(pool.open)
        return b"text"

    engine = KnowledgeExportEngine(
        store=KnowledgeStore(pool), output_dir=tmp_path, secret_key=_KEY, artifact_reader=read
    )
    asyncio.run(engine.export_project(world.project))
    assert held and set(held) == {0}


class _counted:
    def __init__(self, pool: Any, inner: Any) -> None:
        self._pool, self._inner = pool, inner

    async def __aenter__(self) -> Any:
        self._pool.open += 1
        return await self._inner.__aenter__()

    async def __aexit__(self, *exc: Any) -> Any:
        self._pool.open -= 1
        return await self._inner.__aexit__(*exc)


def _job_export(w: Project, monkeypatch: pytest.MonkeyPatch, root: Path) -> Any:
    monkeypatch.setenv("UMRS_KB_EXPORT_DIR", str(root))
    monkeypatch.setenv("UMRS_SECRET_KEY", _KEY)
    from umrs.knowledge.bundle_export import verify_bundle_integrity

    return asyncio.run(
        ka.KnowledgeExportBackend()._export_with_integrity(
            _FetchPool(),
            w.project,
            "",
            KnowledgeStore,
            KnowledgeExportEngine,
            verify_bundle_integrity,
        )
    )


def test_two_exports_of_one_project_do_not_share_a_directory(
    world: Project,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = [_job_export(world, monkeypatch, tmp_path) for _ in range(2)]
    paths = [Path(r.bundle_path) for r in results]
    assert paths[0] != paths[1]
    # Inside the project's folder, which an erasure deletes as a whole.
    assert {p.parents[1] for p in paths} == {tmp_path / world.project}
    published, kept = results
    published.archive_key = "k"
    ka._drop_working_copy(published)
    ka._drop_working_copy(kept)
    assert (published.bundle_path, paths[0].parent.exists()) == ("", False)
    assert (kept.bundle_path != "", Path(kept.bundle_path).is_dir()) == (True, True)


def _old_folder(folder: Path, written: float) -> Path:
    """An export that started long ago and wrote its last file then."""
    table = folder / "p" / "nodes.jsonl"
    table.parent.mkdir(parents=True)
    table.write_text("")
    for path, at in ((table, written), (table.parent, 0), (folder, 0)):
        os.utime(path, (at, at))
    return folder


def test_only_the_newest_unpublished_export_stays(
    world: Project,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    project = tmp_path / world.project
    running = _old_folder(project / ("a" * 32), written=time.time())
    _old_folder(project / ("b" * 32), written=0)
    for _ in range(3):
        result = _job_export(world, monkeypatch, tmp_path)
        result.degraded_reason = "no store"
        ka._drop_working_copy(result)
    kept = project / "unpublished" / world.project
    assert {p.name for p in project.iterdir()} == {running.name, "unpublished"}
    assert Path(result.bundle_path) == kept
    assert (kept / "signature.sig").is_file()
    assert str(kept) in caplog.text


def test_a_failed_export_leaves_no_directory(tmp_path: Path) -> None:
    folder = tmp_path / "one"

    class Engine:
        async def export_project(self, _project: str) -> Any:
            os.makedirs(folder / "p")
            raise RuntimeError("the database went away")

    with pytest.raises(RuntimeError, match="went away"):
        asyncio.run(ka._exported(Engine(), "p", folder))
    assert not folder.exists()
