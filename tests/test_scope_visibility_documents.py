"""ADR-108 D-4 "Reads" (S-W3b): a document more than one caller holds.

The read filter hides a tagged proposal, so the writers decide who loses a
document. Each test ingests through the real writers and asks the routes:
an established document is there for everybody, a second uploader finds the
document they uploaded, and no work level takes a row out of other callers'
answers. Needs a migrated database.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_scope_visibility import (  # noqa: F401 — http, sync_pool: fixtures
    _MODEL,
    _VECTOR,
    OWN,
    World,
    _db_url,
    _FetchPool,
    _get,
    _ok,
    http,
    sync_pool,
)
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge.client_provenance import attach_scope_path
from umrs.knowledge.graph_registry import GraphRegistryStore
from umrs.knowledge.retrieval import lexical
from umrs.knowledge.store import KnowledgeEdge, KnowledgeNode, KnowledgeStore

pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

SIBLING = "s-1/loop-b"
READERS = (None, OWN, "s-1")


class Documents(World):
    """One project, and the ingest chain's three writers over it."""

    def job(self, path: str | None, **spec: Any) -> Any:
        spec |= {"scope_path": path} if path else {}
        return SimpleNamespace(job_id="j", user_id="alice", project_id=self.project, spec=spec)

    def ingest(
        self, path: str | None, fresh: str, graph: str = "", bytes_: str = "bytes", **meta: Any
    ) -> str:
        """One caller uploads the same bytes; the artifact id that holds them."""
        art = f"{fresh}-{self.project}"
        descs = [{"artifact_id": art, "content_hash": bytes_, "metadata": meta}]
        attach_scope_path(descs, path)
        contributor = ka._ingest_contributor(self.job(path, graph_id=graph), self.project)
        stored = ka._store_artifacts_in_db_sync(self.project, descs, contributor=contributor)
        assert stored.failed == []
        return str(descs[0]["artifact_id"])

    def understand(self, path: str | None, art: str, *facts: str, actor: str = "agent") -> Any:
        content = {"artifact_id": art}
        nodes = [KnowledgeNode(f"node-file-{art}", self.project, art, "file", content=content)]
        edges = []
        for fact in facts:
            node = f"node-sem-{fact}-{art}"
            nodes.append(KnowledgeNode(node, self.project, fact, "concept", content=content))
            edges.append(
                KnowledgeEdge(f"edge-{node}", self.project, nodes[0].node_id, node, "mentions")
            )
        nodes, edges = ka._tiered_rows(nodes, edges, self.job(path), actor)
        result = ka.KnowledgeUnderstandResult()
        scope = ka._job_scope(self.job(path), self.project)
        store = KnowledgeStore(_FetchPool())
        assert asyncio.run(ka._write_rows(store, nodes, edges, art, result, scope)), result
        return result

    def embed(self, path: str | None, art: str, *texts: str, **spec: Any) -> None:
        chunks = [{"text": t, "start": 0, "end": len(t)} for t in texts]
        embedded = {"chunks": chunks, "vectors": [_VECTOR] * len(chunks)}
        store, result = KnowledgeStore(_FetchPool()), ka.KnowledgeEmbedResult()
        write = ka._write_embedded_chunks(
            store, art, self.project, "", embedded, result, self.job(path, **spec)
        )
        asyncio.run(write)

    def share(self, path: str | None, art: str, graph: str = "") -> None:
        """The end of an understand pass that found the document written."""
        result, store = ka.KnowledgeUnderstandResult(), KnowledgeStore(_FetchPool())
        asyncio.run(ka._share_understood(store, self.job(path, graph_id=graph), art, result))
        assert result.failed_items == []

    def whole(self, path: str | None, art: str) -> None:
        self.understand(path, art, "zeolite")
        self.embed(path, art, "zeolite IL-6", origin_actor="agent")

    def tags(self, table: str, key: str) -> dict[str, tuple[str, str | None]]:
        tier = "tier" if table == "knowledge_artifacts" else "status"
        rows = self.run(
            f"SELECT {key}, {tier}, scope_path FROM {table} WHERE project_id = %s", self.project
        )
        return {row[0]: (row[1], row[2]) for row in rows}

    def every_tag(self) -> set[tuple[str, str | None]]:
        return {
            tag
            for table, key in (
                ("knowledge_artifacts", "artifact_id"),
                ("knowledge_nodes", "node_id"),
                ("knowledge_edges", "edge_id"),
            )
            for tag in self.tags(table, key).values()
        }


@pytest.fixture()
def world(sync_pool: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Documents]:  # noqa: F811
    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", _db_url)
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", f"/srv/models/{_MODEL}")
    w = Documents(sync_pool)
    GraphRegistryStore(sync_pool).ensure_default_graph(w.project)
    lexical.clear_caches()
    yield w
    w.drop()


def _found(client: Any, art: str) -> tuple[bool, int]:
    """(its passage is retrieved, the project's artifact count)."""
    text = _get(client, "rag/retrieve", q="zeolite IL-6", k_max=12)
    return art in text, _ok(client.get("/umrs/knowledge/readiness"))["artifact_count"]


# ── promotion reaches the artifact ──────────────────────────────────────────


@pytest.mark.parametrize("node", ["node-file-{}", "node-chunk-{}-0"])
def test_an_established_document_is_there_for_everybody(
    http: Any,  # noqa: F811
    world: Documents,
    node: str,
) -> None:
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    world.run(
        "INSERT INTO a2l_artifact_refs (artifact_id, a2l_id, a2l_hash) "
        "SELECT id, 'a2l', 'h' FROM knowledge_artifacts WHERE artifact_id = %s",
        art,
    )
    nodes = f"/umrs/knowledge/graphs/{world.graph}/nodes"
    _ok(http(None).post(f"{nodes}/node-sem-zeolite-{art}/establish", json={}))
    assert _found(http(None), art) == (False, 0), "an entity does not vouch for the document"
    _ok(http(None).post(f"{nodes}/{node.format(art)}/establish", json={}))
    for scope in READERS:
        client = http(scope)
        assert _found(client, art)[1] == 1
        assert art in _get(client, "a2l/artifacts", project_id=world.project)
        lineage = client.get(f"/umrs/knowledge/lineage/{art}", params={"project_id": world.project})
        assert lineage.status_code == 200
    hosted, _total = asyncio.run(KnowledgeStore(_FetchPool()).list_artifacts(world.project))
    assert [row.artifact_id for row in hosted] == [art]


def _ocr(scan: str) -> dict[str, Any]:
    """The metadata of the text OCR read from ``scan``."""
    return {"ocr": {"artifact_id": scan, "pages": [1], "page_starts": [0]}}


def _scan_and_text(world: Documents) -> tuple[str, str]:
    """A loop's scanned PDF, which has no rows of its own, and its OCR text."""
    scan = world.ingest(SIBLING, "scan", bytes_="pdf")
    text = world.ingest(SIBLING, "text", **_ocr(scan))
    world.whole(SIBLING, text)
    return scan, text


@pytest.mark.parametrize("node", ["node-file-{}", "node-chunk-{}-0"])
def test_an_established_ocr_text_takes_its_scan_with_it(
    http: Any,  # noqa: F811
    world: Documents,
    node: str,
) -> None:
    _scan, text = _scan_and_text(world)
    assert _found(http(None), text) == (False, 0)
    _establish(node.format(text))
    assert _found(http(None), text)[1] == 2


def test_an_ocr_text_never_promotes_another_projects_scan(world: Documents) -> None:
    other = f"{world.project}-other"
    world.run(
        "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
        "source_ref, tier, scope_path) VALUES (%s, 'h', 'document', %s, 'k', 'proposed', 's-1')",
        f"art-{other}",
        other,
    )
    text = world.ingest(SIBLING, "text", **_ocr(f"art-{other}"))
    world.understand(SIBLING, text)
    _establish(f"node-file-{text}")
    tiers = world.run("SELECT tier FROM knowledge_artifacts WHERE project_id = %s", other)
    assert tiers == [("proposed",)]


def test_a_node_never_promotes_another_projects_artifact(world: Documents) -> None:
    """``content.artifact_id`` is node data: an imported node may name any."""
    other = f"{world.project}-other"
    world.run(
        "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
        "source_ref, tier, scope_path) VALUES (%s, 'h', 'document', %s, 'k', 'proposed', 's-1')",
        f"art-{other}",
        other,
    )
    world.node(
        "claims", "x", f'{{"kind": "chunk", "artifact_id": "art-{other}"}}', ("proposed", None),
        world.project,
    )  # fmt: skip
    asyncio.run(KnowledgeStore(_FetchPool()).establish_node("claims", established_by="a"))
    tiers = world.run("SELECT tier FROM knowledge_artifacts WHERE project_id = %s", other)
    assert tiers == [("proposed",)]


def test_0177_promotes_the_documents_established_before(world: Documents) -> None:
    from umrs import migrations

    done, waiting = world.art("done"), world.art("waiting")
    for art, status in ((done, "established"), (waiting, "proposed")):
        world.run(
            "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
            "source_ref, tier, scope_path) VALUES (%s, %s, 'document', %s, 'k', 'proposed', 's-1')",
            art,
            art,
            world.project,
        )
        content = f'{{"kind": "chunk", "artifact_id": "{art}"}}'
        world.node(f"n-{art}", art, content, (status, "s-1"), world.project)
    scan, text = _scan_and_text(world)
    world.run(
        "UPDATE knowledge_nodes SET status = 'established' WHERE node_id = %s", f"node-file-{text}"
    )
    sql = Path(migrations.__file__).parent / "0177_promote_established_documents.sql"
    for _ in range(2):  # idempotent
        world.run(sql.read_text(encoding="utf-8"))
    assert world.tags("knowledge_artifacts", "artifact_id") == {
        done: ("established", "s-1"),
        waiting: ("proposed", "s-1"),
        scan: ("established", SIBLING),
        text: ("established", SIBLING),
    }


# ── a second caller of the same bytes ───────────────────────────────────────


@pytest.mark.parametrize(
    ("second", "tag", "readers"),
    [
        (None, None, {None, OWN, "s-1", "s-2"}),
        (OWN, "s-1", {OWN, "s-1"}),
        ("s-2", None, {None, OWN, "s-1", "s-2"}),
        (f"{SIBLING}/step", SIBLING, set()),
    ],
)
def test_a_second_uploader_finds_the_document(
    http: Any,  # noqa: F811
    world: Documents,
    second: str | None,
    tag: str | None,
    readers: set[str | None],
) -> None:
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    assert _found(http(None), art) == (False, 0)
    assert world.ingest(second, "again") == art
    assert world.every_tag() == {("proposed", tag)}, "widened, never promoted"
    seen = {scope for scope in (*READERS, "s-2") if _found(http(scope), art) == (True, 1)}
    assert seen == readers


def test_a_pass_still_running_when_the_bytes_are_shared_hides_nothing(world: Documents) -> None:
    """The person uploads between the loop's ingest and its later writes."""
    art = world.ingest(SIBLING, "loop")
    world.ingest(None, "person")
    world.whole(SIBLING, art)
    assert world.every_tag() == {("proposed", None)}


def test_sharing_waits_for_a_write_in_progress(world: Documents) -> None:
    from umrs.knowledge.scope_tagging import document_scope, widen_document

    art = world.ingest(SIBLING, "loop")

    async def go() -> tuple[bool, str | None]:
        async with _FetchPool().acquire() as writer, _FetchPool().acquire() as person:
            async with writer.transaction():
                tag = await document_scope(writer, world.project, art, SIBLING)
                sharing = asyncio.create_task(
                    widen_document(person, world.project, art, [""], None)
                )
                await asyncio.sleep(0.3)
                waited = not sharing.done()
            assert await sharing == 1
            return waited, tag

    assert asyncio.run(go()) == (True, SIBLING)


def test_a_private_upload_does_not_open_the_loops_rows_in_another_graph(world: Documents) -> None:
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    world.ingest(None, "person", graph="g-private")
    assert set(world.tags("knowledge_artifacts", "artifact_id").values()) == {("proposed", None)}
    assert set(world.tags("knowledge_nodes", "node_id").values()) == {("proposed", SIBLING)}


def _first_upload(world: Documents, kind: str) -> tuple[str, str]:
    """A person's document whose later jobs still wait, and its actor."""
    meta = _ocr("scan") if kind == "ocr text" else {}
    art = world.ingest(None, "person", **meta)
    return art, "user" if kind == "upload" else "agent"


@pytest.mark.parametrize("kind", ["upload", "ocr text", "agent's document"])
@pytest.mark.parametrize("understood", [True, False])
def test_a_loop_that_writes_first_does_not_hide_a_persons_upload(
    http: Any,  # noqa: F811
    world: Documents,
    kind: str,
    understood: bool,
) -> None:
    """The loop's jobs overtake the person's: before their embed job, or
    before both."""
    art, actor = _first_upload(world, kind)
    if understood:
        world.understand(None, art, "zeolite", actor=actor)
    assert world.ingest(SIBLING, "loop") == art
    if not understood:
        world.understand(SIBLING, art, "zeolite")
    world.embed(SIBLING, art, "zeolite IL-6", origin_actor="agent")
    if not understood:
        world.share(None, art)
    assert _found(http(None), art) == (True, 1), "the person's embed job may never run"
    assert {tag for _tier, tag in world.every_tag()} == {None}


def test_a_pass_over_a_document_its_caller_cannot_see_opens_nothing(world: Documents) -> None:
    """A job may name any artifact of the project; an ingest had the bytes."""
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    for path in (None, OWN):
        world.share(path, art)
    assert world.every_tag() == {("proposed", SIBLING)}


def test_a_pass_opens_only_the_graph_it_ran_in(world: Documents) -> None:
    art = world.ingest(None, "person", graph="g-private")
    world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    world.share(None, art, graph="g-private")
    assert set(world.tags("knowledge_nodes", "node_id").values()) == {("proposed", SIBLING)}


# ── a work level never takes a shared row away ──────────────────────────────


def test_a_loop_that_ingests_a_shared_proposal_hides_nothing(
    http: Any,  # noqa: F811
    world: Documents,
) -> None:
    """A member's plain agent session wrote it: proposed, no tag."""
    art = world.ingest(None, "session")
    world.whole(None, art)
    assert _found(http(None), art) == (True, 1)
    assert world.ingest(SIBLING, "loop") == art
    world.understand(SIBLING, art, "zeolite", "new")
    world.embed(SIBLING, art, "zeolite IL-6", "one more chunk")
    assert _found(http(None), art) == (True, 1)
    tagged = {
        node
        for table, key in (("knowledge_nodes", "node_id"), ("knowledge_edges", "edge_id"))
        for node, (_tier, tag) in world.tags(table, key).items()
        if tag
    }
    # Its own finding is still its own; the document's chunks stay together.
    assert tagged == {f"node-sem-new-{art}", f"edge-node-sem-new-{art}"}


def test_a_reembed_keeps_new_chunks_in_the_documents_scope(world: Documents) -> None:
    """A reindex has no scope; its extra chunks showed the loop's text to all."""
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    world.embed(None, art, "zeolite IL-6", "one more chunk", reason="knowledge_reindex")
    assert world.every_tag() == {("proposed", SIBLING)}
    assert f"node-chunk-{art}-1" in world.tags("knowledge_nodes", "node_id")


# ── rows a person established in a work level's document (ADR-118 D-7) ───────


def _establish(node: str) -> None:
    store = KnowledgeStore(_FetchPool())
    assert asyncio.run(store.establish_node(node, established_by="alice"))


@pytest.mark.parametrize(("path", "tag"), [(OWN, "s-1"), (None, None)])
def test_a_second_agent_keeps_an_established_row_and_tags_only_what_it_adds(
    world: Documents, path: str | None, tag: str | None
) -> None:
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    reviewed = f"node-sem-zeolite-{art}"
    _establish(reviewed)
    assert world.ingest(path, "again") == art
    result = world.understand(path, art, "zeolite", "new")
    assert (result.established_kept, result.nodes_created, result.edges_created) == (1, 2, 2)
    nodes = world.tags("knowledge_nodes", "node_id")
    assert nodes.pop(reviewed) == ("established", SIBLING)
    assert f"node-sem-new-{art}" in nodes
    assert set(nodes.values()) == {("proposed", tag)}


def test_a_reindex_of_a_partly_reviewed_document_opens_no_new_chunk(world: Documents) -> None:
    """Its file node and first chunk are established, the rest is the loop's."""
    art = world.ingest(SIBLING, "loop")
    world.understand(SIBLING, art)
    world.embed(SIBLING, art, "one", "two", origin_actor="agent")
    for node in (f"node-file-{art}", f"node-chunk-{art}-0"):
        _establish(node)
    world.embed(None, art, "one", "two", "three", reason="knowledge_reindex")
    nodes = world.tags("knowledge_nodes", "node_id")
    assert [nodes[f"node-chunk-{art}-{i}"] for i in range(3)] == [
        ("established", SIBLING),
        ("proposed", SIBLING),
        ("proposed", SIBLING),
    ]


@pytest.mark.parametrize("act", ["establish", "share"])
def test_a_person_acts_on_a_document_while_an_embed_job_writes_it(
    world: Documents, monkeypatch: pytest.MonkeyPatch, act: str
) -> None:
    """Both sides lock the artifact, then its nodes: the person waits, no
    deadlock, and nothing the job adds is missed."""
    art = world.ingest(SIBLING, "loop")
    world.whole(SIBLING, art)
    acts = {
        "establish": lambda: _establish(f"node-chunk-{art}-0"),
        "share": lambda: world.ingest(None, "person"),
    }
    write, person = ka._write_chunk, []

    async def with_a_person(*args: Any) -> Any:
        if not person:
            person.append(asyncio.create_task(asyncio.to_thread(acts[act])))
            await asyncio.sleep(0.5)
            assert not person[0].done()
        return await write(*args)

    async def both() -> None:
        chunks = [{"text": t, "start": 0, "end": len(t)} for t in ("new one", "new two")]
        embedded = {"chunks": chunks, "vectors": [_VECTOR] * 2}
        job = world.job(SIBLING, origin_actor="agent")
        store, result = KnowledgeStore(_FetchPool()), ka.KnowledgeEmbedResult()
        await ka._write_embedded_chunks(store, art, world.project, "", embedded, result, job)
        await person[0]

    monkeypatch.setattr(ka, "_write_chunk", with_a_person)
    asyncio.run(both())
    if act == "share":
        assert world.every_tag() == {("proposed", None)}
        return
    assert world.tags("knowledge_artifacts", "artifact_id")[art] == ("established", SIBLING)
    chunks = world.tags("knowledge_nodes", "node_id")
    assert chunks[f"node-chunk-{art}-0"] == ("established", SIBLING)
    assert chunks[f"node-chunk-{art}-1"] == ("proposed", SIBLING)


# ── the label of a hidden node ──────────────────────────────────────────────


def test_a_same_as_edge_gives_a_label_away_only_when_both_ends_are_reviewed(
    http: Any,  # noqa: F811
    world: Documents,
) -> None:
    seen, hidden, edge = (f"{name}-{world.project}" for name in ("seen", "hidden", "pair"))
    world.node(seen, "Zeolite A", '{"aliases": []}', ("established", None), world.project)
    world.node(hidden, "Secret LTA", "{}", ("proposed", SIBLING), world.project)
    world.run(
        "INSERT INTO knowledge_edges (edge_id, project_id, source_id, target_id, relation_type, "
        "content, status, scope_path) VALUES (%s, %s, %s, %s, 'same_as', '{}', 'proposed', %s)",
        edge,
        world.project,
        seen,
        hidden,
        SIBLING,
    )
    graph = f"/umrs/knowledge/graphs/{world.graph}"
    _ok(http(None).post(f"{graph}/edges/{edge}/establish", json={}))
    for scope in (None, OWN):
        assert "Secret LTA" not in _get(
            http(scope), "knowledge/graph-pg", project_id=world.project
        )
    aliases = "SELECT content->'aliases_reviewed' FROM knowledge_nodes WHERE node_id = %s"
    assert world.run(aliases, seen) == [(None,)]
    assert world.run(aliases, hidden) == [(["Zeolite A"],)]
    _ok(http(None).post(f"{graph}/nodes/{hidden}/establish", json={}))
    assert world.run(aliases, seen) == [(["Secret LTA"],)]
