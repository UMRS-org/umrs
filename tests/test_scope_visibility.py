"""ADR-108 D-4 "Reads" (S-W3b): who sees a tagged proposal.

Writes under a work level land proposed and tagged with ``scope_path``, but
no read looked at the tag: a sibling loop's unreviewed rows appeared in every
other scope's answers, graph reads and counts. Each read below runs through
its route on a migrated database (``POSTGRES_HOST``/``UMRS_TEST_DB_URL``),
over one project that holds a row of every kind.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from test_k1_contributions_pg import (  # noqa: F401 — sync_pool: a fixture
    _Acquired,
    _client,
    _db_url,
    _LoopFreePool,
    sync_pool,
)
from umrs.knowledge.graph_registry import GraphRegistryStore, default_graph_id
from umrs.knowledge.retrieval import dense, expand, graph_lane, hydrate, lexical
from umrs.knowledge.retrieval.types import Candidate, RetrieveSpec
from umrs.scopes.visibility import NO_SCOPE, ReadScope

pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

OWN = "s-1/loop-a"
#: name -> (tier, scope_path). ``foreign`` is a system-visible row of another
#: project under the same path: the project filter admits it, the tag must not.
ROWS: dict[str, tuple[str, str | None]] = {
    "promoted": ("established", "s-1/loop-b"),
    "untagged": ("proposed", None),
    "ancestor": ("proposed", "s-1"),
    "own": ("proposed", OWN),
    "child": ("proposed", f"{OWN}/step"),
    "sibling": ("proposed", "s-1/loop-b"),
    "prefix": ("proposed", "s-1/loop"),
    "foreign": ("proposed", OWN),
    "discarded": ("proposed", OWN),  # and marked so (S-W3c): nobody sees it
}
SHARED = {"promoted", "untagged"}
#: viewer -> (its scope, what it sees)
VIEWERS: dict[str, tuple[str | None, set[str]]] = {
    "no scope": (None, SHARED),
    "loop": (OWN, SHARED | {"ancestor", "own"}),
    "session": ("s-1", SHARED | {"ancestor"}),
    "step": (f"{OWN}/step", SHARED | {"ancestor", "own", "child"}),
}
_MODEL = "e5-base-v2"
_VECTOR = [1.0] + [0.0] * 767
_REL = "prov:wasDerivedFrom"


class _FetchPool(_LoopFreePool):
    """The pool's own ``fetch`` and ``fetchrow``, as asyncpg's pool has them."""

    async def fetch(self, sql: str, *params: Any) -> Any:
        async with self.acquire() as conn:
            return await conn.fetch(sql, *params)

    async def fetchrow(self, sql: str, *params: Any) -> Any:
        async with self.acquire() as conn:
            return await conn.fetchrow(sql, *params)


class World:
    """One project: a hub node linked to one chunk of each kind of row."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.project = f"vis-{uuid.uuid4().hex[:8]}"
        self.graph = default_graph_id(self.project)
        self.hub = f"hub-{self.project}"

    def art(self, name: str) -> str:
        return f"art-{self.project}-{name}"

    def chunk(self, name: str) -> str:
        return f"node-chunk-{self.art(name)}-0"

    def named(self, text: str) -> set[str]:
        """The rows whose id or label appears anywhere in ``text``."""
        return {name for name in ROWS if f"{self.project}-{name}" in text}

    def run(self, sql: str, *params: Any) -> list[tuple]:
        conn = self.pool.getconn()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall() if cur.description else []
        finally:
            self.pool.putconn(conn)

    def seed(self) -> None:
        self.node(self.hub, "hub", '{"kind": "entity"}', ("established", None), self.project)
        for name, tag in ROWS.items():
            self.document(name, tag)
        for table in ("nodes", "edges", "artifacts"):
            self.run(
                f"UPDATE knowledge_{table} t SET discard_event = 'e' "
                "WHERE status <> 'established' AND to_jsonb(t)::text LIKE %s",
                f"%{self.project}-discarded%",
            )
        # Both ends are visible to everybody; the edge itself is a sibling's.
        self.edge("tagged", self.chunk("untagged"), self.chunk("promoted"), ROWS["sibling"])

    def document(self, name: str, tag: tuple[str, str | None]) -> None:
        project = f"{self.project}-other" if name == "foreign" else self.project
        self.run(
            "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, project_id, "
            "source_ref, tier, scope_path) VALUES (%s, %s, 'document', %s, 'k', %s, %s)",
            self.art(name),
            self.art(name),
            project,
            *tag,
        )
        for table, column in (
            ("a2l_artifact_refs", "artifact_id, a2l_id, a2l_hash"),
            ("knowledge_a2l_links", "knowledge_artifact_id, a2l_artifact_id, job_id"),
        ):
            self.run(
                f"INSERT INTO {table} ({column}) SELECT id, %s, %s FROM knowledge_artifacts "
                "WHERE artifact_id = %s",
                f"a2l-{self.project}",
                f"hash-{name}",
                self.art(name),
            )
        self.run(
            "INSERT INTO knowledge_artifact_contributions (artifact_id, graph_id, user_id, "
            "project_id) VALUES (%s, %s, 'alice', %s)",
            self.art(name),
            self.graph,
            project,
        )
        content = (
            f'{{"kind": "chunk", "chunk_index": 0, "artifact_id": "{self.art(name)}", '
            f'"document_id": "{self.art(name)}"}}'
        )
        fact = f'{{"kind": "finding", "claim_id": "{self.art(name)}"}}'
        self.node(f"fact-{self.project}-{name}", f"zeolite fact {name}", fact, tag, project)
        self.node(self.chunk(name), f"zeolite {self.project}-{name}", content, tag, project)
        self.run(
            "INSERT INTO knowledge_node_embeddings (node_id, model_name, dimension, embedding) "
            "VALUES (%s, %s, 768, %s::vector)",
            self.chunk(name),
            _MODEL,
            str(_VECTOR),
        )
        # Established and untagged: only its end can hide this edge.
        self.edge(name, self.hub, self.chunk(name), ("established", None))

    def node(self, node_id: str, label: str, content: str, tag: Any, project: str) -> None:
        self.run(
            "INSERT INTO knowledge_nodes (node_id, project_id, label, node_type, content, "
            "content_hash, visibility, search_text, status, scope_path) "
            "VALUES (%s, %s, %s, 'entity', %s::jsonb, 'h', %s, %s, %s, %s)",
            node_id,
            project,
            label,
            content,
            "project" if project == self.project else "system",
            f"zeolite IL-6 {label}",
            *tag,
        )

    def edge(self, name: str, source: str, target: str, tag: tuple[str, str | None]) -> None:
        self.run(
            "INSERT INTO knowledge_edges (edge_id, project_id, source_id, target_id, "
            "relation_type, status, scope_path) VALUES (%s, %s, %s, %s, %s, %s, %s)",
            f"edge-{self.project}-{name}",
            self.project,
            source,
            target,
            _REL,
            *tag,
        )

    def drop(self) -> None:
        for table in ("knowledge_nodes", "knowledge_artifacts", "knowledge_graphs"):
            self.run(f"DELETE FROM {table} WHERE project_id LIKE %s", f"{self.project}%")


@pytest.fixture(scope="module")
def world(sync_pool: Any) -> Iterator[World]:  # noqa: F811
    w = World(sync_pool)
    GraphRegistryStore(sync_pool).ensure_default_graph(w.project)
    lexical.clear_caches()  # another test's schema probe may be a fake's
    w.seed()
    yield w
    w.drop()


# ── through the routes ──────────────────────────────────────────────────────


@pytest.fixture()
def http(world: World, sync_pool: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    """``http(scope)`` → a client of alice's, under a token for ``scope``."""
    from umrs.api import (
        a2l,
        knowledge,
        knowledge_agent_find,
        knowledge_agent_reads,
        knowledge_graphs,
        knowledge_lineage,
        knowledge_query,
        rag,
        rag_retrieve,
        rag_spine,
        scope_tokens,
    )

    async def pool(_request: Any) -> Any:
        return _LoopFreePool()

    def encoder() -> Any:
        return lambda texts: (_MODEL, [_VECTOR for _ in texts], "")

    monkeypatch.setattr(knowledge_query, "get_optional_catalog_meta_store", object)
    monkeypatch.setattr(knowledge_query, "_query_encoder_url", lambda: "http://encoder")
    monkeypatch.setattr(knowledge_query, "_encode_query", lambda _q: (_MODEL, _VECTOR, ""))
    monkeypatch.setattr(rag_retrieve, "batch_encoder", encoder)
    monkeypatch.setattr(rag_retrieve, "site_reranker", lambda: None)
    monkeypatch.setattr(rag_spine, "_artifact_fetcher", lambda: None)
    monkeypatch.setattr(
        "umrs.knowledge.store.get_store", lambda: SimpleNamespace(_pool=_FetchPool())
    )
    client = _client("alice", world.project, sync_pool, monkeypatch)
    for module in (knowledge, knowledge_agent_find, knowledge_agent_reads, knowledge_graphs):
        if hasattr(module, "knowledge_asyncpg_pool"):
            monkeypatch.setattr(module, "knowledge_asyncpg_pool", pool)
    for module in (
        a2l,
        knowledge_agent_find,
        knowledge_agent_reads,
        knowledge_query,
        knowledge_graphs,
        knowledge_lineage,
        knowledge,
        rag,
        scope_tokens,
    ):
        client.app.include_router(module.router)

    def under(path: str | None) -> Any:
        client.headers.pop("x-r4-scope", None)
        if path is not None:
            body = {"path": path, "grants": ["ingest"]}
            client.headers["x-r4-scope"] = _ok(client.post("/umrs/scopes", json=body))["token"]
        return client

    return under


def _ok(response: Any) -> Any:
    assert response.status_code == 200, response.text
    return response.json()


def _get(client: Any, path: str, **params: Any) -> str:
    response = client.get(f"/umrs/{path}", params=params)
    assert response.status_code == 200, response.text
    return response.text


def _paths(client: Any, w: World) -> str:
    """The rows a path from the hub reaches."""
    url = f"/umrs/knowledge/graphs/{w.graph}/path"
    texts = {n: client.get(url, params={"a": w.hub, "b": w.chunk(n)}).text for n in ROWS}
    return " ".join(f"{w.project}-{n}" for n, text in texts.items() if '"found":true' in text)


def _passages(client: Any, w: World) -> str:
    urls = {n: f"/umrs/rag/passages/{w.chunk(n)}" for n in ROWS}
    return " ".join(f"{w.project}-{n}" for n, url in urls.items() if client.get(url).is_success)


def _k3(scope: str) -> Callable[[Any, World], str]:
    def read(client: Any, w: World) -> str:
        return _get(client, "knowledge/query", q="zeolite", scope=scope, project_id=w.project)

    return read


def _graph(tail: str, **params: Any) -> Callable[[Any, World], str]:
    def read(client: Any, w: World) -> str:
        path = f"knowledge/graphs/{w.graph}/{tail.format(hub=w.hub)}"
        return _get(client, path, **{k: v.format(hub=w.hub) for k, v in params.items()})

    return read


def _descendants(client: Any, w: World) -> str:
    """The artifacts that share the promoted one's A2L record, and itself."""
    url = f"/umrs/knowledge/lineage/{w.art('promoted')}"
    found = _ok(client.get(url, params={"project_id": w.project, "depth": 10}))["descendants"]
    ids = [row["artifact_id"] for row in found]
    rows = w.run("SELECT artifact_id FROM knowledge_artifacts WHERE id::text = ANY(%s)", ids)
    return " ".join([w.art("promoted"), *(row[0] for row in rows)])


ANSWERS: dict[str, Callable[[Any, World], str]] = {
    "retrieve": lambda c, _w: _get(c, "rag/retrieve", q="zeolite IL-6", trace=1, k_max=12),
    "passages": _passages,
    "query graph": _k3("knowledge_graph"),
    "query embeddings": _k3("embeddings"),
    "query rag": _k3("rag"),
    "find": lambda c, w: c.post(f"/umrs/knowledge/graphs/{w.graph}/find", json={}).text,
    "node edges": _graph("nodes/{hub}"),
    "path": _paths,
    "neighbors": _graph("neighbors", node_id="{hub}"),
    "lineage": _graph("nodes/{hub}/lineage"),
    "content": _graph("content"),
    "claims": _graph("claims"),
    "a2l": lambda c, w: _get(c, "a2l/artifacts", project_id=w.project),
    "artifact lineage": _descendants,
    "graph-pg": lambda c, w: _get(c, "knowledge/graph-pg", project_id=w.project),
    "graph": lambda c, w: _get(c, "knowledge/graph", project_id=w.project),
}


@pytest.mark.parametrize("viewer", VIEWERS)
@pytest.mark.parametrize("read", ANSWERS)
def test_an_answer_holds_only_what_the_callers_scope_sees(
    http: Any, world: World, read: str, viewer: str
) -> None:
    path, visible = VIEWERS[viewer]
    assert world.named(ANSWERS[read](http(path), world)) == visible


COUNTS: dict[str, Callable[[Any, World], int]] = {
    "retrieve in scope": lambda c, _w: _ok(c.get("/umrs/rag/retrieve", params={"q": "zeolite"}))[
        "lanes"
    ]["dense"]["in_scope"],
    "retrieve legacy": lambda c, _w: _ok(
        c.get("/umrs/rag/retrieve", params={"q": "zeolite", "threshold": 0.0, "k_max": 12})
    )["searched"],
    "content edges": lambda c, w: len(
        _ok(c.get(f"/umrs/knowledge/graphs/{w.graph}/content"))["edges"]
    ),
    "schema edges": lambda c, w: sum(_schema(c, w)["relation_counts"].values()),
    # The hub, then a chunk and a fact of each row.
    "schema nodes": lambda c, w: (sum(_schema(c, w)["class_counts"].values()) - 1) // 2,
    "artifacts": lambda c, _w: _ok(c.get("/umrs/knowledge/readiness"))["artifact_count"],
}


def _schema(client: Any, w: World) -> dict[str, Any]:
    return _ok(client.get(f"/umrs/knowledge/graphs/{w.graph}/schema"))["schema"]


@pytest.mark.parametrize("viewer", VIEWERS)
@pytest.mark.parametrize("read", COUNTS)
def test_a_total_counts_only_what_the_callers_scope_sees(
    http: Any, world: World, read: str, viewer: str
) -> None:
    path, visible = VIEWERS[viewer]
    assert COUNTS[read](http(path), world) == len(visible)


# ── review surfaces ─────────────────────────────────────────────────────────

REVIEWS: dict[str, Callable[[Any, World], str]] = {
    "inbox": _graph("proposed"),
    "artifacts": lambda c, _w: _get(c, "k2/artifacts"),
    "documents": lambda c, _w: _get(c, "rag/documents"),
}


@pytest.mark.parametrize("read", REVIEWS)
def test_a_person_finds_every_proposal_on_a_review_surface(
    http: Any, world: World, read: str
) -> None:
    """ADR-108 D-4: a person must still find and review a loop's proposals."""
    text = REVIEWS[read](http(None), world)
    # The inbox names the promoted row as the end of a sibling's proposed edge.
    assert world.named(text) == set(ROWS) - {"foreign", "discarded"}
    assert '"scope_path":"s-1/loop-b"' in text  # labelled with where it comes from


@pytest.mark.parametrize("read", REVIEWS)
def test_a_scoped_reader_of_a_review_surface_keeps_its_scope(
    http: Any, world: World, read: str
) -> None:
    seen = world.named(REVIEWS[read](http(OWN), world))
    assert seen == VIEWERS["loop"][1] - ({"promoted"} if read == "inbox" else set())


def _inbox_ids(client: Any, w: World) -> tuple[set[str], set[str]]:
    """(every node the inbox names, ends of its edges included; its chunks)."""
    inbox = _ok(client.get(f"/umrs/knowledge/graphs/{w.graph}/proposed"))
    ids = {row["id"] for row in inbox["nodes"]}
    ends = {row[end] for row in inbox["edges"] for end in ("source_id", "target_id")}
    return ids | ends, {i for i in ids if i.startswith("node-chunk-")}


def test_a_person_opens_every_row_the_inbox_lists_before_establishing_it(
    http: Any, world: World
) -> None:
    client = http(None)
    nodes, chunks = _inbox_ids(client, world)
    assert world.chunk("sibling") in chunks
    base = f"/umrs/knowledge/graphs/{world.graph}/nodes"
    for node in nodes:
        assert client.get(f"{base}/{node}", params={"review": 1}).status_code == 200, node
    for chunk in chunks:
        response = client.get(f"/umrs/rag/passages/{chunk}", params={"review": 1})
        assert response.status_code == 200, chunk
    url = world.chunk("sibling")
    node = _ok(client.get(f"{base}/{url}", params={"review": 1}))["node"]
    passage = _ok(client.get(f"/umrs/rag/passages/{url}", params={"review": 1}))
    for shown in (node, passage):
        assert (shown["tier"], shown["scope_path"]) == ROWS["sibling"]


def test_a_reviewer_reads_the_whole_statement_of_a_finding(http: Any, world: World) -> None:
    said = "zeolite " + "holds water " * 60
    finding = f"finding-{world.project}"
    tag = ("proposed", "s-1/loop-b")
    world.node(finding, "zeolite", json.dumps({"statement": said}), tag, world.project)
    client, url = http(None), f"/umrs/knowledge/graphs/{world.graph}/nodes/{finding}"
    assert _ok(client.get(url, params={"review": 1}))["statement"] == said.strip()
    assert client.get(url).status_code == 404  # outside a review it stays hidden


def _review_statuses(client: Any, w: World, **headers: str) -> set[int]:
    node = w.chunk("sibling")
    return {
        client.get(url, params={"review": 1}, headers=headers).status_code
        for url in (
            f"/umrs/knowledge/graphs/{w.graph}/nodes/{node}",
            f"/umrs/rag/passages/{node}",
        )
    }


def test_only_a_person_who_may_establish_opens_a_proposal(
    http: Any, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from umrs.api import knowledge_graphs

    assert _review_statuses(http(None), world) == {200}
    assert _review_statuses(http(None), world, **{"x-r4-actor": "agent"}) == {403}
    assert _review_statuses(http(OWN), world) == {404}, "a scope is never left by a review"
    monkeypatch.setattr(knowledge_graphs, "_graph_admits_write", lambda *_a: False)
    assert _review_statuses(http(None), world) == {404}


def test_the_corpus_stats_count_what_the_listing_lists(http: Any, world: World) -> None:
    for scope, listed in ((None, 7), (OWN, 4)):
        stats = _ok(http(scope).get("/umrs/rag/stats"))
        assert (stats["documents"], stats["chunks"]) == (listed, listed)


# ── edges, tokens, promotion ────────────────────────────────────────────────


def test_a_siblings_edge_between_visible_ends_is_hidden(http: Any, world: World) -> None:
    edge, end = f"edge-{world.project}-tagged", world.chunk("untagged")
    for read in (
        ANSWERS["graph-pg"],
        _graph("neighbors", node_id=end),
        _graph(f"nodes/{end}"),
    ):
        assert edge not in read(http(OWN), world)
        assert edge in read(http("s-1/loop-b"), world)


def test_a_hidden_node_is_not_found_by_its_id(http: Any, world: World) -> None:
    url = f"/umrs/knowledge/graphs/{world.graph}/nodes/{world.chunk('own')}"
    assert http(OWN).get(url).status_code == 200
    assert http(None).get(url).status_code == http("s-1").get(url).status_code == 404


@pytest.mark.parametrize("path", ["rag/retrieve?q=zeolite", "knowledge/readiness", "k2/artifacts"])
def test_a_revoked_token_reads_nothing(http: Any, path: str) -> None:
    """Refused, never answered as a caller without a scope."""
    scope = f"gone-{uuid.uuid4().hex[:8]}"
    client = http(scope)
    _ok(client.post("/umrs/scopes/revoke", json={"path": scope}))
    assert client.get(f"/umrs/{path}").status_code == 401


def test_promotion_makes_a_row_visible_to_everybody(
    sync_pool: Any,  # noqa: F811
    world: World,
    http: Any,
) -> None:
    node = f"late-{world.project}"
    world.node(node, "zeolite late", "{}", ("proposed", "s-1/loop-b"), world.project)
    url = f"/umrs/knowledge/graphs/{world.graph}/nodes/{node}"
    readers = (None, OWN, "s-1")
    assert [http(scope).get(url).status_code for scope in readers] == [404] * 3
    _ok(http(None).post(f"{url}/establish", json={"rationale": "read and checked"}))
    assert [http(scope).get(url).status_code for scope in readers] == [200] * 3
    world.run("DELETE FROM knowledge_nodes WHERE node_id = %s", node)


# ── the retrieval lanes, one by one ─────────────────────────────────────────


def _spec(w: World, path: str | None) -> RetrieveSpec:
    reads = NO_SCOPE if path is None else ReadScope(w.project, path)
    return RetrieveSpec(queries=("zeolite IL-6",), project_id=w.project, lexical="on", reads=reads)


def _lanes(w: World, spec: RetrieveSpec) -> dict[str, set[str]]:
    lanes = {
        "dense": dense.dense_lane(w.pool, [_VECTOR], _MODEL, spec, limit=50),
        "lex": lexical.lexical_lane(w.pool, "zeolite", spec),
        "ident": lexical.ident_lane(w.pool, "IL-6", spec),
    }
    return {
        name: w.named(" ".join(c.node_id for c in lane.candidates)) for name, lane in lanes.items()
    }


@pytest.mark.parametrize("viewer", VIEWERS)
def test_every_lane_ranks_only_what_the_scope_sees(world: World, viewer: str) -> None:
    path, visible = VIEWERS[viewer]
    assert _lanes(world, _spec(world, path)) == dict.fromkeys(("dense", "lex", "ident"), visible)


@pytest.mark.parametrize("viewer", VIEWERS)
def test_hydration_and_the_neighbour_merge_read_no_hidden_row(world: World, viewer: str) -> None:
    """Ids reach both lanes from string arithmetic, not only from a ranked read."""
    path, visible = VIEWERS[viewer]
    reads = _spec(world, path).reads
    ids = [world.chunk(name) for name in ROWS]
    candidates = [Candidate(node_id=node_id) for node_id in ids]
    hydrate.hydrate(world.pool, candidates, None, reads=reads)
    assert world.named(" ".join(c.artifact_id for c in candidates if c.artifact_id)) == visible
    assert world.named(" ".join(expand._scopes(world.pool, ids, reads))) == visible


def test_the_graph_lane_links_no_hidden_entity_or_mention(world: World) -> None:
    ent = f"node-sem-{world.project}-ent"
    content = f'{{"artifact_id": "{world.art("untagged")}", "semantic_type": "concept"}}'
    world.node(ent, "zeolite", content, ("established", None), world.project)
    world.run(
        "INSERT INTO knowledge_edges (edge_id, project_id, source_id, target_id, relation_type, "
        "content) SELECT 'mention-' || node_id, project_id, node_id, %s, 'mentions', content "
        "FROM knowledge_nodes WHERE node_id = ANY(%s)",
        ent,
        [world.chunk("sibling"), world.chunk("own")],
    )
    linked: dict[str | None, set[str]] = {}
    conn = world.pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            for path in (None, OWN):
                found = graph_lane._linked(cur, _spec(world, path))
                linked[path] = world.named(" ".join(a for e in found for a in e.artifacts))
    finally:
        world.pool.putconn(conn)
        world.run("DELETE FROM knowledge_nodes WHERE node_id = %s", ent)
    assert linked == {None: {"untagged"}, OWN: {"untagged", "own"}}


def test_the_corpus_caches_are_keyed_by_the_scope(world: World) -> None:
    from umrs.knowledge.retrieval import calibrate

    specs = [_spec(world, path) for path in (None, OWN, "s-1/loop-b")]
    assert len({lexical._scope_key(spec) for spec in specs}) == 3
    assert len({calibrate.scope_key(spec, _MODEL, 7) for spec in specs}) == 3
