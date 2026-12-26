"""K1.2 (knowledge-sharing plan, 2026-10-24): artifact contributions (0129).

On the CI-shape Postgres (migrated ``umrs_test``); skipped without one.
Before K1.2 there was no contribution table, ``/k2/artifacts`` listed every
project artifact to every member (another member's personal-graph files
included) and ignored its ``kind``/``status`` filters, and a second uploader
of the same bytes left no trace (per-project deduplication).
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_MIGRATION = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "umrs"
    / "migrations"
    / "0129_knowledge_artifact_contributions.sql"
)
_SECRET = "k1-contributions-secret"


def _db_url() -> str | None:
    host = os.environ.get("POSTGRES_HOST")
    if not host:
        return None
    return (
        f"postgresql://{os.environ.get('POSTGRES_USER', 'test')}:"
        f"{os.environ.get('POSTGRES_PASSWORD', 'test')}@{host}:"
        f"{os.environ.get('POSTGRES_PORT', '5432')}/{os.environ.get('POSTGRES_DB', 'umrs_test')}"
    )


pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")


async def _codecs(conn: Any) -> None:
    for typename in ("json", "jsonb"):
        await conn.set_type_codec(
            typename, encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
        )


class _Acquired:
    async def __aenter__(self) -> Any:
        import asyncpg

        self.conn = await asyncpg.connect(_db_url())
        await _codecs(self.conn)
        return self.conn

    async def __aexit__(self, *_exc: object) -> None:
        await self.conn.close()


class _LoopFreePool:
    """An asyncpg "pool" that opens one connection per acquire: safe across
    the event loops asyncio.run and the TestClient portal each bring."""

    def acquire(self) -> _Acquired:
        return _Acquired()


@pytest.fixture(scope="module")
def sync_pool():
    from psycopg2.pool import ThreadedConnectionPool

    pool = ThreadedConnectionPool(1, 4, _db_url())
    yield pool
    pool.closeall()


@pytest.fixture()
def world(sync_pool, monkeypatch):
    """A fresh project with a personal graph for alice and a named project
    graph; artifacts written through the ingest chain's own insert site."""
    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge.graph_registry import GraphRegistryStore, default_graph_id

    url = _db_url()
    monkeypatch.setattr(ka, "_resolve_knowledge_dsn", lambda: url)
    project = f"k1c-{uuid.uuid4().hex[:8]}"
    registry = GraphRegistryStore(sync_pool)
    personal = registry.create_graph(
        f"alice-notes-{project}", owner_id="alice", project_id=None, kind="personal"
    ).graph_id
    shared = registry.create_graph(
        f"methods-{project}", owner_id="bob", project_id=project, kind="project"
    ).graph_id
    w = SimpleNamespace(
        project=project, personal=personal, shared=shared, default=default_graph_id(project)
    )
    yield w
    asyncio.run(_cleanup(project, [personal, shared]))


async def _cleanup(project: str, graphs: list[str]) -> None:
    async with _Acquired() as conn:
        await conn.execute("DELETE FROM knowledge_nodes WHERE project_id = $1", project)
        await conn.execute("DELETE FROM knowledge_artifacts WHERE project_id = $1", project)
        await conn.execute("DELETE FROM knowledge_graphs WHERE graph_id = ANY($1)", graphs)
        if await conn.fetchval("SELECT to_regclass('jobs') IS NOT NULL"):
            await conn.execute("DELETE FROM jobs WHERE project_id = $1", project)


def _ingest(w: Any, *, user: str, graph: str, content: str, kind: str = "document") -> str:
    """One artifact through ``_store_artifacts_in_db_sync`` (the ingest chain's
    insert site) as *user* into *graph*; returns the stored id."""
    import hashlib

    from umrs.jobs import knowledge_adapters as ka

    job = SimpleNamespace(user_id=user, spec={"graph_id": graph, "origin_actor": "user"})
    desc = {
        "artifact_id": f"art-{uuid.uuid4().hex[:12]}",
        "content_hash": hashlib.sha256(content.encode()).hexdigest(),
        "kind": kind,
        "source_ref": f"knowledge/{w.project}/{content}",
        "metadata": {"filename": f"{content}.md"},
    }
    stored = ka._store_artifacts_in_db_sync(
        w.project, [desc], contributor=ka._ingest_contributor(job, w.project)
    )
    assert not stored.failed, stored.failed
    return desc["artifact_id"]


def _client(user: str, project: str, sync_pool: Any, monkeypatch: Any) -> Any:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from umrs.api import knowledge_v2
    from umrs.api.files import get_project_id

    from umrs_protocol.handshake_hmac import sign_claims

    async def _pool(_request: Any) -> Any:
        return _LoopFreePool()

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", _SECRET)
    monkeypatch.setattr("umrs.api._asyncpg_pool.knowledge_asyncpg_pool", _pool)
    app = FastAPI()
    app.state.umrs_db_pool = sync_pool
    app.include_router(knowledge_v2.router)
    app.dependency_overrides[get_project_id] = lambda: project
    return TestClient(
        app,
        raise_server_exceptions=False,
        headers={
            "X-User-ID": user,
            "X-Verified-Project-ID": project,
            "X-Verified-Is-Admin": "false",
            "X-Verified-HMAC": sign_claims(_SECRET, user, project, False),
        },
    )


def _listed(client: Any, **params: Any) -> dict[str, dict[str, Any]]:
    resp = client.get("/umrs/k2/artifacts", params=params)
    assert resp.status_code == 200, resp.text
    return {a["artifact_id"]: a for a in resp.json()["artifacts"]}


def _who(artifact: dict[str, Any]) -> set[tuple[str, str]]:
    return {(c["user_id"], c["graph_id"]) for c in artifact["contributions"]}


# ── migration ───────────────────────────────────────────────────────────────


def test_migration_is_idempotent_and_keyed_per_contributor() -> None:
    async def _run() -> list[str]:
        async with _Acquired() as conn:
            sql = _MIGRATION.read_text()
            await conn.execute(sql)
            await conn.execute(sql)
            rows = await conn.fetch(
                "SELECT a.attname FROM pg_index i JOIN pg_attribute a "
                "ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) "
                "WHERE i.indrelid = 'knowledge_artifact_contributions'::regclass "
                "AND i.indisprimary"
            )
            return sorted(str(r["attname"]) for r in rows)

    assert asyncio.run(_run()) == ["artifact_id", "graph_id", "user_id"]


# ── attribution through the insert site ─────────────────────────────────────


def test_upload_lists_its_contributor(world, sync_pool, monkeypatch) -> None:
    aid = _ingest(world, user="alice", graph=world.default, content="alpha")
    listed = _listed(_client("bob", world.project, sync_pool, monkeypatch))
    assert _who(listed[aid]) == {("alice", world.default)}
    assert listed[aid]["contributions"][0]["origin_actor"] == "user"


def test_second_uploader_of_the_same_bytes_is_recorded(world, sync_pool, monkeypatch) -> None:
    first = _ingest(world, user="alice", graph=world.default, content="same")
    second = _ingest(world, user="bob", graph=world.shared, content="same")
    assert second == first  # deduplicated to the stored artifact
    listed = _listed(_client("alice", world.project, sync_pool, monkeypatch))
    assert _who(listed[first]) == {("alice", world.default), ("bob", world.shared)}


def test_personal_graph_upload_is_hidden_from_another_member(world, sync_pool, monkeypatch) -> None:
    private = _ingest(world, user="alice", graph=world.personal, content="diary")
    public = _ingest(world, user="alice", graph=world.default, content="paper")
    for_bob = _listed(_client("bob", world.project, sync_pool, monkeypatch))
    assert public in for_bob and private not in for_bob
    for_alice = _listed(_client("alice", world.project, sync_pool, monkeypatch))
    assert private in for_alice


def test_a_shared_copy_never_reveals_the_personal_contribution(
    world, sync_pool, monkeypatch
) -> None:
    aid = _ingest(world, user="alice", graph=world.personal, content="both")
    _ingest(world, user="bob", graph=world.shared, content="both")
    listed = _listed(_client("bob", world.project, sync_pool, monkeypatch))
    assert _who(listed[aid]) == {("bob", world.shared)}


def _scope_request(client: Any) -> Any:
    return SimpleNamespace(headers=client.headers, app=SimpleNamespace(state=SimpleNamespace()))


def test_readable_artifact_ids_applies_the_same_rule(world, sync_pool, monkeypatch) -> None:
    from umrs.api._artifact_scope import readable_artifact_graphs
    from umrs.knowledge.contributions import readable_artifact_ids

    private = _ingest(world, user="alice", graph=world.personal, content="p1")
    public = _ingest(world, user="alice", graph=world.default, content="p2")
    client = _client("bob", world.project, sync_pool, monkeypatch)
    readable = readable_artifact_graphs(_scope_request(client), sync_pool, world.project)
    assert world.personal not in readable and world.default in readable
    ids = asyncio.run(readable_artifact_ids(_LoopFreePool(), world.project, readable))
    assert public in ids and private not in ids


def test_a_graph_the_scope_never_saw_is_not_listed(world, sync_pool, monkeypatch) -> None:
    """Review of K1 part A: the listing hid a denylist read before the list
    query, so a personal-graph contribution written in between was listed."""
    from umrs.api._artifact_scope import readable_artifact_graphs
    from umrs.knowledge.contributions import ArtifactFilters, list_readable_artifacts

    _ingest(world, user="alice", graph=world.default, content="before")
    client = _client("bob", world.project, sync_pool, monkeypatch)
    readable = readable_artifact_graphs(_scope_request(client), sync_pool, world.project)
    late = _ingest(world, user="alice", graph=world.personal, content="in-between")
    rows, _total = asyncio.run(
        list_readable_artifacts(_LoopFreePool(), world.project, readable, ArtifactFilters())
    )
    assert late not in {r["artifact_id"] for r in rows}


# ── the delete gate (review of K1 part A) ───────────────────────────────────


def _delete_client(user: str, w: Any, sync_pool: Any, monkeypatch: Any) -> Any:
    from umrs.api import knowledge_artifact_delete as route

    client = _client(user, w.project, sync_pool, monkeypatch)

    async def _pool(_request: Any) -> Any:
        return _LoopFreePool()

    monkeypatch.setattr(route, "knowledge_asyncpg_pool", _pool)
    monkeypatch.setattr(route, "object_store", lambda _project_id: None)
    client.app.include_router(route.router)
    return client


def _exists(artifact_id: str) -> bool:
    async def _run() -> bool:
        async with _Acquired() as conn:
            return bool(
                await conn.fetchval(
                    "SELECT 1 FROM knowledge_artifacts WHERE artifact_id = $1", artifact_id
                )
            )

    return asyncio.run(_run())


def test_a_member_cannot_delete_another_members_personal_artifact(
    world, sync_pool, monkeypatch
) -> None:
    private = _ingest(world, user="alice", graph=world.personal, content="diary-d")
    bob = _delete_client("bob", world, sync_pool, monkeypatch)
    assert bob.delete(f"/umrs/knowledge/artifacts/{private}").status_code == 404
    assert _exists(private)


async def _derive(project: str, graph: str, artifact_id: str) -> None:
    """The rows a graph derives from an artifact: file node, chunk, vector
    edge, under the writer's per-graph ids."""
    async with _Acquired() as conn:
        for name, kind in (("file", "file"), ("chunk", "entity")):
            await conn.execute(
                "INSERT INTO knowledge_nodes (node_id, project_id, label, node_type, content, "
                "content_hash, graph_id) VALUES ($1, $2, $3, $4, $5, 'h', $6)",
                f"{name}-{graph}-{artifact_id}",
                project,
                name,
                kind,
                {"artifact_id": artifact_id, "kind": name},
                graph,
            )
        await conn.execute(
            "INSERT INTO knowledge_edges (edge_id, project_id, source_id, target_id, "
            "relation_type, graph_id) VALUES ($1, $2, $3, $4, 'part_of', $5)",
            f"e-{graph}-{artifact_id}",
            project,
            f"chunk-{graph}-{artifact_id}",
            f"file-{graph}-{artifact_id}",
            graph,
        )


async def _left(project: str, artifact_id: str) -> dict[str, Any]:
    """Graphs that still hold a node, an edge or a contribution of the
    artifact, and its ``deleted`` events (linked id, details)."""
    async with _Acquired() as conn:
        graphs = {
            table: [
                r[0]
                for r in await conn.fetch(
                    f"SELECT DISTINCT graph_id FROM {table} WHERE project_id = $1 ORDER BY 1",
                    project,
                )
            ]
            for table in ("knowledge_nodes", "knowledge_edges", "knowledge_artifact_contributions")
        }
        events = await conn.fetch(
            "SELECT artifact_id, job_id, details FROM knowledge_events "
            "WHERE event_type = 'deleted' AND details->>'artifact_id' = $1 ORDER BY created_at",
            artifact_id,
        )
    return {**graphs, "events": [(e[0], e[1], e[2]["scope"], e[2]["actor"]) for e in events]}


def test_a_contributor_removes_only_their_own_graphs_rows(world, sync_pool, monkeypatch) -> None:
    """ADR-118 D-4: a shared copy cannot take the personal one with it."""
    aid = _ingest(world, user="alice", graph=world.personal, content="both-d")
    _ingest(world, user="bob", graph=world.shared, content="both-d")
    for graph in (world.personal, world.shared):
        asyncio.run(_derive(world.project, graph, aid))

    bob = _delete_client("bob", world, sync_pool, monkeypatch)
    resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")

    assert resp.status_code == 200, resp.text
    assert resp.json()["deleted"] is False
    assert resp.json()["counts"]["nodes"] == 2
    assert _exists(aid)
    assert asyncio.run(_left(world.project, aid)) == {
        "knowledge_nodes": [world.personal],
        "knowledge_edges": [world.personal],
        "knowledge_artifact_contributions": [world.personal],
        "events": [(aid, None, "contribution", "bob")],
    }
    # Bob's copy is gone, so alice's personal one is not his to see any more.
    assert bob.delete(f"/umrs/knowledge/artifacts/{aid}").status_code == 404


def test_the_default_graph_covers_its_legacy_rows(world, sync_pool, monkeypatch) -> None:
    """Rows written before named graphs carry graph ''."""
    aid = _ingest(world, user="bob", graph=world.default, content="legacy-d")
    _ingest(world, user="alice", graph=world.shared, content="legacy-d")
    for graph in ("", world.shared):
        asyncio.run(_derive(world.project, graph, aid))

    bob = _delete_client("bob", world, sync_pool, monkeypatch)
    assert bob.delete(f"/umrs/knowledge/artifacts/{aid}").json()["counts"]["nodes"] == 2
    assert asyncio.run(_left(world.project, aid))["knowledge_nodes"] == [world.shared]


def test_a_member_who_did_not_add_it_is_refused(world, sync_pool, monkeypatch) -> None:
    aid = _ingest(world, user="alice", graph=world.default, content="hers-d")
    bob = _delete_client("bob", world, sync_pool, monkeypatch)
    resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")
    assert resp.status_code == 403
    assert "retract" in resp.json()["detail"]["message"]
    assert _exists(aid)


def test_the_project_owner_deletes_every_members_copy(world, sync_pool, monkeypatch) -> None:
    aid = _ingest(world, user="alice", graph=world.default, content="owned-d")
    _ingest(world, user="alice", graph=world.personal, content="owned-d")

    async def _own(sql: str, *args: Any) -> None:
        async with _Acquired() as conn:
            await conn.execute(sql, *args)

    asyncio.run(
        _own(
            "INSERT INTO projects (project_id, name, owner_id) VALUES ($1, $1, 'bob')",
            world.project,
        )
    )
    try:
        bob = _delete_client("bob", world, sync_pool, monkeypatch)
        resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")
    finally:
        asyncio.run(_own("DELETE FROM projects WHERE project_id = $1", world.project))
    assert resp.status_code == 200, resp.text
    assert not _exists(aid)
    left = asyncio.run(_left(world.project, aid))
    assert left["events"] == [(None, None, "artifact", "bob")]


def test_two_contributors_leaving_at_once_leave_nothing_behind(world) -> None:
    """The row lock orders them: the second one is then the sole contributor."""
    from umrs.knowledge.artifact_delete import DeleteCaller, delete_artifact

    aid = _ingest(world, user="alice", graph=world.default, content="race-d")
    _ingest(world, user="bob", graph=world.shared, content="race-d")

    async def _both() -> list[Any]:
        return await asyncio.gather(
            *(
                delete_artifact(
                    _LoopFreePool(), aid, world.project, lambda: None, DeleteCaller(user)
                )
                for user in ("alice", "bob")
            )
        )

    assert sorted(r.deleted for r in asyncio.run(_both())) == [False, True]
    assert not _exists(aid)


@pytest.fixture()
def granted(world, sync_pool):
    """A graph of another project, readable here only through a catalog that
    project shares (ADR-118 D-3)."""
    from umrs.knowledge.graph_registry import GraphRegistryStore

    other = f"{world.project}-b"
    graph = (
        GraphRegistryStore(sync_pool)
        .create_graph(f"catalog-{other}", owner_id="dana", project_id=other, kind="project")
        .graph_id
    )

    async def _write(*statements: tuple[Any, ...]) -> None:
        async with _Acquired() as conn:
            for statement in statements:
                await conn.execute(*statement)

    asyncio.run(
        _write(
            (
                "INSERT INTO projects (project_id, owner_id, data_class)"
                " VALUES ($1, 'dana', 'non_sensitive')",
                other,
            ),
            (
                "INSERT INTO scientific_catalogs"
                " (catalog_id, project_id, name, owner_id, member_graph_ids,"
                " access, access_confirmed)"
                " VALUES ($1, $1, 'methods', 'dana', $2, $3, $3)",
                other,
                [graph],
                [f"project:{world.project}"],
            ),
        )
    )
    yield graph
    asyncio.run(
        _write(
            ("DELETE FROM scientific_catalogs WHERE catalog_id = $1", other),
            ("DELETE FROM projects WHERE project_id = $1", other),
            ("DELETE FROM knowledge_graphs WHERE graph_id = $1", graph),
        )
    )


def test_a_catalog_share_lists_an_artifact_but_deletes_none(
    world, granted, sync_pool, monkeypatch
) -> None:
    aid = _ingest(world, user="alice", graph=granted, content="granted")
    assert aid in _listed(_client("bob", world.project, sync_pool, monkeypatch))
    bob = _delete_client("bob", world, sync_pool, monkeypatch)
    assert bob.delete(f"/umrs/knowledge/artifacts/{aid}").status_code == 404
    assert _exists(aid)


def test_the_owner_deletes_their_own_artifact(world, sync_pool, monkeypatch) -> None:
    aid = _ingest(world, user="alice", graph=world.default, content="mine-d")
    alice = _delete_client("alice", world, sync_pool, monkeypatch)
    resp = alice.delete(f"/umrs/knowledge/artifacts/{aid}")
    assert resp.status_code == 200, resp.text
    assert not _exists(aid)


# ── an untraced contributor is not displaced (review, 2026-12-24) ───────────


def _run_sql(sql: str, *args: Any) -> list[tuple]:
    async def _run() -> list[tuple]:
        async with _Acquired() as conn:
            return [tuple(r) for r in await conn.fetch(sql, *args)]

    return asyncio.run(_run())


def _forget_contributions(artifact_id: str) -> None:
    _run_sql("DELETE FROM knowledge_artifact_contributions WHERE artifact_id = $1", artifact_id)


def _holders(artifact_id: str) -> set[tuple[str, str]]:
    sql = "SELECT graph_id, user_id FROM knowledge_artifact_contributions WHERE artifact_id = $1"
    return {(g, u) for g, u in _run_sql(sql, artifact_id)}


def _untraced(w: Any, content: str, *graphs: str) -> str:
    """An artifact from before 0129: nodes in *graphs*, no contribution."""
    aid = _ingest(w, user="alice", graph=w.default, content=content)
    for graph in graphs:
        asyncio.run(_derive(w.project, graph, aid))
    _forget_contributions(aid)
    return aid


def test_adding_the_bytes_again_does_not_displace_an_untraced_contributor(
    world, sync_pool, monkeypatch
) -> None:
    """A writer refused on an untraced artifact uploaded the same bytes into
    its graphs, became its sole contributor and deleted it."""
    aid = _untraced(world, "take-both", world.default, world.shared)
    _plan(sync_pool, world.project, apply=True)
    bob = _delete_client("bob", world, sync_pool, monkeypatch)
    assert bob.delete(f"/umrs/knowledge/artifacts/{aid}").status_code == 403
    before = asyncio.run(_left(world.project, aid))
    for graph in (world.default, world.shared):
        assert _ingest(world, user="bob", graph=graph, content="take-both") == aid

    resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")

    assert (resp.status_code, resp.json()["deleted"]) == (200, False), resp.text
    assert resp.json()["counts"]["nodes"] == 0
    assert _exists(aid)
    after = asyncio.run(_left(world.project, aid))
    assert after == {**before, "events": [(aid, None, "contribution", "bob")]}
    assert _holders(aid) == {(world.default, ""), (world.shared, "")}


def test_an_artifact_without_contributions_keeps_what_was_there(
    world, sync_pool, monkeypatch
) -> None:
    """No backfill: the same bytes added to another graph took the first
    graph's nodes with them."""
    aid = _untraced(world, "no-rows", "")
    _ingest(world, user="bob", graph=world.shared, content="no-rows")
    asyncio.run(_derive(world.project, world.shared, aid))
    bob = _delete_client("bob", world, sync_pool, monkeypatch)

    resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")

    assert (resp.status_code, resp.json()["deleted"]) == (200, False), resp.text
    assert resp.json()["counts"]["nodes"] == 2  # the ones bob's graph derived
    assert _exists(aid)
    assert asyncio.run(_left(world.project, aid))["knowledge_nodes"] == [""]
    assert _holders(aid) == {(world.default, "")}


def test_an_artifact_in_no_known_graph_is_kept_and_stays_unlisted(
    world, sync_pool, monkeypatch
) -> None:
    aid = _untraced(world, "nowhere")
    _ingest(world, user="bob", graph=world.default, content="nowhere")
    asyncio.run(_derive(world.project, world.default, aid))
    bob = _delete_client("bob", world, sync_pool, monkeypatch)

    resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")

    assert (resp.json()["deleted"], resp.json()["counts"]["nodes"]) == (False, 2)
    assert _exists(aid) and _holders(aid) == {("", "")}
    assert aid not in _listed(bob)
    plan, _ = _plan(sync_pool, world.project)
    assert plan.graph_unknown == [aid]  # still reported for an admin to triage


def test_nodes_in_a_graph_nobody_is_recorded_for_are_somebodys(
    world, sync_pool, monkeypatch
) -> None:
    """The add predates this rule, so only the nodes tell."""
    aid = _ingest(world, user="bob", graph=world.shared, content="rowless-d")
    for graph in (world.default, world.shared):
        asyncio.run(_derive(world.project, graph, aid))
    bob = _delete_client("bob", world, sync_pool, monkeypatch)

    resp = bob.delete(f"/umrs/knowledge/artifacts/{aid}")

    assert resp.json()["deleted"] is False
    assert asyncio.run(_left(world.project, aid))["knowledge_nodes"] == [world.default]
    assert _holders(aid) == {(world.default, "")}


def test_the_listing_names_the_attributed_contributor_first(world, sync_pool, monkeypatch) -> None:
    aid = _untraced(world, "named", world.default)
    _plan(sync_pool, world.project, apply=True)
    _ingest(world, user="bob", graph=world.default, content="named")
    rows = _listed(_client("bob", world.project, sync_pool, monkeypatch))[aid]["contributions"]
    assert [(r["user_id"], r["title"]) for r in rows] == [("bob", "named.md"), ("", "named.md")]


# ── a removed contribution stays removed (review, 2026-12-24) ───────────────


async def _with_pool(use: Any) -> Any:
    import asyncpg

    async with asyncpg.create_pool(_db_url(), min_size=1, max_size=4, init=_codecs) as pool:
        return await use(pool)


async def _remove(pool: Any, w: Any, artifact_id: str, user: str) -> Any:
    from umrs.knowledge.artifact_delete import DeleteCaller, delete_artifact

    return await delete_artifact(pool, artifact_id, w.project, lambda: None, DeleteCaller(user))


def _held_by_alice_and_bob(w: Any, content: str) -> str:
    aid = _ingest(w, user="alice", graph=w.default, content=content)
    _ingest(w, user="bob", graph=w.shared, content=content)
    return aid


async def _understand(pool: Any, w: Any, artifact_id: str, graph: str) -> Any:
    """The understand job's per-artifact step for *graph*."""
    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge.store import KnowledgeStore

    result = ka.KnowledgeUnderstandResult()
    await ka._understand_one_artifact(
        SimpleNamespace(job_id="j", user_id="bob", project_id=w.project, spec={"graph_id": graph}),
        SimpleNamespace(attempt_id="a"),
        {"artifact_id": artifact_id, "content_hash": "h", "kind": "document"},
        w.project,
        graph,
        KnowledgeStore(pool),
        None,
        "b",
        result,
    )
    return result


@pytest.fixture()
def extraction(monkeypatch) -> SimpleNamespace:
    """Understand without S3 or a model; ``during`` runs while it extracts."""
    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge.store import KnowledgeNode

    hook = SimpleNamespace(during=lambda: None)

    def _nodes(artifact_id, ir_id, _kind, _content, _parsed, project_id, graph_id, **_k):
        hook.during()
        content = {"artifact_id": artifact_id}
        node_id = f"node-file-{graph_id}-{artifact_id}"
        node = KnowledgeNode(node_id, project_id, "f", "file", content=content, graph_id=graph_id)
        return [node], []

    monkeypatch.setattr(ka, "_understand_bytes", lambda *_a: b"# Note")
    monkeypatch.setattr(ka, "_nodes_edges_for_artifact", _nodes)
    monkeypatch.setattr(ka, "_derive_a2l_link", lambda *_a, **_k: None)
    return hook


def test_a_queued_understand_does_not_bring_a_removed_contribution_back(world, extraction) -> None:
    aid = _held_by_alice_and_bob(world, "queued-u")

    async def _go(pool: Any) -> Any:
        assert (await _remove(pool, world, aid, "bob")).deleted is False
        refused = await _understand(pool, world, aid, world.shared)
        others = await _understand(pool, world, aid, world.default)
        return refused, others

    refused, others = asyncio.run(_with_pool(_go))

    assert "contribution removed" in refused.failed_items[0]["error"]
    assert others.failed_items == [] and others.nodes_created == 1  # alice's graph
    assert asyncio.run(_left(world.project, aid))["knowledge_nodes"] == [world.default]
    # Bob adds it again: the graph is built again.
    _ingest(world, user="bob", graph=world.shared, content="queued-u")
    again = asyncio.run(_with_pool(lambda p: _understand(p, world, aid, world.shared)))
    assert again.failed_items == [] and again.nodes_created == 1


def test_a_removal_during_the_extraction_is_seen_before_the_write(world, extraction) -> None:
    aid = _held_by_alice_and_bob(world, "mid-u")
    extraction.during = lambda: asyncio.run(_remove(_LoopFreePool(), world, aid, "bob"))

    result = asyncio.run(_with_pool(lambda p: _understand(p, world, aid, world.shared)))

    assert "contribution removed" in result.failed_items[0]["error"]
    assert asyncio.run(_left(world.project, aid))["knowledge_nodes"] == []


def test_the_embed_writer_sees_the_removal_its_lock_waited_for(world) -> None:
    from umrs.jobs import knowledge_adapters as ka
    from umrs.knowledge.artifact_delete import AsyncpgTx, DeleteCaller, delete_rows

    aid = _held_by_alice_and_bob(world, "queued-e")
    target = ka._ChunkTarget(aid, world.project, world.shared, f"{world.shared}-", "fixed-v0")

    async def _embed() -> None:
        async with _Acquired() as conn, conn.transaction():
            await ka._require_artifact_row(conn, target)

    async def _go() -> None:
        await _embed()  # held by bob: allowed
        async with _Acquired() as conn, conn.transaction():
            await delete_rows(AsyncpgTx(conn), aid, world.project, DeleteCaller("bob"))
            waiting = asyncio.create_task(_embed())
            await asyncio.sleep(0.3)
            assert not waiting.done()
        with pytest.raises(ka._ArtifactRowAbsent, match="contribution removed"):
            await waiting

    asyncio.run(_go())


# ── filters ─────────────────────────────────────────────────────────────────


def test_created_by_and_graph_filters_exclude_others(world, sync_pool, monkeypatch) -> None:
    mine = _ingest(world, user="alice", graph=world.default, content="mine")
    theirs = _ingest(world, user="bob", graph=world.shared, content="theirs")
    client = _client("alice", world.project, sync_pool, monkeypatch)
    assert set(_listed(client, created_by="alice")) == {mine}
    assert set(_listed(client, graph_id=world.shared)) == {theirs}


def test_kind_and_since_filters_work(world, sync_pool, monkeypatch) -> None:
    doc = _ingest(world, user="alice", graph=world.default, content="doc")
    code = _ingest(world, user="alice", graph=world.default, content="code", kind="code")
    client = _client("alice", world.project, sync_pool, monkeypatch)
    assert set(_listed(client, kind="code")) == {code}
    assert set(_listed(client)) == {doc, code}
    future = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    assert _listed(client, since=future) == {}


def test_status_filter_is_honoured(world, sync_pool, monkeypatch) -> None:
    aid = _ingest(world, user="alice", graph=world.default, content="retired")

    async def _archive() -> None:
        async with _Acquired() as conn:
            await conn.execute(
                "UPDATE knowledge_artifacts SET status = 'archived' WHERE artifact_id = $1", aid
            )

    asyncio.run(_archive())
    client = _client("alice", world.project, sync_pool, monkeypatch)
    assert aid not in _listed(client)
    assert aid in _listed(client, status="archived")


# ── backfill ────────────────────────────────────────────────────────────────


def _seed_history(world: Any, sync_pool: Any) -> dict[str, str]:
    """Pre-0129 history: artifacts with no contribution, one ingest job each
    for alice (personal graph) and bob (no graph); two untraced artifacts
    whose nodes sit in alice's personal graph and in the legacy '' graph;
    one untraced artifact with no node at all."""
    from umrs.jobs.schema import CREATE_ATTEMPTS_TABLE, CREATE_JOBS_TABLE

    keys = ("alice", "bob", "orphan", "legacy_personal", "legacy_default")
    ids = {k: f"art-{k}-{uuid.uuid4().hex[:8]}" for k in keys}
    node_graphs = {"legacy_personal": world.personal, "legacy_default": ""}
    conn = sync_pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(CREATE_JOBS_TABLE)
            cur.execute(CREATE_ATTEMPTS_TABLE)
            for key, aid in ids.items():
                cur.execute(
                    "INSERT INTO knowledge_artifacts (artifact_id, content_hash, kind, "
                    "project_id, source_ref, status, metadata) VALUES "
                    "(%s, %s, 'document', %s, %s, 'active', %s::jsonb)",
                    (aid, uuid.uuid4().hex, world.project, f"k/{key}.md", json.dumps({})),
                )
            for key, graph in node_graphs.items():
                cur.execute(
                    "INSERT INTO knowledge_nodes (node_id, project_id, label, node_type, "
                    "content, content_hash, graph_id) VALUES (%s, %s, %s, 'file', %s::jsonb, "
                    "'h', %s)",
                    (
                        f"node-file-{ids[key]}",
                        world.project,
                        key,
                        json.dumps({"artifact_id": ids[key]}),
                        graph,
                    ),
                )
            for user, graph in (("alice", world.personal), ("bob", "")):
                job = f"job-{uuid.uuid4().hex[:12]}"
                spec = {"graph_id": graph} if graph else {}
                cur.execute(
                    "INSERT INTO jobs (job_id, project_id, user_id, job_type, spec, "
                    "idempotency_key) VALUES (%s, %s, %s, 'knowledge_ingest', %s::jsonb, %s)",
                    (job, world.project, user, json.dumps(spec), job),
                )
                cur.execute(
                    "INSERT INTO job_attempts (attempt_id, job_id, attempt_no, backend, "
                    "metrics) VALUES (%s, %s, 1, 'compose', %s::jsonb)",
                    (f"att-{job}", job, json.dumps({"artifacts": [{"artifact_id": ids[user]}]})),
                )
    finally:
        sync_pool.putconn(conn)
    return ids


def _plan(sync_pool: Any, project: str, *, apply: bool = False) -> tuple[Any, int]:
    from umrs.knowledge.contribution_backfill import apply_backfill, plan_backfill

    conn = sync_pool.getconn()
    try:
        plan = plan_backfill(conn, [project])
        return plan, (apply_backfill(conn, plan) if apply else 0)
    finally:
        sync_pool.putconn(conn)


def test_backfill_dry_run_traces_jobs_and_counts_the_untraced(world, sync_pool) -> None:
    ids = _seed_history(world, sync_pool)
    plan, written = _plan(sync_pool, world.project)
    assert {(c.artifact_id, c.graph_id, c.user_id) for c in plan.traced} == {
        (ids["alice"], world.personal, "alice"),
        (ids["bob"], world.default, "bob"),
    }
    assert {(c.artifact_id, c.graph_id, c.user_id, c.origin_actor) for c in plan.untraced} == {
        (ids["legacy_personal"], world.personal, "", "unknown"),
        (ids["legacy_default"], world.default, "", "unknown"),
    }
    assert plan.graph_unknown == [ids["orphan"]]
    summary = plan.summary()
    assert (summary["untraced_placeholders"], summary["untraced_graph_unknown"], written) == (
        2,
        1,
        0,
    )


def test_backfill_apply_is_idempotent_and_keeps_personal_items_hidden(
    world, sync_pool, monkeypatch
) -> None:
    ids = _seed_history(world, sync_pool)
    _plan_before, written = _plan(sync_pool, world.project, apply=True)
    assert written == 4
    again, _ = _plan(sync_pool, world.project)
    assert (again.traced, again.untraced, again.already) == ([], [], 4)
    assert again.graph_unknown == [ids["orphan"]]  # still for an admin to triage
    for_bob = set(_listed(_client("bob", world.project, sync_pool, monkeypatch)))
    assert ids["alice"] not in for_bob  # backfilled into alice's personal graph
    # Review of K1 part A: an untraced personal-graph upload used to become a
    # default-graph placeholder every member listed; a node-less one too.
    assert ids["legacy_personal"] not in for_bob and ids["orphan"] not in for_bob
    assert {ids["bob"], ids["legacy_default"]} <= for_bob
    for_alice = set(_listed(_client("alice", world.project, sync_pool, monkeypatch)))
    assert ids["legacy_personal"] in for_alice


@pytest.mark.parametrize("minted", [True, False])
def test_only_the_upload_that_wrote_the_artifact_replaces_the_placeholder(
    world, sync_pool, monkeypatch, minted
) -> None:
    from umrs.knowledge.contributions import Contribution, record_contribution

    aid = _ingest(world, user="alice", graph=world.default, content="placeheld")

    async def _run() -> None:
        async with _Acquired() as conn:
            await conn.execute(
                "DELETE FROM knowledge_artifact_contributions WHERE artifact_id = $1", aid
            )
            await record_contribution(conn, Contribution(aid, world.default, world.project))
            await record_contribution(
                conn,
                Contribution(aid, world.default, world.project, "carol", "user", minted=minted),
            )

    asyncio.run(_run())
    listed = _listed(_client("bob", world.project, sync_pool, monkeypatch))
    kept = set() if minted else {("", world.default)}
    assert _who(listed[aid]) == {("carol", world.default)} | kept


def test_backfill_cli_is_a_dry_run_by_default(world, sync_pool, capsys) -> None:
    from umrs.knowledge.contribution_backfill import main

    _seed_history(world, sync_pool)
    assert main(["--db-url", _db_url() or "", "--project", world.project]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (
        report["mode"],
        report["traced"],
        report["untraced_placeholders"],
        report["untraced_graph_unknown"],
    ) == ("dry-run", 2, 2, 1)
    plan, _ = _plan(sync_pool, world.project)
    assert len(plan.traced) == 2  # nothing was written
