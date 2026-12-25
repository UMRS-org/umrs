"""ADR-108 D-5 (S-W3c): merging or discarding a work level decides about what
it proposed.

Before, nothing did: a merged branch left its knowledge under a scope nobody
reads any more, and a dropped branch left it in the review inbox. Rows go in
through the real writers and the decisions through their routes. Needs a
migrated database.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_k1_contributions_pg import _SECRET, _LoopFreePool
from test_scope_visibility import (  # noqa: F401 — http, sync_pool: fixtures
    OWN,
    _db_url,
    _FetchPool,
    _get,
    _ok,
    http,
    sync_pool,
)
from test_scope_visibility_documents import (  # noqa: F401 — world: a fixture
    SIBLING,
    Documents,
    _establish,
    _found,
    world,
)
from umrs.knowledge.contributions import stored_save_origins
from umrs.knowledge.session_turns import VOUCHED_ORIGIN, SessionSave, vouch_refusal
from umrs.scopes import tokens

from umrs_protocol.handshake_hmac import sign_claims

pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

STEP = f"{OWN}/step"
#: ``_`` is a LIKE wildcard: this path must not match ``s-1/loop_a``.
WILD, LOOKALIKE = "s-1/loop_a", "s-1/loopxa"
Tags = dict[str, tuple[str, str | None]]


@pytest.fixture()
def audit(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    from umrs.api import scope_decisions

    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(
        scope_decisions, "emit_audit", lambda event, **kw: seen.append({"event": event, **kw})
    )
    return seen


@pytest.fixture()
def decide(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., Any]:
    """``decide("merge", path, user=..., headers=..., **body)`` → the response:
    the user is issued a token for the path and decides with it."""
    from umrs.api import scope_decisions

    async def pool(_request: Any) -> Any:
        return _LoopFreePool()

    monkeypatch.setattr(scope_decisions, "knowledge_asyncpg_pool", pool)
    http(None).app.include_router(scope_decisions.router)

    def call(
        action: str, path: str, *, user: str = "alice", headers: Any = None, **body: Any
    ) -> Any:
        client, who = http(None), _who(user, world.project)
        if "token" not in body:
            body["token"] = _ok(client.post("/umrs/scopes", json={"path": path}, headers=who))[
                "token"
            ]
        if action == "discard":
            body.setdefault("reason", "a dead end")
        return client.post(f"/umrs/scopes/{action}", json=body, headers={**who, **(headers or {})})

    return call


def _who(user: str, project: str) -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-HMAC": sign_claims(_SECRET, user, project, False),
    }


def _document(w: Documents, path: str | None, name: str) -> str:
    """A document with a file node, a fact, a chunk and their edges."""
    art = w.ingest(path, name, bytes_=name)
    w.whole(path, art)
    return art


def _rows(w: Documents, art: str) -> Tags:
    """The tier and the tag of every row of one document."""
    return {
        row: tag
        for table, key in (
            ("knowledge_artifacts", "artifact_id"),
            ("knowledge_nodes", "node_id"),
            ("knowledge_edges", "edge_id"),
        )
        for row, tag in w.tags(table, key).items()
        if art in row
    }


def _events(w: Documents) -> list[tuple[str, str, dict[str, Any]]]:
    return w.run(
        "SELECT event_id, event_type, details FROM knowledge_events WHERE details->>'project_id' = %s "
        "AND event_type LIKE 'scope_%%' ORDER BY created_at",
        w.project,
    )


ALL = {"artifacts": 1, "nodes": 3, "edges": 2}
KINDS = {"merge": "scope_merged", "discard": "scope_discarded"}
NONE = {"artifacts": 0, "nodes": 0, "edges": 0}


# ── merge ───────────────────────────────────────────────────────────────────


def test_a_merge_moves_exactly_the_scopes_proposals_to_the_parent(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    mine, sibling = _document(world, OWN, "mine"), _document(world, SIBLING, "b")
    fact = f"node-sem-zeolite-{mine}"
    _establish(fact)
    answer = _ok(decide("merge", OWN))
    assert (answer["scope"], answer["to"]) == (OWN, "s-1")
    assert answer["changed"] == {**ALL, "nodes": 2}
    rows = _rows(world, mine)
    assert rows.pop(fact) == ("established", OWN), "an established row never changes"
    assert set(rows.values()) == {("proposed", "s-1")}
    assert set(_rows(world, sibling).values()) == {("proposed", SIBLING)}
    assert _found(http("s-1"), mine) == (True, 1)
    assert _found(http(None), mine) == (False, 0)


@pytest.mark.parametrize(
    ("action", "said"), [("merge", {"to": "s-1"}), ("discard", {"reason": "it diverged"})]
)
def test_a_decision_is_recorded_once_and_a_repeated_call_changes_nothing(
    world: Documents,  # noqa: F811
    decide: Any,
    audit: list[dict[str, Any]],
    action: str,
    said: dict[str, str],
) -> None:
    _document(world, OWN, "doc")
    body = {"reason": " it diverged "} if action == "discard" else {}
    first = _ok(decide(action, OWN, **body))
    again = _ok(decide(action, OWN, **body))
    assert (again["changed"], again["event_id"]) == (NONE, "")
    ((event_id, kind, details),) = _events(world)
    assert (event_id, kind) == (first["event_id"], KINDS[action])
    who = {"project_id": world.project, "scope": OWN, "actor": "alice"}
    assert details == {**who, **said, "changed": ALL}
    assert [(a["actor"], a["details"]["changed"]) for a in audit] == [
        ("alice", ALL),
        ("alice", NONE),
    ]


def test_a_merge_at_the_top_proposes_to_the_project_and_establishes_nothing(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    art = _document(world, "s-1", "top")
    assert _ok(decide("merge", "s-1"))["to"] is None
    assert set(_rows(world, art).values()) == {("proposed", None)}
    assert _found(http(None), art) == (True, 1)
    url = f"/umrs/knowledge/graphs/{world.graph}/nodes/node-file-{art}/establish"
    refused = http(None).post(url, json={}, headers={"x-r4-actor": "agent"})
    assert refused.status_code == 403


def test_a_merge_waits_for_the_scopes_beneath(
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    """Their rows belong to another branch: moving them unasked would promote
    work whose files were never merged."""
    own, step = _document(world, OWN, "own"), _document(world, STEP, "step")
    refused = decide("merge", OWN)
    assert refused.status_code == 409, refused.text
    assert refused.headers["x-platform-error-code"] == "scopes.conflict"
    assert refused.json()["detail"]["beneath"] == [STEP]
    assert set(_rows(world, own).values()) == {("proposed", OWN)}
    assert _ok(decide("merge", OWN, include_beneath=True))["changed"] == {
        name: 2 * count for name, count in ALL.items()
    }
    tags = [*_rows(world, own).values(), *_rows(world, step).values()]
    assert set(tags) == {("proposed", "s-1")}


def test_a_run_record_goes_with_its_scope(
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    from umrs.jobs import knowledge_adapters as ka

    where = ka._ProvenanceWhere(
        project_id=world.project,
        user_id="alice",
        job=SimpleNamespace(job_id=world.project, job_type="workflow", spec={"scope_path": OWN}),
        attempt=SimpleNamespace(attempt_id="a"),
        workflow="fit",
        step="run",
    )
    nodes, edges = ka._provenance_rows([{"artifact_id": f"out-{world.project}"}], where)
    store = ka_store()
    asyncio.run(ka._write_run_rows(store, nodes, edges, where.job))
    assert _ok(decide("merge", OWN))["changed"] == {"artifacts": 0, "nodes": 2, "edges": 1}
    assert world.every_tag() == {("proposed", "s-1")}


def ka_store() -> Any:
    from umrs.knowledge.store import KnowledgeStore

    return KnowledgeStore(_FetchPool())


def test_a_label_held_back_for_a_tagged_node_is_given_after_a_merge(
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    """Its same_as edge was established while the node was still tagged."""
    seen, hidden, edge = (f"{name}-{world.project}" for name in ("seen", "hidden", "pair"))
    world.node(seen, "Zeolite A", "{}", ("established", None), world.project)
    world.node(hidden, "LTA", "{}", ("proposed", "s-1"), world.project)
    world.run(
        "INSERT INTO knowledge_edges (edge_id, project_id, source_id, target_id, relation_type, "
        "content, status) VALUES (%s, %s, %s, %s, 'same_as', '{}', 'established')",
        edge,
        world.project,
        seen,
        hidden,
    )
    _ok(decide("merge", "s-1"))
    _establish(hidden)
    aliases = "SELECT content->'aliases_reviewed' FROM knowledge_nodes WHERE node_id = %s"
    assert world.run(aliases, seen) == [(["LTA"],)]


# ── discard ─────────────────────────────────────────────────────────────────


def _discard_a_tree(w: Documents, decide: Any) -> tuple[str, str]:
    """A scope and one beneath it, discarded; the document of each."""
    gone = _document(w, WILD, "own"), _document(w, f"{WILD}/step", "step")
    answer = _ok(decide("discard", WILD))
    assert answer["changed"] == {name: 2 * count for name, count in ALL.items()}
    return gone


def test_a_discard_hides_the_scope_and_everything_beneath(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    kept = _document(world, LOOKALIKE, "kept")
    gone = _discard_a_tree(world, decide)
    readers = (None, "s-1", WILD, f"{WILD}/step")
    assert {_found(http(scope), art) for scope in readers for art in gone} == {(False, 0)}
    text = _get(http(None), f"knowledge/graphs/{world.graph}/proposed") + _get(
        http(None), "k2/artifacts"
    )
    assert [art in text for art in (*gone, kept)] == [False, False, True]
    assert _found(http(LOOKALIKE), kept) == (True, 1)


def test_a_discard_deletes_nothing_and_a_merge_of_the_parent_leaves_it(
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    gone = _discard_a_tree(world, decide)
    kept = _document(world, OWN, "kept")
    assert _ok(decide("merge", "s-1", include_beneath=True))["changed"] == ALL
    tags = [set(_rows(world, art).values()) for art in (*gone, kept)]
    assert tags == [{("proposed", WILD)}, {("proposed", f"{WILD}/step")}, {("proposed", None)}]
    marked = world.run(
        "SELECT discard_event, count(*) FROM knowledge_nodes "
        "WHERE project_id = %s AND discard_event IS NOT NULL GROUP BY 1",
        world.project,
    )
    assert marked == [(_events(world)[0][0], 6)]


def test_a_shared_document_is_not_discarded_with_one_of_its_scopes(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    art = _document(world, SIBLING, "shared")
    assert world.ingest(OWN, "again", bytes_="shared") == art
    assert _ok(decide("discard", SIBLING))["changed"] == NONE
    assert _found(http(OWN), art) == (True, 1)


@pytest.mark.parametrize("second", [None, OWN, SIBLING])
def test_a_discarded_document_comes_back_for_who_ingests_it_again(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
    second: str | None,
) -> None:
    """The bytes are stored once per project: without this the upload succeeds
    and the document is missing from every answer."""
    art = _document(world, SIBLING, "doc")
    _ok(decide("discard", SIBLING))
    world.share(SIBLING, art)  # the end of a pass that was still running
    assert _found(http(SIBLING), art) == (False, 0)
    assert world.ingest(second, "again", bytes_="doc") == art
    assert _found(http(second), art) == (True, 1)
    assert set(_rows(world, art).values()) == {("proposed", second)}


def test_a_person_brings_a_discarded_row_back_by_establishing_it(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    art = _document(world, OWN, "doc")
    _ok(decide("discard", OWN))
    _establish(f"node-chunk-{art}-0")
    assert _found(http(None), art) == (True, 1)
    assert _ok(decide("discard", OWN))["changed"] == NONE


def _in_review(client: Any, w: Documents, art: str) -> bool:
    return art in _get(client, f"knowledge/graphs/{w.graph}/proposed")


def test_a_new_cut_of_a_discarded_document_stays_discarded(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    """A re-embed has no scope and may cut more chunks than are stored."""
    art = _document(world, OWN, "doc")
    event = _ok(decide("discard", OWN))["event_id"]
    world.embed(None, art, "zeolite IL-6 one", "zeolite IL-6 two")
    assert len(_rows(world, art)) == 8, "the second chunk and its edge were added"
    assert not _in_review(http(None), world, art)
    assert _found(http(OWN), art) == (False, 0)
    for table in ("nodes", "edges"):
        marks = f"SELECT DISTINCT discard_event FROM knowledge_{table} WHERE project_id = %s"
        assert world.run(marks, world.project) == [(event,)]
    assert world.ingest(None, "again", bytes_="doc") == art
    assert _found(http(None), art) == (True, 1)


def test_the_reindex_sweep_leaves_a_discarded_document(
    world: Documents,  # noqa: F811
    decide: Any,
    sync_pool: Any,  # noqa: F811
) -> None:
    from umrs.knowledge.embedding_metadata import select_stale_artifacts

    gone, kept = _document(world, OWN, "gone"), _document(world, SIBLING, "kept")
    _ok(decide("discard", OWN))
    conn = sync_pool.getconn()
    try:
        assert select_stale_artifacts(conn, "new-model", project_id=world.project) == [kept], gone
    finally:
        sync_pool.putconn(conn)


@pytest.mark.parametrize("elsewhere", [False, True])
def test_a_vouch_over_a_discarded_text_says_how_to_bring_it_back(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
    elsewhere: bool,
) -> None:
    """It named the review list, which does not show a discarded document."""

    def refusal() -> str:
        stored = stored_save_origins(_FetchPool(), world.project, "doc", world.graph)
        origins = asyncio.run(stored)
        return str(vouch_refusal(SessionSave({}, VOUCHED_ORIGIN, "alice", {}), origins))

    art = _document(world, OWN, "doc")
    world.run(
        "UPDATE knowledge_artifact_contributions SET origin_actor = 'agent' WHERE artifact_id = %s",
        art,
    )
    assert "already in the graph as proposed" in refusal()
    if elsewhere:  # the artifact is shared; its rows in this graph are not
        world.ingest(None, "other", graph="g-other", bytes_="doc")
    _ok(decide("discard", OWN))
    assert "without the vouch" in refusal()
    assert not _in_review(http(None), world, art)
    assert world.ingest(None, "again", bytes_="doc") == art  # the save without a vouch
    assert _in_review(http(None), world, art)
    assert "already in the graph as proposed" in refusal()


@pytest.mark.parametrize("action", ["merge", "discard"])
def test_a_tombstone_of_a_redaction_is_left_alone(
    world: Documents,  # noqa: F811
    decide: Any,
    action: str,
) -> None:
    """Without the exception every call would count it again."""
    art = _document(world, OWN, "erased")
    world.run(
        "UPDATE knowledge_nodes SET invalid_reason = 'redacted' WHERE project_id = %s",
        world.project,
    )
    world.run("UPDATE knowledge_artifacts SET status = 'redacted' WHERE artifact_id = %s", art)
    world.run("DELETE FROM knowledge_edges WHERE project_id = %s", world.project)
    rows = "SELECT to_jsonb(t) FROM knowledge_{} t WHERE project_id = %s ORDER BY 1"
    before = [world.run(rows.format(t), world.project) for t in ("artifacts", "nodes")]
    assert _ok(decide(action, OWN))["changed"] == NONE
    assert [world.run(rows.format(t), world.project) for t in ("artifacts", "nodes")] == before
    for table in ("nodes", "artifacts"):  # the fixture may not delete a tombstone
        world.run(
            "SELECT set_config('umrs.redacting', 'on', true); "
            f"DELETE FROM knowledge_{table} WHERE project_id = %s",
            world.project,
        )


# ── who decides ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("action", ["merge", "discard"])
@pytest.mark.parametrize("name", ["x-r4-actor", "x-umrs-actor", "x-r4-scope", "x-umrs-scope"])
def test_an_agent_and_a_work_level_decide_nothing(
    world: Documents,  # noqa: F811
    decide: Any,
    action: str,
    name: str,
) -> None:
    art = _document(world, OWN, "doc")
    refused = decide(action, OWN, headers={name: "agent"})
    assert (refused.status_code, _events(world)) == (403, [])
    assert set(_rows(world, art).values()) == {("proposed", OWN)}


@pytest.mark.parametrize("path", [OWN, "s-1", f"{OWN}/mine"])
def test_a_colleague_who_asks_for_a_token_does_not_decide(
    world: Documents,  # noqa: F811
    decide: Any,
    path: str,
) -> None:
    """Any member can be issued a token for any path of the project."""
    art = _document(world, OWN, "doc")
    assert _ok(decide("merge", f"{OWN}/other"))["changed"] == NONE  # alice asked first
    for action in ("merge", "discard"):
        refused = decide(action, path, user="bob")
        assert refused.status_code == 403 and "another user" in refused.text
    assert set(_rows(world, art).values()) == {("proposed", OWN)}


def _token(w: Documents, **claims: Any) -> str:
    known = {"user": "alice", "project": w.project, "path": OWN, "grants": (), "secret": _SECRET}
    return tokens.issue(**{**known, **claims})[0]


@pytest.mark.parametrize(
    ("claims", "status"),
    [
        ({"user": "bob"}, 403),
        ({"project": "site-b"}, 403),
        ({"secret": "other"}, 401),
        ({"now": 1_000}, 401),
    ],
)
def test_a_token_that_is_not_the_callers_own_is_refused(
    world: Documents,  # noqa: F811
    decide: Any,
    claims: dict[str, Any],
    status: int,
) -> None:
    refused = decide("discard", OWN, token=_token(world, **claims))
    assert refused.status_code == status, refused.text


def test_a_stopped_level_can_still_be_decided_about(
    http: Any,  # noqa: F811
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    """A level is revoked when it stops, before anybody reads its work."""
    _document(world, OWN, "doc")
    who = _who("alice", world.project)
    _ok(http(None).post("/umrs/scopes/revoke", json={"path": OWN}, headers=who))
    assert _ok(decide("merge", OWN))["changed"] == ALL


def test_a_discard_says_why(decide: Any) -> None:
    assert decide("discard", OWN, reason="  ").status_code == 422


def test_0179_names_the_owner_of_a_level_that_worked_before(
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    from umrs import migrations

    _job(world, "s-9/loop", "carol", "completed")
    _job(world, "s-9/later", "bob", "completed")
    sql = Path(migrations.__file__).parent / "0179_scope_decisions.sql"
    for _ in range(2):  # idempotent
        world.run(sql.read_text(encoding="utf-8"))
    assert decide("merge", "s-9/later", user="bob").status_code == 403
    assert decide("merge", "s-9/loop", user="carol").status_code == 200


# ── while others write ──────────────────────────────────────────────────────


def _job(w: Documents, path: str, user: str, status: str, age: int = 600, **spec: Any) -> None:
    """A job of the level; ``age``: the seconds since it changed last."""
    job = f"{w.project}-{path}"
    w.run(
        "INSERT INTO jobs (job_id, project_id, user_id, job_type, spec, idempotency_key, status, "
        "updated_at) VALUES (%s, %s, %s, 'workflow_run', %s, %s, %s, now() - %s * interval '1 s')",
        job,
        w.project,
        user,
        json.dumps({"scope_path": path, **spec}),
        job,
        status,
        age,
    )


def test_the_answer_says_how_many_jobs_may_still_write(
    world: Documents,  # noqa: F811
    decide: Any,
) -> None:
    for path, status in ((OWN, "running"), (STEP, "queued"), (f"{OWN}/x", "failed")):
        _job(world, path, "alice", status)
    _job(world, SIBLING, "alice", "running")
    assert _ok(decide("discard", OWN))["pending_jobs"] == 2
    late = _document(world, OWN, "late")
    assert _ok(decide("discard", OWN))["changed"] == ALL, late


@pytest.mark.parametrize(
    ("status", "age", "spec", "pending"),
    [
        ("completed", 5, {"ingest_results": True}, 1),
        ("completed", 600, {"ingest_results": True}, 0),
        ("completed", 5, {"ingest_results": False}, 0),
        ("completed", 5, {}, 0),
        ("failed", 5, {}, 1),
    ],
)
def test_a_run_that_just_ended_may_still_write(
    world: Documents,  # noqa: F811
    decide: Any,
    status: str,
    age: int,
    spec: dict[str, Any],
    pending: int,
) -> None:
    """The ingest of its outputs is queued, and the record of its failure
    written, only after the run's row says that it ended."""
    _job(world, OWN, "alice", status, age, **spec)
    assert _ok(decide("merge", OWN))["pending_jobs"] == pending


def test_a_job_that_ends_during_a_decision_is_announced(
    world: Documents,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What it wrote after the rows were changed is still under the scope."""
    from umrs.knowledge import scope_decisions as sd

    _job(world, OWN, "alice", "running")
    change = sd._change

    async def slow(*args: Any, **kw: Any) -> dict[str, int]:
        changed = await change(*args, **kw)
        world.run("UPDATE jobs SET status = 'completed' WHERE project_id = %s", world.project)
        return changed

    monkeypatch.setattr(sd, "_change", slow)
    level = sd.Level(world.project, OWN, "alice")
    assert asyncio.run(sd.merge_scope(_FetchPool(), level)).pending_jobs == 1


@pytest.mark.parametrize("act", ["merge", "discard"])
def test_a_decision_waits_for_a_writer_of_the_same_document(
    world: Documents,  # noqa: F811
    act: str,
) -> None:
    """A node's trigger locks its artifact (0178), so a decision takes the
    artifacts first too, also those that are not the scope's any more."""
    from umrs.knowledge.scope_decisions import Level, discard_scope, merge_scope
    from umrs.knowledge.scope_tagging import lock_document

    art = _document(world, OWN, "doc")
    # Only the nodes are still the scope's: the artifact itself was shared.
    world.run("UPDATE knowledge_artifacts SET scope_path = 's-1' WHERE artifact_id = %s", art)
    level = Level(world.project, OWN, "alice")

    async def go() -> dict[str, int]:
        async with _FetchPool().acquire() as writer:
            async with writer.transaction():
                await lock_document(writer, world.project, art)
                call = (
                    merge_scope(_FetchPool(), level)
                    if act == "merge"
                    else discard_scope(_FetchPool(), level, reason="no")
                )
                deciding = asyncio.create_task(call)
                await asyncio.sleep(0.4)
                assert not deciding.done()
                await writer.execute(
                    "UPDATE knowledge_nodes SET updated_at = now() WHERE project_id = $1",
                    world.project,
                )
            return (await deciding).changed

    assert asyncio.run(go()) == {**ALL, "artifacts": 0}
