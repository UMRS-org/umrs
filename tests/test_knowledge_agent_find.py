"""Agent graph reads ``find`` and ``node`` (ADR-085 D-1): compiler, caps,
cursor, access and, on the CI-shape Postgres, the statements themselves.

The compiler and route tests need no database. The ``_pg`` tests run on the
migrated ``umrs_test`` database (``POSTGRES_HOST``) and are skipped without
one; each seeds its own project and removes it.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fake_pg_pool import FakePool
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.knowledge_agent_find import router as agent_find_router
from umrs.knowledge import agent_find
from umrs.knowledge.agent_evidence import CLAIM_HISTORY_CAP_BYTES, HISTORY_LIMIT_MAX
from umrs.knowledge.agent_find import (
    FIND_CAP_BYTES,
    WHERE_MAX,
    FindError,
    FindQuery,
    GraphScope,
    Predicate,
    Related,
    bounded_read,
    compile_find,
    run_find,
)
from umrs.knowledge.agent_node import NODE_CAP_BYTES, node_page
from umrs.knowledge.agent_text import (
    OFFSET_MAX,
    TEXT_MAX,
    CursorError,
    clean_text,
    decode_cursor,
    encode_cursor,
    fit_items,
    json_size,
)
from umrs.knowledge.term_registry import bundled_snapshot
from umrs.knowledge.term_types import TypingContext
from umrs.scopes.visibility import ReadScope

_HOSTILE = "x'); DROP TABLE knowledge_nodes; --"
_CTX = TypingContext.from_snapshot(bundled_snapshot())
_SCOPE = GraphScope("p-unit", "g-unit", False)


def _db_url() -> str | None:
    host = os.environ.get("POSTGRES_HOST")
    if not host:
        return None
    return (
        f"postgresql://{os.environ.get('POSTGRES_USER', 'test')}:"
        f"{os.environ.get('POSTGRES_PASSWORD', 'test')}@{host}:"
        f"{os.environ.get('POSTGRES_PORT', '5432')}/{os.environ.get('POSTGRES_DB', 'umrs_test')}"
    )


needs_pg = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")


# ── compiler (no database) ─────────────────────────────────────────────────


def _plan(**fields: Any) -> Any:
    return compile_find(_CTX, _SCOPE, FindQuery(**fields))


def _refused(**fields: Any) -> str:
    with pytest.raises(FindError) as caught:
        _plan(**fields)
    return str(caught.value)


def test_attribute_name_with_sql_is_refused_and_never_echoed() -> None:
    message = _refused(where=(Predicate(_HOSTILE, "eq", 1),))
    assert "DROP" not in message
    assert "schema" in message


def test_jsonpath_as_attribute_is_refused_and_as_value_is_a_parameter() -> None:
    assert "schema" in _refused(where=(Predicate("$.**", "exists"),))
    plan = _plan(where=(Predicate("dcterms:title", "prefix", "$.** ? (@ == 1)"),))
    assert "$.**" not in plan.where_sql + plan.order_sql
    assert "@.key == $k && @.value starts with $v" in plan.where_sql
    assert json.loads(plan.params[-1]) == {"k": "dcterms:title", "v": "$.** ? (@ == 1)"}


def test_no_client_text_reaches_the_statement() -> None:
    plan = _plan(
        class_name="r4:Video",
        q=_HOSTILE,
        where=(
            Predicate("dcterms:title", "eq", _HOSTILE),
            Predicate("r4:cameraModel", "in", [_HOSTILE, "b"]),
            Predicate("r4:frameRate", "ge", 24),
        ),
        related=Related(_HOSTILE, _HOSTILE, "outgoing"),
        sort="-r4:frameRate",
    )
    statement = plan.where_sql + " " + plan.order_sql
    for fragment in ("DROP", "dcterms", "r4:", "--", "';"):
        assert fragment not in statement
    assert statement.count("$") >= len(plan.params)
    assert any(_HOSTILE.lower() in str(value).lower() for value in plan.params)


def test_sort_must_be_a_fixed_column_or_an_attribute_of_the_class() -> None:
    assert "schema" in _refused(sort="content_hash")
    assert "schema" in _refused(sort="-" + _HOSTILE)
    # frameRate belongs to Video only: a Dataset cannot be sorted on it.
    assert "class" in _refused(class_name="r4:Dataset", sort="r4:frameRate")
    assert "class" in _refused(class_name="r4:Dataset", cols=("r4:frameRate",))
    assert _plan(class_name="r4:Video", sort="-r4:cameraModel").order_sql.startswith("(n.attrs -> $")
    assert _plan(sort="-label").order_sql == "n.label DESC NULLS LAST, n.node_id"


def test_numeric_attribute_sort_uses_numeric_order() -> None:
    for attribute in ("r4:frameRate", "r4:frameCount"):
        for descending in (False, True):
            sort = f"{'-' if descending else ''}{attribute}"
            plan = _plan(class_name="r4:Video", sort=sort)
            direction = "DESC" if descending else "ASC"
            assert plan.order_sql == (
                "CASE WHEN jsonb_typeof(n.attrs -> $7::text) = 'number' "
                "THEN (n.attrs ->> $7::text)::numeric ELSE NULL END "
                f"{direction} NULLS LAST, n.node_id"
            )
            assert plan.params[-2:] == (["r4:Video"], attribute)
            assert attribute not in plan.order_sql


@pytest.mark.parametrize(
    ("predicates", "word"),
    [
        ([Predicate("dcterms:title", "eq", "t")] * 10_000, str(WHERE_MAX)),
        ([Predicate("r4:frameRate", "eq", "30")], "datatype"),
        ([Predicate("r4:frameRate", "eq", True)], "datatype"),
        ([Predicate("r4:frameRate", "eq", {"a": 1})], "datatype"),
        ([Predicate("dcterms:title", "eq", "x" * 501)], "datatype"),
        ([Predicate("dcterms:title", "in", ["a"] * 21)], "list"),
        ([Predicate("dcterms:title", "in", "abc")], "list"),
        ([Predicate("r4:verified", "lt", True)], "comparison"),
        ([Predicate("r4:metadata", "eq", "x")], "comparison"),
        ([Predicate("dcterms:title", "regex", "x")], "comparison"),
    ],
)
def test_where_terms_and_values_are_bounded_and_typed(
    predicates: list[Predicate], word: str
) -> None:
    assert word in _refused(where=tuple(predicates))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_find_where_rejects_non_finite_numeric_values(value: float) -> None:
    with pytest.raises(FindError, match="attribute's datatype"):
        _plan(
            class_name="r4:Video",
            where=[Predicate("r4:frameRate", "eq", value)],
        )


def test_class_filter_is_closure_expanded_and_unknown_classes_refused() -> None:
    plan = _plan(class_name="r4:Asset")
    classes = plan.params[5]
    assert plan.class_id == "r4:Asset"
    assert {"r4:Asset", "r4:Video", "r4:Image"} <= set(classes)
    assert "r4:Claim" not in classes
    assert "schema" in _refused(class_name="r4:NoSuchClass")
    assert "facets" in _refused(node_type="table")


def test_a_graph_without_a_seeded_registry_filters_on_facets_only() -> None:
    plan = compile_find(None, _SCOPE, FindQuery(node_type="concept", q="x"))
    assert "n.node_type = $6" in plan.where_sql
    with pytest.raises(FindError, match="no typed schema"):
        compile_find(None, _SCOPE, FindQuery(class_name="r4:Video"))


def test_find_status_filter_is_bound_and_cursor_bound() -> None:
    unfiltered = _plan()
    proposed = _plan(status="proposed")
    established = _plan(status="established")

    assert proposed.where_sql == f"{unfiltered.where_sql} AND n.status = $6"
    assert proposed.params == (*unfiltered.params, "proposed")
    assert established.where_sql == f"{unfiltered.where_sql} AND n.status = $6"
    assert established.params == (*unfiltered.params, "established")
    cursor = encode_cursor(20, proposed.digest)
    assert decode_cursor(cursor, proposed.digest) == 20
    with pytest.raises(CursorError):
        decode_cursor(cursor, established.digest)
    with pytest.raises(CursorError):
        decode_cursor(cursor, unfiltered.digest)
    assert "status" in _refused(status="not_stated")
    assert "status" in _refused(status=_HOSTILE)


def _assert_near_plan(plan: Any) -> None:
    fragments = (
        "cr.node_id = n.node_id OR co.node_id = n.node_id",
        "cr.project_id = $1",
        "co.project_id = cr.project_id AND co.s3_key = cr.derived_from_key",
        "cr.time_end_s IS NULL OR cr.time_end_s >=",
        "cr.time_start_s IS NULL OR cr.time_start_s <=",
        "(cr.bbox ->> 0)::double precision <",
        "(cr.bbox ->> 2)::double precision >",
        "(cr.bbox ->> 1)::double precision <",
        "(cr.bbox ->> 3)::double precision >",
    )
    assert all(fragment in plan.where_sql for fragment in fragments)


def _assert_near_page_and_count(conn: Any, plan: Any) -> None:
    rows, live, hidden = asyncio.run(agent_find.run_find(conn, plan, offset=0, limit=50))
    page, count = conn.calls
    assert rows == [{"node_id": "direct"}, {"node_id": "mirror"}]
    assert (live, hidden) == (2, 0)
    assert plan.where_sql in page[1] and plan.where_sql in count[1]
    assert page[2] == plan.params + (51, 0)
    assert count[2] == plan.params[: plan.where_count]
    assert "LIMIT 10001" in count[1]


def _assert_near_open_endpoints() -> None:
    cases = (
        ({"time_start_s": 10}, "cr.time_end_s IS NULL OR cr.time_end_s >="),
        ({"time_end_s": 20}, "cr.time_start_s IS NULL OR cr.time_start_s <="),
    )
    for near, fragment in cases:
        plan = _plan(near=near)
        assert "cr.time_start_s IS NOT NULL OR cr.time_end_s IS NOT NULL" in plan.where_sql
        assert fragment in plan.where_sql


def test_find_near_overlaps_time_and_bbox_regions() -> None:
    near = {
        "time_start_s": 10,
        "time_end_s": 20,
        "bbox": {"x": -5, "y": -2, "width": 4, "height": 6},
    }
    plan = _plan(class_name="r4:Video", near=near)
    _assert_near_plan(plan)

    class RecordingConn:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, tuple[Any, ...]]] = []

        async def fetch(self, sql: str, *params: Any) -> list[dict[str, str]]:
            self.calls.append(("page", sql, params))
            # The direct and mirror-linked rows are the two visible matches;
            # the other-project region is excluded by the SQL scope above.
            return [{"node_id": "direct"}, {"node_id": "mirror"}]

        async def fetchrow(self, sql: str, *params: Any) -> dict[str, int]:
            self.calls.append(("count", sql, params))
            return {"live": 2, "hidden": 0}

    conn = RecordingConn()
    _assert_near_page_and_count(conn, plan)
    _assert_near_open_endpoints()

    other = _plan(near={**near, "time_start_s": 11})
    cursor = encode_cursor(0, plan.digest)
    with pytest.raises(CursorError, match="another graph or query"):
        decode_cursor(cursor, other.digest)


@pytest.mark.parametrize(
    "near",
    [
        {},
        {"time_start_s": -1},
        {"time_end_s": -1},
        {"time_start_s": 2, "time_end_s": 1},
        {"time_start_s": float("nan")},
        {"time_end_s": float("inf")},
        {"time_start_s": True},
        {"bbox": {"x": 0, "y": 0, "width": 0, "height": 1}},
        {"bbox": {"x": 0, "y": 0, "width": 1, "height": -1}},
        {"bbox": {"x": 0, "y": 0, "width": float("nan"), "height": 1}},
        {"bbox": {"x": 0, "y": 0, "width": 1}},
        {"bbox": [0, 0, 1, 1]},
        {"unknown": 1},
        [],
    ],
)
def test_find_near_rejects_malformed_values(near: Any) -> None:
    with pytest.raises(FindError):
        _plan(near=near)


# ── text, caps, cursor (no database) ───────────────────────────────────────


def test_kg_text_loses_control_sequences_and_is_capped() -> None:
    raw = "\x1b[31mred\x1b[0m\x1b]0;title\x07 \u202egnp.exe\u200b\x00\r\nnext" + "x" * 400
    cleaned = clean_text(raw)
    assert cleaned.startswith("red gnp.exe next")
    assert len(cleaned) == TEXT_MAX and cleaned.endswith("\u2026")
    assert not any(ord(char) < 32 or char in "\u202e\u200b\x7f" for char in cleaned)
    assert clean_text("[31m not an escape") == "[31m not an escape"


def test_fit_items_keeps_a_valid_page_under_the_budget() -> None:
    items = [{"id": f"n{i}", "attrs": {"t": "x" * 100}} for i in range(10)]
    kept, consumed = fit_items(items, 400, lambda item: {"id": item["id"]})
    assert consumed == len(kept) and 0 < len(kept) < 10
    assert sum(json_size(item) + 1 for item in kept) <= 400
    # An item that fits in neither form is passed over, not a stuck page.
    kept, consumed = fit_items([{"id": "x" * 500}, {"id": "ok"}], 60, lambda i: i)
    assert (kept, consumed) == ([{"id": "ok"}], 2)


def test_a_cursor_belongs_to_one_graph_and_one_query() -> None:
    here = _plan(class_name="r4:Video")
    other_graph = compile_find(
        _CTX, GraphScope("p-unit", "g-other", False), FindQuery(class_name="r4:Video")
    )
    other_query = _plan(class_name="r4:Image")
    cursor = encode_cursor(20, here.digest)
    assert decode_cursor(cursor, here.digest) == 20
    assert decode_cursor(None, here.digest) == 0
    for plan in (other_graph, other_query):
        with pytest.raises(CursorError, match="another graph or query"):
            decode_cursor(cursor, plan.digest)


@pytest.mark.parametrize(
    "cursor",
    [
        "not-base64!",
        "e30",  # {}
        encode_cursor(OFFSET_MAX + 1, "d"),
        encode_cursor(-1, "d"),
        "x" * 500,
    ],
)
def test_a_malformed_or_too_deep_cursor_is_refused(cursor: str) -> None:
    with pytest.raises(CursorError):
        decode_cursor(cursor, "d")


# ── routes: access and request bounds (no database) ────────────────────────


def graph_row(graph_id: str, project_id: str, **overrides: Any) -> dict[str, Any]:
    row = {
        "graph_id": graph_id,
        "name": f"name-{graph_id}",
        "description": "",
        "owner_id": "alice",
        "project_id": project_id,
        "kind": "research",
        "status": "active",
        "ontology_id": None,
        "ontology_version": None,
        "provenance": {},
        "access": [],
        "created_at": None,
        "updated_at": None,
    }
    row.update(overrides)
    return row


class _NoPool:
    """A knowledge pool no test in this group may reach."""

    def acquire(self) -> Any:
        raise AssertionError("the database was reached")


class _NoSqlConnection:
    def __init__(self) -> None:
        self.statements: list[str] = []

    @asynccontextmanager
    async def transaction(self, *, readonly: bool = False) -> Any:
        del readonly
        yield self

    async def execute(self, sql: str, *params: Any) -> str:
        del params
        self.statements.append(sql)
        raise AssertionError("near refusal must happen before SQL")


class _NoSqlPool:
    def __init__(self) -> None:
        self.connection = _NoSqlConnection()

    @asynccontextmanager
    async def acquire(self) -> Any:
        yield self.connection


def make_client(script: list[Any], monkeypatch: Any, pool: Any = None) -> TestClient:
    app = FastAPI()
    app.include_router(agent_find_router)
    app.state.umrs_db_pool = FakePool(script)
    knowledge_pool = pool or _NoPool()

    async def fake_knowledge_pool(_request: Any) -> Any:
        return knowledge_pool

    monkeypatch.setattr("umrs.api.knowledge_agent_find._knowledge_pool", fake_knowledge_pool)
    return TestClient(app)


def _three_reads(client: TestClient, graph: str, headers: dict[str, str]) -> list[Any]:
    base = f"/umrs/knowledge/graphs/{graph}"
    return [
        client.post(f"{base}/find", json={}, headers=headers),
        client.get(f"{base}/nodes/n1", headers=headers),
        client.get(f"{base}/path", params={"a": "n1", "b": "n2"}, headers=headers),
    ]


def test_unknown_and_unreadable_graphs_answer_the_same(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    headers = {"X-Project-ID": "p-mine"}
    unknown = _three_reads(make_client([None] * 12, monkeypatch), "g-x", headers)
    foreign_script = [graph_row("g-x", "p-other"), None, None, None] * 3
    foreign = _three_reads(make_client(foreign_script, monkeypatch), "g-x", headers)
    for missing, denied in zip(unknown, foreign, strict=True):
        assert missing.status_code == denied.status_code == 404
        assert missing.json() == denied.json() == {"detail": "Graph not found"}
        assert denied.headers["x-platform-error-code"] == "knowledgegraphs.not_found"


def test_anonymous_and_forged_callers_are_refused_before_any_lookup(
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    forged = {
        "X-User-ID": "mallory",
        "X-Verified-Project-ID": "p-mine",
        "X-Verified-Is-Admin": "true",
        "X-Verified-HMAC": "0" * 64,
    }
    for headers in ({}, {"X-Project-ID": "p-mine"}, forged):
        client = make_client([graph_row("g-x", "p-mine")] * 3, monkeypatch)
        for response in _three_reads(client, "g-x", headers):
            assert response.status_code == 401
        # The registry was never asked: existence cannot leak to them.
        assert client.app.state.umrs_db_pool.record == []


def test_node_evidence_history_is_bounded_and_scoped(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    client = make_client([graph_row("g-x", "p-mine")] * 8, monkeypatch)
    headers = {"X-Project-ID": "p-mine"}
    url = "/umrs/knowledge/graphs/g-x/nodes/node-current/evidence"
    reads: list[tuple[GraphScope, str, int, int]] = []
    bounded_reads = 0

    def row(number: int, lifecycle: str) -> dict[str, Any]:
        return {
            "claim_id": f"claim-{number}",
            "node_id": f"node-{number}",
            "project_id": "p-mine",
            "graph_id": "g-x",
            "lifecycle": lifecycle,
            "statement": f"statement {number}",
            "superseded_by": "claim-current" if lifecycle == "superseded" else None,
            "revision_of": f"claim-{number + 1}" if lifecycle == "superseded" else None,
            "valid_from": f"2024-0{number}-01",
            "valid_to": "2024-03-01" if lifecycle == "superseded" else None,
            "evidence_refs": [f"evidence-{number}"],
            "content": {"evidence": [f"fragment {number}"]},
            "created_at": f"2024-0{number}-02",
        }

    history = [row(3, "current"), row(2, "superseded"), row(1, "superseded")]
    oversized_history = [
        {**row(number, "current"), "statement": "x" * 20_000}
        for number in range(12)
    ]

    @asynccontextmanager
    async def fake_bounded_read(_pool: Any) -> Any:
        nonlocal bounded_reads
        bounded_reads += 1
        yield object()

    async def fake_history(
        _conn: Any,
        scope: GraphScope,
        node_id: str,
        *,
        offset: int,
        limit: int,
    ) -> list[dict[str, Any]] | None:
        reads.append((scope, node_id, offset, limit))
        if node_id in {"node-unknown", "node-foreign"}:
            return None
        rows = oversized_history if node_id == "node-large" else history
        return rows[offset : offset + limit + 1]

    monkeypatch.setattr("umrs.api.knowledge_agent_find.bounded_read", fake_bounded_read)
    monkeypatch.setattr("umrs.api.knowledge_agent_find.read_claim_history", fake_history)

    def assert_page(response: Any) -> dict[str, Any]:
        assert response.status_code == 200, response.text
        payload = response.json()
        assert len(response.content) <= CLAIM_HISTORY_CAP_BYTES
        assert (payload["offset"], payload["limit"], payload["shown"]) == (0, 2, 2)
        assert (payload["more"], payload["next_cursor"]) == (True, "2")
        assert "next_offset" not in payload
        assert [claim["claim_id"] for claim in payload["claims"]] == ["claim-3", "claim-2"]
        return payload

    def assert_current(claim: dict[str, Any]) -> None:
        assert (claim["lifecycle"], claim["status"]) == ("current", "current")
        assert "valid_from" not in claim and "valid_to" not in claim
        assert (claim["superseded_by"], claim["revision_of"]) == (None, None)
        assert claim["evidence_refs"] == ["evidence-3"]
        assert claim["evidence"] == ["fragment 3"]

    def assert_superseded(claim: dict[str, Any]) -> None:
        assert claim["lifecycle"] == claim["status"] == "superseded"
        assert claim["superseded_by"] == "claim-current"
        assert claim["revision_of"] == "claim-3"
        assert "valid_from" not in claim and "valid_to" not in claim
        assert claim["evidence_refs"] == ["evidence-2"]
        assert claim["evidence"] == ["fragment 2"]

    def assert_following(next_cursor: str) -> None:
        following = client.get(url, params={"offset": next_cursor, "limit": 2}, headers=headers)
        assert following.status_code == 200, following.text
        assert [claim["claim_id"] for claim in following.json()["claims"]] == ["claim-1"]
        assert following.json()["next_cursor"] is None
        assert reads == [
            (GraphScope("p-mine", "g-x", False), "node-current", 0, 2),
            (GraphScope("p-mine", "g-x", False), "node-current", 2, 2),
        ]
        assert bounded_reads == 2

    def assert_invalid_pagination() -> None:
        for params in (
            {"limit": 0},
            {"limit": HISTORY_LIMIT_MAX + 1},
            {"offset": -1},
            {"offset": OFFSET_MAX + 1},
            {"offset": "bad"},
        ):
            assert client.get(url, params=params, headers=headers).status_code == 422
        assert bounded_reads == 2

    def assert_missing_nodes() -> None:
        missing = client.get(url.replace("node-current", "node-unknown"), headers=headers)
        foreign = client.get(url.replace("node-current", "node-foreign"), headers=headers)
        assert missing.status_code == foreign.status_code == 404
        assert missing.json() == foreign.json() == {"detail": "Node not found in this graph"}
        assert missing.headers["x-platform-error-code"] == "knowledgegraphs.not_found"
        assert foreign.headers["x-platform-error-code"] == "knowledgegraphs.not_found"

    def assert_cap_first(response: Any) -> dict[str, Any]:
        assert response.status_code == 200, response.text
        page = response.json()
        assert len(response.content) <= CLAIM_HISTORY_CAP_BYTES
        assert page["limit"] == HISTORY_LIMIT_MAX
        assert 0 < page["shown"] < len(oversized_history)
        assert page["more"] is True
        assert page["next_cursor"] == str(page["shown"])
        return page

    def assert_cap_following(response: Any, page: dict[str, Any]) -> None:
        assert response.status_code == 200, response.text
        assert len(response.content) <= CLAIM_HISTORY_CAP_BYTES
        expected = [row["claim_id"] for row in oversized_history[page["shown"] :]]
        assert [claim["claim_id"] for claim in response.json()["claims"]] == expected
        assert response.json()["next_cursor"] is None
        assert bounded_reads == 6

    def assert_cap_page() -> None:
        large_url = url.replace("node-current", "node-large")
        first = client.get(
            large_url, params={"limit": HISTORY_LIMIT_MAX}, headers=headers
        )
        page = assert_cap_first(first)
        following = client.get(
            large_url,
            params={"offset": page["next_cursor"], "limit": HISTORY_LIMIT_MAX},
            headers=headers,
        )
        assert_cap_following(following, page)

    def assert_node_unchanged() -> None:
        node_row = {
            "node_id": "node-1",
            "label": "Node one",
            "node_type": "concept",
            "node_class": None,
            "status": "current",
            "attrs": {},
            "content": {},
            "invalidated_at": None,
            "invalid_reason": None,
            "created_at": None,
            "updated_at": None,
            "scope_path": None,
        }

        class NodeConnection:
            @asynccontextmanager
            async def transaction(self, *, readonly: bool = False) -> Any:
                assert readonly
                yield self

            async def execute(self, sql: str, *_params: Any) -> str:
                assert sql.lstrip().upper().startswith("SELECT")
                return "OK"

            async def fetchrow(self, sql: str, *_params: Any) -> Any:
                assert sql.lstrip().upper().startswith("SELECT")
                return node_row if "knowledge_nodes" in sql else None

            async def fetch(self, sql: str, *_params: Any) -> list[Any]:
                assert sql.lstrip().upper().startswith(("SELECT", "WITH"))
                return []

            async def fetchval(self, sql: str, *_params: Any) -> Any:
                assert sql.lstrip().upper().startswith("SELECT")
                return False

        class NodePool:
            @asynccontextmanager
            async def acquire(self) -> Any:
                yield NodeConnection()

        monkeypatch.setattr("umrs.api.knowledge_agent_find.bounded_read", bounded_read)
        node_client = make_client(
            [graph_row("g-x", "p-mine")], monkeypatch, pool=NodePool()
        )
        original = node_client.get(
            "/umrs/knowledge/graphs/g-x/nodes/node-1", headers=headers
        )
        assert original.status_code == 200, original.text
        assert original.json() == node_page(
            GraphScope("p-mine", "g-x", False), node_row, [], None
        )

    first = client.get(url, params={"limit": 2}, headers=headers)
    page = assert_page(first)
    assert_current(page["claims"][0])
    assert_superseded(page["claims"][1])
    assert_following(page["next_cursor"])
    assert_invalid_pagination()
    assert_missing_nodes()
    assert_cap_page()
    assert_node_unchanged()


def test_find_include_invalidated_requires_reviewer_scope(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    client = make_client([graph_row("g-x", "p-mine")] * 2, monkeypatch)
    readable = GraphScope("p-mine", "g-x", False)
    reviewed = GraphScope("p-mine", "g-x", False, ReadScope(everything=True, review=True))
    calls: list[tuple[str, GraphScope]] = []

    def fake_review(request: Any, scope: GraphScope) -> GraphScope:
        assert request.headers["X-Project-ID"] == "p-mine"
        calls.append(("review", scope))
        return reviewed

    async def fake_find(pool: Any, scope: GraphScope, body: Any) -> dict[str, Any]:
        assert isinstance(pool, _NoPool)
        calls.append(("find", scope))
        return {"include_invalidated": body.include_invalidated}

    monkeypatch.setattr("umrs.api.knowledge_agent_find._review", fake_review)
    monkeypatch.setattr("umrs.api.knowledge_agent_find._find", fake_find)
    headers = {"X-Project-ID": "p-mine"}
    url = "/umrs/knowledge/graphs/g-x/find"

    response = client.post(url, json={"include_invalidated": True}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"include_invalidated": True}
    assert calls == [("review", readable), ("find", reviewed)]

    calls.clear()
    response = client.post(url, json={"include_invalidated": False}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"include_invalidated": False}
    assert calls == [("find", readable)]


def _route_compiler(monkeypatch: Any) -> tuple[TestClient, list[Any]]:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    client = make_client([graph_row("g-x", "p-mine")] * 2, monkeypatch)
    plans: list[Any] = []

    async def fake_typing_context(_conn: Any, _scope: GraphScope) -> TypingContext:
        return _CTX

    @asynccontextmanager
    async def fake_read(_pool: Any) -> Any:
        yield object()

    async def fake_run(_conn: Any, plan: Any, *, offset: int, limit: int) -> tuple[list[Any], int, int]:
        plans.append(plan)
        return [], 0, 0

    monkeypatch.setattr("umrs.api.knowledge_agent_find.typing_context", fake_typing_context)
    monkeypatch.setattr("umrs.api.knowledge_agent_find.bounded_read", fake_read)
    monkeypatch.setattr("umrs.api.knowledge_agent_find.run_find", fake_run)
    return client, plans


def test_find_near_request_reaches_compiler_and_omission_is_unchanged(monkeypatch: Any) -> None:
    client, plans = _route_compiler(monkeypatch)
    headers = {"X-Project-ID": "p-mine"}
    url = "/umrs/knowledge/graphs/g-x/find"
    near = {"time_start_s": 1, "bbox": {"x": -2, "y": 0, "width": 3, "height": 4}}
    with_near = client.post(url, json={"class": "r4:Video", "near": near}, headers=headers)
    without_near = client.post(url, json={"class": "r4:Video"}, headers=headers)
    assert (with_near.status_code, without_near.status_code) == (200, 200)
    assert ("catalog_regions" in plans[0].where_sql, "catalog_regions" in plans[1].where_sql) == (
        True,
        False,
    )


def test_find_status_request_reaches_compiler_and_omission_is_unchanged(
    monkeypatch: Any,
) -> None:
    client, plans = _route_compiler(monkeypatch)
    url = "/umrs/knowledge/graphs/g-x/find"
    headers = {"X-Project-ID": "p-mine"}

    response = client.post(url, json={"status": "proposed"}, headers=headers)
    assert response.status_code == 200, response.text
    response = client.post(url, json={}, headers=headers)
    assert response.status_code == 200, response.text
    assert client.post(url, json={"status": "not_stated"}, headers=headers).status_code == 422

    assert plans[0].params[-1] == "proposed"
    assert "n.status = $6" in plans[0].where_sql
    unfiltered = compile_find(
        _CTX, GraphScope("p-mine", "g-x", False), FindQuery()
    )
    assert plans[1].where_sql == unfiltered.where_sql
    assert plans[1].params == unfiltered.params
    assert plans[1].digest == unfiltered.digest


def test_find_near_bad_values_are_typed_before_find_sql(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    pool = _NoSqlPool()
    client = make_client([graph_row("g-x", "p-mine")], monkeypatch, pool=pool)
    response = client.post(
        "/umrs/knowledge/graphs/g-x/find",
        json={"near": {"time_start_s": -1}},
        headers={"X-Project-ID": "p-mine"},
    )
    assert response.status_code == 400
    assert response.headers["x-platform-error-code"] == "knowledgegraphs.bad_request"
    assert pool.connection.statements == []


def test_find_near_wrong_shape_is_a_request_422_before_sql(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    pool = _NoSqlPool()
    client = make_client([], monkeypatch, pool=pool)
    for near in (["not", "an", "object"], {"unknown": 1}):
        response = client.post(
            "/umrs/knowledge/graphs/g-x/find",
            json={"near": near},
            headers={"X-Project-ID": "p-mine"},
        )
        assert response.status_code == 422
    assert pool.connection.statements == []


def test_request_bounds_are_refused_before_the_database(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    client = make_client([graph_row("g-x", "p-mine")] * 20, monkeypatch)
    headers = {"X-Project-ID": "p-mine"}
    base = "/umrs/knowledge/graphs/g-x"
    term = {"attribute": "dcterms:title", "op": "eq", "value": "t"}
    bodies = [
        {"limit": 10**9},
        {"limit": 0},
        {"where": [term] * 10_000},
        {"cols": ["dcterms:title"] * 9},
        {"cursor": "x" * 201},
        {"sql": "SELECT 1"},
        {"where": [{**term, "op": "regex"}]},
        {"where": [{**term, "path": "$.**"}]},
    ]
    for body in bodies:
        assert client.post(f"{base}/find", json=body, headers=headers).status_code == 422
    for params in (
        {"a": "n1", "b": "n2", "max_depth": 5},
        {"a": "n1", "b": "n2", "max_depth": 10**9},
        {"a": "n1", "b": "n2", "direction": "sideways"},
        {"a": "n1"},
        {"a": "n" * 257, "b": "n2"},
    ):
        assert client.get(f"{base}/path", params=params, headers=headers).status_code == 422
    too_many = ",".join(f"r{i}" for i in range(9))
    refused = client.get(f"{base}/nodes/n1", params={"rels": too_many}, headers=headers)
    assert refused.status_code == 400
    assert refused.headers["x-platform-error-code"] == "knowledgegraphs.bad_request"


def test_the_routes_never_mint_a_default_graph(monkeypatch: Any) -> None:
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    client = make_client([None] * 12, monkeypatch)
    _three_reads(client, "g-missing", {"X-Project-ID": "p-mine"})
    statements = [sql for sql, _params in client.app.state.umrs_db_pool.record]
    assert statements
    assert all(sql.lstrip().upper().startswith("SELECT") for sql in statements)


# ── Postgres harness ───────────────────────────────────────────────────────


class ConnectPool:
    """``pool.acquire()`` over one fresh connection per use: TestClient runs
    every request on its own event loop, which a real pool cannot cross."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    @asynccontextmanager
    async def acquire(self) -> Any:
        import asyncpg

        conn = await asyncpg.connect(self._dsn)
        try:
            for typename in ("json", "jsonb"):
                await conn.set_type_codec(
                    typename, encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
                )
            yield conn
        finally:
            await conn.close()


_NODE_SQL = (
    "INSERT INTO knowledge_nodes (node_id, project_id, graph_id, label, node_type, "
    "node_class, attrs, content, content_hash, status, invalidated_at, invalid_reason) "
    "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'h', $9, "
    "CASE WHEN $10 THEN now() END, CASE WHEN $10 THEN 'superseded' END)"
)
_EDGE_SQL = (
    "INSERT INTO knowledge_edges (edge_id, project_id, graph_id, source_id, target_id, "
    "relation_type, relation_class, status) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)"
)


class Seeded:
    """One project with two graphs, written straight into the tables."""

    def __init__(self) -> None:
        tag = uuid.uuid4().hex[:10]
        self.tag = tag
        self.project = f"p-find-{tag}"
        self.graph = f"g-find-{tag}"
        self.other_graph = f"g-other-{tag}"
        self.pool = ConnectPool(_db_url() or "")
        self.headers = {"X-Project-ID": self.project}

    def nid(self, name: str) -> str:
        return f"{name}-{self.tag}"

    def run(self, work: Any) -> Any:
        async def go() -> Any:
            async with self.pool.acquire() as conn:
                return await work(conn)

        return asyncio.run(go())

    def node(self, name: str, node_class: str | None, **fields: Any) -> tuple[Any, ...]:
        return (
            self.nid(name),
            self.project,
            fields.get("graph", self.graph),
            fields.get("label", name),
            fields.get("node_type", "entity"),
            node_class,
            fields.get("attrs", {}),
            fields.get("content", {}),
            fields.get("status", "established"),
            fields.get("invalidated", False),
        )

    def edge(self, name: str, source: str, target: str, rel: str, **fields: Any) -> Any:
        return (
            self.nid(name),
            self.project,
            fields.get("graph", self.graph),
            self.nid(source),
            self.nid(target),
            rel.split(":")[-1],
            rel if ":" in rel else None,
            fields.get("status", "established"),
        )

    def insert(self, nodes: list[Any], edges: list[Any]) -> None:
        async def work(conn: Any) -> None:
            await conn.executemany(_NODE_SQL, nodes)
            await conn.executemany(_EDGE_SQL, edges)

        self.run(work)

    def remove(self) -> None:
        async def work(conn: Any) -> None:
            await conn.execute(
                "DELETE FROM catalog_regions WHERE project_id = ANY($1::text[])",
                [self.project, f"{self.project}-other"],
            )
            await conn.execute("DELETE FROM catalog_objects WHERE project_id = $1", self.project)
            for table in ("knowledge_edges", "knowledge_nodes"):
                await conn.execute(f"DELETE FROM {table} WHERE project_id = $1", self.project)

        self.run(work)

    def client(self, monkeypatch: Any, graph: str | None = None) -> TestClient:
        monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
        row = graph_row(graph or self.graph, self.project)
        return make_client([row] * 200, monkeypatch, self.pool)

    def find(self, client: TestClient, graph: str | None = None, **body: Any) -> Any:
        return client.post(
            f"/umrs/knowledge/graphs/{graph or self.graph}/find",
            json=body,
            headers=self.headers,
        )

    def ids(self, response: Any) -> list[str]:
        assert response.status_code == 200, response.text
        suffix = f"-{self.tag}"
        return [row["id"].removesuffix(suffix) for row in response.json()["rows"]]


_ANSI_LABEL = "\x1b[31mAlert\x1b[0m \u202eimage\x07 " + "y" * 300


def _find_nodes(seed: Seeded) -> list[Any]:
    video = "r4:Video"
    return [
        seed.node(
            "v1",
            video,
            label="Alpha video",
            attrs={"r4:frameRate": 30, "r4:cameraModel": "cam-A", "dcterms:title": "alpha run"},
        ),
        seed.node(
            "v2",
            video,
            label="Beta video",
            status="proposed",
            attrs={"r4:frameRate": 60, "r4:cameraModel": "cam-B", "r4:verified": True},
        ),
        seed.node(
            "v3",
            video,
            label="Old video",
            invalidated=True,
            attrs={"r4:frameRate": 24, "r4:cameraModel": "cam-A"},
        ),
        seed.node(
            "i1",
            "r4:Image",
            label=_ANSI_LABEL,
            attrs={"r4:pixelSize": 0.5, "dcterms:title": _HOSTILE, "r4:frameRate": "fast"},
            content={
                "evidence": [
                    {"source": "s3://b/k", "text": "\x1b[2Jwipe " + "e" * 400},
                    "second",
                    "third",
                    "fourth",
                ]
            },
        ),
        seed.node("d1", "r4:Dataset", label="Dataset one"),
        seed.node("c1", None, label="Legacy concept", node_type="concept"),
        seed.node(
            "o1",
            video,
            graph=seed.other_graph,
            label="Other graph video",
            attrs={"r4:frameRate": 30, "r4:cameraModel": "cam-A"},
        ),
    ]


def _find_edges(seed: Seeded) -> list[Any]:
    return [
        seed.edge("e1", "v1", "d1", "r4:derivedFrom"),
        seed.edge("e2", "v2", "d1", "r4:derivedFrom", status="proposed"),
        seed.edge("e3", "i1", "v1", "r4:partOf"),
        seed.edge("e4", "d1", "c1", "mentions"),
        # An edge of this graph that points into another graph's node.
        seed.edge("e5", "v1", "o1", "r4:derivedFrom"),
    ]


@pytest.fixture
def seeded() -> Iterator[Seeded]:
    seed = Seeded()
    seed.insert(_find_nodes(seed), _find_edges(seed))
    agent_find._SNAPSHOTS._entries.clear()
    try:
        yield seed
    finally:
        seed.remove()


# ── find on Postgres ───────────────────────────────────────────────────────


def _where(attribute: str, op: str, value: Any = None) -> dict[str, Any]:
    return {"where": [{"attribute": attribute, "op": op, "value": value}]}


_VIDEOS = {"class": "r4:Video"}
# (request body, the node names it finds, in order)
_FIND_CASES: list[tuple[dict[str, Any], list[str]]] = [
    # The closure: datasets, videos and images are assets; the other graph's
    # video and the invalidated one are not shown.
    ({"class": "r4:Asset"}, ["d1", "i1", "v1", "v2"]),
    (_VIDEOS, ["v1", "v2"]),
    ({"class": "video"}, ["v1", "v2"]),  # an alias of the class
    (_where("r4:frameRate", "eq", 30), ["v1"]),
    (_where("r4:frameRate", "ge", 30), ["v1", "v2"]),
    (_where("r4:frameRate", "lt", 60), ["v1"]),
    (_where("r4:frameRate", "ne", 30), ["v2"]),
    (_where("r4:frameRate", "in", [24, 60]), ["v2"]),
    (_where("r4:pixelSize", "exists"), ["i1"]),
    (_where("r4:cameraModel", "prefix", "cam-"), ["v1", "v2"]),
    (_where("r4:verified", "eq", True), ["v2"]),
    # r4's emulation sends {attribute, name, value}: accepted as written.
    ({"where": [{"attribute": "r4:cameraModel", "name": "eq", "value": "cam-B"}]}, ["v2"]),
    ({"q": "VIDEO"}, ["v1", "v2"]),
    ({"node_type": "concept"}, ["c1"]),
    ({**_VIDEOS, "sort": "-r4:frameRate"}, ["v2", "v1"]),
    ({**_VIDEOS, "sort": "-label"}, ["v2", "v1"]),
    ({**_VIDEOS, "include_invalidated": True}, ["v1", "v2", "v3"]),
    # Hostile text as a *value* is compared, never executed: it finds the
    # row that stores exactly that title.
    (_where("dcterms:title", "eq", _HOSTILE), ["i1"]),
    (_where("dcterms:title", "prefix", "$.**"), []),
    ({"q": _HOSTILE}, []),
    # i1 stores the text "fast" under r4:frameRate: no match, not an error.
    (_where("r4:frameRate", "gt", 1), ["v1", "v2"]),
    ({"related": {"node": "@d1", "rel": "r4:derivedFrom", "direction": "outgoing"}}, ["v1", "v2"]),
    ({"related": {"node": "@d1", "rel": "r4:derivedFrom", "direction": "incoming"}}, []),
    ({"related": {"node": "@d1", "rel": "derivedFrom"}}, ["v1", "v2"]),
    ({"related": {"node": "@c1"}}, ["d1"]),
    # v1 has an edge into another graph's node: that relates nothing here.
    ({"related": {"node": "@o1"}}, []),
    ({}, ["c1", "d1", "i1", "v1", "v2"]),
]


def _named(seed: Seeded, body: dict[str, Any]) -> dict[str, Any]:
    """``body`` with ``@name`` in ``related.node`` made the seeded node id."""
    related = body.get("related")
    if related is None:
        return body
    return {**body, "related": {**related, "node": seed.nid(related["node"][1:])}}


@needs_pg
def test_find_filters_sorts_and_relates_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    got = [seeded.ids(seeded.find(client, **_named(seeded, body))) for body, _ in _FIND_CASES]
    assert got == [expected for _, expected in _FIND_CASES]


@needs_pg
def test_numeric_attribute_sort_orders_values_and_cursor_pages_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    seeded.insert(
        [
            seeded.node("n2", "r4:Video", attrs={"r4:frameRate": 2}),
            seeded.node("n10", "r4:Video", attrs={"r4:frameRate": 10}),
        ],
        [],
    )
    client = seeded.client(monkeypatch)
    body = {"class": "r4:Asset", "sort": "r4:frameRate", "limit": 1}
    # d1 has no frameRate and i1 has legacy text: both sort last without a cast error.
    ascending = _walk_pages(seeded, client, body)
    descending = _walk_pages(seeded, client, {**body, "sort": "-r4:frameRate"})
    assert ascending["ids"] == ["n2", "n10", "v1", "v2", "d1", "i1"]
    assert descending["ids"] == ["v2", "v1", "n10", "n2", "d1", "i1"]


async def _seed_near_regions(conn: Any, seed: Seeded) -> None:
    mirror_key = f"projects/{seed.project}/near-mirror"
    await conn.execute(
        "INSERT INTO catalog_objects (project_id, s3_key, node_id) VALUES ($1, $2, $3)",
        seed.project,
        mirror_key,
        seed.nid("v2"),
    )
    statement = (
        "INSERT INTO catalog_regions (region_id, project_id, node_id, content_sha256, "
        "region_kind, region_index, time_start_s, time_end_s, bbox, derived_from_key) "
        "VALUES ($1, $2, $3, $4, 'media', $5, $6, $7, $8::jsonb, $9)"
    )

    async def region(
        name: str,
        node: str | None,
        start: float | None,
        end: float | None,
        bbox: list[float] | None,
        *,
        project: str | None = None,
        source: str | None = None,
    ) -> None:
        await conn.execute(
            statement,
            f"{seed.project}-{name}",
            project or seed.project,
            seed.nid(node) if node else None,
            f"sha-{name}",
            len(name),
            start,
            end,
            bbox,
            source,
        )

    await region("direct", "v1", 0, 10, [0, 0, 10, 10])
    await region("mirror", None, 20, 30, [20, 20, 30, 30], source=mirror_key)
    await region("open-start", "v1", None, 10, [40, 40, 50, 50])
    await region("open-end", "v1", 20, None, [60, 60, 70, 70])
    await region("no-time", "v1", None, None, [80, 80, 90, 90])
    await region("no-geometry", "v1", 0, 100, None)
    await region(
        "other-project",
        "v1",
        0,
        100,
        [90, 90, 100, 100],
        project=f"{seed.project}-other",
    )


def _near_read(seed: Seeded, near: dict[str, Any]) -> tuple[list[str], int, int]:
    async def go(conn: Any) -> tuple[list[str], int, int]:
        scope = GraphScope(seed.project, seed.graph, False)
        plan = compile_find(_CTX, scope, FindQuery(class_name="r4:Video", near=near))
        rows, live, hidden = await run_find(conn, plan, offset=0, limit=50)
        return [row["node_id"] for row in rows], live, hidden

    return seed.run(go)


@needs_pg
def test_find_near_overlaps_regions_pg(seeded: Seeded) -> None:
    seeded.run(lambda conn: _seed_near_regions(conn, seeded))
    direct = {"time_start_s": 5, "time_end_s": 5, "bbox": {"x": 5, "y": 5, "width": 1, "height": 1}}
    inclusive = {"time_start_s": 10, "time_end_s": 10, "bbox": {"x": 5, "y": 5, "width": 1, "height": 1}}
    mirror = {"time_start_s": 25, "time_end_s": 25, "bbox": {"x": 25, "y": 25, "width": 1, "height": 1}}
    open_start = {"time_start_s": 5, "time_end_s": 5, "bbox": {"x": 45, "y": 45, "width": 1, "height": 1}}
    open_end = {"time_start_s": 25, "time_end_s": 25, "bbox": {"x": 65, "y": 65, "width": 1, "height": 1}}
    touching = {"bbox": {"x": 10, "y": 0, "width": 1, "height": 1}}
    other_project = {"bbox": {"x": 95, "y": 95, "width": 1, "height": 1}}
    no_time = {"time_start_s": 5, "time_end_s": 5, "bbox": {"x": 85, "y": 85, "width": 1, "height": 1}}
    cases = (
        (direct, ["v1"]),
        (inclusive, ["v1"]),
        (mirror, ["v2"]),
        (open_start, ["v1"]),
        (open_end, ["v1"]),
        (touching, []),
        (other_project, []),
        (no_time, []),
    )
    for near, expected in cases:
        rows, live, hidden = _near_read(seeded, near)
        assert rows == [seeded.nid(name) for name in expected]
        assert (live, hidden) == (len(expected), 0)


@needs_pg
def test_find_counts_hidden_history_and_tags_tiers_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    page = seeded.find(client, **_VIDEOS).json()
    assert (page["total"], page["hidden"], page["more"]) == (2, {"invalidated": 1}, False)
    assert [row["tier"] for row in page["rows"]] == ["established", "proposed"]
    everything = seeded.find(client, include_invalidated=True, **_VIDEOS).json()
    assert (everything["total"], everything["hidden"]) == (3, {"invalidated": 0})
    assert everything["rows"][2]["invalidated"] is True


_REFUSED_BODIES: list[dict[str, Any]] = [
    _where(_HOSTILE, "eq", 1),
    _where("$.**", "exists"),
    {"sort": "content_hash"},
    {"sort": "r4:frameRate", "class": "r4:Dataset"},
    {"cols": [_HOSTILE]},
    {"class": _HOSTILE},
    {"class": "r4:Image", **_where("r4:frameRate", "gt", 1)},
]


@needs_pg
def test_find_attacks_are_typed_refusals_and_nothing_is_lost_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    client = seeded.client(monkeypatch)
    answers = [seeded.find(client, **body) for body in _REFUSED_BODIES]
    assert [r.status_code for r in answers] == [400] * len(_REFUSED_BODIES)
    codes = {r.headers["x-platform-error-code"] for r in answers}
    assert codes == {"knowledgegraphs.bad_request"}
    # The refusal never repeats the client's text.
    assert "DROP" not in "".join(r.text for r in answers)
    # The tables are still there, with every row.
    assert len(seeded.ids(seeded.find(client))) == 5


def _wide_rows(seed: Seeded, count: int) -> list[Any]:
    wide = {f"r4:{name}": "w" * 200 for name in ("cameraModel", "mimeType", "checksum")}
    wide["dcterms:title"] = "\u6f22" * 200
    return [seed.node(f"w{i:02d}", "r4:Video", label="L" * 300, attrs=wide) for i in range(count)]


def _walk_pages(seed: Seeded, client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    """Follow next_cursor to the end; what every page looked like."""
    walk: dict[str, Any] = {"ids": [], "sizes": [], "totals": set(), "labels": 0}
    cursor = None
    for _ in range(60):
        response = seed.find(client, cursor=cursor, **body)
        page = response.json()
        walk["ids"] += seed.ids(response)
        walk["sizes"].append(len(response.content))
        walk["totals"].add(page["total"])
        walk["labels"] = max([walk["labels"], *(len(r["label"]) for r in page["rows"])])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    return walk


@needs_pg
def test_find_pages_stay_within_the_cap_and_cover_every_row_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    seeded.insert(_wide_rows(seeded, 30), [])
    body = {"class": "r4:Video", "q": "LLL", "limit": 50}
    walk = _walk_pages(seeded, seeded.client(monkeypatch), body)
    assert walk["ids"] == [f"w{i:02d}" for i in range(30)]
    assert len(walk["sizes"]) > 1
    assert max(walk["sizes"]) <= FIND_CAP_BYTES
    assert walk["totals"] == {30}
    assert walk["labels"] == TEXT_MAX


@needs_pg
def test_a_cursor_forged_for_another_graph_or_query_is_refused_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    seeded.insert(_wide_rows(seeded, 30), [])
    body: dict[str, Any] = {"class": "r4:Video", "q": "LLL", "limit": 50}
    client = seeded.client(monkeypatch)
    first = seeded.find(client, **body).json()["next_cursor"]
    assert seeded.find(client, cursor=first, **body).status_code == 200
    other = seeded.client(monkeypatch, seeded.other_graph)
    forged = seeded.find(other, graph=seeded.other_graph, cursor=first, **body)
    assert (forged.status_code, "another graph" in forged.text) == (400, True)
    changed = seeded.find(client, cursor=first, **{**body, "q": "LL"})
    garbage = seeded.find(client, cursor="AAAA", **body)
    assert (changed.status_code, garbage.status_code) == (400, 400)


@needs_pg
def test_kg_text_is_cleaned_and_tier_tagged_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    row = seeded.find(client, **{"class": "r4:Image"}).json()["rows"][0]
    assert row["label"].startswith("Alert image yyy")
    assert len(row["label"]) == TEXT_MAX
    assert (row["tier"], row["class"]) == ("established", "r4:Image")
    dumped = json.dumps(row, ensure_ascii=False)
    assert not {"\x1b", "\u202e", "\x07"} & set(dumped)


# ── node on Postgres ───────────────────────────────────────────────────────


def _node(
    seed: Seeded, client: TestClient, name: str, graph: str | None = None, **params: Any
) -> Any:
    return client.get(
        f"/umrs/knowledge/graphs/{graph or seed.graph}/nodes/{name}",
        params=params,
        headers=seed.headers,
    )


@needs_pg
def test_node_returns_class_tier_and_attributes_pg(seeded: Seeded, monkeypatch: Any) -> None:
    response = _node(seeded, seeded.client(monkeypatch), seeded.nid("v1"))
    assert response.status_code == 200, response.text
    assert len(response.content) <= NODE_CAP_BYTES
    node = response.json()["node"]
    shown = (node["class"], node["tier"], node["label"], node["missing"])
    assert shown == ("r4:Video", "established", "Alpha video", [])
    assert node["attrs"] == {
        "dcterms:title": "alpha run",
        "r4:cameraModel": "cam-A",
        "r4:frameRate": 30,
    }


@needs_pg
def test_node_groups_edges_by_relation_and_direction_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    edges = _node(seeded, client, seeded.nid("v1")).json()["edges"]
    # The edge into another graph's node is neither shown nor counted.
    derived = edges["r4:derivedFrom"]
    assert [n["id"] for n in derived["outgoing"]] == [seeded.nid("d1")]
    assert derived["outgoing_total"] == 1
    part = edges["r4:partOf"]["incoming"][0]
    shown = (part["id"], part["class"], part["tier"], part["edge_id"])
    assert shown == (seeded.nid("i1"), "r4:Image", "established", seeded.nid("e3"))
    assert part["label"].startswith("Alert image")
    only = _node(seeded, client, seeded.nid("v1"), rels="r4:partOf").json()
    assert list(only["edges"]) == ["r4:partOf"]
    legacy = _node(seeded, client, seeded.nid("c1")).json()["edges"]
    assert [n["id"] for n in legacy["mentions"]["incoming"]] == [seeded.nid("d1")]


@needs_pg
def test_node_shows_three_evidence_fragments_and_its_history_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    client = seeded.client(monkeypatch)
    image = _node(seeded, client, seeded.nid("i1")).json()
    assert (len(image["evidence"]), image["evidence_total"]) == (3, 4)
    fragment = image["evidence"][0]
    assert fragment["source"] == "s3://b/k"
    assert fragment["text"].startswith("wipe eee")
    assert len(fragment["text"]) == TEXT_MAX
    old = _node(seeded, client, seeded.nid("v3")).json()["node"]
    assert old["invalidated"]["reason"] == "superseded"
    # A Video must name its camera: the one that does not says so.
    seeded.insert([seeded.node("v9", "r4:Video", label="Bare video")], [])
    bare = _node(seeded, client, seeded.nid("v9")).json()["node"]
    assert bare["missing"] == ["r4:cameraModel"]


@needs_pg
def test_a_node_of_another_graph_is_the_same_miss_as_an_unknown_id_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    client = seeded.client(monkeypatch)
    foreign = _node(seeded, client, seeded.nid("o1"))
    unknown = _node(seeded, client, "no-such-node")
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.content == unknown.content
    assert foreign.headers["x-platform-error-code"] == "knowledgegraphs.not_found"
    assert seeded.nid("o1") not in foreign.text
    # It is a node of its own graph.
    other = seeded.client(monkeypatch, seeded.other_graph)
    assert _node(seeded, other, seeded.nid("o1"), graph=seeded.other_graph).status_code == 200


def _hub_rows(seed: Seeded) -> tuple[list[Any], list[Any]]:
    long = "\u6f22" * 300
    attrs = {
        "dcterms:title": long,
        "r4:mimeType": "m" * 300,
        "r4:checksum": "c" * 300,
        "dcterms:identifier": "i" * 300,
    }
    relations = ("r4:derivedFrom", "r4:partOf", "r4:about", "r4:cites")
    nodes = [
        seed.node("hub", "r4:Dataset", label=long, attrs=attrs, content={"evidence": [long] * 5})
    ]
    nodes += [seed.node(f"s{i:02d}", "r4:Video", label=long) for i in range(40)]
    edges = [seed.edge(f"h{i:02d}", f"s{i:02d}", "hub", relations[i % 4]) for i in range(40)]
    return nodes, edges


@needs_pg
def test_node_answer_fits_the_cap_for_a_hub_with_long_text_pg(
    seeded: Seeded, monkeypatch: Any
) -> None:
    seeded.insert(*_hub_rows(seeded))
    response = _node(seeded, seeded.client(monkeypatch), seeded.nid("hub"))
    assert response.status_code == 200, response.text
    assert len(response.content) <= NODE_CAP_BYTES
    page = response.json()
    assert (page["truncated"], page["evidence_total"]) == (True, 5)
    assert page["node"]["id"] == seeded.nid("hub")
    totals = {rel: group["incoming_total"] for rel, group in page["edges"].items()}
    assert totals == dict.fromkeys(("r4:about", "r4:cites", "r4:derivedFrom", "r4:partOf"), 10)


# ── the shared read contract on Postgres ───────────────────────────────────


async def _sqlstate(seed: Seeded, sql: str, timeout_ms: int) -> str:
    """The SQLSTATE one statement fails with inside a bounded read."""
    import asyncpg

    try:
        async with bounded_read(seed.pool, timeout_ms) as conn:
            await conn.execute(sql)
    except asyncpg.PostgresError as exc:
        return str(exc.sqlstate)
    return "no error"


@needs_pg
def test_reads_cannot_write_and_are_cut_off_pg(seeded: Seeded) -> None:
    write = f"UPDATE knowledge_nodes SET label = 'x' WHERE project_id = '{seeded.project}'"
    # read_only_sql_transaction, then query_canceled.
    assert asyncio.run(_sqlstate(seeded, write, 1500)) == "25006"
    assert asyncio.run(_sqlstate(seeded, "SELECT pg_sleep(2)", 50)) == "57014"
    assert agent_find.STATEMENT_TIMEOUT_MS == 1500


@needs_pg
def test_a_cancelled_read_is_a_typed_503_pg(seeded: Seeded, monkeypatch: Any) -> None:
    async def slow(conn: Any, *_args: Any, **_kwargs: Any) -> Any:
        await conn.execute("SET LOCAL statement_timeout = 50")
        await conn.execute("SELECT pg_sleep(2)")

    monkeypatch.setattr("umrs.api.knowledge_agent_find.run_find", slow)
    response = seeded.find(seeded.client(monkeypatch))
    assert response.status_code == 503
    assert response.headers["x-platform-error-code"] == "knowledgegraphs.unavailable"


_TABLES = (
    "knowledge_graphs",
    "knowledge_vocab_gaps",
    "knowledge_write_batches",
    "knowledge_nodes",
    "knowledge_edges",
)


@needs_pg
def test_a_sweep_of_reads_leaves_every_table_unchanged_pg(seeded: Seeded, monkeypatch: Any) -> None:
    async def counts(conn: Any) -> list[int]:
        return [await conn.fetchval(f"SELECT count(*) FROM {t}") for t in _TABLES]

    before = seeded.run(counts)
    client = seeded.client(monkeypatch)
    seeded.find(client, **_VIDEOS, **_where("r4:frameRate", "ge", 1))
    seeded.find(client, **{"class": "r4:NoSuchClass"})
    _node(seeded, client, seeded.nid("v1"))
    client.get(
        f"/umrs/knowledge/graphs/{seeded.graph}/path",
        params={"a": seeded.nid("i1"), "b": seeded.nid("d1")},
        headers=seeded.headers,
    )
    assert seeded.run(counts) == before
