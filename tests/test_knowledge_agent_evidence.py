"""Scoped, bounded claim-history reads for the agent graph API."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from umrs.knowledge.agent_evidence import (
    CLAIM_HISTORY_CAP_BYTES,
    EVIDENCE_REFS_MAX,
    claim_history_page,
    read_claim_history,
)
from umrs.knowledge.agent_find import GraphScope
from umrs.knowledge.agent_node import EVIDENCE_MAX, STATED_MAX
from umrs.knowledge.agent_text import TEXT_MAX, json_size
from umrs.scopes.visibility import ReadScope

_PROJECT = "project-a"
_GRAPH = "graph-a"
_SCOPE = GraphScope(
    _PROJECT, _GRAPH, False, reads=ReadScope(project_id=_PROJECT, path="work/child")
)
_COORDINATE = ("subject-a", "property-a", "qualifier-a")


def _node(node_id: str, evidence: list[Any], **changes: Any) -> dict[str, Any]:
    row = {
        "node_id": node_id,
        "project_id": _PROJECT,
        "graph_id": _GRAPH,
        "status": "established",
        "discard_event": None,
        "scope_path": None,
        "content": {"evidence": evidence, "evidence_refs": ["node-ref-not-fragment"]},
    }
    row.update(changes)
    return row


def _claim(
    claim_id: str,
    node_id: str,
    lifecycle: str,
    stated_at: str,
    **changes: Any,
) -> dict[str, Any]:
    row = {
        "claim_id": claim_id,
        "project_id": _PROJECT,
        "graph_id": _GRAPH,
        "node_id": node_id,
        "subject": _COORDINATE[0],
        "property": _COORDINATE[1],
        "qualifier": _COORDINATE[2],
        "lifecycle": lifecycle,
        "statement": f"statement for {claim_id}",
        "stated_at": stated_at,
        "superseded_by": None,
        "revision_of": None,
        "evidence_refs": [f"evidence-{claim_id}"],
    }
    row.update(changes)
    return row


def _node_in_graph(node: dict[str, Any], node_id: str, scope: GraphScope) -> bool:
    return (
        node["node_id"] == node_id
        and node["project_id"] == scope.project_id
        and node["graph_id"] == scope.graph_id
        and node["discard_event"] is None
    )


def _scope_visible(node: dict[str, Any], scope: GraphScope) -> bool:
    project, paths = scope.reads.params
    return (
        node["status"] == "established"
        or node["scope_path"] is None
        or (node["scope_path"] in paths and node["project_id"] == project)
    )


def _claim_for_node(
    claims: list[dict[str, Any]], node: dict[str, Any], scope: GraphScope
) -> dict[str, Any] | None:
    return next(
        (
            row
            for row in claims
            if row["node_id"] == node["node_id"]
            and row["project_id"] == scope.project_id
            and row["graph_id"] == scope.graph_id
        ),
        None,
    )


def _history_matches(
    claim: dict[str, Any],
    node: dict[str, Any] | None,
    scope: GraphScope,
    coordinate: tuple[Any, ...],
) -> bool:
    return (
        claim["project_id"] == scope.project_id
        and claim["graph_id"] == scope.graph_id
        and (claim["subject"], claim["property"], claim["qualifier"]) == coordinate
        and claim["lifecycle"] in {"current", "superseded", "retracted"}
        and node is not None
    )


def _assert_target_query(sql: str, params: tuple[Any, ...]) -> None:
    assert "FROM knowledge_claims c" in sql
    assert "JOIN knowledge_nodes n ON n.node_id = c.node_id" in sql
    assert "c.node_id = $6" in sql
    assert "n.discard_event IS NULL" in sql
    assert params[:5] == _SCOPE.params


def _assert_history_query(sql: str, params: tuple[Any, ...]) -> None:
    assert "c.project_id = $1" in sql
    assert "c.graph_id = $2 OR ($3 AND c.graph_id = '')" in sql
    assert "c.subject = $6 AND c.property = $7 AND c.qualifier = $8" in sql
    assert "c.lifecycle IN ('current', 'superseded', 'retracted')" in sql
    assert "ORDER BY (c.lifecycle = 'current') DESC" in sql
    assert "c.stated_at DESC, c.claim_id" in sql
    assert "LIMIT $9 OFFSET $10" in sql
    assert params[:5] == _SCOPE.params


class _ClaimHistoryConn:
    """The two history statements over durable rows, with SQL assertions."""

    def __init__(self, nodes: list[dict[str, Any]], claims: list[dict[str, Any]]) -> None:
        self.nodes = nodes
        self.claims = claims
        self.history_calls: list[tuple[str, tuple[Any, ...]]] = []

    def _readable_node(self, node_id: str, scope: GraphScope) -> dict[str, Any] | None:
        for node in self.nodes:
            if _node_in_graph(node, node_id, scope) and _scope_visible(node, scope):
                return node
        return None

    async def fetchrow(self, sql: str, *params: Any) -> dict[str, Any] | None:
        _assert_target_query(sql, params)
        scope = GraphScope(*params[:3], reads=_SCOPE.reads)
        node = self._readable_node(params[5], scope)
        if node is None:
            return None
        claim = _claim_for_node(self.claims, node, scope)
        if claim is None:
            return None
        return {key: claim[key] for key in ("subject", "property", "qualifier")}

    async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        _assert_history_query(sql, params)
        self.history_calls.append((sql, params))
        scope = GraphScope(*params[:3], reads=_SCOPE.reads)
        selected = []
        for claim in self.claims:
            node = self._readable_node(claim["node_id"], scope)
            if _history_matches(claim, node, scope, params[5:8]):
                selected.append({**claim, "content": node["content"]})
        # Stable sorts reproduce current-first, newest-first, then claim id.
        selected.sort(key=lambda row: row["claim_id"])
        selected.sort(key=lambda row: row["stated_at"], reverse=True)
        selected.sort(key=lambda row: 0 if row["lifecycle"] == "current" else 1)
        # The fake applies the same bound and offset as the recorded SQL.
        offset, limit = params[9], params[8]
        return deepcopy(selected[offset : offset + limit])


def _rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes = [
        _node("node-current", ["one", "two\x1b[31m", "three", "four"]),
        _node("node-new", [{"text": "new evidence"}]),
        _node("node-old", ["old evidence"]),
        _node("node-candidate", ["candidate secret"]),
        _node("node-other", ["unrelated"]),
        _node("node-discarded", ["discarded secret"], discard_event="discard-1"),
        _node("node-foreign-graph", ["foreign graph"], graph_id="graph-b"),
        _node("node-foreign-project", ["foreign project"], project_id="project-b"),
    ]
    claims = [
        # A claim row from another graph must not supply the target coordinate
        # merely because its node id happens to match the requested node.
        _claim(
            "claim-foreign-target",
            "node-current",
            "superseded",
            "2023-01-01",
            graph_id="graph-b",
            subject="foreign-subject",
        ),
        _claim("claim-current", "node-current", "current", "2024-01-01"),
        _claim(
            "claim-new",
            "node-new",
            "superseded",
            "2024-03-01",
            superseded_by="claim-current",
            revision_of="claim-old",
        ),
        _claim(
            "claim-old",
            "node-old",
            "superseded",
            "2024-02-01",
            superseded_by="claim-new",
        ),
        _claim("claim-candidate", "node-candidate", "candidate", "2024-06-01"),
        _claim("claim-other", "node-other", "current", "2024-04-01", qualifier="other"),
        _claim("claim-discarded", "node-discarded", "superseded", "2024-05-01"),
        _claim(
            "claim-foreign-graph",
            "node-foreign-graph",
            "current",
            "2024-06-01",
            graph_id="graph-b",
        ),
        _claim(
            "claim-foreign-project",
            "node-foreign-project",
            "current",
            "2024-07-01",
            project_id="project-b",
        ),
    ]
    return nodes, claims


def _assert_claim_fields(current: dict[str, Any]) -> None:
    assert set(current) == {
        "claim_id",
        "node_id",
        "lifecycle",
        "status",
        "statement",
        "superseded_by",
        "revision_of",
        "evidence_refs",
        "evidence_refs_truncated",
        "evidence",
    }
    assert current["status"] == current["lifecycle"] == "current"
    assert "valid_from" not in current and "valid_to" not in current
    assert current["evidence_refs"] == ["evidence-claim-current"]
    assert current["evidence"] == ["one", "two", "three"]
    assert "node-ref-not-fragment" not in current["evidence"]
    assert len(current["evidence"]) == EVIDENCE_MAX


def _assert_page_exclusions(page: dict[str, Any]) -> None:
    assert page["claims"][1]["superseded_by"] == "claim-current"
    assert page["claims"][1]["revision_of"] == "claim-old"
    assert "discarded secret" not in str(page)
    assert "candidate secret" not in str(page)
    assert "foreign" not in str(page)
    assert json_size(page) <= CLAIM_HISTORY_CAP_BYTES


def _assert_first_page(conn: _ClaimHistoryConn, rows: list[dict[str, Any]]) -> None:
    page = claim_history_page(_SCOPE, "node-current", rows, limit=2, offset=0)
    assert page is not None
    assert [claim["claim_id"] for claim in page["claims"]] == ["claim-current", "claim-new"]
    assert page["more"] is True
    assert page["next_offset"] == 2
    assert conn.history_calls[0][1][8:] == (3, 0)  # SQL LIMIT is limit + one row.
    _assert_claim_fields(page["claims"][0])
    _assert_page_exclusions(page)


async def _assert_following_page(conn: _ClaimHistoryConn) -> None:
    rows = await read_claim_history(conn, _SCOPE, "node-current", limit=1, offset=1)
    assert rows is not None
    page = claim_history_page(_SCOPE, "node-current", rows, limit=1, offset=1)
    assert [claim["claim_id"] for claim in page["claims"]] == ["claim-new"]
    assert page["more"] is True
    assert page["next_offset"] == 2
    assert conn.history_calls[1][1][8:] == (2, 1)


async def _assert_missing_target(conn: _ClaimHistoryConn) -> None:
    calls = len(conn.history_calls)
    assert await read_claim_history(conn, _SCOPE, "missing") is None
    assert len(conn.history_calls) == calls


async def _assert_scope_visibility() -> None:
    nodes, claims = _rows()
    nodes.append(_node("node-scoped", ["scoped evidence"], status="proposed", scope_path="work"))
    claims.append(_claim("claim-scoped", "node-scoped", "superseded", "2024-08-01"))
    scoped = _ClaimHistoryConn(nodes, claims)
    scoped_rows = await read_claim_history(scoped, _SCOPE, "node-current", limit=50)
    assert scoped_rows is not None
    assert any(row["claim_id"] == "claim-scoped" for row in scoped_rows)
    nodes[-1]["scope_path"] = "other"
    denied = _ClaimHistoryConn(nodes, claims)
    denied_rows = await read_claim_history(denied, _SCOPE, "node-current", limit=50)
    assert denied_rows is not None
    assert all(row["claim_id"] != "claim-scoped" for row in denied_rows)


def _assert_reference_bound() -> None:
    refs = [" evidence/ref\n ", "r" * (TEXT_MAX + 1)]
    refs.extend(f"ref-{index}" for index in range(EVIDENCE_REFS_MAX))
    oversized = _claim(
        "claim-oversized",
        "node-current",
        "current",
        "2024-01-01",
        evidence_refs=refs,
    )
    bounded = claim_history_page(_SCOPE, "node-current", [oversized], limit=1)
    claim = bounded["claims"][0]
    assert claim["evidence_refs"] == refs[:EVIDENCE_REFS_MAX]
    assert claim["evidence_refs_truncated"] is True
    assert json_size(bounded) <= CLAIM_HISTORY_CAP_BYTES

    huge = _claim(
        "claim-huge-ref",
        "node-current",
        "current",
        "2024-01-01",
        evidence_refs=["r" * (CLAIM_HISTORY_CAP_BYTES + 1)],
    )
    bounded = claim_history_page(_SCOPE, "node-current", [huge], limit=1)
    assert bounded["shown"] == 1
    assert bounded["claims"][0]["evidence_refs"] == []
    assert bounded["claims"][0]["evidence_refs_truncated"] is True
    assert json_size(bounded) <= CLAIM_HISTORY_CAP_BYTES


def _assert_unicode_reference_bound() -> None:
    refs = ["é" * 200] * EVIDENCE_REFS_MAX
    row = _claim(
        "claim-unicode-refs",
        "node-current",
        "current",
        "2024-01-01",
        evidence_refs=refs,
    )
    bounded = claim_history_page(_SCOPE, "node-current", [row], limit=1)
    claim = bounded["claims"][0]
    kept_refs = claim["evidence_refs"]
    assert kept_refs == refs[: len(kept_refs)]
    assert 0 < len(kept_refs) < EVIDENCE_REFS_MAX
    assert claim["evidence_refs_truncated"] is True


def _assert_oversized_statement_bound() -> None:
    oversized = _claim(
        "claim-oversized-statement",
        "node-current",
        "current",
        "2024-01-01",
        statement="x" * STATED_MAX,
        evidence_refs=["r" * TEXT_MAX] * EVIDENCE_REFS_MAX,
        content={"evidence": [{"text": "e" * TEXT_MAX}] * EVIDENCE_MAX},
    )
    bounded = claim_history_page(_SCOPE, "node-current", [oversized], limit=1)
    assert (bounded["shown"], bounded["more"], bounded["next_offset"]) == (1, False, None)
    claim = bounded["claims"][0]
    assert claim["claim_id"] == "claim-oversized-statement"
    assert len(claim["statement"]) == TEXT_MAX
    assert claim["statement"].endswith("…")
    assert len(claim["evidence_refs"]) == EVIDENCE_REFS_MAX
    assert len(claim["evidence"]) == EVIDENCE_MAX
    assert json_size(bounded) <= CLAIM_HISTORY_CAP_BYTES


@pytest.mark.asyncio
async def test_claim_history_read_is_bounded_and_scoped() -> None:
    conn = _ClaimHistoryConn(*_rows())
    rows = await read_claim_history(conn, _SCOPE, "node-current", limit=2, offset=0)
    assert rows is not None
    _assert_first_page(conn, rows)
    await _assert_following_page(conn)
    await _assert_missing_target(conn)
    await _assert_scope_visibility()
    _assert_reference_bound()
    _assert_unicode_reference_bound()
    _assert_oversized_statement_bound()
