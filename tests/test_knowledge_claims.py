"""Hermetic ADR-081 D-7 claim currency and evidence tests.

The fake connection models the parts of asyncpg used by ``ClaimStore`` and
enforces migration 0184's keys, including its partial one-current index.  No
Postgres server or psycopg2 connection is involved.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timezone
from typing import Any

import pytest
from umrs.knowledge.claim_store import (
    Claim,
    ClaimConflictError,
    ClaimError,
    ClaimNotFoundError,
    ClaimStore,
    ClaimTransitionError,
)


class _UniqueViolation(Exception):
    sqlstate = "23505"


class _Transaction:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection
        self.saved: dict[str, dict[str, Any]] = {}

    async def __aenter__(self) -> _FakeConnection:
        self.saved = deepcopy(self.connection.rows)
        return self.connection

    async def __aexit__(self, exc_type: Any, *_args: Any) -> bool:
        if exc_type is not None:
            self.connection.rows = self.saved
            self.connection.rollbacks += 1
        else:
            self.connection.commits += 1
        return False


class _Acquire:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> _FakeConnection:
        return self.connection

    async def __aexit__(self, *_args: Any) -> bool:
        return False


class _Pool:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)


class _FakeConnection:
    """Small asyncpg-shaped fake with transactional snapshots."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.graphs = {"graph-a": "project-a", "graph-b": "project-b"}
        self.nodes: dict[str, tuple[str, str]] = {}
        self.commits = 0
        self.rollbacks = 0
        self.fail_activate = False

    def transaction(self) -> _Transaction:
        return _Transaction(self)

    @staticmethod
    def _columns() -> tuple[str, ...]:
        return tuple(item.name for item in fields(Claim))

    def _matching(self, project_id: str, claim_id: str) -> dict[str, Any] | None:
        row = self.rows.get(claim_id)
        if row is None or row["project_id"] != project_id:
            return None
        return row

    def _check_unique(self, row: dict[str, Any], *, existing: bool = False) -> None:
        if not existing:
            self._check_claim_id(row)
        self._check_node_id(row)
        self._check_current_coordinate(row)

    def _check_claim_id(self, row: dict[str, Any]) -> None:
        if row["claim_id"] in self.rows:
            raise _UniqueViolation("duplicate claim_id")

    def _check_node_id(self, row: dict[str, Any]) -> None:
        if any(
            old["claim_id"] != row["claim_id"] and old["node_id"] == row["node_id"]
            for old in self.rows.values()
        ):
            raise _UniqueViolation("duplicate node_id")

    def _check_current_coordinate(self, row: dict[str, Any]) -> None:
        if row["lifecycle"] != "current":
            return
        coordinate = (row["graph_id"], row["subject"], row["property"], row["qualifier"])
        for old in self.rows.values():
            old_coordinate = (old["graph_id"], old["subject"], old["property"], old["qualifier"])
            if (
                old["claim_id"] != row["claim_id"]
                and old["lifecycle"] == "current"
                and old_coordinate == coordinate
            ):
                raise _UniqueViolation("one current claim per coordinate")

    async def fetchrow(self, sql: str, *params: Any) -> dict[str, Any] | None:
        if "FROM knowledge_nodes AS n" in sql:
            return self._fetch_linkage(params)
        if "lifecycle = 'current'" in sql and "graph_id = $2" in sql:
            return self._fetch_current(params)
        row = self._matching(params[0], params[1])
        return deepcopy(row) if row is not None else None

    def _fetch_linkage(self, params: tuple[Any, ...]) -> dict[str, Any] | None:
        project_id, graph_id, node_id = params
        if self.graphs.get(graph_id) == project_id and self.nodes.get(node_id) == (
            project_id,
            graph_id,
        ):
            return {"node_id": node_id}
        return None

    def _fetch_current(self, params: tuple[Any, ...]) -> dict[str, Any] | None:
        project_id, graph_id, subject, property_name, qualifier = params
        matches = [
            row
            for row in self.rows.values()
            if row["project_id"] == project_id
            and row["graph_id"] == graph_id
            and row["subject"] == subject
            and row["property"] == property_name
            and row["qualifier"] == qualifier
            and row["lifecycle"] == "current"
        ]
        matches.sort(key=lambda row: (row["stated_at"], row["claim_id"]), reverse=True)
        return deepcopy(matches[0]) if matches else None

    async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        rows = [row for row in self.rows.values() if row["project_id"] == params[0]]
        if "AND graph_id =" in sql:
            rows = [row for row in rows if row["graph_id"] == params[1]]
        if "AND lifecycle =" in sql:
            rows = [row for row in rows if row["lifecycle"] == params[-1]]
        rows.sort(key=lambda row: (row["created_at"], row["claim_id"]))
        return deepcopy(rows)

    async def execute(self, sql: str, *params: Any) -> str:
        if sql.lstrip().startswith("INSERT INTO knowledge_claims"):
            return self._insert(params)
        if "SET lifecycle = 'superseded'" in sql:
            return self._supersede(params)
        if "SET lifecycle = 'current', updated_at = $3" in sql:
            return self._activate(params)
        if "SET lifecycle = 'retracted'" in sql:
            return self._retract(params)
        if "SET lifecycle = $3" in sql:
            return self._transition(params)
        raise AssertionError(f"unexpected SQL: {sql}")

    def _insert(self, params: tuple[Any, ...]) -> str:
        row = dict(zip(self._columns(), params, strict=True))
        if row["revision_of"] is not None and row["revision_of"] not in self.rows:
            raise AssertionError("revision_of FK was not satisfied")
        self._check_unique(row)
        self.rows[row["claim_id"]] = deepcopy(row)
        return "INSERT 0 1"

    def _supersede(self, params: tuple[Any, ...]) -> str:
        project_id, claim_id, successor_id, updated_at = params
        row = self._matching(project_id, claim_id)
        if successor_id not in self.rows:
            raise AssertionError("superseded_by FK was not satisfied")
        if row is None or row["lifecycle"] != "current" or row["superseded_by"] is not None:
            return "UPDATE 0"
        row.update(lifecycle="superseded", superseded_by=successor_id, updated_at=updated_at)
        return "UPDATE 1"

    def _activate(self, params: tuple[Any, ...]) -> str:
        if self.fail_activate:
            raise RuntimeError("simulated activation failure")
        project_id, claim_id, updated_at = params
        row = self._matching(project_id, claim_id)
        if row is None or row["lifecycle"] != "candidate":
            return "UPDATE 0"
        activated = dict(row, lifecycle="current")
        self._check_unique(activated, existing=True)
        row.update(lifecycle="current", updated_at=updated_at)
        return "UPDATE 1"

    def _retract(self, params: tuple[Any, ...]) -> str:
        project_id, claim_id, updated_at = params
        row = self._matching(project_id, claim_id)
        if row is None or row["lifecycle"] not in {"candidate", "current"}:
            return "UPDATE 0"
        row.update(lifecycle="retracted", updated_at=updated_at)
        return "UPDATE 1"

    def _transition(self, params: tuple[Any, ...]) -> str:
        project_id, claim_id, target, updated_at, source = params
        row = self._matching(project_id, claim_id)
        if row is None or row["lifecycle"] != source:
            return "UPDATE 0"
        changed = dict(row, lifecycle=target)
        self._check_unique(changed, existing=True)
        row.update(lifecycle=target, updated_at=updated_at)
        return "UPDATE 1"


def _claim(
    claim_id: str, *, project_id: str = "project-a", graph_id: str = "graph-a", **kw: Any
) -> Claim:
    values: dict[str, Any] = {
        "claim_id": claim_id,
        "project_id": project_id,
        "graph_id": graph_id,
        "node_id": f"node-{claim_id}",
        "kind": "observation",
        "subject": "sample-1",
        "property": "r4:temperature",
        "qualifier": "",
        "value": 10,
        "statement": "sample-1 has temperature 10",
        "stated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "evidence_refs": ["artifact-1"],
        "created_by": "alice",
    }
    values.update(kw)
    return Claim(**values)


def _seed_claim_nodes(connection: _FakeConnection) -> None:
    for name in (
        "claim-1",
        "claim-2",
        "claim-3",
        "claim-4",
        "claim-5",
        "claim-6",
        "claim-7",
        "candidate-1",
        "duplicate-current",
        "unrelated",
        "promoted",
        "promoted-conflict",
        "string-value",
    ):
        connection.nodes[f"node-{name}"] = ("project-a", "graph-a")
    connection.nodes["node-foreign"] = ("project-b", "graph-b")
    connection.nodes["node-foreign-link"] = ("project-b", "graph-b")


async def _exercise_current_claim_reads(store: ClaimStore) -> Claim:
    original = await store.create_claim(_claim("claim-1", lifecycle="current", value=10))
    assert original.lifecycle == "current"
    assert original.evidence_refs == ["artifact-1"]
    read = await store.get_claim("project-a", "claim-1")
    assert read is not None
    assert read.graph_id == "graph-a"
    assert read.node_id == "node-claim-1"
    assert read.evidence_refs == ["artifact-1"]
    assert read.value == 10
    return read


async def _exercise_candidates_and_isolation(
    store: ClaimStore, connection: _FakeConnection, read: Claim
) -> tuple[Claim, Claim]:
    string_claim = await store.create_claim(_claim("string-value", value="10", property="r4:label"))
    assert string_claim.value == "10"
    assert (await store.get_claim("project-a", "string-value")).value == "10"
    assert await store.get_claim("project-b", "claim-1") is None
    current = await store.get_current_claim("project-a", "graph-a", "sample-1", "r4:temperature")
    assert current == read

    # Candidates may coexist with the current row, but a second current row
    # at the same functional coordinate is rejected by the schema contract.
    await store.create_claim(_claim("candidate-1", lifecycle="candidate", evidence_refs=[]))
    with pytest.raises(ClaimConflictError):
        await store.create_claim(_claim("duplicate-current", lifecycle="current"))
    assert "duplicate-current" not in connection.rows

    unrelated = await store.create_claim(
        _claim("unrelated", lifecycle="current", property="r4:pressure")
    )
    foreign = await store.create_claim(
        _claim("foreign", project_id="project-b", graph_id="graph-b", lifecycle="current")
    )
    with pytest.raises(ClaimError, match="belong to the claim project"):
        await store.create_claim(
            _claim("foreign-link", graph_id="graph-b", node_id="node-foreign-link")
        )
    assert "foreign-link" not in connection.rows
    return unrelated, foreign


async def _exercise_candidate_promotion(store: ClaimStore) -> None:
    promoted = await store.create_claim(
        _claim("promoted", property="r4:volume", lifecycle="candidate")
    )
    promoted = await store.transition_claim("project-a", "promoted", "current")
    assert promoted.lifecycle == "current"
    with pytest.raises(ClaimConflictError):
        await store.create_claim(
            _claim("promoted-conflict", property="r4:volume", lifecycle="current")
        )


async def _exercise_supersession(store: ClaimStore) -> tuple[Claim, Claim]:
    replacement = await store.supersede_claim(
        "project-a",
        "claim-1",
        {
            "claim_id": "claim-2",
            "node_id": "node-claim-2",
            "value": 11,
            "statement": "sample-1 has temperature 11",
            "evidence_refs": ["run-2", "artifact-1"],
            "created_by": "bob",
        },
    )
    assert replacement.lifecycle == "current"
    assert replacement.revision_of == "claim-1"
    assert replacement.superseded_by is None
    assert replacement.evidence_refs == ["artifact-1", "run-2"]
    predecessor = await store.get_claim("project-a", "claim-1")
    assert predecessor is not None
    assert predecessor.lifecycle == "superseded"
    assert predecessor.superseded_by == "claim-2"
    assert predecessor.evidence_refs == ["artifact-1"]
    return predecessor, replacement


async def _exercise_superseded_reads(
    store: ClaimStore, replacement: Claim, unrelated: Claim, foreign: Claim
) -> None:
    assert (
        await store.get_current_claim("project-a", "graph-a", "sample-1", "r4:temperature")
    ) == replacement
    assert (await store.get_claim("project-a", "unrelated")) == unrelated
    assert (await store.get_claim("project-b", "foreign")) == foreign


async def _exercise_terminal_transitions(store: ClaimStore) -> None:
    # Repeating a terminal transition is not an implicit rewrite or a new
    # reactivation path, and a foreign project cannot name the predecessor.
    with pytest.raises(ClaimTransitionError):
        await store.supersede_claim("project-a", "claim-1", {"claim_id": "claim-3"})
    with pytest.raises(ClaimNotFoundError):
        await store.supersede_claim("project-a", "foreign", {"claim_id": "claim-4"})
    with pytest.raises(ClaimNotFoundError):
        await store.retract_claim("project-a", "foreign")
    assert (await store.get_claim("project-b", "foreign")).lifecycle == "current"


async def _exercise_rollback(store: ClaimStore, connection: _FakeConnection) -> None:
    # A failure after the predecessor update rolls back both the update and
    # the staged insert, rather than leaving a half-superseded history.
    connection.fail_activate = True
    with pytest.raises(RuntimeError, match="simulated activation failure"):
        await store.supersede_claim(
            "project-a", "claim-2", {"claim_id": "claim-5", "node_id": "node-claim-5"}
        )
    connection.fail_activate = False
    assert (await store.get_claim("project-a", "claim-2")).lifecycle == "current"
    assert await store.get_claim("project-a", "claim-5") is None


async def _exercise_retraction(store: ClaimStore) -> None:
    retracted = await store.retract_claim("project-a", "claim-2")
    assert retracted.lifecycle == "retracted"
    assert retracted.evidence_refs == ["artifact-1", "run-2"]
    assert retracted.revision_of == "claim-1"
    assert (
        await store.get_current_claim("project-a", "graph-a", "sample-1", "r4:temperature") is None
    )
    with pytest.raises(ClaimTransitionError):
        await store.retract_claim("project-a", "claim-2")
    with pytest.raises(ClaimTransitionError):
        await store.transition_claim("project-a", "claim-2", "current")
    with pytest.raises(ClaimTransitionError):
        await store.supersede_claim("project-a", "claim-2", {"claim_id": "claim-6"})


async def _exercise_fresh_and_history(
    store: ClaimStore, connection: _FakeConnection, predecessor: Claim, foreign: Claim
) -> None:
    # Candidate retraction is allowed, but neither historical state can be
    # promoted again.  A fresh current claim is a new row, not reactivation.
    await store.retract_claim("project-a", "candidate-1")
    with pytest.raises(ClaimTransitionError):
        await store.transition_claim("project-a", "candidate-1", "current")
    fresh = await store.create_claim(_claim("claim-7", lifecycle="current", value=12))
    assert fresh.lifecycle == "current"
    assert (
        await store.get_current_claim("project-a", "graph-a", "sample-1", "r4:temperature")
    ) == fresh
    history = await store.list_claims("project-a", graph_id="graph-a")
    assert history == sorted(history, key=lambda claim: (claim.created_at, claim.claim_id))
    assert all(claim.project_id == "project-a" for claim in history)
    assert await store.list_claims("project-b") == [foreign]
    assert await store.list_claims("project-a", lifecycle="superseded") == [predecessor]
    assert connection.rollbacks >= 1


async def _exercise_claim_currency() -> None:
    connection = _FakeConnection()
    _seed_claim_nodes(connection)
    store = ClaimStore(_Pool(connection))
    read = await _exercise_current_claim_reads(store)
    unrelated, foreign = await _exercise_candidates_and_isolation(store, connection, read)
    await _exercise_candidate_promotion(store)
    predecessor, replacement = await _exercise_supersession(store)
    await _exercise_superseded_reads(store, replacement, unrelated, foreign)
    await _exercise_terminal_transitions(store)
    await _exercise_rollback(store, connection)
    await _exercise_retraction(store)
    await _exercise_fresh_and_history(store, connection, predecessor, foreign)


def test_claim_currency_transitions_and_evidence() -> None:
    """Exercise reads, evidence history, transitions, uniqueness and isolation."""
    asyncio.run(_exercise_claim_currency())
