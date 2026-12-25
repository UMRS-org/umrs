"""Agent graph read ``path`` (ADR-085 D-1): the hop-wise bidirectional search
against a plain breadth-first search (no database), and the route on the
CI-shape Postgres (skipped without one)."""

from __future__ import annotations

import asyncio
import random
from collections import deque
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_knowledge_agent_find import Seeded, needs_pg
from umrs.knowledge import agent_path
from umrs.knowledge.agent_find import GraphScope
from umrs.knowledge.agent_path import (
    DEPTH_MAX,
    PATH_CAP_BYTES,
    PATHS_MAX,
    path_page,
    shortest_paths,
)

_SCOPE = GraphScope("p-unit", "g-unit", False)


# ── the search against a reference (no database) ───────────────────────────


class _MemoryConn:
    """The three path statements over lists, counting the hop statements."""

    def __init__(self, nodes: list[str], edges: list[tuple[str, str, str]]) -> None:
        self.nodes = nodes
        self.edges = edges
        self.hops = 0

    async def fetch(self, sql: str, *params: Any) -> list[dict[str, Any]]:
        if sql is agent_path._HOP_SQL:
            self.hops += 1
            return self._hop(set(params[5]), set(params[6]), params[7])
        return [
            {
                "node_id": n,
                "label": n,
                "node_type": "entity",
                "node_class": None,
                "status": "established",
            }
            for n in self.nodes
            if n in params[5]
        ]

    def _hop(self, sources: set[str], targets: set[str], rels: Any) -> list[dict[str, Any]]:
        return [
            {
                "edge_id": f"{s}>{t}:{rel}",
                "source_id": s,
                "target_id": t,
                "status": "established",
                "rel": rel,
            }
            for s, t, rel in sorted(self.edges)
            if s != t and (s in sources or t in targets) and (rels is None or rel in rels)
        ]


def _steps(edges: list[tuple[str, str, str]], node: str, direction: str) -> list[str]:
    out = [t for s, t, _ in edges if s == node and direction in ("outgoing", "both")]
    out += [s for s, t, _ in edges if t == node and direction in ("incoming", "both")]
    return out


def _reference_distance(
    edges: list[tuple[str, str, str]], a: str, b: str, direction: str
) -> int | None:
    """Plain breadth-first distance from ``a`` to ``b`` (None: unreachable)."""
    seen = {a: 0}
    queue = deque([a])
    while queue:
        node = queue.popleft()
        for other in _steps(edges, node, direction):
            if other not in seen:
                seen[other] = seen[node] + 1
                queue.append(other)
    return seen.get(b)


def _search(conn: _MemoryConn, a: str, b: str, **options: Any) -> Any:
    return asyncio.run(shortest_paths(conn, _SCOPE, a, b, **options))


def _assert_walk(path: list[Any], a: str, b: str, direction: str) -> None:
    """The steps join end to end from ``a`` to ``b`` along real edges."""
    here = a
    for start, row, end in path:
        assert start == here
        forward = (row["source_id"], row["target_id"]) == (start, end)
        backward = (row["target_id"], row["source_id"]) == (start, end)
        assert forward or backward
        assert direction == "both" or forward == (direction == "outgoing")
        here = end
    assert here == b


def _random_graph(rng: random.Random) -> tuple[list[str], list[tuple[str, str, str]]]:
    nodes = [f"n{i:02d}" for i in range(14)]
    edges = {(rng.choice(nodes), rng.choice(nodes), "r") for _ in range(rng.randint(8, 26))}
    return nodes, sorted(edges)


def _assert_shortest(result: Any, a: str, b: str, expected: int, direction: str) -> None:
    """Up to three distinct paths, each a real walk of the reference length."""
    distinct = {tuple(step[1]["edge_id"] for step in path) for path in result.paths}
    assert 1 <= len(distinct) == len(result.paths) <= PATHS_MAX
    assert {len(path) for path in result.paths} == {expected}
    for path in result.paths:
        _assert_walk(path, a, b, direction)


def _check_against_reference(rng: random.Random, direction: str) -> None:
    nodes, edges = _random_graph(rng)
    a, b = rng.sample(nodes, 2)
    expected = _reference_distance(edges, a, b, direction)
    conn = _MemoryConn(nodes, edges)
    result = _search(conn, a, b, direction=direction)
    assert conn.hops <= DEPTH_MAX  # one statement per hop, never more
    if expected is not None and expected <= DEPTH_MAX:
        _assert_shortest(result, a, b, expected, direction)
        return
    assert result.paths == []
    # Reachable but too far is told apart from "no route".
    assert expected is None or result.depth_limit_reached


@pytest.mark.parametrize("direction", ["both", "outgoing", "incoming"])
def test_found_depth_is_the_breadth_first_distance(direction: str) -> None:
    rng = random.Random(8510)
    for _ in range(80):
        _check_against_reference(rng, direction)


_NODES = ["a", "b", "c", "d", "e", "f"]
_CHAIN = [("a", "b", "r"), ("b", "c", "r"), ("c", "d", "r"), ("d", "e", "r"), ("e", "f", "r")]


def _chain_search(a: str, b: str, **options: Any) -> tuple[Any, int]:
    conn = _MemoryConn(_NODES, _CHAIN)
    return _search(conn, a, b, **options), conn.hops


def test_depth_is_bounded_and_a_larger_request_is_clamped() -> None:
    assert len(_chain_search("a", "e")[0].paths[0]) == 4
    beyond, _ = _chain_search("a", "f")
    assert (beyond.paths, beyond.depth_limit_reached) == ([], True)
    short, hops = _chain_search("a", "d", max_depth=2)
    assert (short.paths, short.depth_limit_reached, hops) == ([], True, 2)
    clamped, hops = _chain_search("a", "f", max_depth=10**9)
    assert (clamped.paths, hops) == ([], DEPTH_MAX)
    page = path_page(_SCOPE, "a", "f", 4, clamped)
    assert (page["found"], page["code"]) == (False, "kg_path_depth_exceeded")


def test_a_missing_endpoint_reads_no_edges_and_a_node_reaches_itself() -> None:
    missing, hops = _chain_search("a", "zz")
    assert (missing.missing, hops) == (True, 0)
    same, hops = _chain_search("c", "c")
    assert (same.paths, hops) == ([[]], 0)
    page = path_page(_SCOPE, "c", "c", 4, same)
    assert (page["found"], page["depth"], page["shown"]) == (True, 0, 1)
    only = {"id": "c", "label": "c", "class": None, "tier": "established"}
    assert page["paths"] == [{"nodes": [only], "edges": []}]


def _fan() -> tuple[list[str], list[tuple[str, str, str]]]:
    """Six two-hop routes from a to z; the first ends on a 'special' edge."""
    middles = [f"m{i}" for i in range(6)]
    edges = [("a", m, "r") for m in middles]
    edges += [(m, "z", "r" if i else "special") for i, m in enumerate(middles)]
    return ["a", "z", *middles], edges


def test_at_most_three_shortest_paths_are_returned() -> None:
    result = _search(_MemoryConn(*_fan()), "a", "z")
    assert [len(path) for path in result.paths] == [2] * PATHS_MAX
    page = path_page(_SCOPE, "a", "z", 4, result)
    assert (page["shown"], page["omitted"], page["depth"]) == (PATHS_MAX, 0, 2)


def test_a_relation_filter_limits_the_edges_walked() -> None:
    only = _search(_MemoryConn(*_fan()), "a", "z", rels=["special"])
    assert (only.paths, only.depth_limit_reached) == ([], False)
    page = path_page(_SCOPE, "a", "z", 4, only)
    assert (page["found"], page["code"]) == (False, "kg_path_not_found")
    mixed = _search(_MemoryConn(*_fan()), "a", "z", rels=["special", "r"])
    assert len(mixed.paths) == PATHS_MAX


def test_a_bounded_frontier_is_reported_not_called_exhaustive(monkeypatch: Any) -> None:
    monkeypatch.setattr(agent_path, "FRONTIER_MAX", 2)
    fan = range(5)
    nodes = ["a", "z", *(f"m{i}" for i in fan), *(f"n{i}" for i in fan)]
    edges = [("a", f"m{i}", "r") for i in fan] + [(f"n{i}", "z", "r") for i in fan]
    edges.append(("m4", "n4", "r"))
    result = _search(_MemoryConn(nodes, edges), "a", "z", direction="outgoing")
    page = path_page(_SCOPE, "a", "z", 4, result)
    assert (result.truncated, page["truncated"], page["found"]) == (True, True, False)
    assert page["code"] == "kg_path_not_found_in_bounded_search"


# ── the route on Postgres ──────────────────────────────────────────────────


def _path_rows(seed: Seeded) -> tuple[list[Any], list[Any]]:
    video = "r4:Video"
    nodes = [
        seed.node("i1", "r4:Image", label="\x1b[31mImage\x1b[0m one"),
        seed.node("v1", video, label="Video one"),
        seed.node("v2", video, label="Video two", status="proposed"),
        seed.node("d1", "r4:Dataset", label="Dataset one"),
        seed.node("m1", "r4:Dataset", label="Middle"),
        seed.node("c1", None, label="Legacy concept", node_type="concept"),
        seed.node("o1", video, graph=seed.other_graph, label="Other one"),
        seed.node("o2", video, graph=seed.other_graph, label="Other two"),
    ]
    edges = [
        seed.edge("e1", "i1", "v1", "r4:partOf"),
        seed.edge("e2", "v1", "d1", "r4:derivedFrom"),
        seed.edge("e3", "v2", "d1", "r4:derivedFrom", status="proposed"),
        seed.edge("e4", "d1", "c1", "mentions"),
        seed.edge("e5", "i1", "m1", "r4:about"),
        seed.edge("e6", "m1", "d1", "r4:cites"),
        # Edges of this graph that reach into the other graph's nodes.
        seed.edge("e7", "v1", "o1", "r4:derivedFrom"),
        seed.edge("e8", "o1", "c1", "r4:about"),
        seed.edge("e9", "o1", "o2", "r4:partOf", graph=seed.other_graph),
    ]
    return nodes, edges


@pytest.fixture
def seeded() -> Iterator[Seeded]:
    seed = Seeded()
    seed.insert(*_path_rows(seed))
    try:
        yield seed
    finally:
        seed.remove()


def _path(seed: Seeded, client: TestClient, a: str, b: str, **params: Any) -> Any:
    return client.get(
        f"/umrs/knowledge/graphs/{params.pop('graph', seed.graph)}/path",
        params={"a": seed.nid(a), "b": seed.nid(b), **params},
        headers=seed.headers,
    )


def _routes(seed: Seeded, response: Any) -> list[list[str]]:
    assert response.status_code == 200, response.text
    assert len(response.content) <= PATH_CAP_BYTES
    suffix = f"-{seed.tag}"
    return [
        [node["id"].removesuffix(suffix) for node in path["nodes"]]
        for path in response.json()["paths"]
    ]


@needs_pg
def test_path_returns_the_shortest_paths_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    response = _path(seeded, client, "i1", "v2")
    assert _routes(seeded, response) == [["i1", "m1", "d1", "v2"], ["i1", "v1", "d1", "v2"]]
    page = response.json()
    assert (page["found"], page["depth"], page["shown"], page["omitted"]) == (True, 3, 2, 0)
    # A legacy edge (no relation class) is walked under its written relation.
    legacy = _path(seeded, client, "v2", "c1").json()["paths"][0]["edges"]
    assert [edge["relation"] for edge in legacy] == ["r4:derivedFrom", "mentions"]


@needs_pg
def test_path_tags_tiers_and_cleans_labels_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    one = _path(seeded, client, "i1", "v2", rels="r4:partOf,r4:derivedFrom").json()
    nodes, edges = one["paths"][0]["nodes"], one["paths"][0]["edges"]
    assert [(e["relation"], e["direction"], e["tier"]) for e in edges] == [
        ("r4:partOf", "outgoing", "established"),
        ("r4:derivedFrom", "outgoing", "established"),
        ("r4:derivedFrom", "incoming", "proposed"),
    ]
    assert edges[2]["id"] == seeded.nid("e3")
    assert (nodes[0]["label"], nodes[0]["class"]) == ("Image one", "r4:Image")
    assert [node["tier"] for node in nodes][3] == "proposed"


@needs_pg
def test_path_follows_the_requested_direction_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    forward = _path(seeded, client, "i1", "d1", direction="outgoing")
    assert _routes(seeded, forward) == [["i1", "m1", "d1"], ["i1", "v1", "d1"]]
    against = _path(seeded, client, "d1", "i1", direction="outgoing").json()
    assert (against["found"], against["code"]) == (False, "kg_path_not_found")
    back = _path(seeded, client, "d1", "i1", direction="incoming")
    assert _routes(seeded, back) == [["d1", "m1", "i1"], ["d1", "v1", "i1"]]


@needs_pg
def test_path_depth_relation_filter_and_same_node_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    shallow = _path(seeded, client, "i1", "v2", max_depth=2).json()
    limited = (shallow["found"], shallow["depth_limit_reached"], shallow["code"])
    assert limited == (False, True, "kg_path_depth_exceeded")
    only = _path(seeded, client, "i1", "v2", rels="r4:partOf, r4:derivedFrom")
    assert _routes(seeded, only) == [["i1", "v1", "d1", "v2"]]
    same = _path(seeded, client, "d1", "d1").json()
    assert (same["found"], same["depth"]) == (True, 0)


@needs_pg
def test_path_never_leaves_its_graph_and_does_not_leak_pg(seeded: Seeded, monkeypatch: Any) -> None:
    client = seeded.client(monkeypatch)
    foreign = _path(seeded, client, "v1", "o1")
    unknown = _path(seeded, client, "v1", "no-such")
    both_unknown = _path(seeded, client, "nope", "no-such")
    assert foreign.status_code == unknown.status_code == both_unknown.status_code == 404
    assert foreign.content == unknown.content == both_unknown.content
    assert seeded.nid("o1") not in foreign.text
    # v1 → o1 → c1 are two edges of this graph through the other graph's
    # node: never a path here. Without "mentions" nothing else joins them.
    assert _routes(seeded, _path(seeded, client, "v1", "c1")) == [["v1", "d1", "c1"]]
    bridged = _path(seeded, client, "v1", "c1", rels="r4:derivedFrom,r4:about").json()
    assert (bridged["found"], bridged["code"]) == (False, "kg_path_not_found")
    other = seeded.client(monkeypatch, seeded.other_graph)
    inside = _path(seeded, other, "o1", "o2", graph=seeded.other_graph)
    assert _routes(seeded, inside) == [["o1", "o2"]]


@needs_pg
def test_an_invalidated_edge_is_not_walked_pg(seeded: Seeded, monkeypatch: Any) -> None:
    async def retire(conn: Any) -> None:
        await conn.execute(
            "UPDATE knowledge_edges SET invalidated_at = now() WHERE edge_id = $1",
            seeded.nid("e2"),
        )

    seeded.run(retire)
    routes = _routes(seeded, _path(seeded, seeded.client(monkeypatch), "i1", "v2"))
    assert routes == [["i1", "m1", "d1", "v2"]]


def _lanes(seed: Seeded) -> tuple[list[Any], list[Any]]:
    """Five disjoint four-hop routes from pa to pz, every label long."""
    long = "\u6f22" * 300
    nodes = [seed.node(name, "r4:Dataset", label=long) for name in ("pa", "pz")]
    edges = []
    for lane in range(5):
        names = ["pa", *(f"p{lane}{step}" for step in range(3)), "pz"]
        nodes += [seed.node(name, "r4:Dataset", label=long) for name in names[1:4]]
        edges += [
            seed.edge(f"pe{lane}{i}", names[i], names[i + 1], "r4:derivedFrom") for i in range(4)
        ]
    return nodes, edges


@needs_pg
def test_path_answer_fits_the_cap_with_long_labels_pg(seeded: Seeded, monkeypatch: Any) -> None:
    seeded.insert(*_lanes(seeded))
    response = _path(seeded, seeded.client(monkeypatch), "pa", "pz")
    routes = _routes(seeded, response)  # asserts the byte cap
    page = response.json()
    assert (page["depth"], page["shown"]) == (4, len(routes))
    assert page["shown"] >= 1
    assert page["shown"] + page["omitted"] == PATHS_MAX
    assert {(route[0], route[-1], len(route)) for route in routes} == {("pa", "pz", 5)}
