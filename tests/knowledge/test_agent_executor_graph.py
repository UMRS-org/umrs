"""Regression tests for #207: UMRS loop executor must surface the real
project knowledge graph (nodes + edges) instead of silently injecting
an empty digest into every LLM loop context."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from umrs.knowledge.agent_executor import UmrsAgentIterationExecutor
from umrs.knowledge.link import (
    KnowledgeEdge,
    KnowledgeGraph,
    KnowledgeNode,
    RelationType,
)


def _graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.add_node(KnowledgeNode(node_id="a", node_type="paper", title="MERMAIDs paper"))
    graph.add_node(KnowledgeNode(node_id="b", node_type="dataset", title="seismic data"))
    graph.add_edge(
        KnowledgeEdge(
            source_id="a",
            target_id="b",
            relation_type=RelationType.DERIVES_FROM,
        )
    )
    return graph


def test_load_graph_surfaces_nodes_and_edges() -> None:
    executor = UmrsAgentIterationExecutor(
        project=SimpleNamespace(knowledge_graph=_graph()),
        chat=lambda **_: "{}",
    )
    digest = executor._load_graph()

    ids = {n["id"] for n in digest["nodes"]}
    assert ids == {"a", "b"}
    types = {n["type"] for n in digest["nodes"]}
    assert "paper" in types and "dataset" in types
    assert digest["edges"] == [{"from": "a", "to": "b", "type": "derives_from"}]
    assert "note" not in digest


def test_load_graph_no_graph_reports_note() -> None:
    executor = UmrsAgentIterationExecutor(project=SimpleNamespace(), chat=lambda **_: "{}")
    digest = executor._load_graph()
    assert digest["nodes"] == [] and digest["edges"] == []
    assert digest.get("note") == "knowledge graph unavailable"


def test_parse_reply_accepts_trailing_prose() -> None:
    decision = {
        "hypothesis": "The dataset supports the proposed relation",
        "evidence_ids": ["a"],
        "evaluation": "The graph provides a useful starting point",
        "next_step": "Query the supporting dataset",
    }
    reply = json.dumps(decision) + "\n\nThis is ordinary prose with an unrelated {brace}."

    assert UmrsAgentIterationExecutor._parse_reply(reply) == decision

    executor = UmrsAgentIterationExecutor(
        project=SimpleNamespace(), chat=lambda *_, **__: reply
    )
    summary = executor("loop", 1, "Investigate the relation")
    assert summary["llm"] is True
    assert summary["hypothesis"] == decision["hypothesis"]
    assert summary["next_step"] == decision["next_step"]


def test_parse_reply_decodes_braces_in_strings_and_nested_objects() -> None:
    decision = {
        "hypothesis": "Compare {control} with {treatment}",
        "evidence_ids": ["node-{1}"],
        "evaluation": "A closing } brace belongs to this string",
        "next_step": "Inspect the nested result",
        "context": {"nested": {"label": "an opening { brace"}},
    }

    assert UmrsAgentIterationExecutor._parse_reply(json.dumps(decision)) == decision


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "no JSON object in this reply",
        "[1, 2, 3]",
        '[{"hypothesis": "an array is not a decision"}]',
        'prose [{"hypothesis": "an array is not a decision"}]',
        '{"hypothesis": "unterminated}',
        '{"hypothesis": "trailing comma",}',
    ],
)
def test_parse_reply_retains_parse_error_fallback(reply: str) -> None:
    assert UmrsAgentIterationExecutor._parse_reply(reply) == {
        "_parse_error": True,
        "raw": reply[:200],
    }
