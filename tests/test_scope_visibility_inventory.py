"""ADR-108 D-4 (S-W3b): no reader of the tiered tables forgets the scope.

``knowledge_nodes``, ``knowledge_edges`` and ``knowledge_artifacts`` hold the
unreviewed work of every loop, tagged with its scope. A new statement that
reads them without the visibility predicate mixes that work into everybody's
answers, and no other test would notice. Two source scans keep the list
closed: each function or SQL constant that reads a tiered table, and each
``KnowledgeStore`` a route builds.

Not seen here: a table name that reaches the SQL as a parameter
(``FROM {table}``: the bundle import, the establish routes' row placement).
"""

from __future__ import annotations

import ast
import inspect
import re
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "umrs"
_READS = re.compile(r"(?<!DELETE )\b(?:FROM|JOIN)\s+knowledge_(?:nodes|edges|artifacts)\b")
#: The predicate as it shows in a statement: a slot its caller fills from
#: ``ReadScope``, or one of the functions that render it.
_PREDICATE = re.compile(
    r"\{\{?\w*visible\}|\{[nef]_rows\}|\{mention\}"
    r"|(?:visible|shared)_sql\(|scope_sql\(|reads\.(?:rows|edges)\("
)

#: Statements whose WHERE clause comes whole from a gate: reader -> the
#: function that builds the gate, which must read the caller's scope.
GATED = {
    "api/knowledge_query.py::_graph_lane_sql": "api/knowledge_query.py::_GraphSearchBackend.search_knowledge_graph",
    "api/knowledge_query.py::_EmbeddingsSearchBackend._table_reader_hits": (
        "api/knowledge_query.py::_EmbeddingsSearchBackend._gate"
    ),
    "knowledge/agent_find.py::run_find": "knowledge/agent_find.py::compile_find",
    **dict.fromkeys(
        (
            "knowledge/retrieval/ann.py::_FROM",
            "knowledge/retrieval/dense.py::_FROM",
            "knowledge/retrieval/dense.py::_LEGACY_TAIL",
            "knowledge/retrieval/calibrate.py::_PROBE_SQL",
            "knowledge/retrieval/calibrate.py::_COUNT_SQL",
            "knowledge/retrieval/graph_lane.py::_SCOPE_SQL",
            "knowledge/retrieval/graph_lane.py::_LINK_SQL",
            "knowledge/retrieval/graph_lane.py::_HOP_SQL",
            "knowledge/retrieval/lexical.py::_scope_rows",
            "knowledge/retrieval/lexical.py::_frequencies",
            "knowledge/retrieval/lexical.py::_search_sql",
            "knowledge/retrieval/lexical.py::_ident_sql",
        ),
        "knowledge/retrieval/dense.py::gate_clause",
    ),
}

_WRITE = "a write or its precondition: it must see the row it would change"
_MAINTENANCE = "maintenance over whole projects, no caller's answer"
_BY_ID = "reads rows whose ids already passed the predicate"
_HIDDEN_LATER = "a health check over every row; _HIDDEN_SQL takes out what the reader does not see"
#: What reads without the predicate, and why. A key is a file or a reader.
EXCLUDED = {
    "api/a2l.py::_linkable_knowledge_id": _WRITE,
    "api/job_receipt.py::_KNOWLEDGE_ARTIFACTS_SQL": (
        "the receipt of one job, behind the job's own access rule"
    ),
    "api/knowledge_lineage.py::_ancestors": _BY_ID,
    "api/rag_retrieve.py::_PROJECT_GRAPHS_SQL": "graph ids, read only to leave graphs out",
    "api/rag_spine.py::_SOURCE_REFS_SQL": _BY_ID,
    "jobs/knowledge_adapters.py": _WRITE,
    "jobs/knowledge_ocr_chain.py": _WRITE,
    "jobs/reindex.py": _MAINTENANCE,
    "knowledge/access_scope.py::artifact_alive_predicate": "whether the row's artifact exists",
    "knowledge/artifact_delete.py": _WRITE,
    "knowledge/bundle_a2l.py::_LOCAL_SQL": _WRITE,
    "knowledge/bundle_collisions.py": _WRITE,
    "knowledge/bundle_export.py::_REDACTED_NODES_SQL": "ids of erased rows, read only to leave them out",
    "knowledge/bundle_graphs.py::_GRAPHS_SQL": "graph ids, read only to leave graphs out",
    "knowledge/bundle_graphs.py::_ARTIFACTS_SQL": "ids and tiers for the rows that the export reads",
    "knowledge/bundle_left_out.py::COUNT_SQL": "counts what a bundle leaves out; no id and no text",
    "knowledge/contribution_backfill.py": _MAINTENANCE,
    "knowledge/contributions.py::KEEP_UNTRACED_SQL": _WRITE,
    "knowledge/contributions.py::_ARTIFACT_STORED_SQL": _WRITE,
    "knowledge/contributions.py::_STORED_SAVE_ORIGINS_SQL": _WRITE,
    "knowledge/embedding_metadata.py": _MAINTENANCE,
    "knowledge/node_embedding_backfill.py": _MAINTENANCE,
    "knowledge/orphan_repair.py": _MAINTENANCE,
    "knowledge/plane_reconciler.py::_DOCS_SQL": _HIDDEN_LATER,
    "knowledge/plane_reconciler.py::_CHUNKS_SQL": _HIDDEN_LATER,
    "knowledge/plane_reconciler.py::_VECTORS_SQL": _HIDDEN_LATER,
    "knowledge/redaction.py": "an erasure by an admin must reach the rows of every scope",
    "knowledge/retrieval/backfill.py": _MAINTENANCE,
    "knowledge/scope_decisions.py": _WRITE,
    "knowledge/scope_tagging.py": _WRITE,
    "knowledge/typed_write.py": _WRITE,
    "scopes/visibility.py": "the predicate itself",
    **{
        f"knowledge/store.py::{name}": _WRITE
        for name in (
            "_EDGE_FOR_PROMOTION_SQL",
            "_NODE_FOR_PROMOTION_SQL",
            "_COPY_REVIEWED_ALIASES_SQL",
            "_COPY_PROMOTED_ALIAS_SQL",
            "_PROMOTE_ARTIFACT_SQL",
            "KnowledgeStore.active_artifact_for",
            "KnowledgeStore.establish_node",
            "KnowledgeStore.artifacts_by_canonical_document",
            "KnowledgeStore.artifacts_missing_identity",
        )
    },
    # Entity resolution proposes same_as pairs over the whole graph; a pair
    # with a hidden end is hidden by the edge rule of every reader.
    "knowledge/store.py::_SEMANTIC_NODES_SQL": _WRITE,
    "knowledge/store.py::_SAME_AS_PAIRS_SQL": _WRITE,
    "knowledge/store.py::KnowledgeStore.nearest_node_ids": _WRITE,
    "knowledge/store.py::KnowledgeStore.nearest_label_neighbours": _WRITE,
    "knowledge/store.py::KnowledgeStore.benchmark_node_status": "a scoring job's own check",
    "knowledge/store.py::KnowledgeStore.get_artifact": "no route calls it",
}
#: Route modules that build a store only to write with it.
WRITE_STORES = {"api/bundle_restore.py", "api/rag.py"}


def _units(body: list[ast.stmt], prefix: str = "") -> Iterator[tuple[str, ast.AST]]:
    """Each function, method and assignment of a module, by its name."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            yield from _units(node.body, f"{node.name}.")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + node.name, node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            yield prefix + ast.unparse(target), node


def _code(node: ast.AST) -> str:
    """The unit's source without its docstring."""
    has_doc = not isinstance(node, (ast.Assign, ast.AnnAssign))
    doc = ast.get_docstring(node) if has_doc else None
    if doc is not None:
        node.body = node.body[1:] or [ast.Pass()]  # type: ignore[attr-defined]
    return ast.unparse(node)


@cache
def _sources() -> dict[str, str]:
    """``path::name`` -> source, over every module that names a tiered table."""
    found = {}
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(SRC).as_posix()
        for name, node in _units(tree.body):
            found[f"{rel}::{name}"] = _code(node)
    return found


def _readers() -> dict[str, str]:
    return {key: code for key, code in _sources().items() if _READS.search(code)}


def _excluded(key: str) -> bool:
    return key in EXCLUDED or key.split("::")[0] in EXCLUDED


def test_every_reader_of_a_tiered_table_uses_the_predicate() -> None:
    bare = [
        key
        for key, code in _readers().items()
        if not (_PREDICATE.search(code) or key in GATED or _excluded(key))
    ]
    assert not bare, (
        f"{bare} read knowledge rows without umrs.scopes.visibility: another "
        "scope's unreviewed proposals would show. Use ReadScope.rows/edges."
    )


@pytest.mark.parametrize("target", ["BARE", "BARE: str"])
def test_a_bare_sql_constant_is_a_reader_however_it_is_written(target: str) -> None:
    body = ast.parse(f'{target} = "SELECT label FROM knowledge_nodes"').body
    assert [(name, bool(_READS.search(_code(node)))) for name, node in _units(body)] == [
        ("BARE", True)
    ]


def test_every_gate_reads_the_callers_scope() -> None:
    sources = _sources()
    for gate in set(GATED.values()):
        assert re.search(r"reads\.rows\(|scope_sql\(", sources[gate]), gate


def test_the_exclusions_name_readers_that_exist() -> None:
    """A stale entry would silently excuse the next reader of that name."""
    readers = set(_readers())
    known = readers | {key.split("::")[0] for key in readers}
    assert set(EXCLUDED) | set(GATED) <= known


def test_a_route_that_reads_through_the_store_names_its_reader() -> None:
    """``KnowledgeStore(pool)`` sees every row: the server's own work only."""
    bare = [
        key
        for key, code in _sources().items()
        if key.startswith("api/")
        and re.search(r"\bKnowledgeStore\((?![^()]*(?:\([^()]*\)[^()]*)*reads=)", code)
        and key.split("::")[0] not in WRITE_STORES
        and "SpineKnowledgeStore(" not in code
    ]
    assert not bare, f"{bare} build a KnowledgeStore without reads=read_scope(request)"


def test_the_routes_store_helper_makes_each_caller_name_its_reader() -> None:
    """Its ``reads`` once defaulted to every row, so a route that forgot it
    showed every scope's proposals and the test above did not see it."""
    from umrs.api.knowledge_graphs import _knowledge_store

    assert inspect.signature(_knowledge_store).parameters["reads"].default is inspect.Parameter.empty
    everything = {key for key, code in _sources().items() if re.search(r"\bEVERY_ROW\)", code)}
    assert everything == {
        "api/knowledge_graphs.py::establish_node",
        "api/knowledge_graphs.py::establish_edge",
        # The graph of a chunk under review, before the reviewer's rights are checked.
        "api/rag_retrieve.py::_review_reads",
        # The operator's command line, with a DSN of its own.
        "knowledge/plane_reconciler.py::main",
    }
