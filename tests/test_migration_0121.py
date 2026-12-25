"""ADR-093 D-14: migration 0121, the graph bridge lane's label index.

The lane (``graph_lane``) is index-ready, and above
``LABEL_SCAN_MAX_ROWS`` semantic nodes it reports ``unavailable`` unless
``LABEL_INDEX`` exists (review profiles-graph-4, 2026-10-10). These tests pin
the index to the lane's own expression and predicate, so the planner can use
it. The integration test (``--db-url`` / ``UMRS_TEST_DB_URL``) applies the file
inside a rolled-back transaction and checks that the link statement reaches
the index.
"""

from __future__ import annotations

import os
import re
from typing import Any

import pytest
from umrs import migrations
from umrs.knowledge.retrieval import graph_lane
from umrs.knowledge.retrieval.types import RetrieveSpec

MIGRATION = migrations.MIGRATIONS_DIR / "0121_knowledge_nodes_semantic_label_fts.sql"


def _code() -> str:
    """The file without ``--`` comment lines."""
    lines = MIGRATION.read_text().splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("--"))


def test_0121_is_the_only_migration_with_its_number_and_follows_0120() -> None:
    versions = [version for version, _ in migrations.get_migration_files()]
    assert versions.count("0121") == 1
    assert dict(migrations.get_migration_files())["0121"] == MIGRATION
    assert versions.index("0121") == versions.index("0120") + 1


def test_0121_builds_the_index_the_lane_names() -> None:
    statement = re.search(
        r"CREATE INDEX IF NOT EXISTS (\w+)\s+ON knowledge_nodes USING gin \((.+)\)\s+"
        r"WHERE node_id LIKE '([^']+)';",
        _code(),
    )
    assert statement, "0121 must build one partial GIN index on knowledge_nodes"
    name, expression, prefix = statement.groups()
    assert name == graph_lane.LABEL_INDEX
    # The lane matches labels on this expression; the planner needs the same.
    lane_expression = graph_lane._LABEL_TSV.replace("n.label", "label")
    assert expression.replace("'english'::regconfig", "'english'") == lane_expression
    # The lane's scope binds the same prefix the partial predicate holds.
    _where, params = graph_lane._semantic_where(RetrieveSpec(queries=("q",), project_id="p"))
    assert prefix == f"{graph_lane.SEMANTIC_PREFIX}%" and prefix in params


def test_0121_runs_inside_the_runners_transaction() -> None:
    # The runner switches a file mentioning CONCURRENTLY to autocommit.
    assert "CONCURRENTLY" not in _code().upper()
    assert [s.split()[0].upper() for s in migrations._split_statements(_code()) if s.strip()] == [
        "CREATE"
    ]


# ── integration: a real Postgres (skipped without a database URL) ────────────


@pytest.fixture()
def pg_conn(request: pytest.FixtureRequest) -> Any:
    psycopg2 = pytest.importorskip("psycopg2")
    url = request.config.getoption("--db-url") or os.environ.get("UMRS_TEST_DB_URL")
    if not url:
        pytest.skip("no database URL (--db-url / UMRS_TEST_DB_URL)")
    conn = psycopg2.connect(url)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('knowledge_nodes') IS NOT NULL")
            if not cur.fetchone()[0]:
                pytest.skip("knowledge_nodes is absent: migrate the test database first")
        yield conn
    finally:
        conn.rollback()
        conn.close()


# Every other index on knowledge_nodes that a bitmap path could take instead,
# i.e. all but the constraint-backed ones (the primary key) and 0121's own.
_COMPETING_INDEXES_SQL = (
    "SELECT i.indexrelid::regclass::text FROM pg_index i"
    " WHERE i.indrelid = 'knowledge_nodes'::regclass"
    " AND i.indexrelid <> to_regclass(%s)"
    " AND NOT EXISTS (SELECT 1 FROM pg_constraint c WHERE c.conindid = i.indexrelid)"
)


def _leave_only_the_label_index(cur: Any) -> None:
    """Drop the competing indexes inside the test's (rolled-back) transaction.

    With seqscan and indexscan off the planner still picks among bitmap paths
    by cost, and the costs follow whatever statistics autovacuum last left on
    the worker's knowledge_nodes: CI 2026-11-23 (UMRS-org run 45203275970)
    took idx_node_type plus a filter instead of the label index. A committed
    ``ANALYZE knowledge_nodes`` on the empty table reproduces it every time.
    Without the alternatives, the plan names the label index exactly when the
    lane's statement can use it, whatever the statistics say.
    """
    cur.execute(_COMPETING_INDEXES_SQL, (graph_lane.LABEL_INDEX,))
    for (name,) in cur.fetchall():
        cur.execute(f"DROP INDEX {name}")


def _label_index_conditions(plan: str) -> list[str]:
    """The ``Index Cond`` lines under each bitmap scan of ``LABEL_INDEX``.

    With the competing indexes gone, the planner can still scan the whole
    partial index on its ``node_id LIKE`` predicate alone (review 2026-11-24:
    an index on a different text-search config passed that way). Only an
    ``Index Cond`` carrying the lane's ``to_tsvector`` match proves the link
    statement's label match reaches the index.
    """
    conditions: list[str] = []
    scan_indent = None
    for line in plan.splitlines():
        indent = len(line) - len(line.lstrip())
        if f"Bitmap Index Scan on {graph_lane.LABEL_INDEX}" in line:
            scan_indent = indent
        elif scan_indent is not None and indent > scan_indent and "Index Cond:" in line:
            conditions.append(line.strip())
        elif scan_indent is not None and indent <= scan_indent:
            scan_indent = None
    return conditions


def test_label_index_conditions_reads_only_the_label_scan() -> None:
    plan = (
        f"  ->  Bitmap Index Scan on {graph_lane.LABEL_INDEX}  (cost=0.00..1.00)\n"
        "        Index Cond: (to_tsvector('english'::regconfig, x) @@ $8)\n"
        "  ->  Bitmap Index Scan on idx_other  (cost=0.00..1.00)\n"
        "        Index Cond: (node_type = 'concept'::text)\n"
        f"  ->  Bitmap Index Scan on {graph_lane.LABEL_INDEX}  (cost=0.00..3986.00)\n"
    )
    assert _label_index_conditions(plan) == [
        "Index Cond: (to_tsvector('english'::regconfig, x) @@ $8)"
    ]


@pytest.mark.integration
def test_0121_applies_and_the_link_statement_reaches_it(pg_conn: Any) -> None:
    spec = RetrieveSpec(queries=("q",), project_id="g121-it")
    where, params = graph_lane._semantic_where(spec)
    with pg_conn.cursor() as cur:
        cur.execute(MIGRATION.read_text())
        cur.execute("SELECT to_regclass(%s) IS NOT NULL", (graph_lane.LABEL_INDEX,))
        assert cur.fetchone()[0]
        _leave_only_the_label_index(cur)
        cur.execute("SET LOCAL enable_seqscan = off")
        cur.execute("SET LOCAL enable_indexscan = off")
        mention, seen = spec.reads.edges("e")
        sql = graph_lane._LINK_SQL.format(where=where, mention=mention)
        cur.execute("EXPLAIN " + sql, ["zeolite adsorption", *params, *params, *seen, 8])
        plan = "\n".join(row[0] for row in cur.fetchall())
    assert f"Bitmap Index Scan on {graph_lane.LABEL_INDEX}" in plan, plan
    conditions = _label_index_conditions(plan)
    assert any("to_tsvector" in condition for condition in conditions), plan
