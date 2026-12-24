"""Retention of declined knowledge proposals (ADR-118 D-6, migration 0173).

A declined proposal is deleted once its decision is older than 90 days, or
than its project's ``declined_proposal_retention_days``. Every other proposal
stays, and so does a declined one without a decision time. The same statement
adds the deleted rows to the graph's ``purged_declined_proposals``, which the
acceptance rate counts.

The purge runs as a pass of the orchestrator janitor. To see what is due
without deleting anything: ``python -m umrs.knowledge.proposal_retention``.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from datetime import datetime
from typing import Any

from umrs.knowledge.graph_registry import _SyncPoolStore

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 90
#: Most proposals one pass deletes; the next pass takes the rest.
BATCH = 500
PASS_NAME = "declined_proposals"

# A NULL decided_at compares as NULL, so such a row is never due.
_DUE = """
  FROM knowledge_graph_proposals p
  JOIN knowledge_graphs g ON g.graph_id = p.target_graph_id
  LEFT JOIN projects pr ON pr.project_id = g.project_id
 WHERE p.status = 'declined'
   AND p.decided_at < COALESCE(%s::timestamptz, now())
       - COALESCE(pr.declined_proposal_retention_days, %s) * interval '24 hours'
"""

_COUNT_SQL = f"""
SELECT COALESCE(g.project_id, '') AS project_id, COUNT(*) AS n
{_DUE}
 GROUP BY 1
"""

# SKIP LOCKED: several server processes run the pass on one database.
_PURGE_SQL = f"""
WITH due AS (
SELECT p.proposal_id
{_DUE}
 ORDER BY p.decided_at
 LIMIT %s
   FOR UPDATE OF p SKIP LOCKED
), gone AS (
DELETE FROM knowledge_graph_proposals p USING due
 WHERE p.proposal_id = due.proposal_id
RETURNING p.target_graph_id
), counted AS (
UPDATE knowledge_graphs g
   SET purged_declined_proposals = g.purged_declined_proposals + c.n
  FROM (SELECT target_graph_id, COUNT(*) AS n FROM gone GROUP BY 1) c
 WHERE g.graph_id = c.target_graph_id
RETURNING g.project_id, c.n
)
SELECT COALESCE(project_id, '') AS project_id, SUM(n) AS n FROM counted GROUP BY 1
"""


class ProposalRetention(_SyncPoolStore):
    """Counts and purges the declined proposals that are due.

    Both answers map a project id to a number; ``""`` holds the graphs
    without a project. *now* defaults to the database's clock.
    """

    def due(self, now: datetime | None = None) -> dict[str, int]:
        """The dry run: how many proposals are due; deletes nothing."""
        return self._counts(_COUNT_SQL, (now, DEFAULT_RETENTION_DAYS))

    def purge(self, now: datetime | None = None, limit: int = BATCH) -> dict[str, int]:
        """Delete at most *limit* due proposals, oldest decision first."""
        counts = self._counts(_PURGE_SQL, (now, DEFAULT_RETENTION_DAYS, limit))
        for project_id, n in sorted(counts.items()):
            logger.info(
                "proposal retention: project %s: %d declined proposals purged",
                project_id or "(none)",
                n,
            )
        return counts

    def _counts(self, sql: str, params: tuple[Any, ...]) -> dict[str, int]:
        with self._cursor() as cur:
            cur.execute(sql, params)
            return {row["project_id"]: int(row["n"]) for row in cur.fetchall()}


def wire_janitor(janitor: Any, pool_of: Callable[[], Any]) -> None:
    """Purge on every janitor cycle; without a database the pass does nothing."""

    def retention_pass() -> dict[str, int]:
        pool = pool_of()
        return ProposalRetention(pool).purge() if pool is not None else {}

    janitor.add_periodic_pass(PASS_NAME, retention_pass)


def main() -> int:
    """Print the proposals due per project as JSON (dry run)."""
    from umrs.shared.pg import get_default_sync_pool

    pool = get_default_sync_pool()
    if pool is None:
        print("proposal retention: no database configured", file=sys.stderr)
        return 2
    print(json.dumps({"dry_run": True, "due": ProposalRetention(pool).due()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
