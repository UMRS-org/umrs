"""The knowledge graph a workflow run names for its outputs (plan slice K5).

One rule, asked twice: when the run is accepted (a trigger or a plan), and
again by each job that writes the outputs, because access can change while
the run waits. A graph the person may not write reads as unknown, so the
answer never says whether another project has it. Nothing here creates a
graph.

No umrs.api or umrs.server imports (foundation boundary).
"""

from __future__ import annotations

import logging
from typing import Any

from umrs.knowledge.access_scope import CallerScope, graph_writable
from umrs.knowledge.graph_registry import GraphRegistryStore, KnowledgeGraphMeta

logger = logging.getLogger(__name__)

#: The refusals, as ``umrs_protocol.errors.WORKFLOWS_ERRORS`` names them.
REFUSAL_CODES = frozenset(
    {
        "workflows.unknown_graph",
        "workflows.graph_not_active",
        "workflows.graph_not_supported",
        "workflows.graph_unavailable",
    }
)


class RunGraphRefused(ValueError):
    """The run may not name this graph; ``code`` is one of
    :data:`REFUSAL_CODES`."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.code = f"workflows.{reason}"


def _in_project(pool: Any, user_id: str, project_id: str, is_admin: bool) -> bool:
    """Whether the person is still in the run's project. Where membership is
    not enforced (ADR-097 D-4), the gateway's word at the trigger is all
    there is."""
    from umrs.admin.account_cascade import membership_enforced
    from umrs.shared.storage.user_buckets import is_live_member

    if is_admin or not membership_enforced():
        return True
    return is_live_member(user_id, project_id, pool=pool)


def _writable(
    pool: Any, graph_ref: str, user_id: str, project_id: str
) -> list[KnowledgeGraphMeta]:
    """The graphs *graph_ref* (an id or a name) may mean for this run: of its
    own project, or of no project (a personal or system graph). The admin bit
    is the user record's, the only one a job can read later."""
    from umrs.shared.hpc_user_work_access import user_is_admin

    is_admin = user_is_admin(user_id)
    if not _in_project(pool, user_id, project_id, is_admin):
        return []
    caller = CallerScope(user_id=user_id, project_id=project_id, is_admin=is_admin)
    return [
        graph
        for graph in GraphRegistryStore(pool).graph_candidates(graph_ref)
        if (graph.project_id or project_id) == project_id
        and graph_writable(
            kind=graph.kind,
            project_id=graph.project_id,
            owner_id=graph.owner_id,
            caller=caller,
        )
    ]


def writable_run_graph(
    pool: Any, graph_ref: str, *, user_id: str, project_id: str
) -> str:
    """The id of the active graph *graph_ref* names, when the person may write
    it from *project_id*; else :class:`RunGraphRefused`."""
    try:
        found = _writable(pool, graph_ref, user_id, project_id)
    except Exception as exc:
        # The database text stays in the log, never in a reply.
        logger.warning("graph %r of a run cannot be checked", graph_ref, exc_info=True)
        raise RunGraphRefused(
            "graph_unavailable", f"graph {graph_ref!r} cannot be checked now; try again"
        ) from exc
    if not found:
        raise RunGraphRefused(
            "unknown_graph", f"unknown graph {graph_ref!r}, or one you may not write"
        )
    if found[0].status != "active":
        raise RunGraphRefused(
            "graph_not_active", f"graph {graph_ref!r} is {found[0].status}"
        )
    return found[0].graph_id


def admitted_run_graph(
    pool: Any, graph_ref: Any, *, user_id: str, project_id: str | None
) -> str | None:
    """:func:`writable_run_graph` for a run being accepted; None when it names
    no graph. *project_id* is the verified project: a caller without one (a
    ZMQ client) cannot name a graph."""
    if not graph_ref:
        return None
    if not project_id:
        raise RunGraphRefused(
            "graph_not_supported",
            "graph_id needs a verified project: trigger the workflow over HTTP",
        )
    if pool is None:
        raise RunGraphRefused(
            "graph_not_supported", "graph_id needs the durable job store"
        )
    return writable_run_graph(
        pool, str(graph_ref), user_id=user_id, project_id=project_id
    )


__all__ = [
    "REFUSAL_CODES",
    "RunGraphRefused",
    "admitted_run_graph",
    "writable_run_graph",
]
