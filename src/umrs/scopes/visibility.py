"""Which tagged knowledge rows a reader sees (ADR-108 D-4 "Reads", S-W3b).

A write under a work-level scope lands proposed and tagged with the level's
path (``scope_path``, migration 0151). One predicate decides who reads it:

- an established row, and an untagged row (the root scope), as before;
- a tagged proposal only inside its own scope and the scopes beneath it, and
  only for a caller of the row's own project;
- **a caller without a scope sees no tagged proposal** in an answer (retrieve,
  query, graph reads, counts). The review surfaces (the review inbox, the
  by-id reads with ``review=1``, the artifact listings) use
  :meth:`ReadScope.for_review`: there a caller without a scope sees every row
  of the project, with its tier and its scope;
- **a discarded row** (``discard_event``, migration 0179) shows nowhere, not even
  on a review surface, until a person establishes it.

The predicate only narrows: the project (and graph) filter of each statement
stays the outer one. The path comes from the verified token
(``umrs.api.scope_tokens.read_scope``), never from a request field, and it
reaches SQL only as a bound parameter. Pure: no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


def current_sql(alias: str, *, tier: str = "status") -> str:
    """The row was not discarded with its scope (S-W3c), or was established."""
    a = f"{alias}." if alias else ""
    return f"({a}{tier} = 'established' OR {a}discard_event IS NULL)"


def visible_sql(alias: str, project: str, paths: str, *, tier: str = "status") -> str:
    """The row predicate over ``alias`` ("" for none). ``project`` and
    ``paths`` are placeholders: the caller's project, then its scope and the
    ancestors (text[]). ``tier`` is the tier column: ``status`` on nodes and
    edges, ``tier`` on artifacts."""
    a = f"{alias}." if alias else ""
    return (
        f"({a}{tier} = 'established' OR ({a}discard_event IS NULL "
        f"AND ({a}scope_path IS NULL "
        f"OR ({a}project_id = {project} AND {a}scope_path = ANY({paths}::text[])))))"
    )


def shared_sql(alias: str = "", *, tier: str = "status") -> str:
    """:func:`visible_sql` for the reader without a scope, with no parameter:
    what a copy that leaves the project may hold (a knowledge bundle)."""
    a = f"{alias}." if alias else ""
    return (
        f"({a}{tier} = 'established' OR "
        f"({a}discard_event IS NULL AND {a}scope_path IS NULL))"
    )


def edge_visible_sql(alias: str, project: str, paths: str) -> str:
    """:func:`visible_sql` for an edge: the edge and both of its ends. The
    placeholders appear twice, in the same order."""
    end = visible_sql("scope_end", project, paths)
    return _with_ends(alias, visible_sql(alias, project, paths), end)


def _with_ends(alias: str, edge: str, end: str) -> str:
    """``edge`` holds for the edge, and ``end`` for each of its nodes."""
    a = f"{alias}." if alias else "knowledge_edges."
    return (
        f"({edge} AND NOT EXISTS ("
        "SELECT 1 FROM knowledge_nodes scope_end "
        f"WHERE scope_end.node_id IN ({a}source_id, {a}target_id) "
        f"AND {end} IS NOT TRUE))"
    )


@dataclass(frozen=True)
class ReadScope:
    """One reader: its project and its scope path (None: no scope)."""

    project_id: str = ""
    path: str | None = None
    #: A review surface read without a scope: no tagged row is hidden.
    everything: bool = False
    #: With ``everything``: except the discarded rows.
    review: bool = False

    @property
    def params(self) -> tuple[str, list[str]]:
        """The values of the ``project`` and ``paths`` placeholders."""
        # Late: the knowledge package itself imports this module.
        from umrs.knowledge.scope_overlay import scope_lineage

        return self.project_id, list(scope_lineage(self.path or ""))

    def for_review(self) -> ReadScope:
        """This reader on a review surface."""
        unscoped = self.path is None
        return replace(self, everything=unscoped, review=unscoped)

    def rows(
        self, alias: str = "", *, first: int | None = None, tier: str = "status"
    ) -> tuple[str, list[Any]]:
        """``(predicate, params)``: ``%s`` placeholders, or ``$first`` and
        ``$first+1`` when ``first`` is given."""
        if self.everything:
            return (current_sql(alias, tier=tier) if self.review else "TRUE"), []
        return visible_sql(alias, *_marks(first), tier=tier), list(self.params)

    def edges(
        self, alias: str = "", *, first: int | None = None
    ) -> tuple[str, list[Any]]:
        """:meth:`rows` for an edge and both of its ends."""
        if self.review:
            return _with_ends(alias, current_sql(alias), current_sql("scope_end")), []
        if self.everything:
            return "TRUE", []
        repeat = 2 if first is None else 1
        return edge_visible_sql(alias, *_marks(first)), list(self.params) * repeat


def _marks(first: int | None) -> tuple[str, str]:
    return ("%s", "%s") if first is None else (f"${first}", f"${first + 1}")


#: A reader without a scope: established and untagged rows only.
NO_SCOPE = ReadScope()
#: The server's own work: no row is hidden.
EVERY_ROW = ReadScope(everything=True)

__all__ = [
    "EVERY_ROW",
    "NO_SCOPE",
    "ReadScope",
    "current_sql",
    "edge_visible_sql",
    "shared_sql",
    "visible_sql",
]
