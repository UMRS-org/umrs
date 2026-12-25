"""The review state of the rows that a bundle import writes (ADR-084 D-1, D-2).

A bundle row states its ``tier``. It arrives in that tier when the importer
may establish knowledge in the target (a person who may write the project:
the rule of the establish routes). The rows of any other importer, an agent
above all, arrive proposed whatever the bundle says, one without a tier too:
otherwise an agent only had to leave the field out.

An established row keeps the bundle's ``review`` (who established it at the
source, and the evidence), with ``imported_by``: that name is of the source,
and this is who let it in here. A proposed row has no reviewer.

A bundle from before the field states nothing. Its rows arrive as established,
as they always did, and are counted ``not_stated``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, TypeVar

from .store import KnowledgeEdge, KnowledgeNode

Row = TypeVar("Row", KnowledgeNode, KnowledgeEdge)

ESTABLISHED = "established"
PROPOSED = "proposed"
NOT_STATED = "not_stated"


def _confidence(row: dict[str, Any]) -> float:
    return max(0.0, min(1.0, float(row.get("confidence") or 0.0)))


class Arrivals:
    """In which state each row of one import arrives, and how many did."""

    def __init__(self, may_establish: bool, imported_by: str = "") -> None:
        self._may_establish = may_establish
        self._imported_by = imported_by
        self.counts = {ESTABLISHED: 0, PROPOSED: 0, NOT_STATED: 0}

    def state(self, row: dict[str, Any]) -> str:
        """A tier that is no known value is not a review: proposed."""
        if not self._may_establish:
            return PROPOSED
        if "tier" not in row:
            return NOT_STATED
        return ESTABLISHED if row["tier"] == ESTABLISHED else PROPOSED

    def count(self, row: dict[str, Any]) -> None:
        self.counts[self.state(row)] += 1

    def artifact(self, row: dict[str, Any]) -> dict[str, bool]:
        """The extra argument of ``KnowledgeStore.insert_artifact``."""
        return {"proposed": True} if self.state(row) == PROPOSED else {}

    def arrive(self, item: Row, row: dict[str, Any]) -> Row:
        """The node or edge as it is written."""
        proposed = self.state(row) == PROPOSED
        content = item.content
        review = content.get("review") if isinstance(content, dict) else None
        if review is not None:
            content = {key: value for key, value in content.items() if key != "review"}
            if not proposed:
                content["review"] = self._let_in(review)
        return replace(
            item,
            status=PROPOSED if proposed else ESTABLISHED,
            confidence=_confidence(row),
            content=content,
        )

    def _let_in(self, review: Any) -> Any:
        if not isinstance(review, dict) or not self._imported_by:
            return review
        return {**review, "imported_by": self._imported_by}


__all__ = ["Arrivals"]
