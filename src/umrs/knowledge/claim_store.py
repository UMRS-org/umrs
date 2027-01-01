"""Durable claim currency and evidence history (ADR-081 D-7).

``knowledge_claims`` keeps the scientific claim separate from the mutable
status of scientific-memory entries.  A claim has one functional coordinate
(``graph_id``, ``subject``, ``property``, ``qualifier``); the partial unique
index in migration 0184 permits only one current row at that coordinate.

The store exposes explicit history-changing operations: ``supersede_claim``
and ``retract_claim``, plus the one-way ``candidate`` to ``current`` promotion
through ``transition_claim``.  Supersession locks the named predecessor,
changes that row to ``superseded`` and inserts its replacement in one
transaction.  Retraction changes only the lifecycle and timestamp.  No
operation deletes a claim or makes a retracted/superseded claim current again.

The pool is an asyncpg pool.  JSON values are passed as Python values, as in
``knowledge.store``; the shared pool installs the symmetric JSON/JSONB codecs.
"""

from __future__ import annotations

import enum
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from typing import Any

from umrs.scopes.visibility import EVERY_ROW

from .graph_registry import default_graph_id


class ClaimLifecycle(str, enum.Enum):
    """The four values admitted by migration 0184."""

    CANDIDATE = "candidate"
    CURRENT = "current"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"


# There is intentionally no transition back to current from either historical
# state.  ``current -> superseded`` is performed by supersede_claim, which also
# supplies the replacement and writes both history links.
_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "candidate": frozenset({"current", "retracted"}),
    # Superseded is reachable only through supersede_claim, which also writes
    # the replacement and the two history links in the same transaction.
    "current": frozenset({"retracted"}),
    "superseded": frozenset(),
    "retracted": frozenset(),
}


class ClaimError(ValueError):
    """Base class for claim validation and transition failures."""


class ClaimNotFoundError(LookupError, ValueError):
    """The requested claim does not belong to the requested project."""


class ClaimTransitionError(ClaimError):
    """A lifecycle transition is not allowed by ADR-081."""

    def __init__(self, claim_id: str, from_lifecycle: str, to_lifecycle: str) -> None:
        self.claim_id = claim_id
        self.from_lifecycle = from_lifecycle
        self.to_lifecycle = to_lifecycle
        super().__init__(
            f"Invalid claim transition for {claim_id!r}: "
            f"{from_lifecycle!r} -> {to_lifecycle!r}"
        )


class ClaimConflictError(ClaimError):
    """The claim id, node id, or one-current-claim rule conflicts."""


@dataclass(frozen=True)
class Claim:
    """A row in ``knowledge_claims``.

    The field order follows migration 0184.  ``stated_at`` and the two audit
    timestamps may be omitted on a new claim; the store supplies UTC values.
    ``evidence_refs`` is a JSONB array of durable evidence identifiers, not a
    JSON object containing embedded evidence.
    """

    claim_id: str
    project_id: str
    graph_id: str
    node_id: str
    kind: str
    subject: str
    property: str
    qualifier: str = ""
    value: Any = None
    unit: str | None = None
    polarity: str = "positive"
    statement: str = ""
    stated_at: datetime | None = None
    source_section: str | None = None
    source_span: Any = None
    method: str = ""
    lifecycle: str = "candidate"
    superseded_by: str | None = None
    revision_of: str | None = None
    evidence_refs: list[str] = field(default_factory=list)
    created_by: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ``KnowledgeClaim`` reads naturally beside ``KnowledgeNode`` and keeps the
# short ``Claim`` name available for callers constructing rows.
KnowledgeClaim = Claim

_CLAIM_COLUMNS = (
    "claim_id",
    "project_id",
    "graph_id",
    "node_id",
    "kind",
    "subject",
    "property",
    "qualifier",
    "value",
    "unit",
    "polarity",
    "statement",
    "stated_at",
    "source_section",
    "source_span",
    "method",
    "lifecycle",
    "superseded_by",
    "revision_of",
    "evidence_refs",
    "created_by",
    "created_at",
    "updated_at",
)
_SELECT_COLUMNS = ", ".join(_CLAIM_COLUMNS)
_INSERT_CLAIM_SQL = f"""INSERT INTO knowledge_claims
    ({_SELECT_COLUMNS})
    VALUES ({", ".join(f"${i}" for i in range(1, len(_CLAIM_COLUMNS) + 1))})"""
_SELECT_CLAIM_SQL = (
    f"SELECT {_SELECT_COLUMNS} FROM knowledge_claims "
    "WHERE project_id = $1 AND claim_id = $2"
)
_LOCK_CLAIM_SQL = _SELECT_CLAIM_SQL + " FOR UPDATE"
_SELECT_CURRENT_SQL = (
    f"SELECT {_SELECT_COLUMNS} FROM knowledge_claims "
    "WHERE project_id = $1 AND graph_id = $2 AND subject = $3 "
    "AND property = $4 AND qualifier = $5 AND lifecycle = 'current' "
    "ORDER BY stated_at DESC, claim_id DESC LIMIT 1"
)
_LINKAGE_SQL = """SELECT n.node_id
    FROM knowledge_nodes AS n
    JOIN knowledge_graphs AS g ON g.graph_id = n.graph_id
    WHERE n.project_id = $1 AND n.graph_id = $2 AND n.node_id = $3
    AND g.project_id = $1 AND {visible}"""
_LEGACY_LINKAGE_SQL = """SELECT n.node_id
    FROM knowledge_nodes AS n
    JOIN knowledge_graphs AS g ON g.graph_id = $2
    WHERE n.project_id = $1 AND n.node_id = $3
    AND (n.graph_id = $2 OR n.graph_id = '')
    AND g.project_id = $1 AND {visible}"""
_SUPERSEDE_PREDECESSOR_SQL = """UPDATE knowledge_claims
    SET lifecycle = 'superseded', superseded_by = $3, updated_at = $4
    WHERE project_id = $1 AND claim_id = $2
      AND lifecycle = 'current' AND superseded_by IS NULL"""
_RETRACT_CLAIM_SQL = """UPDATE knowledge_claims
    SET lifecycle = 'retracted', updated_at = $3
    WHERE project_id = $1 AND claim_id = $2
      AND lifecycle IN ('candidate', 'current')"""
_TRANSITION_CLAIM_SQL = """UPDATE knowledge_claims
    SET lifecycle = $3, updated_at = $4
    WHERE project_id = $1 AND claim_id = $2 AND lifecycle = $5"""
_ACTIVATE_REPLACEMENT_SQL = """UPDATE knowledge_claims
    SET lifecycle = 'current', updated_at = $3
    WHERE project_id = $1 AND claim_id = $2 AND lifecycle = 'candidate'"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _claim_from_row(row: Any) -> Claim:
    data = dict(row)
    values: dict[str, Any] = {}
    for item in fields(Claim):
        if item.name in data:
            values[item.name] = data[item.name]
    # The shared asyncpg pool has already decoded JSONB.  Do not json.loads a
    # second time: a JSON string such as "10" must remain a string.
    values["evidence_refs"] = list(values.get("evidence_refs") or [])
    return Claim(**values)


def _claim_dict(claim: Claim) -> dict[str, Any]:
    return {item.name: getattr(claim, item.name) for item in fields(Claim)}


def _validate_replacement(predecessor: Claim, candidate: Claim) -> None:
    if candidate.claim_id == predecessor.claim_id:
        raise ClaimConflictError("a replacement must have a new claim_id")
    if candidate.node_id == predecessor.node_id:
        raise ClaimConflictError("a replacement must have a new node_id")
    coordinates = ("project_id", "graph_id", "subject", "property", "qualifier")
    if any(
        getattr(candidate, name) != getattr(predecessor, name) for name in coordinates
    ):
        raise ClaimError(
            "supersession must preserve project, graph and functional coordinate"
        )
    if candidate.lifecycle not in {"candidate", "current"}:
        raise ClaimTransitionError(candidate.claim_id, candidate.lifecycle, "current")


def _coerce_claim(
    value: Claim | Mapping[str, Any] | None, extra: Mapping[str, Any]
) -> Claim:
    if isinstance(value, Claim):
        if extra:
            raise TypeError("pass either a Claim or claim fields, not both")
        return value
    if value is not None and not isinstance(value, Mapping):
        raise TypeError("claim must be a Claim or a mapping of claim fields")
    data = dict(value or {})
    data.update(extra)
    return Claim(**data)


def _evidence_refs(value: Any) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ClaimError("evidence_refs must be a JSON array of string identifiers")
    refs: list[str] = []
    for ref in value:
        if not isinstance(ref, str) or not ref:
            raise ClaimError("evidence_refs must contain only non-empty strings")
        if ref not in refs:
            refs.append(ref)
    return refs


def _merged_evidence(old: Sequence[str], new: Any) -> list[str]:
    return _evidence_refs([*old, *_evidence_refs(new)])


def _prepare_new(claim: Claim) -> Claim:
    if claim.lifecycle not in {"candidate", "current"}:
        raise ClaimTransitionError(claim.claim_id, "(new)", claim.lifecycle)
    if claim.superseded_by is not None or claim.revision_of is not None:
        raise ClaimError("history links are written by supersede_claim")
    now = _utcnow()
    return replace(
        claim,
        qualifier=claim.qualifier or "",
        stated_at=claim.stated_at or now,
        evidence_refs=_evidence_refs(claim.evidence_refs),
        created_at=claim.created_at or now,
        updated_at=claim.updated_at or now,
    )


def _claim_params(claim: Claim) -> tuple[Any, ...]:
    return tuple(getattr(claim, name) for name in _CLAIM_COLUMNS)


def _affected(result: Any) -> int:
    try:
        return int(str(result).split()[-1])
    except (IndexError, TypeError, ValueError):
        return 0


def _is_unique_violation(exc: BaseException) -> bool:
    return getattr(exc, "sqlstate", None) == "23505"


async def _assert_linkage(conn: Any, claim: Claim) -> None:
    """Require the node and graph to belong to the claim's project.

    Migration 0184 has independent foreign keys, so they alone do not enforce
    this relationship.  The check runs in the caller's transaction, including
    for a replacement inserted during supersession.
    """
    # This is a write-time integrity check, not a caller-facing knowledge
    # read: a claim may link to a proposed node in its own project.  Keep the
    # explicit scope predicate required for every tiered-table read; the
    # project and graph predicates above still prevent cross-project linkage.
    reads = EVERY_ROW
    legacy_default = claim.graph_id == default_graph_id(claim.project_id)
    sql = _LEGACY_LINKAGE_SQL if legacy_default else _LINKAGE_SQL
    visible, scope_params = reads.rows("n", first=4)
    row = await conn.fetchrow(
        sql.format(visible=visible),
        claim.project_id,
        claim.graph_id,
        claim.node_id,
        *scope_params,
    )
    if row is None:
        raise ClaimError("claim node and graph must belong to the claim project")


class ClaimStore:
    """Asyncpg store for project-scoped claims and their currency history.

    A connection-bound store leaves transaction ownership with its caller.
    """

    def __init__(self, pool: Any = None, *, conn: Any = None) -> None:
        if (pool is None) == (conn is None):
            raise ValueError("ClaimStore needs exactly one pool or connection")
        self._pool = pool
        self._conn = conn

    @asynccontextmanager
    async def _connection(self, *, write: bool = False) -> AsyncIterator[Any]:
        """Use the caller's connection, or acquire a pool connection."""
        if self._conn is not None:
            yield self._conn
            return
        if write:
            async with self._pool.acquire() as conn, conn.transaction():
                yield conn
            return
        async with self._pool.acquire() as conn:
            yield conn

    async def create_claim(
        self,
        claim: Claim | Mapping[str, Any] | None = None,
        **claim_fields: Any,
    ) -> Claim:
        """Insert a candidate or current claim without changing any other row."""
        prepared = _prepare_new(_coerce_claim(claim, claim_fields))
        async with self._connection(write=True) as conn:
            await _assert_linkage(conn, prepared)
            try:
                await conn.execute(_INSERT_CLAIM_SQL, *_claim_params(prepared))
            except Exception as exc:
                if _is_unique_violation(exc):
                    raise ClaimConflictError(
                        f"claim {prepared.claim_id!r} conflicts with an existing claim"
                    ) from exc
                raise
        return prepared

    async def get_claim(self, project_id: str, claim_id: str) -> Claim | None:
        """Read one claim only when it belongs to ``project_id``."""
        async with self._connection() as conn:
            row = await conn.fetchrow(_SELECT_CLAIM_SQL, project_id, claim_id)
        return _claim_from_row(row) if row is not None else None

    async def get_current_claim(
        self,
        project_id: str,
        graph_id: str,
        subject: str,
        property: str,
        qualifier: str = "",
    ) -> Claim | None:
        """Read the current claim at one project/graph functional coordinate."""
        async with self._connection() as conn:
            row = await conn.fetchrow(
                _SELECT_CURRENT_SQL, project_id, graph_id, subject, property, qualifier
            )
        return _claim_from_row(row) if row is not None else None

    async def list_claims(
        self,
        project_id: str,
        graph_id: str | None = None,
        lifecycle: str | None = None,
    ) -> list[Claim]:
        """List project claims, optionally narrowed by graph and lifecycle."""
        sql = f"SELECT {_SELECT_COLUMNS} FROM knowledge_claims WHERE project_id = $1"
        params: list[Any] = [project_id]
        if graph_id is not None:
            params.append(graph_id)
            sql += f" AND graph_id = ${len(params)}"
        if lifecycle is not None:
            if lifecycle not in _ALLOWED_TRANSITIONS:
                raise ClaimError(f"unknown claim lifecycle {lifecycle!r}")
            params.append(lifecycle)
            sql += f" AND lifecycle = ${len(params)}"
        sql += " ORDER BY created_at, claim_id"
        async with self._connection() as conn:
            rows = await conn.fetch(sql, *params)
        return [_claim_from_row(row) for row in rows]

    async def supersede_claim(
        self,
        project_id: str,
        claim_id: str,
        replacement: Claim | Mapping[str, Any] | None = None,
        **replacement_fields: Any,
    ) -> Claim:
        """Replace exactly one current predecessor in a single transaction.

        A mapping is applied over the predecessor, so a caller can provide just
        the new ids and changed scientific fields.  A ``Claim`` is a complete
        replacement.  In either form project, graph and functional coordinate
        must remain identical; old evidence is retained and new refs are added
        in deterministic order.
        """
        async with self._connection(write=True) as conn:
            row = await conn.fetchrow(_LOCK_CLAIM_SQL, project_id, claim_id)
            if row is None:
                raise ClaimNotFoundError(
                    f"claim {claim_id!r} not found in project {project_id!r}"
                )
            predecessor = _claim_from_row(row)
            if predecessor.lifecycle != "current":
                raise ClaimTransitionError(
                    claim_id, predecessor.lifecycle, "superseded"
                )
            now = _utcnow()
            new_claim = self._replacement(
                predecessor, replacement, replacement_fields, now
            )
            # Both self-references are immediate FKs and the current index is
            # unique.  Stage the successor as a candidate, link the old row to
            # that existing row, then promote it after the old row is history.
            staged = replace(
                new_claim, lifecycle="candidate", created_at=now, updated_at=now
            )
            await _assert_linkage(conn, staged)
            try:
                await conn.execute(_INSERT_CLAIM_SQL, *_claim_params(staged))
                result = await conn.execute(
                    _SUPERSEDE_PREDECESSOR_SQL,
                    project_id,
                    claim_id,
                    new_claim.claim_id,
                    now,
                )
                if _affected(result) != 1:
                    raise ClaimTransitionError(
                        claim_id, predecessor.lifecycle, "superseded"
                    )
                result = await conn.execute(
                    _ACTIVATE_REPLACEMENT_SQL, project_id, new_claim.claim_id, now
                )
                if _affected(result) != 1:
                    raise ClaimTransitionError(
                        new_claim.claim_id, "candidate", "current"
                    )
            except Exception as exc:
                if _is_unique_violation(exc):
                    raise ClaimConflictError(
                        f"replacement {new_claim.claim_id!r} conflicts with an existing claim"
                    ) from exc
                raise
            return new_claim

    @staticmethod
    def _replacement(
        predecessor: Claim,
        replacement: Claim | Mapping[str, Any] | None,
        extra: Mapping[str, Any],
        now: datetime,
    ) -> Claim:
        if isinstance(replacement, Claim):
            if extra:
                raise TypeError("pass either a replacement Claim or fields, not both")
            candidate = replacement
        else:
            if replacement is not None and not isinstance(replacement, Mapping):
                raise TypeError("replacement must be a Claim or a mapping")
            data = _claim_dict(predecessor)
            data.update(
                {
                    "created_at": None,
                    "updated_at": None,
                    "stated_at": None,
                    "revision_of": None,
                    "superseded_by": None,
                }
            )
            data.update(dict(replacement or {}))
            data.update(extra)
            candidate = Claim(**data)
        _validate_replacement(predecessor, candidate)
        return replace(
            candidate,
            lifecycle="current",
            superseded_by=None,
            revision_of=predecessor.claim_id,
            evidence_refs=_merged_evidence(
                predecessor.evidence_refs, candidate.evidence_refs
            ),
            stated_at=candidate.stated_at or now,
            created_at=now,
            updated_at=now,
        )

    async def retract_claim(self, project_id: str, claim_id: str) -> Claim:
        """Retract a candidate/current claim, retaining all evidence and links."""
        async with self._connection(write=True) as conn:
            row = await conn.fetchrow(_LOCK_CLAIM_SQL, project_id, claim_id)
            if row is None:
                raise ClaimNotFoundError(
                    f"claim {claim_id!r} not found in project {project_id!r}"
                )
            claim = _claim_from_row(row)
            if "retracted" not in _ALLOWED_TRANSITIONS[claim.lifecycle]:
                raise ClaimTransitionError(claim_id, claim.lifecycle, "retracted")
            now = _utcnow()
            result = await conn.execute(_RETRACT_CLAIM_SQL, project_id, claim_id, now)
            if _affected(result) != 1:
                raise ClaimTransitionError(claim_id, claim.lifecycle, "retracted")
            return replace(claim, lifecycle="retracted", updated_at=now)

    async def transition_claim(
        self, project_id: str, claim_id: str, target: str
    ) -> Claim:
        """Perform a non-superseding lifecycle transition (candidate promotion or retraction)."""
        if target == "retracted":
            return await self.retract_claim(project_id, claim_id)
        if target != "current":
            raise ClaimTransitionError(claim_id, "unknown", target)
        async with self._connection(write=True) as conn:
            row = await conn.fetchrow(_LOCK_CLAIM_SQL, project_id, claim_id)
            if row is None:
                raise ClaimNotFoundError(
                    f"claim {claim_id!r} not found in project {project_id!r}"
                )
            claim = _claim_from_row(row)
            if target not in _ALLOWED_TRANSITIONS[claim.lifecycle]:
                raise ClaimTransitionError(claim_id, claim.lifecycle, target)
            now = _utcnow()
            try:
                result = await conn.execute(
                    _TRANSITION_CLAIM_SQL,
                    project_id,
                    claim_id,
                    target,
                    now,
                    claim.lifecycle,
                )
            except Exception as exc:
                if _is_unique_violation(exc):
                    raise ClaimConflictError(
                        "another current claim has this coordinate"
                    ) from exc
                raise
            if _affected(result) != 1:
                raise ClaimTransitionError(claim_id, claim.lifecycle, target)
            return replace(claim, lifecycle=target, updated_at=now)

    # Short aliases keep the operation names convenient without introducing a
    # second implementation of any transition.
    create = create_claim
    read_claim = get_claim
    current_claim = get_current_claim
    supersede = supersede_claim
    retract = retract_claim


__all__ = [
    "Claim",
    "ClaimConflictError",
    "ClaimError",
    "ClaimLifecycle",
    "ClaimNotFoundError",
    "ClaimStore",
    "ClaimTransitionError",
    "KnowledgeClaim",
]
