"""Build and reconcile the per-space HNSW indexes (ADR-083 D-2, slice KN-S6).

One partial expression index per registered space, ``hnsw_<space_id>``
(DDL in ``umrs.knowledge.embedding_spaces``: ``hnsw_index_ddl``,
``index_actions``). Each index carries a comment
(``embedding_spaces.index_signature``) naming the space, its dimension, its
modality declaration and its names; a comment that no longer matches or an
invalid index (a failed CONCURRENTLY build) is dropped and rebuilt, and a
retired space's index is dropped.

Builds are an operator step, never a migration: ``umrs-server admin
embedding-space index [--space ID] [--dry-run]`` after a converge (hosted)
or after registering a space (self-hosted). ``CREATE INDEX CONCURRENTLY``
cannot run in a transaction block, so :func:`apply_index_work` needs an
autocommit connection (the CLI's ``index_conn``).

Synchronous, psycopg2-shaped connections; plain cursors (``conn.cursor()``,
rows are tuples). SQL rules: placeholders only for values; the DDL comes
from ``embedding_spaces`` (names validated there).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from umrs.knowledge.embedding_spaces import (
    CODE_INVALID,
    EmbeddingSpace,
    EmbeddingSpaceError,
    IndexState,
    index_actions,
    space_names,
    uncovered_names,
)

#: ``(relname, indisvalid, comment)`` of the named indexes; one parameter,
#: the list of index names.
INDEX_STATE_SQL = (
    "SELECT c.relname, i.indisvalid, obj_description(c.oid, 'pg_class') "
    "FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
    "WHERE c.relkind = 'i' AND c.relname = ANY(%s)"
)
#: Every model name vectors are stored under; no parameter.
STORED_NAMES_SQL = (
    "SELECT DISTINCT model_name FROM knowledge_node_embeddings ORDER BY model_name"
)
#: Stored vector counts grouped by model name and modality; one parameter, the
#: registered names to read. Modality is needed to mirror partial-index predicates.
VECTOR_COUNT_SQL = (
    "SELECT model_name, modality, count(*) FROM knowledge_node_embeddings "
    "WHERE model_name = ANY(%s) GROUP BY model_name, modality"
)
#: Actual index validity and relation size; one parameter, the index names.
INDEX_CAPACITY_SQL = (
    "SELECT c.relname, i.indisvalid, pg_relation_size(c.oid) "
    "FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
    "WHERE c.relkind = 'i' AND c.relname = ANY(%s)"
)
CODE_NEEDS_AUTOCOMMIT = "knowledge.embedding_space_index_needs_autocommit"
#: The installed pgvector version; no parameter, one row or none.
PGVECTOR_VERSION_SQL = "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
#: ``hnsw.iterative_scan`` arrived in pgvector 0.8.0 (ADR-083 D-2).
MIN_PGVECTOR = (0, 8, 0)
CODE_PGVECTOR_TOO_OLD = "knowledge.embedding_space_index_pgvector_too_old"

Actions = Callable[[EmbeddingSpace, IndexState], tuple[str, ...]]
Uncovered = Callable[[EmbeddingSpace, Iterable[str]], tuple[str, ...]]


@dataclass(frozen=True)
class IndexWork:
    """The statements one space's index needs, in order."""

    space_id: str
    index_name: str
    statements: tuple[str, ...]


def read_index_states(
    conn: Any, spaces: Sequence[EmbeddingSpace]
) -> dict[str, IndexState]:
    """``{space_id: IndexState}`` for every space in ``spaces`` (task
    kn-s6-02).

    With no spaces: return ``{}`` WITHOUT touching ``conn``. Otherwise ONE
    statement: ``cur = conn.cursor()``; ``cur.execute(INDEX_STATE_SQL,
    ([s.index_name for s in spaces],))``; ``cur.fetchall()``. A row
    ``(relname, indisvalid, comment)`` belongs to the space whose
    ``index_name == relname`` and becomes ``IndexState(exists=True,
    valid=bool(indisvalid), comment=comment)`` (``comment`` as returned,
    None stays None). A space without a row gets ``IndexState()`` (not
    existing). Rows naming no space in ``spaces`` are ignored."""
    if not spaces:
        return {}

    cur = conn.cursor()
    cur.execute(INDEX_STATE_SQL, ([space.index_name for space in spaces],))
    space_by_index = {space.index_name: space for space in spaces}
    states = {space.space_id: IndexState() for space in spaces}
    for relname, indisvalid, comment in cur.fetchall():
        space = space_by_index.get(relname)
        if space is not None:
            states[space.space_id] = IndexState(
                exists=True, valid=bool(indisvalid), comment=comment
            )
    return states


def _capacity_row(
    space: EmbeddingSpace,
    counts: dict[str, dict[str | None, int]],
    indexes: dict[str, tuple[Any, Any]],
) -> dict[str, Any]:
    """Map one space's count and catalog row to the stats JSON shape."""
    index = indexes.get(space.index_name)
    vector_count = sum(
        count
        for name in space_names(space)
        for modality, count in counts.get(name, {}).items()
        if (
            modality is None
            or len(space.modalities) != 1
            or modality == space.modalities[0]
        )
    )
    return {
        "space_id": space.space_id,
        "vector_count": vector_count,
        "dimension": space.dimension,
        "index_name": space.index_name,
        "index_present": index is not None,
        "index_valid": bool(index[0]) if index is not None else None,
        "index_size_bytes": int(index[1]) if index is not None else None,
    }


def capacity_metrics(
    conn: Any, spaces: Sequence[EmbeddingSpace]
) -> list[dict[str, Any]]:
    """Read stored vector counts and actual index capacity for ``spaces``.

    Counts include each space's current and legacy model names, restricted to
    its one declared modality when it has one. Multi-modality spaces count all
    modalities of their registered names. Index rows come directly from
    PostgreSQL catalogs, so an absent index has null validity and size rather
    than being inferred from the desired plan. This function only executes
    SELECT statements.
    """
    if not spaces:
        return []
    names = list(dict.fromkeys(name for space in spaces for name in space_names(space)))
    cur = conn.cursor()
    cur.execute(VECTOR_COUNT_SQL, (names,))
    counts: dict[str, dict[str | None, int]] = {}
    for row in cur.fetchall():
        # Older instrumented connections returned (model_name, count). The
        # query above always returns modality; retain their result shape for
        # callers with such a connection double.
        if len(row) == 2:
            name, count = row
            modality = None
        else:
            name, modality, count = row
        counts.setdefault(name, {})[modality] = int(count)
    cur.execute(INDEX_CAPACITY_SQL, ([space.index_name for space in spaces],))
    indexes = {name: (valid, size) for name, valid, size in cur.fetchall()}
    return [_capacity_row(space, counts, indexes) for space in spaces]


def plan_index_work(
    spaces: Sequence[EmbeddingSpace],
    states: dict[str, IndexState],
    *,
    only: Sequence[str] | None = None,
    actions: Actions = index_actions,
) -> list[IndexWork]:
    """The work that brings every space's index up to date (task kn-s6-02).

    ``only`` (when not None/empty) restricts the plan to those space ids;
    an id in ``only`` that names no space in ``spaces`` raises
    ``EmbeddingSpaceError`` with code ``CODE_INVALID`` (import both from
    ``umrs.knowledge.embedding_spaces``) and a message naming the id.
    For each selected space, in the order of ``spaces``:
    ``statements = actions(space, states.get(space.space_id, IndexState()))``;
    a space with no statements is left out; else append
    ``IndexWork(space.space_id, space.index_name, statements)``."""
    selected = _selected_spaces(spaces, only)
    work: list[IndexWork] = []
    for space in selected:
        statements = actions(space, states.get(space.space_id, IndexState()))
        if statements:
            work.append(IndexWork(space.space_id, space.index_name, statements))
    return work


def _selected_spaces(
    spaces: Sequence[EmbeddingSpace], only: Sequence[str] | None
) -> list[EmbeddingSpace]:
    """``spaces`` restricted to the ids in ``only`` (all when None/empty),
    in the order of ``spaces``; an unknown id raises ``CODE_INVALID``."""
    if not only:
        return list(spaces)
    known_ids = {space.space_id for space in spaces}
    for space_id in only:
        if space_id not in known_ids:
            raise EmbeddingSpaceError(
                CODE_INVALID, f"unknown embedding space id {space_id!r}"
            )
    wanted = set(only)
    return [space for space in spaces if space.space_id in wanted]


def apply_index_work(conn: Any, work: Sequence[IndexWork]) -> list[str]:
    """Run every statement of ``work`` in order; return them, in order (task
    kn-s6-02).

    ``conn.autocommit`` must be True (``getattr(conn, "autocommit", False)``):
    otherwise raise ``RuntimeError`` whose message starts with
    ``CODE_NEEDS_AUTOCOMMIT`` and run nothing. One ``cur = conn.cursor()``;
    ``cur.execute(statement)`` (no parameters) per statement. A failing
    statement propagates its exception (statements after it do not run)."""
    if getattr(conn, "autocommit", False) is not True:
        raise RuntimeError(
            f"{CODE_NEEDS_AUTOCOMMIT}: index statements require an autocommit "
            "connection"
        )

    cur = conn.cursor()
    executed = []
    for item in work:
        for statement in item.statements:
            cur.execute(statement)
            executed.append(statement)
    return executed


def _version(text: str) -> tuple[int, ...]:
    """``"0.8.1"`` → ``(0, 8, 1)``; a part without leading digits counts 0."""
    parts = []
    for part in str(text).split("."):
        digits = re.match(r"\d+", part)
        parts.append(int(digits.group()) if digits else 0)
    return tuple(parts)


def _builds(work: Sequence[IndexWork]) -> bool:
    return any(s.startswith("CREATE INDEX") for item in work for s in item.statements)


def require_iterative_scan(conn: Any, work: Sequence[IndexWork]) -> None:
    """Refuse work that builds an index pgvector cannot read filtered.

    Before pgvector 0.8.0 there is no ``hnsw.iterative_scan``: a filtered
    read that the planner sends through ``hnsw_<space>`` stops after
    ``ef_search`` index candidates, so a small project in a big space gets
    fewer than ``k`` rows, silently (KN-S6 review). Without the index the
    read stays an exact scan, so refusing the build keeps answers right.
    Work without a ``CREATE INDEX`` (drops, comments) passes unread."""
    if not _builds(work):
        return
    cur = conn.cursor()
    cur.execute(PGVECTOR_VERSION_SQL)
    rows = cur.fetchall()
    found = str(rows[0][0]) if rows else ""
    if not found or _version(found) < MIN_PGVECTOR:
        need = ".".join(str(n) for n in MIN_PGVECTOR)
        raise EmbeddingSpaceError(
            CODE_PGVECTOR_TOO_OLD,
            f"pgvector {found or 'absent'} has no hnsw.iterative_scan; "
            f"upgrade to {need} or later before building indexes",
        )


def stored_model_names(conn: Any) -> list[str]:
    """Every distinct stored ``model_name`` (task kn-s6-02): ``cur =
    conn.cursor()``; ``cur.execute(STORED_NAMES_SQL)``; ``[str(row[0]) for
    row in cur.fetchall()]``."""
    cur = conn.cursor()
    cur.execute(STORED_NAMES_SQL)
    return [str(row[0]) for row in cur.fetchall()]


def coverage_warnings(
    spaces: Sequence[EmbeddingSpace],
    stored: Iterable[str],
    *,
    uncovered: Uncovered = uncovered_names,
) -> list[str]:
    """One line per ACTIVE space with stored names outside its index (task
    kn-s6-02).

    ``stored`` is read once into a list. For each space in order, skipping
    retired ones (``not space.active``): ``names = uncovered(space,
    stored_list)``; when non-empty append exactly
    ``f"{space.space_id}: vectors stored under {', '.join(names)} are outside "
    f"{space.index_name}; register them as legacy names and rerun index"``."""
    stored_list = list(stored)
    warnings = []
    for space in spaces:
        if not space.active:
            continue
        names = uncovered(space, stored_list)
        if names:
            warnings.append(
                f"{space.space_id}: vectors stored under {', '.join(names)} are outside "
                f"{space.index_name}; register them as legacy names and rerun index"
            )
    return warnings
