"""The writer-side refusal (ADR-083 D-1, slice KN-S5).

:func:`require_writer_space` runs on the embed writer's asyncpg connection,
inside the artifact's transaction, before any vector is written:

1. read every registry row (active and retired);
2. resolve the model name among them; an empty registry (no row at all, a
   state no migration leaves) stands for the bundled space alone, so a
   database the migration has not seeded yet keeps the shipped default;
3. on a miss, consult the site file's ``knowledge.embedding_spaces``: a
   declared space that the registry does not already hold (same
   ``space_id`` or ``model_name``, in any status — a retired row is never
   resurrected) is inserted and admitted, unless one of its names belongs
   to another row (any status), which raises ``EmbeddingSpaceError``
   (``CODE_NAME_TAKEN``) and inserts nothing;
4. otherwise refuse with :class:`UnregisteredEmbeddingModel`.

The site-file reader is passed in (``site_spaces``) and called only on a
miss, so a write under a registered model never reads the site file.
The requested modality defaults to ``text``; a resolved space must declare
it, or the guard raises ``EmbeddingSpaceError`` (``CODE_MODALITY``) before
any site-declared row is inserted.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

from umrs.knowledge import embedding_space_store
from umrs.knowledge.embedding_spaces import (
    BUNDLED_SPACE,
    CODE_EXISTS,
    CODE_MODALITY,
    COLUMNS,
    SOURCE_SITE,
    STATUS_ACTIVE,
    TABLE,
    EmbeddingRegistryUnavailable,
    EmbeddingSpace,
    EmbeddingSpaceError,
    UnregisteredEmbeddingModel,
    require_names_free,
    resolve_space,
    space_from_row,
    space_to_row,
)

SELECT_SPACES_SQL = f"SELECT {', '.join(COLUMNS)} FROM {TABLE} ORDER BY space_id"
INSERT_IF_ABSENT_SQL = (
    f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES ("
    + ", ".join(f"${i}" for i in range(1, len(COLUMNS) + 1))
    + ") ON CONFLICT DO NOTHING"
)

SiteSpaces = Callable[[], Sequence[EmbeddingSpace]]


async def read_spaces(conn: Any) -> list[EmbeddingSpace]:
    """Every registry row (asyncpg ``conn``). A missing table raises
    :class:`EmbeddingRegistryUnavailable` naming the migrate verb."""
    try:
        rows = await conn.fetch(SELECT_SPACES_SQL)
    except Exception as exc:  # named by class: no asyncpg import here
        if type(exc).__name__ == "UndefinedTableError":
            raise EmbeddingRegistryUnavailable(
                f"{TABLE} is missing: run `umrs-server admin migrate`"
            ) from exc
        raise
    return [space_from_row(row) for row in rows]


def _seedable(
    declared: Sequence[EmbeddingSpace], registry: Sequence[EmbeddingSpace]
) -> list[EmbeddingSpace]:
    """Declared spaces the registry holds no row for (by id or model name)."""
    ids = {s.space_id for s in registry}
    names = {s.model_name for s in registry}
    return [s for s in declared if s.space_id not in ids and s.model_name not in names]


def _as_site_row(space: EmbeddingSpace) -> EmbeddingSpace:
    from dataclasses import replace

    return replace(space, status=STATUS_ACTIVE, source=SOURCE_SITE)


def _resolve_concurrent_seed(
    candidate: EmbeddingSpace, registry: list[EmbeddingSpace], model_name: str
) -> EmbeddingSpace:
    """Resolve a row that won the insert race, never the local candidate."""
    stored = next((row for row in registry if row.space_id == candidate.space_id), None)
    require_names_free(candidate, registry or [BUNDLED_SPACE])
    if (
        stored is not None
        and dataclasses.replace(
            stored, status=candidate.status, source=candidate.source
        )
        != candidate
    ):
        raise EmbeddingSpaceError(
            CODE_EXISTS,
            f"embedding space {candidate.space_id!r} already exists with a different "
            "encoder definition",
        )
    resolved = resolve_space(model_name, registry)
    if resolved is None or resolved.space_id != candidate.space_id:
        raise UnregisteredEmbeddingModel(model_name)
    return resolved


def require_modality(space: EmbeddingSpace, modality: str) -> EmbeddingSpace:
    """Return ``space`` only when it declares the requested modality."""
    if modality not in space.modalities:
        raise EmbeddingSpaceError(
            CODE_MODALITY,
            f"embedding space {space.space_id!r} does not declare modality {modality!r}",
        )
    return space


async def require_writer_space(
    conn: Any, model_name: str, *, site_spaces: SiteSpaces, modality: str = "text"
) -> EmbeddingSpace:
    """The active space ``model_name`` belongs to, seeding a site-declared
    one on first use; else :class:`UnregisteredEmbeddingModel`.

    ``modality`` defaults to text for existing knowledge writers. A space
    must explicitly declare any other requested modality.
    """
    registry = await read_spaces(conn)
    space = resolve_space(model_name, registry or [BUNDLED_SPACE])
    if space is not None:
        return require_modality(space, modality)
    candidates = [_as_site_row(s) for s in _seedable(site_spaces(), registry)]
    space = resolve_space(model_name, candidates)
    if space is None:
        raise UnregisteredEmbeddingModel(model_name)
    # A declared space reusing a name another row (any status) owns is
    # refused, not seeded: the seed would make that name ambiguous for every
    # writer, or revive a retired space's model under a new id.
    require_names_free(space, registry or [BUNDLED_SPACE])
    require_modality(space, modality)
    result = await conn.execute(INSERT_IF_ABSENT_SQL, *space_to_row(space))
    if result != "INSERT 0 0":
        return space
    registry = await read_spaces(conn)
    return require_modality(
        _resolve_concurrent_seed(space, registry, model_name), modality
    )


def require_writer_space_sync(
    conn: Any, model_name: str, *, site_spaces: SiteSpaces, modality: str = "text"
) -> EmbeddingSpace:
    """Synchronous psycopg2 counterpart of :func:`require_writer_space`.

    The caller owns the transaction. Registry reads and any site-declared
    seed use the synchronous store helpers, while resolution and refusal
    stay identical to the async writer guard.
    """
    registry = embedding_space_store.list_spaces(conn, include_retired=True)
    space = resolve_space(model_name, registry or [BUNDLED_SPACE])
    if space is not None:
        return require_modality(space, modality)
    candidates = [_as_site_row(s) for s in _seedable(site_spaces(), registry)]
    space = resolve_space(model_name, candidates)
    if space is None:
        raise UnregisteredEmbeddingModel(model_name)
    # Keep the empty-registry bundled-space fallback when seeding through
    # the store, whose own conflict check sees only actual registry rows.
    require_names_free(space, registry or [BUNDLED_SPACE])
    require_modality(space, modality)
    inserted = embedding_space_store.seed_spaces(conn, [space])
    if inserted:
        return space
    registry = embedding_space_store.list_spaces(conn, include_retired=True)
    return require_modality(
        _resolve_concurrent_seed(space, registry, model_name), modality
    )
