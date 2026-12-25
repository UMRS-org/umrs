"""API-side glue for row-carried access scopes (ADR-080).

The policy lives in ``umrs.shared.access_scopes`` (pure). This module binds
it to request identity: the caller's circles come from the shared
``umrs_db_pool``, resolved lazily — only when a ``circle:`` scope actually
decides — and memoized per caller instance.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..shared.access_scopes import (
    AccessListError,
    ResourceCaller,
    scope_admits,
    scopes_admit,
    stored_access_scopes,
    validate_access,
)
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)


def circles_resolver_for(raw_request: Any, user_id: str) -> Callable[[], list[str]]:
    """Lazy circle lookup bound to the request's app pool (0119 authority)."""

    def resolve() -> list[str]:
        app = getattr(raw_request, "app", None)
        pool = getattr(getattr(app, "state", None), "umrs_db_pool", None)
        if pool is None or not user_id:
            return []
        from .circles import circles_for_user

        conn = pool.getconn()
        try:
            return circles_for_user(conn, user_id)
        finally:
            pool.putconn(conn)

    return resolve


def circle_finder_for(raw_request: Any) -> Callable[[str], str | None]:
    """``find_active_circle`` on the request's pool. Unreadable (no pool, a
    database error) answers the ref itself: the share is stored unchecked,
    as before the check existed — a validation, not the access boundary."""

    def find(ref: str) -> str | None:
        app = getattr(raw_request, "app", None)
        pool = getattr(getattr(app, "state", None), "umrs_db_pool", None)
        if pool is None:
            return ref
        from .circles import find_active_circle

        conn = pool.getconn()
        try:
            return find_active_circle(conn, ref)
        except Exception:  # noqa: BLE001 - any database error keeps the old behaviour
            logger.warning("circle lookup failed for %s; share stored unchecked", ref)
            conn.rollback()
            return ref
        finally:
            pool.putconn(conn)

    return find


def resource_caller(
    raw_request: Any, *, user_id: str | None, project_id: str, is_admin: bool
) -> ResourceCaller:
    """A guard caller from verified identity parts (+ lazy circle resolver)."""
    return ResourceCaller(
        user_id=user_id or "",
        project_id=project_id or "",
        is_admin=is_admin,
        circles_resolver=circles_resolver_for(raw_request, user_id or ""),
        circle_finder=circle_finder_for(raw_request),
    )


def checked_access(
    raw: Any,
    caller: ResourceCaller,
    *,
    error: Callable[..., PlatformError],
    name: str = "forbidden",
) -> list[str]:
    """validate_access, or raise the family's typed 403 with the reason."""
    try:
        return validate_access(raw, caller)
    except AccessListError as exc:
        raise_typed(error(name, f"access: {exc}"), cause=None)


# ── KN-S4b (ADR-118 D-8 read side): circles of the graph's own project ────
#
# A circle manager may add ANY user to a circle (circles.add_member checks
# the actor, not the new member), so a ``circle:<project>/<c>`` entry on a
# graph of that project could admit an outsider who was put on the roster
# after the share, past the write-time gate (KN-S4). From 2026-11-24 such an
# entry admits a reader only while the reader is inside the graph's project:
# verified into it, an ADR-097 live member (owned projects included) or an
# admin. ``user:``/``project:``/``system`` entries and circles of OTHER
# projects are unchanged (each was named at write time). Unreadable
# membership answers "outside" (fail closed).
#
# A graph with no project_id (a personal graph) is gated on the project the
# entry names: ``circle:<p>/<c>`` admits only an insider of <p>, so a person
# who left <p> but is still on the roster reads nothing (ADR-118 D-8,
# 2026-12-25). A legacy row of a project kind with a NULL project does not
# depend on its entries: the tier ladder lets every signed-in caller read it.

_INSIDERS_ATTR = "kn_s4b_insiders"


def _live_member(raw_request: Any, user: str, project_id: str) -> bool:
    """ADR-097 D-1: is *user* a live member (or owner) of *project_id*?
    No pool, no user or an unreadable record answers False."""
    from .projects import ProjectStore, live_memberships

    app = getattr(raw_request, "app", None)
    pool = getattr(getattr(app, "state", None), "umrs_db_pool", None)
    if pool is None or not user:
        return False
    conn = pool.getconn()
    try:
        memberships = live_memberships(ProjectStore(conn), user)
    except Exception:  # unreadable is outside (fail closed)
        logger.warning("live membership unreadable for %s", user, exc_info=True)
        memberships = None
    finally:
        try:
            conn.rollback()  # a read must not leave the conn idle in transaction
        finally:
            pool.putconn(conn)
    return project_id in (memberships or [])


def _insider_cache(raw_request: Any) -> dict[tuple[str, str], bool]:
    """Per-request memo of membership answers (a listing asks per graph)."""
    state = getattr(raw_request, "state", None)
    cache = getattr(state, _INSIDERS_ATTR, None)
    if isinstance(cache, dict):
        return cache
    cache = {}
    try:
        setattr(state, _INSIDERS_ATTR, cache)
    except (AttributeError, TypeError):
        pass  # no request state: answer uncached
    return cache


def user_in_project(raw_request: Any, user: str, project_id: str) -> bool:
    """ADR-097 D-1: is *user* a live member (or owner) of *project_id*,
    memoised per request. The ONE membership read of the knowledge gates:
    the KN-S4 share gate, the KN-S4b read gate and ``effective_readers``."""
    if not (user and project_id):
        return False
    cache = _insider_cache(raw_request)
    key = (user, project_id)
    if key not in cache:
        cache[key] = _live_member(raw_request, user, project_id)
    return cache[key]


def project_insider(raw_request: Any, caller: ResourceCaller, project_id: str) -> bool:
    """Is the caller inside *project_id*: an admin, verified into it, or a
    live member (its owner included)?"""
    if caller.is_admin or (project_id and caller.project_id == project_id):
        return True
    return user_in_project(raw_request, caller.user_id, project_id)


def circle_insider_project(circle_ref: str, project_id: str) -> str:
    """The project a reader admitted by ``circle:<circle_ref>`` must be inside
    on a resource of *project_id* ("" = it has no project), or "" when the
    roster alone decides (a circle of another project)."""
    named = circle_ref.partition("/")[0]
    return named if project_id in ("", named) else ""


def _insider_project(scope: Any, project_id: str) -> str:
    """``circle_insider_project`` of one entry; "" for every other kind."""
    if scope.kind != "circle":
        return ""
    return circle_insider_project(scope.id, project_id)


def graph_access_admits(
    raw_request: Any,
    *,
    project_id: str | None,
    stored_access: Any,
    caller: ResourceCaller,
) -> bool:
    """ADR-080 access list of one knowledge graph or Scientific Catalog, with
    KN-S4b: an entry for a circle of the resource's own project, or any circle
    entry when the resource has no project, admits only an insider of the
    circle's project."""
    gated = [
        (scope, _insider_project(scope, project_id or ""))
        for scope in stored_access_scopes(stored_access)
    ]
    if scopes_admit([scope for scope, inside in gated if not inside], caller):
        return True
    return any(
        scope_admits(scope, caller) and project_insider(raw_request, caller, inside)
        for scope, inside in gated
        if inside
    )


# ── ADR-118 D-3 (K-4): a catalog's access list grants read on its graphs ──
#
# ``member_graph_ids`` are free strings nothing checks when a catalog is
# created, so a grant holds only for a graph of the catalog's OWN project:
# otherwise anyone could name a foreign graph in their own catalog and read
# it. Personal and system graphs are never granted this way. A share made
# before the D-8 gate reached catalogs (2026-12-24) opened the catalog row
# only, and any writer could make it. So a reader outside the project needs an
# entry the project owner or an admin confirmed (0169) and a project that is
# ``non_sensitive`` now. A catalog whose project is retired or has no readable
# row grants nothing (fail closed).

_CATALOG_GRANTS_ATTR = "k4_catalog_grants"
_CATALOG_GRANTS_SQL = (
    "SELECT c.catalog_id, c.project_id, c.access, c.member_graph_ids, p.data_class,"
    " c.access_confirmed"
    " FROM scientific_catalogs c JOIN projects p ON p.project_id = c.project_id"
    " WHERE c.status <> 'retired' AND p.status <> 'retired' AND c.access <> '[]'::jsonb"
    " AND c.member_graph_ids <> '[]'::jsonb ORDER BY c.catalog_id"
)


@dataclass(frozen=True)
class CatalogGrant:
    """One shared, non-retired catalog as a source of graph read."""

    catalog_id: str
    project_id: str
    access: list[str]
    graph_ids: frozenset[str]
    # the entries that admit readers outside the project: the confirmed ones,
    # none when the project is not ``non_sensitive``
    outside_access: list[str]


def _outside_access(access: list[str], confirmed: Any, data_class: Any) -> list[str]:
    """The stored entries that hold outside the project."""
    if data_class != "non_sensitive" or not isinstance(confirmed, list):
        return []
    return [entry for entry in access if entry in confirmed]


def _grant_from_row(row: Any) -> CatalogGrant:
    access = row[2] if isinstance(row[2], list) else []
    members = row[3] if isinstance(row[3], list) else []
    return CatalogGrant(
        catalog_id=str(row[0]),
        project_id=str(row[1] or ""),
        access=access,
        graph_ids=frozenset(str(m) for m in members),
        outside_access=_outside_access(access, row[5], row[4]),
    )


def _read_catalog_grants(raw_request: Any) -> tuple[CatalogGrant, ...]:
    """Every shared catalog; no pool or an unreadable table grants nothing."""
    app = getattr(raw_request, "app", None)
    pool = getattr(getattr(app, "state", None), "umrs_db_pool", None)
    if pool is None:
        return ()
    conn = pool.getconn()
    try:
        cur = conn.cursor()
        cur.execute(_CATALOG_GRANTS_SQL)
        return tuple(_grant_from_row(row) for row in cur.fetchall())
    except Exception:  # unreadable grants nothing (fail closed)
        logger.warning("catalog grants unreadable", exc_info=True)
        return ()
    finally:
        pool.putconn(conn)


def catalog_grants(raw_request: Any) -> tuple[CatalogGrant, ...]:
    """The shared catalogs, read once per request (a listing asks per graph)."""
    state = getattr(raw_request, "state", None)
    cached = getattr(state, _CATALOG_GRANTS_ATTR, None)
    if isinstance(cached, tuple):
        return cached
    grants = _read_catalog_grants(raw_request)
    try:
        setattr(state, _CATALOG_GRANTS_ATTR, grants)
    except (AttributeError, TypeError):
        pass  # no request state: answer uncached
    return grants


def _grant_admits(
    raw_request: Any, grant: CatalogGrant, caller: ResourceCaller
) -> bool:
    """The catalog's access list admits the caller, by an entry that holds
    outside the project or as a project insider."""

    def admitted_by(entries: list[str]) -> bool:
        return graph_access_admits(
            raw_request,
            project_id=grant.project_id,
            stored_access=entries,
            caller=caller,
        )

    if not admitted_by(grant.access):
        return False
    return admitted_by(grant.outside_access) or project_insider(
        raw_request, caller, grant.project_id
    )


def _is_project_graph(kind: str, project_id: str | None) -> bool:
    """A graph owned by a collaborative project: not personal, not system."""
    from umrs.knowledge.access_scope import SYSTEM_SPACE, USER_PREFIX
    from umrs.shared.scope_grammar import normalize_asset_scope

    project = project_id or ""
    if not project or project == SYSTEM_SPACE or project.startswith(USER_PREFIX):
        return False
    return normalize_asset_scope(kind).kind == "project"


def grants_for_graph(
    raw_request: Any, *, graph_id: str, kind: str, project_id: str | None
) -> list[CatalogGrant]:
    """The shared catalogs of the graph's own project that list it."""
    if not graph_id or not _is_project_graph(kind, project_id):
        return []
    return [
        grant
        for grant in catalog_grants(raw_request)
        if grant.project_id == project_id and graph_id in grant.graph_ids
    ]


def catalog_graph_ids(raw_request: Any, caller: ResourceCaller) -> set[str]:
    """Graph ids named by the catalogs that admit the caller: candidates for
    a listing, each still to be checked with ``graph_read_allowed``."""
    ids: set[str] = set()
    for grant in catalog_grants(raw_request):
        if _grant_admits(raw_request, grant, caller):
            ids |= grant.graph_ids
    return ids


def graph_read_allowed(
    raw_request: Any,
    *,
    graph_id: str,
    kind: str,
    project_id: str | None,
    owner_id: str,
    stored_access: Any,
    scope: Any,
    caller: ResourceCaller | None = None,
    via_catalog: bool = True,
) -> bool:
    """May the caller read one knowledge graph: the tier ladder, the row's
    access list (ADR-080, KN-S4b) or a shared catalog of the graph's project
    (ADR-118 D-3). The one rule for the registry routes, K3 graph selection
    and the proposal routes. ``caller`` lets a loop share one circle lookup.
    A catalog grants read only: a path that lets a reader change something
    passes ``via_catalog=False``."""
    from umrs.knowledge.access_scope import graph_readable

    if graph_readable(
        kind=kind, project_id=project_id, owner_id=owner_id, caller=scope
    ):
        return True
    if caller is None:
        caller = resource_caller(
            raw_request,
            user_id=scope.user_id,
            project_id=scope.project_id,
            is_admin=scope.is_admin,
        )
    if graph_access_admits(
        raw_request, project_id=project_id, stored_access=stored_access, caller=caller
    ):
        return True
    if not via_catalog:
        return False
    grants = grants_for_graph(
        raw_request, graph_id=graph_id, kind=kind, project_id=project_id
    )
    return any(_grant_admits(raw_request, grant, caller) for grant in grants)


def graph_meta_readable(
    raw_request: Any, graph: Any, scope: Any, *, via_catalog: bool = True
) -> bool:
    """``graph_read_allowed`` for a registry row (``KnowledgeGraphMeta``)."""
    return graph_read_allowed(
        raw_request,
        graph_id=graph.graph_id,
        kind=graph.kind,
        project_id=graph.project_id,
        owner_id=graph.owner_id,
        stored_access=graph.access,
        scope=scope,
        via_catalog=via_catalog,
    )
