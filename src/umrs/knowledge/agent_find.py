"""``kg_find`` on the server: typed filters compiled to SQL (ADR-085 D-1).

An agent never sends SQL. It sends a class, attribute comparisons, a related
node, columns and a sort; :func:`compile_find` checks every name against the
graph's admitted vocabulary (:class:`TypingContext`, the same snapshot typed
writes use) and builds one statement in which **every client value is a bind
parameter**:

- an attribute name is resolved to its CURIE and travels as a parameter of
  ``attrs @> $n`` (served by the ``jsonb_path_ops`` index of migration 0147),
  of ``jsonb_exists`` or of a *fixed* jsonpath whose variables carry the key
  and the value (``$.keyvalue() ? (@.key == $k && @.value < $v)``). No
  client text is ever part of a path or of the statement;
- the comparison, the sort direction and the fixed sort columns come from
  closed tables in this module;
- a class filter is expanded through the term closure (a row of a subclass
  matches its ancestors).

The read itself (:func:`bounded_read`) runs in a READ ONLY transaction with a
statement timeout, so a find can neither write nor run long. This module
owns its SQL and does not touch ``knowledge/store.py``.
"""

from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from umrs.scopes.visibility import NO_SCOPE, ReadScope, current_sql, visible_sql

from .agent_text import (
    OFFSET_MAX,
    clean_text,
    clean_value,
    encode_cursor,
    fit_items,
    json_size,
    query_digest,
)
from .term_registry import SnapshotCache
from .term_types import BUCKETS, TermSpec, TypingContext

__all__ = [
    "ATTRS_SHOWN",
    "COLS_MAX",
    "COUNT_CAP",
    "FIND_CAP_BYTES",
    "IN_MAX",
    "LIMIT_MAX",
    "STATEMENT_TIMEOUT_MS",
    "WHERE_MAX",
    "FindError",
    "FindPlan",
    "FindQuery",
    "GraphScope",
    "Predicate",
    "Related",
    "bounded_read",
    "compile_find",
    "find_page",
    "json_object",
    "node_summary",
    "run_find",
    "scope_sql",
    "typing_context",
]

#: ADR-085 D-1: every agent read is cut off after 1.5 s.
STATEMENT_TIMEOUT_MS = 1500
#: ADR-085 D-1: the find answer is at most 3 KB.
FIND_CAP_BYTES = 3000
LIMIT_MAX = 50
WHERE_MAX = 20
IN_MAX = 20
COLS_MAX = 8
#: Attributes shown per row when the caller names no columns.
ATTRS_SHOWN = 8
#: ``total`` is exact up to this many matches, then reported as capped.
COUNT_CAP = 10_000
NAME_MAX = 200
VALUE_MAX = 500


def scope_sql(alias: str) -> str:
    """The rows of :class:`GraphScope` over ``alias`` (its ``params``, ``$1`` to
    ``$5``): the graph's, among those the caller's work-level scope sees
    (``$5`` NULL: a review, which sees all but the discarded ones)."""
    return (
        f"{alias}.project_id = $1 AND ({alias}.graph_id = $2 "
        f"OR ({alias}.graph_id = '' AND $3)) "
        f"AND (($5::text[] IS NULL AND {current_sql(alias)}) "
        f"OR {visible_sql(alias, '$4', '$5')})"
    )


_ROW_COLUMNS = (
    "n.node_id, n.label, n.node_type, n.node_class, n.status, n.attrs, n.invalidated_at"
)
_REVIEW_STATUSES = frozenset({"proposed", "established"})
# The key and the value are jsonpath variables; the path text is constant.
_PATH_OPS = {
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "prefix": "starts with",
}
_OPS = frozenset({"eq", "in", "exists", *_PATH_OPS})
_ORDERED = frozenset({"eq", "ne", "lt", "le", "gt", "ge", "in", "exists"})
_TEXT_OPS = _ORDERED | {"prefix"}
_DATATYPE_OPS: Mapping[str, frozenset[str]] = {
    "number": _ORDERED,
    "integer": _ORDERED,
    "string": _TEXT_OPS,
    "node": _TEXT_OPS,
    "datetime": _ORDERED,
    "date": _ORDERED,
    "boolean": frozenset({"eq", "ne", "exists"}),
    "json": frozenset({"exists"}),
    "interval": frozenset({"exists"}),
}
_FIXED_SORTS = {
    "id": "n.node_id",
    "label": "n.label",
    "created_at": "n.created_at",
    "updated_at": "n.updated_at",
}
_RELATED_SQL = {
    "outgoing": "(e.source_id = n.node_id AND e.target_id = {p})",
    "incoming": "(e.target_id = n.node_id AND e.source_id = {p})",
    "both": (
        "((e.source_id = n.node_id AND e.target_id = {p}) "
        "OR (e.target_id = n.node_id AND e.source_id = {p}))"
    ),
}

_SNAPSHOTS = SnapshotCache()


class FindError(ValueError):
    """The request names something the graph's schema does not admit."""


@dataclass(frozen=True)
class GraphScope:
    """The rows of one graph: its project, its id, and whether rows written
    before graphs existed (``graph_id = ''``) belong to it (the project's
    default graph)."""

    project_id: str
    graph_id: str
    legacy: bool
    #: The caller's work-level scope (ADR-108 D-4).
    reads: ReadScope = NO_SCOPE

    @property
    def params(self) -> tuple[Any, ...]:
        project, paths = self.reads.params
        seen = None if self.reads.everything else paths
        return (self.project_id, self.graph_id, self.legacy, project, seen)


@dataclass(frozen=True)
class Predicate:
    attribute: str
    op: str
    value: Any = None


@dataclass(frozen=True)
class Related:
    node: str
    rel: str | None = None
    direction: str = "both"


@dataclass(frozen=True)
class FindQuery:
    """One find request, already shape-checked by the route."""

    class_name: str | None = None
    node_type: str | None = None
    status: str | None = None
    q: str | None = None
    where: tuple[Predicate, ...] = ()
    related: Related | None = None
    cols: tuple[str, ...] = ()
    sort: str | None = None
    include_invalidated: bool = False
    near: dict[str, Any] | None = None


@dataclass(frozen=True)
class FindPlan:
    """A compiled find: SQL fragments, their parameters, and what to show."""

    where_sql: str
    order_sql: str
    params: tuple[Any, ...]
    #: How many leading parameters the WHERE text uses (the rest: ORDER BY).
    where_count: int
    class_id: str | None
    cols: tuple[str, ...]
    include_invalidated: bool
    digest: str


@dataclass
class _Params:
    values: list[Any] = field(default_factory=list)

    def add(self, value: Any) -> str:
        self.values.append(value)
        return f"${len(self.values)}"


# ── compile ────────────────────────────────────────────────────────────────


def _text(value: Any, what: str, limit: int = NAME_MAX) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FindError(f"{what} must be non-empty text")
    if len(value) > limit:
        raise FindError(f"{what} is longer than {limit} characters")
    return value.strip()


def _schema(ctx: TypingContext | None) -> TypingContext:
    if ctx is None:
        raise FindError("this graph has no typed schema to filter on")
    return ctx


def _class_ids(ctx: TypingContext | None, name: str) -> tuple[str, list[str]]:
    """The class CURIE and every admitted class under it (itself included)."""
    term = _schema(ctx).resolve(_text(name, "class"), "class")
    if term is None:
        raise FindError("class is not in this graph's schema")
    under = sorted(
        term_id
        for term_id, ancestors in _schema(ctx).ancestors.items()
        if term.term_id in ancestors
    )
    return term.term_id, sorted({term.term_id, *under})


def _attribute(ctx: TypingContext | None, name: Any, class_id: str | None) -> TermSpec:
    """The admitted attribute ``name``, usable on ``class_id`` or below it."""
    schema = _schema(ctx)
    term = schema.resolve(_text(name, "attribute"), "attribute")
    if term is None:
        raise FindError("attribute is not in this graph's schema")
    if class_id is None or not term.domain_classes:
        return term
    if any(
        schema.is_a(class_id, domain) or schema.is_a(domain, class_id)
        for domain in term.domain_classes
    ):
        return term
    raise FindError("attribute does not belong to the class")


def _scalar_ok(datatype: str | None, value: Any) -> bool:
    if datatype in ("number", "integer"):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or math.isfinite(value))
        )
    if datatype == "boolean":
        return isinstance(value, bool)
    return isinstance(value, str) and len(value) <= VALUE_MAX


def _checked_values(term: TermSpec, op: str, value: Any) -> list[Any]:
    """The comparison values of one predicate, each of the attribute's type."""
    if op == "exists":
        return []
    values = value if op == "in" else [value]
    if not isinstance(values, list) or not 0 < len(values) <= IN_MAX:
        raise FindError(f"'in' takes a list of 1 to {IN_MAX} values")
    if not all(_scalar_ok(term.datatype, item) for item in values):
        raise FindError("value does not have the attribute's datatype")
    return values


def _json(value: Any) -> str:
    """JSON text for a parameter cast in SQL (``$n::text::jsonb``): the same
    statement works on a pool with or without a jsonb codec."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _predicate_sql(term: TermSpec, op: str, values: list[Any], params: _Params) -> str:
    key = term.term_id
    if op == "exists":
        return f"jsonb_exists(n.attrs, {params.add(key)}::text)"
    if op == "eq":
        return f"n.attrs @> {params.add(_json({key: values[0]}))}::text::jsonb"
    if op == "in":
        documents = params.add([_json({key: value}) for value in values])
        return f"n.attrs @> ANY({documents}::text[]::jsonb[])"
    variables = params.add(_json({"k": key, "v": values[0]}))
    path = f"$.keyvalue() ? (@.key == $k && @.value {_PATH_OPS[op]} $v)"
    return f"jsonb_path_exists(n.attrs, '{path}'::jsonpath, {variables}::text::jsonb)"


def _where_sql(
    ctx: TypingContext | None,
    where: Sequence[Predicate],
    class_id: str | None,
    params: _Params,
) -> list[str]:
    if len(where) > WHERE_MAX:
        raise FindError(f"where takes at most {WHERE_MAX} comparisons")
    clauses = []
    for predicate in where:
        term = _attribute(ctx, predicate.attribute, class_id)
        allowed = _DATATYPE_OPS.get(term.datatype or "string", _TEXT_OPS)
        if predicate.op not in _OPS or predicate.op not in allowed:
            raise FindError("comparison is not defined for the attribute's datatype")
        values = _checked_values(term, predicate.op, predicate.value)
        clauses.append(_predicate_sql(term, predicate.op, values, params))
    return clauses


def _relation_names(ctx: TypingContext | None, rel: str) -> list[str]:
    """``rel`` as written plus, when the schema knows it, its CURIE and the
    relations under it. Legacy edges carry free-text relations, so an
    unknown name is compared as written, never refused."""
    names = {rel}
    term = ctx.resolve(rel, "relation") if ctx is not None else None
    if term is not None and ctx is not None:
        names.update(t for t, anc in ctx.ancestors.items() if term.term_id in anc)
        names.add(term.term_id)
    return sorted(names)


def _related_sql(ctx: TypingContext | None, related: Related, params: _Params) -> str:
    if related.direction not in _RELATED_SQL:
        raise FindError("related.direction must be outgoing, incoming or both")
    node = params.add(_text(related.node, "related.node", 256))
    clause = (
        "EXISTS (SELECT 1 FROM knowledge_edges e WHERE "
        + scope_sql("e")
        + " AND e.invalidated_at IS NULL AND "
        + _RELATED_SQL[related.direction].format(p=node)
    )
    if related.rel is not None:
        names = params.add(_relation_names(ctx, _text(related.rel, "related.rel")))
        clause += (
            f" AND (e.relation_type = ANY({names}::text[])"
            f" OR e.relation_class = ANY({names}::text[]))"
        )
    # The related node must itself be a node of this graph: an edge that
    # points into another graph relates nothing here.
    return (
        clause
        + f") AND EXISTS (SELECT 1 FROM knowledge_nodes r WHERE r.node_id = {node} AND "
        + scope_sql("r")
        + ")"
    )


def _order_sql(
    ctx: TypingContext | None, sort: str | None, class_id: str | None, params: _Params
) -> tuple[str, str]:
    """``(ORDER BY text, normalized sort)``; the node id always breaks ties."""
    if sort is None:
        return "n.node_id", "id"
    name = _text(sort, "sort")
    descending = name.startswith("-")
    name = name[1:] if descending else name
    column = _FIXED_SORTS.get(name)
    if column is None:
        term = _attribute(ctx, name, class_id)
        key = params.add(term.term_id)
        if term.datatype in ("number", "integer"):
            column = (
                f"CASE WHEN jsonb_typeof(n.attrs -> {key}::text) = 'number' "
                f"THEN (n.attrs ->> {key}::text)::numeric ELSE NULL END"
            )
        else:
            column = f"(n.attrs -> {key}::text)"
        name = term.term_id
    direction = "DESC" if descending else "ASC"
    return f"{column} {direction} NULLS LAST, n.node_id", f"{'-' * descending}{name}"


def _basic_clauses(query: FindQuery, params: _Params) -> list[str]:
    clauses = []
    if query.node_type is not None:
        if query.node_type not in BUCKETS:
            raise FindError("node_type is not one of the node facets")
        clauses.append(f"n.node_type = {params.add(query.node_type)}")
    if query.status is not None:
        if query.status not in _REVIEW_STATUSES:
            raise FindError("status must be proposed or established")
        clauses.append(f"n.status = {params.add(query.status)}")
    if query.q is not None:
        needle = params.add(_text(query.q, "q").lower())
        clauses.append(f"position({needle}::text in lower(n.label)) > 0")
    return clauses


def _columns(
    ctx: TypingContext | None, cols: Sequence[str], class_id: str | None
) -> tuple[str, ...]:
    if len(cols) > COLS_MAX:
        raise FindError(f"cols takes at most {COLS_MAX} attributes")
    return tuple(_attribute(ctx, name, class_id).term_id for name in cols)


def _near_number(value: Any, field_name: str) -> float:
    """One finite JSON number, converted to the database's double precision."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FindError(f"near.{field_name} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise FindError(f"near.{field_name} must be a finite number") from exc
    if not math.isfinite(number):
        raise FindError(f"near.{field_name} must be a finite number")
    return number


def _near_time_values(near: Mapping[str, Any]) -> dict[str, float]:
    fields = ("time_start_s", "time_end_s")
    present = [name for name in fields if name in near]
    if not present:
        return {}
    values = {name: _near_number(near[name], name) for name in present}
    if min(values.values()) < 0:
        raise FindError("near time endpoints must not be negative")
    if (
        "time_start_s" in values
        and "time_end_s" in values
        and values["time_start_s"] > values["time_end_s"]
    ):
        raise FindError("near.time_start_s must not exceed near.time_end_s")
    return values


def _near_time_sql(near: Mapping[str, Any], params: _Params) -> list[str]:
    values = _near_time_values(near)
    if not values:
        return []
    clauses = ["(cr.time_start_s IS NOT NULL OR cr.time_end_s IS NOT NULL)"]
    if "time_start_s" in values:
        start = params.add(values["time_start_s"])
        clauses.append(f"(cr.time_end_s IS NULL OR cr.time_end_s >= {start})")
    if "time_end_s" in values:
        end = params.add(values["time_end_s"])
        clauses.append(f"(cr.time_start_s IS NULL OR cr.time_start_s <= {end})")
    return clauses


def _near_bbox_sql(raw: Any, params: _Params) -> list[str]:
    bbox = _near_bbox_values(raw)
    x = params.add(bbox["x"])
    y = params.add(bbox["y"])
    width = params.add(bbox["width"])
    height = params.add(bbox["height"])
    return [
        "jsonb_typeof(cr.bbox) = 'array'",
        "jsonb_array_length(cr.bbox) = 4",
        "jsonb_typeof(cr.bbox -> 0) = 'number'",
        "jsonb_typeof(cr.bbox -> 1) = 'number'",
        "jsonb_typeof(cr.bbox -> 2) = 'number'",
        "jsonb_typeof(cr.bbox -> 3) = 'number'",
        "(cr.bbox ->> 2)::double precision > (cr.bbox ->> 0)::double precision",
        "(cr.bbox ->> 3)::double precision > (cr.bbox ->> 1)::double precision",
        (
            f"(cr.bbox ->> 0)::double precision < "
            f"({x}::double precision + {width}::double precision)"
        ),
        f"(cr.bbox ->> 2)::double precision > {x}::double precision",
        (
            f"(cr.bbox ->> 1)::double precision < "
            f"({y}::double precision + {height}::double precision)"
        ),
        f"(cr.bbox ->> 3)::double precision > {y}::double precision",
    ]


def _near_bbox_values(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping) or set(raw) != {"x", "y", "width", "height"}:
        raise FindError("near.bbox must contain numeric x, y, width and height")
    bbox = {
        name: _near_number(raw[name], f"bbox.{name}")
        for name in ("x", "y", "width", "height")
    }
    if bbox["width"] <= 0 or bbox["height"] <= 0:
        raise FindError("near.bbox width and height must be positive")
    return bbox


def validate_near(near: Any) -> None:
    """Validate near values before a route opens its database transaction."""
    if near is None:
        return
    if not isinstance(near, Mapping):
        raise FindError("near must be an object")
    allowed = {"time_start_s", "time_end_s", "bbox"}
    if not set(near) <= allowed or not set(near) & allowed:
        raise FindError("near requires a time endpoint and/or bbox")
    _near_time_values(near)
    if "bbox" in near:
        _near_bbox_values(near["bbox"])


def _near_sql(near: Any, params: _Params) -> str:
    if near is None:
        return ""
    validate_near(near)
    clauses = _near_time_sql(near, params)
    if "bbox" in near:
        clauses.extend(_near_bbox_sql(near["bbox"], params))
    predicate = " AND ".join(clauses)
    return (
        "EXISTS (SELECT 1 FROM catalog_regions cr "
        "LEFT JOIN catalog_objects co ON co.project_id = cr.project_id "
        "AND co.s3_key = cr.derived_from_key "
        "WHERE cr.project_id = $1 "
        "AND (cr.node_id = n.node_id OR co.node_id = n.node_id) "
        f"AND {predicate})"
    )


def compile_find(
    ctx: TypingContext | None, scope: GraphScope, query: FindQuery
) -> FindPlan:
    """Check ``query`` against the graph's schema and build its statement.

    Raises :class:`FindError` for a class, attribute, column or sort the
    schema does not admit, a value of the wrong datatype, or too many terms.
    ``ctx`` is None for a graph without a seeded term registry: such a graph
    can be filtered by ``node_type``, ``q`` and ``related`` only.
    """
    params = _Params(list(scope.params))
    clauses = [scope_sql("n")]
    class_id = None
    if query.class_name is not None:
        class_id, class_ids = _class_ids(ctx, query.class_name)
        clauses.append(f"n.node_class = ANY({params.add(class_ids)}::text[])")
    clauses += _basic_clauses(query, params)
    clauses += _where_sql(ctx, query.where, class_id, params)
    if query.related is not None:
        clauses.append(_related_sql(ctx, query.related, params))
    near_sql = _near_sql(query.near, params)
    if near_sql:
        clauses.append(near_sql)
    cols = _columns(ctx, query.cols, class_id)
    where_count = len(params.values)
    order_sql, sort = _order_sql(ctx, query.sort, class_id, params)
    fingerprint = {
        "where": " AND ".join(clauses),
        "params": params.values[len(scope.params) :],
        "sort": sort,
        "cols": cols,
        "all": query.include_invalidated,
    }
    return FindPlan(
        where_sql=" AND ".join(clauses),
        order_sql=order_sql,
        params=tuple(params.values),
        where_count=where_count,
        class_id=class_id,
        cols=cols,
        include_invalidated=query.include_invalidated,
        digest=query_digest(scope.graph_id, scope.project_id, fingerprint),
    )


# ── read ───────────────────────────────────────────────────────────────────


@asynccontextmanager
async def bounded_read(
    pool: Any, timeout_ms: int = STATEMENT_TIMEOUT_MS
) -> AsyncIterator[Any]:
    """A connection inside a READ ONLY transaction with a statement timeout.

    A statement that writes fails in the database, and one that runs past
    ``timeout_ms`` is cancelled (asyncpg ``QueryCanceledError``).
    """
    async with pool.acquire() as conn, conn.transaction(readonly=True):
        await conn.execute(
            "SELECT set_config('statement_timeout', $1, true)", str(int(timeout_ms))
        )
        yield conn


async def typing_context(conn: Any, scope: GraphScope) -> TypingContext | None:
    """The graph's admitted vocabulary (cached briefly), or None when the
    term registry is not seeded."""
    snapshot = await _SNAPSHOTS.fetch(
        conn, project_id=scope.project_id, graph_id=scope.graph_id
    )
    return None if snapshot is None else TypingContext.from_snapshot(snapshot)


async def run_find(
    conn: Any, plan: FindPlan, *, offset: int, limit: int
) -> tuple[list[Any], int, int]:
    """``(rows, live, hidden)``: one page plus one row, and the capped counts
    of current and invalidated matches."""
    current = "" if plan.include_invalidated else " AND n.invalidated_at IS NULL"
    count = len(plan.params)
    rows = await conn.fetch(
        f"SELECT {_ROW_COLUMNS} FROM knowledge_nodes n "
        f"WHERE {plan.where_sql}{current} ORDER BY {plan.order_sql} "
        f"LIMIT ${count + 1} OFFSET ${count + 2}",
        *plan.params,
        max(1, min(int(limit), LIMIT_MAX)) + 1,
        max(0, min(int(offset), OFFSET_MAX)),
    )
    # The count repeats the filter only: the ORDER BY parameter is left out.
    counted = await conn.fetchrow(
        "SELECT count(*) FILTER (WHERE x.gone IS NULL) AS live, "
        "count(*) FILTER (WHERE x.gone IS NOT NULL) AS hidden FROM ("
        "SELECT n.invalidated_at AS gone FROM knowledge_nodes n "
        f"WHERE {plan.where_sql} LIMIT {COUNT_CAP + 1}) x",
        *plan.params[: plan.where_count],
    )
    return list(rows), int(counted["live"]), int(counted["hidden"])


# ── answer ─────────────────────────────────────────────────────────────────


def json_object(raw: Any) -> dict[str, Any]:
    """A jsonb object read with or without a codec ({} for anything else)."""
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def node_summary(row: Mapping[str, Any]) -> dict[str, Any]:
    """Id, label, class and tier of one node row (text cleaned and capped)."""
    return {
        "id": row["node_id"],
        "label": clean_text(row["label"] or ""),
        "class": row["node_class"],
        "node_type": row["node_type"],
        "tier": row["status"],
    }


def _shown_attrs(attrs: Mapping[str, Any], cols: Sequence[str]) -> dict[str, Any]:
    keys = list(cols) if cols else sorted(attrs)[:ATTRS_SHOWN]
    return {key: clean_value(attrs.get(key)) for key in keys}


def _find_row(row: Mapping[str, Any], cols: Sequence[str]) -> dict[str, Any]:
    attrs = json_object(row["attrs"])
    item = node_summary(row)
    item["attrs"] = _shown_attrs(attrs, cols)
    if not cols and len(attrs) > ATTRS_SHOWN:
        item["attrs_more"] = len(attrs) - ATTRS_SHOWN
    if row["invalidated_at"] is not None:
        item["invalidated"] = True
    return item


def _short_row(item: Mapping[str, Any]) -> dict[str, Any]:
    """The row without its attributes, for a page it would not fit."""
    short = {key: item[key] for key in ("id", "label", "class", "node_type", "tier")}
    short["clipped"] = True
    return short


def find_page(
    plan: FindPlan,
    scope: GraphScope,
    found: tuple[list[Any], int, int],
    *,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    """The JSON answer: the rows that fit :data:`FIND_CAP_BYTES`, the counts,
    and the cursor of the next page (None on the last one)."""
    rows, live, hidden = found
    matched = live + hidden
    total = matched if plan.include_invalidated else live
    page: dict[str, Any] = {
        "graph_id": scope.graph_id,
        "class": plan.class_id,
        "rows": [],
        "shown": 0,
        "total": min(total, COUNT_CAP),
        "total_capped": matched > COUNT_CAP,
        "hidden": {"invalidated": 0 if plan.include_invalidated else hidden},
        "more": False,
        "next_cursor": encode_cursor(OFFSET_MAX, plan.digest),
        "cap_bytes": FIND_CAP_BYTES,
    }
    items = [_find_row(row, plan.cols) for row in rows[:limit]]
    kept, consumed = fit_items(items, FIND_CAP_BYTES - json_size(page) - 8, _short_row)
    following = offset + consumed
    page["rows"], page["shown"] = kept, len(kept)
    page["more"] = consumed < len(rows)
    page["next_cursor"] = (
        encode_cursor(following, plan.digest)
        if page["more"] and following <= OFFSET_MAX
        else None
    )
    return page
