"""In-memory ``model_catalog_entries`` for tests that run without Postgres.

It reads the column names out of the statements ``ModelStore`` sends, so a
column missing from an INSERT or a SELECT list shows up in the test. Only
``WHERE model_id = %s`` and ``WHERE name = %s`` lookups are understood; every
other SELECT returns all rows.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

import psycopg2
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.models import get_model_store, router
from umrs.model_registry.store import ModelStore, PathValidator

_NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)
JSON_COLUMNS = frozenset(
    {"serving_profile", "model_ref_json", "capabilities", "runtime_config", "script"}
)


def _decoded(column: str, value: Any) -> Any:
    """What psycopg2 hands back for a stored value: JSONB comes decoded."""
    if column in JSON_COLUMNS and isinstance(value, str):
        return json.loads(value)
    return value


#: The columns that make a name unique, by scope (``schema.py``).
_UNIQUE = {
    "system": ("scope", "name"),
    "project": ("scope", "project_id", "name"),
    "user": ("scope", "owner_id", "name"),
}


class _Cursor:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self._rows = rows
        self._result: list[tuple] = []

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def execute(self, sql: str, params: Any = ()) -> None:
        text = " ".join(sql.split())
        self._result = []
        if "model_policies" in text:
            return  # this table is not modelled
        verb = text.split(" ", 1)[0]
        verbs = {
            "INSERT": self._insert,
            "SELECT": self._select,
            "UPDATE": self._update,
            "DELETE": self._delete,
        }
        verbs[verb](text, list(params))

    def _insert(self, text: str, params: list[Any]) -> None:
        names = re.search(r"\(([^)]*)\) VALUES", text).group(1)
        columns = [name.strip() for name in names.split(",")]
        row = {c: _decoded(c, v) for c, v in zip(columns, params, strict=True)}
        place = _UNIQUE[row["scope"]]
        if any(all(old[c] == row[c] for c in place) for old in self._rows.values()):
            raise psycopg2.errors.UniqueViolation
        row |= {"created_at": _NOW, "updated_at": _NOW}
        self._rows[row["model_id"]] = row
        self._result = [(_NOW, _NOW)]

    def _delete(self, _text: str, params: list[Any]) -> None:
        del self._rows[params[0]]

    def _select(self, text: str, params: list[Any]) -> None:
        listed = re.search(r"SELECT (?:DISTINCT )?(.*?) FROM", text).group(1)
        key = re.search(r"WHERE (model_id|name) = %s", text)
        rows = [row for row in self._rows.values() if key is None or row[key.group(1)] == params[0]]
        columns = [name.strip().removeprefix("m.") for name in listed.split(",")]
        self._result = [tuple(row.get(c) for c in columns) for row in rows]

    def _update(self, text: str, params: list[Any]) -> None:
        row = self._rows[params[-1]]
        columns = re.findall(r"(\w+) = %s", text.split(" WHERE ")[0])
        row.update({c: _decoded(c, v) for c, v in zip(columns, params[:-1], strict=True)})
        self._result = [(_NOW,)]

    def fetchone(self) -> tuple | None:
        return self._result[0] if self._result else None

    def fetchall(self) -> list[tuple]:
        return self._result


class FakeCatalog:
    """The connection: ``rows`` maps a model id to its stored columns."""

    closed = 0

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def cursor(self) -> _Cursor:
        return _Cursor(self.rows)

    def commit(self) -> None:
        """Nothing to do: every statement is applied at once."""

    def rollback(self) -> None:
        """Nothing to do: every statement is applied at once."""


def catalog_store(catalog: FakeCatalog) -> ModelStore:
    """A real ``ModelStore`` over the fake table; any ``/a/b`` path is allowed."""
    return ModelStore(catalog, path_validator=PathValidator(["/*/*"]))


def catalog_client(store: ModelStore) -> TestClient:
    """The models API over *store*."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_model_store] = lambda: store
    return TestClient(app)
