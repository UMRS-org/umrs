"""Alpha M-3: only a verified, readable playable derivative is advertised."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.data_catalog import provenance
from umrs.data_catalog.provenance import ObjectProvenance

SOURCE_SHA = "a" * 64
COPY_SHA = "b" * 64
OTHER_SHA = "c" * 64
SOURCE_BUCKET = "alice-data"
SOURCE_KEY = "videos/source.mov"
COPY_KEY = "videos/source.mp4"
URL = "/umrs/media/playable"
READABLE = {
    (SOURCE_BUCKET, "alice"),
    ("shared-data", "alice"),
    ("bob-data", "bob"),
}


class _Cursor:
    def __init__(self, db: _Provenance) -> None:
        self.db = db
        self.rows: list[tuple[Any, ...]] = []

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        normalized = " ".join(sql.split())
        self.db.queries.append(normalized)
        rows = self._selected_rows(normalized, params)
        self.rows = [tuple(getattr(row, column) for column in provenance._COLUMNS) for row in rows]

    def _selected_rows(
        self, normalized: str, params: tuple[Any, ...]
    ) -> list[ObjectProvenance]:
        if "SELECT DISTINCT ON (bucket, key)" in normalized:
            return _latest_derivative_rows(self.db.rows, params[0])
        if "WHERE derivative_of = %s" in normalized:
            return [row for row in self.db.rows if row.derivative_of == params[0]]
        buckets, keys = params
        return [
            row
            for row in self.db.rows
            if row.bucket in buckets
            and row.key in keys
            and row.etag != provenance.RESERVED_ETAG
        ]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


def _latest_derivative_rows(
    rows: list[ObjectProvenance], derivative_of: str
) -> list[ObjectProvenance]:
    """Model the newest-row subquery; test rows are supplied newest first."""
    latest: dict[tuple[str, str], ObjectProvenance] = {}
    for row in rows:
        if row.etag != provenance.RESERVED_ETAG:
            latest.setdefault((row.bucket, row.key), row)
    return [row for row in latest.values() if row.derivative_of == derivative_of]


class _Connection:
    def __init__(self, db: _Provenance) -> None:
        self.db = db

    def cursor(self) -> _Cursor:
        return _Cursor(self.db)

    def rollback(self) -> None:
        return None


class _Provenance:
    def __init__(self) -> None:
        self.rows: list[ObjectProvenance] = []
        self.queries: list[str] = []
        self.connection = _Connection(self)

    def getconn(self) -> _Connection:
        return self.connection

    def putconn(self, _conn: _Connection) -> None:
        return None


def _row(
    bucket: str,
    key: str,
    sha256: str,
    *,
    state: str = "verified",
    derivative_of: str | None = None,
) -> ObjectProvenance:
    return ObjectProvenance(
        bucket=bucket,
        key=key,
        etag=f"etag-{key}",
        size=123,
        sha256=sha256,
        sha256_state=state,
        content_type="video/mp4",
        source_kind="step_output" if derivative_of else "local_upload",
        derivative_of=derivative_of,
    )


def _source(*, state: str = "verified") -> ObjectProvenance:
    return _row(SOURCE_BUCKET, SOURCE_KEY, SOURCE_SHA, state=state)


def _copy(
    *,
    bucket: str = SOURCE_BUCKET,
    state: str = "verified",
    derivative_of: str | None = SOURCE_SHA,
) -> ObjectProvenance:
    return _row(bucket, COPY_KEY, COPY_SHA, state=state, derivative_of=derivative_of)


def _headers(user: str = "alice") -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Project-ID": "proj-a",
        "X-Verified-Project-ID": "proj-a",
    }


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, _Provenance]:
    import umrs.api.media as media
    import umrs.server.step_staging as staging

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setattr(staging, "bucket_owned_by", lambda bucket, user: (bucket, user) in READABLE)
    db = _Provenance()
    app = FastAPI()
    app.include_router(media.router)
    app.state.umrs_db_pool = db
    return TestClient(app), db


def _get(client: TestClient, *, user: str = "alice") -> Any:
    return client.get(
        URL,
        params={"bucket": SOURCE_BUCKET, "key": SOURCE_KEY},
        headers=_headers(user),
    )


def _negative(response: Any) -> str:
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["playable"] is False
    assert body["status"] == "not_playable"
    assert body["reason"]
    assert body["reason_code"]
    assert "derivative" not in body
    return body["reason_code"]


def test_playable_returns_only_a_verified_copy_the_caller_may_read(harness) -> None:
    client, db = harness
    db.rows = [_source(), _copy()]

    response = _get(client)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "playable": True,
        "status": "playable",
        "derivative": {
            "bucket": SOURCE_BUCKET,
            "key": COPY_KEY,
            "content_type": "video/mp4",
            "sha256": COPY_SHA,
        },
    }

    reason_codes = []
    db.rows = [_source(), _copy(state="pending")]
    reason_codes.append(_negative(_get(client)))

    db.rows = [_source(), _copy(derivative_of=OTHER_SHA)]
    reason_codes.append(_negative(_get(client)))

    db.rows = [_source(state="pending"), _copy()]
    reason_codes.append(_negative(_get(client)))

    db.rows = [_source(), _copy(bucket="bob-data")]
    reason_codes.append(_negative(_get(client)))
    assert len(set(reason_codes)) == 4

    db.rows = [_source(), _copy()]
    queries_before = len(db.queries)
    denied = _get(client, user="bob")
    assert denied.status_code == 404
    assert "reason_code" not in denied.text
    assert SOURCE_KEY not in denied.text
    assert len(db.queries) == queries_before


def test_a_verified_copy_is_selected_over_an_unverified_one(harness) -> None:
    client, db = harness
    pending = replace(_copy(), key="videos/pending.mp4", sha256_state="pending")
    db.rows = [_source(), pending, _copy()]
    assert _get(client).json()["derivative"]["key"] == COPY_KEY


def test_an_older_copy_is_not_used_after_the_key_changes(harness) -> None:
    client, db = harness
    current = replace(_copy(), derivative_of=OTHER_SHA, sha256=OTHER_SHA, etag="new")
    db.rows = [_source(), current, _copy()]

    response = _get(client)

    assert _negative(response) == "no_playable_copy"
    assert COPY_SHA not in response.text
