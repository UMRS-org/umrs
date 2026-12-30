"""Alpha M-3: only a verified, readable playable derivative is advertised."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError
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
        buckets, keys, etags = params
        requested = set(zip(buckets, keys, etags, strict=True))
        return [
            row
            for row in self.db.rows
            if (
                (row.bucket, row.key, row.etag) in requested
                or (row.bucket, row.key, "") in requested
            )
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
        self.store: Any = None

    def getconn(self) -> _Connection:
        return self.connection

    def putconn(self, _conn: _Connection) -> None:
        return None


class _Store:
    """``head_object`` for the test rows: an object is stored as its newest
    row describes it unless ``objects`` says otherwise (None: no object)."""

    def __init__(self, db: _Provenance) -> None:
        self.db = db
        self.objects: dict[tuple[str, str], tuple[str, int] | None] = {}
        self.heads: list[tuple[str, str]] = []

    def get_client(self) -> _Store:
        return self

    def _stored(self, bucket: str, key: str) -> tuple[str, int] | None:
        if (bucket, key) in self.objects:
            return self.objects[(bucket, key)]
        for row in self.db.rows:
            if (row.bucket, row.key) == (bucket, key):
                return row.etag, row.size
        return None

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        self.heads.append((Bucket, Key))
        stored = self._stored(Bucket, Key)
        if stored is None:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        etag, size = stored
        return {"ETag": f'"{etag}"', "ContentLength": size}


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
    import umrs.api.files as files_api
    import umrs.api.media as media
    import umrs.server.step_staging as staging

    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.setattr(staging, "bucket_owned_by", lambda bucket, user: (bucket, user) in READABLE)
    db = _Provenance()
    db.store = _Store(db)
    monkeypatch.setattr(files_api, "get_s3_config", lambda: None)
    monkeypatch.setattr(files_api, "bucket_store", lambda *_args, **_kw: db.store)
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


def _kept_fields(derivative: dict[str, Any]) -> dict[str, Any]:
    """The fields callers read before the identity was added."""
    kept = ("bucket", "key", "content_type", "sha256")
    return {name: derivative[name] for name in kept}


def test_playable_returns_only_a_verified_copy_the_caller_may_read(harness) -> None:
    client, db = harness
    db.rows = [_source(), _copy()]

    response = _get(client)
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["playable"], body["status"]) == (True, "playable")
    assert _kept_fields(body["derivative"]) == {
        "bucket": SOURCE_BUCKET,
        "key": COPY_KEY,
        "content_type": "video/mp4",
        "sha256": COPY_SHA,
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


def test_an_unreadable_source_bucket_is_hidden_before_any_lookup(harness) -> None:
    client, db = harness
    db.rows = [_source(), _copy()]
    assert _get(client).json()["playable"] is True
    queries_before = len(db.queries)
    heads_before = len(db.store.heads)
    denied = _get(client, user="bob")
    assert denied.status_code == 404
    assert "reason_code" not in denied.text
    assert SOURCE_KEY not in denied.text
    assert len(db.queries) == queries_before
    assert len(db.store.heads) == heads_before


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


# ── identity contract (alpha M-3/M-7, gap rows D-79/D-80) ───────────────────

MANIFEST_KEY = "videos/source.manifest.json"
MANIFEST_SHA = "d" * 64
CONTRACT = Path(__file__).parent / "fixtures" / "media_playable_contract.json"


def _run_copy(**changes: Any) -> ObjectProvenance:
    """The copy as step collection records it, naming its manifest."""
    base = replace(
        _copy(),
        etag="etag-copy",
        size=456,
        execution_id="exec-1",
        step="playback",
        source_ref={
            "derivative_manifest": MANIFEST_KEY,
            "derivative_check": "verified",
        },
    )
    return replace(base, **changes)


def _manifest(**changes: Any) -> ObjectProvenance:
    base = replace(
        _row(SOURCE_BUCKET, MANIFEST_KEY, MANIFEST_SHA),
        content_type="application/json",
        source_kind="step_output",
        execution_id="exec-1",
        step="playback",
    )
    return replace(base, **changes)


def _original(**changes: Any) -> ObjectProvenance:
    base = replace(_source(), etag="etag-original", size=1234, content_type="video/quicktime")
    return replace(base, **changes)


def _contract_rows(case: str) -> list[ObjectProvenance]:
    if case == "playable":
        return [_original(), _run_copy(), _manifest()]
    if case == "original_only":
        return [_original()]
    return [_original(sha256_state="pending", etag="etag-original-3"), _run_copy(), _manifest()]


def test_the_contract_fixture_is_what_the_route_answers(harness) -> None:
    client, db = harness
    text = CONTRACT.read_text(encoding="utf-8")
    contract = json.loads(text)
    assert text == json.dumps(contract, indent=2) + "\n"
    assert contract["request"] == {
        "method": "GET",
        "path": URL,
        "query": {"bucket": SOURCE_BUCKET, "key": SOURCE_KEY},
    }
    assert sorted(contract["responses"]) == [
        "original_only",
        "original_unattested",
        "playable",
    ]
    for case, expected in contract["responses"].items():
        db.rows = _contract_rows(case)
        response = _get(client)
        assert response.status_code == 200, response.text
        assert response.json() == expected, case


def test_a_pending_original_is_never_attested(harness) -> None:
    client, db = harness
    db.rows = [_original(sha256_state="pending"), _run_copy(), _manifest()]

    response = _get(client)

    assert _negative(response) == "source_unverified"
    original = response.json()["original"]
    assert original["verification"] == {"server_attested": False, "manifest_sha256": None}
    assert original["sha256"] is None
    assert (original["etag"], original["size"]) == ("etag-original", 1234)
    assert SOURCE_SHA not in response.text
    assert COPY_SHA not in response.text


@pytest.mark.parametrize(
    "stored",
    [("etag-replaced", 1234), ("etag-original", 999)],
    ids=["another-etag", "another-size"],
)
def test_a_verified_row_does_not_attest_a_replaced_original(harness, stored) -> None:
    client, db = harness
    db.rows = [_original(), _run_copy(), _manifest()]
    db.store.objects[(SOURCE_BUCKET, SOURCE_KEY)] = stored

    response = _get(client)

    assert _negative(response) == "source_unverified"
    original = response.json()["original"]
    assert original["verification"]["server_attested"] is False
    assert (original["etag"], original["size"]) == stored
    assert SOURCE_SHA not in response.text


def test_identity_comes_from_the_store_and_never_from_the_caller(harness) -> None:
    client, db = harness
    db.rows = [_original(sha256_state="pending"), _run_copy(), _manifest()]
    claims = {
        "sha256": SOURCE_SHA,
        "etag": "etag-claimed",
        "size": "1",
        "server_attested": "true",
        "sha256_state": "verified",
    }

    response = client.get(
        URL,
        params={"bucket": SOURCE_BUCKET, "key": SOURCE_KEY, **claims},
        headers={**_headers(), "If-Match": '"etag-claimed"', "X-Server-Attested": "true"},
    )

    assert _negative(response) == "source_unverified"
    assert response.json()["original"] == {
        "bucket": SOURCE_BUCKET,
        "key": SOURCE_KEY,
        "content_type": "video/quicktime",
        "etag": "etag-original",
        "size": 1234,
        "sha256": None,
        "verification": {"server_attested": False, "manifest_sha256": None},
    }


@pytest.mark.parametrize("stored", [None, ("etag-new", 456), ("etag-copy", 1)])
def test_a_copy_replaced_after_verification_is_not_returned(harness, stored) -> None:
    client, db = harness
    db.rows = [_original(), _run_copy(), _manifest()]
    db.store.objects[(SOURCE_BUCKET, COPY_KEY)] = stored

    response = _get(client)

    assert _negative(response) == "copy_unverified"
    assert COPY_SHA not in response.text
    assert MANIFEST_SHA not in response.text
    assert response.json()["original"]["verification"]["server_attested"] is True


def test_a_missing_source_object_has_no_identity(harness) -> None:
    client, db = harness
    db.rows = [_original(), _run_copy(), _manifest()]
    db.store.objects[(SOURCE_BUCKET, SOURCE_KEY)] = None

    response = _get(client)

    assert _negative(response) == "source_unavailable"
    assert "original" not in response.json()
    assert SOURCE_SHA not in response.text


def test_a_copy_in_an_unreadable_bucket_is_refused_before_the_store(harness) -> None:
    client, db = harness
    db.rows = [_original(), _run_copy(bucket="bob-data")]

    response = _get(client)

    assert _negative(response) == "copy_bucket_denied"
    assert COPY_SHA not in response.text
    assert ("bob-data", COPY_KEY) not in db.store.heads
    assert response.json()["original"]["sha256"] == SOURCE_SHA


@pytest.mark.parametrize(
    "manifest",
    [
        None,
        _manifest(sha256_state="pending"),
        _manifest(execution_id="exec-2"),
        _manifest(step="other"),
        _manifest(source_kind="local_upload"),
    ],
    ids=["absent", "pending", "another-run", "another-step", "uploaded"],
)
def test_the_manifest_digest_is_given_only_for_the_runs_own_manifest(
    harness, manifest
) -> None:
    client, db = harness
    db.rows = [_original(), _run_copy()] + ([manifest] if manifest else [])

    body = _get(client).json()

    assert body["playable"] is True
    assert body["derivative"]["verification"] == {
        "server_attested": True,
        "manifest_sha256": None,
    }
    assert MANIFEST_SHA not in json.dumps(body)
