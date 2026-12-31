"""D-80 (alpha M-2): step collection writes ``derivative_of`` only for a
verified playable copy.

The playable-copy step (``playback_derivative_step``) writes ``<base>.mp4``
and ``<base>.manifest.json``. When ``collect_out`` stores the pair, the
derivative's provenance row gets ``derivative_of`` (the source sha256,
ADR-115 D-2) only when the manifest is well formed, its original sha256 is
the sha256 of a *verified* provenance row of the source in the run's own
buckets, and its derivative sha256 is the one the server computed while it
stored the copy. Otherwise the copy is a plain output and its row names why.

Before M-2 no code path wrote ``derivative_of`` at all: every test here
that expects one failed on the old code.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from typing import Any

import pytest
from umrs.api import audit_events
from umrs.data_catalog import provenance
from umrs.server.step_staging import collect_out

INPUT = "alice.p.a"
OUT = f"{INPUT}-output"
RUN, STEP = "wf-0123456789ab", "playback"
SOURCE_KEY = "videos/clip.mov"
SOURCE = b"hevc-original-" * 4000
SOURCE_SHA = hashlib.sha256(SOURCE).hexdigest()
COPY = b"h264-derivative-" * 3000
COPY_SHA = hashlib.sha256(COPY).hexdigest()


# ── doubles ─────────────────────────────────────────────────────────────────


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self._conn = conn
        self._found: list[tuple[Any, ...]] = []

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self._conn.executed.append((sql, params))
        if sql.startswith("SELECT"):
            buckets, keys, etags = params
            requested = set(zip(buckets, keys, etags, strict=True))
            self._found = [
                tuple(row.as_dict()[c] for c in provenance._COLUMNS)
                for row in self._conn.sources
                if (row.bucket, row.key, row.etag) in requested
                or (row.bucket, row.key, "") in requested
            ]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._found


class _Conn:
    def __init__(self, sources: list[provenance.ObjectProvenance]) -> None:
        self.sources = sources
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


class _Pool:
    def __init__(self, sources: list[provenance.ObjectProvenance]) -> None:
        self.conn = _Conn(sources)

    def getconn(self) -> _Conn:
        return self.conn

    def putconn(self, _conn: _Conn) -> None:
        return None

    def rows(self) -> dict[str, dict[str, Any]]:
        """Each INSERT as ``{column: value}``, keyed by object key."""
        inserted = [
            dict(zip(provenance._COLUMNS, params, strict=False))
            for sql, params in self.conn.executed
            if sql.startswith("INSERT INTO object_provenance")
        ]
        return {row["key"]: row for row in inserted}


class _S3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_fileobj(self, fileobj, bucket, key, ExtraArgs=None):  # noqa: N803, ARG002 — boto3
        chunks = []
        while chunk := fileobj.read(4096):
            chunks.append(chunk)
        self.objects[(bucket, key)] = b"".join(chunks)

    def head_object(self, *, Bucket, Key):  # noqa: N803 — boto3
        body = self.objects[(Bucket, Key)]
        return {"ETag": '"' + hashlib.md5(body).hexdigest() + '"', "ContentLength": len(body)}


def _source_row(**over: Any) -> provenance.ObjectProvenance:
    values: dict[str, Any] = {
        "bucket": INPUT,
        "key": SOURCE_KEY,
        "etag": "e" * 32,
        "size": len(SOURCE),
        "sha256": SOURCE_SHA,
        "sha256_state": "verified",
        "content_type": "video/quicktime",
        "source_kind": "local_upload",
    }
    return provenance.ObjectProvenance(**{**values, **over})


def _manifest(**over: Any) -> bytes:
    payload: dict[str, Any] = {
        "original_key": SOURCE_KEY,
        "original_sha256": SOURCE_SHA,
        "derivative_sha256": COPY_SHA,
        "codec": "h264",
        "frame_count": 240,
        "duration": 8.0,
        "parameters": {"video_codec": "libx264", "audio_codec": "copy"},
    }
    return json.dumps({**payload, **over}).encode()


def _tar(*members: tuple[str, bytes]) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def _collect(
    manifest: bytes, sources: list[provenance.ObjectProvenance], copy: bytes = COPY
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    pool = _Pool(sources)
    provenance.set_provenance_pool(pool)
    stream = _tar(
        (f"{OUT}/playback/videos/clip.mp4", copy),
        (f"{OUT}/playback/videos/clip.manifest.json", manifest),
    )
    mapping = collect_out(stream, _S3(), OUT, RUN, STEP)
    return pool.rows(), mapping


def _copy_row(manifest: bytes, sources: list[provenance.ObjectProvenance]) -> dict[str, Any]:
    rows, mapping = _collect(manifest, sources)
    return rows[mapping["playback/videos/clip.mp4"]]


@pytest.fixture(autouse=True)
def _clean_globals(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(audit_events, "_audit_store", None)
    monkeypatch.setattr(audit_events, "_audit_buffer", [])
    provenance.set_provenance_pool(None)
    yield
    provenance.set_provenance_pool(None)


# ── verified ────────────────────────────────────────────────────────────────


def test_a_verified_copy_records_derivative_of_the_source_sha() -> None:
    row = _copy_row(_manifest(), [_source_row()])
    assert row["derivative_of"] == SOURCE_SHA
    assert row["sha256"] == COPY_SHA
    ref = json.loads(row["source_ref"])
    assert ref["derivative_check"] == "verified"
    assert ref["derivative_manifest"].endswith("playback/videos/clip.manifest.json")


def test_byte_counts_must_match_stored_objects() -> None:
    declared = _manifest(original_bytes=len(SOURCE), derivative_bytes=len(COPY))
    row = _copy_row(declared, [_source_row()])
    assert row["derivative_of"] == SOURCE_SHA

    wrong_source = _manifest(original_bytes=len(SOURCE) + 1, derivative_bytes=len(COPY))
    _refused(_copy_row(wrong_source, [_source_row()]), "original_bytes_differs")

    wrong_derivative = _manifest(original_bytes=len(SOURCE), derivative_bytes=len(COPY) + 1)
    _refused(_copy_row(wrong_derivative, [_source_row()]), "derivative_bytes_differs")


def test_a_declared_source_size_requires_a_recorded_source_size() -> None:
    manifest = _manifest(original_bytes=len(SOURCE))
    _refused(
        _copy_row(manifest, [_source_row(size=None)]),
        "original_bytes_unavailable",
    )


def test_a_source_in_the_output_bucket_counts_too() -> None:
    row = _copy_row(_manifest(), [_source_row(bucket=OUT, source_kind="step_output")])
    assert row["derivative_of"] == SOURCE_SHA


def test_the_manifest_itself_is_a_plain_output() -> None:
    rows, mapping = _collect(_manifest(), [_source_row()])
    manifest_row = rows[mapping["playback/videos/clip.manifest.json"]]
    assert manifest_row["derivative_of"] is None
    assert manifest_row["sha256"] == hashlib.sha256(_manifest()).hexdigest()


def test_the_audit_row_counts_recorded_and_refused_copies() -> None:
    _collect(_manifest(), [_source_row()])
    [event] = audit_events.query_audit_events(event="data.step_output", limit=5)
    assert event["details"]["derivatives"] == 1
    assert event["details"]["derivatives_refused"] == []


# ── refused: stored as a plain output, the reason on its row ────────────────


def _refused(row: dict[str, Any], reason: str) -> None:
    assert row["derivative_of"] is None
    assert row["sha256"] == COPY_SHA  # still stored and hashed
    assert json.loads(row["source_ref"])["derivative_check"] == reason


def test_an_original_sha_that_is_not_the_verified_source_records_nothing() -> None:
    _refused(
        _copy_row(_manifest(original_sha256="0" * 64), [_source_row()]),
        "original_sha256_differs",
    )


def test_a_source_that_is_only_pending_records_nothing() -> None:
    _refused(
        _copy_row(_manifest(), [_source_row(sha256_state="pending")]),
        "source_unverified",
    )


def test_a_source_with_no_row_records_nothing() -> None:
    _refused(_copy_row(_manifest(), []), "source_unverified")


def test_a_source_in_a_foreign_bucket_is_never_looked_at() -> None:
    foreign = _source_row(bucket="mallory.p.b")
    _refused(
        _copy_row(_manifest(original_key=f"s3://mallory.p.b/{SOURCE_KEY}"), [foreign]),
        "source_unverified",
    )


def test_the_manifests_derivative_claim_is_never_trusted() -> None:
    rows, mapping = _collect(_manifest(), [_source_row()], copy=b"other bytes")
    row = rows[mapping["playback/videos/clip.mp4"]]
    assert row["derivative_of"] is None
    assert json.loads(row["source_ref"])["derivative_check"] == "derivative_sha256_differs"


def test_a_malformed_manifest_records_nothing() -> None:
    _refused(_copy_row(b"{not json", [_source_row()]), "manifest_not_json")


def test_an_unknown_manifest_key_records_nothing() -> None:
    _refused(
        _copy_row(_manifest(derivative_of=SOURCE_SHA), [_source_row()]),
        "manifest_unknown_key",
    )


def test_an_oversized_manifest_is_stored_but_never_read() -> None:
    big = _manifest(parameters={"pad": "x" * 70_000})
    _refused(_copy_row(big, [_source_row()]), "manifest_too_large")


def test_a_refusal_is_counted_by_reason_in_the_audit_row() -> None:
    _collect(_manifest(original_sha256="0" * 64), [_source_row()])
    [event] = audit_events.query_audit_events(event="data.step_output", limit=5)
    assert event["details"]["derivatives"] == 0
    assert event["details"]["derivatives_refused"] == ["original_sha256_differs"]


def test_an_mp4_without_a_manifest_is_a_plain_output() -> None:
    pool = _Pool([_source_row()])
    provenance.set_provenance_pool(pool)
    mapping = collect_out(_tar((f"{OUT}/clip.mp4", COPY)), _S3(), OUT, RUN, STEP)
    row = pool.rows()[mapping["clip.mp4"]]
    assert row["derivative_of"] is None
    assert json.loads(row["source_ref"]) == {}
