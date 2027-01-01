"""Tests for bounded data catalog ingestion."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from botocore.exceptions import ClientError
from catalog_store_fake import FakeCatalogMetaStore
from umrs.data_catalog import media_probe, provenance
from umrs.data_catalog.constants import EXTRACTED_TEXT_PREFIX
from umrs.data_catalog.ingest import ingest_object
from umrs.data_catalog.schema import CatalogState
from umrs.knowledge import embed_sandbox, media_probe_worker


def test_ingest_object_reads_only_configured_sample(monkeypatch):
    s3_key = "proj-1/uploads/big.txt"
    client = _CatalogS3Client({s3_key: b"abcdefghijklmnopqrstuvwxyz"})
    store = FakeCatalogMetaStore()
    monkeypatch.setattr(
        media_probe,
        "probe_video",
        lambda *_args, **_kwargs: pytest.fail("text ingestion invoked the video probe"),
    )

    metrics = ingest_object(
        client,
        "bucket",
        s3_key=s3_key,
        object_etag="abc",
        project_id="proj-1",
        owner="user-1",
        max_extract_bytes=4,
        meta_store=store,
    )

    assert client.object_ranges[s3_key] == ["bytes=0-3"]
    assert metrics["sampled_bytes"] == 4
    assert metrics["total_size"] == 26

    meta = store.get("proj-1", s3_key)
    assert meta is not None
    assert meta.state == CatalogState.READY
    assert "perception_skipped" in meta.tags
    assert "catalog_sample_truncated" in meta.tags

    extracted_keys = [key for key in client.objects if key.startswith(EXTRACTED_TEXT_PREFIX)]
    assert len(extracted_keys) == 1
    assert client.objects[extracted_keys[0]] == b"abcd"


def test_ingest_metrics_include_verified_content_sha256(monkeypatch):
    s3_key = "proj-1/uploads/big.txt"
    body = b"abcdefghijklmnopqrstuvwxyz"
    digest = hashlib.sha256(body).hexdigest()
    client = _CatalogS3Client({s3_key: body})
    store = FakeCatalogMetaStore()
    pool = _ProvenancePool(_provenance_row(sha256=digest))
    monkeypatch.setattr(provenance, "provenance_pool", lambda: pool)

    metrics = ingest_object(
        client,
        "bucket",
        s3_key=s3_key,
        object_etag="abc",
        project_id="proj-1",
        owner="user-1",
        max_extract_bytes=4,
        meta_store=store,
    )

    meta = store.get("proj-1", s3_key)
    assert meta is not None
    assert (meta.state, meta.content_sha256, meta.checksum_basis) == (
        CatalogState.READY,
        digest,
        "raw_bytes",
    )
    assert metrics["content_sha256"] == digest
    assert (metrics["sampled_bytes"], client.object_ranges[s3_key]) == (
        4,
        ["bytes=0-3"],
    )
    assert pool.released == [pool.conn]
    assert len(pool.conn.queries) == 1
    _sql, params = pool.conn.queries[0]
    assert params == (["bucket"], [s3_key], ["abc"])


@pytest.mark.parametrize(
    ("source_kind", "sha256_state", "etag", "sha256"),
    [
        ("legacy", "pending", "abc", "a" * 64),
        ("local_upload", "pending", "abc", "a" * 64),
        ("local_upload", "verified", "other", "a" * 64),
        ("local_upload", "verified", "abc", "z" * 64),
    ],
)
def test_ingest_leaves_checksum_unknown_without_matching_verified_provenance(
    monkeypatch, source_kind, sha256_state, etag, sha256
):
    s3_key = "proj-1/uploads/big.txt"
    client = _CatalogS3Client({s3_key: b"abcdefghijklmnopqrstuvwxyz"})
    store = FakeCatalogMetaStore()
    row = _provenance_row(
        source_kind=source_kind,
        sha256_state=sha256_state,
        etag=etag,
        sha256=sha256,
    )
    pool = _ProvenancePool(row)
    monkeypatch.setattr(provenance, "provenance_pool", lambda: pool)

    ingest_object(
        client,
        "bucket",
        s3_key=s3_key,
        object_etag="abc",
        project_id="proj-1",
        owner="user-1",
        max_extract_bytes=4,
        meta_store=store,
    )

    meta = store.get("proj-1", s3_key)
    assert meta is not None
    assert meta.state is CatalogState.READY
    assert meta.content_sha256 is None
    assert meta.checksum_basis == "raw_bytes"
    assert client.object_ranges[s3_key] == ["bytes=0-3"]
    assert pool.released == [pool.conn]


def test_video_ingest_records_sandboxed_header_facets(monkeypatch):
    s3_key = "proj-1/uploads/clip.mp4"
    video = b"\x00\x00\x00\x18ftypisom" + bytes(2 * media_probe.MAX_RANGE_BYTES)
    content_sha256 = hashlib.sha256(video).hexdigest()
    client = _CatalogS3Client({s3_key: video})
    store = FakeCatalogMetaStore()
    row = replace(
        _provenance_row(sha256=content_sha256),
        key=s3_key,
        size=len(video),
        content_type="video/mp4",
    )
    monkeypatch.setattr(provenance, "provenance_pool", lambda: _ProvenancePool(row))
    monkeypatch.setenv(embed_sandbox.SANDBOX_ENV, "podman")
    monkeypatch.setenv(embed_sandbox.IMAGE_ENV, "umrs-step:test")
    calls = []

    def fake_runner(argv, *, input_text, timeout):
        calls.append((argv, json.loads(input_text), timeout))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "duration_us": 2_500_000,
                    "frame_rate": 30000 / 1001,
                    "time_base": "1/30000",
                    "size_bytes": len(video),
                    "mime_type": "video/mp4",
                    "probe_version": media_probe.PROBE_VERSION,
                }
            ),
            stderr="",
        )

    def in_process_decoder(*_args, **_kwargs):
        pytest.fail("video probe ran an in-process decoder")

    monkeypatch.setattr(embed_sandbox, "_default_runner", fake_runner)
    monkeypatch.setattr(media_probe_worker, "_ffprobe", in_process_decoder)

    metrics = ingest_object(
        client,
        "bucket",
        s3_key=s3_key,
        object_etag="abc",
        project_id="proj-1",
        owner="user-1",
        max_extract_bytes=64,
        meta_store=store,
    )

    tail_start = len(video) - media_probe.MAX_RANGE_BYTES
    assert (
        client.object_ranges[s3_key],
        metrics["sampled_bytes"],
        metrics["total_size"],
    ) == (["bytes=0-63", f"bytes={tail_start}-{len(video) - 1}"], 64, len(video))
    argv, request, _timeout = calls[0]
    assert (
        len(calls),
        argv[-3:],
        {"--network=none", "--read-only", "--cap-drop=all"} <= set(argv),
        request["size_bytes"],
        len(request["ranges"]),
        base64.b64decode(request["ranges"][0]["data_b64"]),
        base64.b64decode(request["ranges"][1]["data_b64"]),
    ) == (
        1,
        ["python", "-m", media_probe.WORKER_MODULE],
        True,
        len(video),
        2,
        video[:64],
        video[tail_start:],
    )

    meta = store.get("proj-1", s3_key)
    assert meta is not None
    assert (
        meta.state,
        meta.content_sha256,
        meta.size_bytes,
        meta.mime_type,
        meta.facets_extractor,
    ) == (CatalogState.READY, content_sha256, len(video), "video/mp4", media_probe.PROBE_VERSION)
    assert meta.facets == {
        "duration_us": 2_500_000,
        "frame_rate": 30000 / 1001,
        "time_base": "1/30000",
        "size_bytes": len(video),
        "mime_type": "video/mp4",
        "probe_version": media_probe.PROBE_VERSION,
        "probe_state": "ok",
    }


@pytest.mark.parametrize("failure", ["malformed", "unavailable"])
def test_video_probe_failure_is_named_and_preserves_identity(monkeypatch, failure):
    s3_key = "proj-1/uploads/clip.mp4"
    video = b"\x00\x00\x00\x18ftypisom" + bytes(128)
    content_sha256 = hashlib.sha256(video).hexdigest()
    client = _CatalogS3Client({s3_key: video})
    store = FakeCatalogMetaStore()
    row = replace(
        _provenance_row(sha256=content_sha256),
        key=s3_key,
        size=len(video),
        content_type="video/mp4",
    )
    monkeypatch.setattr(provenance, "provenance_pool", lambda: _ProvenancePool(row))
    monkeypatch.setenv(embed_sandbox.SANDBOX_ENV, "podman")
    monkeypatch.setenv(embed_sandbox.IMAGE_ENV, "umrs-step:test")

    def fake_runner(_argv, *, input_text, timeout):
        if failure == "unavailable":
            raise embed_sandbox.EmbeddingSandboxError("probe unavailable " + "x" * 1000)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "duration_us": "not-a-number",
                    "frame_rate": 25.0,
                    "time_base": "1/1000",
                    "size_bytes": len(video),
                    "mime_type": "video/mp4",
                    "probe_version": media_probe.PROBE_VERSION,
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(embed_sandbox, "_default_runner", fake_runner)
    ingest_object(
        client,
        "bucket",
        s3_key=s3_key,
        object_etag="abc",
        project_id="proj-1",
        owner="user-1",
        meta_store=store,
    )

    meta = store.get("proj-1", s3_key)
    assert meta is not None
    assert (
        meta.state,
        meta.object_etag,
        meta.content_sha256,
        meta.size_bytes,
        meta.mime_type,
        meta.facets["probe_state"],
        0 < len(meta.facets["probe_error"]) <= 240,
        meta.facets["probe_version"],
        meta.facets_extractor,
        meta.facets["size_bytes"],
        meta.facets["mime_type"],
        {"duration_us", "frame_rate", "time_base"} & meta.facets.keys(),
    ) == (
        CatalogState.READY,
        "abc",
        content_sha256,
        len(video),
        "video/mp4",
        failure,
        True,
        media_probe.PROBE_VERSION,
        media_probe.PROBE_VERSION,
        len(video),
        "video/mp4",
        set(),
    )


@pytest.mark.parametrize("pool_kind", ["none", "broken"])
def test_ingest_ignores_unavailable_provenance_pool(monkeypatch, pool_kind):
    s3_key = "proj-1/uploads/big.txt"
    client = _CatalogS3Client({s3_key: b"abcdefghijklmnopqrstuvwxyz"})
    store = FakeCatalogMetaStore()
    pool = None if pool_kind == "none" else _BrokenProvenancePool()
    monkeypatch.setattr(provenance, "provenance_pool", lambda: pool)

    ingest_object(
        client,
        "bucket",
        s3_key=s3_key,
        object_etag="abc",
        project_id="proj-1",
        owner="user-1",
        max_extract_bytes=4,
        meta_store=store,
    )

    meta = store.get("proj-1", s3_key)
    assert meta is not None
    assert meta.state is CatalogState.READY
    assert meta.content_sha256 is None
    assert client.object_ranges[s3_key] == ["bytes=0-3"]


class _CatalogS3Client:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = dict(objects)
        self.object_ranges: dict[str, list[str]] = {}

    def head_object(self, *, Bucket: str, Key: str):
        if Key not in self.objects:
            raise _missing_key(Key)
        return {"ContentLength": len(self.objects[Key]), "ETag": '"abc"'}

    def get_object(self, *, Bucket: str, Key: str, Range: str | None = None):
        if Key not in self.objects:
            raise _missing_key(Key)
        content = self.objects[Key]
        if Range is not None:
            self.object_ranges.setdefault(Key, []).append(Range)
            start_raw, end_raw = Range.removeprefix("bytes=").split("-", 1)
            start = int(start_raw)
            end = int(end_raw)
            content = content[start : end + 1]
        return {"Body": io.BytesIO(content)}

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes | str,
        ContentType: str | None = None,
    ) -> dict[str, Any]:
        self.objects[Key] = Body.encode("utf-8") if isinstance(Body, str) else Body
        return {"ETag": '"abc"'}

    def get_paginator(self, name: str):
        assert name == "list_objects_v2"
        return _CatalogPaginator(self.objects)


def _provenance_row(
    *,
    source_kind: str = "local_upload",
    sha256_state: str = "verified",
    etag: str = "abc",
    sha256: str = "a" * 64,
) -> provenance.ObjectProvenance:
    return provenance.ObjectProvenance(
        bucket="bucket",
        key="proj-1/uploads/big.txt",
        etag=etag,
        size=26,
        sha256=sha256,
        sha256_state=sha256_state,
        content_type="text/plain",
        source_kind=source_kind,
        source_ref={"verified_by": "test"},
    )


class _ProvenancePool:
    def __init__(self, row: provenance.ObjectProvenance | None) -> None:
        self.conn = _ProvenanceConnection(row)
        self.released: list[_ProvenanceConnection] = []

    def getconn(self) -> _ProvenanceConnection:
        return self.conn

    def putconn(self, conn: _ProvenanceConnection) -> None:
        self.released.append(conn)


class _BrokenProvenancePool:
    def getconn(self) -> None:
        raise ConnectionError("provenance unavailable")


class _ProvenanceConnection:
    def __init__(self, row: provenance.ObjectProvenance | None) -> None:
        self.row = row
        self.queries: list[tuple[str, tuple[Any, ...]]] = []

    def cursor(self) -> _ProvenanceCursor:
        return _ProvenanceCursor(self)

    def rollback(self) -> None:
        return None


class _ProvenanceCursor:
    def __init__(self, conn: _ProvenanceConnection) -> None:
        self.conn = conn

    def __enter__(self) -> _ProvenanceCursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.conn.queries.append((sql, params))

    def fetchall(self) -> list[tuple[Any, ...]]:
        if self.conn.row is None:
            return []
        return [tuple(getattr(self.conn.row, column) for column in provenance._COLUMNS)]


class _CatalogPaginator:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects

    def paginate(self, *, Bucket: str, Prefix: str):
        contents = [{"Key": key} for key in self.objects if key.startswith(Prefix)]
        return [{"Contents": contents}]


def _missing_key(key: str) -> ClientError:
    return ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": f"missing {key}"}},
        "GetObject",
    )
