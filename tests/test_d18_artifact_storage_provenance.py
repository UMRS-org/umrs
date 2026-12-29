"""D-18: content-addressed artifact writes record best-effort provenance."""

from __future__ import annotations

import hashlib
from typing import Any

from umrs.knowledge import artifact_storage as artifact_storage_module
from umrs.knowledge.artifact_storage import ArtifactStorage

_BUCKET = "knowledge-test"
_PROJECT = "project-d18"
_BODY = b"artifact bytes for provenance"
_SHA256 = hashlib.sha256(_BODY).hexdigest()
_MD5 = hashlib.md5(_BODY, usedforsecurity=False).hexdigest()
_KEY = f"projects/{_PROJECT}/knowledge/artifacts/{_SHA256}"


class _S3:
    class exceptions:
        class ClientError(Exception):
            pass

    def __init__(self, etag: str | None = "matching") -> None:
        self.etag = _MD5 if etag == "matching" else etag
        self.objects: dict[str, bytes] = {}
        self.puts: list[dict[str, Any]] = []
        self.copies: list[dict[str, Any]] = []

    def put_object(self, **kwargs: Any) -> None:
        self.puts.append(kwargs)
        self.objects[kwargs["Key"]] = kwargs["Body"]

    def copy_object(self, **kwargs: Any) -> None:
        self.copies.append(kwargs)
        source = kwargs["CopySource"]
        self.objects[kwargs["Key"]] = self.objects[source["Key"]]

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        del Bucket
        if Key not in self.objects:
            raise self.exceptions.ClientError()
        head: dict[str, Any] = {"ContentLength": len(self.objects[Key])}
        if self.etag is not None:
            head["ETag"] = f'"{self.etag}"'
        return head


class _BrokenPool:
    def getconn(self) -> None:
        raise ConnectionError("provenance unavailable")


def _capture_rows(monkeypatch: Any) -> list[Any]:
    rows: list[Any] = []

    def capture(_pool: Any, row: Any) -> bool:
        rows.append(row)
        return True

    monkeypatch.setattr(artifact_storage_module, "record_best_effort", capture)
    return rows


def test_put_artifact_records_verified_provenance(monkeypatch: Any) -> None:
    rows = _capture_rows(monkeypatch)
    s3 = _S3()
    origin = {"source": "d18-test", "upload": "artifact"}
    storage = ArtifactStorage(
        s3,
        _BUCKET,
        provenance_pool=object(),
        origin=origin,
    )

    result = storage.put_artifact(_PROJECT, _BODY, mime_type="text/plain")

    assert (result, len(s3.puts), len(rows)) == (
        (_SHA256, len(_BODY), None),
        1,
        1,
    )
    row = rows[0]
    assert (
        row.bucket,
        row.key,
        row.etag,
        row.sha256,
        row.sha256_state,
        row.size,
        row.content_type,
    ) == (_BUCKET, _KEY, _MD5, _SHA256, "verified", len(_BODY), "text/plain")
    assert (row.source_kind, row.source_ref, row.project_id) == (
        "local_upload",
        origin,
        _PROJECT,
    )


def test_copy_records_source_object_provenance(monkeypatch: Any) -> None:
    rows = _capture_rows(monkeypatch)
    s3 = _S3()
    source_bucket = "staged-test"
    source_key = "knowledge-uploads/project-d18/artifact"
    s3.objects[source_key] = _BODY
    origin = {"source": "d18-test", "upload": "staged"}
    storage = ArtifactStorage(
        s3,
        _BUCKET,
        provenance_pool=object(),
        origin=origin,
    )

    result = storage.copy_artifact(
        _PROJECT,
        _SHA256,
        source_bucket=source_bucket,
        source_key=source_key,
        size=len(_BODY),
        etag=_MD5,
        md5=_MD5,
    )

    assert result == (_SHA256, len(_BODY))
    assert s3.copies == [
        {
            "Bucket": _BUCKET,
            "Key": _KEY,
            "CopySource": {"Bucket": source_bucket, "Key": source_key},
            "CopySourceIfMatch": _MD5,
        }
    ]
    (row,) = rows
    assert (
        row.bucket,
        row.key,
        row.etag,
        row.sha256,
        row.sha256_state,
        row.size,
        row.content_type,
    ) == (_BUCKET, _KEY, _MD5, _SHA256, "verified", len(_BODY), "")
    assert (row.source_kind, row.source_ref, row.project_id) == (
        "local_upload",
        {**origin, "source_bucket": source_bucket, "source_key": source_key},
        _PROJECT,
    )


def test_existing_artifact_is_not_re_attested(monkeypatch: Any) -> None:
    rows = _capture_rows(monkeypatch)
    s3 = _S3()
    s3.objects[_KEY] = _BODY
    storage = ArtifactStorage(s3, _BUCKET, provenance_pool=object())

    result = storage.put_artifact(_PROJECT, _BODY)

    assert result == (_SHA256, len(_BODY), None)
    assert s3.puts == []
    assert rows == []


def test_artifact_provenance_is_best_effort_and_etag_checked(monkeypatch: Any) -> None:
    real_record_best_effort = artifact_storage_module.record_best_effort
    for etag, expected_state, expected_rows in (
        (None, None, 0),
        ("multipart-2", "pending", 1),
        ("0" * 32, None, 0),
    ):
        rows = _capture_rows(monkeypatch)
        storage = ArtifactStorage(
            _S3(etag=etag), _BUCKET, provenance_pool=object()
        )

        result = storage.put_artifact(_PROJECT, _BODY)

        assert result == (_SHA256, len(_BODY), None)
        assert len(rows) == expected_rows
        if expected_state is not None:
            assert rows[0].sha256_state == expected_state
            assert rows[0].sha256 == _SHA256

    monkeypatch.setattr(
        artifact_storage_module, "record_best_effort", real_record_best_effort
    )
    storage = ArtifactStorage(_S3(), _BUCKET, provenance_pool=_BrokenPool())
    assert storage.put_artifact(_PROJECT, _BODY) == (_SHA256, len(_BODY), None)
