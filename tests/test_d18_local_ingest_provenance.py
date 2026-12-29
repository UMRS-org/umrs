"""D-18: local-directory uploads record best-effort object provenance."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from umrs.data_catalog import provenance
from umrs.knowledge import local_ingest
from umrs.knowledge.local_ingest import UploadedObject, upload_local_files

_USE_PUT_ETAG = object()


class _S3:
    def __init__(self, *, head_etag: Any = _USE_PUT_ETAG, head_error: bool = False) -> None:
        self.head_etag = head_etag
        self.head_error = head_error
        self.bodies: list[bytes] = []
        self.heads: list[tuple[str, str]] = []
        self.put_etag = ""

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: Any) -> dict[str, str]:  # noqa: ARG002
        self.bodies.append(Body)
        self.put_etag = hashlib.md5(Body).hexdigest()
        return {"ETag": f'"{self.put_etag}"'}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.heads.append((Bucket, Key))
        if self.head_error:
            raise ConnectionError("head unavailable")
        if self.head_etag is None:
            return {}
        etag = self.put_etag if self.head_etag is _USE_PUT_ETAG else self.head_etag
        return {"ETag": f'"{etag}"', "ContentLength": len(self.bodies[-1])}


class _Cursor:
    def __init__(self, conn: _Conn) -> None:
        self.conn = conn

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.conn.executed.append((sql, params))


class _Conn:
    def __init__(self) -> None:
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.commits = 0

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        return None


class _Pool:
    def __init__(self) -> None:
        self.conn = _Conn()

    def getconn(self) -> _Conn:
        return self.conn

    def putconn(self, _conn: _Conn) -> None:
        return None

    def rows(self) -> list[dict[str, Any]]:
        return [
            dict(zip(provenance._COLUMNS, params, strict=False))
            for sql, params in self.conn.executed
            if sql.startswith("INSERT INTO object_provenance")
        ]


class _BrokenPool:
    def getconn(self) -> None:
        raise ConnectionError("pool exhausted")


def _input_file(tmp_path: Path) -> tuple[Path, bytes]:
    path = tmp_path / "paper.md"
    content = b"# Local paper\n\nBytes read by UMRS.\n"
    path.write_bytes(content)
    return path, content


def _expected_upload(path: Path, content: bytes) -> UploadedObject:
    return UploadedObject(
        s3_key=f"project-1/uploads/{path.name}",
        object_etag=hashlib.md5(content).hexdigest(),
        local_path=path,
        artifact_type="text",
    )


def test_local_directory_upload_records_verified_provenance(tmp_path: Path) -> None:
    path, content = _input_file(tmp_path)
    s3 = _S3()
    pool = _Pool()

    uploaded = upload_local_files(
        s3,
        "bucket",
        "project-1",
        tmp_path,
        provenance_pool=pool,
    )

    assert (uploaded, s3.bodies, s3.heads) == (
        [_expected_upload(path, content)],
        [content],
        [("bucket", uploaded[0].s3_key)],
    )
    [row] = pool.rows()
    assert (row["bucket"], row["key"], row["etag"], row["size"]) == (
        "bucket",
        uploaded[0].s3_key,
        hashlib.md5(content).hexdigest(),
        len(content),
    )
    assert (row["sha256"], row["sha256_state"], row["source_kind"]) == (
        hashlib.sha256(content).hexdigest(),
        "verified",
        "local_upload",
    )
    assert (row["project_id"], json.loads(row["source_ref"])) == (
        "project-1",
        {"local_path": str(path)},
    )
    assert pool.conn.commits == 1


@pytest.mark.parametrize(
    ("head_etag", "expected_state"),
    [
        (None, None),
        (hashlib.md5(b"content").hexdigest() + "-2", "pending"),
        ("0" * 32, None),
    ],
    ids=["missing", "multipart", "raced"],
)
def test_local_upload_does_not_verify_a_raced_or_multipart_etag(
    tmp_path: Path, head_etag: str | None, expected_state: str | None
) -> None:
    path, content = _input_file(tmp_path)
    s3 = _S3(head_etag=head_etag)
    pool = _Pool()

    uploaded = upload_local_files(
        s3,
        "bucket",
        "project-1",
        tmp_path,
        provenance_pool=pool,
    )

    assert uploaded == [_expected_upload(path, content)]
    if expected_state is None:
        assert pool.rows() == []
    else:
        [row] = pool.rows()
        assert row["sha256_state"] == expected_state
        assert row["sha256"] == hashlib.sha256(content).hexdigest()
    assert pool.conn.commits == (0 if expected_state is None else 1)


@pytest.mark.parametrize("failure", ["pool", "head", "record"])
def test_provenance_failure_does_not_fail_the_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    path, content = _input_file(tmp_path)
    s3 = _S3(head_error=failure == "head")
    pool: Any = _BrokenPool() if failure == "pool" else _Pool()
    if failure == "record":

        def fail_record(*_args: Any, **_kwargs: Any) -> bool:
            raise ConnectionError("record unavailable")

        monkeypatch.setattr(local_ingest, "record_best_effort", fail_record)
    caplog.set_level(logging.DEBUG)

    uploaded = upload_local_files(
        s3,
        "bucket",
        "project-1",
        tmp_path,
        provenance_pool=pool,
    )

    assert uploaded == [_expected_upload(path, content)]
    assert s3.bodies == [content]
    assert "provenance" in caplog.text.lower()
