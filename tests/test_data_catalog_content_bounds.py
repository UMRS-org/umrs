from __future__ import annotations

import io
from typing import Any

from umrs.data_catalog.artifacts import load_artifact_content
from umrs.data_catalog.schema import CatalogObjectMeta, CatalogState

_BUCKET = "catalog-bucket"
_ORIGINAL_KEY = "project/uploads/source.bin"
_EXTRACTED_KEY = "_data_catalog/extracted/source.txt"


class _UnboundedReadForbidden:
    def read(self, *_args: Any) -> bytes:
        raise AssertionError("unbounded Body.read() on extracted text")


class _RangeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self._objects = objects
        self.get_requests: list[tuple[str, str | None]] = []

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, int]:
        assert Bucket == _BUCKET
        return {"ContentLength": len(self._objects[Key])}

    def get_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Range: str | None = None,
    ) -> dict[str, Any]:
        assert Bucket == _BUCKET
        self.get_requests.append((Key, Range))
        if Range is None:
            return {"Body": _UnboundedReadForbidden()}
        start_raw, end_raw = Range.removeprefix("bytes=").split("-", 1)
        content = self._objects[Key][int(start_raw) : int(end_raw) + 1]
        return {"Body": io.BytesIO(content)}


def _meta() -> CatalogObjectMeta:
    return CatalogObjectMeta(
        s3_key=_ORIGINAL_KEY,
        object_etag="etag",
        state=CatalogState.READY,
        owner="owner",
        acl_scope="project",
        updated_at="2026-01-01T00:00:00Z",
        detected_modality="document",
        extracted_text_ref=_EXTRACTED_KEY,
    )


def test_extracted_text_read_honors_content_byte_cap() -> None:
    max_bytes = 5
    extracted = b"0123456789"
    client = _RangeS3({_ORIGINAL_KEY: b"original", _EXTRACTED_KEY: extracted})

    content = load_artifact_content(
        client,
        _BUCKET,
        _ORIGINAL_KEY,
        _meta(),
        max_bytes=max_bytes,
    )

    assert content == extracted[:max_bytes]
    assert len(content) <= max_bytes
    assert client.get_requests == [(_EXTRACTED_KEY, "bytes=0-4")]


def test_extracted_text_read_at_exact_content_byte_cap() -> None:
    extracted = b"12345"
    client = _RangeS3({_ORIGINAL_KEY: b"original", _EXTRACTED_KEY: extracted})

    content = load_artifact_content(
        client,
        _BUCKET,
        _ORIGINAL_KEY,
        _meta(),
        max_bytes=len(extracted),
    )

    assert content == extracted
    assert client.get_requests == [(_EXTRACTED_KEY, "bytes=0-4")]
