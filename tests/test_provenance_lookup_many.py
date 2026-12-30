"""Batched object-provenance reads keep object versions aligned."""

from __future__ import annotations

from typing import Any

from umrs.data_catalog import provenance


def _row(bucket: str, key: str, etag: str) -> provenance.ObjectProvenance:
    return provenance.ObjectProvenance(
        bucket=bucket,
        key=key,
        etag=etag,
        size=1,
        sha256=None,
        sha256_state="pending",
        content_type="application/octet-stream",
        source_kind="local_upload",
        source_ref={"requested": f"{bucket}/{key}/{etag}"},
    )


class _Cursor:
    def __init__(self, rows: list[provenance.ObjectProvenance]) -> None:
        self.rows = rows
        self.read: list[provenance.ObjectProvenance] = []
        self.params: tuple[Any, ...] | None = None

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        assert sql == provenance._SELECT_MANY
        self.params = params
        if len(params) == 2:
            # The old query read the Cartesian product of buckets and keys.
            buckets, keys = params
            self.read = [
                row for row in self.rows if row.bucket in buckets and row.key in keys
            ]
            return
        buckets, keys, etags = params
        requested = set(zip(buckets, keys, etags, strict=True))
        self.read = [
            row
            for row in self.rows
            if (row.bucket, row.key, row.etag) in requested
            or (row.bucket, row.key, "") in requested
        ]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return [tuple(row.as_dict()[column] for column in provenance._COLUMNS) for row in self.read]


class _Connection:
    def __init__(self, rows: list[provenance.ObjectProvenance]) -> None:
        self.cur = _Cursor(rows)

    def cursor(self) -> _Cursor:
        return self.cur


def test_lookup_many_reads_only_requested_object_pairs() -> None:
    first = _row("bucket-a", "key-a", "etag-a")
    second = _row("bucket-b", "key-b", "etag-b")
    unrelated = _row("bucket-a", "key-b", "etag-b")
    conn = _Connection([first, unrelated, second])
    refs = [
        ("bucket-a", "key-a", "etag-a"),
        ("bucket-b", "key-b", "etag-b"),
        ("bucket-c", "key-c", "etag-c"),
    ]

    found = provenance.lookup_many(conn, refs)

    assert conn.cur.params == (
        ["bucket-a", "bucket-b", "bucket-c"],
        ["key-a", "key-b", "key-c"],
        ["etag-a", "etag-b", "etag-c"],
    )
    assert conn.cur.read == [first, second]
    assert found == {
        ("bucket-a", "key-a"): first,
        ("bucket-b", "key-b"): second,
        ("bucket-c", "key-c"): provenance.legacy_record("bucket-c", "key-c", "etag-c"),
    }
