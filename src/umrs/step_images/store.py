"""Registered self-service step images (migration 0174; ADR-110 D-3).

This is registration metadata only. Nothing here resolves an image for a
workflow or changes the images a site trusts (ADR-110 D-8).

The psycopg2 store and its in-memory twin expose the same owner-scoped API.
A tag is immutable: repeating its registration with the same archive digest
returns the unchanged row, while another digest is refused. Postgres takes a
per-owner transaction lock before reading usage and inserting, so concurrent
registrations cannot both pass the owner's count and byte caps.
"""

from __future__ import annotations

import copy
import json
import threading
from datetime import datetime, timezone
from typing import Any

STEP_IMAGE_STATUSES = ("pending", "verified", "rejected")
DEFAULT_MAX_IMAGE_BYTES = 20 * 1024**3
DEFAULT_MAX_IMAGES_PER_USER = 5
DEFAULT_MAX_USER_BYTES = 60 * 1024**3
_MEMORY_LOCK = threading.RLock()

STEP_IMAGE_COLUMNS = (
    "owner",
    "name",
    "tag",
    "image_id",
    "archive_sha256",
    "diff_ids",
    "base_image_id",
    "size_bytes",
    "status",
    "reasons",
    "pinned",
    "last_used_at",
    "created_at",
    "updated_at",
)
_STORE_COLUMNS = STEP_IMAGE_COLUMNS + ("object_version",)


class StepImageTagConflict(ValueError):
    """A registered tag was offered a different archive SHA-256."""


class StepImageCapExceeded(ValueError):
    """A registration would exceed its image or owner cap."""


class StepImageStatusError(ValueError):
    """A status change was not a pending-to-terminal transition."""


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def image_view(row: dict[str, Any]) -> dict[str, Any]:
    """Return a detached row with database timestamps in wire form."""
    view = {key: _iso(copy.deepcopy(row.get(key))) for key in STEP_IMAGE_COLUMNS}
    if "object_version" in row:
        view["object_version"] = _iso(copy.deepcopy(row["object_version"]))
    return view


def _ref(owner: str, name: str, tag: str) -> str:
    return f"{owner}/{name}:{tag}"


def _same_object(row: dict[str, Any], archive_sha256: str, object_version: str | None) -> bool:
    expected = object_version if object_version is not None else archive_sha256
    stored_version = row.get("object_version")
    if stored_version:
        return expected == stored_version or (
            object_version is None and expected == row.get("archive_sha256")
        )
    return row.get("archive_sha256") == expected


def _check_caps(
    owner: str,
    size_bytes: int,
    count: int,
    total_bytes: int,
    *,
    max_image_bytes: int,
    max_images_per_user: int,
    max_user_bytes: int,
) -> None:
    if size_bytes < 0:
        raise ValueError("step image size_bytes must not be negative")
    if size_bytes > max_image_bytes:
        raise StepImageCapExceeded(
            f"step image for {owner} is {size_bytes} bytes; "
            f"the per-image cap is {max_image_bytes} bytes"
        )
    if count >= max_images_per_user:
        raise StepImageCapExceeded(
            f"step image count cap for {owner}: another image would exceed "
            f"{max_images_per_user} images"
        )
    if total_bytes + size_bytes > max_user_bytes:
        raise StepImageCapExceeded(
            f"step image byte cap for {owner}: {total_bytes + size_bytes} bytes "
            f"would exceed {max_user_bytes} bytes"
        )


def _validate_caps(
    max_image_bytes: int, max_images_per_user: int, max_user_bytes: int
) -> None:
    for label, value in (
        ("max_image_bytes", max_image_bytes),
        ("max_images_per_user", max_images_per_user),
        ("max_user_bytes", max_user_bytes),
    ):
        if value < 0:
            raise ValueError(f"{label} must not be negative")


_SELECT = f"SELECT {', '.join(_STORE_COLUMNS)} FROM step_images"
_RETURNING = f" RETURNING {', '.join(_STORE_COLUMNS)}"
_GET_SQL = _SELECT + " WHERE owner = %s AND name = %s AND tag = %s"
_LIST_SQL = _SELECT + " WHERE owner = %s ORDER BY name, tag"
_USAGE_SQL = (
    "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM step_images WHERE owner = %s"
)
_LOCK_OWNER_SQL = (
    "SELECT pg_advisory_xact_lock(hashtext('umrs.step_images'), hashtext(%s))"
)
_INSERT_SQL = (
    "INSERT INTO step_images"
    " (owner, name, tag, image_id, archive_sha256, diff_ids, base_image_id,"
    " size_bytes, pinned, object_version) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)"
    + _RETURNING
)
_SET_STATUS_SQL = (
    "UPDATE step_images SET status = %s, reasons = %s::jsonb, updated_at = now()"
    ", image_id = COALESCE(%s, image_id), archive_sha256 = COALESCE(%s, archive_sha256)"
    ", diff_ids = COALESCE(%s::jsonb, diff_ids), base_image_id = COALESCE(%s, base_image_id)"
    ", size_bytes = COALESCE(%s, size_bytes)"
    " WHERE owner = %s AND name = %s AND tag = %s AND status = 'pending'" + _RETURNING
)
_SET_PINNED_SQL = (
    "UPDATE step_images SET pinned = %s, updated_at = now()"
    " WHERE owner = %s AND name = %s AND tag = %s" + _RETURNING
)
_MARK_USED_SQL = (
    "UPDATE step_images SET last_used_at = now(), updated_at = now()"
    " WHERE owner = %s AND name = %s AND tag = %s" + _RETURNING
)
_DELETE_SQL = (
    "DELETE FROM step_images WHERE owner = %s AND name = %s AND tag = %s"
    " RETURNING owner"
)


def _row(row: tuple[Any, ...]) -> dict[str, Any]:
    return image_view(dict(zip(_STORE_COLUMNS, row)))


class StepImageStore:
    """Postgres-backed store over a psycopg2-shaped connection pool."""

    def __init__(
        self,
        db_pool: Any,
        *,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_images_per_user: int = DEFAULT_MAX_IMAGES_PER_USER,
        max_user_bytes: int = DEFAULT_MAX_USER_BYTES,
    ) -> None:
        _validate_caps(max_image_bytes, max_images_per_user, max_user_bytes)
        self._pool = db_pool
        self.max_image_bytes = max_image_bytes
        self.max_images_per_user = max_images_per_user
        self.max_user_bytes = max_user_bytes

    def _rows(self, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() if cur.description else []
            conn.commit()
            return list(rows)
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def get(self, owner: str, name: str, tag: str) -> dict[str, Any] | None:
        rows = self._rows(_GET_SQL, (owner, name, tag))
        return _row(rows[0]) if rows else None

    def list(self, owner: str) -> list[dict[str, Any]]:
        return [_row(row) for row in self._rows(_LIST_SQL, (owner,))]

    def register(
        self,
        owner: str,
        name: str,
        tag: str,
        image_id: str,
        archive_sha256: str,
        diff_ids: list[str],
        base_image_id: str | None,
        size_bytes: int,
        *,
        pinned: bool = False,
        object_version: str | None = None,
    ) -> dict[str, Any]:
        """Insert a pending image, or return the unchanged registered tag."""
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_LOCK_OWNER_SQL, (owner,))
                cur.execute(_GET_SQL, (owner, name, tag))
                found = cur.fetchone()
                if found is not None:
                    result = _row(found)
                    if not _same_object(result, archive_sha256, object_version):
                        raise StepImageTagConflict(
                            f"{_ref(owner, name, tag)} is already registered with another "
                            "archive SHA-256; tags never move"
                        )
                else:
                    cur.execute(_USAGE_SQL, (owner,))
                    count, total_bytes = cur.fetchone()
                    _check_caps(
                        owner,
                        size_bytes,
                        int(count),
                        int(total_bytes),
                        max_image_bytes=self.max_image_bytes,
                        max_images_per_user=self.max_images_per_user,
                        max_user_bytes=self.max_user_bytes,
                    )
                    cur.execute(
                        _INSERT_SQL,
                        (
                            owner,
                            name,
                            tag,
                            image_id,
                            archive_sha256,
                            json.dumps(diff_ids),
                            base_image_id,
                            size_bytes,
                            pinned,
                            object_version or archive_sha256,
                        ),
                    )
                    result = _row(cur.fetchone())
            conn.commit()
            return result
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def set_status(
        self,
        owner: str,
        name: str,
        tag: str,
        status: str,
        reasons: list[str],
        *,
        image_id: str | None = None,
        archive_sha256: str | None = None,
        diff_ids: list[str] | None = None,
        base_image_id: str | None = None,
        size_bytes: int | None = None,
    ) -> dict[str, Any] | None:
        if self.get(owner, name, tag) is None:
            return None
        if status not in ("verified", "rejected"):
            raise StepImageStatusError(
                "step image status can become verified or rejected"
            )
        rows = self._rows(_SET_STATUS_SQL, (
            status, json.dumps(reasons), image_id, archive_sha256,
            json.dumps(diff_ids) if diff_ids is not None else None,
            base_image_id, size_bytes, owner, name, tag,
        ))
        if rows:
            return _row(rows[0])
        current = self.get(owner, name, tag)
        if current is None:
            return None
        raise StepImageStatusError(
            f"{_ref(owner, name, tag)} is {current['status']}; "
            "only a pending image can change status"
        )

    def set_pinned(
        self, owner: str, name: str, tag: str, pinned: bool = True
    ) -> dict[str, Any] | None:
        rows = self._rows(_SET_PINNED_SQL, (pinned, owner, name, tag))
        return _row(rows[0]) if rows else None

    def mark_used(self, owner: str, name: str, tag: str) -> dict[str, Any] | None:
        rows = self._rows(_MARK_USED_SQL, (owner, name, tag))
        return _row(rows[0]) if rows else None

    def delete(self, owner: str, name: str, tag: str) -> bool:
        """Remove one owner's registry row, leaving its archive object alone."""
        return bool(self._rows(_DELETE_SQL, (owner, name, tag)))


class InMemoryStepImageStore:
    """The same contract over a dictionary, including atomic owner caps."""

    def __init__(
        self,
        rows: dict[tuple[str, str, str], dict[str, Any]] | None = None,
        *,
        max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
        max_images_per_user: int = DEFAULT_MAX_IMAGES_PER_USER,
        max_user_bytes: int = DEFAULT_MAX_USER_BYTES,
    ) -> None:
        _validate_caps(max_image_bytes, max_images_per_user, max_user_bytes)
        self._rows = {} if rows is None else rows
        # Stores sharing a rows mapping also share the cap-check transaction.
        self._lock = _MEMORY_LOCK
        self.max_image_bytes = max_image_bytes
        self.max_images_per_user = max_images_per_user
        self.max_user_bytes = max_user_bytes

    def get(self, owner: str, name: str, tag: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get((owner, name, tag))
            return image_view(row) if row is not None else None

    def list(self, owner: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = [self._rows[key] for key in sorted(self._rows) if key[0] == owner]
            return [image_view(row) for row in rows]

    def register(
        self,
        owner: str,
        name: str,
        tag: str,
        image_id: str,
        archive_sha256: str,
        diff_ids: list[str],
        base_image_id: str | None,
        size_bytes: int,
        *,
        pinned: bool = False,
        object_version: str | None = None,
    ) -> dict[str, Any]:
        key = (owner, name, tag)
        with self._lock:
            existing = self._rows.get(key)
            if existing is not None:
                if not _same_object(existing, archive_sha256, object_version):
                    raise StepImageTagConflict(
                        f"{_ref(owner, name, tag)} is already registered with another "
                        "archive SHA-256; tags never move"
                    )
                return image_view(existing)
            owned = [row for row in self._rows.values() if row["owner"] == owner]
            _check_caps(
                owner,
                size_bytes,
                len(owned),
                sum(row["size_bytes"] for row in owned),
                max_image_bytes=self.max_image_bytes,
                max_images_per_user=self.max_images_per_user,
                max_user_bytes=self.max_user_bytes,
            )
            now = _now()
            self._rows[key] = {
                "owner": owner,
                "name": name,
                "tag": tag,
                "image_id": image_id,
                "archive_sha256": archive_sha256,
                "diff_ids": list(diff_ids),
                "base_image_id": base_image_id,
                "size_bytes": size_bytes,
                "status": "pending",
                "reasons": [],
                "pinned": pinned,
                "last_used_at": None,
                "created_at": now,
                "updated_at": now,
                "object_version": object_version or archive_sha256,
            }
            return image_view(self._rows[key])

    def set_status(
        self,
        owner: str,
        name: str,
        tag: str,
        status: str,
        reasons: list[str],
        *,
        image_id: str | None = None,
        archive_sha256: str | None = None,
        diff_ids: list[str] | None = None,
        base_image_id: str | None = None,
        size_bytes: int | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get((owner, name, tag))
            if row is None:
                return None
            if status not in ("verified", "rejected"):
                raise StepImageStatusError(
                    "step image status can become verified or rejected"
                )
            if row["status"] != "pending":
                raise StepImageStatusError(
                    f"{_ref(owner, name, tag)} is {row['status']}; "
                    "only a pending image can change status"
                )
            row["status"] = status
            row["reasons"] = list(reasons)
            for key, value in {
                "image_id": image_id,
                "archive_sha256": archive_sha256,
                "diff_ids": diff_ids,
                "base_image_id": base_image_id,
                "size_bytes": size_bytes,
            }.items():
                if value is not None:
                    row[key] = copy.deepcopy(value)
            row["updated_at"] = _now()
            return image_view(row)

    def set_pinned(
        self, owner: str, name: str, tag: str, pinned: bool = True
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get((owner, name, tag))
            if row is None:
                return None
            row["pinned"] = pinned
            row["updated_at"] = _now()
            return image_view(row)

    def mark_used(self, owner: str, name: str, tag: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get((owner, name, tag))
            if row is None:
                return None
            row["last_used_at"] = _now()
            row["updated_at"] = _now()
            return image_view(row)

    def delete(self, owner: str, name: str, tag: str) -> bool:
        with self._lock:
            return self._rows.pop((owner, name, tag), None) is not None


__all__ = [
    "DEFAULT_MAX_IMAGES_PER_USER",
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_MAX_USER_BYTES",
    "STEP_IMAGE_COLUMNS",
    "STEP_IMAGE_STATUSES",
    "InMemoryStepImageStore",
    "StepImageCapExceeded",
    "StepImageStatusError",
    "StepImageStore",
    "StepImageTagConflict",
    "image_view",
]
