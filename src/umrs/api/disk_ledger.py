"""Per-user disk budget ledger (ADR-051 D-3).

Attribution ledger: rows `user_disk_usage` (per-user sum) + `user_disk_objects`
(hash-dedup per uploader — each unique content hash is charged against the
uploader ONCE; a re-upload of the same hash under the same user is free).

Detour accounting deliberately does NOT exist (ambient rows still count).
The module guards ONE write point per lane (multipart upload receipts and
s3-staged durable uploads downstream of it).

Reservations (wave I-1, alpha plan decision A6, ADR-128): an intake upload
reserves its declared size at create (``user_disk_reservations``, migration
0157); abort, TTL expiry or a verify mismatch releases it, and a verified
upload settles it into a charge (wave I-3). Both are keyed on the reservation
id, so a repeat (a restart, a second process) changes nothing.

Every check against the limit counts usage plus open reservations, under one
per-user lock: an upload lane cannot spend bytes another upload holds.
"""

from __future__ import annotations

import os
from typing import Any

from umrs.api.typed_errors import PlatformError


def disk_bytes_max() -> int:
    """Per-user disk budget in bytes (``0`` = uncapped)."""
    return max(0, int(os.environ.get("UMRS_USER_DISK_BYTES_MAX", str(100 * (1 << 30)))))


class DiskLedger:
    """psycopg2-shaped sync store over the 0096 ledger tables."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def usage(self, user_id: str) -> int:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT bytes_used FROM user_disk_usage WHERE user_id = %s", (user_id,)
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def _lock_user(self, user_id: str) -> None:
        """Serialize this user's ledger writes until commit or rollback."""
        self._conn.cursor().execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))", (f"disk:{user_id}",)
        )

    def _hash_charged(self, user_id: str, content_hash: str) -> bool:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT 1 FROM user_disk_objects WHERE user_id = %s AND content_hash = %s",
            (user_id, content_hash),
        )
        return cur.fetchone() is not None

    def charge(
        self, user_id: str, *, content_hash: str, byte_size: int
    ) -> dict[str, int]:
        """Charge ``byte_size`` of one unique object against one user, or
        raise typed quota.disk_bytes_exceeded when usage plus open
        reservations plus this object exceed the limit.

        Re-uploads of the same hash cost nothing (named dedup contract). A
        refusal rolls back here, so the per-user lock is not held while the
        caller deletes the staged bytes."""
        try:
            self._lock_user(user_id)
            charged = self._charge_rows(
                user_id, content_hash=content_hash, byte_size=byte_size
            )
        except Exception:
            self._rollback()
            raise
        self._conn.commit()
        return charged

    def _charge_rows(
        self,
        user_id: str,
        *,
        content_hash: str,
        byte_size: int,
        enforce_limit: bool = True,
    ) -> dict[str, int]:
        """:meth:`charge` without lock and commit (shared with :meth:`settle`).
        ``enforce_limit=False`` is for bytes the limit already admitted (a
        reservation): they are charged even if the limit was lowered since."""
        if self._hash_charged(user_id, content_hash):
            usage = self.usage(user_id)
            return {"charged": 0, "usage": usage, "limit": disk_bytes_max()}
        cur = self._conn.cursor()
        usage = self.usage(user_id)
        limit = disk_bytes_max()
        if enforce_limit and limit > 0:
            held = usage + self.reserved(user_id)
            if held + byte_size > limit:
                raise_typed_quota(
                    limit=limit, usage=held, byte_size=byte_size, user_id=user_id
                )
        byte_size = int(byte_size or 0)
        cur.execute(
            """INSERT INTO user_disk_usage (user_id, bytes_used, updated_at)
               VALUES (%s, %s, now())
               ON CONFLICT (user_id) DO UPDATE
                 SET bytes_used = user_disk_usage.bytes_used + %s,
                     updated_at = now()""",
            (user_id, byte_size, byte_size),
        )
        cur.execute(
            """INSERT INTO user_disk_objects (user_id, content_hash, bytes)
               VALUES (%s, %s, %s)
               ON CONFLICT (content_hash, user_id) DO NOTHING""",
            (user_id, content_hash, byte_size),
        )
        return {"charged": byte_size, "usage": usage + byte_size, "limit": limit}

    # -- reservations (alpha plan decision A6, wave I-1; migration 0157) ------
    #
    # An intake upload reserves its declared size when it is created, so no
    # byte moves before the quota check. A reservation counts against the
    # limit of later reservations and charges; it is released on abort (or
    # TTL) and settled into a charge at completion.

    def reserved(self, user_id: str) -> int:
        """Bytes the user holds in open reservations."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT COALESCE(SUM(bytes), 0) FROM user_disk_reservations "
            "WHERE user_id = %s",
            (user_id,),
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def held(self, user_id: str) -> tuple[int, int]:
        """(usage, reserved) at one moment: one statement, so without the
        per-user lock a settle cannot fall between the two numbers."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT COALESCE((SELECT bytes_used FROM user_disk_usage "
            "WHERE user_id = %s), 0), COALESCE((SELECT SUM(bytes) "
            "FROM user_disk_reservations WHERE user_id = %s), 0)",
            (user_id, user_id),
        )
        usage, reserved = cur.fetchone()
        return int(usage), int(reserved)

    def reserve(
        self, user_id: str, *, reservation_id: str, byte_size: int
    ) -> dict[str, int]:
        """Hold ``byte_size`` for one upload, or raise typed
        quota.disk_bytes_exceeded when usage plus open reservations plus this
        one exceed the limit. One reservation per id (a repeat holds nothing
        more)."""
        byte_size = max(0, int(byte_size or 0))
        cur = self._conn.cursor()
        self._lock_user(user_id)
        held = self.usage(user_id) + self.reserved(user_id)
        limit = disk_bytes_max()
        if limit > 0 and held + byte_size > limit:
            self._rollback()
            raise_typed_quota(
                limit=limit, usage=held, byte_size=byte_size, user_id=user_id
            )
        cur.execute(
            """INSERT INTO user_disk_reservations (reservation_id, user_id, bytes)
               VALUES (%s, %s, %s)
               ON CONFLICT (reservation_id) DO NOTHING""",
            (reservation_id, user_id, byte_size),
        )
        self._conn.commit()
        return {"reserved": byte_size, "held": held + byte_size, "limit": limit}

    def _delete_reservation(self, reservation_id: str) -> int | None:
        """The bytes the deleted reservation held; None when there was none."""
        cur = self._conn.cursor()
        cur.execute(
            "DELETE FROM user_disk_reservations WHERE reservation_id = %s "
            "RETURNING bytes",
            (reservation_id,),
        )
        row = cur.fetchone()
        return int(row[0]) if row else None

    def release(self, reservation_id: str) -> int:
        """Drop one reservation (abort, TTL, mismatch); the bytes it held, 0
        if none (a second release is a no-op)."""
        released = self._delete_reservation(reservation_id)
        self._conn.commit()
        return released or 0

    def settle(
        self,
        user_id: str,
        *,
        reservation_id: str,
        content_hash: str,
        byte_size: int,
    ) -> dict[str, int]:
        """Turn a reservation into a charge of the stored bytes, in one
        transaction: the reservation goes, :meth:`charge` runs (hash-dedup
        included). The bytes were admitted when they were reserved, so a
        limit lowered since does not refuse them (a refusal would leave the
        reservation held for ever); a database error rolls back.

        Keyed on the reservation (wave I-3): with no reservation (settled or
        released already, by this or another process) nothing is charged, so
        a second settle after a restart is a no-op. The per-user lock keeps
        a concurrent check from reading usage before this commit and the
        reservations after it, which would count the bytes nowhere."""
        self._lock_user(user_id)
        released = self._delete_reservation(reservation_id)
        if released is None:
            self._conn.commit()
            return {"charged": 0, "released": 0, "limit": disk_bytes_max()}
        try:
            charged = self._charge_rows(
                user_id,
                content_hash=content_hash,
                byte_size=byte_size,
                enforce_limit=False,
            )
        except Exception:
            self._rollback()
            raise
        self._conn.commit()
        return {**charged, "released": released}

    def _rollback(self) -> None:
        rollback = getattr(self._conn, "rollback", None)
        if rollback is not None:
            rollback()


def raise_typed_quota(*, limit: int, usage: int, byte_size: int, user_id: str) -> None:
    from fastapi import HTTPException

    raise HTTPException(
        **PlatformError.quota(
            "disk_bytes_exceeded",
            f"disk budget exceeded for user {user_id}: "
            f"current={usage} extra={byte_size} limit={limit}",
        ).to_http_parts()
    )


__all__ = ["DiskLedger", "disk_bytes_max"]
