"""Self-service personal buckets (ADR-079).

A verified user creates ``<owner>.<project>.<alias>`` (and its ``-output``
pair) on the server's own object store through UMRS; the ``user_buckets``
row (migration 0115) records the owner. Two consumers ask :func:`owner_of`:

* the HPC lane's staging owner check (``umrs.server.step_staging``), next to
  the provisioned buckets of the user configs (``BucketsCfg``);
* the files API, which lets a caller upload / list / download / delete only
  in buckets they own.

No credential is stored or returned: the server performs every S3 operation
(constitution §2 — storage is written only through UMRS).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from umrs.shared.access_scopes import COMMONS_PROJECTS

logger = logging.getLogger(__name__)

#: One DNS-label-ish segment of a bucket name (S3 rules: lowercase letters,
#: digits, hyphens; no leading/trailing hyphen).
_SEGMENT_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,40}[a-z0-9])?")
_OUTPUT_SUFFIX = "-output"
#: S3 bucket names are 3..63 characters; ``-output`` must still fit.
_MAX_BUCKET_LEN = 63 - len(_OUTPUT_SUFFIX)
_TTL_SEC = 30.0


class UserBucketError(ValueError):
    """A bucket request that can never succeed as given (name, owner)."""


@dataclass(frozen=True)
class UserBucket:
    bucket: str
    owner_id: str
    project: str
    alias: str
    access: tuple[str, ...] = ()

    @property
    def output_bucket(self) -> str:
        return self.bucket + _OUTPUT_SUFFIX

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "output_bucket": self.output_bucket,
            "owner": self.owner_id,
            "project": self.project,
            "alias": self.alias,
            "access": list(self.access),
        }


def _segment(value: str) -> str:
    """``make_path_to_bucket_string`` rules (lowercase, spaces/_ → '-'), plus
    '@' and '.' → '-' so an e-mail-shaped identity (an OIDC ``sub``) still
    yields one bucket segment."""
    text = str(value or "").strip().lower()
    for char in (" ", "_", "@", "."):
        text = text.replace(char, "-")
    return text


def bucket_name(owner: str, project: str, alias: str) -> str:
    """``<owner>.<project>.<alias>``, refused unless every part is a valid
    bucket segment. The ``user_buckets`` row — not the name — proves
    ownership, so an owner mapped to a segment (``a.b@x`` → ``a-b-x``) is
    fine; a second identity mapping to the same name is refused at create."""
    parts = [_segment(owner), _segment(project), _segment(alias)]
    for label, part in zip(("owner", "project", "alias"), parts, strict=True):
        if not _SEGMENT_RE.fullmatch(part):
            raise UserBucketError(
                f"{label} {part!r} cannot be part of a bucket name "
                "(lowercase letters, digits and inner hyphens only)"
            )
    name = ".".join(parts)
    if len(name) > _MAX_BUCKET_LEN:
        raise UserBucketError(
            f"bucket name {name!r} is longer than {_MAX_BUCKET_LEN} characters"
        )
    return name


def input_bucket_of(bucket: str) -> str:
    """The input bucket a name refers to (an ``-output`` pair → its input)."""
    return bucket.removesuffix(_OUTPUT_SUFFIX)


# -- store -------------------------------------------------------------------


def _default_pool() -> Any:
    from umrs.shared.pg import get_default_sync_pool, pg_configured_from_env

    return get_default_sync_pool() if pg_configured_from_env() else None


def _row_entry(row: Any) -> UserBucket:
    """One SELECTed row → UserBucket; a pre-0116 row (no access column)
    reads the ADR-080 list as the honest ()."""
    access = row[4] if len(row) > 4 else ()
    if isinstance(access, str):
        access = json.loads(access)
    shared = tuple(str(entry) for entry in access) if isinstance(access, list) else ()
    return UserBucket(row[0], row[1], row[2], row[3], shared)


def _borrowed(pool: Any, work: Callable[[Any], Any], *, absent: Any) -> Any:
    """Run *work* on a borrowed connection; *absent* without a registry (no
    Postgres, or migration 0115/0116 not applied yet). The connection is
    always returned, never idle in transaction."""
    if pool is None:
        return absent
    conn = pool.getconn()
    try:
        return work(conn)
    except Exception as exc:
        if getattr(exc, "pgcode", None) in ("42P01", "42703"):  # no table/column yet
            return absent
        raise
    finally:
        try:
            conn.rollback()
        except Exception:
            logger.debug("rollback after user-bucket access failed", exc_info=True)
        pool.putconn(conn)


_PROJECT_PREFIX = "project:"


def _project_ids(access: Any) -> list[str]:
    """The project ids named by ``project:<id>`` entries of a stored list;
    a commons project (``project:default``) is no audience and is dropped."""
    if isinstance(access, str):
        access = json.loads(access)
    if not isinstance(access, list):
        return []
    found = (str(e)[len(_PROJECT_PREFIX) :] for e in access if str(e).startswith(_PROJECT_PREFIX))
    return [pid for pid in found if pid and pid not in COMMONS_PROJECTS]


def _member_projects(conn: Any, user_id: str) -> set[str]:
    """ADR-097 D-1 live memberships of *user_id* (the record's projects minus
    retired rows, plus active owned projects) — the set the gateway admits an
    ``X-Project-ID`` from. Unknown or disabled accounts are members of
    nothing. Raises when the record cannot be read (callers fail closed)."""
    from umrs.admin.account_cascade import live_project_ids, read_record

    record = read_record(user_id)
    if record is None or getattr(record, "disabled", False):
        return set()
    return live_project_ids(conn, record, user_id)


def is_live_member(user_id: str, project_id: str, *, pool: Any = None) -> bool:
    """Is *user_id* a live member (or owner) of *project_id* (ADR-097 D-1)?
    A commons project has no members. Raises when that cannot be read.
    *pool*: the caller's own, else the process default."""
    if not user_id or not project_id or project_id in COMMONS_PROJECTS:
        return False

    def work(conn: Any) -> bool:
        return project_id in _member_projects(conn, user_id)

    return bool(_borrowed(pool or _default_pool(), work, absent=False))


def _project_entries_for(conn: Any, user_id: str) -> list[str]:
    """``project:<id>`` strings for the caller's live memberships (never a
    commons project); [] when they cannot be read (a listing then shows no
    project-shared rows)."""
    try:
        members = _member_projects(conn, user_id) - COMMONS_PROJECTS
        return sorted(_PROJECT_PREFIX + pid for pid in members)
    except Exception:  # unreadable membership admits nothing
        logger.warning("project memberships unreadable for %s", user_id, exc_info=True)
        conn.rollback()
        return []


def _project_share_admits(conn: Any, name: str, user_id: str) -> bool:
    """Does a ``project:<id>`` entry of *name*'s row admit *user_id*? The
    membership read happens only when the row names a project at all."""
    cur = conn.cursor()
    cur.execute("SELECT access FROM user_buckets WHERE bucket = %s", (name,))
    row = cur.fetchone()
    shared = _project_ids(row[0]) if row else []
    if not shared:
        return False
    return bool(set(shared) & _member_projects(conn, user_id))


class UserBucketStore:
    """``user_buckets`` rows plus a short owner cache for the hot paths."""

    def __init__(self, pool_factory: Callable[[], Any] = _default_pool) -> None:
        self._pool_factory = pool_factory
        self._owners: dict[str, tuple[float, str | None]] = {}
        self._lock = threading.Lock()

    def _pool(self) -> Any:
        return self._pool_factory()

    def add(self, entry: UserBucket) -> bool:
        """Record *entry*; False when the bucket already has a row."""

        def work(conn: Any) -> bool:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO user_buckets (bucket, owner_id, project, alias) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (bucket) DO NOTHING",
                (entry.bucket, entry.owner_id, entry.project, entry.alias),
            )
            conn.commit()
            return cur.rowcount == 1

        pool = self._pool()
        if pool is None:
            raise UserBucketError("personal buckets need the UMRS Postgres store")
        added = bool(_borrowed(pool, work, absent=False))
        with self._lock:
            self._owners.pop(entry.bucket, None)
        return added

    def get(self, bucket: str) -> UserBucket | None:
        def work(conn: Any) -> UserBucket | None:
            cur = conn.cursor()
            cur.execute(
                "SELECT bucket, owner_id, project, alias, access FROM user_buckets WHERE bucket = %s",
                (bucket,),
            )
            row = cur.fetchone()
            return _row_entry(row) if row else None

        return _borrowed(self._pool(), work, absent=None)

    def list_for(self, owner: str) -> list[UserBucket]:
        def work(conn: Any) -> list[UserBucket]:
            cur = conn.cursor()
            cur.execute(
                "SELECT bucket, owner_id, project, alias, access FROM user_buckets "
                "WHERE owner_id = %s ORDER BY bucket",
                (owner,),
            )
            return [_row_entry(row) for row in cur.fetchall()]

        return _borrowed(self._pool(), work, absent=[])

    def set_access(self, bucket: str, access: list[str]) -> bool:
        """Replace the bucket's ADR-080 object-access list (validated
        upstream). False when the row does not exist."""

        def work(conn: Any) -> bool:
            cur = conn.cursor()
            cur.execute(
                "UPDATE user_buckets SET access = %s::jsonb WHERE bucket = %s",
                (json.dumps(list(access)), input_bucket_of(bucket)),
            )
            conn.commit()
            return cur.rowcount == 1

        pool = self._pool()
        if pool is None:
            raise UserBucketError("bucket access needs the UMRS Postgres store")
        updated = bool(_borrowed(pool, work, absent=False))
        with self._lock:
            self._owners.pop(input_bucket_of(bucket), None)
        return updated

    def set_pipeline(self, bucket: str, settings: dict[str, str]) -> bool:
        """Save the object pipeline settings of *bucket* (checked upstream);
        False when the same ones were saved already."""

        def work(conn: Any) -> bool | None:
            cur = conn.cursor()
            cur.execute(
                "SELECT pipeline FROM user_buckets WHERE bucket = %s FOR UPDATE",
                (bucket,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            cur.execute(
                "UPDATE user_buckets SET pipeline = %s::jsonb WHERE bucket = %s",
                (json.dumps(settings), bucket),
            )
            conn.commit()
            return row[0] != settings

        changed = _borrowed(self._pool(), work, absent=None)
        if changed is None:
            raise UserBucketError(
                "the pipeline settings were not saved: no bucket record, no"
                " Postgres store, or migration 0156 is missing"
            )
        return changed

    def pipeline_of(self, bucket: str) -> tuple[str, dict[str, str]] | None:
        """``(owner, settings)`` of a bucket with settings, else None."""

        def work(conn: Any) -> tuple[str, dict[str, str]] | None:
            cur = conn.cursor()
            cur.execute(
                "SELECT owner_id, pipeline FROM user_buckets "
                "WHERE bucket = %s AND pipeline IS NOT NULL",
                (bucket,),
            )
            row = cur.fetchone()
            return (row[0], row[1]) if row else None

        return _borrowed(self._pool(), work, absent=None)

    def clear_pipelines(
        self, buckets: list[str] | None = None, *, owner: str | None = None
    ) -> None:
        """Forget the settings of *buckets*, and of every bucket of *owner*."""

        def work(conn: Any) -> None:
            conn.cursor().execute(
                "UPDATE user_buckets SET pipeline = NULL "
                "WHERE (bucket = ANY(%s) OR owner_id = %s) AND pipeline IS NOT NULL",
                (list(buckets or []), owner),
            )
            conn.commit()

        _borrowed(self._pool(), work, absent=None)

    def list_pipelines(self) -> list[tuple[str, str, dict[str, str]]]:
        """``(bucket, owner, settings)`` of every bucket with settings."""

        def work(conn: Any) -> list[tuple[str, str, dict[str, str]]]:
            cur = conn.cursor()
            cur.execute(
                "SELECT bucket, owner_id, pipeline FROM user_buckets "
                "WHERE pipeline IS NOT NULL ORDER BY bucket"
            )
            return [(row[0], row[1], row[2]) for row in cur.fetchall()]

        return _borrowed(self._pool(), work, absent=[])

    def can_access(self, bucket: str, user_id: str) -> bool:
        """May *user_id* read/write OBJECTS in *bucket* (ADR-080)?

        Owner, or the row's access list: ``system`` admits everyone,
        ``user:<id>`` the named user, ``circle:<proj>/<id>`` any ACTIVE
        member (multi-membership allowed), ``project:<id>`` any live member
        of the project (ADR-097 D-1; until 2026-11-08 these entries were
        accepted and stored but admitted no one). Fail-closed on any lookup
        error. An ``-output`` name follows its input bucket's row.
        """
        if not user_id:
            return False
        name = input_bucket_of(bucket)

        def work(conn: Any) -> bool:
            cur = conn.cursor()
            cur.execute(
                "SELECT 1 FROM user_buckets b WHERE b.bucket = %s AND ("
                "  b.owner_id = %s"
                "  OR b.access @> '[\"system\"]'::jsonb"
                "  OR b.access @> jsonb_build_array(%s)"
                "  OR EXISTS ("
                "    SELECT 1 FROM circle_members cm"
                "    JOIN circles g ON g.project_id = cm.project_id"
                "      AND g.circle_id = cm.circle_id"
                "    WHERE cm.user_id = %s AND g.status = 'active'"
                "      AND b.access @> jsonb_build_array("
                "        'circle:' || cm.project_id || '/' || cm.circle_id)"
                "  )) LIMIT 1",
                (name, user_id, f"user:{user_id}", user_id),
            )
            if cur.fetchone() is not None:
                return True
            return _project_share_admits(conn, name, user_id)

        return bool(_borrowed(self._pool(), work, absent=False))

    def list_shared_with(self, user_id: str) -> list[UserBucket]:
        """Buckets the caller does not own but may access (ADR-080)."""
        if not user_id:
            return []

        def work(conn: Any) -> list[UserBucket]:
            projects = _project_entries_for(conn, user_id)
            cur = conn.cursor()
            cur.execute(
                "SELECT bucket, owner_id, project, alias, access FROM user_buckets b "
                "WHERE b.owner_id != %s AND ("
                "  b.access @> '[\"system\"]'::jsonb"
                "  OR b.access @> jsonb_build_array(%s)"
                "  OR EXISTS ("
                "    SELECT 1 FROM circle_members cm"
                "    JOIN circles g ON g.project_id = cm.project_id"
                "      AND g.circle_id = cm.circle_id"
                "    WHERE cm.user_id = %s AND g.status = 'active'"
                "      AND b.access @> jsonb_build_array("
                "        'circle:' || cm.project_id || '/' || cm.circle_id)"
                "  )"
                "  OR EXISTS ("
                "    SELECT 1 FROM jsonb_array_elements_text(b.access) e"
                "    WHERE e = ANY(%s)"
                "  )) ORDER BY bucket",
                (user_id, f"user:{user_id}", user_id, projects),
            )
            return [_row_entry(row) for row in cur.fetchall()]

        return _borrowed(self._pool(), work, absent=[])

    def owner_of(self, bucket: str) -> str | None:
        """Owner of *bucket* (or of the input bucket of an ``-output`` name);
        None when no personal-bucket row exists. Cached for a few seconds."""
        name = input_bucket_of(bucket)
        now = time.monotonic()
        with self._lock:
            hit = self._owners.get(name)
            if hit is not None and now - hit[0] < _TTL_SEC:
                return hit[1]
        entry = self.get(name)
        owner = entry.owner_id if entry is not None else None
        with self._lock:
            self._owners[name] = (now, owner)
        return owner


_store: UserBucketStore | None = None
_store_lock = threading.Lock()


def get_user_bucket_store() -> UserBucketStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = UserBucketStore()
        return _store


def set_user_bucket_store(store: UserBucketStore | None) -> None:
    """Tests / boot code replace the process store."""
    global _store
    with _store_lock:
        _store = store


def owner_of(bucket: str) -> str | None:
    """Process-wide :meth:`UserBucketStore.owner_of`; None on any failure
    (a lookup error never grants ownership)."""
    try:
        return get_user_bucket_store().owner_of(bucket)
    except Exception:
        logger.warning(
            "personal-bucket owner lookup failed for %s", bucket, exc_info=True
        )
        return None
