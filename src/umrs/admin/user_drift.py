"""Drift between the user files and the ``users`` rows of one venue, the
start check that refuses a drifted ``pg`` authority, and the PostgreSQL to
JSON export that makes the way back to ``json`` safe (hub step U-2).

A report names user ids and field names only: never a value, so no key,
subject or address reaches a log or a terminal through it.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .user_authority import (
    AUTHORITY_ENV,
    UserStoreUnavailable,
    pg_is_authority,
)
from .user_store import (
    UserRecord,
    UserStore,
    UserStoreError,
    authority_pool,
    is_closed,
    pg_list_records,
    validate_username,
)

logger = logging.getLogger(__name__)

#: The fields of a record, as the ``users`` row stores them. ``created_at``
#: is left out: the row keeps its first value for good (the upsert never
#: updates it), so a name deleted and added again would differ for ever.
COMPARED_FIELDS = (
    "fullname",
    "email",
    "role",
    "disabled",
    "slurm_account",
    "slurm_accounts",
    "projects",
    "quota",
    "oidc_subject",
    "curve_public_key",
    "curve_key_revoked_at",
    "extras",
    "last_updated",
)

EXPORT_COMMAND = "umrs-server admin user export --to-json"
DIFF_COMMAND = "umrs-server admin user diff"


@dataclass(frozen=True)
class Drift:
    """What differs for one venue.

    ``closed_in_pg`` is no drift: a disabled row without a file is what
    ``user delete --purge`` leaves under the ``json`` authority, and a
    disabled account is refused under either authority. ``unreadable`` holds
    only username/file stems; its reason category is always ``unreadable``."""

    venue: str
    missing_in_pg: tuple[str, ...] = ()
    missing_in_json: tuple[str, ...] = ()
    differing: tuple[tuple[str, tuple[str, ...]], ...] = ()
    closed_in_pg: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()

    @property
    def drifted(self) -> bool:
        return bool(
            self.missing_in_pg
            or self.missing_in_json
            or self.differing
            or self.unreadable
        )

    def lines(self) -> list[str]:
        """One line per user: its id, field names, or unreadable category."""
        out = [f"{name}: missing in PostgreSQL" for name in self.missing_in_pg]
        out += [f"{name}: missing in JSON" for name in self.missing_in_json]
        out += [f"{name}: differs in {', '.join(f)}" for name, f in self.differing]
        out += [f"{name}: unreadable user file" for name in self.unreadable]
        return out


def differing_fields(on_file: UserRecord, row: UserRecord) -> tuple[str, ...]:
    return tuple(
        name for name in COMPARED_FIELDS if getattr(on_file, name) != getattr(row, name)
    )


def compare(
    json_records: list[UserRecord],
    pg_records: list[UserRecord],
    venue: str,
    *,
    unreadable: tuple[str, ...] = (),
) -> Drift:
    files = {r.username: r for r in json_records}
    rows = {r.username: r for r in pg_records}
    only_rows = sorted(set(rows) - set(files))
    differing = []
    for name in sorted(set(files) & set(rows)):
        fields = differing_fields(files[name], rows[name])
        if fields:
            differing.append((name, fields))
    return Drift(
        venue=venue,
        missing_in_pg=tuple(sorted(set(files) - set(rows))),
        missing_in_json=tuple(
            sorted(
                {n for n in only_rows if not rows[n].disabled} - set(unreadable)
            )
        ),
        differing=tuple(differing),
        closed_in_pg=tuple(n for n in only_rows if rows[n].disabled),
        unreadable=unreadable,
    )


def read_drift(store: UserStore, *, pool: Any = None) -> Drift:
    """Compare the store's files with its venue's rows. Raises
    ``UserStoreUnavailable`` when the rows cannot be read."""
    venue = store.authority_venue()
    rows = pg_list_records(authority_pool() if pool is None else pool, venue)
    unreadable: list[str] = []
    records = store.json_records(unreadable=unreadable)
    return compare(records, rows, venue, unreadable=tuple(unreadable))


# ── PostgreSQL → JSON export ─────────────────────────────────────────────────


@dataclass(frozen=True)
class ExportResult:
    venue: str
    written: tuple[str, ...]
    unchanged: tuple[str, ...]
    set_aside: tuple[str, ...]


def _file_matches(path: Path, data: dict[str, Any]) -> bool:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh) == data
    except (OSError, ValueError):
        return False


def _set_aside(path: Path, stamp: str) -> None:
    """Rename a file no row stands for to a hidden name no reader lists:
    under ``json`` it would bring a deleted account back."""
    os.replace(path, path.with_name(f".{path.name}.set-aside-{stamp}"))


def _refuse_empty_venue(venue: str, rows: list, files: dict) -> None:
    """A wrong or missing site name reads as "no rows": never set every
    file aside on that evidence."""
    if files and not rows:
        raise UserStoreError(
            f"venue {venue!r} has no users rows, and {len(files)} user file(s) "
            "exist: nothing is exported. Check the site name (--deploy-dir, "
            "or --venue)"
        )


def _write_rows(store: UserStore, rows: list[UserRecord]) -> tuple[list, list]:
    """Each row as its file, unless the file says the same already."""
    written, unchanged = [], []
    for row in rows:
        if _file_matches(store.dir / f"{row.username}.json", row.to_json()):
            unchanged.append(row.username)
            continue
        store.write_export_file(row)
        written.append(row.username)
    return written, unchanged


def _snapshot_export(paths: set[Path]) -> dict[Path, tuple[bytes, int] | None]:
    """Keep the bytes and mode of every path the export can change."""
    snapshot = {}
    for path in paths:
        try:
            snapshot[path] = (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
        except FileNotFoundError:
            snapshot[path] = None
    return snapshot


def _remove_export_path(path: Path, errors: list[OSError]) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        errors.append(exc)


def _restore_export_path(
    path: Path, original: tuple[bytes, int] | None, errors: list[OSError]
) -> None:
    try:
        if original is None:
            _remove_export_path(path, errors)
            return
        data, mode = original
        if path.exists():
            os.chmod(path, 0o600)
        path.write_bytes(data)
        os.chmod(path, mode)
    except OSError as exc:
        errors.append(exc)


def _restore_export(
    snapshot: dict[Path, tuple[bytes, int] | None], before: set[Path], directory: Path
) -> None:
    """Undo writes and renames, including files made by a failed export."""
    errors: list[OSError] = []
    for path, original in snapshot.items():
        _restore_export_path(path, original, errors)
    if directory.is_dir():
        for path in directory.iterdir():
            if path not in before and path not in snapshot:
                _remove_export_path(path, errors)
    if errors:
        raise errors[0]


def _apply_export(
    store: UserStore,
    rows: list[UserRecord],
    files: dict[str, Path],
    extra: list[str],
    stamp: str,
) -> tuple[list, list]:
    """Apply one export as a filesystem transaction, restoring it on failure."""
    affected = {store.dir / f"{row.username}.json" for row in rows}
    for name in extra:
        path = files[name]
        affected.add(path)
        affected.add(path.with_name(f".{path.name}.set-aside-{stamp}"))
    snapshot = _snapshot_export(affected)
    before = set(store.dir.iterdir()) if store.dir.is_dir() else set()
    try:
        written, unchanged = _write_rows(store, rows)
        for name in extra:
            _set_aside(files[name], stamp)
    except BaseException as export_error:
        try:
            _restore_export(snapshot, before, store.dir)
        except BaseException as rollback_error:
            raise export_error from rollback_error
        raise
    return written, unchanged


def export_to_json(store: UserStore, *, pool: Any = None) -> ExportResult:
    """Write every row of the store's venue as the user file the ``json``
    authority reads (each file replaced atomically), and set aside each file
    without a row. After it, the files and the rows do not differ. Refuses
    (``UserStoreError``) a venue without any row while files exist."""
    venue = store.authority_venue()
    every = pg_list_records(authority_pool() if pool is None else pool, venue)
    rows = [row for row in every if not is_closed(row)]  # a deleted account: no file
    for row in rows:
        validate_username(row.username)  # all names, before the first write
    files = {path.stem: path for path in store.json_files()}
    _refuse_empty_venue(venue, every, files)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    extra = sorted(set(files) - {r.username for r in rows})
    written, unchanged = _apply_export(store, rows, files, extra, stamp)
    return ExportResult(venue, tuple(written), tuple(unchanged), tuple(extra))


# ── server start ─────────────────────────────────────────────────────────────


def _refusal(drift: Drift) -> str:
    listed = "\n".join(f"  {line}" for line in drift.lines())
    return (
        f"{AUTHORITY_ENV}=pg: the user files and the users rows of venue "
        f"{drift.venue!r} differ, so the server does not start.\n{listed}\n"
        f"If the rows are right, run `{EXPORT_COMMAND}`. If the files are right, "
        f"start once with {AUTHORITY_ENV}=json (that start copies the files to "
        f"the rows), then compare with `{DIFF_COMMAND}`."
    )


def enforce_user_store_authority_at_startup() -> None:
    """Server start. ``json`` (the default): nothing. ``pg``:
    :class:`SystemExit` when the setting is no known value, when the rows
    cannot be read, or when the files and the rows differ."""
    try:
        if not pg_is_authority():
            return
        drift = read_drift(UserStore())
    except UserStoreUnavailable as exc:
        raise SystemExit(
            f"{AUTHORITY_ENV}: {exc}. The server does not start without its "
            "account authority; it never falls back to the user files."
        ) from exc
    if drift.drifted:
        raise SystemExit(_refusal(drift))
    logger.info(
        "user accounts: PostgreSQL is the authority for venue %r (%d closed record(s))",
        drift.venue,
        len(drift.closed_in_pg),
    )


__all__ = [
    "COMPARED_FIELDS",
    "Drift",
    "ExportResult",
    "compare",
    "enforce_user_store_authority_at_startup",
    "export_to_json",
    "read_drift",
]
