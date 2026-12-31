"""Offline-first CRUD over ``user_files/<username>.json`` records.

This is the single read/write layer used by ``umrs-server admin`` subcommands.
It does NOT go over ZMQ; it manipulates the JSON files directly so the CLI
can be used for bootstrap, recovery, and maintenance with the daemon stopped.

Admin-only metadata (``role``, ``slurm_account``, ``slurm_accounts``,
``projects``, ``disabled``,
``email``, ``quota``) is stored as extra top-level keys on the same user JSON
file. The existing client schema does not enforce ``additionalProperties:
False`` at the top level, so the daemon continues to load these files
unchanged.
"""

from __future__ import annotations

import builtins
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from umrs.shared.config import resolve_server_user_files_dir

from .user_authority import (
    UserStoreUnavailable,
    default_pool,
    pg_is_authority,
    run_pg,
)

logger = logging.getLogger(__name__)


def _audited_fields(record: Any) -> dict[str, Any]:
    """The fields whose change is an ``admin.*`` security row (ADR-088 W0)."""
    return {
        "role": record.role,
        "disabled": bool(record.disabled),
        "quota": dict(record.quota or {}),
    }


def _audit_account_changes(username: str, before: dict[str, Any], record: Any) -> None:
    """``admin.role_changed`` / ``admin.account_state_changed`` /
    ``admin.quota_changed`` for what this update changed (never raises;
    names and codes only: quota values and other fields stay out)."""
    from umrs.audit.security_events import emit_security

    after = _audited_fields(record)
    if before["role"] != after["role"]:
        emit_security(
            "admin.role_changed",
            actor="operator",
            username=username,
            old_role=before["role"],
            new_role=after["role"],
        )
    if before["disabled"] != after["disabled"]:
        emit_security(
            "admin.account_state_changed",
            actor="operator",
            username=username,
            disabled=after["disabled"],
        )
    changed = _changed_keys(before["quota"], after["quota"])
    if changed:
        emit_security(
            "admin.quota_changed",
            actor="operator",
            subject_kind="user",
            subject=username,
            fields=changed,
            by_admin=True,
        )


def _changed_keys(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    keys = set(old).union(new)
    return sorted(k for k in keys if old.get(k) != new.get(k))


_VALID_USERNAME_RE = re.compile(r"^[a-z][a-z0-9._-]{1,62}$")

VALID_ROLES = ("user", "admin", "service")


class UserStoreError(Exception):
    """Raised for user store failures the operator should see."""


@dataclass
class UserRecord:
    """In-memory view of a single ``user_files/<name>.json`` record."""

    username: str
    fullname: str = ""
    email: str = ""
    role: str = "user"
    slurm_account: str | None = None
    # Per-site Slurm account overrides keyed by site name (e.g.
    # ``{"rccs-front": "group-a", "ai4s": "group-b"}``).
    # When present, takes precedence over the flat ``slurm_account``.
    slurm_accounts: dict[str, str] = field(default_factory=dict)
    projects: list[str] = field(default_factory=list)
    disabled: bool = False
    quota: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    last_updated: str = ""
    # OIDC external identity subject (e.g. RIKEN ID "241723").  When set,
    # ``UserStore.resolve_user()`` can map an incoming OIDC ``sub`` claim
    # back to this UMRS username even though the subject value itself does
    # not satisfy the local username regex.
    oidc_subject: str = ""
    # Preserve any other top-level keys the daemon cares about
    # (s3_configuration_file, experiences, ...) verbatim.
    # D-03: long-lived per-user CURVE public key (Z85) — the account record
    # is the key authority; revocation timestamp empties/declares it dead.
    curve_public_key: str = ""
    curve_key_revoked_at: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "username": self.username,
            "fullname": self.fullname,
            "email": self.email,
            "role": self.role,
            "projects": list(self.projects),
            "disabled": bool(self.disabled),
            "quota": dict(self.quota),
            "created_at": self.created_at,
            "last_updated": self.last_updated,
        }
        if self.oidc_subject:
            out["oidc_subject"] = self.oidc_subject
        if self.slurm_account:
            out["slurm_account"] = self.slurm_account
        if self.slurm_accounts:
            out["slurm_accounts"] = dict(self.slurm_accounts)
        if self.curve_public_key:
            out["curve_public_key"] = self.curve_public_key
        if self.curve_key_revoked_at:
            out["curve_key_revoked_at"] = self.curve_key_revoked_at
        # Extras (s3_configuration_file, experiences, ...) are restored last so
        # they never clobber the admin-managed fields above.
        for k, v in self.extras.items():
            out.setdefault(k, v)
        return out

    def resolve_slurm_account(self, site_name: str | None = None) -> str | None:
        """Return the Slurm account for *site_name*, falling back to the flat field."""
        if site_name and self.slurm_accounts:
            acct = self.slurm_accounts.get(site_name)
            if acct:
                return acct
        return self.slurm_account

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> UserRecord:
        known = {
            "username",
            "fullname",
            "email",
            "role",
            "slurm_account",
            "slurm_accounts",
            "projects",
            "disabled",
            "quota",
            "created_at",
            "last_updated",
            "oidc_subject",
            "curve_public_key",
            "curve_key_revoked_at",
        }
        extras = {k: v for k, v in data.items() if k not in known}
        slurm_accounts = _parse_slurm_accounts(data.get("slurm_accounts"))
        return cls(
            username=str(data.get("username", "")),
            fullname=str(data.get("fullname", "")),
            email=str(data.get("email", "")),
            role=str(data.get("role", "user")),
            slurm_account=data.get("slurm_account") or None,
            slurm_accounts=slurm_accounts,
            projects=list(data.get("projects", []) or []),
            disabled=bool(data.get("disabled", False)),
            quota=dict(data.get("quota", {}) or {}),
            created_at=str(data.get("created_at", "")),
            last_updated=str(data.get("last_updated", "")),
            oidc_subject=str(data.get("oidc_subject", "")),
            curve_public_key=str(data.get("curve_public_key", "") or ""),
            curve_key_revoked_at=str(data.get("curve_key_revoked_at", "") or ""),
            extras=extras,
        )


def _parse_slurm_accounts(raw: Any) -> dict[str, str]:
    """Per-site account map; non-dict or empty entries read as absent."""
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if v}


def _is_user_file(entry: Path) -> bool:
    if not entry.is_file() or entry.suffix != ".json":
        return False
    if entry.name.startswith("_") or entry.name.startswith("."):
        return False
    # auto-generated client config templates (*.client.json) are no records
    return not entry.name.endswith(".client.json")


def validate_username(username: str) -> None:
    """Reject names that would be unsafe as filenames or Slurm/SQL identifiers."""
    if not username or not _VALID_USERNAME_RE.match(username):
        raise UserStoreError(
            f"Invalid username {username!r}: must match {_VALID_USERNAME_RE.pattern}"
        )


# One users row per (venue, username) (0110/0113): the boot sync, the
# dual-write and the admin CLI's mirror all upsert with this statement.
_UPSERT_SQL = """INSERT INTO users (venue, username, fullname, email, role, disabled,
       slurm_account, slurm_accounts, projects, quota, oidc_subject,
       curve_public_key, curve_key_revoked_at, extras,
       created_at, last_updated)
   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
   ON CONFLICT (venue, username) DO UPDATE SET
       fullname = EXCLUDED.fullname,
       email = EXCLUDED.email,
       role = EXCLUDED.role,
       disabled = EXCLUDED.disabled,
       slurm_account = EXCLUDED.slurm_account,
       slurm_accounts = EXCLUDED.slurm_accounts,
       projects = EXCLUDED.projects,
       quota = EXCLUDED.quota,
       oidc_subject = EXCLUDED.oidc_subject,
       curve_public_key = EXCLUDED.curve_public_key,
       curve_key_revoked_at = EXCLUDED.curve_key_revoked_at,
       extras = EXCLUDED.extras,
       last_updated = EXCLUDED.last_updated"""


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class UserStore:
    """File-backed CRUD over ``<user_files>/<username>.json``."""

    def __init__(
        self, user_files_dir: str | Path | None = None, *, venue: str | None = None
    ):
        """``venue`` scopes this store's ``users`` rows (H-3a); None: the
        venue the PG lane was wired with, read at each call."""
        self._venue = venue
        if user_files_dir is None:
            self._dir = Path(resolve_server_user_files_dir())
        else:
            self._dir = Path(user_files_dir).expanduser().resolve()

    @property
    def dir(self) -> Path:
        return self._dir

    # ----- low-level ------------------------------------------------------

    def _path(self, username: str) -> Path:
        validate_username(username)
        return self._dir / f"{username}.json"

    def _ensure_dir(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)

    def _read(self, path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def _write(self, path: Path, data: dict[str, Any]) -> None:
        if pg_is_authority():
            self._authority_write(path, data)
            return
        self._write_file(path, data)
        self._pg_upsert(data)

    def _write_file(self, path: Path, data: dict[str, Any]) -> None:
        """Replace the file in one step, mode 0600 from its first byte. Any
        failure, a refused mode included, raises ``OSError`` and leaves the
        old file as it was."""
        self._ensure_dir()
        fd, tmp = tempfile.mkstemp(
            dir=self._dir, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                os.fchmod(fh.fileno(), 0o600)
                json.dump(data, fh, indent=2, sort_keys=False)
                fh.write("\n")
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # ----- pg authority (UMRS_USER_STORE_AUTHORITY=pg, hub step U-2) -------

    def authority_venue(self) -> str:
        """The venue whose ``users`` rows this store reads and writes."""
        if self._venue is not None:
            return self._venue
        return pg_venue() if pg_lane_active() else site_venue()

    def _authority_get(self, username: str) -> UserRecord | None:
        """The live row: a closed record (a deleted account) is no user."""
        validate_username(username)
        row = pg_read_record(authority_pool(), self.authority_venue(), username)
        return None if row is None or is_closed(row) else row

    def closed(self, username: str) -> UserRecord | None:
        """The closed record of an account deleted under the pg authority."""
        if not (pg_is_authority() and _VALID_USERNAME_RE.match(username)):
            return None
        row = pg_read_record(authority_pool(), self.authority_venue(), username)
        return row if row is not None and is_closed(row) else None

    def _authority_write(self, path: Path, data: dict[str, Any]) -> None:
        """The row first; the file is its export. A database failure writes
        nothing; a file failure names the command that writes it again."""
        record = UserRecord.from_json(data)
        venue = self.authority_venue()
        run_pg(
            authority_pool(),
            lambda cur: cur.execute(_UPSERT_SQL, _pg_row(record, venue)),
        )
        try:
            self._write_file(path, data)
        except OSError as exc:
            raise UserStoreError(
                f"the database record of {record.username!r} is written, its "
                f"export file is not ({exc}); write it with "
                "`umrs-server admin user export --to-json`"
            ) from exc

    def _authority_delete(self, username: str, path: Path) -> None:
        """Close the row, then remove the file. The row stays as a closed
        record (disabled, nothing personal kept), so no file left behind or
        brought back can ever open the account again: the ``json`` start
        does not copy a file over a disabled row."""
        row = self._authority_get(username)
        if row is None and not path.is_file():
            raise UserStoreError(f"User {username!r} not found in the database")
        venue = self.authority_venue()
        closed = closed_record(username, row)
        run_pg(
            authority_pool(),
            lambda cur: cur.execute(_UPSERT_SQL, _pg_row(closed, venue)),
        )
        path.unlink(missing_ok=True)

    def _json_disable_evidence(self, identity: str) -> tuple[UserRecord | None, bool]:
        """pg authority's ``json_lookup``: the files decide nothing, so an
        enabled file is no account (a user only on file does not exist). A
        DISABLED file is still returned: a disable holds in either lane.
        ``scanned`` is always False, so the caller asks the authority."""
        try:
            own = UserRecord.from_json(self._read(self._path(identity)))
            if own.disabled:
                return own, False
        except (OSError, ValueError, TypeError, AttributeError, UserStoreError):
            pass
        try:
            mapped = [
                r
                for r in self.json_records()
                if r.disabled and r.oidc_subject and r.oidc_subject == identity
            ]
        except (OSError, ValueError, TypeError, AttributeError):
            return None, False
        return (mapped[0] if mapped else None), False

    def _pg_get(self, username: str) -> UserRecord | None:
        if self._venue is None:
            return pg_get(username)
        return pg_get(username, venue=self._venue)

    def _pg_upsert(self, data: dict[str, Any]) -> None:
        """D--06 dual-write: JSON stays the recovery lane; PG mirrors."""
        if _PG_POOL is None:
            return
        try:
            record = UserRecord.from_json(data)
            conn = _PG_POOL.getconn()
            try:
                cur = conn.cursor()
                cur.execute(
                    _UPSERT_SQL,
                    _pg_row(record, pg_venue() if self._venue is None else self._venue),
                )
                conn.commit()
            finally:
                _PG_POOL.putconn(conn)
        except Exception as exc:  # noqa: BLE001 — the JSON write already landed
            logger.warning(
                "user PG dual-write skipped for %s: %s", data.get("username"), exc
            )

    # ----- public API -----------------------------------------------------

    def exists(self, username: str) -> bool:
        if pg_is_authority():
            return self._authority_get(username) is not None
        return self._path(username).is_file()

    def get(self, username: str) -> UserRecord:
        # D-06: PG-first when the lane is wired; JSON stays the fallback
        # (identical behavior unwired — every pre-0110 test rides that).
        if pg_is_authority():
            return self._authority_require(username)
        if pg_lane_active():
            record = self._pg_get(username)
            if record is not None:
                return record
            # fall through to JSON: a row not yet synced (e.g. created by
            # the offline CLI while the server is down) must still resolve.
        path = self._path(username)
        if not path.is_file():
            raise UserStoreError(f"User {username!r} not found at {path}")
        return UserRecord.from_json(self._read(path))

    def _authority_require(self, username: str) -> UserRecord:
        """pg authority's ``get``: the row or "not found", never the file."""
        record = self._authority_get(username)
        if record is None:
            raise UserStoreError(
                f"User {username!r} not found in the database "
                f"(venue {self.authority_venue()!r})"
            )
        return record

    def json_disabled(self, username: str) -> bool:
        """The JSON lane's disabled flag alone (False when unreadable): the
        account cascade's sweep honours a disable written to either lane."""
        try:
            return bool(self._read(self._path(username)).get("disabled"))
        except (OSError, ValueError, UserStoreError):
            return False

    def json_lookup(self, identity: str) -> tuple[UserRecord | None, bool]:
        """``resolve_user`` over the JSON lane alone (username, then OIDC
        subject), never raising: ``(record or None, scanned)``. ``scanned``
        is False only when the subject scan could not read the directory,
        so ``(None, True)`` means no file maps ``identity`` and a caller
        need not scan again. The disable check reads it before the Postgres
        row (ADR-097 Amendment D-8, 2026-10-23), so a disable written to
        JSON holds while PG is down.

        Under the pg authority only a disabled file is returned
        (``_json_disable_evidence``)."""
        if pg_is_authority():
            return self._json_disable_evidence(identity)
        try:
            return UserRecord.from_json(self._read(self._path(identity))), True
        except (OSError, ValueError, TypeError, AttributeError, UserStoreError):
            pass
        try:
            return self.lookup_by_oidc_subject(identity), True
        except (OSError, ValueError, TypeError, AttributeError):
            return None, False

    def list(self) -> builtins.list[UserRecord]:
        if pg_is_authority():
            rows = pg_list_records(authority_pool(), self.authority_venue())
            return [row for row in rows if not is_closed(row)]
        return [_held_as_disabled(record) for record in self.json_records()]

    def json_files(self) -> builtins.list[Path]:
        """The user files of this directory, by name (no hidden file, no
        ``_`` file, no ``*.client.json`` template)."""
        if not self._dir.is_dir():
            return []
        return [e for e in sorted(self._dir.iterdir()) if _is_user_file(e)]

    def json_records(
        self, *, unreadable: builtins.list[str] | None = None
    ) -> builtins.list[UserRecord]:
        """Every readable user file, whichever store is the authority (the
        ``json`` authority's ``list``; the drift check and the export).

        When supplied, ``unreadable`` receives only the stems of files that
        could not be read. The default remains the recovery-friendly list of
        readable records.
        """
        records: list[UserRecord] = []
        for entry in self.json_files():
            try:
                records.append(UserRecord.from_json(self._read(entry)))
            except (json.JSONDecodeError, OSError) as exc:
                if unreadable is not None:
                    unreadable.append(entry.stem)
                logger.warning("Skipping unreadable user file %s: %s", entry, exc)
        return records

    def write_export_file(self, record: UserRecord) -> Path:
        """Write ``record`` as its user file alone (atomic; no row is
        touched): the PostgreSQL to JSON export."""
        path = self._path(record.username)
        self._write_file(path, record.to_json())
        return path

    def create(
        self,
        username: str,
        *,
        fullname: str = "",
        email: str = "",
        role: str = "user",
        slurm_account: str | None = None,
        projects: builtins.list[str] | None = None,
        quota: dict[str, Any] | None = None,
        oidc_subject: str = "",
        extras: dict[str, Any] | None = None,
    ) -> UserRecord:
        if role not in VALID_ROLES:
            raise UserStoreError(f"Invalid role {role!r}; must be one of {VALID_ROLES}")
        path = self._path(username)
        self._refuse_existing(username, path)
        # Reject duplicate OIDC subjects across different users.
        if oidc_subject:
            existing = self.lookup_by_oidc_subject(oidc_subject)
            if existing is not None:
                raise UserStoreError(
                    f"OIDC subject {oidc_subject!r} is already mapped to "
                    f"user {existing.username!r}"
                )
        self._refuse_subject_collision(username, oidc_subject)
        now = _now_iso()
        record = UserRecord(
            username=username,
            fullname=fullname,
            email=email,
            role=role,
            slurm_account=slurm_account,
            projects=list(projects or []),
            disabled=False,
            quota=dict(quota or {}),
            created_at=now,
            last_updated=now,
            oidc_subject=oidc_subject,
            extras=dict(extras or {}),
        )
        self._write(path, record.to_json())
        logger.info("Created user %s at %s", username, path)
        return record

    def _refuse_existing(self, username: str, path: Path) -> None:
        if pg_is_authority():
            if self._authority_get(username) is not None:
                raise UserStoreError(
                    f"User {username!r} already exists in the database "
                    f"(venue {self.authority_venue()!r})"
                )
            return
        if path.exists():
            raise UserStoreError(f"User {username!r} already exists at {path}")

    def update(self, username: str, **changes: Any) -> UserRecord:
        """Merge ``changes`` into the record. Unknown fields go to ``extras``."""
        record = self.get(username)
        before = _audited_fields(record)
        for key, value in changes.items():
            if key in {"username"}:
                raise UserStoreError("username is immutable; use rename()")
            if key == "role" and value not in VALID_ROLES:
                raise UserStoreError(
                    f"Invalid role {value!r}; must be one of {VALID_ROLES}"
                )
            if hasattr(record, key) and key != "extras":
                setattr(record, key, value)
            else:
                record.extras[key] = value
        record.last_updated = _now_iso()
        self._write(self._path(username), record.to_json())
        _audit_account_changes(username, before, record)
        return record

    def set_disabled(self, username: str, disabled: bool) -> UserRecord:
        return self.update(username, disabled=bool(disabled))

    def set_role(self, username: str, role: str) -> UserRecord:
        return self.update(username, role=role)

    def set_slurm_account(self, username: str, slurm_account: str | None) -> UserRecord:
        return self.update(username, slurm_account=slurm_account or None)

    def set_oidc_subject(
        self,
        username: str,
        oidc_subject: str,
    ) -> UserRecord:
        """Set or clear the OIDC external identity subject for a user."""
        # Reject duplicate subjects when setting (not when clearing).
        if oidc_subject:
            existing = self.lookup_by_oidc_subject(oidc_subject)
            if existing is not None and existing.username != username:
                raise UserStoreError(
                    f"OIDC subject {oidc_subject!r} is already mapped to "
                    f"user {existing.username!r}"
                )
            self._refuse_subject_naming_other(username, oidc_subject)
        return self.update(username, oidc_subject=oidc_subject)

    def _refuse_subject_collision(self, username: str, oidc_subject: str) -> None:
        """A new account: its subject may not be another account's username,
        nor its username another account's subject. Either way one identity
        would name two accounts: ``resolve_user`` hands the username's
        account the other's tokens, and the other account would own the
        username's projects (ADR-097 Amendment D-8, 2026-10-23, round 3)."""
        if oidc_subject:
            self._refuse_subject_naming_other(username, oidc_subject)
        holder = self.lookup_by_oidc_subject(username)
        if holder is not None and holder.username != username:
            raise UserStoreError(
                f"Username {username!r} is the OIDC subject of user "
                f"{holder.username!r}; clear that mapping first"
            )

    def _refuse_subject_naming_other(self, username: str, oidc_subject: str) -> None:
        """Refuse ``oidc_subject`` when it is another existing account's
        username (its JSON file or its ``users`` row)."""
        if oidc_subject != username and self.names_account(oidc_subject):
            raise UserStoreError(
                f"OIDC subject {oidc_subject!r} is the username of another "
                f"user; a subject may not name a different account"
            )

    def names_account(self, name: str) -> bool:
        """True when ``name`` is a valid username with an account: its JSON
        file, then its ``users`` row. False for a name no account can carry
        (e.g. a numeric IdP subject). A row read error propagates."""
        try:
            validate_username(name)
        except UserStoreError:
            return False
        if self.exists(name):
            return True
        return pg_lane_active() and self._pg_get(name) is not None

    def lookup_by_oidc_subject(self, subject: str) -> UserRecord | None:
        """Return the user whose ``oidc_subject`` matches *subject*, or None."""
        if not subject:
            return None
        for rec in self.list():
            if rec.oidc_subject and rec.oidc_subject == subject:
                return rec
        return None

    def resolve_user(self, identity: str) -> UserRecord:
        """Look up a user by username first, then by OIDC subject.

        This is the primary entry point for resolving an incoming identity
        (JWT ``sub`` or ``X-User-ID`` header) to a local user record.
        It enables OIDC flows where the JWT ``sub`` is a numeric IdP
        identifier (e.g. RIKEN ID ``241723``) that does not pass the
        local username regex but has been registered as the user's
        ``oidc_subject``.
        """
        # Fast path: direct username lookup.
        try:
            return self.get(identity)
        except UserStoreError:
            pass
        # Slow path: scan for OIDC subject match.
        rec = self.lookup_by_oidc_subject(identity)
        if rec is not None:
            return rec
        raise UserStoreError(
            f"No user found for identity {identity!r} "
            "(checked username and oidc_subject)"
        )

    def set_slurm_account_for_site(
        self,
        username: str,
        site_name: str,
        slurm_account: str | None,
    ) -> UserRecord:
        """Set or clear the Slurm account for a specific site."""
        record = self.get(username)
        accounts = dict(record.slurm_accounts)
        if slurm_account:
            accounts[site_name] = slurm_account
        else:
            accounts.pop(site_name, None)
        return self.update(username, slurm_accounts=accounts)

    def add_project(self, username: str, project_id: str) -> UserRecord:
        record = self.get(username)
        if project_id not in record.projects:
            record.projects.append(project_id)
        return self.update(username, projects=record.projects)

    def remove_project(self, username: str, project_id: str) -> UserRecord:
        record = self.get(username)
        projects = [p for p in record.projects if p != project_id]
        return self.update(username, projects=projects)

    def delete(self, username: str) -> Path:
        """Hard delete the JSON file; returns the removed path. Under the pg
        authority the ``users`` row goes first, then its export file."""
        path = self._path(username)
        if pg_is_authority():
            self._authority_delete(username, path)
            logger.info("Deleted user %s (database record and %s)", username, path)
            return path
        if not path.is_file():
            raise UserStoreError(f"User {username!r} not found at {path}")
        path.unlink()
        logger.info("Deleted user %s (%s)", username, path)
        return path


__all__ = [
    "VALID_ROLES",
    "UserRecord",
    "UserStore",
    "UserStoreError",
    "UserStoreUnavailable",
    "validate_username",
]


# ── D-06 first leg: the Postgres-backed lane (migration 0110) ────────────────
#
# The JSON files remain the bootstrap/recovery lane (the offline-first CLI
# contract is unchanged). At boot the sidecar syncs JSON → Postgres; the
# runtime read seam goes PG-first once configured; writes dual-write so the
# JSON files never lag the truth the offline CLI needs. Unconfigured = the
# exact pre-0110 behavior (every existing test rides that path).

_PG_POOL: Any = None
# 0113: the site whose user directory this server owns. umrs-front's four
# servers share one umrs_db; every row read or written is scoped to it.
_PG_VENUE: str = ""
# The accounts a json start did not copy from their file (``_row_refuses``).
_PG_HELD: frozenset = frozenset()


def configure_user_store_pg(
    pool: Any, store: UserStore | None = None, *, venue: str = ""
) -> int:
    """Wire the PG lane + sync JSON → Postgres; returns rows synced.

    ``venue`` is this server's ``site.name`` (0113): rows are keyed by
    (venue, username) so servers sharing one database never read or
    overwrite each other's accounts.

    Fail-open: a sync failure leaves the JSON lane authoritative (the
    pre-0110 behavior) — boot never dies on the accounts lane.

    Under ``UMRS_USER_STORE_AUTHORITY=pg`` the lane is wired and nothing is
    synced: the server's start check (``user_drift``) has compared the two.
    """
    global _PG_POOL, _PG_VENUE, _PG_HELD
    _PG_POOL = pool
    _PG_VENUE = venue
    _PG_HELD = frozenset()
    if pool is None or pg_is_authority():
        # pg authority: the rows are the truth; the files never overwrite them
        return 0
    synced = 0
    try:
        store = store or UserStore()
        conn = pool.getconn()
        try:
            cur = conn.cursor()
            held = []
            for record in store.list():
                if _row_refuses(cur, venue, record):
                    held.append(record.username)
                    continue
                cur.execute(
                    _UPSERT_SQL,
                    _pg_row(record, venue),
                )
                synced += 1
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:  # noqa: BLE001, S110 — preserve the sync failure
                pass
            raise
        finally:
            pool.putconn(conn)
        _PG_HELD = frozenset(held)
        _report_held(venue, held)
        logger.info("user store PG lane synced (%d rows)", synced)
    except Exception as exc:  # noqa: BLE001 — fail-open by contract
        logger.warning("user store PG sync skipped (JSON stays authoritative): %s", exc)
        _PG_POOL = None
    return synced


def _row_refuses(cur: Any, venue: str, record: UserRecord) -> bool:
    """True when the file says enabled and the row says disabled (or is a
    closed record). A start never re-enables or re-creates an account from
    its file: after ``UMRS_USER_STORE_AUTHORITY=pg`` the file may be older
    than a disable or a delete. Such a file is not copied; the account stays
    refused until an administrator enables it or exports the rows."""
    if record.disabled:
        return False
    cur.execute(_SELECT_ONE, (venue, record.username))
    row = cur.fetchone()
    return row is not None and bool(row[4])


def _report_held(venue: str, held: list[str]) -> None:
    if not held:
        return
    logger.error(
        "user accounts DRIFT (venue %r): the file says enabled, the database "
        "says disabled or closed, for: %s. These files are NOT copied and the "
        "accounts stay refused. If the database is right, run "
        "`umrs-server admin user export --to-json`; to open an account, run "
        "`umrs-server admin user enable <name>` (a closed one: `user delete "
        "--purge`, then `user add`).",
        venue,
        ", ".join(sorted(held)),
    )


def held_usernames() -> frozenset:
    """The accounts whose enabled file the last start did not copy over a
    disabled row (``json`` authority); they read as disabled."""
    return _PG_HELD


def _held_as_disabled(record: UserRecord) -> UserRecord:
    if record.username in _PG_HELD:
        record.disabled = True
    return record


#: ``extras`` key of a closed record: the row of an account deleted under
#: the pg authority.
CLOSED_KEY = "closed_at"


def is_closed(record: UserRecord) -> bool:
    return bool(record.disabled and (record.extras or {}).get(CLOSED_KEY))


def closed_record(username: str, row: UserRecord | None) -> UserRecord:
    """What a delete leaves of a row: its name and role, disabled."""
    now = _now_iso()
    return UserRecord(
        username=username,
        role=row.role if row is not None else "user",
        disabled=True,
        created_at=row.created_at if row is not None else now,
        last_updated=now,
        extras={CLOSED_KEY: now},
    )


def mirror_record_to_pg(pool: Any, record: UserRecord, *, venue: str) -> None:
    """Upsert one record into this site's ``users`` row, nothing read back.

    The admin CLI's lane (RS-0 S-2, 2026-10-22): the CLI never wired the PG
    lane, so its writes reached the JSON file only and the server, which
    reads the row first, kept serving the old disabled flag and project list
    until its next boot sync. The CLI keeps its JSON-first reads (a row that
    lags an earlier CLI write must not overwrite the file) and mirrors the
    record it just wrote."""
    conn = pool.getconn()
    try:
        cur = conn.cursor()
        cur.execute(_UPSERT_SQL, _pg_row(record, venue))
        conn.commit()
    finally:
        pool.putconn(conn)


def reset_user_store_pg() -> None:
    """Test/reset seam: unwire the PG lane."""
    global _PG_POOL, _PG_VENUE, _PG_HELD
    _PG_POOL = None
    _PG_VENUE = ""
    _PG_HELD = frozenset()


def pg_venue() -> str:
    """The site scope of the wired PG lane (0113)."""
    return _PG_VENUE


def site_venue() -> str:
    """This deployment's ``site.name`` — the 0113 row scope ("" when the
    site config names no cluster, the JobService convention)."""
    try:
        from umrs.orchestrator.site_config import load_site_config

        return str(getattr(load_site_config(), "name", "") or "").strip()
    except Exception:  # noqa: BLE001 — sites without a config run unscoped
        return ""


def _pg_row(record: UserRecord, venue: str) -> tuple:
    import json as _json

    return (
        venue,
        record.username,
        record.fullname,
        record.email,
        record.role,
        bool(record.disabled),
        record.slurm_account,
        _json.dumps(record.slurm_accounts or {}),
        _json.dumps(list(record.projects or [])),
        _json.dumps(record.quota or {}),
        record.oidc_subject,
        record.curve_public_key,
        record.curve_key_revoked_at,
        _json.dumps(record.extras or {}),
        record.created_at,
        record.last_updated,
    )


def pg_lane_active() -> bool:
    return _PG_POOL is not None


def _jsonb(value: Any, default: Any) -> Any:
    """A JSONB column as psycopg returns it: decoded already, or a JSON string."""
    if isinstance(value, str):
        import json as _json

        return _json.loads(value) if value else default
    return value or default


_USER_COLUMNS = (
    "username, fullname, email, role, disabled, slurm_account,"
    " slurm_accounts, projects, quota, oidc_subject, curve_public_key,"
    " curve_key_revoked_at, extras, created_at, last_updated"
)
_SELECT_ONE = (
    "SELECT " + _USER_COLUMNS + " FROM users WHERE venue = %s AND username = %s"
)
_SELECT_VENUE = (
    "SELECT " + _USER_COLUMNS + " FROM users WHERE venue = %s ORDER BY username"
)


def _record_from_row(row: Any) -> UserRecord:
    return UserRecord(
        username=row[0],
        fullname=row[1],
        email=row[2],
        role=row[3],
        slurm_account=row[5],
        slurm_accounts=_jsonb(row[6], {}),
        projects=list(_jsonb(row[7], [])),
        disabled=bool(row[4]),
        quota=_jsonb(row[8], {}),
        oidc_subject=row[9],
        curve_public_key=row[10],
        curve_key_revoked_at=row[11],
        extras=_jsonb(row[12], {}),
        created_at=row[13],
        last_updated=row[14],
    )


def pg_get(username: str, *, venue: str | None = None) -> UserRecord | None:
    """PG-first read; None when absent/unwired (the caller falls back).

    ``venue`` defaults to the one the lane was wired with."""
    if _PG_POOL is None:
        return None
    conn = _PG_POOL.getconn()
    try:
        cur = conn.cursor()
        cur.execute(
            _SELECT_ONE,
            (_PG_VENUE if venue is None else venue, username),
        )
        row = cur.fetchone()
    finally:
        _PG_POOL.putconn(conn)
    if row is None:
        return None
    return _record_from_row(row)


# ── U-2: the rows as the authority (UMRS_USER_STORE_AUTHORITY=pg) ────────────
#
# These never fall back to the files: every failure is UserStoreUnavailable.


def authority_pool() -> Any:
    """The wired pool, else one over this process's database settings
    (raises ``UserStoreUnavailable`` when there are none)."""
    return _PG_POOL if _PG_POOL is not None else default_pool()


def _fetch_row(cur: Any, venue: str, username: str) -> Any:
    cur.execute(
        _SELECT_ONE,
        (venue, username),
    )
    return cur.fetchone()


def _fetch_rows(cur: Any, venue: str) -> list:
    cur.execute(
        _SELECT_VENUE,
        (venue,),
    )
    return cur.fetchall()


def pg_read_record(pool: Any, venue: str, username: str) -> UserRecord | None:
    """One venue's row, or None; raises ``UserStoreUnavailable``."""
    row = run_pg(pool, lambda cur: _fetch_row(cur, venue, username))
    return None if row is None else _record_from_row(row)


def pg_list_records(pool: Any, venue: str) -> list[UserRecord]:
    """One venue's rows by username; raises ``UserStoreUnavailable``."""
    return [
        _record_from_row(row)
        for row in run_pg(pool, lambda cur: _fetch_rows(cur, venue))
    ]
