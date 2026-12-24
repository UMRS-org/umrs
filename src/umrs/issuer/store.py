"""The issuer's database (migrations 0162, 0163, 0166) and its read of the user records.

Every value that could be used is stored as a hash. Each call is one
transaction. What must happen once is one statement whose row count decides,
so two requests cannot both win.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from umrs.shared.pg_calls import PgCalls

from .config import ConfigError
from .console import ConsoleCode

#: A grant that ended is kept this long, so that it is refused by its own word.
KEEP_ENDED_SEC = 30 * 86400


@dataclass(frozen=True)
class Account:
    """One person's record at one site (``users``, keyed by venue and name)."""

    site: str
    username: str
    email: str
    role: str
    disabled: bool
    projects: tuple[str, ...]
    subject: str


@dataclass(frozen=True)
class Grant:
    username: str
    #: The provider's subject; "" when the login was not proven there.
    subject: str
    method: str
    second_factor: bool
    proven_at: float
    expires_at: float
    revoked: bool = False
    created_at: float = 0.0


@dataclass(frozen=True)
class SecurityKey:
    """An enrolled key. ``subject`` as in :class:`Grant`."""

    fingerprint: str
    username: str
    subject: str
    #: The key's own counter at its last use.
    counter: int
    #: ``person`` or ``operator``.
    added_by: str
    added_at: float = 0.0
    last_used_at: float | None = None
    revoked: bool = False


_ACCOUNT = "venue, username, email, role, disabled, projects, oidc_subject"
_ACCOUNTS_OF = f"SELECT {_ACCOUNT} FROM users WHERE venue = ANY(%s) AND username = %s"
# Every record of every account the identity could name. Whether it names
# exactly one is the caller's decision.
_ACCOUNTS_NAMED = f"""
SELECT {_ACCOUNT} FROM users
 WHERE venue = ANY(%s) AND username IN (
       SELECT username FROM users
        WHERE venue = ANY(%s) AND (username = %s OR oidc_subject = %s))
"""
_ADD_GRANT = """
INSERT INTO login_grants
       (grant_hash, username, subject, method, second_factor,
        proven_at, created_at, expires_at)
VALUES (%s, %s, %s, %s, %s, to_timestamp(%s), to_timestamp(%s), to_timestamp(%s))
"""
_USE_TOKEN = """
INSERT INTO login_used_tokens (token_hash, used_at) VALUES (%s, to_timestamp(%s))
ON CONFLICT DO NOTHING
"""
_READ_GRANT = """
SELECT username, subject, method, second_factor, extract(epoch FROM proven_at)::float8,
       extract(epoch FROM expires_at)::float8, revoked_at IS NOT NULL,
       extract(epoch FROM created_at)::float8
  FROM login_grants WHERE grant_hash = %s
"""
_REVOKE = "UPDATE login_grants SET revoked_at = to_timestamp(%s), revoked_reason = %s"
_REVOKE_ONE = f"{_REVOKE} WHERE grant_hash = %s AND revoked_at IS NULL"
_REVOKE_USER = f"""{_REVOKE}
 WHERE username = %s AND revoked_at IS NULL AND expires_at > to_timestamp(%s)
"""
_REVOKE_WITHOUT_ACCOUNT = f"""{_REVOKE}
 WHERE revoked_at IS NULL AND expires_at > to_timestamp(%s)
   AND NOT EXISTS (SELECT 1 FROM users u
                    WHERE u.username = login_grants.username
                      AND u.venue = ANY(%s) AND NOT u.disabled)
RETURNING username
"""
_KEYS = """
SELECT fingerprint, username, subject, sign_count, added_by,
       extract(epoch FROM added_at)::float8, extract(epoch FROM last_used_at)::float8,
       revoked_at IS NOT NULL
  FROM login_keys
"""
_KEY = f"{_KEYS} WHERE fingerprint = %s"
_KEYS_OF = f"{_KEYS} WHERE username = %s AND revoked_at IS NULL ORDER BY added_at"
#: One at a time for each account, so that nobody gets past the most.
_LOCK_KEYS_OF = "SELECT pg_advisory_xact_lock(hashtextextended('login_keys:' || %s, 0))"
_COUNT_KEYS = (
    "SELECT count(*) FROM login_keys WHERE username = %s AND revoked_at IS NULL"
)
# A removed key can come back, never with a lower counter. A live one stays
# with its account.
_ADD_KEY = """
INSERT INTO login_keys AS old
       (fingerprint, username, subject, sign_count, added_by, added_at)
VALUES (%s, %s, %s, %s, %s, to_timestamp(%s))
ON CONFLICT (fingerprint) DO UPDATE
   SET username = EXCLUDED.username, subject = EXCLUDED.subject,
       sign_count = greatest(old.sign_count, EXCLUDED.sign_count),
       added_by = EXCLUDED.added_by, added_at = EXCLUDED.added_at,
       last_used_at = NULL, revoked_at = NULL, revoked_reason = ''
 WHERE old.revoked_at IS NOT NULL
"""
_USE_KEY = """
UPDATE login_keys SET sign_count = %s, last_used_at = to_timestamp(%s)
 WHERE fingerprint = %s AND username = %s AND revoked_at IS NULL
   AND (sign_count < %s OR (sign_count = 0 AND %s = 0))
"""
_REMOVE_KEYS = (
    "UPDATE login_keys SET revoked_at = to_timestamp(%s), revoked_reason = %s"
)
_REMOVE_KEYS_OF = f"""{_REMOVE_KEYS}
 WHERE username = %s AND (%s::text IS NULL OR fingerprint = %s) AND revoked_at IS NULL
RETURNING username, fingerprint
"""
_REMOVE_KEYS_WITHOUT_ACCOUNT = f"""{_REMOVE_KEYS}
 WHERE revoked_at IS NULL
   AND NOT EXISTS (SELECT 1 FROM users u
                    WHERE u.username = login_keys.username
                      AND u.venue = ANY(%s) AND NOT u.disabled)
RETURNING username, fingerprint
"""
_REVOKE_KEY_LOGINS = f"""{_REVOKE}
 WHERE username = %s AND method = 'security_key' AND revoked_at IS NULL
   AND expires_at > to_timestamp(%s)
"""
_ADD_CODE = """
INSERT INTO login_console_codes
       (code_hash, grant_hash, site, callback, challenge, expires_at)
VALUES (%s, %s, %s, %s, %s, to_timestamp(%s))
"""
_TAKE_CODE = """
DELETE FROM login_console_codes WHERE code_hash = %s
RETURNING grant_hash, site, callback, challenge, extract(epoch FROM expires_at)::float8
"""
#: What the issuer does with each table.
_RIGHTS = {
    "login_starts": ("SELECT", "INSERT", "DELETE"),
    "login_grants": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "login_used_tokens": ("SELECT", "INSERT"),
    "audit_events": ("INSERT",),
}
#: Asked for only when security keys are accepted.
_KEY_RIGHTS = {"login_keys": ("SELECT", "INSERT", "UPDATE")}
#: Asked for only when the web console of a site logs in here.
_CONSOLE_RIGHTS = {"login_console_codes": ("SELECT", "INSERT", "DELETE")}
_MAY = "SELECT has_table_privilege(%s, %s)"
_EXISTS = "SELECT to_regclass(%s) IS NOT NULL"
#: What it reads of tables whose other columns are not its business. The audit
#: rows are written with ``ON CONFLICT (event_id)``.
_READS = {"users": _ACCOUNT.split(", "), "audit_events": ["event_id"]}
_MAY_READ = "SELECT has_column_privilege(%s, %s, 'SELECT')"


def _account(row: Sequence[Any]) -> Account:
    projects = tuple(
        p.strip() for p in row[5] or () if isinstance(p, str) and p.strip()
    )
    return Account(row[0], row[1], row[2], row[3], bool(row[4]), projects, row[6])


class IssuerStore:
    def __init__(self, pool: Any, sites: Sequence[str]) -> None:
        self._calls = PgCalls(pool=pool, label="login issuer store")
        self._sites = list(sites)

    def _read(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        def work(cur: Any) -> list[Any]:
            cur.execute(sql, params)
            return cur.fetchall()

        rows: list[Any] = self._calls.run(work)
        return rows

    def _write(self, sql: str, params: tuple[Any, ...]) -> int:
        def work(cur: Any) -> int:
            cur.execute(sql, params)
            return cur.rowcount

        return int(self._calls.run(work, write=True))

    def check(self, *, security_keys: bool = False, consoles: bool = False) -> None:
        """Fail now, at the start, when a table or a right is missing. Without
        this an audit right that is missing would only lose the rows."""
        wanted = {
            **_RIGHTS,
            **(_KEY_RIGHTS if security_keys else {}),
            **(_CONSOLE_RIGHTS if consoles else {}),
        }
        absent = [table for table in {**_READS, **wanted} if not self._exists(table)]
        if absent:
            raise ConfigError(
                f"the database has no table {', '.join(absent)}; run "
                "`umrs-server admin migrate` on it"
            )
        missing = self._missing(wanted) + self._unreadable()
        if missing:
            raise ConfigError(f"the database role lacks {', '.join(missing)}")

    def _exists(self, table: str) -> bool:
        return bool(self._read(_EXISTS, (table,))[0][0])

    def _missing(self, wanted: dict[str, tuple[str, ...]]) -> list[str]:
        return [
            f"{right} on {table}"
            for table, rights in wanted.items()
            for right in rights
            if not self._read(_MAY, (table, right))[0][0]
        ]

    def _unreadable(self) -> list[str]:
        return [
            f"SELECT ({column}) on {table}"
            for table, columns in _READS.items()
            for column in columns
            if not self._read(_MAY_READ, (table, column))[0][0]
        ]

    # ── user records ────────────────────────────────────────────────────────

    def accounts_of(self, username: str) -> dict[str, Account]:
        rows = self._read(_ACCOUNTS_OF, (self._sites, username))
        return {account.site: account for account in map(_account, rows)}

    def accounts_named(self, identity: str) -> list[Account]:
        params = (self._sites, self._sites, identity, identity)
        return [_account(row) for row in self._read(_ACCOUNTS_NAMED, params)]

    # ── logins ──────────────────────────────────────────────────────────────

    def add_start(self, nonce_hash: str, expires_at: float) -> None:
        self._write(
            "INSERT INTO login_starts (nonce_hash, expires_at) VALUES (%s, to_timestamp(%s))",
            (nonce_hash, expires_at),
        )

    def take_start(self, nonce_hash: str, now: float) -> bool:
        """Whether this request is the one that may complete the login."""
        sql = "DELETE FROM login_starts WHERE nonce_hash = %s AND expires_at > to_timestamp(%s)"
        return self._write(sql, (nonce_hash, now)) == 1

    # ── grants ──────────────────────────────────────────────────────────────

    def add_grant(
        self,
        grant_hash: str,
        grant: Grant,
        now: float,
        used_token: str | None = None,
        used_key: tuple[str, int] | None = None,
    ) -> bool:
        """Store the grant. With ``used_token``, only when no login used that
        token before; with ``used_key`` (fingerprint, counter), only when the
        key is still enrolled and its counter rose. All is written, or nothing."""
        values = (
            *(grant.username, grant.subject, grant.method, grant.second_factor),
            grant.proven_at,
        )

        def work(cur: Any) -> bool:
            if used_token is not None:
                cur.execute(_USE_TOKEN, (used_token, now))
                if cur.rowcount != 1:
                    return False
            if used_key is not None:
                key, count = used_key
                cur.execute(_USE_KEY, (count, now, key, grant.username, count, count))
                if cur.rowcount != 1:
                    return False
            cur.execute(_ADD_GRANT, (grant_hash, *values, now, grant.expires_at))
            return True

        return self._calls.run(work, write=True)

    def grant(self, grant_hash: str) -> Grant | None:
        rows = self._read(_READ_GRANT, (grant_hash,))
        return Grant(*rows[0]) if rows else None

    def revoke(self, grant_hash: str, reason: str, now: float) -> int:
        return self._write(_REVOKE_ONE, (now, reason, grant_hash))

    def revoke_user(self, username: str, reason: str, now: float) -> int:
        return self._write(_REVOKE_USER, (now, reason, username, now))

    # ── security keys ───────────────────────────────────────────────────────

    def key(self, fingerprint: str) -> SecurityKey | None:
        rows = self._read(_KEY, (fingerprint,))
        return SecurityKey(*rows[0]) if rows else None

    def keys_of(self, username: str) -> list[SecurityKey]:
        return [SecurityKey(*row) for row in self._read(_KEYS_OF, (username,))]

    def add_key(self, key: SecurityKey, most: int, now: float) -> str:
        """``added``, ``known`` (some account has it) or ``full``."""

        def work(cur: Any) -> str:
            cur.execute(_LOCK_KEYS_OF, (key.username,))
            cur.execute(_COUNT_KEYS, (key.username,))
            if cur.fetchone()[0] >= most:
                return "full"
            values = (key.fingerprint, key.username, key.subject, key.counter)
            cur.execute(_ADD_KEY, (*values, key.added_by, now))
            return "added" if cur.rowcount == 1 else "known"

        return str(self._calls.run(work, write=True))

    def remove_keys(
        self, username: str, fingerprint: str | None, reason: str, now: float
    ) -> tuple[list[str], int]:
        """Remove one key, or all with None, and end the account's logins by
        security key. The removed fingerprints, and how many logins ended."""

        def work(cur: Any) -> tuple[list[str], int]:
            # The keys first: a login that is being stored holds its key's row.
            cur.execute(
                _REMOVE_KEYS_OF, (now, reason, username, fingerprint, fingerprint)
            )
            removed = [row[1] for row in cur.fetchall()]
            if not removed:
                return [], 0
            cur.execute(_REVOKE_KEY_LOGINS, (now, "key_removed", username, now))
            return removed, cur.rowcount

        found: tuple[list[str], int] = self._calls.run(work, write=True)
        return found

    def can_remove_keys(self) -> bool:
        """Whether there is a table of keys that this role may change. An
        issuer that does not accept keys runs without either."""
        table = "login_keys"
        return self._exists(table) and not self._missing({table: ("SELECT", "UPDATE")})

    def sweep_keys(self, now: float) -> list[tuple[str, str]]:
        """Remove the keys of people without an enabled record at any site;
        each username and fingerprint."""

        def work(cur: Any) -> list[tuple[str, str]]:
            cur.execute(
                _REMOVE_KEYS_WITHOUT_ACCOUNT, (now, "account_disabled", self._sites)
            )
            return [(row[0], row[1]) for row in cur.fetchall()]

        rows: list[tuple[str, str]] = self._calls.run(work, write=True)
        return rows

    # ── codes for a site's console ──────────────────────────────────────────

    def add_code(self, code_hash: str, code: ConsoleCode) -> None:
        values = (code.grant_hash, code.site, code.callback, code.challenge)
        self._write(_ADD_CODE, (code_hash, *values, code.expires_at))

    def take_code(self, code_hash: str) -> ConsoleCode | None:
        """The code, for the one request that gets it. It is gone then,
        whatever that request does with it."""

        def work(cur: Any) -> Any:
            cur.execute(_TAKE_CODE, (code_hash,))
            return cur.fetchone()

        row = self._calls.run(work, write=True)
        return ConsoleCode(*row) if row else None

    def sweep_codes(self, now: float) -> None:
        sql = "DELETE FROM login_console_codes WHERE expires_at <= to_timestamp(%s)"
        self._write(sql, (now,))

    # ── cleaning up ─────────────────────────────────────────────────────────

    def sweep(self, now: float) -> list[str]:
        """End the grants of people without an enabled record at any site; the
        usernames, one per grant. Rows nobody needs any more are deleted."""

        def work(cur: Any) -> list[str]:
            cur.execute(
                _REVOKE_WITHOUT_ACCOUNT, (now, "account_disabled", now, self._sites)
            )
            ended = [row[0] for row in cur.fetchall()]
            cur.execute(
                "DELETE FROM login_starts WHERE expires_at <= to_timestamp(%s)", (now,)
            )
            cur.execute(
                "DELETE FROM login_grants WHERE expires_at <= to_timestamp(%s)",
                (now - KEEP_ENDED_SEC,),
            )
            return ended

        return self._calls.run(work, write=True)
