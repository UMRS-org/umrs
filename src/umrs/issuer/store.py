"""The issuer's database (migration 0162) and its read of the user records.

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
       extract(epoch FROM expires_at)::float8, revoked_at IS NOT NULL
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
#: What the issuer does with each table, beside reading the user records.
_RIGHTS = {
    "login_starts": ("SELECT", "INSERT", "DELETE"),
    "login_grants": ("SELECT", "INSERT", "UPDATE", "DELETE"),
    "login_used_tokens": ("SELECT", "INSERT"),
    "audit_events": ("INSERT",),
}
_MAY = "SELECT has_table_privilege(%s, %s)"
#: The audit rows are written with ``ON CONFLICT (event_id)``.
_MAY_WRITE_AUDIT = (
    "SELECT has_column_privilege('audit_events', 'event_id', 'SELECT')"
)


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

    def check(self) -> None:
        """Fail now, at the start, when a table or a right is missing. Without
        this an audit right that is missing would only lose the rows."""
        self._read(_ACCOUNTS_OF, (self._sites, ""))
        missing = [
            f"{right} on {table}"
            for table, rights in _RIGHTS.items()
            for right in rights
            if not self._read(_MAY, (table, right))[0][0]
        ]
        if not self._read(_MAY_WRITE_AUDIT)[0][0]:
            missing.append("SELECT (event_id) on audit_events")
        if missing:
            raise ConfigError(f"the database role lacks {', '.join(missing)}")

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
        self, grant_hash: str, grant: Grant, now: float, used_token: str | None = None
    ) -> bool:
        """Store the grant. With ``used_token``, only when no login used that
        token before; both are written, or neither."""
        values = (
            *(grant.username, grant.subject, grant.method, grant.second_factor),
            grant.proven_at,
        )

        def work(cur: Any) -> bool:
            if used_token is not None:
                cur.execute(_USE_TOKEN, (used_token, now))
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
