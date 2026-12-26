"""Host identity without a platform CA (ADR-098 D-5, D-6; slice SH-H1b).

An agent host holds one ed25519 private key; the server holds only the
public key it enrolled (``umrs.hosts.enroll``). The host authenticates each
request with a **short-lived host token** it signs itself::

    umrs-host.v1.<b64url(payload json)>.<b64url(ed25519 signature)>

    payload = {"aud": "umrs-host", "venue": <site>, "host": <host id>,
               "iat": <unix s>, "exp": <unix s>, "nonce": <hex>}

The signature covers ``umrs-host.v1.<payload b64>``. A token lives at most
``MAX_TOKEN_SECONDS``; an expired one is refused even when its signature is
good (a replay), and so is one issued in the future beyond ``CLOCK_SKEW_S``.
The venue in the token must be this site's, so a token minted for one site
never passes at another that shares the database.

Leases are bound to a host (D-6): ``secret_leases.host_id``, '' meaning the
inline host. :func:`lease_host_refusal` is the one rule the worker rail and
the inference proxy both apply, after the host token and before trusting
the lease:

    lease host   presented host   verdict
    inline       none             ok (inline sandbox; the IP check applies)
    inline       H                rail.host_mismatch (403)
    agent A      none             host_token_required (401)
    agent A      A                ok (no IP check: pasta defeats it)
    agent A      B                rail.host_mismatch (403)

A heartbeat needs its own token (:func:`sign_heartbeat_token`), whose payload
also carries ``"use": "heartbeat"`` and ``"body"``, the SHA-256 of the request
body. Each token opens only its own use, so one presented to the rail, the
inference proxy or ``/umrs/hosts/self`` is no heartbeat, and the reverse. The
heartbeat also *spends* it (:meth:`HostKeyStore.spend_token`): only a token
issued later than the last one spent passes, else ``host_token_replayed``.

The work routes (:data:`WORK_USES`: ``claim``, ``report``, ``ack-stop``) take
tokens of the same shape (:func:`sign_use_token`), one per call. Those are
spent by their ``nonce`` (:meth:`HostKeyStore.spend_once`), so a host may send
several in one second and in any order; a second use of one is
``host_token_replayed``. The key is checked again in the spending
transaction, so a token verified just before its host was unenrolled or
rekeyed opens nothing.

Refusals are named; no token, key or signature is ever logged.

Dual backend like ``HostRegistry``: in memory without a pool (tests, dev),
Postgres (migration ``<n>_host_identity.sql``) with one. Every query is
scoped to this store's venue.
"""

from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import re
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, TypeVar

from umrs.hosts.runtime import INLINE_HOST_ID

#: Header an agent host (or its sidecar) presents the host token in.
HOST_TOKEN_HEADER = "x-umrs-host-token"
TOKEN_PREFIX = "umrs-host.v1."
TOKEN_AUDIENCE = "umrs-host"
#: The ``use`` of a heartbeat token; every other host token has none.
HEARTBEAT_USE = "heartbeat"
#: The uses of the work routes (``/umrs/hosts/claim``, ``/report``, ``/ack-stop``).
CLAIM_USE = "claim"
REPORT_USE = "report"
ACK_STOP_USE = "ack-stop"
WORK_USES = (CLAIM_USE, REPORT_USE, ACK_STOP_USE)
#: What a work token's ``nonce`` must look like (``_sign`` writes 16 hex).
NONCE = re.compile(r"[0-9a-f]{16,64}")
#: Spent nonces are kept this long after their token expired: longer than any
#: difference between this process's clock and the database's.
NONCE_KEEP_SECONDS = 3600
#: A host id that can enroll; no other id is ever looked up.
HOST_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
#: Host tokens are short-lived: an agent signs a fresh one every few minutes.
MAX_TOKEN_SECONDS = 300
CLOCK_SKEW_S = 30
#: Typed code of a lease presented from another host (ADR-098 D-6).
HOST_MISMATCH = "rail.host_mismatch"
#: Enrollment refusal: only a ``--rekey`` token may replace an enrolled key.
ALREADY_ENROLLED = "enroll.already_enrolled"
#: 401 reasons; :data:`HOST_MISMATCH` is the only 403.
HOST_AUTH_REASONS = (
    "host_token_invalid",
    "host_token_expired",
    "host_unenrolled",
    "host_token_required",
    "host_token_replayed",
)
T = TypeVar("T")


class HostAuthError(Exception):
    """A refused host token; ``reason`` is one of :data:`HOST_AUTH_REASONS`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

    @property
    def status(self) -> int:
        return 403 if self.reason == HOST_MISMATCH else 401


class EnrollmentError(ValueError):
    """A refused enrollment; ``code`` is the typed reason (``enroll.*``)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def _now() -> datetime:
    return datetime.now(timezone.utc)


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def unb64url(text: str) -> bytes:
    """Strict base64url (no padding needed); ValueError on anything else."""
    pad = "=" * (-len(text) % 4)
    try:
        return base64.urlsafe_b64decode((text + pad).encode("ascii"))
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError("not base64url") from exc


def key_id(public_key: bytes) -> str:
    """Short public fingerprint shown to admins (``sha256:`` + 16 hex)."""
    return "sha256:" + hashlib.sha256(public_key).hexdigest()[:16]


# ── key store ─────────────────────────────────────────────────────────────


@dataclass
class HostKey:
    host_id: str
    venue: str
    public_key: bytes
    key_id: str
    enrolled_at: datetime | None = None
    #: Issue time of the newest token spent (memory backend only).
    last_token_iat: int = 0

    def to_dict(self) -> dict[str, Any]:
        enrolled = self.enrolled_at.isoformat() if self.enrolled_at else None
        return {
            "venue": self.venue,
            "host_id": self.host_id,
            "key_id": self.key_id,
            "enrolled_at": enrolled,
        }


@dataclass
class _Enrollment:
    host_id: str
    expires_at: datetime
    used_at: datetime | None = None
    #: Issued with ``--rekey``: may replace an enrolled key (else refused).
    rekey: bool = False


@dataclass
class _MemoryIdentity:
    enrollments: dict[tuple[str, str], _Enrollment] = field(default_factory=dict)
    keys: dict[tuple[str, str], HostKey] = field(default_factory=dict)
    nonces: set[tuple[str, str, str]] = field(default_factory=set)
    lock: Any = field(default_factory=threading.RLock)

    def add_enrollment(
        self,
        venue: str,
        token_hash: str,
        host_id: str,
        ttl_s: int,
        _by: str,
        rekey: bool = False,
    ) -> datetime:
        expires = _now() + timedelta(seconds=ttl_s)
        row = _Enrollment(host_id, expires, rekey=rekey)
        self.enrollments[(venue, token_hash)] = row
        return expires

    def consume(self, venue: str, token_hash: str, key: HostKey) -> str:
        row = self.enrollments.get((venue, token_hash))
        reason = _enrollment_refusal(row, _now())
        if reason:
            return reason
        assert row is not None
        if not row.rekey and (venue, row.host_id) in self.keys:
            return ALREADY_ENROLLED
        row.used_at = _now()
        key.host_id, key.enrolled_at = row.host_id, _now()
        old = self.keys.get((venue, row.host_id))
        if old is not None and old.public_key == key.public_key:
            key.last_token_iat = old.last_token_iat
        self.keys[(venue, row.host_id)] = key
        return ""

    def key(self, venue: str, host_id: str) -> HostKey | None:
        return self.keys.get((venue, host_id))

    def spend(
        self, venue: str, host_id: str, issued_at: int, then: Callable[[Any], T]
    ) -> T | None:
        key = self.keys.get((venue, host_id))
        if key is None or key.last_token_iat >= issued_at:
            return None
        key.last_token_iat = issued_at
        return then(None)

    def spend_once(self, claims: HostClaims, then: Callable[[Any], T]) -> T | str:
        with self.lock:
            key = self.keys.get((claims.venue, claims.host_id))
            if key is None or key.key_id != claims.key_id:
                return "host_unenrolled"
            mark = (claims.venue, claims.host_id, claims.nonce)
            if mark in self.nonces:
                return "host_token_replayed"
            self.nonces.add(mark)
            return then(None)

    def keys_of(self, venue: str) -> list[HostKey]:
        return [k for (v, _), k in sorted(self.keys.items()) if v == venue]

    def delete(self, venue: str, host_id: str) -> bool:
        pending = [
            k
            for k, e in self.enrollments.items()
            if k[0] == venue and e.host_id == host_id and e.used_at is None
        ]
        for item in pending:
            del self.enrollments[item]
        return self.keys.pop((venue, host_id), None) is not None or bool(pending)


def _enrollment_refusal(row: Any, now: datetime) -> str:
    """Named reason an enrollment row may not be redeemed ("" = ok)."""
    if row is None:
        return "enroll.token_invalid"
    if row.used_at is not None:
        return "enroll.token_used"
    if row.expires_at <= now:
        return "enroll.token_expired"
    return ""


_CONSUME_SQL = (
    "UPDATE host_enrollments SET used_at = now() WHERE venue = %s"
    " AND token_hash = %s AND used_at IS NULL AND expires_at > now()"
    " RETURNING host_id, rekey"
)
_PROBE_SQL = (
    "SELECT host_id, expires_at, used_at FROM host_enrollments"
    " WHERE venue = %s AND token_hash = %s"
)
#: A plain (not ``--rekey``) token only adds a key: an enrolled host is kept.
_KEY_INSERT_SQL = (
    "INSERT INTO host_keys (venue, host_id, public_key, key_id)"
    " VALUES (%s, %s, %s, %s) ON CONFLICT (venue, host_id) DO NOTHING"
    " RETURNING host_id"
)
#: A new key starts with no token spent; the same key keeps its marker.
_KEY_UPSERT_SQL = (
    "INSERT INTO host_keys (venue, host_id, public_key, key_id)"
    " VALUES (%s, %s, %s, %s) ON CONFLICT (venue, host_id) DO UPDATE SET"
    " public_key = EXCLUDED.public_key, key_id = EXCLUDED.key_id,"
    " enrolled_at = now(), last_token_iat = CASE"
    " WHEN host_keys.public_key = EXCLUDED.public_key"
    " THEN host_keys.last_token_iat ELSE 0 END"
)
_SPEND_SQL = (
    "UPDATE host_keys SET last_token_iat = %s WHERE venue = %s AND host_id = %s"
    " AND last_token_iat < %s RETURNING host_id"
)
_KEY_COLUMNS = "host_id, venue, public_key, key_id, enrolled_at"
_KEY_HELD_SQL = (
    "SELECT 1 FROM host_keys WHERE venue = %s AND host_id = %s AND key_id = %s"
    " FOR SHARE"
)
_NONCE_PRUNE_SQL = (
    "DELETE FROM host_token_nonces WHERE venue = %s AND host_id = %s"
    " AND expires_at < now() - make_interval(secs => %s)"
)
_NONCE_SPEND_SQL = (
    "INSERT INTO host_token_nonces (venue, host_id, nonce, expires_at)"
    " VALUES (%s, %s, %s, to_timestamp(%s)) ON CONFLICT DO NOTHING RETURNING nonce"
)
_DELETE_PENDING_SQL = (
    "DELETE FROM host_enrollments WHERE venue = %s AND host_id = %s"
    " AND used_at IS NULL RETURNING host_id"
)
_DELETE_KEY_SQL = (
    "DELETE FROM host_keys WHERE venue = %s AND host_id = %s RETURNING host_id"
)


#: Forgetting a host, in lock order (enrollments, then the key): what
#: ``unenroll`` runs, and ``HostRegistry.remove`` in its own transaction.
FORGET_HOST_SQL = (_DELETE_PENDING_SQL, _DELETE_KEY_SQL)


def _key_row(row: Any) -> HostKey:
    host_id, venue, public_key, kid, enrolled_at = row
    return HostKey(
        str(host_id), str(venue), unb64url(str(public_key)), str(kid), enrolled_at
    )


class _PgIdentity:
    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def add_enrollment(
        self,
        venue: str,
        token_hash: str,
        host_id: str,
        ttl_s: int,
        by: str,
        rekey: bool = False,
    ) -> datetime:
        sql = (
            "INSERT INTO host_enrollments (token_hash, venue, host_id, created_by,"
            " expires_at, rekey) VALUES (%s, %s, %s, %s,"
            " now() + make_interval(secs => %s), %s) RETURNING expires_at"
        )
        params = (token_hash, venue, host_id, by, float(ttl_s), bool(rekey))
        rows = self._run([(sql, params)])
        return rows[0][0]

    def consume(self, venue: str, token_hash: str, key: HostKey) -> str:
        conn = self._pool.getconn()
        try:
            reason = self._consume_in(conn, venue, token_hash, key)
            conn.commit() if not reason else conn.rollback()
            return reason
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    @staticmethod
    def _consume_in(conn: Any, venue: str, token_hash: str, key: HostKey) -> str:
        """One transaction: the token is used and the key stored, or neither."""
        with conn.cursor() as cur:
            cur.execute(_CONSUME_SQL, (venue, token_hash))
            row = cur.fetchone()
            if row is None:
                cur.execute(_PROBE_SQL, (venue, token_hash))
                probe = cur.fetchone()
                found = _Enrollment(*probe) if probe else None
                return _enrollment_refusal(found, _now()) or "enroll.token_invalid"
            key.host_id = str(row[0])
            params = (venue, key.host_id, b64url(key.public_key), key.key_id)
            cur.execute(_KEY_UPSERT_SQL if row[1] else _KEY_INSERT_SQL, params)
            if not row[1] and cur.fetchone() is None:
                return ALREADY_ENROLLED  # rolled back: the token stays unused
        return ""

    def key(self, venue: str, host_id: str) -> HostKey | None:
        sql = f"SELECT {_KEY_COLUMNS} FROM host_keys WHERE venue = %s AND host_id = %s"
        rows = self._run([(sql, (venue, host_id))])
        return _key_row(rows[0]) if rows else None

    def spend(
        self, venue: str, host_id: str, issued_at: int, then: Callable[[Any], T]
    ) -> T | None:
        """The host's ``host_keys`` row stays locked until ``then`` is done, so
        two beats of one host are stored in the order of their tokens."""
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                cur.execute(_SPEND_SQL, (issued_at, venue, host_id, issued_at))
                done = then(cur) if cur.fetchone() else None
            conn.commit()
            return done
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def spend_once(self, claims: HostClaims, then: Callable[[Any], T]) -> T | str:
        """One transaction: the key still held (share lock), the nonce spent,
        then ``then``. A refusal is a reason and spends nothing."""
        conn = self._pool.getconn()
        try:
            with conn.cursor() as cur:
                reason = self._spend_nonce(cur, claims)
                done = reason or then(cur)
            conn.rollback() if reason else conn.commit()
            return done
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    @staticmethod
    def _spend_nonce(cur: Any, claims: HostClaims) -> str:
        host = (claims.venue, claims.host_id)
        cur.execute(_KEY_HELD_SQL, (*host, claims.key_id))
        if cur.fetchone() is None:
            return "host_unenrolled"
        cur.execute(_NONCE_PRUNE_SQL, (*host, float(NONCE_KEEP_SECONDS)))
        cur.execute(_NONCE_SPEND_SQL, (*host, claims.nonce, claims.expires_at))
        return "" if cur.fetchone() else "host_token_replayed"

    def keys_of(self, venue: str) -> list[HostKey]:
        sql = f"SELECT {_KEY_COLUMNS} FROM host_keys WHERE venue = %s ORDER BY host_id"
        return [_key_row(r) for r in self._run([(sql, (venue,))])]

    def delete(self, venue: str, host_id: str) -> bool:
        params = (venue, host_id)
        statements = [(sql, params) for sql in FORGET_HOST_SQL]
        return bool(self._run(statements))

    def _run(self, statements: list[tuple[str, tuple]]) -> list[Any]:
        """Statements in one transaction; the rows of all of them."""
        conn = self._pool.getconn()
        try:
            rows: list[Any] = []
            with conn.cursor() as cur:
                for sql, params in statements:
                    cur.execute(sql, params)
                    rows.extend(cur.fetchall() if cur.description else [])
            conn.commit()
            return rows
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)


class HostKeyStore:
    """This site's enrollment tokens and enrolled host public keys."""

    def __init__(self, pool: Any | None = None, *, venue: str | None = None) -> None:
        self._backend: Any = (
            _PgIdentity(pool) if pool is not None else _MemoryIdentity()
        )
        self._venue = venue

    @property
    def venue(self) -> str:
        if self._venue is None:
            from umrs.jobs.store import configured_site_name

            self._venue = configured_site_name()
        return self._venue

    def for_venue(self, venue: str) -> HostKeyStore:
        """The keys of another site in the same database."""
        other = copy.copy(self)
        other._venue = venue
        return other

    def add_enrollment(
        self,
        token_hash: str,
        host_id: str,
        ttl_s: int,
        created_by: str = "",
        *,
        rekey: bool = False,
    ) -> datetime:
        return self._backend.add_enrollment(
            self.venue, token_hash, host_id, ttl_s, created_by, rekey
        )

    def consume_enrollment(self, token_hash: str, public_key: bytes) -> HostKey:
        """Use the token once and store ``public_key`` for its host, atomically.

        Raises :class:`EnrollmentError` (``enroll.token_invalid``,
        ``enroll.token_used``, ``enroll.token_expired``, or
        ``enroll.already_enrolled`` when a token issued without ``rekey``
        meets a host that enrolled meanwhile; that token stays unused)."""
        key = HostKey("", self.venue, public_key, key_id(public_key))
        reason = self._backend.consume(self.venue, token_hash, key)
        if reason:
            raise EnrollmentError(reason, "enrollment token refused")
        return key

    def public_key(self, host_id: str) -> HostKey | None:
        return self._backend.key(self.venue, host_id)

    def spend_token(self, claims: HostClaims, then: Callable[[Any], T]) -> T:
        """Use a verified token once and do ``then`` in the same transaction.

        ``then`` gets the cursor (None in memory) and must not return None. A
        token issued no later than the last one spent is refused, so a host
        signs a fresh token for each heartbeat, at most one a second."""
        done = self._backend.spend(self.venue, claims.host_id, claims.issued_at, then)
        if done is not None:
            return done
        gone = self.public_key(claims.host_id) is None
        raise HostAuthError("host_unenrolled" if gone else "host_token_replayed")

    def spend_once(self, claims: HostClaims, then: Callable[[Any], T]) -> T:
        """Use a verified work token once and do ``then`` in the same
        transaction (``then`` gets the cursor, None in memory).

        Refused ``host_unenrolled`` when the key the token was verified with
        is no longer the host's, ``host_token_replayed`` on a second use. What
        ``then`` returns is committed with the spent nonce, so a route that
        refuses the call afterwards has still used the token up."""
        if not NONCE.fullmatch(claims.nonce) or not claims.key_id:
            raise HostAuthError("host_token_invalid")
        done = self._backend.spend_once(claims, then)
        if isinstance(done, str):
            raise HostAuthError(done)
        return done

    def keys(self) -> list[HostKey]:
        return self._backend.keys_of(self.venue)

    def unenroll(self, host_id: str) -> bool:
        """Forget the host's key and its unused enrollment tokens."""
        return self._backend.delete(self.venue, host_id)


# ── host tokens ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class HostClaims:
    host_id: str
    venue: str
    issued_at: int
    expires_at: int
    #: '', :data:`HEARTBEAT_USE` or one of :data:`WORK_USES`.
    use: str = ""
    #: SHA-256 (hex) of the one body a heartbeat or work token is signed for.
    body_sha256: str = ""
    nonce: str = ""
    #: Fingerprint of the enrolled key that verified the token.
    key_id: str = ""


def sign_host_token(
    private_key: Any,
    *,
    venue: str,
    host_id: str,
    ttl_s: int = MAX_TOKEN_SECONDS,
    now: float | None = None,
) -> str:
    """Host side: a fresh token signed with the host's ed25519 private key.

    It opens everything a host may call except the heartbeat."""
    return _sign(private_key, venue, host_id, ttl_s, now, {})


def sign_heartbeat_token(
    private_key: Any,
    body: bytes,
    *,
    venue: str,
    host_id: str,
    now: float | None = None,
) -> str:
    """Host side: the token of one heartbeat, for exactly these body bytes."""
    extra = {"use": HEARTBEAT_USE, "body": hashlib.sha256(body).hexdigest()}
    return _sign(private_key, venue, host_id, MAX_TOKEN_SECONDS, now, extra)


def sign_use_token(
    private_key: Any,
    use: str,
    body: bytes,
    *,
    venue: str,
    host_id: str,
    now: float | None = None,
) -> str:
    """Host side: the token of one call to a work route (``use`` is one of
    :data:`WORK_USES`), for exactly these body bytes."""
    if use not in WORK_USES:
        raise ValueError(f"not a work use: {use!r}")
    extra = {"use": use, "body": hashlib.sha256(body).hexdigest()}
    return _sign(private_key, venue, host_id, MAX_TOKEN_SECONDS, now, extra)


def _sign(
    private_key: Any,
    venue: str,
    host_id: str,
    ttl_s: int,
    now: float | None,
    extra: dict[str, str],
) -> str:
    issued = int(time.time() if now is None else now)
    payload = {
        "aud": TOKEN_AUDIENCE,
        "venue": venue,
        "host": host_id,
        "iat": issued,
        "exp": issued + min(int(ttl_s), MAX_TOKEN_SECONDS),
        "nonce": secrets.token_hex(8),
        **extra,
    }
    body = b64url(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode())
    signature = private_key.sign((TOKEN_PREFIX + body).encode("ascii"))
    return f"{TOKEN_PREFIX}{body}.{b64url(signature)}"


def _split(token: str) -> tuple[str, bytes, bytes]:
    """(signed text, payload bytes, signature) or ValueError."""
    if not token.startswith(TOKEN_PREFIX):
        raise ValueError("prefix")
    body, _, sig = token[len(TOKEN_PREFIX) :].partition(".")
    if not body or not sig or "." in sig:
        raise ValueError("shape")
    return TOKEN_PREFIX + body, unb64url(body), unb64url(sig)


def _claims(payload: bytes, venue: str) -> HostClaims:
    data = json.loads(payload)
    if not isinstance(data, dict) or data.get("aud") != TOKEN_AUDIENCE:
        raise ValueError("audience")
    claims = HostClaims(
        str(data["host"]),
        str(data["venue"]),
        int(data["iat"]),
        int(data["exp"]),
        str(data.get("use", "")),
        str(data.get("body", "")),
        str(data.get("nonce", "")),
    )
    if not HOST_ID.fullmatch(claims.host_id) or claims.venue != venue:
        raise ValueError("host or venue")
    if claims.expires_at - claims.issued_at > MAX_TOKEN_SECONDS:
        raise ValueError("lifetime")
    return claims


def _parse(token: str, venue: str) -> tuple[str, bytes, HostClaims]:
    try:
        signed, payload, signature = _split(token)
        return signed, signature, _claims(payload, venue)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        # Claims are read before the signature, so this is unauthenticated
        # input: inf (OverflowError) and deep nesting (RecursionError) too.
        raise HostAuthError("host_token_invalid") from exc


def _check_signature(key: HostKey, signed: str, signature: bytes) -> None:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(key.public_key).verify(
            signature, signed.encode("ascii")
        )
    except (InvalidSignature, ValueError) as exc:
        raise HostAuthError("host_token_invalid") from exc


def _check_window(claims: HostClaims, now: float) -> None:
    if claims.issued_at > now + CLOCK_SKEW_S:
        raise HostAuthError("host_token_invalid")
    if claims.expires_at <= now:
        raise HostAuthError("host_token_expired")


def verify_host_token(
    token: str, store: HostKeyStore, *, now: float | None = None, use: str = ""
) -> HostClaims:
    """Server side: the claims of a valid token, else :class:`HostAuthError`.

    Order: shape and venue → enrolled key → signature → use → time window, so
    an expired token is reported expired only when it was genuinely signed."""
    signed, signature, claims = _parse(token, store.venue)
    key = store.public_key(claims.host_id)
    if key is None:
        raise HostAuthError("host_unenrolled")
    _check_signature(key, signed, signature)
    if claims.use != use:
        raise HostAuthError("host_token_invalid")
    _check_window(claims, time.time() if now is None else now)
    return replace(claims, key_id=key.key_id)


def check_token_body(claims: HostClaims, body: bytes) -> None:
    """Refuse a heartbeat or work token that was signed for another body."""
    if claims.body_sha256 != hashlib.sha256(body).hexdigest():
        raise HostAuthError("host_token_invalid")


def presented_host(
    headers: Any, store: HostKeyStore | None, *, now: float | None = None
) -> str:
    """The verified host of a request ('' when no host token was sent).

    A token sent to a server without a key store is refused, never ignored."""
    token = headers.get(HOST_TOKEN_HEADER) if headers is not None else None
    if not token:
        return ""
    if store is None:
        raise HostAuthError("host_unenrolled")
    return verify_host_token(str(token), store, now=now).host_id


def host_keys_from_state(state: Any) -> HostKeyStore | None:
    """The site's enrolled host keys, cached on an app state (tests inject
    ``host_key_store``); None without a database, where any presented host
    token is refused ``host_unenrolled``."""
    cached = getattr(state, "host_key_store", None)
    if cached is not None:
        return cached
    pool = getattr(state, "umrs_db_pool", None)
    if pool is None:
        return None
    store = HostKeyStore(pool)
    state.host_key_store = store
    return store


def lease_host(lease: Any) -> str:
    """The host a lease is bound to; '' and ``local`` are the inline host."""
    bound = str(getattr(lease, "host_id", "") or "")
    return bound or INLINE_HOST_ID


def lease_host_refusal(lease: Any, presented: str) -> str:
    """'' when the lease may be used from ``presented`` (see module table)."""
    bound = lease_host(lease)
    if not presented:
        return "" if bound == INLINE_HOST_ID else "host_token_required"
    return "" if presented == bound else HOST_MISMATCH


__all__ = [
    "ACK_STOP_USE",
    "ALREADY_ENROLLED",
    "CLAIM_USE",
    "CLOCK_SKEW_S",
    "FORGET_HOST_SQL",
    "HEARTBEAT_USE",
    "HOST_AUTH_REASONS",
    "HOST_ID",
    "HOST_MISMATCH",
    "HOST_TOKEN_HEADER",
    "MAX_TOKEN_SECONDS",
    "REPORT_USE",
    "WORK_USES",
    "EnrollmentError",
    "HostAuthError",
    "HostClaims",
    "HostKey",
    "HostKeyStore",
    "check_token_body",
    "host_keys_from_state",
    "key_id",
    "lease_host",
    "lease_host_refusal",
    "presented_host",
    "sign_heartbeat_token",
    "sign_host_token",
    "sign_use_token",
    "verify_host_token",
]
