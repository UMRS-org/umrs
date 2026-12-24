"""An institution for the login issuer's tests: a provider, records, a clock.

``MemoryStore`` keeps what ``IssuerStore`` keeps in Postgres, so the decisions
are tested without a database too. The tests run over both where one is there.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm
from umrs.issuer import keys
from umrs.issuer.config import CONFIG_ENV, IssuerConfig
from umrs.issuer.console import ConsoleCode
from umrs.issuer.store import Account, Grant, SecurityKey

SITES = ("site-a", "site-b")
ISSUER = "https://login.example.org/umrs"
CLIENT = "umrs-test-client"
OLD_SECRET = "older-platform-tokens-of-the-tests-only"

RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
EC_KEY = ec.generate_private_key(ec.SECP256R1())
P384_KEY = ec.generate_private_key(ec.SECP384R1())


class Clock:
    def __init__(self) -> None:
        self.value = float(int(time.time()))

    def __call__(self) -> float:
        return self.value


# ── settings ────────────────────────────────────────────────────────────────


def settings(tmp_path, **changes: Any) -> dict[str, Any]:
    """A complete configuration file; the key files are created on first use."""
    sites = {}
    for name in SITES:
        path = tmp_path / f"{name}.key"
        if not path.exists():
            keys.write_private_key(path, keys.new_key(name))
        sites[name] = {"key_file": str(path), "label": name.upper(), "path": f"/{name}"}
    provider = {
        "issuer": "https://idp.example.org",
        "client_id": CLIENT,
        "authorize_url": "https://idp.example.org/authorize",
        "token_url": "https://idp.example.org/token",
        "keys_url": "https://idp.example.org/keys",
        "redirect_uri": "https://login.example.org/umrs/callback",
        "client_callback": "http://127.0.0.1:18338/callback",
        "accepted_acr": ["urn:example:2fa"],
        "accepted_amr": ["mfa"],
    }
    return {"issuer": ISSUER, "sites": sites, "provider": provider, **changes}


def read_config(tmp_path, document: Any, **env: str) -> IssuerConfig:
    path = tmp_path / "issuer.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document))
    path.chmod(0o640)  # whatever the umask of the machine is
    return IssuerConfig.from_env({CONFIG_ENV: str(path), "JWT_SECRET": OLD_SECRET, **env})


# ── records and the database ────────────────────────────────────────────────


def account(site: str, username: str, **changes: Any) -> Account:
    found = Account(site, username, f"{username}@example.org", "user", False, ("p1", "p2"), "")
    return replace(found, **changes)


@dataclass
class MemoryStore:
    accounts: list[Account] = field(default_factory=list)
    starts: dict[str, float] = field(default_factory=dict)
    grants: dict[str, Grant] = field(default_factory=dict)
    used: set[str] = field(default_factory=set)
    keys: dict[str, SecurityKey] = field(default_factory=dict)
    codes: dict[str, ConsoleCode] = field(default_factory=dict)

    def put(self, *accounts: Account) -> None:
        """Add or replace records."""
        new = {(item.site, item.username) for item in accounts}
        kept = [item for item in self.accounts if (item.site, item.username) not in new]
        self.accounts = [*kept, *accounts]

    def remove(self, username: str) -> None:
        self.accounts = [item for item in self.accounts if item.username != username]

    def stored_text(self) -> str:
        return repr((self.starts, self.grants, self.used, self.keys, self.codes))

    def accounts_of(self, username: str) -> dict[str, Account]:
        return {item.site: item for item in self.accounts if item.username == username}

    def accounts_named(self, identity: str) -> list[Account]:
        names = {
            item.username for item in self.accounts if identity in (item.username, item.subject)
        }
        return [item for item in self.accounts if item.username in names]

    def add_start(self, nonce_hash: str, expires_at: float) -> None:
        self.starts[nonce_hash] = expires_at

    def take_start(self, nonce_hash: str, now: float) -> bool:
        return self.starts.pop(nonce_hash, now) > now

    def add_grant(self, grant_hash, grant, now, used_token=None, used_key=None) -> bool:
        if used_token in self.used or not self._use_key(used_key, now):
            return False
        self.used |= {used_token} - {None}
        self.grants[grant_hash] = replace(grant, created_at=now)
        return True

    def grant(self, grant_hash: str) -> Grant | None:
        return self.grants.get(grant_hash)

    def _end(self, hashes: Sequence[str]) -> int:
        for item in hashes:
            self.grants[item] = replace(self.grants[item], revoked=True)
        return len(hashes)

    def revoke(self, grant_hash: str, _reason: str, _now: float) -> int:
        live = grant_hash in self.grants and not self.grants[grant_hash].revoked
        return self._end([grant_hash]) if live else 0

    # Codes for a site's console.

    def add_code(self, code_hash: str, code: ConsoleCode) -> None:
        self.codes[code_hash] = code

    def take_code(self, code_hash: str) -> ConsoleCode | None:
        return self.codes.pop(code_hash, None)

    def sweep_codes(self, now: float) -> None:
        self.codes = {k: code for k, code in self.codes.items() if code.expires_at > now}

    # Security keys.

    def _use_key(self, used: tuple[str, int] | None, now: float) -> bool:
        if used is None:
            return True
        key, counter = self.keys[used[0]], used[1]
        if key.revoked or not (counter > key.counter or counter == key.counter == 0):
            return False
        self.keys[used[0]] = replace(key, counter=counter, last_used_at=now)
        return True

    def key(self, fingerprint: str) -> SecurityKey | None:
        return self.keys.get(fingerprint)

    def keys_of(self, username: str) -> list[SecurityKey]:
        return [k for k in self.keys.values() if k.username == username and not k.revoked]

    def add_key(self, key: SecurityKey, most: int, now: float) -> str:
        if len(self.keys_of(key.username)) >= most:
            return "full"
        old = self.keys.get(key.fingerprint)
        if old and not old.revoked:
            return "known"
        counter = max(key.counter, old.counter if old else 0)
        self.keys[key.fingerprint] = replace(key, counter=counter, added_at=now)
        return "added"

    def remove_keys(self, username, fingerprint, _reason, now) -> tuple[list[str], int]:
        gone = [k for k in self.keys_of(username) if fingerprint in (None, k.fingerprint)]
        for key in gone:
            self.keys[key.fingerprint] = replace(key, revoked=True)
        ends = [
            name
            for name, grant in self._live(now).items()
            if gone and (grant.username, grant.method) == (username, "security_key")
        ]
        return [key.fingerprint for key in gone], self._end(ends)

    def can_remove_keys(self) -> bool:
        return True

    def sweep_keys(self, now: float) -> list[tuple[str, str]]:
        enabled = {item.username for item in self.accounts if not item.disabled}
        names = {key.username for key in self.keys.values()} - enabled
        return [(name, key) for name in names for key in self.remove_keys(name, None, "", now)[0]]

    def _live(self, now: float) -> dict[str, Grant]:
        return {k: g for k, g in self.grants.items() if not g.revoked and g.expires_at > now}

    def revoke_user(self, username: str, _reason: str, now: float) -> int:
        return self._end([k for k, g in self._live(now).items() if g.username == username])

    def sweep(self, now: float) -> list[str]:
        enabled = {item.username for item in self.accounts if not item.disabled}
        gone = {k: g.username for k, g in self._live(now).items() if g.username not in enabled}
        self._end(list(gone))
        return list(gone.values())


# ── the provider ────────────────────────────────────────────────────────────


def _public(algorithm: Any, key: Any, kid: str, **changes: Any) -> dict[str, Any]:
    return {**json.loads(algorithm.to_jwk(key.public_key())), "kid": kid, **changes}


@dataclass
class FakeProvider:
    """Checks PKCE like a real one; signs whatever claims a test asks for."""

    clock: Clock
    codes: dict[str, tuple[dict[str, str], str]] = field(default_factory=dict)
    requests: list[dict[str, str]] = field(default_factory=list)
    answer: httpx.Response | Exception | None = None
    keys: list[dict[str, Any]] = field(
        default_factory=lambda: [
            _public(RSAAlgorithm, RSA_KEY, "rsa", alg="RS256", use="sig"),
            _public(ECAlgorithm, EC_KEY, "ec"),
            _public(ECAlgorithm, P384_KEY, "p384"),
            _public(RSAAlgorithm, RSA_KEY, "encryption", use="enc"),
        ]
    )

    def claims(self, authorize_url: str, **changes: Any) -> dict[str, Any]:
        asked, now = dict(parse_qsl(urlsplit(authorize_url).query)), int(self.clock())
        claims = {
            "iss": "https://idp.example.org",
            "aud": asked["client_id"],
            "sub": "subject-alice",
            "nonce": asked["nonce"],
            "iat": now,
            "exp": now + 300,
            "auth_time": now,
            "amr": ["pwd"],
            **changes,
        }
        return {name: value for name, value in claims.items() if value is not None}

    def log_in(self, authorize_url: str, *, key=None, alg="RS256", kid="rsa", **changes) -> str:
        """The person logs in; the code their browser brings back."""
        token = jwt.encode(
            self.claims(authorize_url, **changes), key or RSA_KEY, alg, headers={"kid": kid}
        )
        return self.hand_out(authorize_url, token)

    def hand_out(self, authorize_url: str, token: str) -> str:
        code = f"code-{len(self.codes)}"
        self.codes[code] = (dict(parse_qsl(urlsplit(authorize_url).query)), token)
        return code

    def _exchange(self, request: httpx.Request) -> httpx.Response:
        form = {name: values[0] for name, values in parse_qs(request.content.decode()).items()}
        self.requests.append(form)
        if self.answer is not None:
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer
        asked, token = self.codes.pop(form["code"], ({}, ""))
        challenge = _challenge(form["code_verifier"])
        same = asked.get("redirect_uri") == form["redirect_uri"]
        if not same or asked.get("code_challenge") != challenge or form["client_id"] != CLIENT:
            return httpx.Response(400, json={"error": "invalid_grant"})
        return httpx.Response(200, json={"id_token": token, "access_token": "unused"})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._exchange))


def _challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")
