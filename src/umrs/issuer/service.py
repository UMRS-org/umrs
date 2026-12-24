"""What the issuer decides (ADR-137): who logged in, and what a site gets.

Nothing here knows HTTP. A refusal is a :class:`~.refusal.Refusal`; every
decision, either way, is one ``login.*`` audit row, which never holds a token,
a grant, a nonce or a code.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import jwt

from umrs.audit.security_events import emit_security
from umrs.shared.site_tokens import is_site_token

from .config import DAY, IssuerConfig, Site
from .console import CODE_SEC, ConsoleCode, ConsoleLogin
from .limits import RateLimit
from .provider import LoginSecrets, Provider
from .refusal import Refusal
from .security_key import (
    Proof,
    check_signature,
    enrolment_text,
    login_text,
    read_public_key,
)
from .store import Account, Grant, IssuerStore, SecurityKey

GRANT_PREFIX = "umrs-grant-"
#: Administrator rights that end this soon are left out of a new token.
_SHORTEST_ADMIN_SEC = 60
#: Logins that may wait for the provider at once. They hold a worker thread
#: each, and exchanges need threads too when the provider hangs.
PROVIDER_CALLS = 10
#: Time to find the security key, touch it and type its PIN.
KEY_CHALLENGE_SEC = 300
#: Keys can be added and removed this long after the second factor was proven.
KEY_CHANGE_SEC = 900
#: Security keys of one account at a time.
MOST_KEYS = 5


@dataclass(frozen=True)
class Login:
    """A completed login. ``grant`` is the one copy there is."""

    grant: str
    username: str
    second_factor: bool
    expires_at: int


@dataclass(frozen=True)
class SiteToken:
    token: str
    site: str
    username: str
    roles: list[str]
    expires_at: int


def _hash(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _project_claims(account: Account) -> dict[str, Any]:
    """As in the tokens the sites read today."""
    claims: dict[str, Any] = {}
    if account.projects:
        claims["project_id"] = account.projects[0]
    if len(account.projects) > 1:
        claims["project_memberships"] = list(account.projects)
    return claims


def _one_person(accounts: list[Account], subject: str) -> bool:
    """One username, and one provider subject among all that are named."""
    subjects = {subject, *(account.subject for account in accounts)} - {""}
    return len({account.username for account in accounts}) <= 1 and len(subjects) <= 1


def _opens(account: Account, records: list[Account], subject: str) -> bool:
    """Whether a login opens ``account``, one of the ``records`` of its name.

    The provider proves a ``subject``: the record itself has to name it. A
    link at another site does not help, because the same name there can be
    somebody else. A record that names nobody is opened by a subject equal to
    the username. ``""`` is a login by an older token, which proved the
    username. Either way no record may name another subject.
    """
    if subject and account.subject:
        return account.subject == subject
    named = account.username == subject or not subject
    return named and _one_person(records, subject)


def _opened(accounts: list[Account], subject: str) -> list[Account]:
    return [
        account
        for account in accounts
        if not account.disabled and _opens(account, accounts, subject)
    ]


#: How an account that gives no token is refused, by its state.
_NO_TOKEN = {
    "absent": (
        "account_absent",
        "You have no account at this site; ask its administrator",
    ),
    "disabled": ("account_disabled", "Your account at this site is disabled"),
    "not_linked": (
        "identity_ambiguous",
        "This site's account of your name is not linked to your login; ask its administrator",
    ),
}


def _state(site: str, records: dict[str, Account], subject: str | None) -> str:
    """The word for clients: ``enabled`` or a key of ``_NO_TOKEN``. ``records``
    are those of one username, by site."""
    account = records.get(site)
    if account is None:
        return "absent"
    if subject is not None and not _opens(account, [*records.values()], subject):
        return "not_linked"
    return "disabled" if account.disabled else "enabled"


def _subject_for_key(username: str, records: list[Account]) -> str:
    """Whose a key is that the operator adds: the subject the records name, or
    ``""`` when none does. A disabled record counts when it names somebody.
    A subject equal to the username opens the unlinked records too (`_opens`)."""
    subjects = {
        record.subject for record in records if record.subject or not record.disabled
    }
    if username in subjects:
        subjects.discard("")
    if len(subjects) > 1:
        raise Refusal(
            "identity_ambiguous",
            f"The records of {username} are not all linked to one login, so the key "
            "could open an account of somebody else; link or unlink them first",
            user=username,
        )
    return min(subjects, default="")


class Issuer:
    def __init__(
        self,
        config: IssuerConfig,
        store: IssuerStore,
        provider: Provider | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self._store = store
        self._now = clock
        self._provider = provider
        if provider is None and config.provider is not None:
            self._provider = Provider(config.provider)
        self._provider_calls = threading.BoundedSemaphore(PROVIDER_CALLS)
        self._logins = RateLimit(config.limits.logins_per_user, clock)
        self._exchanges = RateLimit(config.limits.exchanges_per_user, clock)

    # ── login at the provider ───────────────────────────────────────────────

    def _asked_provider(self) -> Provider:
        if self._provider is None:
            raise Refusal("method_off", "This issuer has no identity provider")
        return self._provider

    def start(self) -> dict[str, Any]:
        login = LoginSecrets(secrets.token_urlsafe(32))
        return {
            "login": login.login,
            "state": login.state,
            "authorize_url": self._begin(login),
            "expires_in": self.config.lifetimes.login_sec,
        }

    def _begin(self, login: LoginSecrets) -> str:
        """The provider's address for this login."""
        provider = self._asked_provider()
        expires_at = self._now() + self.config.lifetimes.login_sec
        self._store.add_start(_hash(login.begun), expires_at)
        return provider.authorize_url(login)

    def complete(self, login: str, state: str, code: str) -> Login:
        """The code of a login begun here, for a grant."""
        lifetime = self.config.lifetimes.grant_sec
        return self._at_provider(LoginSecrets(login), state, code, lifetime)

    def _at_provider(
        self, login: LoginSecrets, state: str, code: str, lifetime: int
    ) -> Login:
        if not self._provider_calls.acquire(blocking=False):
            raise Refusal(
                "provider_unavailable",
                "Too many logins wait for the identity provider; try again",
                detail="busy",
            )
        try:
            return self._complete(login, state, code, lifetime)
        finally:
            self._provider_calls.release()

    def _complete(
        self, login: LoginSecrets, state: str, code: str, lifetime: int
    ) -> Login:
        """One try per login: it is used up before the provider is asked."""
        provider = self._asked_provider()
        if not secrets.compare_digest(login.state.encode(), state.encode()):
            raise Refusal(
                "not_started", "This answer belongs to another login", detail="state"
            )
        if not self._store.take_start(_hash(login.begun), self._now()):
            raise Refusal(
                "not_started",
                "This login is unknown, was used already or took too long",
            )
        proven = provider.proven_login(
            provider.id_token(code, login), login, self._now()
        )
        subject, accounts = self._accounts_of_identity(proven.subject)
        grant = Grant(
            username=accounts[0].username,
            subject=subject,
            method="provider",
            second_factor=proven.second_factor,
            proven_at=proven.proven_at,
            expires_at=self._now() + lifetime,
        )
        return self._grant(grant, accounts)

    # ── login of a browser at a site's console ──────────────────────────────

    def _console(self, name: str) -> Site:
        site = self._site(name)
        if not site.console_callback:
            message = "The web console of this site does not log in here"
            raise Refusal("method_off", message, site=site.name)
        return site

    def start_console(
        self, site: str, state: str, challenge: str
    ) -> tuple[ConsoleLogin, str]:
        """What the browser keeps, and the provider's address."""
        name = self._console(site).name
        login = ConsoleLogin(secrets.token_urlsafe(32), name, state, challenge)
        return login, self._begin(login)

    def complete_console(self, login: ConsoleLogin, state: str, code: str) -> str:
        """The provider's code, for a code that this site can redeem once.
        Nobody keeps the grant: it ends with the site's token."""
        site, lifetimes = self._console(login.site), self.config.lifetimes
        lifetime = min(lifetimes.grant_sec, lifetimes.site_token_sec + CODE_SEC)
        grant = self._at_provider(login, state, code, lifetime).grant
        raw = secrets.token_urlsafe(32)
        made_for = (site.name, site.console_callback, login.challenge_of_site)
        self._store.add_code(
            _hash(raw), ConsoleCode(_hash(grant), *made_for, self._now() + CODE_SEC)
        )
        return raw

    def redeem_code(
        self, site: str, callback: str, code: str, verifier: str
    ) -> SiteToken:
        """One try per code, also for a request that must not have it."""
        found = self._store.take_code(_hash(code))
        why = found.misused(site, callback, verifier, self._now()) if found else "code"
        if found is None or why:
            raise Refusal(
                "not_started",
                "This code is unknown, was used already or is not for this request",
                detail=why,
            )
        return self._token_for(self._live_grant(found.grant_hash), self._site(site))

    # ── login with an older platform token ──────────────────────────────────

    def accept_old_token(self, token: str) -> Login:
        """Once per token, and never beyond its own expiry (D-17). It proves
        its ``sub`` only: roles and projects come from the records."""
        if not self.config.old_token_secret:
            raise Refusal(
                "method_off", "This issuer does not accept older platform tokens"
            )
        claims, now = self._old_claims(token), self._now()
        subject, accounts = self._accounts_of_identity(claims["sub"], by_name=True)
        grant = Grant(
            username=accounts[0].username,
            subject=subject,
            method="old_token",
            second_factor=False,
            proven_at=now,
            expires_at=min(now + self.config.lifetimes.grant_sec, int(claims["exp"])),
        )
        # The signed part has one spelling; the signature could have several.
        return self._grant(grant, accounts, used_token=_hash(token.rpartition(".")[0]))

    def _old_claims(self, token: str) -> dict[str, Any]:
        options: Any = {
            "require": ["exp", "sub"],
            "verify_aud": False,
            "verify_iss": False,
        }
        try:
            if is_site_token(token):
                raise jwt.InvalidTokenError("a site token is no proof of login")
            claims = jwt.decode(
                token,
                self.config.old_token_secret,
                algorithms=["HS256"],
                options=options,
            )
            if not claims["sub"]:  # "" would name every record without a link
                raise jwt.InvalidTokenError("it names nobody")
            return claims
        except jwt.PyJWTError as exc:
            raise Refusal(
                "old_token_refused",
                "The token is not a valid platform token",
                detail="expired"
                if isinstance(exc, jwt.ExpiredSignatureError)
                else "invalid",
            ) from exc

    # ── login with a security key ───────────────────────────────────────────

    def _asked_keys(self) -> None:
        if not self.config.security_keys:
            raise Refusal("method_off", "This issuer does not accept security keys")

    def _challenge(self, text: Callable[[str], bytes]) -> dict[str, Any]:
        """Stored is the hash of the whole text to sign, so a challenge is good
        for its one purpose, issuer and account."""
        challenge = secrets.token_urlsafe(32)
        lifetime = min(KEY_CHALLENGE_SEC, self.config.lifetimes.login_sec)
        signed = sha256(text(challenge)).hexdigest()
        self._store.add_start(signed, self._now() + lifetime)
        return {"challenge": challenge, "expires_in": lifetime}

    def _answered(self, text: bytes, signature: str) -> Proof:
        """One try per challenge: it is used up before the signature is read."""
        if not self._store.take_start(sha256(text).hexdigest(), self._now()):
            raise Refusal(
                "not_started",
                "This challenge is unknown, was used already or took too long",
            )
        return check_signature(signature, text)

    def _login_text(self, challenge: str) -> bytes:
        return login_text(self.config.issuer, challenge)

    def start_key_login(self) -> dict[str, Any]:
        """The same for everybody: it does not ask who logs in."""
        self._asked_keys()
        return self._challenge(self._login_text)

    def complete_key_login(self, challenge: str, signature: str) -> Login:
        """The key's signature, for a grant with a proven second factor. Who it
        is follows from the key, and is looked up after the signature."""
        self._asked_keys()
        proof = self._answered(self._login_text(challenge), signature)
        key = self._store.key(proof.fingerprint)
        if key is None or key.revoked:
            raise Refusal(
                "key_unknown",
                "This security key is not enrolled",
                detail="removed" if key else "unknown",
                user=key.username if key else "",
                key=proof.fingerprint,
            )
        accounts, now = self._accounts_of_key(key), self._now()
        grant = Grant(
            username=key.username,
            subject=key.subject,
            method="security_key",
            second_factor=True,
            proven_at=now,
            expires_at=now + self.config.lifetimes.grant_sec,
        )
        return self._grant(grant, accounts, used_key=proof)

    # ── the security keys of an account ─────────────────────────────────────

    def _accounts_of_key(self, key: SecurityKey) -> list[Account]:
        """The enabled records it opens. A key added while no record was linked
        does not say whose it is once one names somebody by another word."""
        records = self._store.accounts_of(key.username).values()
        named = {record.subject for record in records} - {"", key.username}
        if named and not key.subject:
            raise Refusal(
                "identity_ambiguous",
                "The account was linked to a login after this security key was "
                "added; the key has to be added again",
                user=key.username,
                key=key.fingerprint,
            )
        return self._accounts_of_user(key.username, key.subject)

    def _person(self, raw_grant: str) -> Grant:
        """The grant, if it still opens one of the person's records."""
        self._asked_keys()
        grant = self._live_grant(_hash(raw_grant))
        self._accounts_of_user(grant.username, grant.subject)
        return grant

    def _may_change_keys(self, raw_grant: str) -> Grant:
        """A key counts as a second factor, so only a login that proved one,
        just now, can add or remove it: whatever ``second_factor`` says."""
        grant = self._person(raw_grant)
        if not grant.second_factor:
            raise Refusal(
                "second_factor_required",
                "Log in with a second factor to add or remove a security key, "
                "or ask an administrator to do it",
                user=grant.username,
            )
        if grant.proven_at + KEY_CHANGE_SEC <= self._now():
            raise Refusal(
                "login_too_old",
                "Log in again to add or remove a security key; if you are still "
                "logged in at the identity provider, log out there first",
                user=grant.username,
            )
        return grant

    def _enrolment_text(self, username: str, challenge: str) -> bytes:
        return enrolment_text(self.config.issuer, username, challenge)

    def start_key_enrolment(self, raw_grant: str) -> dict[str, Any]:
        user = self._may_change_keys(raw_grant).username
        return {
            "username": user,
            **self._challenge(lambda text: self._enrolment_text(user, text)),
        }

    def add_key(self, raw_grant: str, challenge: str, signature: str) -> str:
        """The new key has to sign too: with its PIN, and by who holds it."""
        grant = self._may_change_keys(raw_grant)
        text = self._enrolment_text(grant.username, challenge)
        proof = self._answered(text, signature)
        self._add_key(
            SecurityKey(
                fingerprint=proof.fingerprint,
                username=grant.username,
                subject=grant.subject,
                counter=proof.counter,
                added_by="person",
            )
        )
        return proof.fingerprint

    def add_key_of(self, username: str, public_key: str) -> str:
        """The operator's command: who the key belongs to is the operator's word."""
        self._asked_keys()
        fingerprint = read_public_key(public_key).fingerprint
        records = [*self._store.accounts_of(username).values()]
        subject = _subject_for_key(username, records)
        self._accounts_of_user(username, subject)  # refuses without an enabled one
        self._add_key(SecurityKey(fingerprint, username, subject, 0, "operator"))
        return fingerprint

    def enabled_sites(self, username: str) -> list[str]:
        """Where a key the operator has just added opens the account: its
        enabled records all name one login, or none does."""
        records = self._store.accounts_of(username).values()
        return sorted(record.site for record in records if not record.disabled)

    def _add_key(self, key: SecurityKey) -> None:
        user, shown = key.username, key.fingerprint
        outcome = self._store.add_key(key, MOST_KEYS, self._now())
        if outcome == "full":
            message = f"An account has at most {MOST_KEYS} security keys; remove one"
            raise Refusal("key_limit", message, user=user, key=shown)
        if outcome == "known":
            message = "This security key is enrolled already"
            raise Refusal("key_known", message, user=user, key=shown)
        emit_security(
            "login.key_added",
            actor=user if key.added_by == "person" else "operator",
            username=user,
            key=shown,
        )

    def keys(self, raw_grant: str) -> list[SecurityKey]:
        return self._store.keys_of(self._person(raw_grant).username)

    def keys_of(self, username: str) -> list[SecurityKey]:
        return self._store.keys_of(username)

    def remove_key(self, raw_grant: str, key: str) -> int:
        """One of the person's own keys. How many logins ended with it."""
        user = self._may_change_keys(raw_grant).username
        return self._remove_keys(user, key, "person")[1]

    def remove_keys_of(self, username: str, key: str | None) -> int:
        """One key of the account, or all of them with None. How many were removed."""
        return len(self._remove_keys(username, key, "operator")[0])

    def _remove_keys(
        self, user: str, key: str | None, reason: str
    ) -> tuple[list[str], int]:
        removed, ended = self._store.remove_keys(user, key, reason, self._now())
        if key is not None and not removed:
            message = "The account has no such security key"
            raise Refusal("key_unknown", message, user=user)
        actor = user if reason == "person" else "operator"
        for fingerprint in removed:
            _audit_key_removed(actor, user, fingerprint, reason)
        if ended:
            _audit_revoked(user, "key_removed", ended)
        return removed, ended

    # ── who it is ───────────────────────────────────────────────────────────

    def _accounts_of_identity(
        self, identity: str, *, by_name: bool = False
    ) -> tuple[str, list[Account]]:
        """The proven subject and the enabled records it opens, at least one.
        ``by_name``: ``identity`` may be a username; then the subject is ``""``."""
        accounts = self._store.accounts_named(identity)
        if not accounts:
            message = "No UMRS account belongs to this login"
            raise Refusal("identity_unknown", message, subject=identity)
        is_name = any(account.username == identity for account in accounts)
        subject = "" if by_name and is_name else identity
        return subject, self._enabled(accounts, subject, identity)

    def _enabled(
        self, accounts: list[Account], subject: str, identity: str
    ) -> list[Account]:
        """Those of ``accounts``, the records of one name, that the login opens."""
        if not _one_person(accounts, subject):
            raise Refusal(
                "identity_ambiguous",
                "The user records do not agree on whose login this is; ask an administrator",
                subject=identity,
            )
        if not any(_opens(account, accounts, subject) for account in accounts):
            message = "The account is not linked to this login any more"
            raise Refusal(
                "identity_ambiguous",
                message,
                user=accounts[0].username,
                subject=subject,
            )
        enabled = _opened(accounts, subject)
        if not enabled:
            message = "This account is disabled"
            raise Refusal("account_disabled", message, user=accounts[0].username)
        return enabled

    def _accounts_of_user(self, username: str, subject: str) -> list[Account]:
        """The enabled records that a proof for this name and subject opens."""
        accounts = [*self._store.accounts_of(username).values()]
        if not accounts:
            message = "No UMRS account belongs to this login"
            raise Refusal("identity_unknown", message, user=username)
        return self._enabled(accounts, subject, subject or username)

    def _grant(
        self,
        grant: Grant,
        accounts: list[Account],
        used_token: str | None = None,
        used_key: Proof | None = None,
    ) -> Login:
        user = grant.username
        self._logins.check(user, user=user)
        admin = any(account.role == "admin" for account in accounts)
        second_factor = self._second_factor(grant, admin)
        raw, now = GRANT_PREFIX + secrets.token_urlsafe(32), self._now()
        key = (used_key.fingerprint, used_key.counter) if used_key else None
        if not self._store.add_grant(_hash(raw), grant, now, used_token, key):
            raise _used_before(user, used_key)
        emit_security(
            "login.granted",
            actor=user,
            method=grant.method,
            second_factor=second_factor,
            ttl_seconds=int(grant.expires_at - now),
            **({"key": used_key.fingerprint} if used_key else {}),
        )
        return Login(raw, user, grant.second_factor, int(grant.expires_at))

    def _second_factor(self, grant: Grant, admin: bool, site: str = "") -> str:
        """``proven``, ``not_asked`` or ``missing``; refused when enforced."""
        if grant.second_factor:
            return "proven"
        mode = self.config.second_factor.mode(admin)
        if mode == "enforce":
            raise Refusal(
                "second_factor_required",
                "This account has to log in with a second factor",
                user=grant.username,
                site=site,
            )
        return "missing" if mode == "report" else "not_asked"

    # ── a grant for a site token ────────────────────────────────────────────

    def _live_grant(self, grant_hash: str) -> Grant:
        grant = self._store.grant(grant_hash)
        if grant is None:
            raise Refusal("grant_unknown", "This login is not known here; log in again")
        user = grant.username
        if grant.revoked:
            raise Refusal(
                "grant_revoked", "This login was ended; log in again", user=user
            )
        if grant.expires_at - self._now() < 1:
            raise Refusal(
                "grant_expired", "This login has expired; log in again", user=user
            )
        self._exchanges.check(user, user=user)
        return grant

    def _site(self, name: str) -> Site:
        site = self.config.sites.get(name)
        if site is None:
            raise Refusal("site_unknown", "There is no such site")
        return site

    def _account(self, username: str, site: str, subject: str | None) -> Account:
        """The enabled record of the target site; the others do not help.
        ``subject`` is that of the login, None when the operator asks."""
        records = self._store.accounts_of(username)
        account, state = records.get(site), _state(site, records, subject)
        if account is None or state != "enabled":
            code, message = _NO_TOKEN[state]
            raise Refusal(code, message, user=username, site=site)
        return account

    def exchange(self, raw_grant: str, site_name: str) -> SiteToken:
        grant = self._live_grant(_hash(raw_grant))
        return self._token_for(grant, self._site(site_name))

    def _token_for(self, grant: Grant, site: Site) -> SiteToken:
        account = self._account(grant.username, site.name, grant.subject)
        second_factor = self._second_factor(grant, account.role == "admin", site.name)
        now = self._now()
        ends = min(now + self.config.lifetimes.site_token_sec, grant.expires_at)
        admin_ends = grant.proven_at + self.config.lifetimes.admin_sec
        admin = account.role == "admin" and admin_ends - now >= _SHORTEST_ADMIN_SEC
        if admin:
            ends = min(ends, admin_ends)
        token, claims = self._sign(site, account, admin, int(now), int(ends))
        emit_security(
            "login.site_token",
            actor=account.username,
            site=site.name,
            jti=claims["jti"],
            admin=admin,
            second_factor=second_factor,
            ttl_seconds=claims["exp"] - claims["iat"],
        )
        return SiteToken(
            token, site.name, account.username, claims["roles"], claims["exp"]
        )

    def _sign(
        self, site: Site, account: Account, admin: bool, issued: int, expires: int
    ) -> tuple[str, dict[str, Any]]:
        role = "user" if account.role == "admin" and not admin else account.role
        claims: dict[str, Any] = {
            "iss": self.config.issuer,
            "aud": site.name,
            "sub": account.username,
            "iat": issued,
            "exp": expires,
            "jti": secrets.token_hex(16),
            "roles": [role],
            **_project_claims(account),
        }
        if account.email:
            claims["email"] = account.email
        return site.key.sign(claims), claims

    def sites(self, raw_grant: str) -> list[dict[str, str]]:
        """Every site, with the state of this person's account there."""
        grant = self._live_grant(_hash(raw_grant))
        records = self._store.accounts_of(grant.username)
        return [
            {
                "name": site.name,
                "label": site.label,
                "path": site.path,
                "account": _state(site.name, records, grant.subject),
            }
            for site in self.config.sites.values()
        ]

    # ── the end of a grant ──────────────────────────────────────────────────

    def logout(self, raw_grant: str) -> bool:
        """Whether a live login ended now. An expired one may be ended too."""
        grant_hash = _hash(raw_grant)
        grant = self._store.grant(grant_hash)
        if grant is None or not self._store.revoke(grant_hash, "logout", self._now()):
            return False
        _audit_revoked(grant.username, "logout", 1)
        return True

    def revoke_user(self, username: str) -> int:
        count = self._store.revoke_user(username, "administrator", self._now())
        _audit_revoked(username, "administrator", count)
        return count

    def sweep(self) -> None:
        """End the grants of disabled and deleted accounts; clean up."""
        for username, count in Counter(self._store.sweep(self._now())).items():
            _audit_revoked(username, "account_disabled", count)
        if self.config.consoles:
            self._store.sweep_codes(self._now())
        # Also while they are not accepted: a key must not outlive its account.
        if self._store.can_remove_keys():
            for username, key in self._store.sweep_keys(self._now()):
                _audit_key_removed("issuer", username, key, "account_disabled")

    # ── service tokens ──────────────────────────────────────────────────────

    def service_token(
        self, username: str, site_name: str, days: int, *, admin: bool = False
    ) -> SiteToken:
        """A longer token for a program at one site. Only the operator's
        command calls this; no HTTP route does."""
        most = self.config.lifetimes.service_token_days
        if not 1 <= days <= most:
            raise Refusal("bad_request", f"A service token lasts 1 to {most} days")
        site = self._site(site_name)
        account = self._account(username, site.name, None)
        if admin and account.role != "admin":
            message = "The record at this site is not an administrator's"
            raise Refusal("bad_request", message, user=username, site=site.name)
        now = int(self._now())
        token, claims = self._sign(site, account, admin, now, now + days * DAY)
        emit_security(
            "login.service_token",
            actor="operator",
            username=username,
            site=site.name,
            jti=claims["jti"],
            admin=admin,
            days=days,
        )
        return SiteToken(token, site.name, username, claims["roles"], claims["exp"])


def _used_before(user: str, key: Proof | None) -> Refusal:
    if key is None:
        message = "This token was used for a login before"
        return Refusal("old_token_used", message, user=user)
    return Refusal(
        "key_refused",
        "This is not the newest signature of the security key; log in again",
        detail="counter",
        user=user,
        key=key.fingerprint,
    )


def _audit_key_removed(actor: str, username: str, key: str, reason: str) -> None:
    emit_security(
        "login.key_removed", actor=actor, username=username, key=key, reason=reason
    )


def _audit_revoked(username: str, reason: str, count: int) -> None:
    actors = {"logout": username, "administrator": "operator"}
    actor = actors.get(reason, "issuer")
    emit_security(
        "login.revoked", actor=actor, username=username, reason=reason, count=count
    )


def audit_refusal(refusal: Refusal, route: str) -> None:
    known = {
        name: getattr(refusal, name) for name in ("detail", "site", "subject", "key")
    }
    emit_security(
        "login.refused",
        actor=refusal.user,
        route=route,
        reason=refusal.name,
        **{field: value for field, value in known.items() if value},
    )
