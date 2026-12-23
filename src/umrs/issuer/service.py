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
from .limits import RateLimit
from .provider import LoginSecrets, Provider
from .refusal import Refusal
from .store import Account, Grant, IssuerStore

GRANT_PREFIX = "umrs-grant-"
#: Administrator rights that end this soon are left out of a new token.
_SHORTEST_ADMIN_SEC = 60
#: Logins that may wait for the provider at once. They hold a worker thread
#: each, and exchanges need threads too when the provider hangs.
PROVIDER_CALLS = 10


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
        provider = self._asked_provider()
        login = LoginSecrets(secrets.token_urlsafe(32))
        lifetime = self.config.lifetimes.login_sec
        self._store.add_start(_hash(login.nonce), self._now() + lifetime)
        return {
            "login": login.login,
            "state": login.state,
            "authorize_url": provider.authorize_url(login),
            "expires_in": lifetime,
        }

    def complete(self, login: str, state: str, code: str) -> Login:
        """The code of a login begun here, for a grant."""
        if not self._provider_calls.acquire(blocking=False):
            raise Refusal(
                "provider_unavailable",
                "Too many logins wait for the identity provider; try again",
                detail="busy",
            )
        try:
            return self._complete(login, state, code)
        finally:
            self._provider_calls.release()

    def _complete(self, login: str, state: str, code: str) -> Login:
        """One try per login: it is used up before the provider is asked."""
        provider, login_secrets = self._asked_provider(), LoginSecrets(login)
        if not secrets.compare_digest(login_secrets.state.encode(), state.encode()):
            raise Refusal(
                "not_started", "This answer belongs to another login", detail="state"
            )
        if not self._store.take_start(_hash(login_secrets.nonce), self._now()):
            raise Refusal(
                "not_started",
                "This login is unknown, was used already or took too long",
            )
        proven = provider.proven_login(
            provider.id_token(code, login_secrets), login_secrets, self._now()
        )
        subject, accounts = self._accounts_of_identity(proven.subject)
        grant = Grant(
            username=accounts[0].username,
            subject=subject,
            method="provider",
            second_factor=proven.second_factor,
            proven_at=proven.proven_at,
            expires_at=self._now() + self.config.lifetimes.grant_sec,
        )
        return self._grant(grant, accounts)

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
        if not _one_person(accounts, subject):
            raise Refusal(
                "identity_ambiguous",
                "The user records do not agree on whose login this is; ask an administrator",
                subject=identity,
            )
        enabled = _opened(accounts, subject)
        if not enabled:
            message = "This account is disabled"
            raise Refusal("account_disabled", message, user=accounts[0].username)
        return subject, enabled

    def _grant(
        self, grant: Grant, accounts: list[Account], used_token: str | None = None
    ) -> Login:
        user = grant.username
        self._logins.check(user, user=user)
        admin = any(account.role == "admin" for account in accounts)
        second_factor = self._second_factor(grant, admin)
        raw, now = GRANT_PREFIX + secrets.token_urlsafe(32), self._now()
        if not self._store.add_grant(_hash(raw), grant, now, used_token):
            raise Refusal(
                "old_token_used", "This token was used for a login before", user=user
            )
        emit_security(
            "login.granted",
            actor=user,
            method=grant.method,
            second_factor=second_factor,
            ttl_seconds=int(grant.expires_at - now),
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

    def _live_grant(self, raw: str) -> Grant:
        grant = self._store.grant(_hash(raw))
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
        grant, site = self._live_grant(raw_grant), self._site(site_name)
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
        grant = self._live_grant(raw_grant)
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


def _audit_revoked(username: str, reason: str, count: int) -> None:
    actors = {"logout": username, "administrator": "operator"}
    actor = actors.get(reason, "issuer")
    emit_security(
        "login.revoked", actor=actor, username=username, reason=reason, count=count
    )


def audit_refusal(refusal: Refusal, route: str) -> None:
    known = {"detail": refusal.detail, "site": refusal.site, "subject": refusal.subject}
    emit_security(
        "login.refused",
        actor=refusal.user,
        route=route,
        reason=refusal.name,
        **{field: value for field, value in known.items() if value},
    )
