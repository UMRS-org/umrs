"""The issuer's settings: one JSON file named by ``UMRS_ISSUER_CONFIG``.

Nothing is guessed. An unknown name, a wrong type, a value out of range, a key
file others can read, a settings file others can change: each raises
:class:`ConfigError` and the issuer does not start. ``doc/login_issuer.md`` lists the settings.

Secrets are not in the file. The database is named by the usual ``DB_*`` or
``DATABASE_URL`` variables; ``JWT_SECRET`` is read only while older platform
tokens are accepted as proof of login.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from ipaddress import ip_network
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .keys import KeyFileError, SigningKey, read_private_key

CONFIG_ENV = "UMRS_ISSUER_CONFIG"
# The well-known development value, named so that the issuer can refuse it.
KNOWN_DEVELOPMENT_VALUE = "dev-secret-change-in-production"

MODES = ("off", "report", "enforce")
HOUR, DAY = 3600, 86400

# users.venue is VARCHAR(32); a verifier's JWT_SITE_NAME is a comma list.
_SITE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
_SITE_PATH = re.compile(r"/[A-Za-z0-9._/-]*")
#: Where a site's gateway takes the browser back, at the root of its host.
CONSOLE_CALLBACK_PATH = "/auth/web-login/callback"
#: A host with one spelling, so that two can be compared as text: a browser reads
#: others (percent signs, other alphabets, numbers) as a host written differently.
_PLAIN_HOST = re.compile(r"([a-z0-9-]+\.)*[a-z][a-z0-9-]*")
#: Our own callback route under a login path that a client can find: it takes
#: plain segments only, and never the bare origin.
_OWN_CALLBACK = re.compile(
    r"https://[^/]+(/[A-Za-z0-9_~-][A-Za-z0-9._~-]*)+/callback"
)


class ConfigError(ValueError):
    """A setting is wrong. The issuer refuses to start on it."""


@dataclass(frozen=True)
class Site:
    name: str
    key: SigningKey
    #: Published beside ``key`` during a rotation; never signs.
    other_key: SigningKey | None = None
    label: str = ""
    path: str = ""
    #: The one address a login of this site's web console comes back to.
    console_callback: str = ""

    def published_keys(self) -> list[SigningKey]:
        return [self.key] if self.other_key is None else [self.key, self.other_key]


@dataclass(frozen=True)
class SecondFactor:
    """Who has to prove a second factor. ``everyone`` includes administrators."""

    admins: str = "off"
    everyone: str = "off"

    def mode(self, admin: bool) -> str:
        return (
            max(self.admins, self.everyone, key=MODES.index) if admin else self.everyone
        )


@dataclass(frozen=True)
class ProviderSettings:
    issuer: str
    client_id: str
    authorize_url: str
    token_url: str
    keys_url: str
    #: The one address the provider sends the browser to.
    redirect_uri: str
    #: Where our own callback route hands the code to the client, if it is used.
    client_callback: str = ""
    subject_claim: str = "sub"
    max_login_age_sec: int = HOUR
    accepted_acr: tuple[str, ...] = ()
    accepted_amr: tuple[str, ...] = ()
    #: Sent as ``acr_values`` when a second factor is asked for.
    requested_acr: str = ""

    @property
    def login_address(self) -> str:
        """Where clients reach this issuer: our callback route is under it. The
        ``iss`` that names the issuer to a client (after RFC 9207). The setting
        ``issuer`` names it to the sites and may be any text."""
        return self.redirect_uri.removesuffix("/callback")


@dataclass(frozen=True)
class Lifetimes:
    """The defaults are the limits (ADR-137 D-7): a file may only shorten them."""

    site_token_sec: int = HOUR
    grant_sec: int = 7 * DAY
    admin_sec: int = 8 * HOUR
    service_token_days: int = 30
    login_sec: int = 600


@dataclass(frozen=True)
class Limits:
    """Requests per minute, by client address and by account."""

    logins_per_address: int = 30
    logins_per_user: int = 10
    exchanges_per_address: int = 240
    exchanges_per_user: int = 60
    #: Of a console's code. The address is a gateway's, and behind it anybody can
    #: send made-up codes, so that these must not use up everybody's share.
    redemptions_per_address: int = 6000


@dataclass(frozen=True)
class IssuerConfig:
    issuer: str
    sites: dict[str, Site]
    provider: ProviderSettings | None = None
    lifetimes: Lifetimes = field(default_factory=Lifetimes)
    second_factor: SecondFactor = field(default_factory=SecondFactor)
    limits: Limits = field(default_factory=Limits)
    trusted_proxies: tuple[str, ...] = ()
    #: HS256 secret of the older platform tokens; "" when they are not accepted.
    old_token_secret: str = field(default="", repr=False)
    #: A FIDO2 security key with its PIN proves a login (ADR-137 D-11).
    security_keys: bool = False

    @property
    def consoles(self) -> bool:
        """Whether a site's web console logs in here."""
        return any(site.console_callback for site in self.sites.values())

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> IssuerConfig:
        env = os.environ if env is None else env
        path = env.get(CONFIG_ENV, "").strip()
        if not path:
            raise ConfigError(f"{CONFIG_ENV} must name the issuer's configuration file")
        return _parse(_read_json(Path(path)), env)

    def warnings(self) -> list[str]:
        """What is allowed and probably not meant; said by check and serve."""
        checked = self.second_factor.mode(admin=True) != "off"
        if not (checked and self.provider) or self.provider.requested_acr:
            return []
        if not self.provider.accepted_amr:  # only security keys are to prove it
            return []
        return [
            "a second factor is checked, but nothing asks for it: set requested_acr"
        ]


# ── reading the file ────────────────────────────────────────────────────────


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a name appears twice in one object")
    return found


def _read_settings(path: Path) -> bytes:
    """Who can change the file decides which provider is believed."""
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        if info.st_uid not in (0, os.geteuid()):
            raise ConfigError(f"{path} belongs to neither root nor the issuer's user")
        if stat.S_IMODE(info.st_mode) & 0o022:
            raise ConfigError(f"{path} can be changed by other users (chmod go-w)")
        return handle.read()


def _read_json(path: Path) -> object:
    try:
        raw = _read_settings(path)
    except OSError as exc:
        raise ConfigError(f"{path} is unreadable: {exc.strerror}") from exc
    try:
        return json.loads(raw, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError) as exc:
        raise ConfigError(f"{path} is not usable JSON: {exc}") from exc


class _Section:
    """One object of the file. A name nobody asked for is an error, so that a
    misspelt setting cannot silently mean its default."""

    def __init__(self, value: object, where: str = "") -> None:
        if not isinstance(value, dict):
            raise ConfigError(f"{where or 'the file'} must be an object")
        self._values = dict(value)
        self._where = where

    def fail(self, name: str, wanted: str) -> ConfigError:
        return ConfigError(f"{self.label(name)} must be {wanted}")

    def label(self, name: str) -> str:
        return f"{self._where}.{name}" if self._where else name

    def text(self, name: str, default: str | None = None) -> str:
        value = self._values.pop(name, default)
        if value is default and default is not None:
            return default
        if not isinstance(value, str) or not value or value != value.strip():
            raise self.fail(name, "a non-empty text")
        return value

    def choice(self, name: str, choices: tuple[str, ...]) -> str:
        value = self.text(name, choices[0])
        if value not in choices:
            raise self.fail(name, f"one of {', '.join(choices)}")
        return value

    def whole(self, name: str, default: int, low: int, high: int) -> int:
        value = self._values.pop(name, default)
        if type(value) is not int or not low <= value <= high:
            raise self.fail(name, f"a whole number from {low} to {high}")
        return value

    def texts(self, name: str) -> tuple[str, ...]:
        value = self._values.pop(name, [])
        # No blanks: ``acr_values`` joins them with a blank.
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item and not re.search(r"\s", item)
            for item in value
        ):
            raise self.fail(name, "a list of texts without blanks")
        return tuple(value)

    def section(self, name: str) -> _Section | None:
        if name not in self._values:
            return None
        return _Section(self._values.pop(name), self.label(name))

    def items(self) -> list[tuple[str, _Section]]:
        found = [
            (name, _Section(value, self.label(name)))
            for name, value in self._values.items()
        ]
        self._values = {}
        return found

    def done(self) -> None:
        if self._values:
            names = ", ".join(sorted(self.label(name) for name in self._values))
            raise ConfigError(f"unknown setting: {names}")


def _https(section: _Section, name: str, default: str | None = None) -> str:
    url = section.text(name, default)
    if url == default:
        return url
    parts = _split(section, name, url)
    if parts.scheme != "https":
        raise section.fail(name, "an https address")
    return url


def _split(section: _Section, name: str, url: str) -> Any:
    """The parts of an absolute URL without login data, query or fragment."""
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 — raises on a port that is none
    except ValueError as exc:
        raise section.fail(name, "an address") from exc
    odd = (
        parts.username is not None
        or re.search(r"[?#\s]", url)  # an empty query or fragment too
    )
    if odd or not parts.hostname:
        raise section.fail(name, "an address without login data, query or fragment")
    return parts


def _console_callback(section: _Section) -> str:
    url = _https(section, "console_callback", "")
    if url and not (
        urlsplit(url).path == CONSOLE_CALLBACK_PATH and _PLAIN_HOST.fullmatch(_host(url))
    ):
        raise section.fail(
            "console_callback", f"https://<plain host name>{CONSOLE_CALLBACK_PATH}"
        )
    return url


def _is_local(parts: Any) -> bool:
    return parts.scheme == "http" and parts.hostname in (
        "127.0.0.1",
        "::1",
        "localhost",
    )


def _client_callback(section: _Section) -> str:
    """The client's own address on the machine of the browser, or ``""``."""
    url = section.text("client_callback", "")
    if url and not _is_local(_split(section, "client_callback", url)):
        raise section.fail("client_callback", "an http address of the local machine")
    return url


def _redirect_uri(section: _Section) -> str:
    """https, or a local address: then the provider calls the client itself."""
    url = section.text("redirect_uri")
    parts = _split(section, "redirect_uri", url)
    if parts.scheme != "https" and not _is_local(parts):
        raise section.fail(
            "redirect_uri", "an https address or an http one of the local machine"
        )
    return url


# ── the sections ────────────────────────────────────────────────────────────


def _key(section: _Section, name: str, default: str | None = None) -> SigningKey | None:
    path = section.text(name, default)
    if not path:
        return None
    try:
        return read_private_key(Path(path))
    except KeyFileError as exc:
        raise ConfigError(f"{section.label(name)}: {exc}") from exc


def _site(name: str, section: _Section) -> Site:
    if not _SITE_NAME.fullmatch(name):
        raise ConfigError(f"sites: {name!r} is not a site name")
    key = _key(section, "key_file")
    assert key is not None  # key_file has no default
    path = section.text("path", "")
    if path and not _SITE_PATH.fullmatch(path):
        raise section.fail("path", "a path of the login origin")
    site = Site(
        name,
        key,
        _key(section, "other_key_file", ""),
        section.text("label", name),
        path,
        _console_callback(section),
    )
    section.done()
    return site


def _sites(section: _Section | None) -> dict[str, Site]:
    found = (
        {name: _site(name, entry) for name, entry in section.items()} if section else {}
    )
    if not found:
        raise ConfigError("sites must name at least one site")
    keys = [key for site in found.values() for key in site.published_keys()]
    for part in ("kid", "x"):
        if len({key.public_jwk()[part] for key in keys}) != len(keys):
            raise ConfigError(
                f"sites: two keys have the same {part}; each site needs its own"
            )
    return found


def _lifetimes(section: _Section | None) -> Lifetimes:
    """The defaults are also the upper limits."""
    if section is None:
        return Lifetimes()
    top = Lifetimes()
    found = Lifetimes(
        section.whole("site_token_sec", top.site_token_sec, 60, top.site_token_sec),
        section.whole("grant_sec", top.grant_sec, 60, top.grant_sec),
        section.whole("admin_sec", top.admin_sec, 60, top.admin_sec),
        section.whole(
            "service_token_days", top.service_token_days, 1, top.service_token_days
        ),
        section.whole("login_sec", top.login_sec, 60, top.login_sec),
    )
    section.done()
    return found


def _limits(section: _Section | None) -> Limits:
    if section is None:
        return Limits()
    names = (
        "logins_per_address",
        "logins_per_user",
        "exchanges_per_address",
        "exchanges_per_user",
        "redemptions_per_address",
    )
    found = Limits(
        *(section.whole(name, getattr(Limits, name), 1, 100_000) for name in names)
    )
    section.done()
    return found


def _second_factor(section: _Section | None) -> SecondFactor:
    if section is None:
        return SecondFactor()
    found = SecondFactor(
        section.choice("admins", MODES), section.choice("everyone", MODES)
    )
    section.done()
    return found


def _provider(
    section: _Section | None, second_factor: SecondFactor, security_keys: bool
) -> ProviderSettings | None:
    if section is None:
        return None
    acr, amr = section.texts("accepted_acr"), section.texts("accepted_amr")
    requested = section.texts("requested_acr") or acr
    asked = second_factor.mode(admin=True) != "off"
    if asked and not (acr or amr or security_keys):
        raise ConfigError(
            "second_factor needs provider.accepted_acr, provider.accepted_amr or security_keys"
        )
    found = ProviderSettings(
        issuer=_https(section, "issuer"),
        client_id=section.text("client_id"),
        authorize_url=_https(section, "authorize_url"),
        token_url=_https(section, "token_url"),
        keys_url=_https(section, "keys_url"),
        redirect_uri=_redirect_uri(section),
        client_callback=_client_callback(section),
        subject_claim=section.text("subject_claim", "sub"),
        max_login_age_sec=section.whole("max_login_age_sec", HOUR, 60, DAY),
        accepted_acr=acr,
        accepted_amr=amr,
        requested_acr=" ".join(requested) if asked else "",
    )
    section.done()
    _check_client_callback(found)
    return found


def _check_client_callback(provider: ProviderSettings) -> None:
    """Our callback route tells the client which issuer answers. The client
    compares that with the address it began at, so it has to be the same one."""
    if provider.client_callback and not _OWN_CALLBACK.fullmatch(provider.redirect_uri):
        raise ConfigError(
            "provider.client_callback needs a provider.redirect_uri that is this "
            "issuer's own https address <login path>/callback"
        )


def _old_token_secret(mode: str, env: Mapping[str, str]) -> str:
    if mode == "off":
        return ""
    secret = env.get("JWT_SECRET", "")
    if secret in ("", KNOWN_DEVELOPMENT_VALUE):
        raise ConfigError("old_tokens needs the deployment's JWT_SECRET")
    return secret


def _trusted_proxies(section: _Section) -> tuple[str, ...]:
    addresses = section.texts("trusted_proxies")
    try:
        for address in addresses:
            ip_network(address)
    except ValueError as exc:
        raise section.fail(
            "trusted_proxies", "a list of addresses or networks"
        ) from exc
    return addresses


def _security_keys(root: _Section, issuer: str) -> bool:
    if root.choice("security_keys", ("off", "accept")) == "off":
        return False
    if not re.fullmatch(r"[\x21-\x7e]+", issuer):
        raise root.fail("issuer", "ASCII without blanks: security keys sign it")
    return True


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").rstrip(".")


def _check_console_hosts(config: IssuerConfig) -> None:
    """A page can read the address of another page of its host, and in it the
    code for another site. So a host is one site's only. The login path's host
    counts as everybody's: the sites' ``path`` is there."""
    if len(config.sites) == 1 or config.provider is None:
        return
    login_host = _host(config.provider.redirect_uri)
    if not _PLAIN_HOST.fullmatch(login_host):
        raise ConfigError(
            "console_callback needs a provider.redirect_uri whose host is a plain name "
            "of letters, digits, dots and hyphens"
        )
    taken = {login_host: "the login path"}
    for site in config.sites.values():
        host = _host(site.console_callback)
        if host in taken:
            raise ConfigError(
                f"sites.{site.name}.console_callback needs a host of its own: "
                f"{host} is also that of {taken[host]}"
            )
        if host:
            taken[host] = f"site {site.name}"


def _check_consoles(config: IssuerConfig) -> None:
    """A browser logs in at the provider and comes back through our own route."""
    if not config.consoles:
        return
    address = config.provider.redirect_uri if config.provider else ""
    if not re.fullmatch(r"https://.+/callback", address):
        raise ConfigError(
            "console_callback needs a provider whose redirect_uri is this issuer's "
            "own https address <login path>/callback"
        )
    _check_console_hosts(config)


def _parse(document: object, env: Mapping[str, str]) -> IssuerConfig:
    root = _Section(document)
    issuer = root.text("issuer")
    security_keys = _security_keys(root, issuer)
    second_factor = _second_factor(root.section("second_factor"))
    config = IssuerConfig(
        issuer=issuer,
        sites=_sites(root.section("sites")),
        provider=_provider(root.section("provider"), second_factor, security_keys),
        lifetimes=_lifetimes(root.section("lifetimes")),
        second_factor=second_factor,
        limits=_limits(root.section("limits")),
        trusted_proxies=_trusted_proxies(root),
        old_token_secret=_old_token_secret(
            root.choice("old_tokens", ("off", "accept")), env
        ),
        security_keys=security_keys,
    )
    root.done()
    _check_consoles(config)
    if not (config.provider or config.old_token_secret or security_keys):
        raise ConfigError(
            "nobody could log in: set provider, or old_tokens or security_keys to accept"
        )
    return config
