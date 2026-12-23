"""The rules a data source must pass before it is stored (``/umrs/sources``).

* **The create body is read here, not by the framework.** It may carry a
  credential, and a framework validation answer echoes the rejected input.
  :func:`parse_create` answers a malformed body with the field, the kind of
  problem and a fixed sentence: never a value.
* **Where a source points** (:func:`source_location`): an ``https`` URL with
  no user name, password, query or fragment; a host written in lower case
  (a name or an IP literal) and an optional port; a path and a root with no
  ``.`` or ``..`` segment. Nothing is resolved or contacted.
* **Which lane it gets** (:func:`resolve_lane`): the server lane only when
  the site's ``sources`` setting lists the kind and the exact host and port.
  Without the setting the server lane is off; each refusal has a name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from umrs.orchestrator.site_config import get_site_config
from umrs.orchestrator.site_sources import SOURCE_KINDS, host_port_key
from umrs.sources.records import LANE_CLIENT, LANE_SERVER

from ._intake_record import ORIGIN_KIND_PATTERN, remote_path_problem
from .typed_errors import PlatformError, raise_typed

#: A create body is a few short fields; anything larger is not one.
MAX_BODY_BYTES = 64 * 1024
MAX_CREDENTIAL_CHARS = 4096
NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$"
_SCHEME = "https://"


def _has_control(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


class SourceCredential(BaseModel):
    """What the remote asks for: a user name with a password (or an app
    password), or a token. Sealed at create and never returned."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    username: str | None = Field(default=None, min_length=1, max_length=256)
    password: SecretStr | None = Field(
        default=None, min_length=1, max_length=MAX_CREDENTIAL_CHARS
    )
    token: SecretStr | None = Field(
        default=None, min_length=1, max_length=MAX_CREDENTIAL_CHARS
    )

    @model_validator(mode="after")
    def _one_kind(self) -> SourceCredential:
        if (self.password is None) == (self.token is None):
            raise ValueError("give a password (with a username) or a token, not both")
        if self.password is not None and self.username is None:
            raise ValueError("a password needs a username")
        if any(_has_control(value) for value in self.fields().values()):
            raise ValueError("a credential field contains a control character")
        return self

    def fields(self) -> dict[str, str]:
        """The plaintext fields, for sealing only."""
        secrets = {"password": self.password, "token": self.token}
        out = {
            name: value.get_secret_value()
            for name, value in secrets.items()
            if value is not None
        }
        if self.username is not None:
            out["username"] = self.username
        return out


class CreateSource(BaseModel):
    """``POST /umrs/sources`` body."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str = Field(..., pattern=NAME_PATTERN)
    kind: str = Field(..., min_length=1, max_length=64, pattern=ORIGIN_KIND_PATTERN)
    scope: Literal["user", "project"] = "user"
    base_url: str = Field(..., min_length=1, max_length=2048)
    root_path: str = Field(default="/", min_length=1, max_length=1024)
    lane: Literal["server", "client"] | None = None
    credential: SourceCredential | None = None


def _bad_request(message: str) -> None:
    raise_typed(PlatformError.sources("bad_request", message))


def _problem(err: Any) -> dict[str, Any]:
    out = {"loc": [str(part) for part in err["loc"]], "type": str(err["type"])}
    if out["type"] == "value_error":  # this module's own fixed sentences
        out["msg"] = str(err["msg"])
    return out


def _problems(exc: ValidationError) -> list[dict[str, Any]]:
    """Where and what, never the rejected value."""
    return [
        _problem(err) for err in exc.errors(include_input=False, include_context=False)
    ]


def parse_create(raw: bytes) -> CreateSource:
    """The create body, or 400 naming the fields at fault (module doc)."""
    if len(raw) > MAX_BODY_BYTES:
        _bad_request(f"the body is larger than {MAX_BODY_BYTES} bytes")
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        _bad_request("the body must be a JSON object")
    try:
        return CreateSource.model_validate(data)
    except ValidationError as exc:
        raise_typed(
            PlatformError.sources(
                "bad_request",
                {
                    "error": "invalid_source",
                    "problems": _problems(exc),
                    "message": "the source is not valid; see problems "
                    "(the fields at fault, values are never echoed)",
                },
            )
        )


# -- where a source points -------------------------------------------------------


@dataclass(frozen=True)
class SourceLocation:
    """A validated ``base_url`` and ``root_path``."""

    base_url: str
    root_path: str
    host: str  # "host:port", as the site setting lists it


def _dot_segment(path: str) -> bool:
    return any(seg in (".", "..") for seg in path.split("/"))


def _url_shape_problem(url: str) -> str | None:
    checks = (
        (_has_control(url) or " " in url, "contains a space or control character"),
        ("\\" in url, "contains a backslash"),
        (not url.startswith(_SCHEME), "must start with https://"),
        ("?" in url or "#" in url, "must not carry a query or fragment"),
    )
    return next((why for failed, why in checks if failed), None)


def _host_key(netloc: str) -> str | None:
    """``host:port`` of a netloc written exactly as an entry would be."""
    if "@" in netloc or netloc != netloc.lower():
        return None
    try:
        parts = urlsplit("//" + netloc)
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return None
    return host_port_key(host, port)


def _path_problem(path: str) -> str | None:
    plain = unquote(path)
    if _dot_segment(path) or _dot_segment(plain):
        return "has a '.' or '..' segment"
    if "\\" in plain or _has_control(plain):
        return "has an encoded backslash or control character"
    return None


def _root_path(value: str) -> str:
    problem = remote_path_problem(value)
    if problem:
        _bad_request(problem.replace("remote_path", "root_path", 1))
    return "/" + "/".join(seg for seg in value.split("/") if seg)


def source_location(base_url: str, root_path: str) -> SourceLocation:
    """The stored form of where a source points, or 400. A refusal never
    quotes the URL: it may carry a user name or a password."""
    problem = _url_shape_problem(base_url)
    if problem:
        _bad_request(f"base_url {problem}")
    netloc, _, path = base_url[len(_SCHEME) :].partition("/")
    if "@" in netloc:
        _bad_request(
            "base_url must not carry a user name or password; send them in 'credential'"
        )
    host = _host_key(netloc)
    if host is None:
        _bad_request(
            "base_url host must be a lower-case host name or IP literal, "
            "with an optional port"
        )
    path_problem = _path_problem(path)
    if path_problem:
        _bad_request(f"base_url path {path_problem}")
    clean_path = "/".join(seg for seg in path.split("/") if seg)
    stored = f"{_SCHEME}{netloc}" + (f"/{clean_path}" if clean_path else "")
    return SourceLocation(
        base_url=stored, root_path=_root_path(root_path), host=str(host)
    )


# -- which lane -----------------------------------------------------------------


def require_known_kind(kind: str) -> None:
    if kind not in SOURCE_KINDS:
        _bad_request(f"unknown source kind {kind!r}; known: {list(SOURCE_KINDS)}")


def _refusal(name: str, kind: str, host: str, message: str) -> PlatformError:
    return PlatformError.sources(
        name, {"error": name, "kind": kind, "host": host, "message": message}
    )


def server_lane_refusal(kind: str, host: str) -> PlatformError | None:
    """Why this site's server may not fetch *kind* from *host* (``host:port``),
    else None. Read from the site setting on every call."""
    policy = get_site_config().sources
    if policy is None:
        return _refusal(
            "server_lane_off",
            kind,
            host,
            "this site has no 'sources' setting: its server fetches from no "
            "external source; use a client-lane source",
        )
    if not policy.allows_kind(kind):
        return _refusal(
            "kind_not_allowed",
            kind,
            host,
            f"this site's 'sources' setting does not allow {kind!r} sources",
        )
    if not policy.allows(kind, host):
        return _refusal(
            "host_not_allowed",
            kind,
            host,
            f"this site's 'sources' setting does not list {host} for {kind!r} sources",
        )
    return None


def resolve_lane(
    requested: str | None, kind: str, host: str
) -> tuple[str, PlatformError | None]:
    """``(lane, None)`` for a new source, or ``("", refusal)`` when ``server``
    was asked for and the site does not allow it. With no lane named:
    ``server`` where the site allows the host, ``client`` everywhere else."""
    if requested == LANE_CLIENT:
        return LANE_CLIENT, None
    refusal = server_lane_refusal(kind, host)
    if refusal is None:
        return LANE_SERVER, None
    if requested == LANE_SERVER:
        return "", refusal
    return LANE_CLIENT, None


__all__ = [
    "MAX_BODY_BYTES",
    "CreateSource",
    "SourceCredential",
    "SourceLocation",
    "parse_create",
    "require_known_kind",
    "resolve_lane",
    "server_lane_refusal",
    "source_location",
]
