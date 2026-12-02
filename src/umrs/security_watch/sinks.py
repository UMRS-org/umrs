"""Best-effort external T0 notification sinks (ADR-088 W1, slice S-D61b).

Only :func:`public_incident_payload` crosses the non-admin notification
boundary: it drops actor/group identity, evidence, timestamps and all event
content.  Site configuration is validated eagerly, but target URLs and tokens
are read from their named environment variables on each delivery.  Neither
values nor request payloads are logged.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import SplitResult, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

PUBLIC_FIELDS = (
    "incident_id",
    "rule_id",
    "severity",
    "venue",
    "event_count",
    "observation_count",
    "tier",
)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_URL_ENV = {
    "webhook": "UMRS_SECURITY_WATCH_WEBHOOK_URL",
    "grafana": "UMRS_SECURITY_WATCH_GRAFANA_URL",
}
_TOKEN_ENV = {
    "webhook": "UMRS_SECURITY_WATCH_WEBHOOK_TOKEN",
    "grafana": "UMRS_SECURITY_WATCH_GRAFANA_TOKEN",
    "github_issue": "UMRS_SECURITY_WATCH_GITHUB_TOKEN",
}
_ALLOWED_KEYS = {
    "webhook": frozenset({"enabled", "url_env", "token_env"}),
    "grafana": frozenset({"enabled", "url_env", "token_env"}),
    "github_issue": frozenset({"enabled", "repository", "token_env", "api_url"}),
}

__all__ = [
    "PUBLIC_FIELDS",
    "Sink",
    "build_external_sinks",
    "deliver_all",
    "public_incident_payload",
]


class Sink(Protocol):
    """A synchronous, best-effort notification target."""

    kind: str

    def deliver(self, payload: Mapping[str, Any]) -> bool:
        """Deliver one payload, returning availability/success as a boolean."""
        ...


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def public_incident_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project an incident to the seven fields allowed on external T0 sinks."""
    return {
        "incident_id": _text(row.get("incident_id")),
        "rule_id": _text(row.get("rule_id")),
        "severity": _text(row.get("severity")),
        "venue": _text(row.get("venue")),
        "event_count": _count(row.get("event_count")),
        "observation_count": _count(row.get("observation_count")),
        "tier": "T0",
    }


def _malformed_url_text(url: Any) -> bool:
    return (
        not isinstance(url, str)
        or not url
        or url.strip() != url
        or any(char.isspace() for char in url)
        or "\\" in url
    )


def _split_url(url: Any) -> SplitResult:
    if _malformed_url_text(url):
        raise ValueError("blank, whitespace or backslash in URL")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("malformed URL") from None
    if not parts.hostname:
        raise ValueError("URL has no hostname")
    if port == 0 or parts.netloc.endswith(":"):
        raise ValueError("bad URL port")
    return parts


def _forbidden_url_parts(parts: SplitResult, url: str) -> bool:
    return (
        parts.username is not None
        or parts.password is not None
        or bool(parts.query)
        or bool(parts.fragment)
        or "?" in url
        or "#" in url
    )


def _validated_url(url: Any) -> str:
    """Validate one remote URL without retaining or logging its components."""
    parts = _split_url(url)
    if parts.scheme not in {"http", "https"}:
        raise ValueError("unsupported URL scheme")
    if _forbidden_url_parts(parts, url):
        raise ValueError("URL userinfo, query and fragment are forbidden")
    if parts.scheme == "http" and parts.hostname not in _LOOPBACK_HOSTS:
        raise ValueError("plain HTTP is loopback-only")
    return str(url)


def _token(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "")
    return value if isinstance(value, str) else ""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, _req: Any, _fp: Any, _code: int, _msg: str, _headers: Any, _newurl: str
    ) -> None:
        """Never copy JSON or bearer credentials to a redirect target."""


def _open_without_redirect(request: Request, timeout: int) -> Any:
    """Direct urllib transport: no environment proxies or credential redirects."""
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    return opener.open(request, timeout=timeout)


def _post(
    opener: Callable[..., Any],
    url: str,
    payload: Mapping[str, Any],
    token: str,
) -> bool:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        url,
        data=json.dumps(dict(payload), separators=(",", ":")).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with opener(request, timeout=10) as response:
        status = getattr(response, "status", None)
        if status is None:
            status = response.getcode()
    return isinstance(status, int) and 200 <= status < 300


@dataclass(frozen=True)
class _EnvironmentSink:
    kind: str
    url_env: str
    token_env: str
    env: Mapping[str, str]
    opener: Callable[..., Any]

    def deliver(self, payload: Mapping[str, Any]) -> bool:
        try:
            target = _validated_url(self.env.get(self.url_env, ""))
            return _post(self.opener, target, payload, _token(self.env, self.token_env))
        except Exception:  # noqa: BLE001 - delivery is best effort
            return False


def _github_issue_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    public = public_incident_payload(payload)
    body = "\n".join(
        ["UMRS Security Watch"] + [f"{name}: {public[name]}" for name in PUBLIC_FIELDS]
    )
    return {
        "title": f"Security Watch {public['incident_id']} [{public['severity']}]",
        "body": body,
        "labels": ["security"],
    }


@dataclass(frozen=True)
class _GithubIssueSink:
    kind: str
    repository: str
    token_env: str
    api_url: str
    env: Mapping[str, str]
    opener: Callable[..., Any]

    def deliver(self, payload: Mapping[str, Any]) -> bool:
        try:
            target = f"{self.api_url}/repos/{self.repository}/issues"
            issue = _github_issue_payload(payload)
            token = _token(self.env, self.token_env)
            return _post(self.opener, target, issue, token)
        except Exception:  # noqa: BLE001 - delivery is best effort
            return False


def _env_name(kind: str, key: str, value: Any) -> str:
    if not isinstance(value, str) or not _ENV_NAME_RE.fullmatch(value):
        raise ValueError(
            f"security watch sinks: {kind}.{key} must be an environment variable name"
        )
    return value


def _repository(value: Any) -> str:
    if not isinstance(value, str) or not _REPOSITORY_RE.fullmatch(value):
        raise ValueError(
            "security watch sinks: github_issue.repository must be owner/repo "
            "using only [A-Za-z0-9_.-] segments"
        )
    return value


def _api_url(value: Any) -> str:
    try:
        return _validated_url(value).rstrip("/")
    except ValueError:
        raise ValueError(
            "security watch sinks: github_issue.api_url is invalid"
        ) from None


def _validate_github_values(raw: Mapping[str, Any]) -> None:
    _env_name(
        "github_issue", "token_env", raw.get("token_env", _TOKEN_ENV["github_issue"])
    )
    if raw.get("repository") is not None:
        _repository(raw["repository"])
    if "api_url" in raw:
        _api_url(raw["api_url"])


def _checked_block(config: Mapping[str, Any], kind: str) -> Mapping[str, Any]:
    value = config.get(kind)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(  # noqa: TRY004 - site config errors are all ValueError
            f"security watch sinks: {kind} must be a mapping"
        )
    unknown = sorted(str(key) for key in set(value) - _ALLOWED_KEYS[kind])
    if unknown:
        raise ValueError(f"security watch sinks: {kind} has unknown keys {unknown}")
    if not isinstance(value.get("enabled", False), bool):
        raise ValueError(  # noqa: TRY004 - site config errors are all ValueError
            f"security watch sinks: {kind}.enabled must be a boolean"
        )
    if kind == "github_issue":
        _validate_github_values(value)
    else:
        _env_name(kind, "url_env", value.get("url_env", _URL_ENV[kind]))
        _env_name(kind, "token_env", value.get("token_env", _TOKEN_ENV[kind]))
    return value


def _environment_sink(
    kind: str,
    config: Mapping[str, Any],
    env: Mapping[str, str],
    opener: Callable[..., Any],
) -> Sink | None:
    raw = _checked_block(config, kind)
    if not raw.get("enabled", False):
        return None
    return _EnvironmentSink(
        kind=kind,
        url_env=_env_name(kind, "url_env", raw.get("url_env", _URL_ENV[kind])),
        token_env=_env_name(kind, "token_env", raw.get("token_env", _TOKEN_ENV[kind])),
        env=env,
        opener=opener,
    )


def _github_sink(
    config: Mapping[str, Any],
    env: Mapping[str, str],
    opener: Callable[..., Any],
) -> Sink | None:
    raw = _checked_block(config, "github_issue")
    if not raw.get("enabled", False):
        return None
    if raw.get("repository") is None:
        raise ValueError(
            "security watch sinks: github_issue.repository is required when enabled"
        )
    return _GithubIssueSink(
        kind="github_issue",
        repository=_repository(raw["repository"]),
        token_env=_env_name(
            "github_issue",
            "token_env",
            raw.get("token_env", _TOKEN_ENV["github_issue"]),
        ),
        api_url=_api_url(raw.get("api_url", "https://api.github.com")),
        env=env,
        opener=opener,
    )


def build_external_sinks(
    config: Mapping[str, Any] | None,
    *,
    env: Mapping[str, str] | None = None,
    opener: Callable[..., Any] | None = None,
) -> tuple[Sink, ...]:
    """Validate the site ``sinks`` block and build its enabled external sinks."""
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise ValueError(  # noqa: TRY004 - required startup validation contract
            "security watch sinks: config must be a mapping"
        )
    unknown = sorted(str(kind) for kind in set(config) - set(_ALLOWED_KEYS))
    if unknown:
        raise ValueError(f"security watch sinks: unknown sink kind {unknown[0]!r}")
    environment = os.environ if env is None else env
    open_request = _open_without_redirect if opener is None else opener
    sinks = (
        _environment_sink("webhook", config, environment, open_request),
        _environment_sink("grafana", config, environment, open_request),
        _github_sink(config, environment, open_request),
    )
    return tuple(sink for sink in sinks if sink is not None)


def deliver_all(sinks: Iterable[Sink], payload: Mapping[str, Any]) -> dict[str, bool]:
    """Fan out the public T0 projection, isolating every individual failure."""
    public = public_incident_payload(payload)
    outcomes: dict[str, bool] = {}
    for sink in sinks:
        try:
            outcomes[sink.kind] = bool(sink.deliver(public))
        except Exception:  # noqa: BLE001 - one sink cannot stop the others
            outcomes[sink.kind] = False
    return outcomes
