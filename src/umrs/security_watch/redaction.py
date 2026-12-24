"""Bounded, allowlisted inputs and outputs for Security Watch models.

Projection happens before :func:`prompt_json`, never by serialising a source
record and trying to remove secrets from the resulting text. The only free
text accepted here is already-untrusted log output or a model summary; both
pass through the same credential/address scrubber and hard size bounds.
"""

from __future__ import annotations

import ipaddress
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from umrs.audit.security_events import AUDIT_FAMILIES, redact_details

MAX_LOG_LINES = 12
MAX_LOG_LINE_CHARS = 240
MAX_SUMMARY_CHARS = 2000
REDACTED = "<redacted>"
REDACTED_IP = "<ip>"

_ID = "id"
_CODE = "code"
_INT = "int"
_NUMBER = "number"
_TIMESTAMP = "timestamp"
_IPFP_RE = re.compile(r"ipfp:[0-9a-fA-F]{16}")
_ISO_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
    r"(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})?"
)

_AUDIT_FIELDS = (
    ("event_id", _ID),
    ("ts", _TIMESTAMP),
    ("event", _CODE),
    ("actor", _ID),
    ("project_id", _ID),
    ("request_id", _ID),
    ("outcome", _CODE),
    ("scope", _CODE),
)
_GATEWAY_FIELDS = (
    ("id", _ID),
    ("timestamp", _TIMESTAMP),
    ("method", _CODE),
    ("path", "route"),
    ("user_id", _ID),
    ("action", _CODE),
    ("resource_id", _ID),
    ("response_status", _INT),
    ("duration_ms", _NUMBER),
    ("bytes_transferred", _INT),
)
_STATUS_FIELDS = (
    ("job_id", _ID),
    ("project_id", _ID),
    ("job_type", _CODE),
    ("status", _CODE),
    ("venue", _CODE),
    ("created_at", _TIMESTAMP),
    ("updated_at", _TIMESTAMP),
    ("attempt_id", _ID),
    ("attempt_no", _INT),
    ("backend", _CODE),
    ("started_at", _TIMESTAMP),
    ("ended_at", _TIMESTAMP),
    ("model_id", _ID),
    ("variant", _CODE),
    ("ready_at", _TIMESTAMP),
    ("last_used_at", _TIMESTAMP),
)

_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_BEARER_RE = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_PROVIDER_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{4,}|"
    r"hf_[A-Za-z0-9]{4,}|"
    r"gh[pousr]_[A-Za-z0-9]{4,}|"
    r"github_pat_[A-Za-z0-9_]{4,}|"
    r"xox[baprs]-[A-Za-z0-9-]{4,}|"
    r"AIza[A-Za-z0-9_-]{8,}|"
    r"umrs-admin-[A-Za-z0-9_-]+"
    r")(?![A-Za-z0-9])"
)
_AWS_ACCESS_RE = re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b")
_AUTHORIZATION_RE = re.compile(
    r"(\bauthorization\s*[:=]\s*)[A-Za-z][A-Za-z0-9_-]*\s+[A-Za-z0-9._~+/=-]+",
    re.IGNORECASE,
)
_KEY_VALUE_RE = re.compile(
    r"((?:[\"']?\b)(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|"
    r"secret[_-]?key|private[_-]?key|client[_-]?secret|credential|"
    r"authorization|x-amz-(?:signature|credential|security-token)|signature|sig)"
    r"(?:[\"']?\s*[:=]\s*))"
    r"(\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s,;&]+)",
    re.IGNORECASE,
)
_USERINFO_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+(?::[^\s/@]*)?@",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
# Candidate runs only, with nothing after the repetition that can fail, so the
# scan is linear on any input; ``_replace_ipv6`` decides what a run is. The
# earlier pattern had three adjacent ``[0-9A-Fa-f:]*`` groups and went
# polynomial on long runs of ``:``.
_IPV6_RE = re.compile(r"(?<![\w.])(?:\[[0-9A-Fa-f:.]+\]|[0-9A-Fa-f:]+)")
_WORD_OR_DOT_RE = re.compile(r"[\w.]")
_MAX_IP_TEXT = 45  # the longest textual IPv6 address (with an embedded IPv4)


def prompt_json(value: Any) -> str:
    """Compact, finite JSON with both chat-control delimiters escaped."""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )


def _safe_id(value: Any) -> str:
    return str(redact_details("security.action", {"target_id": value})["target_id"])


def _safe_code(value: Any) -> str:
    return str(redact_details("security.watch_degraded", {"reason": value})["reason"])


def _safe_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _safe_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _safe_timestamp(value: Any) -> int | float | str | None:
    number = _safe_number(value)
    if number is not None:
        return number
    if not isinstance(value, str) or len(value) > 64:
        return None
    text = value.strip()
    if not _ISO_RE.fullmatch(text):
        return None
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return text


def _safe_route(value: Any) -> str:
    return str(redact_details("auth.failed", {"route": value})["route"])


_CLEANERS: dict[str, Callable[[Any], Any]] = {
    _ID: _safe_id,
    _CODE: _safe_code,
    _INT: _safe_int,
    _NUMBER: _safe_number,
    _TIMESTAMP: _safe_timestamp,
    "route": _safe_route,
}


def _project_fields(
    record: Mapping[str, Any], fields: tuple[tuple[str, str], ...]
) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for name, kind in fields:
        if name not in record:
            continue
        value = _CLEANERS[kind](record[name])
        if value is not None:
            clean[name] = value
    return clean


def project_audit_event(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project one ``audit_events`` row, re-running its family scrubber."""
    source = dict(record)
    if "event_id" not in source and "id" in source:
        source["event_id"] = source["id"]
    if "ts" not in source and "timestamp" in source:
        source["ts"] = source["timestamp"]
    clean = _project_fields(source, _AUDIT_FIELDS)
    event = record.get("event")
    if isinstance(event, str) and event in AUDIT_FAMILIES:
        details = record.get("details")
        clean["details"] = redact_details(
            event, dict(details) if isinstance(details, Mapping) else {}
        )
    elif "details" in record:
        clean["details"] = {}
    return clean


def project_gateway_event(record: Mapping[str, Any]) -> dict[str, Any]:
    """Project gateway metadata without retaining an address or object path."""
    clean = _project_fields(record, _GATEWAY_FIELDS)
    if "client_ip" in record:
        value = record["client_ip"]
        text = value if isinstance(value, str) else ""
        clean["client_ip"] = text.lower() if _IPFP_RE.fullmatch(text) else REDACTED
    return clean


def _project_attempts(record: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    attempts = record.get("attempts")
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
        return None
    return [
        _project_fields(attempt, _STATUS_FIELDS)
        for attempt in attempts[:8]
        if isinstance(attempt, Mapping)
    ]


def _project_status(record: Mapping[str, Any]) -> dict[str, Any]:
    clean = _project_fields(record, _STATUS_FIELDS)
    attempts = _project_attempts(record)
    if attempts is not None:
        clean["attempts"] = attempts
    return clean


def project_job_status(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep server status/attempt fields; never specs, addresses or errors."""
    return _project_status(record)


def project_endpoint_status(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep endpoint model/readiness fields with the same attempt controls."""
    return _project_status(record)


def _replace_ip(match: re.Match[str]) -> str:
    candidate = match.group(0).strip("[]")
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        return match.group(0)
    return REDACTED_IP


def _ipv6_or_same(text: str) -> str:
    """``<ip>`` for an address: a bracketed one needs one colon, a bare one two."""
    needed = 1 if text.startswith("[") else 2
    if text.count(":") < needed or len(text) > _MAX_IP_TEXT + 2:
        return text
    try:
        ipaddress.ip_address(text.strip("[]"))
    except ValueError:
        return text
    return REDACTED_IP


def _replace_ipv6(match: re.Match[str]) -> str:
    """Redact a candidate run that is an address.

    A run glued to a following word character or dot is not one as a whole:
    only the part before its last colon can be (``::1:zz``), and a bracketed
    one is read again from the inside (``[::1]x``).
    """
    text = match.group(0)
    if not _WORD_OR_DOT_RE.match(match.string, match.end()):
        return _ipv6_or_same(text)
    if text.startswith("["):
        return "[" + _IPV6_RE.sub(_replace_ipv6, text[1:])
    cut = text.rfind(":")
    return text if cut < 1 else _ipv6_or_same(text[:cut]) + text[cut:]


def _mask_key_value(match: re.Match[str]) -> str:
    value = match.group(2)
    quote = value[0] if value.startswith(('"', "'")) else ""
    return match.group(1) + quote + REDACTED + quote


def _redact_untrusted(text: str) -> str:
    clean = _JWT_RE.sub(REDACTED, text)
    clean = _AUTHORIZATION_RE.sub(lambda match: match.group(1) + REDACTED, clean)
    clean = _BEARER_RE.sub(lambda match: match.group(1) + REDACTED, clean)
    clean = _PROVIDER_RE.sub(REDACTED, clean)
    clean = _AWS_ACCESS_RE.sub(REDACTED, clean)
    clean = _KEY_VALUE_RE.sub(_mask_key_value, clean)
    clean = _USERINFO_RE.sub(lambda match: match.group(1) + REDACTED + "@", clean)
    clean = _EMAIL_RE.sub(REDACTED, clean)
    clean = _IPV4_RE.sub(_replace_ip, clean)
    return _IPV6_RE.sub(_replace_ipv6, clean)


def _printable(text: str, *, multiline: bool = False) -> str:
    allowed = "\t\n" if multiline else "\t"
    return "".join(
        char if char.isprintable() or char in allowed else " " for char in text
    )


def redact_log_lines(lines: Iterable[str] | str) -> tuple[str, ...]:
    """At most 12 individually scrubbed log lines, each at most 240 chars."""
    source: Iterable[Any] = lines.splitlines() if isinstance(lines, str) else lines
    clean: list[str] = []
    for item in source:
        if not isinstance(item, str):
            continue
        for line in item.splitlines() or [""]:
            scrubbed = _redact_untrusted(_printable(line))
            clean.append(scrubbed[:MAX_LOG_LINE_CHARS])
            if len(clean) == MAX_LOG_LINES:
                return tuple(clean)
    return tuple(clean)


def redact_model_summary(text: Any) -> str:
    """Scrub generated free text with the log controls and cap it at 2000 chars."""
    if not isinstance(text, str):
        return ""
    return _redact_untrusted(_printable(text, multiline=True))[:MAX_SUMMARY_CHARS]
