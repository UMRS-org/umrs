"""Security-watch audit families and their redaction (ADR-088 W0, D-3).

ADR-088 D-3: no detector is written for an event the audit stream does not
carry. This module is the one place that names those events and the fields
each may carry. Every call site goes through :func:`emit_security`, which
keeps only the fields of the event's schema, checks each value against the
field's kind, and writes the result through the existing emitter
(``umrs.api.audit_events.emit_audit``: log line, ring buffer, Postgres
``audit_events``). No second store.

Redaction is by construction, not by pattern hunting: a field the schema
does not name is dropped (``dropped_keys`` counts them), and a value that is
not of its field's kind becomes ``"<redacted>"``. So a call site that hands
in free text, a prompt, a file name, a token or an address by mistake writes
none of it. Identifiers that look like a credential (a JWT, an admin token,
a provider key) or that carry an IP address are redacted as well.

Families (``event`` column):

    auth.failed               edge or UMRS refused a request's identity
    login.granted             the issuer accepted a login (ADR-137)
    login.refused             the issuer refused a login or an exchange
    login.site_token          a site token was issued for a login grant
    login.service_token       an operator issued a service token for one site
    login.revoked             login grants ended before their time
    login.key_added           a security key can now prove a person's login
    login.key_removed         a security key cannot do so any more
    zmq.session_minted        a CURVE session (or account key) was registered
    zmq.session_revoked       a CURVE session ended before its TTL
    egress.denied             the egress policy refused a fetch
    mcp.invoke_refused        a tool call was refused at call time
    admission.mcp_registered  a completed MCP registration's shadow observation
    step.refused              a workflow step was refused by lane/image/identity policy
    scanner.finding           the recipe/skill scanner reported findings
    export.requested          a knowledge bundle export was queued
    export.refused            an export request was refused
    admin.role_changed        an account's role changed
    admin.account_state_changed  an account was disabled or re-enabled
    admin.quota_changed       a user's quota or a project's budget changed
    admin.access_system       a resource's access list now holds ``system``

    security.incident         reserved for the watch (W1): one incident row
    security.action           reserved for the watch (W1/W3): a T1/T2 action
    security.watch_degraded   reserved for the watch: it runs degraded
    security.model_call       W2 model metadata, scores and evidence ids only

Data families (ADR-115 D-12 as amended 2026-11-24, DEC-A115-AUDIT; slice
MB-S2a). Media and object access is audited on the same stream, not in a
``data_access_audit`` table, and its names live in this block beside the
security ones (:data:`DATA_FAMILIES`, written through :func:`emit_data`):

    data.upload               an object was stored through the files route
    data.tree                 an authorized folder-shaped listing was read
    data.step_output          a step's outputs were collected (one row per step)
    data.source_bound         an external data source was connected
    data.source_revoked       an external data source was disconnected
    data.source_refused       the site's ``sources`` setting refused a source
    data.import_refused       an import from a source was refused
    data.import_queued        an import from a source was queued

Later ADR-115 slices add ``data.*`` names here (stream, import,
batch launch); none is emitted before its slice lands.

The watch writes ``security.incident`` and shadow ``security.action`` through
its W1 runner. ``step.refused`` is written by the W0 second tranche through
``umrs.audit.step_events``, at actual refusal branches only. W2 model calls
write only digests, numeric scores, model ids and evidence ids, never prompts,
tool arguments, report prose or response bodies.

The emitter lives in ``umrs.api``; its import is lazy and function-local so
foundation callers (``umrs.core``, ``umrs.knowledge``, ``umrs.security``)
never import ``umrs.api`` at module load. An audit failure is logged and
never changes the decision it describes (ADR-088 D-2).
"""

from __future__ import annotations

import ipaddress
import logging
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

SECURITY_SCHEMA_VERSION = "1"
REDACTED = "<redacted>"
REDACTED_IP = "<ip>"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@+/-]{0,95}$")
_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
_HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,62}\.)*[a-z0-9-]{1,63}$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_IPV4_IN_TEXT = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_KEY = 512
_TOKEN_PREFIXES = ("eyj", "bearer", "umrs-admin-", "umrs-grant-", "sk-", "hf_", "ghp_", "gho_")
_MAX_LIST = 32
_DENIED_SUFFIXES = frozenset({"failed", "denied", "invoke_refused", "refused"})

# event -> {field: kind}. A field not named here never reaches the stream.
SECURITY_FAMILIES: dict[str, dict[str, str]] = {
    # ``count`` is present only on aggregated ZAP refusals; HTTP rows weigh 1.
    "auth.failed": {
        "surface": "code",
        "reason": "code",
        "route": "route",
        "count": "int",
    },
    # ADR-137: never a token, a grant, a nonce or a code. ``detail`` is one word.
    # ``key`` is the fingerprint of a security key.
    "login.granted": {
        "method": "code",
        "second_factor": "code",
        "ttl_seconds": "int",
        "key": "id",
    },
    "login.refused": {
        "route": "route",
        "reason": "code",
        "detail": "code",
        "site": "id",
        "subject": "id",
        "key": "id",
    },
    "login.site_token": {
        "site": "id",
        "jti": "id",
        "admin": "bool",
        "second_factor": "code",
        "ttl_seconds": "int",
    },
    "login.service_token": {
        "site": "id",
        "jti": "id",
        "username": "id",
        "admin": "bool",
        "days": "int",
    },
    "login.revoked": {"username": "id", "reason": "code", "count": "int"},
    "login.key_added": {"username": "id", "key": "id"},
    "login.key_removed": {"username": "id", "key": "id", "reason": "code"},
    "zmq.session_minted": {
        "session_id": "id",
        "kind": "code",
        "ttl_seconds": "int",
        "max_gpus": "int",
        "max_walltime_sec": "int",
    },
    "zmq.session_revoked": {"session_id": "id", "cause": "code", "count": "int"},
    "egress.denied": {"host": "host", "reason": "code"},
    "mcp.invoke_refused": {
        "server_id": "id",
        "tool": "id",
        "reason": "code",
        "trust_class": "code",
    },
    "admission.mcp_registered": {
        "review_id": "id",
        "server_id": "id",
        "tool_count": "int",
        "trust_class": "code",
        "placement_kind": "code",
        "severity": "code",
        "mode": "code",
    },
    "step.refused": {
        "execution_id": "id",
        "job_id": "id",
        "workflow_name": "id",
        "step": "id",
        "stage": "code",
        "reason": "code",
    },
    "scanner.finding": {
        "target_kind": "code",
        "target_name": "id",
        "errors": "int",
        "warnings": "int",
        "infos": "int",
        "categories": "codes",
    },
    "export.requested": {
        "job_id": "id",
        "include_raw": "bool",
        "chunk_text": "bool",
        "allow_unsigned": "bool",
    },
    "export.refused": {"reason": "code", "requested_project": "id"},
    "admin.role_changed": {"username": "id", "old_role": "code", "new_role": "code"},
    "admin.account_state_changed": {"username": "id", "disabled": "bool"},
    "admin.quota_changed": {
        "subject_kind": "code",
        "subject": "id",
        "fields": "codes",
        "by_admin": "bool",
    },
    "admin.access_system": {
        "resource_kind": "code",
        "resource_id": "id",
        "source_event": "code",
    },
    "security.incident": {
        "incident_id": "id",
        "rule_id": "id",
        "severity": "code",
        "tier": "code",
        "evidence_ids": "ids",
        "count": "int",
    },
    "security.action": {
        "incident_id": "id",
        "rule_id": "id",
        "action": "code",
        "target_id": "id",
        "mode": "code",
    },
    "security.watch_degraded": {"reason": "code"},
    "security.model_call": {
        "incident_id": "id",
        "rule_id": "id",
        "stage": "code",
        "model_role": "id",
        "model_id": "id",
        "input_digest": "sha256",
        "evidence_ids": "ids",
        "scores": "scores",
        "latency_ms": "int",
        "error": "code",
        "call_count": "int",
    },
}

# event -> {field: kind} for data access (ADR-115 D-12, DEC-A115-AUDIT).
# Object keys are data, not secrets: kept (``key`` kind), but never a
# credential-shaped or address-carrying one, and never past 512 chars.
DATA_FAMILIES: dict[str, dict[str, str]] = {
    "data.upload": {
        "bucket": "id",
        "key": "key",
        "size": "int",
        "sha256": "sha256",
        "content_type": "id",
        "source_kind": "code",
        "provenance": "bool",
    },
    "data.tree": {
        "bucket": "id",
        "prefix": "key",
        "delimiter": "key",
        "object_count": "int",
        "prefix_count": "int",
        "has_next": "bool",
    },
    "data.step_output": {
        "bucket": "id",
        "execution_id": "id",
        "step": "id",
        "files": "int",
        "bytes": "int",
        "provenance_rows": "int",
        #: Playable copies recorded with ``derivative_of`` (alpha M-2), and
        #: the reason codes of those kept as plain outputs.
        "derivatives": "int",
        "derivatives_refused": "codes",
    },
    # External data sources (ADR-131 wave S-4). Never a credential, a user
    # name on the remote, a URL or a path: the source's id, kind, lane and
    # host name, and whether a sealed credential is held.
    "data.source_bound": {
        "source_id": "id",
        "kind": "code",
        "lane": "code",
        "host": "host",
        "sealed": "bool",
        "seal_key_id": "id",
    },
    "data.source_revoked": {
        "source_id": "id",
        "kind": "code",
        "lane": "code",
        "host": "host",
    },
    "data.source_refused": {
        "reason": "code",
        "kind": "code",
        "host": "host",
    },
    "data.import_queued": {
        "source_id": "id",
        "kind": "code",
        "lane": "code",
        "host": "host",
        "bucket": "id",
        "files": "int",
        "job_id": "id",
    },
    "data.import_refused": {
        "source_id": "id",
        "reason": "code",
        "kind": "code",
        "lane": "code",
        "host": "host",
        "bucket": "id",
        "files": "int",
    },
}

#: Every family the audit stream knows, security and data alike.
AUDIT_FAMILIES: dict[str, dict[str, str]] = {**SECURITY_FAMILIES, **DATA_FAMILIES}
DATA_SCHEMA_VERSION = "1"


def _token_like(text: str) -> bool:
    """A JWT (``eyJ...``), an admin token or a provider key by its prefix."""
    return text.lower().startswith(_TOKEN_PREFIXES)


def _carries_ip(text: str) -> bool:
    if _IPV4_IN_TEXT.search(text):
        return True
    try:
        ipaddress.ip_address(text.strip("[]"))
    except ValueError:
        return False
    return True


def _as_id(value: Any) -> str:
    text = str(value) if isinstance(value, (str, int)) else ""
    if not _ID_RE.fullmatch(text) or _token_like(text) or _carries_ip(text):
        return REDACTED
    return text


def _as_code(value: Any) -> str:
    text = value.strip().lower() if isinstance(value, str) else ""
    return text if _CODE_RE.fullmatch(text) else "other"


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _as_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _as_host(value: Any) -> str:
    text = value.strip().lower().rstrip(".") if isinstance(value, str) else ""
    if _carries_ip(text):
        return REDACTED_IP
    return text if _HOST_RE.fullmatch(text) else REDACTED


def _as_route(value: Any) -> str:
    """The route family only: the first two path segments, never a file name,
    an id or a query string (``/umrs/jobs/abc?x=1`` -> ``/umrs/jobs``)."""
    path = value.split("?", 1)[0] if isinstance(value, str) else ""
    parts = [p for p in path.split("/") if p][:2]
    return "/" + "/".join(p if _SEGMENT_RE.fullmatch(p) else "*" for p in parts)


def _as_key(value: Any) -> str:
    """An object key: kept as data, unless it is too long, carries a control
    character, looks like a credential or carries an address."""
    text = value if isinstance(value, str) else ""
    bad = not text or len(text) > _MAX_KEY or not text.isprintable()
    if bad or _carries_ip(text) or any(map(_unsafe_segment, text.split("/"))):
        return REDACTED
    return text


def _unsafe_segment(segment: str) -> bool:
    """A key segment, or its stem without the extension, that looks like a
    credential or is an address (``10.0.0.1.log``, ``fe80::1``, a JWT)."""
    stem = segment.rsplit(".", 1)[0]
    return any(_token_like(part) or _carries_ip(part) for part in (segment, stem))


def _as_sha256(value: Any) -> str:
    text = value.strip().lower() if isinstance(value, str) else ""
    return text if _SHA256_RE.fullmatch(text) else REDACTED


def _as_list(value: Any, item: Callable[[Any], Any]) -> list[Any]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return []
    return sorted({item(v) for v in list(value)[:_MAX_LIST]})


def _score_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _score_map(value: Any, *, nested: bool = False) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    clean: dict[str, Any] = {}
    for raw_key, item in list(value.items())[:_MAX_LIST]:
        key = str(raw_key)
        if not _CODE_RE.fullmatch(key):
            continue
        if isinstance(item, Mapping) and not nested:
            clean[key] = _score_map(item, nested=True)
            continue
        number = _score_number(item)
        if number is not None:
            clean[key] = number
    return clean


def _as_scores(value: Any) -> dict[str, Any] | str:
    return _score_map(value) if isinstance(value, Mapping) else REDACTED


_KINDS: dict[str, Callable[[Any], Any]] = {
    "id": _as_id,
    "code": _as_code,
    "int": _as_int,
    "bool": _as_bool,
    "host": _as_host,
    "route": _as_route,
    "codes": lambda v: _as_list(v, _as_code),
    "ids": lambda v: _as_list(v, _as_id),
    "key": _as_key,
    "sha256": _as_sha256,
    "scores": _as_scores,
}


def _schema_marker(event: str) -> tuple[str, str]:
    if event in DATA_FAMILIES:
        return "data_schema", DATA_SCHEMA_VERSION
    return "security_schema", SECURITY_SCHEMA_VERSION


def redact_details(event: str, details: dict[str, Any]) -> dict[str, Any]:
    """``details`` reduced to the event's schema, each value of its kind.

    Unknown events keep nothing. The result always names the schema
    version; ``dropped_keys`` counts the fields the schema does not know.
    """
    schema = AUDIT_FAMILIES.get(event, {})
    clean: dict[str, Any] = {
        field: _KINDS[kind](details[field])
        for field, kind in schema.items()
        if field in details
    }
    dropped = len([key for key in details if key not in schema])
    marker, version = _schema_marker(event)
    clean[marker] = version
    if dropped:
        clean["dropped_keys"] = dropped
    return clean


def _default_outcome(event: str) -> str:
    return "denied" if event.split(".", 1)[-1] in _DENIED_SUFFIXES else "success"


def emit_security(
    event: str,
    *,
    actor: str = "",
    project_id: str = "",
    outcome: str = "",
    scope: str = "system",
    **details: Any,
) -> dict[str, Any] | None:
    """Write one security-family row; return the details written.

    Never raises: an unknown event is refused with a warning (None), an
    emitter failure is logged. Actor and project are identifiers and go
    through the same check as an ``id`` field.
    """
    if event not in SECURITY_FAMILIES:
        logger.warning("security audit: %r is not a known family; not written", event)
        return None
    return _emit_family(event, actor, project_id, outcome, scope, details)


def emit_data(
    event: str,
    *,
    actor: str = "",
    project_id: str = "",
    outcome: str = "success",
    scope: str = "project",
    **details: Any,
) -> dict[str, Any] | None:
    """Write one ``data.*`` row (DEC-A115-AUDIT); return the details written.

    Same contract as :func:`emit_security`: schema-filtered, never raises,
    an unknown name is refused with a warning (None)."""
    if event not in DATA_FAMILIES:
        logger.warning("data audit: %r is not a known family; not written", event)
        return None
    return _emit_family(event, actor, project_id, outcome, scope, details)


def _emit_family(
    event: str,
    actor: str,
    project_id: str,
    outcome: str,
    scope: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    clean = redact_details(event, details)
    try:
        from umrs.api.audit_events import emit_audit

        emit_audit(
            event,
            actor=_as_id(actor) if actor else "",
            project_id=_as_id(project_id) if project_id else "",
            details=clean,
            outcome=outcome or _default_outcome(event),
            scope=scope,
        )
    except Exception:  # audit never changes the decision it describes
        logger.warning("security audit %s not written", event, exc_info=True)
    return clean


def _access_system_source(record: dict[str, Any]) -> bool:
    event = str(record.get("event") or "")
    access = (record.get("details") or {}).get("access")
    return (
        event.endswith("access_changed")
        and isinstance(access, (list, tuple))
        and "system" in access
    )


_RESOURCE_ID_KEYS = ("job_id", "graph_id", "catalog_id", "bucket", "workflow_name")


def _derived_parties(record: dict[str, Any]) -> tuple[str, str, str]:
    """``(actor, project, resource id)`` of an ``*access_changed`` row."""
    details = record.get("details") or {}
    project = str(record.get("project_id") or "")
    resource_id = next((details[k] for k in _RESOURCE_ID_KEYS if details.get(k)), "")
    actor = details.get("by") or record.get("actor") or ""
    return str(actor), project, str(resource_id or project)


def derive_access_system(record: dict[str, Any]) -> dict[str, Any] | None:
    """``admin.access_system`` for an ``*access_changed`` row that grants
    ``system`` (ADR-088 D-3 "access -> system"); None otherwise.

    Hooked into ``emit_audit`` so every resource family that writes an
    ``*.access_changed`` row is covered, written after the change it reports.
    """
    if not _access_system_source(record):
        return None
    actor, project, resource_id = _derived_parties(record)
    event = str(record["event"])
    return emit_security(
        "admin.access_system",
        actor=actor,
        project_id=project,
        outcome="success",
        resource_kind=event.split(".", 1)[0],
        resource_id=resource_id,
        source_event=event,
    )
