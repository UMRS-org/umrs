"""Server-side I/O adapters for ADR-088 W2 enrichment.

The foundation owns policy and parsing. This module only validates fixed,
in-site endpoints and turns existing UMRS readers into bounded, content-free
status mappings. No direct model-compute URL, arbitrary log selector or
client-provided credential is accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

_MAX_RESPONSE = 1_048_576
_MODEL_PATHS = frozenset({"/gw/llm", "/umrs/llm"})
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _opener() -> Any:
    return build_opener(ProxyHandler({}), _NoRedirect())


def _secure_scheme(parsed: Any) -> bool:
    local_http = parsed.scheme == "http" and parsed.hostname in _LOOPBACK
    return parsed.scheme == "https" or local_http


def _safe_authority(parsed: Any) -> bool:
    private_parts = (parsed.username, parsed.password, parsed.query, parsed.fragment)
    return bool(parsed.hostname) and not any(private_parts)


def _fixed_base(raw: Any, *, model: bool) -> str:
    text = str(raw or "").strip().rstrip("/")
    parsed = urlsplit(text)
    if not _secure_scheme(parsed):
        raise ValueError(
            "security watch model/Loki endpoints require HTTPS or loopback HTTP"
        )
    if not _safe_authority(parsed):
        raise ValueError("security watch model/Loki endpoint has an invalid authority")
    path = parsed.path.rstrip("/")
    valid_path = path in _MODEL_PATHS if model else path in {"", "/loki"}
    if not valid_path:
        raise ValueError("security watch endpoint is not an approved service path")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _token(token_env: str) -> str:
    return os.environ.get(token_env, "").strip()


def _bounded_json(
    response: Any,
    *,
    deadline: float,
    monotonic: Callable[[], float] = time.monotonic,
) -> Mapping[str, Any]:
    body = bytearray()
    while len(body) <= _MAX_RESPONSE:
        if monotonic() >= deadline:
            raise TimeoutError("deadline_exceeded")
        reader = getattr(response, "read1", None) or response.read
        chunk = reader(min(65_536, _MAX_RESPONSE + 1 - len(body)))
        if not chunk:
            break
        body.extend(chunk)
    if monotonic() >= deadline:
        raise TimeoutError("deadline_exceeded")
    if len(body) > _MAX_RESPONSE:
        raise ValueError("response_too_large")
    value = json.loads(body.decode("utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("invalid_response")
    return value


def _request(
    url: str, *, token: str = "", payload: Mapping[str, Any] | None = None
) -> Request:
    data = (
        None
        if payload is None
        else json.dumps(payload, allow_nan=False).encode("utf-8")
    )
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )


class TransportAuthError(PermissionError):
    """A safe authentication failure; response text and tokens are excluded."""

    reason = "model_auth_failed"
    status_code = 401


class GatewayModelTransport:
    """The W2 ModelTransport over the site's gateway/in-site LLM route only."""

    def __init__(
        self,
        *,
        base_url: str,
        token_env: str = "UMRS_SECURITY_WATCH_MODEL_TOKEN",
        opener: Any = None,
    ) -> None:
        self.base_url = _fixed_base(base_url, model=True)
        self.token_env = token_env
        self._opener = opener or _opener()

    def post(
        self, path: str, payload: Mapping[str, Any], *, timeout: float
    ) -> Mapping[str, Any]:
        if path not in {"/v1/completions", "/v1/chat/completions"}:
            raise ValueError("unsupported model path")
        token = _token(self.token_env)
        if not token:
            raise TransportAuthError("model_auth_failed")
        request = _request(self.base_url + path, token=token, payload=payload)
        if timeout <= 0:
            raise TimeoutError("deadline_exceeded")
        deadline = time.monotonic() + timeout
        with self._opener.open(request, timeout=timeout) as response:
            return _bounded_json(response, deadline=deadline, monotonic=time.monotonic)


class LokiReader:
    """A fixed job-id LogQL reader; no model text can choose query or URL."""

    def __init__(
        self,
        *,
        base_url: str,
        token_env: str = "UMRS_SECURITY_WATCH_LOKI_TOKEN",
        opener: Any = None,
    ) -> None:
        self.base_url = _fixed_base(base_url, model=False)
        self.token_env = token_env
        self._opener = opener or _opener()

    def __call__(
        self, job_id: str, *, since: float, until: float, tail: int
    ) -> list[str]:
        selector = "{job_id=" + json.dumps(job_id) + "}"
        query = urlencode(
            {
                "query": selector,
                "start": int(since * 1_000_000_000),
                "end": int(until * 1_000_000_000),
                "limit": max(1, min(int(tail), 12)),
                "direction": "backward",
            }
        )
        url = self.base_url + "/api/v1/query_range?" + query
        request = _request(url, token=_token(self.token_env))
        deadline = time.monotonic() + 5
        try:
            with self._opener.open(request, timeout=5) as response:
                payload = _bounded_json(
                    response, deadline=deadline, monotonic=time.monotonic
                )
        except (URLError, TimeoutError, ValueError, RuntimeError):
            raise ConnectionError("loki_unavailable") from None
        return _log_lines(payload)


def _log_lines(payload: Mapping[str, Any]) -> list[str]:
    if payload.get("status") != "success":
        raise ConnectionError("loki_unavailable")
    result = payload.get("data", {}).get("result", [])
    if not isinstance(result, list):
        raise ConnectionError("loki_unavailable")
    lines: list[str] = []
    for stream in result:
        values = stream.get("values", []) if isinstance(stream, Mapping) else []
        lines.extend(
            str(pair[1]) for pair in values if isinstance(pair, list) and len(pair) == 2
        )
    return lines[-12:]


def _iso(value: Any) -> str | None:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _job_row(job_store: Any, job_id: str) -> dict[str, Any]:
    job = job_store.get_job(job_id)
    attempts = job_store.get_attempts_for_job(job_id)[:8]
    return {
        "job_id": job.job_id,
        "project_id": job.project_id,
        "job_type": job.job_type.value,
        "status": job.status.value,
        "venue": job.venue,
        "created_at": _iso(job.created_at),
        "updated_at": _iso(job.updated_at),
        "attempts": [
            {
                "attempt_id": attempt.attempt_id,
                "attempt_no": attempt.attempt_no,
                "status": attempt.status.value,
                "backend": attempt.backend,
                "started_at": _iso(attempt.started_at),
                "ended_at": _iso(attempt.ended_at),
            }
            for attempt in attempts
        ],
    }


def _endpoint_row(registry: Any, job_id: str) -> dict[str, Any]:
    endpoint = registry.get_by_job_id(job_id)
    if endpoint is None:
        return {"job_id": job_id, "status": "not_found"}
    return {
        "job_id": endpoint.job_id,
        "project_id": endpoint.project_id,
        "model_id": endpoint.model,
        "status": endpoint.status.value,
        "backend": endpoint.backend,
        "variant": endpoint.variant,
        "created_at": _iso(endpoint.created_at),
        "ready_at": _iso(endpoint.ready_at),
        "last_used_at": _iso(endpoint.last_used_at),
    }


def status_readers(
    pool: Any, *, job_store: Any = None, registry: Any = None
) -> dict[str, Any]:
    """Read-only callbacks over existing stores; no constructor may migrate."""
    del pool  # the incident pool never becomes a second job store or a write path
    from umrs.api.jobs import get_optional_job_store
    from umrs.orchestrator import endpoint_registry

    jobs = job_store or get_optional_job_store()
    endpoints = (
        registry
        if registry is not None
        else getattr(endpoint_registry, "_registry", None)
    )
    readers: dict[str, Any] = {}
    if jobs is not None:
        readers["job_status"] = lambda job_id: _job_row(jobs, job_id)
    if endpoints is not None:
        readers["endpoint_status"] = lambda job_id: _endpoint_row(endpoints, job_id)
    return readers


def _digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _safe_error(exc: BaseException) -> str:
    for value in (
        getattr(exc, "reason", ""),
        getattr(exc, "status_category", ""),
    ):
        if isinstance(value, str) and re.fullmatch(
            r"[a-z0-9][a-z0-9_.:-]{0,63}", value
        ):
            return value
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if isinstance(status, int):
        return f"http_{status}"
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "transport"


def _stage(payload: Mapping[str, Any]) -> str:
    return "investigation" if payload.get("model") == "svc-fast" else "triage"


class AuditedModelTransport:
    """Audit every attempt through the closed ``security.model_call`` schema."""

    def __init__(
        self,
        delegate: Any,
        *,
        incident: Any,
        audit: Callable[..., Any] | None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.delegate = delegate
        self.incident = incident
        self.audit = audit
        self.monotonic = monotonic

    def post(
        self, path: str, payload: Mapping[str, Any], *, timeout: float
    ) -> Mapping[str, Any]:
        started = self.monotonic()
        details = self._details(payload)
        try:
            response = self.delegate.post(path, payload, timeout=timeout)
        except Exception as exc:
            self._emit(details, started, error=_safe_error(exc))
            raise
        model_id = response.get("model", "") if isinstance(response, Mapping) else ""
        self._emit(details, started, model_id=model_id)
        return response

    def _details(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        role = str(payload.get("model") or "")
        return {
            "incident_id": self.incident.incident_id,
            "rule_id": self.incident.rule_id,
            "stage": _stage(payload),
            "model_role": role,
            "input_digest": _digest(payload),
            "evidence_ids": self.incident.evidence_ids,
            "scores": {},
            "call_count": 1,
        }

    def _emit(
        self,
        details: Mapping[str, Any],
        started: float,
        *,
        model_id: str = "",
        error: str = "",
    ) -> None:
        if self.audit is None:
            return
        row = {
            **details,
            "model_id": model_id,
            "latency_ms": max(0, int((self.monotonic() - started) * 1000)),
            "outcome": "denied" if error else "success",
        }
        if error:
            row["error"] = error
        try:
            self.audit("security.model_call", row)
        except Exception:  # noqa: BLE001 — audit never changes model or admission behavior
            return


class IncidentModelService:
    """Adapt the pure model contract to one incident and its read-only tools."""

    def __init__(self, transport: Any, audit: Callable[..., Any] | None) -> None:
        self.transport = transport
        self.audit = audit

    def triage(self, incident: Any, evidence: Mapping[str, Any], **kwargs: Any) -> Any:
        from umrs.security_watch.model_contract import ModelError, RoleAliasModels

        if self.transport is None:
            raise ModelError("models_unavailable")
        models = RoleAliasModels(
            self._audited_transport(incident), stop_event=kwargs.get("stop_event")
        )
        return models.triage(incident, evidence, audit=kwargs.get("audit"))

    def investigate(
        self, incident: Any, verdict: Any, tools: Any, **kwargs: Any
    ) -> Any:
        from umrs.security_watch.model_contract import ModelError, RoleAliasModels

        if self.transport is None:
            raise ModelError("investigation_unavailable")
        models = RoleAliasModels(
            self._audited_transport(incident),
            tools=tools,
            stop_event=kwargs.get("stop_event"),
        )
        return models.investigate(
            incident,
            verdict,
            tools,
            needs_human=bool(verdict and verdict.needs_human),
            audit=kwargs.get("audit"),
        )

    def _audited_transport(self, incident: Any) -> AuditedModelTransport:
        return AuditedModelTransport(
            self.transport, incident=incident, audit=self.audit
        )


def _service_block(block: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = block.get(name) or {}
    if not isinstance(value, Mapping):
        raise TypeError(f"security_watch.{name} must be a mapping")
    unknown = set(value) - {"base_url", "token_env"}
    if unknown:
        raise ValueError(f"security_watch.{name} has unknown keys: {sorted(unknown)}")
    return value


def build_enricher(
    *, store: Any, pool: Any, block: Mapping[str, Any], audit: Any
) -> Any:
    """Compose W2 lazily; absent model configuration still records rules-only."""
    from umrs.security_watch.enrichment import SecurityWatchEnricher
    from umrs.security_watch.read_tools import ReadOnlyTools

    model = _service_block(block, "models")
    log = _service_block(block, "loki")
    transport = (
        GatewayModelTransport(
            base_url=str(model["base_url"]),
            token_env=str(model.get("token_env") or "UMRS_SECURITY_WATCH_MODEL_TOKEN"),
        )
        if model.get("base_url")
        else None
    )
    readers = status_readers(pool)
    if log.get("base_url"):
        readers["loki_logs"] = LokiReader(
            base_url=str(log["base_url"]),
            token_env=str(log.get("token_env") or "UMRS_SECURITY_WATCH_LOKI_TOKEN"),
        )

    def tools(
        incident: Any, source: str, connections: Mapping[str, Any]
    ) -> ReadOnlyTools:
        return ReadOnlyTools(incident, source, {**readers, **connections})

    return SecurityWatchEnricher(
        store=store,
        models=IncidentModelService(transport, audit),
        tool_factory=tools,
        audit=audit,
    )
