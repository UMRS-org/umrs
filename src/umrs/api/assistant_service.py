"""UMRS Assistant Service (ADR-012).

OpenAI-compatible, project-aware conversational surface that runs **inside**
mini-RiVault, co-located with LiteLLM/vLLM and the RAG service.

This service implements the "Assistant API" surface described in ADR-012:

- It exposes an OpenAI-compatible ``POST /v1/chat/completions`` endpoint so that
  any OpenAI-format client (OpenWebUI, ``r4 chat``, the TUI, IDE integrations)
  can consume it unchanged.
- It accepts a **per-request** ``project_id`` (never launch-bound) and, when
  present, augments the conversation with retrieved project knowledge by calling
  the co-located RAG service. RAG therefore stays *inside* mini-RiVault, per
  INV-09 / ADR-006.
- It **forwards** the (optionally augmented) request to the upstream
  OpenAI-compatible endpoint (LiteLLM), which remains a swappable implementation
  of the OpenAI contract.
- It exposes ``GET /manifest`` for capability discovery.

Boundary notes:
- This is the *augmented* surface. The raw OpenAI passthrough
  (``/gw/llm/v1/*`` → LiteLLM) remains a first-class public surface; the two are
  parallel products, not successive generations.
- The service holds no durable state. Persistent conversation/memory is owned by
  UMRS; this service consumes those APIs and never duplicates them.
- Augmentation is best-effort and fails open to a plain passthrough: any RAG
  error results in the original messages being forwarded unchanged.

Upstream gate (ADR-062, gap D-63; 2026-12-25):
- The upstream is classed by its host alone
  (``umrs.shared.endpoint_locality.url_locality``: no DNS, no database). A
  loopback or private address, a single-label service name (``litellm``) and
  a host on the site's ``UMRS_INSTITUTIONAL_PROVIDER_HOSTS`` are local. Every
  other host is public, a dotted internal name that is not on that list and a
  URL with userinfo included.
- A public upstream is refused when the service starts, and again on each
  request, unless ``ASSISTANT_ALLOW_PUBLIC_UPSTREAM=1``.
- With that opt-in the service is a plain passthrough: it never calls RAG, and
  a request that names a project (``project_id`` in the body at any depth, in
  the query string or in an ``X-Project-Id`` header) is refused 403
  ``assistant.project_needs_site_model``. This service cannot read a project's
  data class, so every project is treated as sensitive.
- No redirect of the upstream is followed; a 3xx answer is a 502.
- ``ASSISTANT_ALLOW_PUBLIC_UPSTREAM``: owner, the site operator; to be
  reviewed by 2027-06-30 (drop it once a public model is reachable as an
  endpoint-registry row only).
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from umrs.shared.endpoint_locality import url_locality
from umrs.shared.project_data_class import url_host

__version__ = "0.1.0"

# Request keys that are Assistant-API extensions and must be stripped before the
# payload is forwarded to the upstream OpenAI-compatible endpoint.
_ASSISTANT_ONLY_KEYS = ("project_id", "rag", "rag_top_k", "rag_threshold")

#: The one opt-in for a public upstream. Only the exact value ``1`` counts.
ALLOW_PUBLIC_UPSTREAM_ENV = "ASSISTANT_ALLOW_PUBLIC_UPSTREAM"

PROJECT_NEEDS_SITE_MODEL = "assistant.project_needs_site_model"
PUBLIC_UPSTREAM_REFUSED = "assistant.public_upstream_refused"
UPSTREAM_REDIRECT = "assistant.upstream_redirect"
INVALID_REQUEST = "assistant.invalid_request"


@dataclass(frozen=True)
class AssistantConfig:
    """Runtime configuration resolved from the environment.

    Resolved per request (not cached) so tests and redeploys observe env changes.
    """

    upstream_base_url: str
    upstream_api_key: str
    rag_url: str
    default_model: str | None
    request_timeout: float
    # The gate's two inputs. The defaults fail closed: a config built without
    # them is a public upstream with no opt-in.
    upstream_locality: str = "public"
    allow_public_upstream: bool = False

    @property
    def upstream_is_local(self) -> bool:
        return self.upstream_locality == "local"


def _resolve_config() -> AssistantConfig:
    """Resolve Assistant Service configuration from the environment."""
    upstream_base_url = os.getenv(
        "ASSISTANT_UPSTREAM_BASE_URL", "http://litellm:4000/v1"
    ).rstrip("/")

    upstream_api_key = ""
    for env_name in (
        "ASSISTANT_UPSTREAM_API_KEY",
        "LITELLM_MASTER_KEY",
        "VLLM_API_KEY",
    ):
        value = os.getenv(env_name)
        if value:
            upstream_api_key = value
            break

    rag_url = os.getenv("ASSISTANT_RAG_URL", "http://localhost:8081").rstrip("/")
    default_model = os.getenv("ASSISTANT_DEFAULT_MODEL")
    request_timeout = float(os.getenv("ASSISTANT_REQUEST_TIMEOUT", "120"))

    return AssistantConfig(
        upstream_base_url=upstream_base_url,
        upstream_api_key=upstream_api_key,
        rag_url=rag_url,
        default_model=default_model,
        request_timeout=request_timeout,
        upstream_locality=url_locality(upstream_base_url),
        allow_public_upstream=os.getenv(ALLOW_PUBLIC_UPSTREAM_ENV) == "1",
    )


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


# =============================================================================
# Upstream gate (pure: reads the config and the request, no network)
# =============================================================================


def upstream_refusal(config: AssistantConfig) -> str | None:
    """Why the upstream must not be dialled, or None when it may be.

    The message names the host only: an upstream URL may carry credentials.
    """
    if config.upstream_is_local or config.allow_public_upstream:
        return None
    host = url_host(config.upstream_base_url) or "(a URL whose host cannot be read)"
    return (
        f"ASSISTANT_UPSTREAM_BASE_URL names {host}, which is outside the site "
        "(ADR-062). Point it at the site's own model, add the institution's own "
        "host to UMRS_INSTITUTIONAL_PROVIDER_HOSTS, or set "
        f"{ALLOW_PUBLIC_UPSTREAM_ENV}=1 to serve requests that name no project"
    )


def check_upstream_at_start(config: AssistantConfig) -> None:
    """Refuse to start on a public upstream that the site did not opt in to."""
    refusal = upstream_refusal(config)
    if refusal:
        raise RuntimeError(f"assistant service refused to start: {refusal}")


def _is_project_key(key: Any) -> bool:
    """``project_id`` in any spelling: ``projectId``, ``Project-ID``, ``X-Project-Id``."""
    name = str(key).lower().replace("_", "").replace("-", "")
    return name in ("projectid", "xprojectid")


def _names_a_project(value: Any) -> bool:
    """A value under a project key counts unless it is empty or an object
    (an object there is a tool's parameter schema, and is searched itself)."""
    if value is None or isinstance(value, dict):
        return False
    return bool(str(value).strip())


def body_names_project(body: Any) -> bool:
    """True when a project key carries a value anywhere in the JSON body."""
    pending = [body]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            if any(_is_project_key(k) and _names_a_project(v) for k, v in item.items()):
                return True
            pending.extend(item.values())
    return False


def _pairs_name_project(pairs: Iterable[tuple[str, str]]) -> bool:
    return any(_is_project_key(key) and _names_a_project(value) for key, value in pairs)


def request_names_project(request: Request, body: Any) -> bool:
    """A project named in the body, the query string or a header."""
    return (
        body_names_project(body)
        or _pairs_name_project(request.query_params.multi_items())
        or _pairs_name_project(request.headers.items())
    )


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code, content={"error": {"code": code, "message": message}}
    )


def _is_redirect(status_code: int) -> bool:
    return 300 <= status_code < 400


_REDIRECT_MESSAGE = "the upstream answered with a redirect, which is never followed"


# =============================================================================
# Pure helpers (unit-testable, no network)
# =============================================================================


def _message_text(content: Any) -> str | None:
    """Normalize an OpenAI message ``content`` (string or content parts) to text."""
    if isinstance(content, str):
        return content if content.strip() else None
    if isinstance(content, list):
        text = " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
        return text or None
    return None


def extract_last_user_query(messages: list[dict[str, Any]]) -> str | None:
    """Return the content of the most recent ``user`` message, or None."""
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        text = _message_text(msg.get("content"))
        if text:
            return text
    return None


def _fit_sources_to_budget(
    sources: list[dict[str, Any]], max_context_tokens: int
) -> list[str]:
    """Render sources to numbered entries that fit within a token budget."""
    chars_per_token = 4  # rough approximation, mirrors r4 SDK inject_context
    parts: list[str] = []
    used_tokens = 0
    for i, source in enumerate(sources, 1):
        content = str(source.get("content", "")).strip()
        if not content:
            continue
        entry = f"[{i}] {content}"
        entry_tokens = len(entry) // chars_per_token
        if used_tokens + entry_tokens > max_context_tokens:
            remaining = max_context_tokens - used_tokens
            if remaining > 50:
                parts.append(entry[: remaining * chars_per_token] + "...")
            break
        parts.append(entry)
        used_tokens += entry_tokens
    return parts


def _source_label(source: dict[str, Any], index: int) -> str:
    metadata = source.get("metadata") or {}
    return str(metadata.get("source") or metadata.get("s3_object") or f"doc-{index}")


def build_context_block(
    sources: list[dict[str, Any]],
    *,
    max_context_tokens: int = 2000,
    context_prefix: str = "\n\n---\nRelevant context:\n",
    context_suffix: str = "\n---\n",
) -> str:
    """Assemble a context block from retrieved sources within a token budget.

    ``sources`` items are expected to carry a ``content`` field and an optional
    ``metadata`` dict. Returns an empty string when there is nothing to inject.
    """
    if not sources:
        return ""

    parts = _fit_sources_to_budget(sources, max_context_tokens)
    if not parts:
        return ""

    labels = [
        _source_label(source, i) for i, source in enumerate(sources[: len(parts)], 1)
    ]
    return (
        context_prefix
        + "\n".join(parts)
        + context_suffix
        + "Sources: "
        + ", ".join(labels)
    )


def inject_context_into_messages(
    messages: list[dict[str, Any]], context_block: str
) -> list[dict[str, Any]]:
    """Merge a context block into the system message (or prepend a new one)."""
    if not context_block:
        return messages

    merged: list[dict[str, Any]] = []
    system_found = False
    for msg in messages:
        if msg.get("role") == "system" and not system_found:
            merged.append(
                {
                    "role": "system",
                    "content": str(msg.get("content", "")) + context_block,
                }
            )
            system_found = True
        else:
            merged.append(msg)

    if not system_found:
        merged.insert(
            0,
            {
                "role": "system",
                "content": f"You are a helpful assistant.{context_block}",
            },
        )
    return merged


# =============================================================================
# Network helpers (thin, mockable)
# =============================================================================


async def retrieve_context(
    config: AssistantConfig,
    query: str,
    *,
    project_id: str | None,
    top_k: int,
    threshold: float,
) -> list[dict[str, Any]]:
    """Call the co-located RAG service and return matching sources.

    Best-effort: returns an empty list on any error so the caller can fall back
    to a plain passthrough. ``project_id`` is mapped to the RAG ``xp_name`` scope
    (best-effort in increment 1; project→RAG scoping is refined later).
    """
    payload: dict[str, Any] = {"query": query, "top_k": top_k}
    if project_id:
        payload["xp_name"] = project_id

    try:
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
            resp = await client.post(f"{config.rag_url}/rag/search", json=payload)
        if resp.status_code != 200:
            return []
        results = resp.json().get("results", [])
    except Exception:
        return []

    sources: list[dict[str, Any]] = []
    for item in results:
        if float(item.get("score", 0.0)) < threshold:
            continue
        sources.append(
            {"content": item.get("content", ""), "metadata": item.get("metadata", {})}
        )
    return sources


async def augment_messages(
    config: AssistantConfig,
    messages: list[dict[str, Any]],
    *,
    project_id: str | None,
    top_k: int,
    threshold: float,
) -> list[dict[str, Any]]:
    """Inject retrieved project context into ``messages`` (fails open)."""
    query = extract_last_user_query(messages)
    if not query:
        return messages
    sources = await retrieve_context(
        config, query, project_id=project_id, top_k=top_k, threshold=threshold
    )
    return inject_context_into_messages(messages, build_context_block(sources))


# =============================================================================
# FastAPI application
# =============================================================================


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Class the upstream once before the first request is accepted."""
    check_upstream_at_start(_resolve_config())
    yield


app = FastAPI(title="UMRS Assistant Service", version=__version__, lifespan=_lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "assistant"}


@app.get("/manifest")
def manifest() -> dict[str, Any]:
    """Advertise this endpoint's conversational capabilities (ADR-012).

    The manifest exposes *capabilities* (boolean flags) rather than
    implementation details.  Clients discover what the Assistant Service
    can do without needing to know about LiteLLM, vLLM, or RAG internals.
    """
    config = _resolve_config()
    # On a public upstream the service is a plain passthrough (see the gate).
    augmented = config.upstream_is_local
    return {
        "service": "assistant",
        "version": __version__,
        "surfaces": {
            "chat": "/v1/chat/completions",
            "models": "/v1/models",
            "manifest": "/manifest",
            "health": "/health",
        },
        "capabilities": {
            "assistant": True,
            "rag": augmented,
            "project_aware": augmented,
            "streaming": True,
            "vision": False,
            "mcp": False,
            "tools": False,
        },
        "default_model": config.default_model,
    }


@app.get("/v1/models")
async def list_models() -> JSONResponse:
    """Proxy the upstream model list.

    #209: on probe failure, return 503 with an error body instead of a 200
    synthetic one-entry list — model pickers were caching a model that may
    not be running as if it were live.
    """
    config = _resolve_config()
    refusal = upstream_refusal(config)
    if refusal:
        return _error(503, PUBLIC_UPSTREAM_REFUSED, refusal)
    probe_error: str | None = None
    try:
        async with httpx.AsyncClient(
            timeout=5.0, trust_env=False, follow_redirects=False
        ) as client:
            resp = await client.get(
                f"{config.upstream_base_url}/models",
                headers=_auth_headers(config.upstream_api_key),
            )
        if resp.status_code == 200:
            return JSONResponse(content=resp.json())
        probe_error = f"upstream returned {resp.status_code}"
    except Exception as exc:
        probe_error = str(exc)
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": "upstream model list unavailable",
                "detail": probe_error,
                "configured_default_model": config.default_model,
                "degraded": True,
            }
        },
    )


def _chat_refusal(
    config: AssistantConfig, request: Request, body: Any
) -> JSONResponse | None:
    """The gate of one chat request, before anything is retrieved or sent."""
    refusal = upstream_refusal(config)
    if refusal:
        return _error(503, PUBLIC_UPSTREAM_REFUSED, refusal)
    if not isinstance(body, dict):
        return _error(400, INVALID_REQUEST, "the request body must be a JSON object")
    if not config.upstream_is_local and request_names_project(request, body):
        return _error(
            403,
            PROJECT_NEEDS_SITE_MODEL,
            "this assistant forwards to a model outside the site, so it serves no "
            "request that names a project (ADR-062). Use the project's site model",
        )
    if "model" not in body and not config.default_model:
        return _error(
            400,
            INVALID_REQUEST,
            "model is required when ASSISTANT_DEFAULT_MODEL is not configured",
        )
    return None


async def _read_json(request: Request) -> Any:
    try:
        return await request.json()
    except (ValueError, RecursionError):  # not JSON, or nested too deeply
        return None


async def _augmented_messages(
    config: AssistantConfig, body: dict[str, Any]
) -> list[dict[str, Any]] | None:
    """The messages with project context, or None when nothing is retrieved.

    Nothing is retrieved for a public upstream: site knowledge never leaves
    the site, whether or not the request names a project.
    """
    messages = body.get("messages") or []
    wanted = body.get("rag", True) and isinstance(messages, list) and messages
    if not wanted or not config.upstream_is_local:
        return None
    return await augment_messages(
        config,
        messages,
        project_id=body.get("project_id"),
        top_k=int(body.get("rag_top_k", 3)),
        threshold=float(body.get("rag_threshold", 0.7)),
    )


async def _forward(
    config: AssistantConfig, url: str, payload: dict[str, Any], headers: dict[str, str]
) -> JSONResponse:
    try:
        async with httpx.AsyncClient(
            timeout=config.request_timeout, trust_env=False, follow_redirects=False
        ) as client:
            resp = await client.post(url, json=payload, headers=headers)
    except Exception as exc:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"upstream request failed: {exc}"}},
        )
    if _is_redirect(resp.status_code):
        return _error(502, UPSTREAM_REDIRECT, _REDIRECT_MESSAGE)
    return JSONResponse(status_code=resp.status_code, content=resp.json())


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    """OpenAI-compatible chat completion with optional project-aware RAG.

    Accepts the standard OpenAI body plus Assistant-API extensions:
    ``project_id``, ``rag`` (default true), ``rag_top_k``, ``rag_threshold``.
    The upstream gate (module docstring) runs first, for the streaming path too.
    """
    config = _resolve_config()
    body = await _read_json(request)
    refused = _chat_refusal(config, request, body)
    if refused is not None:
        return refused

    augmented = await _augmented_messages(config, body)
    if augmented is not None:
        body["messages"] = augmented

    # Strip Assistant-only extensions before forwarding to the OpenAI upstream.
    forward_body = {k: v for k, v in body.items() if k not in _ASSISTANT_ONLY_KEYS}
    forward_body.setdefault("model", config.default_model)

    url = f"{config.upstream_base_url}/chat/completions"
    headers = _auth_headers(config.upstream_api_key)

    if forward_body.get("stream"):
        return StreamingResponse(
            _stream_upstream(config, url, forward_body, headers),
            media_type="text/event-stream",
        )
    return await _forward(config, url, forward_body, headers)


async def _stream_upstream(
    config: AssistantConfig,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
):
    """Proxy a streaming (SSE) chat completion from the upstream endpoint."""
    async with (
        httpx.AsyncClient(
            timeout=None, trust_env=False, follow_redirects=False
        ) as client,
        client.stream("POST", url, json=payload, headers=headers) as resp,
    ):
        if _is_redirect(resp.status_code):
            error = {"error": {"code": UPSTREAM_REDIRECT, "message": _REDIRECT_MESSAGE}}
            yield f"data: {json.dumps(error)}\n\n".encode()
            return
        async for chunk in resp.aiter_raw():
            if chunk:
                yield chunk


def main() -> None:
    import uvicorn

    bind_host = os.getenv("ASSISTANT_BIND_HOST", "127.0.0.1")
    bind_port = int(os.getenv("ASSISTANT_PORT", "8090"))
    uvicorn.run(
        "umrs.api.assistant_service:app", host=bind_host, port=bind_port, reload=False
    )


__all__ = [
    "ALLOW_PUBLIC_UPSTREAM_ENV",
    "PROJECT_NEEDS_SITE_MODEL",
    "PUBLIC_UPSTREAM_REFUSED",
    "AssistantConfig",
    "app",
    "augment_messages",
    "body_names_project",
    "build_context_block",
    "check_upstream_at_start",
    "extract_last_user_query",
    "inject_context_into_messages",
    "main",
    "retrieve_context",
    "upstream_refusal",
]
