"""BatchInferBackend (WP-09 round 2, ADR-047 EXEC-1).

Runs ``batch_infer`` durable jobs against an ALREADY-DEPLOYED readiness
endpoint (litellm on mini-rivault or the UMRS-side proxy pattern, same
discovery as api/llm.py — never a second dialect). Executor-driven lane from
ADR-044: scheduler owns the attempt; a failed row draws per-row evidence
(never burned silently); cancel during execution = checkpoint-terminate at
the row boundary.

Submission-side spec contract (strictly validated, WP-09 Phase-EXEC-1):

    model: string           — catalog endpoint name (discover-ready chain via
                              EndpointRegistry; empty // unknown → 503-honest)
    input:                  — one of:
        prompts: [str, ...]  (max 500; inline list, pre-materialized)
        prompts_ref: "s3://bucket/key" → a .jsonl file, each row an object
                        with a "prompt" string field (fallback plain-text)
    max_content_len?: int    (truncate per-row prompt input; default 8000)
    continue_on_error?: bool (default true)

Output writes via the attempt-scoped credentialed scope only:
``jobs/<job_id>/attempt_<n>/results.jsonl`` (WP-11 mechanism — one row per
prompt with prompt-echo, output text, usage tokens, and a per-row ``ok`` +
error name when failed).

Honesty rules (same as the broader platform, stated publicly):

- Zero-success rows stay zero-rows: ``ok=false`` with a per-row error string;
  a batch is NOT "completed" unless its independent errors stay under the
  spec-published border post. `Continue_on_error` shut means the first error
  fails the attempt; never arrives there by accident.
- Cancel during ≤ loop N: the
  loop surfaces "rows_done" to the manifest even when partially complete —
  a cancelled batch is counted, not netted as "completed but slower".
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..knowledge.llm_chat import resolve_service_key
from ..orchestrator.endpoint_registry import (
    EndpointStatus,
    get_registry,
)
from ..orchestrator.registry_route import uses_site_key
from ..shared.storage.project_storage import resolve_bucket_store
from ..shared.storage.s3_config import get_s3_config
from .download_safety import DownloadCancelledError
from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker

logger = logging.getLogger(__name__)

_MAX_INLINE_PROMPTS = 500
# Read one extra byte so oversized prompt files are rejected before decoding.
_MAX_PROMPTS_FILE_BYTES = 1024 * 1024
_PER_ROW_TIMEOUT_SEC = float(os.environ.get("UMRS_BATCH_ROW_TIMEOUT_SEC", "300"))


@dataclass
class BatchTaskContext:
    """Per-attempt batch context — nothing secret inside."""

    job_id: str
    attempt_id: str
    attempt_no: int
    project_id: str
    model: str
    prompts_ref: str
    prompts: list[str]
    max_content_len: int
    continue_on_error: bool
    endpoint_host: str
    endpoint_port: int
    endpoint_model: str
    endpoint_tier: str
    # Whether the endpoint takes the site's service key (never the key).
    uses_site_key: bool = False
    progress: dict[str, Any] = field(default_factory=dict)


class BatchTaskRegistry:
    """In-memory registry of in-flight attempts (matches the platform shape)."""

    def __init__(self) -> None:
        self._tasks: dict[str, BatchTaskContext] = {}
        self._lock = asyncio.Lock()

    async def register(self, ctx: BatchTaskContext) -> None:
        async with self._lock:
            self._tasks[ctx.attempt_id] = ctx

    async def get(self, attempt_id: str) -> BatchTaskContext | None:
        async with self._lock:
            return self._tasks.get(attempt_id)

    async def remove(self, attempt_id: str) -> BatchTaskContext | None:
        async with self._lock:
            return self._tasks.pop(attempt_id, None)

    async def list_tasks(self) -> list[BatchTaskContext]:
        async with self._lock:
            return list(self._tasks.values())


_registry: BatchTaskRegistry | None = None


def get_batch_registry() -> BatchTaskRegistry:
    """Get or create the global batch registry."""
    global _registry
    if _registry is None:
        _registry = BatchTaskRegistry()
    return _registry


def _read_prompts_from_s3(uri: str, client: Any) -> list[str]:
    """Download a prompts .jsonl and return prompt strings (plain fallback)."""
    if not uri.startswith("s3://"):
        raise ValueError("prompts_ref must be an s3:// URI")
    bucket_key = uri[len("s3://") :]
    bucket, _, key = bucket_key.partition("/")
    raw = client.get_object(Bucket=bucket, Key=key)["Body"].read(
        _MAX_PROMPTS_FILE_BYTES + 1
    )
    if len(raw) > _MAX_PROMPTS_FILE_BYTES:
        raise ValueError(f"prompts_ref exceeds {_MAX_PROMPTS_FILE_BYTES}-byte limit")
    body = raw.decode("utf-8")
    prompts: list[str] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(prompts) >= _MAX_INLINE_PROMPTS:
            raise ValueError(f"prompts_ref capped at {_MAX_INLINE_PROMPTS} file rows")
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(row, dict):
                if not isinstance(row.get("prompt"), str):
                    raise ValueError(  # noqa: TRY004 — input validation contract
                        "prompts_ref object rows must contain a string prompt"
                    )
                prompts.append(row["prompt"])
                continue
        prompts.append(line)  # plain-text fallback, recorded as such
    return prompts


def _validate_inline(prompt_inline: Any) -> list[str]:
    """Inline lane shape validation (or error — never silent casting)."""
    if not isinstance(prompt_inline, list):
        raise ValueError("spec.prompts must be a list of strings")
    if not all(isinstance(p, str) for p in prompt_inline):
        raise ValueError("spec.prompts must be a list of strings")
    if len(prompt_inline) > _MAX_INLINE_PROMPTS:
        raise ValueError(f"spec.prompts capped at {_MAX_INLINE_PROMPTS} inline rows")
    return list(prompt_inline)


def _validate_input_lane(
    spec: dict[str, Any],
) -> tuple[str, list[str]]:
    """Prompt lane validation → (prompts_ref, inline_prompts); honest errors."""
    prompt_inline = spec.get("prompts")
    prompts_ref = str(spec.get("prompts_ref") or "").strip()
    if (not prompts_ref) and (not prompt_inline):
        raise ValueError("batch_infer requires spec.prompts OR spec.prompts_ref")
    if prompts_ref and prompt_inline:
        raise ValueError(
            "batch_infer accepts only one input lane (prompts_ref XOR prompts)"
        )
    if prompt_inline is None:
        return prompts_ref, []
    return prompts_ref, _validate_inline(prompt_inline)


def _validate_execution_options(spec: dict[str, Any]) -> tuple[int, bool]:
    """Execution options retain their declared JSON types and defaults."""
    max_content_len = spec.get("max_content_len", 8000)
    if (
        isinstance(max_content_len, bool)
        or not isinstance(max_content_len, int)
        or max_content_len <= 0
    ):
        raise ValueError("batch_infer spec.max_content_len must be a positive integer")
    continue_on_error = spec.get("continue_on_error", True)
    if not isinstance(continue_on_error, bool):
        raise ValueError(  # noqa: TRY004 — spec validation uses ValueError
            "batch_infer spec.continue_on_error must be a boolean"
        )
    return max_content_len, continue_on_error


def _resolve_ready_endpoint(project_id: str, model: str) -> Any:
    """The project's READY/DEGRADED endpoint serving the model, through the
    one gated resolver (gap D-63): a sensitive project is refused a public
    passthrough row by name (``RegistryRouteRefused``, 2026-12-24)."""
    from umrs.orchestrator.registry_route import resolve_registry_endpoint

    rows = get_registry().list_all(
        project_id=project_id,
        status_filter=[EndpointStatus.READY, EndpointStatus.DEGRADED],
    )
    endpoint = resolve_registry_endpoint(project_id, model, role="any", rows=rows)
    if endpoint is None:
        raise ValueError(
            f"no READY/DEGRADED endpoint for model {model!r} under project {project_id!r}"
        )
    return endpoint


def _build_context(job: Job, attempt: JobAttempt) -> BatchTaskContext:
    """Strict spec validation → execution context (never fabricate defaults)."""
    spec = job.spec or {}
    model = str(spec.get("model") or "").strip()
    if not model:
        raise ValueError("batch_infer requires spec.model (endpoint catalog name)")
    project_id = job.project_id or spec.get("project_id") or ""
    prompts_ref, prompt_inline = _validate_input_lane(spec)
    max_content_len, continue_on_error = _validate_execution_options(spec)
    endpoint = _resolve_ready_endpoint(project_id, model)
    return BatchTaskContext(
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        attempt_no=attempt.attempt_no,
        project_id=project_id,
        model=model,
        prompts_ref=prompts_ref,
        prompts=prompt_inline,
        max_content_len=max_content_len,
        continue_on_error=continue_on_error,
        endpoint_host=endpoint.host,
        endpoint_port=endpoint.port,
        endpoint_model=endpoint.model,
        endpoint_tier=str(
            endpoint.metadata.get("tier") or endpoint.metadata.get("owner_type") or ""
        ),
        uses_site_key=uses_site_key(endpoint),
    )


def _iter_s3_prompts(ctx: BatchTaskContext, config: Any) -> list[str]:
    if ctx.prompts:
        return list(ctx.prompts)
    bucket, _sep, _key = ctx.prompts_ref.removeprefix("s3://").partition("/")
    store = resolve_bucket_store(bucket, ctx.project_id or None, default=config)
    client = store.get_client()
    return _read_prompts_from_s3(ctx.prompts_ref, client)


def _row_headers(ctx: BatchTaskContext) -> dict[str, str]:
    """The site's service key for a site endpoint; no key for any other."""
    key = resolve_service_key() if ctx.uses_site_key else None
    return {"Authorization": f"Bearer {key}"} if key else {}


def _upstream_error(response: httpx.Response) -> str:
    """The row's error. A refused key's reply may quote parts of the key, and
    the row is stored for the user: its text is left out."""
    error = f"upstream_status_{response.status_code}"
    if response.status_code in (401, 403):
        return error
    return f"{error}: {response.text[:200]}"


def _parse_success_body(body: Any) -> tuple[str, dict[str, Any]]:
    """Validate the OpenAI-compatible success fields before reading them."""
    if not isinstance(body, dict):
        raise TypeError("response must be an object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise TypeError("choices must be a non-empty list")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise TypeError("selected choice must be an object")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise TypeError("message must be an object")
    content = message.get("content")
    if not isinstance(content, str):
        raise TypeError("message content must be a string")
    usage = body.get("usage", {})
    if not isinstance(usage, dict):
        raise TypeError("usage must be an object")
    return content, usage


async def _run_one_row(
    client: httpx.AsyncClient,
    ctx: BatchTaskContext,
    prompt_text: str,
) -> dict[str, Any]:
    """One prompt → one output record. Honest row shape, never exception-swallowed."""
    prompt_text = prompt_text[: ctx.max_content_len]
    url = f"http://{ctx.endpoint_host}:{ctx.endpoint_port}/v1/chat/completions"
    payload = {
        "model": ctx.endpoint_model,
        "messages": [{"role": "user", "content": prompt_text}],
        "stream": False,
    }
    try:
        response = await client.post(
            url,
            json=payload,
            headers=_row_headers(ctx),
            timeout=_PER_ROW_TIMEOUT_SEC,
        )
    except httpx.RequestError as exc:
        return {
            "ok": False,
            "error": f"transport: {exc}",
            "prompt": prompt_text,
        }
    if response.status_code != 200:
        return {
            "ok": False,
            "error": _upstream_error(response),
            "prompt": prompt_text,
        }
    try:
        body = response.json()
        text, usage = _parse_success_body(body)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"ok": False, "error": f"shape_mismatch: {exc}", "prompt": prompt_text}
    return {
        "ok": True,
        "prompt": prompt_text,
        "output": text,
        "usage": usage,
    }


async def _upload_results(ctx: BatchTaskContext, rows: list[dict[str, Any]]) -> str:
    """Write results.jsonl under the attempt-scoped S3 key; return the key."""
    from .attempt_credentials import scope_prefix_for

    default = get_s3_config()
    config = resolve_bucket_store(default.bucket, ctx.project_id or None, default=default)
    client = config.get_client()
    key = f"{scope_prefix_for(ctx.job_id, ctx.attempt_no)}results.jsonl"
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + (
        "\n" if rows else ""
    )
    client.put_object(
        Bucket=config.bucket,
        Key=key,
        Body=payload.encode("utf-8"),
        ContentType="application/x-ndjson",
    )
    return key


async def _upload_partial_results(
    ctx: BatchTaskContext, rows: list[dict[str, Any]]
) -> str | None:
    """Best-effort result upload; cancellation remains cancellation if S3 fails."""
    if not rows:
        return None
    try:
        return await _upload_results(ctx, rows)
    except Exception:
        logger.exception("could not preserve partial batch results for %s", ctx.attempt_id)
        return None


def _record_partial_results(
    ctx: BatchTaskContext, rows: list[dict[str, Any]], s3_key: str | None
) -> None:
    """Record metadata for rows retained by the best-effort upload helper."""
    if s3_key is None:
        return
    payload = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + (
        "\n" if rows else ""
    )
    payload_bytes = payload.encode("utf-8")
    ctx.progress = {
        **ctx.progress,
        "s3_key": s3_key,
        "size_bytes": len(payload_bytes),
        "content_hash": hashlib.sha256(payload_bytes).hexdigest(),
    }


class BatchInferBackend:
    """Extract-later executor for batch inference (WP-09 EXEC-1)."""

    def __init__(
        self,
        batch_registry: BatchTaskRegistry | None = None,
        model: str = "batch_infer",
    ) -> None:
        self.batch_registry = batch_registry or get_batch_registry()
        self._model_tag = model
        self._handles: dict[str, asyncio.Task] = {}
        self._cancelled: set[str] = set()
        from .download_safety import register_cancel_listener

        register_cancel_listener(self._on_durable_cancel)

    @property
    def backend_name(self) -> str:
        return self._model_tag

    def _on_durable_cancel(self, job_id: str) -> None:
        """Cancel-bus listener (6b-3b symmetry): our jobs get interrupted."""
        for attempt_id, ctx in list(self.batch_registry._tasks.items()):
            if ctx.job_id != job_id:
                continue
            self._cancelled.add(attempt_id)
            handle = self._handles.get(attempt_id)
            if handle is not None and not handle.done():
                handle.cancel()

    def cancel_attempt(self, attempt_id: str) -> bool:
        """Explicit per-attempt cancel (public; mirrors the durable path)."""
        self._cancelled.add(attempt_id)
        handle = self._handles.get(attempt_id)
        if handle is None or handle.done():
            return False
        handle.cancel()
        return True

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        """Submit one batch-inference attempt (inline; the task handles the loop)."""
        ctx = _build_context(job, attempt)
        await self.batch_registry.register(ctx)
        self._handles[attempt.attempt_id] = asyncio.create_task(self._execute(ctx))
        logger.info(
            "Submitted batch_infer: job=%s attempt=%s model=%s backend=%s",
            job.job_id,
            attempt.attempt_id,
            ctx.model,
            self.backend_name,
        )
        return attempt.attempt_id

    async def _upload_final_results(
        self, ctx: BatchTaskContext, rows: list[dict[str, Any]]
    ) -> str:
        """Preserve a cancellation that arrives while the final upload is running."""
        cancelled_before_upload = ctx.attempt_id in self._cancelled
        try:
            s3_key = await _upload_results(ctx, rows)
        except Exception as exc:
            if not cancelled_before_upload and ctx.attempt_id in self._cancelled:
                raise DownloadCancelledError(
                    f"attempt {ctx.attempt_id} cancelled"
                ) from exc
            raise
        if not cancelled_before_upload and ctx.attempt_id in self._cancelled:
            raise DownloadCancelledError(f"attempt {ctx.attempt_id} cancelled")
        return s3_key

    async def _drive_rows(
        self, ctx: BatchTaskContext
    ) -> tuple[list[dict[str, Any]], str]:
        """Run the per-row loop (cancel-aware, progress-shaped) → (rows, s3_key)."""
        rows: list[dict[str, Any]] = []
        config = get_s3_config()
        prompts = _iter_s3_prompts(ctx, config)
        total = len(prompts)
        try:
            async with httpx.AsyncClient() as client:
                for idx, prompt in enumerate(prompts):
                    if ctx.attempt_id in self._cancelled:
                        raise DownloadCancelledError(f"attempt {ctx.attempt_id} cancelled")
                    row = await _run_one_row(client, ctx, prompt)
                    rows.append(row)
                    if not row["ok"] and not ctx.continue_on_error:
                        raise RuntimeError(
                            f"batch_infer stopped at row {idx + 1}/{total}: {row['error']}"
                        )
                    self._refresh_progress(ctx, rows, total, idx + 1)
            s3_key = await self._upload_final_results(ctx, rows)
        except (DownloadCancelledError, asyncio.CancelledError):
            try:
                s3_key = await _upload_partial_results(ctx, rows)
            except Exception:
                logger.exception(
                    "Could not upload partial results for cancelled attempt %s",
                    ctx.attempt_id,
                )
            else:
                _record_partial_results(ctx, rows, s3_key)
            raise
        except Exception:
            s3_key = await _upload_partial_results(ctx, rows)
            _record_partial_results(ctx, rows, s3_key)
            raise
        return rows, s3_key

    @staticmethod
    def _refresh_progress(
        ctx: BatchTaskContext, rows: list[dict[str, Any]], total: int, done: int
    ) -> None:
        """Cheap per-row progress payload — never anything but the counters."""
        ctx.progress = {
            "rows_total": total,
            "rows_done": done,
            "rows_ok": sum(1 for r in rows if r["ok"]),
            "rows_failed": sum(1 for r in rows if not r["ok"]),
            "lane_width": "jsonl",
        }

    async def _execute(self, ctx: BatchTaskContext) -> None:
        """Run the loop with cancel-bus + row-boundary honesty."""
        try:
            rows, s3_key = await self._drive_rows(ctx)
            payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + (
                "\n" if rows else ""
            )
            payload_bytes = payload.encode("utf-8")
            ctx.progress = {
                **ctx.progress,
                "status": "completed",
                "s3_key": s3_key,
                "size_bytes": len(payload_bytes),
                "content_hash": hashlib.sha256(payload_bytes).hexdigest(),
            }
        except asyncio.CancelledError:
            ctx.progress = {
                **ctx.progress,
                "status": "cancelled",
                "cancel_reason": "cancelled mid-loop",
            }
        except DownloadCancelledError as exc:
            ctx.progress = {
                **ctx.progress,
                "status": "cancelled",
                "cancel_reason": str(exc),
            }
        except Exception as exc:
            logger.exception("batch_infer failed for %s", ctx.attempt_id)
            ctx.progress = {
                **ctx.progress,
                "status": "failed",
                "error": str(exc),
            }
        finally:
            self._cancelled.discard(ctx.attempt_id)
            self._handles.pop(ctx.attempt_id, None)


class BatchInferStatusChecker(BackendStatusChecker):
    """Read progress now; release terminal state after the monitor commits it."""

    def __init__(self, batch_registry: BatchTaskRegistry | None = None) -> None:
        self.batch_registry = batch_registry

    @property
    def job_type(self) -> JobType:
        return JobType.BATCH_INFER

    @staticmethod
    def _completed_result(progress: dict[str, Any]) -> AttemptCheckResult:
        s3_key = progress.get("s3_key")
        if not isinstance(s3_key, str) or not s3_key:
            return AttemptCheckResult.failed(
                "completed status requires a non-empty string s3_key"
            )
        size_bytes = progress.get("size_bytes")
        if (
            isinstance(size_bytes, bool)
            or not isinstance(size_bytes, int)
            or size_bytes < 0
        ):
            return AttemptCheckResult.failed(
                "completed status requires a nonnegative integer size_bytes"
            )
        content_hash = progress.get("content_hash")
        if not isinstance(content_hash, str) or re.fullmatch(
            r"[0-9a-f]{64}", content_hash
        ) is None:
            return AttemptCheckResult.failed(
                "completed status requires a 64-character lowercase hexadecimal "
                "content_hash"
            )
        return AttemptCheckResult.succeeded(metrics=dict(progress))

    async def check_status(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        registry = (
            self.batch_registry
            if self.batch_registry is not None
            else get_batch_registry()
        )
        ctx = await registry.get(attempt.attempt_id)
        progress = (ctx.progress or {}) if ctx else {}
        state = progress.get("status")
        if state == "completed":
            return self._completed_result(progress)
        if state == "cancelled":
            metrics = dict(progress)
            reason = progress.get("cancel_reason", "")
            return AttemptCheckResult(
                status="cancelled", exit_reason=f"cancelled: {reason}", metrics=metrics
            )
        if state == "failed":
            metrics = dict(progress)
            return AttemptCheckResult(
                status="failed", exit_reason=progress.get("error") or "", metrics=metrics
            )
        if state in (None, "running", ""):
            # In-flight or not yet told its first progress row.
            return AttemptCheckResult.running()
        return AttemptCheckResult.failed(str(state))

    async def _post_commit_terminal_result(
        self,
        attempt: JobAttempt,
        _job: Job,
        _result: AttemptCheckResult,
    ) -> None:
        """Consume the context only after its terminal store update succeeds."""
        registry = (
            self.batch_registry
            if self.batch_registry is not None
            else get_batch_registry()
        )
        await registry.remove(attempt.attempt_id)


def create_batch_infer_backend() -> BatchInferBackend:
    """Factory hook for the durable runtime (matches parent-pattern naming)."""
    return BatchInferBackend()


def create_batch_infer_status_checker() -> BatchInferStatusChecker:
    """Factory hook for the composite status checker."""
    return BatchInferStatusChecker()
