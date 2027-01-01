"""ModelEvalBackend (WP-09 round 2, ADR-047 EXEC-2).

Runs ``model_eval`` durable jobs: a bench suite (``.jsonl`` with rows
``{prompt, expected, metric?}``) driven against the target READY/DEGRADED
endpoint (the same discovery pattern as every other executor on this host).
One attempt per bench; terminal maps completed/cancelled/failed with
counter evidence — pass/fail COUNTS, never a synthesized verdict.

Spec contract (strictly validated):

    target_model: string    — catalog endpoint name (required)
    bench_ref:              — one of:
        bench: [ {prompt, expected, metric?}, ... ] (inline cap 500 rows)
        bench_file: "s3://bucket/key" → .jsonl rows (dicts with a `prompt`
                    and `expected` string; optional per-row `metric` key)
    metric_default?: string — fallback metric when a row has none:
        `exact_trim` (default), `contains`, `regex`, or `token_f1` — equality
        after strip/case, substring match, full-match, or case-folded
        whitespace-token multiset F1 (never fabricated from transport errors).

Output: ``jobs/<job_id>/attempt_<n>/eval_results.jsonl`` — one row per bench
item with prompt echo, expected echo, model output, metric used, and a
per-row ``score`` field; attempt metrics carry the counters
(rows_total/rows_ok/rows_failed + pass_count/fail_count at the 0.5 threshold)
and per-metric ``mean_scores`` (no judgment sentiment text).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..orchestrator.endpoint_registry import EndpointStatus, get_registry
from ..orchestrator.registry_route import uses_site_key
from ..shared.storage.project_storage import resolve_bucket_store
from ..shared.storage.s3_config import get_s3_config
from .batch_infer import _run_one_row
from .download_safety import DownloadCancelledError, register_cancel_listener
from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker

logger = logging.getLogger(__name__)

_MAX_INLINE_ROWS = 500
# S3 bench files have a finite default limit of 1 MiB. Read one extra byte so
# oversized objects are rejected before UTF-8 decoding or JSONL parsing.
_MAX_BENCH_FILE_BYTES = 1024 * 1024
_VALID_METRICS = ("exact_trim", "contains", "regex", "token_f1")


@dataclass
class EvalTaskContext:
    """Per-attempt eval context."""

    job_id: str
    attempt_id: str
    attempt_no: int
    project_id: str
    target_model: str
    bench: list[dict[str, str]]
    bench_file: str
    metric_default: str
    endpoint_host: str
    endpoint_port: int
    endpoint_model: str
    endpoint_tier: str
    uses_site_key: bool = False
    progress: dict[str, Any] = field(default_factory=dict)


def _normalize_metric(name: Any, default: str, expected: str | None = None) -> str:
    candidate = str(name or "").strip().lower() or default
    if candidate not in _VALID_METRICS:
        raise ValueError(
            f"unknown metric {candidate!r}; valid: {', '.join(_VALID_METRICS)}"
        )
    if candidate == "regex" and expected is not None:
        try:
            re.compile(expected.strip())
        except re.error as exc:
            raise ValueError(f"invalid regex pattern {expected!r}: {exc}") from exc
    return candidate


def _score(metric: str, expected: str, output: str) -> float:
    """Deterministic row-score in [0, 1]."""
    if metric == "exact_trim":
        return 1.0 if expected.strip().casefold() == output.strip().casefold() else 0.0
    if metric == "contains":
        return 1.0 if expected.strip() in output else 0.0
    if metric == "regex":
        try:
            return 1.0 if re.fullmatch(expected.strip(), output.strip()) else 0.0
        except re.error:
            return 0.0
    if metric == "token_f1":
        return _token_f1(expected, output)
    return 0.0


def _token_f1(expected: str, output: str) -> float:
    """Score case-folded, whitespace-delimited tokens as a multiset."""
    expected_tokens = expected.casefold().split()
    output_tokens = output.casefold().split()
    if not expected_tokens or not output_tokens:
        return 1.0 if not expected_tokens and not output_tokens else 0.0
    matched = sum((Counter(expected_tokens) & Counter(output_tokens)).values())
    if not matched:
        return 0.0
    precision = matched / len(output_tokens)
    recall = matched / len(expected_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _build_summary(rows: list[dict[str, Any]], total: int) -> dict[str, Any]:
    """Build counters and mean scores without counting unscored rows."""
    scores_by_metric: dict[str, list[float]] = {}
    rows_ok = 0
    pass_count = 0
    fail_count = 0
    for row in rows:
        if row["ok"]:
            rows_ok += 1
        score = row.get("score")
        if score is None:
            continue
        scores_by_metric.setdefault(row["metric"], []).append(row["score"])
        if score >= 0.5:
            pass_count += 1
        elif score < 0.5:
            fail_count += 1
    return {
        "rows_total": total,
        "rows_done": len(rows),
        "rows_ok": rows_ok,
        "rows_failed": len(rows) - rows_ok,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "mean_scores": {
            metric: sum(scores) / len(scores)
            for metric, scores in scores_by_metric.items()
        },
    }


def _validate_bench_row(row: Any) -> dict[str, str]:
    """Single bench-row shape validation (errors detail their row when broken)."""
    if not isinstance(row, dict):
        raise ValueError("bench row must be a dict")
    prompt = row.get("prompt")
    expected = row.get("expected")
    if (
        not isinstance(prompt, str)
        or not isinstance(expected, str)
        or not prompt
        or not expected
    ):
        raise ValueError("bench row requires non-empty `prompt` and `expected` strings")
    return {
        "prompt": prompt,
        "expected": expected,
        "metric": str(row.get("metric") or ""),
    }


def _validate_inline_bench(bench: Any) -> list[dict[str, str]]:
    """Inline bench lane: shape + cap + per-row well-formedness."""
    if not isinstance(bench, list):
        raise ValueError("spec.bench must be a list of rows")
    if len(bench) > _MAX_INLINE_ROWS:
        raise ValueError(f"spec.bench capped at {_MAX_INLINE_ROWS} inline rows")
    return [_validate_bench_row(row) for row in bench]


def _validate_input(
    spec: dict[str, Any],
) -> tuple[str, list[dict[str, str]]]:
    """Strict input lane validation → (bench_file, inline_rows)."""
    bench = spec.get("bench")
    bench_file = str(spec.get("bench_file") or "").strip()
    if (not bench_file) and (not bench):
        raise ValueError("model_eval requires spec.bench OR spec.bench_file")
    if bench_file and bench:
        raise ValueError(
            "model_eval accepts only one input lane (bench_file XOR bench)"
        )
    if bench is None:
        return bench_file, []
    return bench_file, _validate_inline_bench(bench)


def _load_bench_file(
    bench_file: str, client: Any, metric_default: str = "exact_trim"
) -> list[dict[str, str]]:
    """Read complete model-eval rows instead of BatchInfer's prompt-only rows."""
    if not bench_file.startswith("s3://"):
        raise ValueError("bench_file must be an s3:// URI")
    bucket, _, key = bench_file[len("s3://") :].partition("/")
    raw = client.get_object(Bucket=bucket, Key=key)["Body"].read(
        _MAX_BENCH_FILE_BYTES + 1
    )
    if len(raw) > _MAX_BENCH_FILE_BYTES:
        raise ValueError(f"bench_file exceeds {_MAX_BENCH_FILE_BYTES}-byte limit")
    body = raw.decode("utf-8")
    rows: list[dict[str, str]] = []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(rows) >= _MAX_INLINE_ROWS:
            raise ValueError(f"bench_file capped at {_MAX_INLINE_ROWS} file rows")
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"bench file row not json: {exc}") from exc
        row = _validate_bench_row(parsed)
        _normalize_metric(row["metric"], metric_default, row["expected"])
        rows.append(row)
    if not rows:
        raise ValueError("bench_file contains no usable rows")
    return rows


def _load_bench_inline(ctx: EvalTaskContext) -> list[dict[str, str]]:
    """Context bench rows — inline rows OR rows from the s3 bench file."""
    if ctx.bench:
        return list(ctx.bench)
    bucket, _sep, _key = ctx.bench_file.removeprefix("s3://").partition("/")
    default = get_s3_config()
    store = resolve_bucket_store(bucket, ctx.project_id or None, default=default)
    return _load_bench_file(ctx.bench_file, store.get_client(), ctx.metric_default)


def _validate_regex_metrics(bench: list[dict[str, str]], metric_default: str) -> None:
    for row in bench:
        _normalize_metric(row["metric"], metric_default, row["expected"])


def _resolve_ready_endpoint(project_id: str, target_model: str) -> Any:
    """The project's READY/DEGRADED endpoint serving the model, through the
    one gated resolver (gap D-63): a sensitive project is refused a public
    passthrough row by name (``RegistryRouteRefused``, 2026-12-24)."""
    from umrs.orchestrator.registry_route import resolve_registry_endpoint

    rows = get_registry().list_all(
        project_id=project_id,
        status_filter=[EndpointStatus.READY, EndpointStatus.DEGRADED],
    )
    endpoint = resolve_registry_endpoint(project_id, target_model, role="any", rows=rows)
    if endpoint is None:
        raise ValueError(
            f"no READY/DEGRADED endpoint for model {target_model!r} under project {project_id!r}"
        )
    return endpoint


def _build_context(job: Job, attempt: JobAttempt) -> EvalTaskContext:
    """Strict validation chain → execution context."""
    spec = job.spec or {}
    target_model = str(spec.get("target_model") or "").strip()
    if not target_model:
        raise ValueError(
            "model_eval requires spec.target_model (endpoint catalog name)"
        )
    project_id = job.project_id or spec.get("project_id") or ""
    bench_file, bench = _validate_input(spec)
    metric_default = _normalize_metric(spec.get("metric_default") or "", "exact_trim")
    _validate_regex_metrics(bench, metric_default)
    endpoint = _resolve_ready_endpoint(project_id, target_model)
    return EvalTaskContext(
        job_id=job.job_id,
        attempt_id=attempt.attempt_id,
        attempt_no=attempt.attempt_no,
        project_id=project_id,
        target_model=target_model,
        bench=bench,
        bench_file=bench_file,
        metric_default=metric_default,
        endpoint_host=endpoint.host,
        endpoint_port=endpoint.port,
        endpoint_model=endpoint.model,
        endpoint_tier=str(
            endpoint.metadata.get("tier") or endpoint.metadata.get("owner_type") or ""
        ),
        uses_site_key=uses_site_key(endpoint),
    )


class ModelEvalTaskRegistry:
    """In-flight eval context registry (same shape as the other executors)."""

    def __init__(self) -> None:
        self._tasks: dict[str, EvalTaskContext] = {}
        self._lock = asyncio.Lock()

    async def register(self, ctx: EvalTaskContext) -> None:
        async with self._lock:
            self._tasks[ctx.attempt_id] = ctx

    async def get(self, attempt_id: str) -> EvalTaskContext | None:
        async with self._lock:
            return self._tasks.get(attempt_id)

    async def remove(self, attempt_id: str) -> EvalTaskContext | None:
        async with self._lock:
            return self._tasks.pop(attempt_id, None)


_eval_registry: ModelEvalTaskRegistry | None = None


def get_eval_registry() -> ModelEvalTaskRegistry:
    """Get or create the global eval registry."""
    global _eval_registry
    if _eval_registry is None:
        _eval_registry = ModelEvalTaskRegistry()
    return _eval_registry


async def _upload_eval_results(ctx: EvalTaskContext, rows: list[dict[str, Any]]) -> str:
    """Write eval_results.jsonl under the attempt scope. Returns the key."""
    from .attempt_credentials import scope_prefix_for

    default = get_s3_config()
    config = resolve_bucket_store(default.bucket, ctx.project_id or None, default=default)
    client = config.get_client()
    key = f"{scope_prefix_for(ctx.job_id, ctx.attempt_no)}eval_results.jsonl"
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


async def _upload_partial_eval_results(
    ctx: EvalTaskContext, rows: list[dict[str, Any]]
) -> str | None:
    """Best-effort result upload; cancellation remains cancellation if S3 fails."""
    if not rows:
        return None
    try:
        return await _upload_eval_results(ctx, rows)
    except Exception:
        logger.exception("could not preserve partial eval results for %s", ctx.attempt_id)
        return None


def _record_partial_eval_results(
    ctx: EvalTaskContext, rows: list[dict[str, Any]], s3_key: str | None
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


class ModelEvalBackend:
    """Executor for model_eval jobs (ADR-047 EXEC-2)."""

    def __init__(
        self,
        eval_registry: ModelEvalTaskRegistry | None = None,
        model: str = "model_eval",
    ) -> None:
        self.eval_registry = eval_registry or get_eval_registry()
        self._model_tag = model
        self._handles: dict[str, asyncio.Task] = {}
        self._cancelled: set[str] = set()
        register_cancel_listener(self._on_durable_cancel)

    @property
    def backend_name(self) -> str:
        return self._model_tag

    def _on_durable_cancel(self, job_id: str) -> None:
        """Cancel-bus listener (6b-3b shape): our eval attempts get interrupted."""
        for attempt_id, ctx in list(self.eval_registry._tasks.items()):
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
        """Submit one eval attempt (inline asyncio; the loop drives the rows)."""
        ctx = _build_context(job, attempt)
        await self.eval_registry.register(ctx)
        self._handles[attempt.attempt_id] = asyncio.create_task(self._execute(ctx))
        logger.info(
            "Submitted model_eval: job=%s attempt=%s target=%s backend=%s",
            job.job_id,
            attempt.attempt_id,
            ctx.target_model,
            self.backend_name,
        )
        return attempt.attempt_id

    def _driver_context(self, ctx: EvalTaskContext) -> Any:
        """LLM-driver shape consumed by `_run_one_row` (holds endpoint fields only)."""
        from .batch_infer import BatchTaskContext

        return BatchTaskContext(
            job_id=ctx.job_id,
            attempt_id=ctx.attempt_id,
            attempt_no=ctx.attempt_no,
            project_id=ctx.project_id,
            model=ctx.target_model,
            prompts_ref="",
            prompts=[],
            max_content_len=8000,
            continue_on_error=True,
            endpoint_host=ctx.endpoint_host,
            endpoint_port=ctx.endpoint_port,
            endpoint_model=ctx.endpoint_model,
            endpoint_tier=ctx.endpoint_tier,
            uses_site_key=ctx.uses_site_key,
        )

    async def _upload_final_results(
        self, ctx: EvalTaskContext, rows: list[dict[str, Any]]
    ) -> str:
        """Preserve a cancellation that arrives before or during the final upload."""
        try:
            s3_key = await _upload_eval_results(ctx, rows)
        except Exception as exc:
            if ctx.attempt_id not in self._cancelled:
                raise
            raise DownloadCancelledError(f"attempt {ctx.attempt_id} cancelled") from exc
        if ctx.attempt_id in self._cancelled:
            raise DownloadCancelledError(f"attempt {ctx.attempt_id} cancelled")
        return s3_key

    async def _drive_rows(
        self, ctx: EvalTaskContext
    ) -> tuple[list[dict[str, Any]], str]:
        """Bench-row loop (cancel-aware, progress counters only)."""
        import httpx

        rows: list[dict[str, Any]] = []
        bench_rows = _load_bench_inline(ctx)
        total = len(bench_rows)
        driver_ctx = self._driver_context(ctx)
        try:
            async with httpx.AsyncClient() as client:
                for row in bench_rows:
                    if ctx.attempt_id in self._cancelled:
                        raise DownloadCancelledError(f"attempt {ctx.attempt_id} cancelled")
                    metric = _normalize_metric(row.get("metric") or "", ctx.metric_default)
                    out = await _run_one_row(client, driver_ctx, row["prompt"])
                    score = None
                    error_text = out.get("error", "")
                    if out["ok"]:
                        score = _score(metric, row["expected"], out["output"])
                    result_row = {
                        "ok": out["ok"],
                        "error": error_text,
                        "prompt": row["prompt"],
                        "expected": row["expected"],
                        "output": out.get("output", ""),
                        "metric": metric,
                        "score": score,
                    }
                    if out.get("usage"):
                        result_row["usage"] = out["usage"]
                    rows.append(result_row)
                    self._refresh_progress(ctx, rows, total)
            s3_key = await self._upload_final_results(ctx, rows)
        except (DownloadCancelledError, asyncio.CancelledError):
            s3_key = await _upload_partial_eval_results(ctx, rows)
            if s3_key is not None:
                ctx.progress = {**ctx.progress, "s3_key": s3_key}
                _record_partial_eval_results(ctx, rows, s3_key)
            raise
        except Exception:
            s3_key = await _upload_partial_eval_results(ctx, rows)
            _record_partial_eval_results(ctx, rows, s3_key)
            raise
        return rows, s3_key

    async def _execute(self, ctx: EvalTaskContext) -> None:
        """Run the bench rows; never fabrication a score from a broken row."""
        try:
            rows, s3_key = await self._drive_rows(ctx)
            ctx.progress = {**ctx.progress, "status": "completed", "s3_key": s3_key}
            _record_partial_eval_results(ctx, rows, s3_key)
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
            logger.exception("model_eval failed for %s", ctx.attempt_id)
            ctx.progress = {**ctx.progress, "status": "failed", "error": str(exc)}
        finally:
            self._cancelled.discard(ctx.attempt_id)
            self._handles.pop(ctx.attempt_id, None)

    @staticmethod
    def _refresh_progress(
        ctx: EvalTaskContext, rows: list[dict[str, Any]], total: int
    ) -> None:
        """Per-row progress payload with counters and per-metric means."""
        ctx.progress = _build_summary(rows, total)


class ModelEvalStatusChecker(BackendStatusChecker):
    """Read progress now; release terminal state after the monitor commits it."""

    def __init__(self, eval_registry: ModelEvalTaskRegistry | None = None) -> None:
        self.eval_registry = eval_registry

    @property
    def job_type(self) -> JobType:
        return JobType.MODEL_EVAL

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
            self.eval_registry if self.eval_registry is not None else get_eval_registry()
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
            self.eval_registry if self.eval_registry is not None else get_eval_registry()
        )
        await registry.remove(attempt.attempt_id)


def create_model_eval_backend() -> ModelEvalBackend:
    """Factory hook for composition composition."""
    return ModelEvalBackend()


def create_model_eval_status_checker() -> ModelEvalStatusChecker:
    """Factory hook for the composite status checker."""
    return ModelEvalStatusChecker()
