"""
Model Download Backend Adapter (U-821 - U-825).

Provides:
- ModelDownloadBackend: Submits model download jobs
- ModelDownloadStatusChecker: Tracks download progress
- HuggingFace download with token support
- Auto-registration in model catalog on completion
- Progress tracking in job_attempts.metrics

See DEVELOPMENT_OBJECTIVES.md Section 1.9 for design details.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from .download_safety import DownloadCancelledError
from .model_download_sources import download_from_huggingface
from .model_download_state import (
    DownloadProgress,
    DownloadSource,
    DownloadTaskContext,
    DownloadTaskRegistry,
    _download_task_context_from_attempt,
    get_download_registry,
    recover_download_registry_from_job_store,
)
from .models import Job, JobAttempt, JobType
from .monitor import AttemptCheckResult, BackendStatusChecker
from .scheduler import OrchestratorBackend

if TYPE_CHECKING:
    from umrs.model_registry.models import ModelCapabilities
    from umrs.model_registry.store import ModelStore, PathValidator

logger = logging.getLogger(__name__)


def _notify_download_progress(
    progress_callback: Callable[[DownloadProgress], None] | None,
    progress: DownloadProgress,
) -> None:
    if progress_callback:
        progress_callback(progress)


def _resolve_s3_destination(
    target_path: Path, key: str, prefix: str
) -> tuple[str, Path]:
    """Return a safe relative name and resolved destination for an S3 key."""
    if not key.startswith(prefix):
        raise ValueError(f"S3 object key has an invalid relative path: {key}")

    rel_path = key[len(prefix) :]
    if prefix and not prefix.endswith("/") and rel_path.startswith("/"):
        # One slash separates a prefix without a trailing slash from its child.
        rel_path = rel_path[1:]

    if not rel_path or Path(rel_path).is_absolute():
        raise ValueError(f"S3 object key has an invalid relative path: {key}")

    local_path = (target_path / rel_path).resolve()
    try:
        local_path.relative_to(target_path)
    except ValueError as exc:
        raise ValueError(f"S3 object key escapes target directory: {key}") from exc

    return rel_path, local_path


__all__ = [
    "DownloadProgress",
    "DownloadSource",
    "DownloadTaskContext",
    "DownloadTaskRegistry",
    "ModelDownloadBackend",
    "ModelDownloadStatusChecker",
    "create_model_download_backend",
    "create_model_download_status_checker",
    "download_from_huggingface",
    "get_download_registry",
    "recover_download_registry_from_job_store",
]


# =============================================================================
# ModelDownloadBackend (U-821)
# =============================================================================


class ModelDownloadBackend(OrchestratorBackend):
    """
    Backend adapter for model download jobs.

    Submits model download tasks and tracks progress.
    Auto-registers models in the catalog upon successful download.
    """

    def __init__(
        self,
        model_store: ModelStore,
        path_validator: PathValidator,
        download_registry: DownloadTaskRegistry | None = None,
        default_hf_token: str | None = None,
    ):
        """
        Initialize adapter.

        Args:
            model_store: Model registry store for auto-registration
            path_validator: Validates target paths
            download_registry: Task registry (uses global if None)
            default_hf_token: Default HuggingFace token from environment
        """
        self.model_store = model_store
        self.path_validator = path_validator
        self.download_registry = download_registry or get_download_registry()
        self.default_hf_token = default_hf_token or os.environ.get("HF_TOKEN")
        # 6b-3b cancellability substrate (2026-09-11): attempt-level asyncio
        # task handles + a cancel-bus listener so a durable cancel IS an
        # interrupt, not only a status flip. S3/HTTP/local chunk loops honour
        # mid-flight; the HF opacity is named (single blocking snapshot call).
        self._handles: dict[str, asyncio.Task] = {}
        self._cancelled_attempts: set[str] = set()

        from .download_safety import register_cancel_listener

        register_cancel_listener(self._on_durable_cancel)

    @property
    def backend_name(self) -> str:
        return "model_download"

    def _validate_target_path(self, target_path: str) -> None:
        """Validate a target path against the configured model policy."""
        if self.path_validator.is_allowed(target_path):
            return

        from umrs.model_registry.store import PathNotAllowedError

        raise PathNotAllowedError(
            target_path,
            self.path_validator.allowed_patterns,
        )

    def _assert_download_venue(self, ctx) -> None:
        """Refuse venues that would wedge the host (6b-3a live lesson, 2026-09-09).

        A download target on the container OVERLAY (data0) turns a 100+ GiB
        model into CoW upper-layer copies and wedged the front disk at 100%
        once already. A venue with too little free space for a whole model
        would look fine today and die on day 5. Both are checked BEFORE a
        single byte is written — a path can satisfy the registry policy and
        still be physically wrong.
        """
        from .download_safety import assert_download_safe

        assert_download_safe(ctx.target_path)

    def _on_durable_cancel(self, job_id: str) -> None:
        """Cancel-bus listener: our registered jobs get INTERRUPTED (6b-3b)."""
        for attempt_id, ctx in list(self.download_registry._tasks.items()):
            if getattr(ctx, "job_id", "") != job_id:
                continue
            self._cancelled_attempts.add(attempt_id)
            handle = self._handles.get(attempt_id)
            if handle is not None and not handle.done():
                handle.cancel()

    def cancel_attempt(self, attempt_id: str) -> bool:
        """Explicit attempt-level cancel hook (public; mirrors durable path)."""
        self._cancelled_attempts.add(attempt_id)
        handle = self._handles.get(attempt_id)
        if handle is None or handle.done():
            return False
        handle.cancel()
        return True

    def _raise_if_cancelled(self, attempt_id: str) -> None:
        """Mid-loop cancellation check (runs from any progress callback)."""
        if attempt_id in self._cancelled_attempts:
            from .download_safety import DownloadCancelledError

            raise DownloadCancelledError(f"attempt {attempt_id} cancelled")

    async def _execute_download(self, ctx: DownloadTaskContext) -> None:
        """Execute the download task (with the 6b-3 venue assertion)."""
        try:
            self._assert_download_venue(ctx)
        except asyncio.CancelledError:
            await self._record_cancellation(ctx, "cancelled before first byte")
            return
        except (OSError, RuntimeError) as e:
            logger.error("download venue refused for %s: %s", ctx.attempt_id, e)
            ctx.progress.status = "failed"
            ctx.progress.error_message = f"venue: {e}"
            await self.download_registry.update_progress(ctx.attempt_id, ctx.progress)
            # A refused venue is a failed download too: no permanent staging
            # row (2026-10-27: data0's root fs under the 20 GiB floor left one).
            self._rollback_staged_model(ctx)
            return
        await self._execute_download_inner(ctx)

    async def _record_cancellation(self, ctx: DownloadTaskContext, reason: str) -> None:
        """Terminal cancelled record — honest cancel, not failed-status swap."""
        ctx.progress.status = "cancelled"
        ctx.progress.error_message = reason
        try:
            await self.download_registry.update_progress(ctx.attempt_id, ctx.progress)
        finally:
            self._rollback_staged_model(ctx)

    def _create_download_context(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> DownloadTaskContext:
        """Create a download context from durable job and attempt records."""
        ctx = _download_task_context_from_attempt(
            job,
            attempt,
            hf_token=job.spec.get("hf_token") or self.default_hf_token,
        )
        self._validate_target_path(ctx.target_path)
        return ctx

    async def submit_job(
        self,
        job: Job,
        attempt: JobAttempt,
    ) -> str:
        """
        Submit a model download job.

        Job spec should contain:
        - source: "huggingface", "s3", "http", or "local"
        - source_id: Repository ID or URL
        - target_path: Where to download (validated)
        - model_name: Name for the model in catalog
        - scope: "system", "project", or "user"
        - hf_token: Optional HuggingFace token (or use default)
        - revision: Optional revision/branch
        - metadata: Optional additional metadata

        Returns:
            Task ID (same as attempt_id for tracking)
        """
        ctx = self._create_download_context(job, attempt)

        # Register task
        await self.download_registry.register(ctx)

        # Start download in background (keep the handle: cancel needs a hook).
        self._handles[attempt.attempt_id] = asyncio.create_task(
            self._execute_download(ctx)
        )

        logger.info(
            f"Submitted model download: job={job.job_id} "
            f"attempt={attempt.attempt_id} source={ctx.source_id} "
            f"target={ctx.target_path}"
        )

        return attempt.attempt_id

    async def _execute_download_inner(self, ctx: DownloadTaskContext) -> None:
        """Execute the download work dispatch + terminal bookkeeping."""
        try:
            # Update progress callback
            async def update_progress(progress: DownloadProgress) -> None:
                self._raise_if_cancelled(ctx.attempt_id)
                await self.download_registry.update_progress(
                    ctx.attempt_id,
                    progress,
                )

            # Dispatch to source-specific downloader
            if ctx.source == DownloadSource.HUGGINGFACE:
                progress = await download_from_huggingface(
                    repo_id=ctx.source_id,
                    target_path=ctx.target_path,
                    token=ctx.hf_token,
                    revision=ctx.metadata.get("revision"),
                    progress_callback=lambda p: asyncio.create_task(update_progress(p)),
                )
            elif ctx.source == DownloadSource.S3:
                progress = await self._download_from_s3(ctx)
            elif ctx.source == DownloadSource.HTTP:
                progress = await self._download_from_http(
                    ctx,
                    progress_callback=lambda p: asyncio.create_task(update_progress(p)),
                )
            elif ctx.source == DownloadSource.LOCAL:
                progress = await self._copy_from_local(ctx)
            else:
                progress = DownloadProgress(
                    status="failed",
                    error_message=f"Unsupported source: {ctx.source.value}",
                )

            ctx.progress = progress
            await self.download_registry.update_progress(ctx.attempt_id, progress)

            # Auto-register on success (U-824)
            if progress.status == "completed":
                await self._auto_register_model(ctx, progress)
            else:
                self._rollback_staged_model(ctx)

        except asyncio.CancelledError:
            # The task handle caught the task.cancel — honest cancelled
            # terminal, never a silent prefers-failed swap.
            await self._record_cancellation(ctx, "cancelled mid-download")
        except DownloadCancelledError as exc:
            await self._record_cancellation(ctx, str(exc))
        except Exception as e:
            logger.exception(f"Download failed for {ctx.attempt_id}: {e}")
            ctx.progress.status = "failed"
            ctx.progress.error_message = str(e)
            await self.download_registry.update_progress(
                ctx.attempt_id,
                ctx.progress,
            )

    def _rollback_staged_model(self, ctx: DownloadTaskContext) -> None:
        """Remove the ``staging`` catalog entry for a failed/cancelled download.

        Without this a failed attempt leaves a permanent ``staging`` row that
        blocks re-registering the same model name (dedupe check) and misleads
        users into thinking a download is still in flight.
        """
        try:
            from umrs.model_registry.models import ModelScope, ModelStatus

            metadata = ctx.metadata or {}
            model_id = metadata.get("model_id")
            model = None
            if model_id:
                model = self.model_store.get_model(model_id)
            elif ctx.model_name and ctx.scope:
                model = self.model_store.get_model_by_name(
                    ctx.model_name,
                    ModelScope(ctx.scope),
                )
            if model and model.status == ModelStatus.STAGING:
                self.model_store.delete_model(model.model_id)
                logger.info(
                    "Rolled back staged model %s (%s) after download status %s",
                    model.name,
                    model.model_id,
                    ctx.progress.status,
                )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Rollback of staged model for %s failed: %s", ctx.attempt_id, exc
            )

    async def _auto_register_model(
        self,
        ctx: DownloadTaskContext,
        progress: DownloadProgress,
    ) -> None:
        """
        Auto-register model in catalog after successful download (U-824).
        """
        from umrs.model_registry.models import (
            ModelScope,
            ModelStatus,
            ModelType,
            ServingProfile,
        )

        try:
            metadata = ctx.metadata or {}
            existing_model_id = metadata.get("model_id")
            if existing_model_id:
                self.model_store.update_status(existing_model_id, ModelStatus.AVAILABLE)
                # Auto-detect and update capabilities on existing model
                self._detect_and_update_capabilities(existing_model_id, ctx.target_path)
                logger.info(
                    "Marked model %s available after %s -> %s",
                    existing_model_id,
                    ctx.source_id,
                    ctx.target_path,
                )
                return

            scope = ModelScope(ctx.scope)

            serving_profile = ServingProfile.from_dict(
                metadata.get("serving_profile") or {}
            )
            model_type = ModelType(metadata.get("model_type", "llm"))

            self.model_store.create_model(
                name=ctx.model_name,
                scope=scope,
                storage_ref=ctx.target_path,
                model_type=model_type,
                owner_id=metadata.get("owner_id") if scope == ModelScope.USER else None,
                project_id=metadata.get("project_id")
                if scope == ModelScope.PROJECT
                else None,
                huggingface_id=metadata.get("huggingface_id"),
                description=metadata.get("description"),
                serving_profile=serving_profile,
                capabilities=self._detect_capabilities(ctx.target_path),
                status=ModelStatus.AVAILABLE,
                ctx=None,
            )

            logger.info(
                "Auto-registered model %s at %s after download completion",
                ctx.model_name,
                ctx.target_path,
            )

        except Exception as e:
            logger.warning(f"Failed to auto-register model {ctx.model_name}: {e}")
            # Don't fail the download - model can be registered manually

    def _detect_capabilities(self, model_path: str) -> ModelCapabilities | None:
        """Detect model capabilities from downloaded files."""
        try:
            from umrs.model_registry.detect import detect_capabilities

            return detect_capabilities(model_path)
        except Exception as e:
            logger.debug("Capability detection failed for %s: %s", model_path, e)
            return None

    def _detect_and_update_capabilities(self, model_id: str, model_path: str) -> None:
        """Detect capabilities and merge into the existing model entry."""
        try:
            from umrs.model_registry.detect import merge_detected_capabilities

            model = self.model_store.get_model(model_id)
            if not model:
                return
            merged = merge_detected_capabilities(
                model.capabilities,
                model_path,
                model_name=model.name,
            )
            if merged.to_dict() == model.capabilities.to_dict():
                return
            self.model_store.update_capabilities(model_id, merged)
            logger.info(
                "Auto-detected capabilities for model %s: family=%s, tools=%s, vision=%s",
                model_id,
                merged.model_family,
                merged.supports_tool_calling,
                merged.supports_vision,
            )
        except Exception as e:
            logger.debug("Failed to update capabilities for %s: %s", model_id, e)

    async def _download_from_s3(
        self,
        ctx: DownloadTaskContext,
    ) -> DownloadProgress:
        """Download from S3-compatible storage."""
        progress = DownloadProgress(
            started_at=datetime.now(timezone.utc),
            status="downloading",
        )

        try:
            # Parse S3 URI: s3://bucket/prefix
            # source_id should be like "bucket/prefix" or full "s3://bucket/prefix"
            source = ctx.source_id
            source = source.removeprefix("s3://")

            parts = source.split("/", 1)
            if len(parts) < 2:
                raise ValueError(f"Invalid S3 path: {ctx.source_id}")

            bucket = parts[0]
            prefix = parts[1]

            # Use boto3 for S3 downloads
            import boto3

            s3 = boto3.client("s3")

            # List objects
            paginator = s3.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=bucket, Prefix=prefix)

            files_to_download = []
            total_bytes = 0
            target_path = Path(ctx.target_path).resolve()

            for page in pages:
                for obj in page.get("Contents", []):
                    key = obj["Key"]
                    size = obj["Size"]
                    rel_path, local_path = _resolve_s3_destination(
                        target_path, key, prefix
                    )
                    files_to_download.append((key, rel_path, size, local_path))
                    total_bytes += size

            progress.total_files = len(files_to_download)
            progress.total_bytes = total_bytes

            # Download files
            os.makedirs(ctx.target_path, exist_ok=True)

            for key, rel_path, size, local_path in files_to_download:
                os.makedirs(local_path.parent, exist_ok=True)

                progress.current_file = rel_path
                s3.download_file(bucket, key, str(local_path))

                progress.downloaded_files += 1
                progress.downloaded_bytes += size
                progress.updated_at = datetime.now(timezone.utc)

            progress.status = "completed"
            progress.updated_at = datetime.now(timezone.utc)
            return progress

        except Exception as e:
            progress.status = "failed"
            progress.error_message = f"S3 download failed: {e!s}"
            return progress

    async def _download_from_http(
        self,
        ctx: DownloadTaskContext,
        progress_callback: Callable[[DownloadProgress], None] | None = None,
    ) -> DownloadProgress:
        """Download from HTTP/HTTPS URL."""
        progress = DownloadProgress(
            started_at=datetime.now(timezone.utc),
            status="downloading",
        )

        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.get(ctx.source_id) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status}: {resp.reason}")

                    # Get content length if available
                    total_size = resp.content_length or 0
                    progress.total_bytes = total_size
                    progress.total_files = 1

                    # Determine filename
                    filename = ctx.source_id.split("/")[-1].split("?")[0]
                    if not filename:
                        filename = "model.bin"

                    os.makedirs(ctx.target_path, exist_ok=True)
                    target_file = os.path.join(ctx.target_path, filename)

                    progress.current_file = filename
                    progress.updated_at = datetime.now(timezone.utc)
                    _notify_download_progress(progress_callback, progress)

                    # Download with progress
                    downloaded = 0
                    chunk_size = 1024 * 1024  # 1MB chunks

                    with open(target_file, "wb") as f:
                        async for chunk in resp.content.iter_chunked(chunk_size):
                            f.write(chunk)
                            downloaded += len(chunk)
                            progress.downloaded_bytes = downloaded
                            progress.updated_at = datetime.now(timezone.utc)
                            _notify_download_progress(progress_callback, progress)

                    progress.downloaded_files = 1
                    progress.status = "completed"
                    progress.updated_at = datetime.now(timezone.utc)
                    _notify_download_progress(progress_callback, progress)
                    return progress

        except Exception as e:
            progress.status = "failed"
            progress.error_message = f"HTTP download failed: {e!s}"
            progress.updated_at = datetime.now(timezone.utc)
            _notify_download_progress(progress_callback, progress)
            return progress

    async def _copy_from_local(
        self,
        ctx: DownloadTaskContext,
    ) -> DownloadProgress:
        """Copy from local path (admin only)."""
        progress = DownloadProgress(
            started_at=datetime.now(timezone.utc),
            status="downloading",
        )

        try:
            source_path = ctx.source_id
            if not os.path.exists(source_path):
                raise FileNotFoundError(f"Source not found: {source_path}")

            # Calculate size
            total_size = 0
            file_count = 0
            if os.path.isfile(source_path):
                total_size = os.path.getsize(source_path)
                file_count = 1
            else:
                for root, _dirs, files in os.walk(source_path):
                    for f in files:
                        fp = os.path.join(root, f)
                        total_size += os.path.getsize(fp)
                        file_count += 1

            progress.total_files = file_count
            progress.total_bytes = total_size

            # Copy
            if os.path.isfile(source_path):
                os.makedirs(ctx.target_path, exist_ok=True)
                filename = os.path.basename(source_path)
                shutil.copy2(source_path, os.path.join(ctx.target_path, filename))
                progress.downloaded_files = 1
                progress.downloaded_bytes = total_size
            else:
                # Copy directory tree
                await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: shutil.copytree(
                        source_path,
                        ctx.target_path,
                        dirs_exist_ok=True,
                    ),
                )
                progress.downloaded_files = file_count
                progress.downloaded_bytes = total_size

            progress.status = "completed"
            progress.updated_at = datetime.now(timezone.utc)
            return progress

        except Exception as e:
            progress.status = "failed"
            progress.error_message = f"Local copy failed: {e!s}"
            return progress


# =============================================================================
# ModelDownloadStatusChecker (U-823)
# =============================================================================


class ModelDownloadStatusChecker(BackendStatusChecker):
    """
    Status checker for model download jobs.

    Queries the download registry for progress updates.
    """

    def __init__(
        self,
        download_registry: DownloadTaskRegistry | None = None,
    ):
        """
        Initialize checker.

        Args:
            download_registry: Task registry (uses global if None)
        """
        self.download_registry = download_registry or get_download_registry()

    @property
    def job_type(self) -> JobType:
        return JobType.MODEL_DOWNLOAD

    async def check_attempt(
        self,
        attempt: JobAttempt,
        job: Job,
    ) -> AttemptCheckResult:
        """Check status of a model download attempt."""
        task = await self.download_registry.get(attempt.attempt_id)

        if task is None:
            # Task not found - may have completed and been cleaned up
            return AttemptCheckResult(
                status="failed",
                exit_reason="Download task not found",
            )

        progress = task.progress

        if progress.status == "completed":
            return AttemptCheckResult(
                status="succeeded",
                metrics=progress.to_dict(),
            )
        elif progress.status == "failed":
            return AttemptCheckResult(
                status="failed",
                exit_reason=progress.error_message or "Download failed",
                metrics=progress.to_dict(),
            )
        else:
            # Still running
            return AttemptCheckResult(
                status="running",
                metrics=progress.to_dict(),
            )

    async def _post_commit_terminal_result(
        self,
        attempt: JobAttempt,
        _job: Job,
        _result: AttemptCheckResult,
    ) -> None:
        """Consume the context only after its terminal store update succeeds."""
        await self.download_registry.remove(attempt.attempt_id)


# =============================================================================
# Factory Integration
# =============================================================================


def create_model_download_backend(
    model_store: ModelStore,
    path_validator: PathValidator,
) -> ModelDownloadBackend:
    """
    Create a ModelDownloadBackend with default settings.

    Args:
        model_store: Model registry store
        path_validator: Path validator

    Returns:
        Configured ModelDownloadBackend
    """
    return ModelDownloadBackend(
        model_store=model_store,
        path_validator=path_validator,
        download_registry=get_download_registry(),
        default_hf_token=os.environ.get("HF_TOKEN"),
    )


def create_model_download_status_checker() -> ModelDownloadStatusChecker:
    """Create a ModelDownloadStatusChecker with default settings."""
    return ModelDownloadStatusChecker(
        download_registry=get_download_registry(),
    )
