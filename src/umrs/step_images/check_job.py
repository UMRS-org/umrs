"""Background verification of registered step-image archives (ADR-110 I2d).

The registration route stores an object version, not a trusted digest.  This
lane reads that object through the server's object-store client, spools it to
one bounded temporary file, and only then calls :func:`check_archive`.  A
verdict is written to the existing ``step_images`` store; no image is loaded,
run, or added to a site's trust configuration.

A transient object-store or registry error is deliberately allowed to escape
``run_check``.  The durable backend turns it into a failed attempt, which the
normal job store retries.  A changed object, an oversized object, and a bad
archive are verdicts instead, so they complete the job as ``rejected``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import platform
import tempfile
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from umrs.jobs.models import (
    Job,
    JobAttempt,
    JobType,
    RestartPolicy,
    compute_idempotency_key,
)
from umrs.jobs.monitor import AttemptCheckResult, BackendStatusChecker
from umrs.jobs.scheduler import OrchestratorBackend
from umrs.step_images.archive import ArchiveResult, check_archive
from umrs.step_images.store import (
    DEFAULT_MAX_IMAGE_BYTES,
    StepImageStatusError,
    StepImageStore,
)

BACKEND_NAME = "step_image_check"
_CHUNK_BYTES = 1024 * 1024
_PLATFORM_ENV = "UMRS_STEP_IMAGE_PLATFORM_DIFF_IDS"
_TASKS: dict[str, asyncio.Task[Any]] = {}
_TASKS_LOCK = threading.RLock()
# Owner: UMRS platform images; end date: when the server records platform
# diff ids in its image registry (the setting then has no remaining purpose).
# The value is JSON: either one diff-id list, a list of such lists, or an
# architecture-keyed object.  Empty/malformed settings fail closed.


class _ObjectMissing(Exception):
    """The object disappeared or was replaced while it was being read."""


class _TooLarge(Exception):
    """The streamed object crossed the configured byte cap."""

    def __init__(self, size: int, sha256: str = "") -> None:
        super().__init__("step image archive exceeds its byte cap")
        self.size = size
        self.sha256 = sha256


def _spec(job: Job | dict[str, Any]) -> dict[str, Any]:
    value = job.get("spec", job) if isinstance(job, dict) else job.spec
    if not isinstance(value, dict):
        raise TypeError("step_image_check requires an object spec")
    required = ("owner", "name", "tag", "bucket", "key")
    if any(
        not isinstance(value.get(key), str) or not value[key].strip()
        for key in required
    ):
        raise ValueError("step_image_check spec needs owner, name, tag, bucket and key")
    return value


def _job_value(job: Job | dict[str, Any], key: str, default: str = "") -> str:
    value = (
        job.get(key, default) if isinstance(job, dict) else getattr(job, key, default)
    )
    return str(value or default)


def _version(head: dict[str, Any]) -> str:
    version = str(head.get("VersionId") or "").strip()
    if version and version != "null":
        return f"s3-version:{version}"
    etag = str(head.get("ETag") or "").strip().strip('"')
    return f"s3-etag:{etag}" if etag else ""


def _same_version(expected: str, head: dict[str, Any]) -> bool:
    if not expected:
        return False
    actual = _version(head)
    if actual == expected or (
        expected.startswith("etag:") and actual == "s3-" + expected
    ):
        return True
    # A few S3-compatible stores omit the ``etag:`` marker in a recorded
    # registration.  Compare that legacy form without weakening version ids.
    if expected.startswith("s3-version:"):
        return False
    etag = str(head.get("ETag") or "").strip().strip('"')
    return expected in {etag, f'"{etag}"'} if etag else False


def _size(head: dict[str, Any]) -> int | None:
    try:
        value = int(head.get("ContentLength"))
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _http_status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    if not isinstance(response, dict):
        return None
    metadata = response.get("ResponseMetadata")
    if isinstance(metadata, dict) and metadata.get("HTTPStatusCode") is not None:
        try:
            return int(metadata["HTTPStatusCode"])
        except (TypeError, ValueError):
            pass
    error = response.get("Error")
    if isinstance(error, dict):
        code = str(error.get("Code") or "")
        if code.isdigit():
            return int(code)
        if code.lower() in {"nosuchkey", "nosuchbucket", "notfound", "404"}:
            return 404
    return None


def _head(client: Any, bucket: str, key: str) -> dict[str, Any]:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except Exception as exc:
        if _http_status(exc) in {404, 410}:
            raise _ObjectMissing(str(exc)) from exc
        raise


def _get(client: Any, bucket: str, key: str) -> Any:
    try:
        return client.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        if _http_status(exc) in {404, 410}:
            raise _ObjectMissing(str(exc)) from exc
        raise


def _resolve(value: Any, job: Job | dict[str, Any]) -> Any:
    if value is not None and not hasattr(value, "get_object") and callable(value):
        return value(job)
    return value


def _registry(job: Job | dict[str, Any], supplied: Any) -> Any:
    if supplied is not None:
        return _resolve(supplied, job)
    from umrs.api.jobs import get_optional_job_store
    from umrs.server.durable_job_runtime import get_runtime_job_store

    runtime_store = get_runtime_job_store() or get_optional_job_store()
    pool = getattr(runtime_store, "db_pool", None)
    if pool is None:
        raise RuntimeError("step_image_check has no step-image store")
    return StepImageStore(pool)


def _object_client(
    job: Job | dict[str, Any], supplied: Any, spec: dict[str, Any]
) -> Any:
    supplied = _resolve(supplied, job)
    if supplied is not None:
        if hasattr(supplied, "get_object"):
            return supplied
        for name in ("get_client", "client"):
            client = getattr(supplied, name, None)
            if client is not None:
                return client() if callable(client) else client
        return supplied
    from umrs.api.files import bucket_store
    from umrs.shared.storage.s3_config import get_s3_config

    config = bucket_store(
        spec["bucket"], _job_value(job, "project_id"), get_s3_config()
    )
    if hasattr(config, "get_object"):
        return config
    client = getattr(config, "get_client", None) or getattr(config, "client", None)
    return client() if callable(client) else client


def _cap(store: Any, supplied: int | None) -> int:
    value = (
        supplied
        if supplied is not None
        else getattr(store, "max_image_bytes", DEFAULT_MAX_IMAGE_BYTES)
    )
    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("step image byte cap must be an integer") from exc
    if value < 1:
        raise ValueError("step image byte cap must be positive")
    return value


def _architecture(value: str | None) -> str:
    if value:
        return value
    machine = platform.machine().lower()
    return {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)


def _platform_setting(value: Any) -> Any:
    if value is not None:
        return value
    raw = os.environ.get(_PLATFORM_ENV, "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _platform_items(value: Any, architecture: str) -> Any:
    if isinstance(value, dict):
        if architecture in value:
            value = value[architecture]
        elif "diff_ids" in value:
            value = [value]
        else:
            return None
    if isinstance(value, (str, bytes, bytearray)):
        return None
    try:
        items = list(value)
    except (TypeError, ValueError):
        return None
    if not items:
        return None
    # A single diff-id list is one platform image, not a list of images.
    return [items] if all(isinstance(item, str) for item in items) else items


def _platforms(value: Any, architecture: str) -> Any:
    """Return configured base diff ids, or None to fail closed."""
    value = _platform_setting(value)
    return None if value is None else _platform_items(value, architecture)


def _reasons(primary: str, changed: bool = False) -> list[str]:
    return [primary, "object_changed"] if changed else [primary]


def _finish(
    store: Any,
    spec: dict[str, Any],
    status: str,
    reasons: Iterable[str],
    sha256: str = "",
    size: int | None = None,
    result: ArchiveResult | None = None,
) -> dict[str, Any]:
    """Write one terminal verdict; a concurrent terminal write is a no-op."""
    kwargs: dict[str, Any] = {}
    if result is not None:
        kwargs = {
            "image_id": result.image_id,
            "diff_ids": list(result.diff_ids),
            "base_image_id": getattr(result, "base_image_id", None),
        }
    if size is not None:
        kwargs["size_bytes"] = max(0, int(size))
    try:
        updated = store.set_status(
            spec["owner"],
            spec["name"],
            spec["tag"],
            status,
            list(dict.fromkeys(reasons)),
            archive_sha256=sha256 or None,
            **kwargs,
        )
    except StepImageStatusError:
        current = store.get(spec["owner"], spec["name"], spec["tag"])
        if current is not None and current.get("status") != "pending":
            return current
        raise
    if updated is not None:
        return updated
    current = store.get(spec["owner"], spec["name"], spec["tag"])
    return current if current is not None else {"status": "missing", "reasons": []}


def _spool(
    client: Any, bucket: str, key: str, destination: Any, cap: int
) -> tuple[int, str]:
    """Hash the whole object while copying at most ``cap`` bytes.

    The digest and size describe the object, not the bounded temporary-file
    prefix. Draining the body is necessary for a useful rejection verdict;
    no bytes beyond the cap are written to *destination*.
    """
    response = _get(client, bucket, key)
    body = response["Body"] if isinstance(response, dict) else response
    digest = hashlib.sha256()
    total = 0
    too_large = False
    try:
        while True:
            chunk = body.read(_CHUNK_BYTES)
            if not chunk:
                break
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError("object body returned non-bytes")
            chunk = bytes(chunk)
            digest.update(chunk)
            total += len(chunk)
            if total > cap:
                too_large = True
            else:
                destination.write(chunk)
        destination.flush()
        if too_large:
            raise _TooLarge(total, digest.hexdigest())
        return total, digest.hexdigest()
    finally:
        close = getattr(body, "close", None)
        if close is not None:
            with contextlib.suppress(Exception):
                close()


def _unlink(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        Path(path).unlink()


def check_spec(
    *,
    owner: str,
    name: str,
    tag: str,
    bucket: str,
    key: str,
    version: str = "",
    size_bytes: int = 0,
) -> dict[str, Any]:
    """Build the immutable spec shared by registration and the worker."""
    return {
        "owner": owner,
        "name": name,
        "tag": tag,
        "bucket": bucket,
        "key": key,
        "version": version,
        "size_bytes": int(size_bytes),
    }


def enqueue_check(
    *,
    owner: str,
    name: str,
    tag: str,
    bucket: str,
    key: str,
    version: str = "",
    size_bytes: int = 0,
    project_id: str | None = None,
    job_store: Any = None,
) -> str:
    """Queue one durable check per registered object version."""
    from umrs.api.jobs import get_optional_job_store
    from umrs.jobs.store import DuplicateJobError, InvalidTransitionError

    store = job_store if job_store is not None else get_optional_job_store()
    if store is None:
        raise RuntimeError("step-image check job store is not initialized")
    spec = check_spec(
        owner=owner,
        name=name,
        tag=tag,
        bucket=bucket,
        key=key,
        version=version,
        size_bytes=size_bytes,
    )
    project = project_id or owner
    idem = compute_idempotency_key(project, owner, JobType.STEP_IMAGE_CHECK, spec)
    try:
        job_id = store.create_job(
            project_id=project,
            user_id=owner,
            job_type=JobType.STEP_IMAGE_CHECK,
            spec=spec,
            idempotency_key=idem,
            restart_policy=RestartPolicy.ON_FAILURE,
            max_attempts=3,
        )
    except DuplicateJobError as exc:
        job_id = exc.existing_job_id
    with contextlib.suppress(InvalidTransitionError):
        store.enqueue_job(job_id)
    return str(job_id)


def _check_archive_path(
    registry: Any,
    spec: dict[str, Any],
    path: str,
    sha256: str,
    measured_size: int,
    checker: Callable[..., ArchiveResult] | None,
    architecture: str | None,
    platform_diff_ids: Any,
) -> dict[str, Any]:
    arch = _architecture(architecture)
    bases = _platforms(platform_diff_ids, arch)
    if bases is None:
        return _finish(
            registry, spec, "rejected", ["platform_diff_ids"], sha256, measured_size
        )
    try:
        result = (checker or check_archive)(path, arch, bases)
    except (TypeError, ValueError):
        return _finish(registry, spec, "rejected", ["arguments"], sha256, measured_size)
    reasons = list(result.reasons) or ([] if result.verified else ["archive_rejected"])
    return _finish(
        registry,
        spec,
        "verified" if result.verified else "rejected",
        reasons,
        sha256,
        measured_size,
        result,
    )


def _spool_and_check(
    registry: Any,
    spec: dict[str, Any],
    client: Any,
    cap: int,
    expected_version: str,
    changed_before: bool,
    checker: Callable[..., ArchiveResult] | None,
    architecture: str | None,
    platform_diff_ids: Any,
    temp_dir: str | os.PathLike[str] | None,
) -> dict[str, Any]:
    # The checker opens this path after the spool is closed; keep an explicit
    # lifetime so every verdict and exception can unlink it.
    temporary = tempfile.NamedTemporaryFile(  # noqa: SIM115
        prefix="umrs-step-image-", suffix=".tar", dir=temp_dir, delete=False
    )
    path = temporary.name
    try:
        with temporary:
            try:
                measured_size, sha256 = _spool(
                    client, spec["bucket"], spec["key"], temporary, cap
                )
            except _TooLarge as exc:
                return _finish(
                    registry,
                    spec,
                    "rejected",
                    _reasons("size_cap", changed_before),
                    exc.sha256,
                    exc.size,
                )
            except _ObjectMissing:
                return _finish(registry, spec, "rejected", ["object_changed"])
        try:
            after = _head(client, spec["bucket"], spec["key"])
        except _ObjectMissing:
            return _finish(
                registry, spec, "rejected", ["object_changed"], sha256, measured_size
            )
        changed = changed_before or not _same_version(expected_version, after)
        after_size = _size(after)
        if after_size is not None:
            changed = changed or after_size != measured_size
        if changed:
            return _finish(
                registry, spec, "rejected", ["object_changed"], sha256, measured_size
            )
        return _check_archive_path(
            registry,
            spec,
            path,
            sha256,
            measured_size,
            checker,
            architecture,
            platform_diff_ids,
        )
    finally:
        _unlink(path)


def run_check(
    job: Job | dict[str, Any],
    *,
    image_store: Any = None,
    object_store: Any = None,
    checker: Callable[..., ArchiveResult] | None = None,
    platform_diff_ids: Any = None,
    architecture: str | None = None,
    max_image_bytes: int | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    store: Any = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Check one pending image through the injectable worker dependencies."""
    return _run_pending(
        job,
        image_store=image_store,
        object_store=object_store,
        checker=checker,
        platform_diff_ids=platform_diff_ids,
        architecture=architecture,
        max_image_bytes=max_image_bytes,
        temp_dir=temp_dir,
        store=store,
        s3_client=s3_client,
    )


def _run_pending(
    job: Job | dict[str, Any],
    *,
    image_store: Any = None,
    object_store: Any = None,
    checker: Callable[..., ArchiveResult] | None = None,
    platform_diff_ids: Any = None,
    architecture: str | None = None,
    max_image_bytes: int | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    # Short aliases are useful to embedders and keep the backend test seam small.
    store: Any = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Resolve the row, then check it if it is still pending."""
    spec = _spec(job)
    registry = _registry(job, image_store if image_store is not None else store)
    row = registry.get(spec["owner"], spec["name"], spec["tag"])
    if row is None:
        return {"status": "missing", "reasons": []}
    if row.get("status") != "pending":
        return row
    return _check_row(
        job, registry, spec, row, object_store, checker, platform_diff_ids,
        architecture, max_image_bytes, temp_dir, s3_client,
    )


def _registered_version(spec: dict[str, Any], row: dict[str, Any]) -> str:
    return str(
        spec.get("version") or row.get("object_version") or row.get("archive_sha256") or ""
    )


def _check_row(
    job: Job | dict[str, Any],
    registry: Any,
    spec: dict[str, Any],
    row: dict[str, Any],
    object_store: Any,
    checker: Callable[..., ArchiveResult] | None,
    platform_diff_ids: Any,
    architecture: str | None,
    max_image_bytes: int | None,
    temp_dir: str | os.PathLike[str] | None,
    s3_client: Any,
) -> dict[str, Any]:
    """Read and check one pending row; storage errors propagate for retry."""
    client = _object_client(
        job, object_store if object_store is not None else s3_client, spec
    )
    cap = _cap(registry, max_image_bytes)
    try:
        before = _head(client, spec["bucket"], spec["key"])
    except _ObjectMissing:
        return _finish(registry, spec, "rejected", ["object_changed"])
    expected_version = _registered_version(spec, row)
    changed = not _same_version(expected_version, before)
    return _spool_and_check(
        registry,
        spec,
        client,
        cap,
        expected_version,
        changed,
        checker,
        architecture,
        platform_diff_ids,
        temp_dir,
    )


class StepImageCheckBackend(OrchestratorBackend, BackendStatusChecker):
    """In-process durable backend; the scheduler/monitor own retries."""

    def __init__(self, **run_kwargs: Any) -> None:
        self._run_kwargs = run_kwargs
        self._tasks = _TASKS
        self._lock = _TASKS_LOCK

    @property
    def backend_name(self) -> str:
        return BACKEND_NAME

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        _spec(job)
        task = asyncio.create_task(
            asyncio.to_thread(run_check, job, **self._run_kwargs)
        )
        with self._lock:
            self._tasks[attempt.attempt_id] = task
        return f"{BACKEND_NAME}|attempt_id={attempt.attempt_id}"

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        backend_ref = attempt.backend_ref or ""
        attempt_id = ""
        for part in backend_ref.split("|")[1:]:
            key, separator, value = part.partition("=")
            if separator and key == "attempt_id":
                attempt_id = value
        with self._lock:
            task = self._tasks.get(attempt_id)
        if task is None:
            return AttemptCheckResult.failed(
                "step_image_check is not running in this process "
                "(lost to a restart): retried"
            )
        if not task.done():
            return AttemptCheckResult.running("step image archive check running")
        try:
            row = task.result()
        except asyncio.CancelledError:
            return AttemptCheckResult.failed("step image check cancelled")
        except Exception as exc:  # noqa: BLE001 - monitor applies the retry policy
            return AttemptCheckResult.failed(f"step_image_check: {exc}")
        finally:
            with self._lock:
                self._tasks.pop(attempt_id, None)
        return AttemptCheckResult.succeeded(
            metrics=row, detail="step image archive checked"
        )


class StepImageCheckStatusChecker(StepImageCheckBackend):
    """The monitor-side view of the same in-process task registry."""


# A descriptive alias for callers that use the job rather than backend name.
CheckJobBackend = StepImageCheckBackend

__all__ = [
    "BACKEND_NAME",
    "CheckJobBackend",
    "StepImageCheckBackend",
    "StepImageCheckStatusChecker",
    "check_spec",
    "enqueue_check",
    "run_check",
]
