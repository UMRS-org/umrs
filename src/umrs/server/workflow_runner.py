"""Lightweight in-process workflow runner.

Executes a workflow definition (parsed ``workflow.json``) using the
classes referenced by each step's ``entrypoint``.  Designed to support
the built-in templates (``VisionStep``, ``LLMStep``, ``OCRStep``)
without requiring a Slurm/K8s backend.

This runner is **process-local**.  Heavy / multi-node executions still
need to go through the durable Job/Attempt machinery.  The runner is
the path used when ``ResourceSpec.execution_mode`` is missing or
explicitly ``in_process``.

Each step receives a :class:`StepContext` whose S3 client is an
in-memory shim so the templates can write their JSON output keys
without configuring a real S3 endpoint.  The shim records every
uploaded key in the record's ``artifacts`` list and stashes the bytes
in ``record.results['blobs']`` for the API's ``/results`` endpoint to
serve back inline.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from umrs_protocol.endpoint_policy import ENDPOINT_OVERRIDES_KEY, is_gate_step

from umrs.audit.step_events import (
    IMAGE_NOT_ALLOWED,
    LANE_UNAVAILABLE,
    emit_step_refusal,
)
from umrs.knowledge.llm_chat import resolve_service_key
from umrs.metrics import METRICS
from umrs.orchestrator.tunnel_pool import node_url
from umrs.pipeline_sdk.dag import DAGScheduler, DAGValidationError
from umrs.pipeline_sdk.step import (
    Step,
    StepContext,
    StepPolicy,
    StepResult,
    call_with_deadline,
)
from umrs.pipeline_sdk.topology import (
    TopologyError,
    resolve_step_topology,
    resolve_workflow_topologies,
)
from umrs.pipeline_sdk.workflow import StepSpec
from umrs.server.run_endpoint_lease import release_run_endpoints, resolve_leased
from umrs.server.run_endpoint_plan import (
    build_run_plan,
    forget_plan,
    plan_for,
    start_plan,
)
from umrs.server.step_endpoint_ensure import ENSURE_RESULTS_KEY, refusal_note
from umrs.server.step_executor import (
    EXECUTOR_ENDPOINT_METADATA_KEY,
    EXECUTOR_GPU_COUNT_METADATA_KEY,
    EXECUTOR_GPU_METADATA_KEY,
    EXECUTOR_IMAGE_METADATA_KEY,
    EXECUTOR_PAYLOAD_S3_METADATA_KEY,
    EXECUTOR_ROUTED_KEYS_METADATA_KEY,
    EXECUTOR_SIGNED_IMAGE_METADATA_KEY,
    EXECUTOR_SOURCE_DIR_METADATA_KEY,
    EXECUTOR_TOPOLOGY_METADATA_KEY,
    EXECUTOR_UPSTREAM_METADATA_KEY,
    StepExecutionError,
    StepExecutor,
    StepExecutorNameError,
    build_step_executor,
)
from umrs.server.step_router import (
    AffinityHints,
    RoutingDecision,
    StepRouter,
    StepRoutingError,
    build_default_router,
    gated_env_base,
    get_feedback_store,
    resolve_waiting,
)
from umrs.server.step_trust import (
    LEGACY_IN_PROCESS,
    PODMAN_STAGED_LANE,
    STAGED_LANES,
    is_uploaded_step,
    step_image_refusal,
    topology_lane_refusal,
    topology_lane_text,
    uploaded_code_lane,
    workflow_has_uploaded_code,
)
from umrs.server.workflow_execution_registry import ExecutionRecord
from umrs.server.workflow_serving_view import WaitFacts, record_serving_plan

logger = logging.getLogger(__name__)


_ENTRYPOINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_MAX_PARALLEL_STEPS = 8
_IMPORT_LOCK = threading.Lock()


def _max_parallel_steps() -> int:
    """Return the configured cap on concurrent step executions per level."""
    raw = os.getenv("UMRS_RUNNER_MAX_PARALLEL_STEPS")
    if not raw:
        return _DEFAULT_MAX_PARALLEL_STEPS
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid UMRS_RUNNER_MAX_PARALLEL_STEPS=%r; using default %d",
            raw,
            _DEFAULT_MAX_PARALLEL_STEPS,
        )
        return _DEFAULT_MAX_PARALLEL_STEPS
    return max(1, value)


# ----------------------------------------------------------------------
# In-memory S3 shim
# ----------------------------------------------------------------------


def _blob_bytes(blobs: dict[str, Any]) -> int:
    return sum(len(v) for v in blobs.values() if isinstance(v, (bytes, bytearray)))


class _InMemoryS3Client:
    """Minimal stand-in that supports ``put_object`` / ``get_object``.

    Steps in this runner only need to upload small JSON / metadata
    objects; large artefacts should be written to a real S3 endpoint
    via the durable-job backend.  We deliberately keep this shim tiny.

    Thread-safety: under parallel level execution multiple steps may
    write blobs concurrently. ``put_object`` therefore guards the
    ``record.results['blobs']`` dict mutation with the runner-supplied
    lock. ``add_artifact`` is already lock-protected on the record.
    """

    def __init__(
        self,
        record: ExecutionRecord,
        *,
        state_lock: threading.Lock | None = None,
    ) -> None:
        self._record = record
        self._lock = state_lock or threading.Lock()
        record.results.setdefault("blobs", {})

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, **_: Any
    ) -> dict[str, Any]:
        full_key = f"{Bucket}/{Key}"
        with self._lock:
            self._record.results["blobs"][full_key] = Body
        self._record.add_artifact(full_key)
        return {"ETag": '"in-memory"', "VersionId": "0"}

    def stored_bytes(self) -> int:
        """Bytes the run's blobs hold in server memory."""
        with self._lock:
            return _blob_bytes(self._record.results.get("blobs", {}))

    def put_objects(
        self,
        *,
        Bucket: str,
        Objects: dict[str, bytes],
        MaxTotalBytes: int | None = None,
    ) -> None:
        """Store several objects at once (the staged lane's stage-out).

        The run's blobs after the write must fit *MaxTotalBytes* (checked
        under the lock, so parallel steps cannot overshoot it together), else
        ValueError and nothing is stored. The record persists once for the
        batch: a durable record re-encodes every blob on each persist.
        """
        new = {f"{Bucket}/{key}": bytes(body) for key, body in Objects.items()}
        with self._lock:
            blobs = self._record.results["blobs"]
            kept = {k: v for k, v in blobs.items() if k not in new}
            total = _blob_bytes(kept) + _blob_bytes(new)
            if MaxTotalBytes is not None and total > MaxTotalBytes:
                raise ValueError(
                    f"the run's in-memory store would hold {total} bytes; its "
                    f"budget is {MaxTotalBytes}"
                )
            blobs.update(new)
        for full_key in new:
            # The base method appends without persisting; update() persists once.
            ExecutionRecord.add_artifact(self._record, full_key)
        self._record.update()

    def get_object(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        full_key = f"{Bucket}/{Key}"
        with self._lock:
            body = self._record.results.get("blobs", {}).get(full_key)
        if body is None:
            raise KeyError(full_key)

        class _Body:
            def __init__(self, data: bytes) -> None:
                self._data = data

            def read(self) -> bytes:
                return self._data

        return {"Body": _Body(body)}

    def head_object(self, *, Bucket: str, Key: str, **_: Any) -> dict[str, Any]:
        full_key = f"{Bucket}/{Key}"
        with self._lock:
            body = self._record.results.get("blobs", {}).get(full_key)
        if body is None:
            raise KeyError(full_key)
        # A content tag like S3's: the staged lane adopts an earlier job only
        # for the inputs it ran on (build spec §8).
        etag = hashlib.sha256(body).hexdigest()[:32]
        return {"ContentLength": len(body), "ETag": f'"{etag}"'}


# ----------------------------------------------------------------------
# Step loading
# ----------------------------------------------------------------------


def _purge_workflow_modules(source_path: str) -> None:
    """Drop cached Python modules loaded from *source_path*.

    Uploaded workflows can be re-uploaded with the same module names
    (for example ``opossum_step``).  Without clearing ``sys.modules``,
    the long-lived UMRS server process keeps executing stale code until
    restart.  Remove any module whose ``__file__`` or ``__path__`` lives
    under the uploaded workflow tree so the next import sees fresh code.
    """
    _purge_workflow_modules_under([source_path])


def _module_locations(module: object) -> list[str]:
    """A module's file and package path entries (tolerating odd __path__)."""
    candidates: list[str] = []
    module_file = getattr(module, "__file__", None)
    if isinstance(module_file, str):
        candidates.append(module_file)
    module_path = getattr(module, "__path__", None)
    if module_path is not None:
        try:
            candidates.extend(str(entry) for entry in module_path)
        except TypeError:
            pass
    return candidates


def _module_under(module: object, real_roots: list[str]) -> bool:
    for candidate in _module_locations(module):
        resolved = os.path.realpath(candidate)
        if any(resolved.startswith(root) for root in real_roots):
            return True
    return False


def _purge_workflow_modules_under(source_roots: list[str]) -> None:
    """Multi-root variant of :func:`_purge_workflow_modules`.

    Single pass over ``sys.modules``: one ``realpath`` per module file
    (not per module×root pair), so preparing a source path stays cheap
    even after many distinct workflow trees have been seen.
    """
    real_roots = [os.path.realpath(root) for root in source_roots]
    if not real_roots:
        return
    stale_names = [
        name
        for name, module in list(sys.modules.items())
        if _module_under(module, real_roots)
    ]

    for name in stale_names:
        sys.modules.pop(name, None)

    if stale_names:
        logger.info(
            "Purged %d cached workflow module(s) from %s",
            len(stale_names),
            ", ".join(real_roots),
        )

    importlib.invalidate_caches()


def _load_step_class(entrypoint: str) -> type[Step]:
    if not _ENTRYPOINT_RE.match(entrypoint):
        raise ValueError(f"Invalid step entrypoint: {entrypoint!r}")
    module_name, class_name = entrypoint.split(":", 1)
    # Serialise concurrent imports: when independent steps in the same
    # DAG wave run on threads, two parallel ``importlib.import_module``
    # calls into the same package tree can deadlock Python's import
    # system. The lock is process-wide and only held for the brief
    # import + getattr; it does not affect step ``run()`` parallelism.
    with _IMPORT_LOCK:
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name, None)
    if cls is None:
        raise ImportError(f"{class_name} not found in {module_name}")
    if not isinstance(cls, type) or not issubclass(cls, Step):
        raise TypeError(f"{entrypoint} does not point to a Step subclass")
    return cls


# ----------------------------------------------------------------------
# DAG ordering
# ----------------------------------------------------------------------


def _topo_sort(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Topologically sort steps by ``depends_on``.

    Steps without explicit deps run in declaration order after all of
    their preceding peers — preserving backwards compatibility with
    workflow.json files that rely on declaration order.

    Kept for backwards compatibility with any external caller; the
    runner itself now uses :class:`umrs.pipeline_sdk.dag.DAGScheduler`
    so that independent steps in the same wave can run in parallel.
    """
    by_name: dict[str, dict[str, Any]] = {s["name"]: s for s in steps if s.get("name")}
    visited: dict[str, str] = {}  # name -> "temp" | "perm"
    ordered: list[dict[str, Any]] = []

    def _visit(node_name: str) -> None:
        state = visited.get(node_name)
        if state == "perm":
            return
        if state == "temp":
            raise ValueError(f"Cycle detected at step {node_name!r}")
        visited[node_name] = "temp"
        node = by_name.get(node_name)
        if node is not None:
            for dep in node.get("depends_on") or []:
                if dep in by_name:
                    _visit(dep)
            ordered.append(node)
        visited[node_name] = "perm"

    for s in steps:
        name = s.get("name")
        if name:
            _visit(name)
    return ordered


class _DAGAdapter:
    """Tiny duck-typed adapter exposing ``name`` and ``depends_on`` for the
    ``DAGScheduler``, which expects ``StepSpec``-shaped objects.

    We can't construct full ``StepSpec`` instances here because per-step
    validation (e.g. unknown ``model_type``) would abort the whole
    workflow before the runner gets a chance to record per-step failures
    in the same shape as today.
    """

    __slots__ = ("_dict", "depends_on", "name")

    def __init__(self, raw: dict[str, Any], synthetic_name: str) -> None:
        self.name: str = raw.get("name") or synthetic_name
        deps = raw.get("depends_on")
        # Preserve None vs [] distinction for DAGScheduler's "linear
        # fallback when no step declares depends_on" rule.
        self.depends_on: list[str] | None = (
            list(deps) if isinstance(deps, list) else None
        )
        self._dict = raw


def _build_levels(
    steps_spec: list[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Return (levels, all_named_specs) computed from the workflow spec.

    Each ``levels[i]`` is the list of step dicts that can run concurrently
    in wave *i*. Steps without a ``name`` get a synthetic ``step_<idx>``
    name so the DAG layer can address them, matching the legacy runner
    behaviour where unnamed steps got the same fallback label.
    """
    adapters: list[_DAGAdapter] = []
    canonical_specs: list[dict[str, Any]] = []
    for idx, raw in enumerate(steps_spec):
        synthetic = f"step_{idx}"
        adapter = _DAGAdapter(raw, synthetic)
        # Stamp the resolved name back so downstream code can rely on it
        # without re-deriving the synthetic fallback.
        spec_with_name = dict(raw)
        spec_with_name["name"] = adapter.name
        adapters.append(adapter)
        canonical_specs.append(spec_with_name)

    scheduler = DAGScheduler(adapters)
    level_indices = scheduler.execution_levels()
    for spec in canonical_specs:
        spec[_UPSTREAM_SPEC_KEY] = _upstream_closure(scheduler, spec["name"])
    levels: list[list[dict[str, Any]]] = [
        [canonical_specs[idx] for idx in level] for level in level_indices
    ]
    return levels, canonical_specs


#: Runner-private key of a canonical step spec: the step's dependency closure
#: (:func:`_upstream_closure`), which the staged HPC lane gets in its metadata.
_UPSTREAM_SPEC_KEY = "__upstream_steps__"


def _upstream_closure(scheduler: DAGScheduler, name: str) -> list[str]:
    """Every step *name* depends on, directly or through its parents (the
    scheduler's graph: the linear fallback chains each step to the one
    before it), by name."""
    closure: set[str] = set()
    todo = list(scheduler.parent_names(name))
    while todo:
        parent = todo.pop()
        if parent not in closure:
            closure.add(parent)
            todo.extend(scheduler.parent_names(parent))
    return sorted(closure)


# ----------------------------------------------------------------------
# Retry / deadline policy (W3 — ADR-021)
# ----------------------------------------------------------------------


def _elapsed_ms(started: float) -> float:
    """Milliseconds elapsed from a ``time.monotonic()`` start point."""
    return (time.monotonic() - started) * 1000.0


def _sleep_between_attempts(seconds: float, record: ExecutionRecord) -> bool:
    """Sleep between retry attempts, watching the record's cancel flag.

    Returns ``True`` when cancellation was requested mid-backoff.
    """
    deadline = time.monotonic() + seconds
    while True:
        if record.cancel_requested:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.5, remaining))


def _run_executor_attempt(
    executor: StepExecutor,
    *,
    entrypoint: str,
    config: dict[str, Any],
    ctx: StepContext,
    step_name: str,
    timeout_seconds: float | None,
) -> StepResult:
    """One executor attempt wrapped in the step's soft deadline.

    A deadline breach is normalised into a run-phase
    :class:`StepExecutionError` so the retry loop treats it like any
    other step failure (retriable, then terminal). An executor that owns the
    step's deadline (``owns_step_deadline``: the HPC lane counts it on the
    job's run clock, not while the job waits in the queue) gets no soft
    deadline here.
    """
    if getattr(executor, "owns_step_deadline", False):
        timeout_seconds = None
    try:
        return call_with_deadline(
            lambda: executor.execute(entrypoint=entrypoint, config=config, ctx=ctx),
            timeout_seconds=timeout_seconds,
            label=f"step '{step_name}'",
        )
    except TimeoutError as exc:
        raise StepExecutionError("run", str(exc)) from exc


def _record_final_attempt_failure(
    exc: StepExecutionError,
    *,
    decision: RoutingDecision,
    routing_log: dict[str, dict[str, Any]],
    state_lock: threading.Lock,
    run_started: float,
    step_name: str,
) -> None:
    """Annotate the routing log + feed the failure EWMA for a terminal failure.

    ``setup()`` failures occur before the step touched an endpoint, so
    they carry no routing outcome and are skipped (pre-W3 semantics).
    Failures say nothing useful about an endpoint's healthy
    throughput, so only the failure-rate EWMA is fed — the latency
    EWMA is intentionally untouched.
    """
    if exc.phase == "setup":
        return
    with state_lock:
        entry = routing_log.get(step_name)
        if entry is not None:
            entry["exec_time_ms"] = _elapsed_ms(run_started)
            entry["outcome"] = "failed"
    if decision.endpoint_id:
        get_feedback_store().record_failure(decision.endpoint_id)


def _is_gated(record: Any) -> bool:
    """A run under the person's own account: a signed intent (B2) or a
    standing grant (wave C, plan §6 C/D.0 C4)."""
    return bool(getattr(record, "intent_id", None) or getattr(record, "grant_id", None))


def _max_attempts(policy: StepPolicy, record: ExecutionRecord) -> int:
    """How many attempts one step may take. A run under the person's own
    HPC account (ADR-112 B2: it carries a signed intent) takes exactly one:
    the gate's nonce makes a second submit ``replayed``, a gate refusal is
    never retried, and recovery within the attempt is the gated lane's own
    (plan §5 B2.0 §10.5)."""
    return 1 if _is_gated(record) else policy.max_retries + 1


def _retry_left(attempt: int, max_attempts: int, exc: StepExecutionError) -> bool:
    """Another attempt follows unless this was the last one, or the failure
    is final (``exc.final``: a usage-ledger refusal before submit, ADR-112
    wave D K14: the step fails without retry and the run stops)."""
    final = getattr(exc, "final", False) or _signed_image_refused(exc)
    return attempt < max_attempts and not final


def _signed_image_refused(exc: StepExecutionError) -> bool:
    """A staged job found another step image on the cluster than the run's
    plan signed (ADR-139 D-3), or no signed id for its node's architecture.
    The lane reports a failed job by its log tail, so the job's own words
    are what tells it apart. Another attempt would be a new allocation that
    loads the same archive, so the step fails once."""
    from umrs.server.slurm_step_executor import SIGNED_IMAGE_REFUSALS

    return any(text in exc.message for text in SIGNED_IMAGE_REFUSALS)


def _execute_with_retry(
    *,
    executor: StepExecutor,
    spec: dict[str, Any],
    config: dict[str, Any],
    ctx: StepContext,
    record: ExecutionRecord,
    step_name: str,
    decision: RoutingDecision,
    routing_log: dict[str, dict[str, Any]],
    state_lock: threading.Lock,
) -> tuple[StepResult | None, str | None, int, float]:
    """Drive one step through its retry + soft-deadline policy.

    Returns ``(result, error, attempts, elapsed_ms)`` — exactly one of
    ``result``/``error`` is non-None.

    Policy fields are read from the raw step spec under the same names
    :class:`umrs.pipeline_sdk.workflow.StepSpec` declares
    (``max_retries`` / ``retry_delay`` / ``timeout_seconds``), so the
    server runner and the ``WorkflowPipeline``/``dag`` executor honour
    one policy vocabulary (ADR-021, W3).

    Intermediate attempt failures do NOT touch the routing log or the
    failure EWMA — only the *final* failure feeds the flaky-endpoint
    signal, matching pre-W3 single-attempt semantics.
    """
    policy = StepPolicy.from_mapping(spec)
    max_attempts = _max_attempts(policy, record)
    retry_delay = policy.retry_delay
    timeout_seconds = policy.timeout_seconds
    last_msg = ""
    run_started = time.monotonic()

    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            record.set_step(
                step_name,
                status="running",
                extra={
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "last_error": last_msg,
                },
            )
        try:
            result = _run_executor_attempt(
                executor,
                entrypoint=spec["entrypoint"],
                config=config,
                ctx=ctx,
                step_name=step_name,
                timeout_seconds=timeout_seconds,
            )
            return result, None, attempt, _elapsed_ms(run_started)
        except StepExecutionError as exc:
            last_msg = f"{exc.phase}() raised: {exc.message}"
            logger.exception(
                "Step %s crashed during %s() (attempt %d/%d)",
                step_name,
                exc.phase,
                attempt,
                max_attempts,
            )
            if _retry_left(attempt, max_attempts, exc):
                logger.warning(
                    "Step %s attempt %d/%d failed: %s. Retrying in %.1fs...",
                    step_name,
                    attempt,
                    max_attempts,
                    last_msg,
                    retry_delay,
                )
                if not _sleep_between_attempts(retry_delay, record):
                    continue
                last_msg += "; cancel requested during retry backoff"
            if attempt > 1:
                last_msg = f"{last_msg} (after {attempt} attempts)"
            _record_final_attempt_failure(
                exc,
                decision=decision,
                routing_log=routing_log,
                state_lock=state_lock,
                run_started=run_started,
                step_name=step_name,
            )
            return None, last_msg, attempt, _elapsed_ms(run_started)

    raise RuntimeError("unreachable: retry loop always returns")


# ----------------------------------------------------------------------
# Per-step phase helpers (complexity decomposition of _execute_step)
# ----------------------------------------------------------------------


def _validate_step_entrypoint(
    spec: dict[str, Any], source_path: str | None = None
) -> str | None:
    """Fail-fast entrypoint check. Returns error message or None.

    Uploaded code (ADR-074 D-2) is checked by shape only — importing it would
    run its top-level code in this process; the worker resolves it.
    """
    entrypoint = str(spec.get("entrypoint") or "")
    if is_uploaded_step(entrypoint, source_path):
        return (
            None
            if _ENTRYPOINT_RE.match(entrypoint)
            else (f"Failed to load step: invalid step entrypoint {entrypoint!r}")
        )
    try:
        _load_step_class(entrypoint)
    except Exception as exc:  # noqa: BLE001
        return f"Failed to load step: {exc}"
    return None


def _assemble_step_config(
    spec: dict[str, Any], record_params: dict[str, Any]
) -> dict[str, Any]:
    """Merge step config with workflow params (params are defaults)."""
    config = dict(spec.get("config") or {})
    config.setdefault("step_name", spec["name"])
    config.setdefault("_workflow_params", dict(record_params))
    for key, value in (record_params or {}).items():
        # Trigger params never choose where credentials go: an `api_base`
        # param on a step without one steered the routed key to that host.
        if key not in _PARAM_RESERVED_KEYS:
            config.setdefault(key, value)
    return config


_NO_HPC_LANE = (
    "this workflow carries uploaded step code, which runs on a connected HPC "
    "lane (ADR-074), and this server has none enabled — run it on a site with "
    "a connected HPC lane (execution_mode: slurm)"
)

#: Step-config keys a trigger param may not set (routing + credentials, and
#: which config key a VisionStep reads its image from). The trigger's
#: endpoint overrides (umrs_protocol.endpoint_policy.ENDPOINT_OVERRIDES_KEY)
#: are the platform's, never a step config key; step code still sees them in
#: ``config["_workflow_params"]``, which is harmless (they hold no secret).
_PARAM_RESERVED_KEYS = frozenset(
    {
        "api_base",
        "api_key",
        "headers",
        "_routing",
        "image_param",
        ENDPOINT_OVERRIDES_KEY,
    }
)


def _redacted_decision(decision: Any) -> dict[str, Any]:
    """The routing decision without secret values (key, header values).

    It is stored in the execution's results (returned to the caller by
    WORKFLOW_RESULTS) and carried into a platform step's config for
    introspection, whose ``api_key`` / ``headers`` keys still carry the values
    (an uploaded step gets none of the three: :func:`_apply_step_routing`).
    """
    view = decision.to_dict()
    if view.get("api_key"):
        view["api_key"] = "<redacted>"
    view["headers"] = {name: "<redacted>" for name in (view.get("headers") or {})}
    return view


def _endpoint_refusal_note(record: Any, step_name: str) -> str:
    """``"; endpoint for <model>[<variant>] was refused: <error>"`` when the
    run's endpoint ensure refused the endpoint *step_name* consumes."""
    results = getattr(record, "results", None) or {}
    return refusal_note(results.get(ENSURE_RESULTS_KEY), step_name)


def _resolve_step_decision(
    *,
    spec: dict[str, Any],
    config: dict[str, Any],
    step_name: str,
    wave_index: int,
    router: StepRouter,
    project_id: str | None,
    user_id: str | None,
    affinity_state: dict[str, str],
    routing_log: dict[str, dict[str, Any]],
    state_lock: threading.Lock,
    cancelled: Callable[[], bool] | None = None,
    record: Any = None,
) -> tuple[RoutingDecision, str | None]:
    """Resolve the step's routing decision. Never raises.

    Returns ``(decision, error_msg)`` — ``StepRoutingError`` becomes a
    routing-error log entry plus error message; unexpected router
    exceptions degrade to the env fallback decision. Routing runs first:
    when the run's endpoint ensure refused the endpoint this step consumes,
    the error names that refusal too (*record*'s ``_endpoint_ensure`` rows).
    """
    try:
        spec_with_config = dict(spec)
        spec_with_config["config"] = config
        step_spec_obj = StepSpec.from_dict(spec_with_config)
        # Build affinity hints from the endpoints the parent steps landed
        # on. Read under the shared lock so we observe a consistent view
        # of completed parents (parents are by definition in earlier
        # waves, so this is mostly a memory-visibility safeguard).
        parent_endpoint_ids: dict[str, str] = {}
        with state_lock:
            for parent in spec.get("depends_on") or []:
                ep_id = affinity_state.get(parent)
                if ep_id:
                    parent_endpoint_ids[parent] = ep_id
        affinity_hints = AffinityHints.from_step(
            step_spec_obj, parent_endpoint_ids=parent_endpoint_ids
        )
        # ADR-109 D-4: an endpoint still starting is waited for (bounded),
        # not a routing failure.
        # ADR-123 slice 2: the run leases the row it is routed to; a row
        # being released is routed around (bounded).
        # Slice 5: the wait's facts (status, gives-up time, outcome) go to
        # the step's ``endpoint_wait`` entry for the run's serving status.
        waits = WaitFacts(record, step_name)
        decision = resolve_leased(
            lambda: waits.track(
                lambda: resolve_waiting(
                    router,
                    step_spec_obj,
                    cancelled=cancelled,
                    on_pending=waits.on_pending,
                    project_id=project_id,
                    user_id=user_id,
                    affinity_hints=affinity_hints,
                )
            ),
            record=record,
            project_id=project_id,
            step_name=step_name,
        )
        return decision, None
    except StepRoutingError as exc:
        msg = str(exc) + _endpoint_refusal_note(record, step_name)
        with state_lock:
            routing_log[step_name] = {
                "resolved_via": "routing_error",
                "error": msg,
                "wave_index": wave_index,
            }
        return RoutingDecision(resolved_via="routing_error"), msg
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Step %s router raised non-StepRoutingError: %s; using env fallback",
            step_name,
            exc,
        )
        # The templates read the environment's backend when none is given, so
        # the class gate is asked here too (gap D-63).
        return RoutingDecision(
            api_base=gated_env_base(project_id),
            resolved_via="env_fallback_after_error",
        ), None


def _apply_routing_overrides(
    spec: dict[str, Any], decision_dict: dict[str, Any]
) -> tuple[Any, Any]:
    """Slice 10/12: resolve per-step image + GPU overrides.

    Records the *resolved* values into ``decision_dict`` (routing-log
    entry) — the hint when present, else the deployment-wide default
    (``UMRS_STEP_IMAGE`` / ``UMRS_STEP_GPU``) — and returns
    ``(image_hint, gpu_hint)`` for metadata construction.
    """
    routing_hints = (
        spec.get("routing_hints") if isinstance(spec.get("routing_hints"), dict) else {}
    )
    image_hint = routing_hints.get("image")
    if image_hint is not None:
        decision_dict["image"] = image_hint
    else:
        decision_dict["image"] = os.getenv("UMRS_STEP_IMAGE", "")
    gpu_hint = routing_hints.get("gpu")
    if gpu_hint is not None:
        decision_dict["gpu"] = gpu_hint
    else:
        decision_dict["gpu"] = os.environ.get("UMRS_STEP_GPU", "0").strip() == "1"
    return image_hint, gpu_hint


def _gpu_count_hint(spec: dict[str, Any]) -> Any:
    """``routing_hints.gpu_count`` as declared (None: absent); the staged
    lane validates it (ADR-109 D-3)."""
    hints = spec.get("routing_hints")
    return hints.get("gpu_count") if isinstance(hints, dict) else None


def _collect_upstream_keys(
    spec: dict[str, Any], parent_results_snapshot: dict[str, StepResult]
) -> list[str]:
    """Fan-in: flatten output keys of all declared parents."""
    upstream_keys: list[str] = []
    for dep in spec.get("depends_on") or []:
        dep_result = parent_results_snapshot.get(dep)
        if dep_result is not None:
            upstream_keys.extend(dep_result.output_keys)
    return upstream_keys


def _payload_s3_hint(metadata: dict[str, Any]) -> tuple[bool, str, str]:
    """Slice 11: payload S3 hint. Returns ``(enabled, bucket, prefix)``.

    When ``UMRS_STEP_PAYLOAD_S3=1`` the runner passes a structured
    config dict to the executor so it can decide whether to upload
    the pickle payload to S3 (for large payloads) or stick with the
    local bind-mount (for small ones). The executor owns the
    threshold logic; the runner is just a hint transport.
    """
    if os.environ.get("UMRS_STEP_PAYLOAD_S3", "").strip() != "1":
        return False, "", ""
    payload_bucket = os.environ.get("UMRS_S3_BUCKET", "").strip()
    if not payload_bucket:
        return False, "", ""
    payload_prefix = os.environ.get("UMRS_S3_PREFIX", "umrs").strip()
    metadata[EXECUTOR_PAYLOAD_S3_METADATA_KEY] = {
        "bucket": payload_bucket,
        "prefix": payload_prefix,
    }
    return True, payload_bucket, payload_prefix


def _annotate_payload_mode(
    routing_log: dict[str, dict[str, Any]],
    step_name: str,
    state_lock: threading.Lock,
    enabled: bool,
    bucket: str,
    prefix: str,
) -> None:
    """Record payload transport intent in the routing log."""
    with state_lock:
        entry = routing_log.get(step_name)
        if entry is None:
            return
        if enabled:
            entry["payload_mode"] = "s3"
            entry["payload_s3_bucket"] = bucket
            entry["payload_s3_prefix"] = prefix
        else:
            entry["payload_mode"] = "local"


def _record_step_success(
    *,
    record: ExecutionRecord,
    step_name: str,
    result: StepResult,
    decision: RoutingDecision,
    exec_time_ms: float,
    attempt: int,
    parent_results: dict[str, StepResult],
    routing_log: dict[str, dict[str, Any]],
    affinity_state: dict[str, str],
    state_lock: threading.Lock,
) -> None:
    """Success bookkeeping: parent results, affinity, routing-log
    outcome, latency EWMA feedback, and the step record update."""
    with state_lock:
        parent_results[step_name] = result
        # Record the endpoint this step landed on so dependents can
        # prefer the same endpoint via affinity. Empty endpoint_id
        # (e.g. mock / env-fallback paths) is intentionally not stored
        # so it does not skew downstream selection.
        if decision.endpoint_id:
            affinity_state[step_name] = decision.endpoint_id
        # Outcome telemetry: feed real exec time back into the routing
        # log. Future slices can aggregate this per-endpoint to refine
        # the latency_score that the router consumes.
        entry = routing_log.get(step_name)
        if entry is not None:
            entry["exec_time_ms"] = exec_time_ms
            entry["outcome"] = "succeeded"

    # Feed the realised exec time into the process-wide feedback store
    # so the router's next decision for this endpoint is biased by
    # observed performance. Done OUTSIDE ``state_lock`` to keep the
    # critical section minimal — the store has its own lock.
    if decision.endpoint_id:
        get_feedback_store().record(decision.endpoint_id, exec_time_ms)

    extra = _serialise_step_extra(result)
    if attempt > 1:
        # Surface retry history on the successful record so `r4 workflow
        # status`/detail consumers can see how many attempts the step took.
        extra = dict(extra)
        extra["attempts"] = attempt
    record.set_step(
        step_name,
        status="succeeded",
        finished_at=time.time(),
        progress=1.0,
        extra=extra,
    )


# ----------------------------------------------------------------------
# Manual approval gates (W5)
# ----------------------------------------------------------------------

_GATE_DEFAULT_TIMEOUT_SECONDS = 86400.0


def _gate_timeout_seconds(spec: dict[str, Any]) -> float:
    """Approval deadline for a gate step (default 24h, env-overridable)."""
    raw = spec.get("gate_timeout_seconds")
    if raw is None:
        return float(
            os.environ.get(
                "UMRS_GATE_TIMEOUT_SECONDS", str(_GATE_DEFAULT_TIMEOUT_SECONDS)
            )
        )
    try:
        return max(1.0, float(raw))
    except (TypeError, ValueError):
        logger.warning(
            "Step %s: invalid gate_timeout_seconds=%r; using default",
            spec.get("name"),
            raw,
        )
        return _GATE_DEFAULT_TIMEOUT_SECONDS


# Cross-process gate decisions (the approve/cancel API is not guaranteed to
# run in the process parking the runner thread) never set the local
# threading.Event; durable records are re-polled from the store at this
# interval so such decisions still release the gate.
_GATE_DB_POLL_DEFAULT_SECONDS = 5.0


def _gate_db_poll_seconds() -> float:
    raw = os.environ.get("UMRS_GATE_DB_POLL_SECONDS")
    if raw is None:
        return _GATE_DB_POLL_DEFAULT_SECONDS
    try:
        return max(0.5, float(raw))
    except (TypeError, ValueError):
        return _GATE_DB_POLL_DEFAULT_SECONDS


def _refresh_gate_state(record: ExecutionRecord) -> None:
    """Re-read cross-process gate state (durable records only; no-op otherwise)."""
    refresh = getattr(record, "refresh_from_store", None)
    if callable(refresh):
        refresh()


def _await_gate_decision(
    record: ExecutionRecord,
    event: threading.Event,
    timeout_seconds: float,
    step_name: str,
) -> str:
    """Block on an approval event with cancel + deadline watch.

    Returns ``"approved"`` / ``"timeout"`` / ``"cancelled"``.

    Fast path is the in-process ``threading.Event`` (same-worker approve).
    Because the approve API may land on a different process than the parked
    runner — the wait event is a transient per-process primitive — durable
    records are also re-polled from the store every
    ``UMRS_GATE_DB_POLL_SECONDS`` (default 5s) for decisions and cancel
    requests written by another worker.
    """
    deadline = time.monotonic() + timeout_seconds
    poll_seconds = _gate_db_poll_seconds()
    last_poll = time.monotonic()
    while True:
        if record.cancel_requested:
            return "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timeout"
        if event.wait(timeout=min(0.5, remaining)):
            return "approved"
        now = time.monotonic()
        if now - last_poll >= poll_seconds:
            last_poll = now
            _refresh_gate_state(record)
            if record.cancel_requested:
                return "cancelled"
            if record.gate_decisions.get(step_name) is not None:
                return "approved"


def _execute_manual_gate(
    spec: dict[str, Any],
    *,
    wave_index: int,
    record: ExecutionRecord,
    routing_log: dict[str, dict[str, Any]],
    state_lock: threading.Lock,
) -> tuple[str, StepResult | None, str | None]:
    """W5: manual approval gate (schema step ``gate: true``).

    No executor is invoked; the step parks the worker thread on a
    per-gate ``threading.Event`` until an approval decision arrives via
    ``POST /umrs/workflows/executions/{id}/steps/{step}/approve``, the
    approval deadline expires (timeout escalation → step failure), or
    the execution is cancelled. Decisions are recorded through
    ``record.resolve_gate`` so the audit trail lands in
    ``results.gate_audit`` (durable via the record's persist hook).
    Gate outcomes are intentionally NOT retried by the W3 retry loop.
    """
    step_name = spec["name"]
    timeout = _gate_timeout_seconds(spec)
    event = record.prepare_gate(step_name)
    record.set_step(step_name, status="waiting_approval")
    with state_lock:
        routing_log[step_name] = {
            "resolved_via": "manual_gate",
            "wave_index": wave_index,
            "gate_timeout_seconds": timeout,
        }

    # A decision may already be recorded — an approve that landed (possibly
    # on another worker) before this gate parked, or a record hydrated from
    # the durable store after a restart. Check the store once before parking.
    _refresh_gate_state(record)
    wait_started = time.monotonic()
    if record.gate_decisions.get(step_name) is not None:
        outcome = "approved"
        waited_seconds = 0.0
    else:
        outcome = _await_gate_decision(record, event, timeout, step_name)
        waited_seconds = time.monotonic() - wait_started
    if outcome != "approved":
        reason = (
            "cancelled while waiting for approval"
            if outcome == "cancelled"
            else f"approval deadline of {timeout:.0f}s expired"
        )
        msg = f"manual gate '{step_name}': {reason}"
        record.set_step(step_name, status="failed", error=msg, finished_at=time.time())
        return step_name, None, msg

    decision = dict(record.gate_decisions.get(step_name) or {})
    if decision.get("approved"):
        result = StepResult(
            output_keys=[],
            extra={"gate": decision, "waited_seconds": waited_seconds},
        )
        record.set_step(
            step_name,
            status="succeeded",
            finished_at=time.time(),
            progress=1.0,
            extra={"gate": decision, "waited_seconds": waited_seconds},
        )
        return step_name, result, None

    approver = decision.get("approver") or "unknown approver"
    comment = str(decision.get("comment") or "").strip()
    suffix = f": {comment}" if comment else ""
    msg = f"manual gate '{step_name}' rejected by {approver}{suffix}"
    record.set_step(step_name, status="failed", error=msg, finished_at=time.time())
    return step_name, None, msg


# ----------------------------------------------------------------------
# Per-step execution
# ----------------------------------------------------------------------


def _executor_metadata(
    image_hint: Any,
    gpu_hint: Any,
    source_path: str | None,
    routed_keys: list[str] | None = None,
    gpu_count: Any = None,
) -> dict[str, Any]:
    """Per-step executor hints (image / GPU / GPUs per job / uploaded source
    tree / the config keys the router filled in)."""
    metadata: dict[str, Any] = {}
    if routed_keys:
        metadata[EXECUTOR_ROUTED_KEYS_METADATA_KEY] = list(routed_keys)
    if image_hint is not None:
        metadata[EXECUTOR_IMAGE_METADATA_KEY] = image_hint
    if gpu_hint is not None:
        metadata[EXECUTOR_GPU_METADATA_KEY] = gpu_hint
    if gpu_count is not None:
        metadata[EXECUTOR_GPU_COUNT_METADATA_KEY] = gpu_count
    if source_path:
        metadata[EXECUTOR_SOURCE_DIR_METADATA_KEY] = source_path
    return metadata


#: Runner-private key of a step spec: its resolved typed topology (ADR-139
#: D-3, the workflow default applied), stamped by :func:`_typed_steps`.
_TOPOLOGY_SPEC_KEY = "__topology__"


def _typed_steps(
    workflow_json: dict[str, Any], steps_spec: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """*steps_spec* with each typed step's resolved topology on a copy of
    its spec (the workflow document itself is not written to). The blocks
    were validated by :func:`_topology_refusal` before any step ran."""
    default = workflow_json.get("resources")
    stamped: list[dict[str, Any]] = []
    for spec in steps_spec:
        topology = (
            resolve_step_topology(default, spec) if isinstance(spec, dict) else None
        )
        if topology is not None:
            spec = {**spec, _TOPOLOGY_SPEC_KEY: topology.to_dict()}
        stamped.append(spec)
    return stamped


def _topology_metadata(spec: dict[str, Any]) -> dict[str, Any]:
    """The executor hints of a typed step: its topology, and the GPU switch
    its ``gpus_per_node`` implies (a contradicting ``routing_hints.gpu`` was
    refused with the document)."""
    topology = spec.get(_TOPOLOGY_SPEC_KEY)
    if topology is None:
        return {}
    return {
        EXECUTOR_TOPOLOGY_METADATA_KEY: dict(topology),
        EXECUTOR_GPU_METADATA_KEY: int(topology.get("gpus_per_node") or 0) > 0,
    }


def _signed_image_metadata(record: ExecutionRecord, step_name: str) -> dict[str, Any]:
    """The image the run's committed plan signed for *step_name* (ADR-139
    D-3), for the lane that loads the image on the cluster. It comes from
    the run's record alone (``signed_step_images``, set from the durable job
    a plan commit wrote), never from the step's spec or the run's params, so
    neither a workflow document nor a trigger can name it. A run under the
    person's own account gets none: its gate checks the images of its own
    signed run spec."""
    images = getattr(record, "signed_step_images", None)
    signed = images.get(step_name) if isinstance(images, dict) else None
    if not isinstance(signed, dict) or _is_gated(record):
        return {}
    return {EXECUTOR_SIGNED_IMAGE_METADATA_KEY: dict(signed)}


def _note_signed_image(
    routing_log: dict[str, dict[str, Any]],
    step_name: str,
    state_lock: threading.Lock,
    executor: StepExecutor,
    metadata: dict[str, Any],
) -> None:
    """Evidence for a step that succeeded: beside the image the routing log
    names, that the image the job loaded carried the id the plan signed.
    Said only when a digest was signed and the lane compares it in the job
    (``checks_signed_image``): such a job ends before the step's code when
    the ids differ, so a result means they matched."""
    signed = metadata.get(EXECUTOR_SIGNED_IMAGE_METADATA_KEY) or {}
    checked = getattr(executor, "checks_signed_image", False) is True
    if not checked or signed.get("digest") is None:
        return
    with state_lock:
        entry = routing_log.get(step_name)
        if entry is not None:
            entry["image_matched_plan"] = True


def _step_refusal(
    image_hint: Any, executor: StepExecutor, spec: dict[str, Any]
) -> tuple[str, str] | None:
    """``(audit code, error)`` when the lane that actually runs this step
    must not: an image it may not run, or typed resources on an executor
    that would start one node (a split run's template lane, ADR-139 D-8)."""
    lane = str(getattr(executor, "name", ""))
    image_err = step_image_refusal(image_hint, lane)
    if image_err is not None:
        return IMAGE_NOT_ALLOWED, image_err
    typed = spec.get(_TOPOLOGY_SPEC_KEY) is not None
    if typed and not getattr(executor, "runs_topology", False):
        return LANE_UNAVAILABLE, topology_lane_text(spec["name"], lane)
    return None


def _bind_step_lane(
    executor: StepExecutor,
    spec: dict[str, Any],
    metadata: dict[str, Any],
    record: ExecutionRecord,
    verified_project: str | None = None,
) -> None:
    """The staged HPC lane's per-step context (build spec 2026-09-26 §5, §8):
    the run owner and declared inputs for the stager, the step's soft
    deadline (its job is ``scancel``-ed with it), its dependency closure
    (the parents its payload and inputs tag carry), and the run's cancel
    flag and step record for the job lifecycle. Other executors are
    untouched."""
    _require_gated_lane(executor, record)
    bind = getattr(executor, "bind_run", None)
    if not callable(bind):
        return
    from umrs.server.remote_slurm_step_executor import STEP_TIMEOUT_METADATA_KEY
    from umrs.server.step_staging import (
        STAGE_PROJECT_ID_METADATA_KEY,
        STAGE_REQUEST_METADATA_KEY,
        stage_request,
    )

    metadata[STAGE_PROJECT_ID_METADATA_KEY] = verified_project
    try:
        request = stage_request(spec, record.params, record.user_id, verified_project)
    except StepExecutionError:
        # The stager refuses the raw value by name, inside the step.
        request = {
            "owner": record.user_id,
            "step": spec["name"],
            "params": {},
            "stage_inputs": spec.get("stage_inputs"),
        }
    metadata[STAGE_REQUEST_METADATA_KEY] = request
    metadata.update(_ledger_metadata(record))
    timeout = StepPolicy.from_mapping(spec).timeout_seconds
    if timeout:
        metadata[STEP_TIMEOUT_METADATA_KEY] = float(timeout)
    if isinstance(spec.get(_UPSTREAM_SPEC_KEY), list):
        metadata[EXECUTOR_UPSTREAM_METADATA_KEY] = list(spec[_UPSTREAM_SPEC_KEY])
    bind(
        record.execution_id,
        cancelled=lambda: bool(record.cancel_requested),
        on_job=lambda step_name, job: _record_step_job(record, step_name, job),
        **_gated_binding(record),
    )


def _ledger_metadata(record: ExecutionRecord) -> dict[str, Any]:
    """ADR-112 wave D: the run's owner and project for the usage ledger's
    service-lane rows (the gated lane reads its run spec or intent)."""
    from umrs.server.step_ledger import LEDGER_METADATA_KEY

    project = str((record.params or {}).get("project_id") or "")
    return {LEDGER_METADATA_KEY: {"person": record.user_id, "project_id": project}}


def _require_gated_lane(executor: StepExecutor, record: ExecutionRecord) -> None:
    """I-1 backstop: a run with a signed intent never reaches a Slurm
    executor without a gated path (a local ``sbatch`` lane would submit as
    the server's own login); the step fails by name before anything is
    sent. Non-HPC executors (a platform-template step's in-process lane)
    are untouched."""
    if not _is_gated(record):
        return
    from umrs.server.slurm_step_executor import SlurmStepExecutor

    if isinstance(executor, SlurmStepExecutor) and not _accepts_gated(executor):
        emit_step_refusal(
            reason="lane_not_gated",
            stage="run",
            actor=getattr(record, "user_id", ""),
            execution_id=getattr(record, "execution_id", ""),
            job_id=getattr(record, "durable_job_id", ""),
            workflow_name=getattr(record, "workflow_name", ""),
        )
        raise StepExecutionError(
            "setup",
            "this run carries your signed intent, but this step lane has no gated "
            "path: nothing was sent (hpcaccess.lane_not_gated)",
        )


def _accepts_gated(executor: StepExecutor) -> bool:
    import inspect

    bind = getattr(executor, "bind_run", None)
    return callable(bind) and "gated" in inspect.signature(bind).parameters


def _gated_binding(record: ExecutionRecord) -> dict[str, Any]:
    """ADR-112 B2: a run with a signed intent runs under the person's own
    account; its steps go through the person's gate (the lane's
    ``bind_run(gated=...)``). Other runs bind nothing more."""
    if not _is_gated(record):
        return {}
    from umrs.server.gated_step_lane import gated_run_for

    return {"gated": gated_run_for(record)}


def _bind_step_endpoint(
    executor: StepExecutor, metadata: dict[str, Any], decision: RoutingDecision
) -> None:
    """ADR-109 D-5: a lane whose steps reach their routed endpoint through a
    forwarder and a socket gets the endpoint the decision names (address,
    kind, credential) for the job, never for the step: the step's config and
    payload carry none of it. A decision that names no endpoint (an author's
    own ``api_base``, the env fallback) gives the job no forwarder."""
    if getattr(executor, "endpoint_socket", False) is not True:
        return
    if not (decision.endpoint_id and decision.api_base):
        return
    metadata[EXECUTOR_ENDPOINT_METADATA_KEY] = {
        "api_base": node_url(decision.api_base),
        "kind": "bentoml" if decision.serving_backend == "bentoml" else "vllm",
        "api_key": decision.api_key or "",
        "headers": dict(decision.headers or {}),
        # Whether the endpoint takes the site's key (never the key itself):
        # the lane reads it for a job of the platform's own account only.
        **({"uses_site_key": True} if decision.uses_site_key else {}),
    }


def _record_step_job(
    record: ExecutionRecord, step_name: str, job: dict[str, Any]
) -> None:
    """Keep the job's id and workdir in the step's (durable) record, one entry
    per workdir; a retry's or a result's ``set_step(extra=...)`` keeps them.
    A settle thread outliving its run writes to the record a durable retry
    replaced it with, never its stale snapshot over the live row."""
    from umrs.server.step_reaper import live_record, record_step_job

    live = live_record(record)
    record_step_job(live, step_name, _with_cancel_requester(live, job))


def _with_cancel_requester(
    record: ExecutionRecord, job: dict[str, Any]
) -> dict[str, Any]:
    """*job* with its cancel record naming who asked for the run's cancel
    (ADR-139 D-5). The step lane sends the scancel and knows only the job;
    the cancel route kept the request on the run's record. Only a scancel
    the lane sent for the run's cancel is named: one it sent on its own (a
    step deadline, a newer attempt) names nobody, also when somebody cancels
    the run afterwards."""
    from umrs.jobs.cancel_record import (
        CANCEL_KEY,
        CAUSE_KEY,
        CAUSE_RUN_CANCELLED,
        with_requester,
    )

    request = record.cancel_request
    cancel = job.get(CANCEL_KEY)
    for_run = job.get(CAUSE_KEY) == CAUSE_RUN_CANCELLED
    if not (for_run and request and isinstance(cancel, dict)):
        return job
    return {**job, CANCEL_KEY: with_requester(cancel, request)}


def _is_manual_gate(spec: dict[str, Any]) -> bool:
    return bool(spec.get("gate") or spec.get("manual_gate"))


#: Step-config keys that carry platform routing values (key, header values,
#: the routing record); uploaded code never receives them (build spec §2).
_PLATFORM_CREDENTIAL_KEYS = ("api_key", "headers", "_routing")
#: Config values a routing decision fills in when the author did not.
_ROUTED_CONFIG_KEYS = ("api_base", "model")


def _apply_step_routing(
    config: dict[str, Any],
    decision: RoutingDecision,
    spec: dict[str, Any],
    source_path: str | None,
    executor: StepExecutor | None = None,
) -> list[str]:
    """Merge the routing decision into the step config; an uploaded step's
    config then loses the routed key, headers and routing record — it is
    written into the step's workdir, readable by the step. Returns the
    config keys the decision filled in (the author set none of them)."""
    routed = [
        k for k in _ROUTED_CONFIG_KEYS if k not in config and getattr(decision, k, None)
    ]
    _apply_routing_decision_to_config(
        config,
        decision,
        reads_server_env=getattr(executor, "reads_server_env", False) is True,
    )
    if is_uploaded_step(str(spec.get("entrypoint") or ""), source_path):
        for key in _PLATFORM_CREDENTIAL_KEYS:
            config.pop(key, None)
    return routed


def _given_model(
    config: dict[str, Any], routed_keys: list[str], executor: StepExecutor
) -> str | None:
    """The ``model`` the step's code receives, for the run's provenance. An
    author's or a trigger's value wins over the router's. A staged lane takes
    the router's value out of the step's payload, so the step never sees it."""
    if "model" in routed_keys and callable(getattr(executor, "bind_run", None)):
        return None
    model = config.get("model")
    return model if isinstance(model, str) and model else None


def _execute_step(
    spec: dict[str, Any],
    *,
    wave_index: int,
    record: ExecutionRecord,
    router: StepRouter,
    project_id: str | None,
    user_id: str | None,
    parent_results_snapshot: dict[str, StepResult],
    parent_results: dict[str, StepResult],
    routing_log: dict[str, dict[str, Any]],
    affinity_state: dict[str, str],
    s3_client: _InMemoryS3Client,
    bucket: str,
    state_lock: threading.Lock,
    executor: StepExecutor,
    source_path: str | None = None,
    verified_project: str | None = None,
) -> tuple[str, StepResult | None, str | None]:
    """Execute a single step. Returns ``(step_name, result_or_None, error_or_None)``.

    All shared-state writes (``parent_results``, ``routing_log``) happen
    under ``state_lock``. ``record.set_step`` / ``record.update`` are
    already thread-safe via the record's own lock.

    The ``executor`` argument abstracts the ``setup → run → teardown``
    lifecycle (Slice 8). Default is in-process; setting
    ``UMRS_STEP_EXECUTOR=subprocess`` swaps in process isolation
    without changing any other behaviour.

    ``source_path`` is the uploaded workflow source tree; when present
    it is handed to out-of-process executors via
    ``EXECUTOR_SOURCE_DIR_METADATA_KEY`` so the worker can import the
    user step modules (in-process executors ignore it — the runner
    already put the directory on this process's ``sys.path``).
    """
    step_name = spec["name"]
    executor = _lane_for(executor, spec)
    record.set_step(step_name, status="running", started_at=time.time())

    # ---- W5: manual approval gate — no executor, wait for decision -------
    if _is_manual_gate(spec):
        return _execute_manual_gate(
            spec,
            wave_index=wave_index,
            record=record,
            routing_log=routing_log,
            state_lock=state_lock,
        )

    # ---- Validate entrypoint early (fail-fast for bad workflows) ---------
    err = _validate_step_entrypoint(spec, source_path)
    if err is not None:
        record.set_step(step_name, status="failed", error=err, finished_at=time.time())
        return step_name, None, err

    config = _assemble_step_config(spec, record.params)

    # ---- Routing ----------------------------------------------------------
    decision, routing_err = _resolve_step_decision(
        spec=spec,
        config=config,
        step_name=step_name,
        wave_index=wave_index,
        router=router,
        project_id=project_id,
        user_id=user_id,
        affinity_state=affinity_state,
        routing_log=routing_log,
        state_lock=state_lock,
        cancelled=lambda: bool(record.cancel_requested),
        record=record,
    )
    if routing_err is not None:
        record.set_step(
            step_name, status="failed", error=routing_err, finished_at=time.time()
        )
        return step_name, None, f"routing failed: {routing_err}"

    routed_keys = _apply_step_routing(config, decision, spec, source_path, executor)
    decision_dict = _redacted_decision(decision)
    decision_dict["wave_index"] = wave_index

    # ---- Slice 10/12: per-step image + GPU overrides ----------------------
    image_hint, gpu_hint = _apply_routing_overrides(spec, decision_dict)
    # The decision's ``model`` is what was routed; this is what the step got.
    decision_dict["given_model"] = _given_model(config, routed_keys, executor)

    with state_lock:
        routing_log[step_name] = decision_dict

    refused = _step_refusal(image_hint, executor, spec)
    if refused is not None:
        refusal_code, image_err = refused
        emit_step_refusal(
            reason=refusal_code,
            stage="run",
            actor=record.user_id,
            project_id=verified_project,
            execution_id=record.execution_id,
            job_id=record.durable_job_id,
            workflow_name=record.workflow_name,
            step=step_name,
        )
        record.set_step(
            step_name, status="failed", error=image_err, finished_at=time.time()
        )
        return step_name, None, image_err

    # ---- Build context ----------------------------------------------------
    upstream_keys = _collect_upstream_keys(spec, parent_results_snapshot)
    metadata = _executor_metadata(
        image_hint, gpu_hint, source_path, routed_keys, _gpu_count_hint(spec)
    )
    metadata.update(_topology_metadata(spec))
    metadata.update(_signed_image_metadata(record, step_name))
    _bind_step_lane(executor, spec, metadata, record, verified_project)
    _bind_step_endpoint(executor, metadata, decision)
    payload_s3_enabled, payload_bucket, payload_s3_prefix = _payload_s3_hint(metadata)
    _annotate_payload_mode(
        routing_log,
        step_name,
        state_lock,
        payload_s3_enabled,
        payload_bucket,
        payload_s3_prefix,
    )

    ctx = StepContext(
        s3=s3_client,
        input_bucket=bucket,
        input_keys=upstream_keys,
        output_bucket=bucket + "-output",
        # Keep source input_bucket for trigger objects; parent artifacts
        # live in the shared output bucket (common {input}-output pattern).
        parent_output_bucket=(bucket + "-output")
        if upstream_keys or (spec.get("depends_on") or [])
        else "",
        config=config,
        metadata=metadata,
        run_id=record.execution_id,
        parent_results=dict(parent_results_snapshot),
    )

    # ---- Execute (Slice 8: pluggable executor) ---------------------------
    # The executor drives setup → run → teardown. It translates any
    # phase-specific failure into ``StepExecutionError`` so we have
    # uniform exception handling regardless of inproc / subprocess /
    # future RPC backends. W3: per-step retry + soft deadline applied
    # here via ``_execute_with_retry`` (ADR-021 policy vocabulary).
    result, error, attempt, exec_time_ms = _execute_with_retry(
        executor=executor,
        spec=spec,
        config=config,
        ctx=ctx,
        record=record,
        step_name=step_name,
        decision=decision,
        routing_log=routing_log,
        state_lock=state_lock,
    )
    if error is not None:
        record.set_step(
            step_name, status="failed", error=error, finished_at=time.time()
        )
        return step_name, None, error
    assert result is not None  # error/result are mutex in _execute_with_retry

    _record_step_success(
        record=record,
        step_name=step_name,
        result=result,
        decision=decision,
        exec_time_ms=exec_time_ms,
        attempt=attempt,
        parent_results=parent_results,
        routing_log=routing_log,
        affinity_state=affinity_state,
        state_lock=state_lock,
    )
    _note_signed_image(routing_log, step_name, state_lock, executor, metadata)
    return step_name, result, None


def _execute_step_with_endpoint(
    spec: dict[str, Any], **kwargs: Any
) -> tuple[str, StepResult | None, str | None]:
    """:func:`_execute_step` inside the run's endpoint plan (ADR-123
    slice 3): a consumer whose key is not started yet starts it first
    (catch-up), and a finished step tells the plan (a passed gate fires
    the consumers waiting on it; a key's last consumer drops its lease)."""
    plan = plan_for(kwargs["record"])
    plan.before_execute(spec)
    name, result, err = _execute_step(spec, **kwargs)
    plan.step_done(name, err, is_gate_step(spec))
    return name, result, err


# ----------------------------------------------------------------------
# Runner phase helpers (complexity decomposition of run_workflow_record)
# ----------------------------------------------------------------------


def _emit_workflow_metric(
    record: ExecutionRecord, executor: StepExecutor | None, outcome: str
) -> None:
    """X1: workflow-run counter + end-to-end duration. Never raises."""
    try:
        name = (
            getattr(executor, "metric_name", None) or type(executor).__name__
            if executor is not None
            else "none"
        )
        started = record.started_at or record.submitted_at
        METRICS.workflow_run(name, outcome, max(0.0, time.time() - started))
    except Exception:
        logger.debug("workflow metrics emission failed", exc_info=True)


# Every workflow source root this process has prepared. Tracked so a
# run can drop cached modules from *other* workflows' trees too: two
# registered workflows commonly ship identically-named packages (the
# bundle convention is a ``steps`` package), and a same-name cache hit
# from a foreign tree silently runs the wrong workflow's code (real
# risk for bundle variants such as opossum-video-pipeline vs its
# -nogate sibling, both shipping ``steps.inventory``). Deleting from
# ``sys.modules`` never disturbs module objects already held by
# concurrently running workflows, so widening the purge is safe.
_KNOWN_SOURCE_ROOTS: list[str] = []


def _prepare_source_path(source_path: str | None) -> None:
    """Insert the workflow source dir into ``sys.path`` + purge stale
    cached modules so ``_load_step_class`` sees fresh code."""
    if not source_path or not os.path.isdir(source_path):
        return
    abs_source = os.path.abspath(source_path)
    if abs_source not in sys.path:
        sys.path.insert(0, abs_source)
    if abs_source not in _KNOWN_SOURCE_ROOTS:
        _KNOWN_SOURCE_ROOTS.append(abs_source)
    _purge_workflow_modules_under(_KNOWN_SOURCE_ROOTS)


def _find_s3cfg() -> str | None:
    """Locate the S3 config file across the known paths."""
    candidates = [
        os.path.expanduser("~/.config/umrs/s3cfg"),
        "/etc/umrs/s3cfg",
        os.path.expanduser("~/.config/umrs/s3cfg_mnagaso"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _boto3_client_from_s3cfg(s3cfg_path: str, bucket: str) -> Any:
    """Build a boto3 S3 client from an s3cfg file."""
    import configparser

    import boto3

    config = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    config.read(s3cfg_path)
    s3_host = config.get("default", "host_base", fallback="localhost")
    use_https = config.getboolean("default", "use_https", fallback=False)
    access_key = config.get("default", "access_key", fallback="")
    secret_key = config.get("default", "secret_key", fallback="")
    verify_ssl = config.getboolean("default", "check_ssl_certificate", fallback=True)
    protocol = "https" if use_https else "http"
    endpoint_url = f"{protocol}://{s3_host}"
    client = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        verify=verify_ssl,
    )
    logger.info("Using real S3 client (endpoint=%s, bucket=%s)", endpoint_url, bucket)
    return client


def _project_bound_s3(project_id: str | None, bucket: str | None = None) -> Any:
    """The run project's bound object-store client (ADR-077), or None.

    Resolved by ``resolve_bucket_store`` (ADR-115 D-3), the same rule the
    files routes use, so a run and a download agree on the store.

    Raises ``ProjectStorageUnavailable`` when the binding registry cannot
    be read for a never-resolved project — the run must not fall back to
    another store with a bound project's data.
    """
    if not project_id:
        return None
    from umrs.shared.storage.project_storage import resolve_bucket_store

    bound = resolve_bucket_store(bucket, project_id, default=None)
    if bound is None:
        return None
    logger.info(
        "Using project-bound S3 store (project=%s, endpoint=%s)",
        project_id,
        bound.endpoint_url,
    )
    return bound.get_client()


def _resolve_s3_client(
    record: ExecutionRecord,
    state_lock: threading.Lock,
    project_id: str | None = None,
) -> tuple[Any, str]:
    """Pick the S3 client for this run; returns ``(client, bucket)``.

    A real bucket in workflow params triggers the boto3 path; any
    config problem degrades to the in-memory shim with the synthetic
    ``wf-runner`` bucket. ``bucket`` coming in is already the
    *physical* S3 bucket name — the client resolves the user-facing
    alias to ``{user}.{project}.{alias}`` before sending RUN_WORKFLOW.
    The step context derives the output bucket as ``<bucket>-output``,
    so the output bucket must be provisioned alongside the input bucket.
    A project with a storage binding (ADR-077) reads and writes that
    bucket pair in its own store.
    """
    bucket = record.params.get("bucket", "wf-runner")
    if bucket == "wf-runner":
        return _InMemoryS3Client(record, state_lock=state_lock), bucket
    bound_client = _project_bound_s3(project_id, bucket)
    if bound_client is not None:
        return bound_client, bucket
    try:
        s3cfg_path = _find_s3cfg()
        if s3cfg_path is None:
            logger.warning("S3 config not found. Falling back to in-memory S3.")
        else:
            return _boto3_client_from_s3cfg(s3cfg_path, bucket), bucket
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to create real S3 client: %s. Falling back to in-memory.", exc
        )
    return _InMemoryS3Client(record, state_lock=state_lock), "wf-runner"


_EXECUTION_MODE_EXECUTOR = {
    "in_process": "inproc",
    "subprocess": "subprocess",
    "slurm": "slurm",
}


def _executor_name_from_execution_mode(mode: Any) -> str | None:
    """Map a workflow-level ``execution_mode`` to the step-executor name.

    The workflow's declared mode is authoritative for its own steps: it must
    not inherit the provisioning-level ``UMRS_STEP_EXECUTOR`` that
    ``SiteConfig.inject_env()`` plants in the long-lived server process
    (semantic collision — user runs failed at setup when the site kind is
    ``slurm`` but the (in-process) workflow lacked an image).  Unknown or
    absent modes keep the legacy env-based default.
    """
    if not isinstance(mode, str):
        return None
    return _EXECUTION_MODE_EXECUTOR.get(mode.strip().lower())


def _settle_before_run(
    record: ExecutionRecord,
    workflow_json: dict[str, Any],
    steps_spec: list[dict[str, Any]],
    source_path: str | None,
    executor: StepExecutor | None,
    verified_project: str | None = None,
) -> tuple[bool, str | None]:
    """Outcomes decided before any step runs: nothing to run (succeeded), or
    uploaded code on a server with no HPC lane, or on a lane the run's
    verified project may not use (refused, ADR-112). Else the executor name
    for the run."""
    if not steps_spec:
        record.update(status="succeeded", finished_at=time.time(), progress=1.0)
        _emit_workflow_metric(record, executor, "succeeded")
        return True, None
    worker, refusal = _workflow_executor_name(
        workflow_json,
        steps_spec,
        source_path,
        injected=executor is not None,
        run_identity=(record.user_id, verified_project, _is_gated(record)),
    )
    refusal = refusal or _topology_refusal(workflow_json, worker, source_path, executor)
    if refusal:
        emit_step_refusal(
            reason=LANE_UNAVAILABLE if refusal == _NO_HPC_LANE else refusal,
            stage="run",
            actor=record.user_id,
            project_id=verified_project,
            execution_id=record.execution_id,
            job_id=record.durable_job_id,
            workflow_name=record.workflow_name,
        )
        record.update(status="failed", error=refusal, finished_at=time.time())
        _emit_workflow_metric(record, executor, "failed")
        # A refused re-dispatch reconciles nothing, and a refusal is a kill
        # switch (the lane off, no verified image): end the earlier jobs.
        _reap_step_jobs(record, for_retry=False)
        return True, None
    return False, worker


def _topology_refusal(
    workflow_json: dict[str, Any],
    lane: str | None,
    source_path: str | None = None,
    injected: Any = None,
) -> str:
    """Why the run's typed step resources (ADR-139 D-3) cannot run, or "":
    a malformed or ambiguous block, or a step whose own lane has no executor
    that runs a topology. Such a step is never run on one node instead. An
    *injected* executor that says ``runs_topology`` stands as given."""
    try:
        topologies = resolve_workflow_topologies(workflow_json)
    except TopologyError as exc:
        return f"invalid workflow resources: {exc}"
    if getattr(injected, "runs_topology", False):
        return ""
    lanes = _step_lane_names(workflow_json, lane or "", source_path)
    refusals = (
        topology_lane_refusal(name, lanes.get(name, lane or ""))
        for name, topology in topologies.items()
        if topology is not None
    )
    return next((refusal for refusal in refusals if refusal), "")


def _step_lane_names(
    workflow_json: dict[str, Any], lane: str, source_path: str | None
) -> dict[str, str]:
    """The lane of each step that does not run on *lane*: the
    platform-template steps of a run split by :func:`_split_step_lanes`
    keep the lane the workflow asked for."""
    template = _executor_name_from_execution_mode(workflow_json.get("execution_mode"))
    if lane not in STAGED_LANES or template == lane:
        return {}
    names = _template_step_names(workflow_json.get("steps"), source_path)
    return dict.fromkeys(names, template or "")


def _template_step_names(steps: Any, source_path: str | None) -> list[str]:
    """The names of the steps that are not uploaded code."""
    names: list[str] = []
    for step in steps or []:
        entrypoint = str(step.get("entrypoint") or "") if isinstance(step, dict) else ""
        if isinstance(step, dict) and not is_uploaded_step(entrypoint, source_path):
            names.append(str(step.get("name") or ""))
    return names


def _reap_step_jobs(record: ExecutionRecord, for_retry: bool | None = None) -> None:
    """The run ended or was refused: no attempt of its steps will reconcile
    the Slurm jobs and workdirs they left (a restart, a skipped step, the
    lane switched off) — the step lane's reaper ends them."""
    try:
        from umrs.server.step_reaper import reap_run_jobs, unreaped_steps

        if unreaped_steps(record):
            reap_run_jobs(record, for_retry=for_retry)
    except Exception:
        logger.warning(
            "step lane: reaping the jobs of run %s failed",
            record.execution_id,
            exc_info=True,
        )


def _workflow_executor_name(
    workflow_json: dict[str, Any],
    steps_spec: list[dict[str, Any]],
    source_path: str | None,
    *,
    injected: bool,
    run_identity: tuple[Any, ...] = (None, None),
) -> tuple[str | None, str]:
    """(executor name, refusal) for this run. Uploaded code (ADR-074
    Amendment 1) runs on the site's connected-HPC lane, never in-process.
    Any run on that lane, uploaded code or built-in steps, runs only for a
    caller the site's ``hpc_access`` admits (ADR-112 D-2: staged steps are
    user work); an injected executor (tests) stands as given.

    *run_identity* is ``(user_id, verified project[, has intent])``: the
    project is the gateway-verified one, never the ``params.project_id``
    claim; a signed intent (ADR-112 B2) decides a ``user_account`` run.
    A site that opted into the local staged podman lane (ADR-091) runs the
    uploaded code there: this host's compute, no HPC account involved."""
    worker = _executor_name_from_execution_mode(workflow_json.get("execution_mode"))
    if injected:
        return worker, ""
    if not workflow_has_uploaded_code(steps_spec, source_path):
        return _builtin_lane(worker, run_identity)
    lane = uploaded_code_lane(worker)
    if lane == LEGACY_IN_PROCESS:
        return _builtin_lane(_legacy_uploaded_lane(worker, source_path), run_identity)
    if not lane:
        return None, _NO_HPC_LANE
    if lane == PODMAN_STAGED_LANE:
        return lane, ""
    refusal = _uploaded_lane_refusal(lane, run_identity)
    return (None, refusal) if refusal else (lane, "")


def _uploaded_lane_refusal(lane: str, run_identity: tuple[Any, ...]) -> str:
    """The identity refusal on *lane*; and a service run on a site whose
    only open path is the gated one (no helper lane, ADR-112 B2.0 §10.5)
    has no HPC lane (only a ``user_account`` run carries an intent)."""
    from umrs.server.hpc_user_work import lane_has_gated_path
    from umrs.server.step_trust import hpc_lane_available

    refusal = _hpc_identity_refusal(*run_identity, gated=lane_has_gated_path(lane))
    if refusal or _has_intent(run_identity) or hpc_lane_available():
        return refusal
    return _NO_HPC_LANE


def _has_intent(run_identity: tuple[Any, ...]) -> bool:
    return len(run_identity) > 2 and bool(run_identity[2])


def _builtin_lane(
    worker: str | None, run_identity: tuple[Any, ...]
) -> tuple[str | None, str]:
    """(executor name, refusal) for a run of built-in steps only: the lane
    the workflow asks for, refused when that is the HPC lane and the site's
    ``hpc_access`` does not admit the run (review 2026-11-08: a built-in
    ``execution_mode: slurm`` run reached the site's login unchecked)."""
    from umrs.server.hpc_user_work import lane_has_gated_path, requests_hpc_lane

    if not requests_hpc_lane(worker):
        return worker, ""
    refusal = _hpc_identity_refusal(*run_identity, gated=lane_has_gated_path(worker))
    return (None, refusal) if refusal else (worker, "")


def _hpc_identity_refusal(
    user_id: str | None,
    verified_project: str | None,
    has_intent: bool = False,
    *,
    gated: bool = True,
) -> str:
    """Why this run's user work may not use the HPC lane here, or ``""``.

    Defence in depth behind the trigger-time refusal (ADR-112 A.3.4): a
    durable re-dispatch or a direct launch still meets the site's rule.
    ``is_admin`` comes from the user record (unreadable is not admin), the
    same source every admission check reads. A run that resolves to the
    person's own account needs its signed intent, and only such a run may
    carry one (ADR-112 B2, ``signature_required`` / ``intent_invalid``).
    *gated* says the chosen lane has a gated path; on one without (a local
    ``sbatch`` lane runs as the server's login) a ``user_account`` run
    refuses ``lane_not_gated`` (I-1, fixer finding 2026-11-08).
    """
    from umrs.orchestrator.hpc_identity import HpcAccessRefused
    from umrs.server.hpc_user_work import intent_refusal_text, runner_refusal_text
    from umrs.shared.hpc_user_work_access import resolve_user_work

    try:
        identity = resolve_user_work(
            user_id=user_id, project_id=verified_project, gated=gated
        )
    except HpcAccessRefused as exc:
        return runner_refusal_text(exc)
    return intent_refusal_text(identity, has_intent)


class _StepLanes:
    """Per-step lanes for a run whose uploaded steps go to the HPC lane
    (ADR-074 Amendment 1): its platform-template steps keep the lane the
    workflow itself asked for (in-process by default). The staged lane has
    no network, so an LLM or vision template there could only fail."""

    def __init__(
        self, uploaded: StepExecutor, template: StepExecutor, source_path: str | None
    ) -> None:
        self.uploaded, self.template, self.source_path = uploaded, template, source_path
        self.metric_name = type(uploaded).__name__

    def pick(self, spec: dict[str, Any]) -> StepExecutor:
        entrypoint = str(spec.get("entrypoint") or "")
        if is_uploaded_step(entrypoint, self.source_path):
            return self.uploaded
        return self.template

    def shutdown(self) -> None:
        _try_shutdown_executor(self.uploaded)
        _try_shutdown_executor(self.template)


def _lane_for(executor: Any, spec: dict[str, Any]) -> StepExecutor:
    return executor.pick(spec) if isinstance(executor, _StepLanes) else executor


def _split_step_lanes(
    executor: StepExecutor,
    workflow_json: dict[str, Any],
    steps_spec: list[dict[str, Any]],
    source_path: str | None,
    worker: str | None,
) -> Any:
    """The run's executor, or :class:`_StepLanes` when uploaded code was sent
    to a staged lane (*worker*: the HPC lane or the local podman lane of
    ADR-091) while the workflow asked for another lane and also carries
    platform-template steps."""
    template_worker = _executor_name_from_execution_mode(
        workflow_json.get("execution_mode")
    )
    if worker not in STAGED_LANES or template_worker == worker:
        return executor
    uploaded = sum(
        is_uploaded_step(str(s.get("entrypoint") or ""), source_path)
        for s in steps_spec
    )
    if uploaded == len(steps_spec):
        return executor
    return _StepLanes(executor, build_step_executor(name=template_worker), source_path)


def _legacy_uploaded_lane(worker: str | None, source_path: str | None) -> str | None:
    """``step_executor.uploaded_code: legacy_in_process`` — the explicit
    transition switch: the pre-ADR-074 behaviour (the manifest or the
    deployment picks the lane, the uploaded tree joins this process's
    ``sys.path``), logged on every run."""
    logger.warning(
        "uploaded step code from %s runs on the legacy lane %r, not the HPC "
        "lane: step_executor.uploaded_code is legacy_in_process (ADR-074 "
        "transition switch)",
        source_path,
        worker or os.environ.get("UMRS_STEP_EXECUTOR") or "inproc",
    )
    _prepare_source_path(source_path)
    return worker


def _resolve_runner_defaults(
    router: StepRouter | None,
    executor: StepExecutor | None,
    name: str | None = None,
) -> tuple[StepRouter, StepExecutor]:
    """Fill router/executor with defaults when not injected (tests inject).

    ``name`` is the workflow-authoritative executor name (from
    ``execution_mode``); ``None`` preserves the env-derived selection.
    """
    if router is None:
        router = build_default_router()
    if executor is None:
        executor = build_step_executor(name=name)
    return router, executor


def _settle_lanes(
    record: ExecutionRecord,
    workflow_json: dict[str, Any],
    steps_spec: list[dict[str, Any]],
    source_path: str | None,
    injected: tuple[StepRouter | None, StepExecutor | None],
    verified_project: str | None,
) -> tuple[StepRouter, Any] | None:
    """The run's ``(router, executor)``, or None when it already ended: settled
    by :func:`_settle_before_run`, or failed because the site names a step
    executor that does not exist (its steps never run in this process
    instead). The executor already built is then shut down, and an earlier
    dispatch's step jobs are ended as for a refusal."""
    router, executor = injected
    settled, worker = _settle_before_run(
        record, workflow_json, steps_spec, source_path, executor, verified_project
    )
    if settled:
        return None
    try:
        router, executor = _resolve_runner_defaults(router, executor, name=worker)
        return router, _split_step_lanes(
            executor, workflow_json, steps_spec, source_path, worker
        )
    except StepExecutorNameError as exc:
        _fail_run(record, executor, str(exc))
        _try_shutdown_executor(executor)
        _reap_step_jobs(record, for_retry=False)
        return None


def _mark_wave_skipped(
    level: list[dict[str, Any]],
    *,
    wave_index: int,
    record: ExecutionRecord,
    routing_log: dict[str, dict[str, Any]],
    state_lock: threading.Lock,
    completed: int,
    total: int,
) -> int:
    """Record a post-failure wave as skipped; advance progress."""
    for spec in level:
        _mark_skipped(
            spec,
            wave_index=wave_index,
            record=record,
            routing_log=routing_log,
            state_lock=state_lock,
        )
        completed += 1
        record.update(progress=completed / total)
    return completed


def _run_wave(
    *,
    wave_index: int,
    level: list[dict[str, Any]],
    record: ExecutionRecord,
    router: StepRouter,
    project_id: str | None,
    user_id: str | None,
    executor: StepExecutor,
    parent_results: dict[str, StepResult],
    routing_log: dict[str, dict[str, Any]],
    affinity_state: dict[str, str],
    s3_client: Any,
    bucket: str,
    state_lock: threading.Lock,
    max_workers_cap: int,
    source_path: str | None = None,
    verified_project: str | None = None,
) -> list[str]:
    """Execute one DAG wave (directly when linear, pooled when parallel).

    Returns collected ``step: error`` strings. Sibling-tolerant: a step
    exception does not cancel in-flight siblings; the level barrier is
    awaited and the caller marks the workflow failed.
    """
    # Snapshot parent_results once per wave so siblings see a stable
    # view (they're independent by definition; this is mostly for
    # safety against mid-wave mutation).
    with state_lock:
        snapshot = dict(parent_results)
    wave_started = time.monotonic()
    wave_errors: list[str] = []

    if len(level) == 1:
        name, _result, err = _execute_step_with_endpoint(
            level[0],
            wave_index=wave_index,
            record=record,
            router=router,
            project_id=project_id,
            user_id=user_id,
            parent_results_snapshot=snapshot,
            parent_results=parent_results,
            routing_log=routing_log,
            affinity_state=affinity_state,
            s3_client=s3_client,
            bucket=bucket,
            state_lock=state_lock,
            executor=executor,
            source_path=source_path,
            verified_project=verified_project,
        )
        if err is not None:
            wave_errors.append(f"{name}: {err}")
    else:
        _run_wave_parallel(
            level,
            snapshot=snapshot,
            wave_errors=wave_errors,
            max_workers_cap=max_workers_cap,
            wave_index=wave_index,
            record=record,
            router=router,
            project_id=project_id,
            user_id=user_id,
            executor=executor,
            parent_results=parent_results,
            routing_log=routing_log,
            affinity_state=affinity_state,
            s3_client=s3_client,
            bucket=bucket,
            state_lock=state_lock,
            source_path=source_path,
            verified_project=verified_project,
        )

    wave_duration_ms = (time.monotonic() - wave_started) * 1000.0
    logger.info(
        "workflow=%s wave=%d size=%d duration_ms=%.1f errors=%d",
        record.workflow_name,
        wave_index,
        len(level),
        wave_duration_ms,
        len(wave_errors),
    )
    return wave_errors


def _run_wave_parallel(
    level: list[dict[str, Any]],
    *,
    snapshot: dict[str, StepResult],
    wave_errors: list[str],
    max_workers_cap: int,
    wave_index: int,
    record: ExecutionRecord,
    router: StepRouter,
    project_id: str | None,
    user_id: str | None,
    executor: StepExecutor,
    parent_results: dict[str, StepResult],
    routing_log: dict[str, dict[str, Any]],
    affinity_state: dict[str, str],
    s3_client: Any,
    bucket: str,
    state_lock: threading.Lock,
    source_path: str | None = None,
    verified_project: str | None = None,
) -> None:
    """Fan a parallel wave over the thread pool and collect errors."""
    workers = min(len(level), max_workers_cap)
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix=f"wf-{record.execution_id}-w{wave_index}",
    ) as pool:
        futures = [
            pool.submit(
                _execute_step_with_endpoint,
                spec,
                wave_index=wave_index,
                record=record,
                router=router,
                project_id=project_id,
                user_id=user_id,
                parent_results_snapshot=snapshot,
                parent_results=parent_results,
                routing_log=routing_log,
                affinity_state=affinity_state,
                s3_client=s3_client,
                bucket=bucket,
                state_lock=state_lock,
                executor=executor,
                source_path=source_path,
                verified_project=verified_project,
            )
            for spec in level
        ]
        # Wait for *all* futures (sibling completion). We do not
        # cancel in-flight steps even if one raises; this keeps
        # any partial outputs consistent with what the step
        # already wrote to the record.
        for future in futures:
            try:
                name, _result, err = future.result()
            except Exception as exc:
                # _execute_step is supposed to capture all
                # exceptions internally; this branch is purely
                # defensive.
                logger.exception("Unexpected exception escaping _execute_step")
                wave_errors.append(f"<unknown>: {exc}")
                continue
            if err is not None:
                wave_errors.append(f"{name}: {err}")


def _finalize_run(
    record: ExecutionRecord,
    *,
    first_error: str | None,
    parent_results: dict[str, StepResult],
    levels: list[list[dict[str, Any]]],
    executor: StepExecutor,
    state_lock: threading.Lock,
) -> None:
    """Persist step outputs, set the terminal record status, and reap what
    the run's steps left on the cluster."""
    _finalize_status(
        record,
        first_error=first_error,
        parent_results=parent_results,
        levels=levels,
        executor=executor,
        state_lock=state_lock,
    )
    _reap_step_jobs(record)


def _finalize_status(
    record: ExecutionRecord,
    *,
    first_error: str | None,
    parent_results: dict[str, StepResult],
    levels: list[list[dict[str, Any]]],
    executor: StepExecutor,
    state_lock: threading.Lock,
) -> None:
    if record.cancel_requested and first_error is not None:
        # Cancel delivered during a failing wave (e.g. W5 gate cancel):
        # the cancel wins over the step failure for the terminal status.
        record.update(status="cancelled", error=first_error, finished_at=time.time())
        _emit_workflow_metric(record, executor, "cancelled")
        _try_shutdown_executor(executor)
        return
    with state_lock:
        record.results["steps"] = {
            name: _serialise_step_extra(res) for name, res in parent_results.items()
        }
    if first_error is not None:
        record.update(
            status="failed",
            error=first_error,
            finished_at=time.time(),
        )
        _emit_workflow_metric(record, executor, "failed")
        _try_shutdown_executor(executor)
        return

    with state_lock:
        last_level = levels[-1] if levels else []
        if last_level:
            # Pick a deterministic "final": last step in the last wave by
            # declaration order. With multiple terminal steps this matches
            # the legacy behaviour (which used the topo-sort tail).
            last_name = last_level[-1]["name"]
            last_result = parent_results.get(last_name)
            if last_result is not None:
                record.results["final"] = _serialise_step_extra(last_result)
        _stamp_ingest_selection(record, levels, parent_results)

    record.update(
        status="succeeded",
        progress=1.0,
        finished_at=time.time(),
    )
    _emit_workflow_metric(record, executor, "succeeded")
    _try_shutdown_executor(executor)


def _stamp_ingest_selection(
    record: ExecutionRecord,
    levels: list[list[dict[str, Any]]],
    parent_results: dict[str, StepResult],
) -> None:
    """ADR-105 D-10 (A105-S7): the steps' ``outputs[].ingest`` flags select
    which stored outputs the run's auto-ingest takes (``shared.step_ingest``).
    No flag declared: nothing is recorded and every output is ingested."""
    from umrs.shared.step_ingest import INGEST_KEYS_RESULT, ingest_selection

    steps = [spec for level in levels for spec in level]
    selected = ingest_selection(steps, parent_results)
    if selected is not None:
        record.results[INGEST_KEYS_RESULT] = selected


def _fail_run(record: ExecutionRecord, executor: Any, error: str) -> None:
    """Mark a run failed before any step launched."""
    record.update(status="failed", error=error, finished_at=time.time())
    _emit_workflow_metric(record, executor, "failed")


def _prepare_run(
    record: ExecutionRecord,
    steps_spec: list[dict[str, Any]],
    state_lock: threading.Lock,
    project_id: str | None,
    executor: Any,
    plan_hooks: tuple[Any, Any] = (None, None),
) -> tuple[list[Any], Any, str, Any] | None:
    """``(levels, s3 client, bucket, endpoint plan)``, or None after marking
    the run failed. The plan (ADR-123 slice 3) is built from the canonical
    specs (with their upstream closure) and registered for the dispatch;
    *plan_hooks* is ``(plan factory, legacy prelaunch)``.

    Refusals: an invalid DAG, and an unreadable project storage binding
    (ADR-077) — the run fails loudly instead of writing a bound project's
    data to another store.
    """
    from umrs.shared.storage.project_storage import ProjectStorageUnavailable

    try:
        levels, canonical = _build_levels(steps_spec)
    except (DAGValidationError, ValueError) as exc:
        _fail_run(record, executor, str(exc))
        return None
    try:
        s3_client, bucket = _resolve_s3_client(
            record, state_lock, project_id=project_id
        )
    except ProjectStorageUnavailable as exc:
        _fail_run(record, executor, f"project storage binding unreadable: {exc}")
        return None
    plan = build_run_plan(plan_hooks, record, canonical, levels)
    return levels, s3_client, bucket, plan


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------


def run_workflow_record(
    record: ExecutionRecord,
    *,
    source_path: str | None,
    workflow_json: dict[str, Any],
    router: StepRouter | None = None,
    project_id: str | None = None,
    user_id: str | None = None,
    executor: StepExecutor | None = None,
    prelaunch: Callable[[ExecutionRecord], None] | None = None,
    verified_project: str | None = None,
    endpoint_plan: Callable[..., Any] | None = None,
) -> None:
    """Run a record and release its process-local K19 state on every exit."""
    try:
        _run_workflow_record(
            record,
            source_path=source_path,
            workflow_json=workflow_json,
            router=router,
            project_id=project_id,
            user_id=user_id,
            executor=executor,
            prelaunch=prelaunch,
            verified_project=verified_project,
            endpoint_plan=endpoint_plan,
        )
    finally:
        from .gated_step_lane import clear_run_respec

        clear_run_respec(record)
        # ADR-123 slice 3: the dispatch's endpoint plan goes with it.
        forget_plan(record)
        # ADR-123 slice 2: this dispatch no longer needs any endpoint.
        release_run_endpoints(record)


def _run_workflow_record(
    record: ExecutionRecord,
    *,
    source_path: str | None,
    workflow_json: dict[str, Any],
    router: StepRouter | None = None,
    project_id: str | None = None,
    user_id: str | None = None,
    executor: StepExecutor | None = None,
    prelaunch: Callable[[ExecutionRecord], None] | None = None,
    verified_project: str | None = None,
    endpoint_plan: Callable[..., Any] | None = None,
) -> None:
    """Execute the workflow described by ``workflow_json`` in-process.

    Updates ``record`` as steps progress. Sets a terminal status
    (``succeeded`` / ``failed`` / ``cancelled``) before returning.

    Steps that share a wave (no ``depends_on`` ordering between them)
    run concurrently on a thread pool capped at
    ``UMRS_RUNNER_MAX_PARALLEL_STEPS`` (default 8). Failures are
    sibling-tolerant: a step exception does **not** cancel in-flight
    siblings; the level barrier is awaited, the workflow is marked
    ``failed``, and dependent steps in later waves are recorded as
    ``skipped`` rather than executed.

    ``router`` is the step-level resolver. When ``None`` a default router
    is constructed; that default has no registry hooks and falls back to
    env vars, which preserves today's behaviour for tests.

    ``executor`` is the per-step execution backend (Slice 8). When
    ``None`` it is built from ``UMRS_STEP_EXECUTOR`` (deployment override),
    else the workflow manifest ``execution_mode``, else ``inproc``. Tests
    inject a custom executor to assert isolation semantics without
    spawning real subprocesses.

    ``endpoint_plan`` (ADR-123 slice 3) is the handler's plan factory,
    ``factory(record, canonical_specs, levels)``: the plan starts each
    endpoint the steps need when its consumers' start condition holds (run
    start, a gate passed, a predecessor wave started) and drops the run's
    lease once a key's last consumer is done. ``prelaunch`` is the legacy
    hook: it runs once the run is accepted (not refused, workflow valid)
    and before the first wave. Neither ever fails the run.

    ``verified_project`` is the run's gateway-verified project (None when
    unverified). Uploaded code bound for the HPC lane is refused unless the
    site's ``hpc_access`` admits it (ADR-112); ``project_id`` stays the
    recorded project for routing and storage.
    """
    record.update(status="running", started_at=time.time())
    # ADR-074 D-2: the uploaded tree never joins this process's sys.path (a
    # later import of any name it carries would run its code here); the
    # out-of-process workers get it through the executor metadata.

    steps_spec: list[dict[str, Any]] = list(workflow_json.get("steps", []))
    lanes = _settle_lanes(
        record,
        workflow_json,
        steps_spec,
        source_path,
        (router, executor),
        verified_project,
    )
    if lanes is None:
        return
    router, executor = lanes
    steps_spec = _typed_steps(workflow_json, steps_spec)

    state_lock = threading.Lock()
    prepared = _prepare_run(
        record, steps_spec, state_lock, project_id, executor, (endpoint_plan, prelaunch)
    )
    if prepared is None:
        return
    levels, s3_client, bucket, plan = prepared
    record_serving_plan(record, levels, router)
    start_plan(plan, record)

    parent_results: dict[str, StepResult] = {}
    routing_log: dict[str, dict[str, Any]] = {}
    # Per-execution map: step_name -> endpoint_id of the endpoint the
    # step ran on. Populated under ``state_lock`` after each step
    # succeeds; consumed by dependents to bias routing toward the same
    # endpoint (best-effort tiebreaker, not a constraint).
    affinity_state: dict[str, str] = {}
    # Each dispatch routes every step afresh: a re-dispatched record (its
    # results back from the store) must not keep the first dispatch's log
    # while this one's routes go to a dict nobody stores.
    record.results["_routing"] = routing_log

    total = sum(len(level) for level in levels)
    completed = 0
    max_workers_cap = _max_parallel_steps()
    first_error: str | None = None

    for wave_index, level in enumerate(levels):
        if record.cancel_requested:
            record.update(status="cancelled", finished_at=time.time())
            _emit_workflow_metric(record, executor, "cancelled")
            _try_shutdown_executor(executor)
            _reap_step_jobs(record)
            return
        if first_error is not None:
            # A previous wave produced a failure: mark dependents skipped
            # without launching them.
            completed = _mark_wave_skipped(
                level,
                wave_index=wave_index,
                record=record,
                routing_log=routing_log,
                state_lock=state_lock,
                completed=completed,
                total=total,
            )
            continue

        plan.wave_starting(wave_index)
        wave_errors = _run_wave(
            wave_index=wave_index,
            level=level,
            record=record,
            router=router,
            project_id=project_id,
            user_id=user_id,
            executor=executor,
            parent_results=parent_results,
            routing_log=routing_log,
            affinity_state=affinity_state,
            s3_client=s3_client,
            bucket=bucket,
            state_lock=state_lock,
            max_workers_cap=max_workers_cap,
            source_path=source_path,
            verified_project=verified_project,
        )
        completed += len(level)
        record.update(progress=completed / total)

        if wave_errors and first_error is None:
            first_error = wave_errors[0]

    _finalize_run(
        record,
        first_error=first_error,
        parent_results=parent_results,
        levels=levels,
        executor=executor,
        state_lock=state_lock,
    )


def _try_shutdown_executor(executor: StepExecutor | None) -> None:
    """Call ``shutdown()`` if the executor supports it (pool executors)."""
    shutdown = getattr(executor, "shutdown", None)
    if shutdown is not None:
        try:
            shutdown()
        except Exception as exc:  # noqa: BLE001
            logger.warning("executor shutdown failed: %s", exc)


def _mark_skipped(
    spec: dict[str, Any],
    *,
    wave_index: int,
    record: ExecutionRecord,
    routing_log: dict[str, dict[str, Any]],
    state_lock: threading.Lock,
) -> None:
    """Mark a step as ``skipped`` because an earlier wave failed."""
    step_name = spec["name"]
    now = time.time()
    record.set_step(
        step_name,
        status="skipped",
        started_at=now,
        finished_at=now,
        error="skipped due to earlier failure",
    )
    with state_lock:
        routing_log[step_name] = {
            "resolved_via": "skipped",
            "wave_index": wave_index,
        }


def _serialise_step_extra(result: StepResult) -> dict[str, Any]:
    """Return a JSON-safe view of ``result.extra`` plus output keys."""
    safe_extra: dict[str, Any] = {}
    for key, value in (result.extra or {}).items():
        try:
            import json as _json

            _json.dumps(value, default=str)
            safe_extra[key] = value
        except Exception:  # noqa: BLE001
            safe_extra[key] = repr(value)
    return {"output_keys": list(result.output_keys or []), "extra": safe_extra}


def get_blob(record: ExecutionRecord, key: str) -> bytes | None:
    """Return raw bytes for an artifact key, or ``None`` if missing."""
    return record.results.get("blobs", {}).get(key)


def list_artifacts(record: ExecutionRecord) -> Iterable[tuple[str, int]]:
    """Yield ``(key, size_bytes)`` pairs for every uploaded artifact."""
    blobs: dict[str, bytes] = record.results.get("blobs", {}) or {}
    for key, body in blobs.items():
        yield key, len(body)


def _step_reads_site_key(decision: RoutingDecision, reads_server_env: bool) -> bool:
    """True when the step reads the site's key for its site endpoint itself; a
    worker elsewhere cannot, and has only the key in its config."""
    return (
        reads_server_env
        and decision.uses_site_key
        and resolve_service_key() is not None
    )


def _apply_routing_decision_to_config(
    config: dict[str, Any],
    decision: RoutingDecision,
    *,
    reads_server_env: bool = False,
) -> None:
    """Merge a routing decision into the per-step config dict.

    Existing values in ``config`` win — workflow authors can still pin a
    specific ``api_base`` / ``model`` per step. The decision is stored
    under ``_routing`` (underscore prefix = internal) so newer templates
    can introspect *how* they were resolved. ``reads_server_env``: the step
    runs where the server's environment is.
    """
    config["_routing"] = _redacted_decision(decision)
    if decision.api_base:
        config.setdefault("api_base", decision.api_base)
    if decision.api_key and not _step_reads_site_key(decision, reads_server_env):
        config.setdefault("api_key", decision.api_key)
    if decision.model:
        config.setdefault("model", decision.model)
    if decision.headers:
        existing_headers = dict(config.get("headers") or {})
        for k, v in decision.headers.items():
            existing_headers.setdefault(k, v)
        config["headers"] = existing_headers
