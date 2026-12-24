"""
Endpoint Registry for Mini-RiVault instances.

This module provides a registry of active inference endpoints,
keyed by (project_id, job_id). Gateway uses this to discover which endpoint
to route requests to.

Multiple endpoints per model are supported via the ``variant`` field, allowing
parameter-differentiated deployments (e.g. different ctx lengths, node counts,
parallel strategies) and load-based scaling of identical replicas.

UMRS readiness polling (U-107) is the authoritative source of endpoint status.
Backends only provide discovery coordinates (host/port).

Storage backends (U-109):
- InMemoryBackend: Default, for single-instance deployment
- PostgresBackend: For HA deployment with persistence
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any

from .co_serve import CO_SERVED_BY_KEY
from .endpoint_access import ACCESS_BASE_KEY, OWNER_BASE, is_owner_base
from .role_probes import ROLE_PROBES
from .serve_window import start_clock, window_fields

if TYPE_CHECKING:
    from .registry_backend import RegistryBackend

logger = logging.getLogger(__name__)


#: A caller-given narrowing of the rows a selection considers.
RowFilter = Callable[[Any], bool]


def _default_owner_type(project_id: str) -> str:
    """Infer the effective owner type for legacy registry records."""
    if project_id == "rivault":
        return "system"
    return "user"


def _serves(ep: Any, model: str, variant: str | None, min_ttl: float) -> bool:
    """A live row for this model (catalog or served name) with TTL to spare."""
    if ep.status not in (EndpointStatus.READY, EndpointStatus.DEGRADED):
        return False
    if ep.model != model and ep.metadata.get("served_model_name") != model:
        return False
    if variant is not None and ep.variant != variant:
        return False
    return ep.ttl_remaining_sec is None or ep.ttl_remaining_sec >= min_ttl


def _in_project(ep: Any, project_id: str, include_owner_base: bool) -> bool:
    """Is ``ep`` the project's row for project-keyed selection (ADR-122 D-5)?

    Owner-base rows are left out unless the caller names them
    (``include_owner_base``: lifecycle and operator code only), so a
    project-keyed path nobody audited fails closed.
    """
    return ep.project_id == project_id and (include_owner_base or not is_owner_base(ep))


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


class EndpointStatus(str, Enum):
    """Status of a registered endpoint."""

    PENDING = "pending"  # Request received, not yet submitted
    PROVISIONING = "provisioning"  # Job submitted, waiting for resources
    STARTING = "starting"  # Resources allocated, container starting
    READY = "ready"  # Endpoint is responding to /v1/models
    DEGRADED = "degraded"  # Endpoint has issues but may still work
    # ADR-106 D-5: finishing in-flight requests, takes no new ones; one-way
    # (only retire or failure moves it on).
    DRAINING = "draining"
    EXPIRED = "expired"  # Past expires_at, pending cleanup
    FAILED = "failed"  # Job failed, pending cleanup
    TERMINATED = "terminated"  # Explicitly stopped


# Metadata keys (UTC ISO; rows from before 2026-10-23 carry neither): when
# the row last turned STARTING, and when the provision first saw its job out
# of the scheduler's queue (before the location is published, remote Slurm's
# bring-up runs with the row still PROVISIONING).
STARTING_AT_KEY = "starting_at"
LEFT_QUEUE_AT_KEY = "left_queue_at"
# When the row turned FAILED / TERMINATED / EXPIRED (2026-11-03): the
# janitor's retention clock for ended rows starts here.
ENDED_AT_KEY = "ended_at"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _iso_z(value: datetime | None) -> str | None:
    """A naive UTC timestamp as the API writes it, or None."""
    return value.isoformat() + "Z" if value else None


def _naive_utc(raw: Any) -> datetime | None:
    """``raw`` (an ISO timestamp) as a naive UTC datetime, or None."""
    try:
        value = datetime.fromisoformat(str(raw))
    except (TypeError, ValueError):
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


#: Statuses of a row that only records an attempt that has ended.
ENDED_STATUSES = (
    EndpointStatus.FAILED,
    EndpointStatus.TERMINATED,
    EndpointStatus.EXPIRED,
)

#: ADR-109 D-2: statuses a co-served row takes over from its primary (the
#: job drains or ended, so every serving of it does).
_FOLLOWED_STATUSES = (EndpointStatus.DRAINING, *ENDED_STATUSES)

#: Statuses of a row whose engine has not answered yet: never routable.
_BEFORE_READY = (
    EndpointStatus.PENDING,
    EndpointStatus.PROVISIONING,
    EndpointStatus.STARTING,
)

#: The metadata stamp a status transition writes.
_TRANSITION_STAMPS = {
    EndpointStatus.STARTING: STARTING_AT_KEY,
    **{status: ENDED_AT_KEY for status in ENDED_STATUSES},
}


def _stamp_transition(endpoint: Any, old_status: Any, status: Any) -> None:
    """Stamp when a row turned STARTING or ended (only on a real transition).

    Re-review N4 (2026-10-23): the stuck reap ages a STARTING row from its
    stamp, not from created_at (which includes queue time). 2026-11-03: the
    ended-row retention ages a FAILED / TERMINATED / EXPIRED row from its.
    """
    key = _TRANSITION_STAMPS.get(status)
    if key and old_status != status:
        endpoint.metadata[key] = _utc_now_iso()


def ended_since(endpoint: Any) -> datetime:
    """When an ended row ended: its stamp, else its latest known time.

    Rows that ended before the stamp existed (2026-11-03) fall back to the
    newest of ``created_at``, ``ready_at`` and ``last_used_at``, an upper
    bound on when they could have failed.
    """
    stamped = _naive_utc((endpoint.metadata or {}).get(ENDED_AT_KEY))
    if stamped is not None:
        return stamped
    times = [
        value
        for value in (endpoint.created_at, endpoint.ready_at, endpoint.last_used_at)
        if isinstance(value, datetime)
    ]
    return max(times)


@dataclass
class RegisteredEndpoint:
    """A registered inference endpoint."""

    # Identity
    project_id: str
    model: str
    job_id: str

    # Location (discovery coordinates from backend)
    host: str
    port: int

    # Status
    status: EndpointStatus

    # Timestamps
    created_at: datetime = field(default_factory=datetime.utcnow)
    ready_at: datetime | None = None
    last_used_at: datetime | None = None
    expires_at: datetime | None = None

    # Backend info
    backend: str = "unknown"  # slurm, kubernetes, compose

    # ADR-058 D-1 (WP-22): the backend's own job identity, set exactly once
    # at claim time. Differs from ``job_id`` on the hybrid/queued-lifecycle
    # paths (instance surrogate vs backend-allocated slurm number) — a row
    # whose cancellation identity is not yet claimable keeps this None,
    # honestly.
    backend_job_id: str | None = None

    # Error tracking
    error_message: str | None = None
    consecutive_failures: int = 0

    # Variant — differentiates multiple endpoints for the same model.
    # Derived from the pool YAML ``name`` field (e.g. "128k", "tep-128k").
    # ``None`` means the default/sole deployment for this model.
    variant: str | None = None

    # Active request counter for least-connections routing.
    # Incremented before proxying a request, decremented after completion.
    active_requests: int = 0

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def starting_at(self) -> datetime | None:
        """When the row turned STARTING (naive UTC), if it recorded it."""
        raw = self.metadata.get(STARTING_AT_KEY)
        return _naive_utc(raw) if raw else None

    @property
    def left_queue_at(self) -> datetime | None:
        """When its job was first seen out of the queue (naive UTC), if known."""
        raw = self.metadata.get(LEFT_QUEUE_AT_KEY)
        return _naive_utc(raw) if raw else None

    @property
    def litellm_url(self) -> str:
        """Base URL for the LiteLLM proxy (no trailing /v1)."""
        return f"http://{self.host}:{self.port}"

    @property
    def models_url(self) -> str:
        """Models list URL for readiness checks."""
        return f"http://{self.host}:{self.port}/v1/models"

    @property
    def assistant_url(self) -> str:
        """Base URL for the Assistant Service inside mini-RiVault.

        The Assistant Service runs on a fixed port (default 8090) inside the
        mini-RiVault container.  The port can be overridden per-endpoint via
        ``metadata['assistant_port']``.

        This is a first-class property so that service discovery is explicit
        — callers do not need to infer the Assistant port from the LiteLLM
        port by string manipulation.
        """
        port = int(self.metadata.get("assistant_port", 8090))
        return f"http://{self.host}:{port}"

    @property
    def is_usable(self) -> bool:
        """Check if endpoint can serve requests."""
        return self.status in (EndpointStatus.READY, EndpointStatus.DEGRADED)

    @property
    def ttl_remaining_sec(self) -> float | None:
        """Seconds until expiration, or None if no expiry set."""
        if not self.expires_at:
            return None
        delta = self.expires_at - datetime.utcnow()
        return max(0, delta.total_seconds())

    def asset_scope(self) -> Any:
        """The endpoint's owner record as ONE canonical AssetScope (WP-06 r2 leg-d).

        Semantics delegate to ``umrs.shared.scope_grammar``: metadata
        ``owner_type``/``tier`` feeds the representation, the record's
        project/owner ids ride through. ``AssetScope`` comes from the
        ladder module — the grammar this registry used to invent locally.
        """
        from ..shared.scope_grammar import normalize_asset_scope

        owner_type = (
            self.metadata.get("owner_type")
            or self.metadata.get("tier")
            or _default_owner_type(self.project_id)
        )
        return normalize_asset_scope(
            str(owner_type),
            owner_id=str(self.metadata.get("owner_id") or ""),
            project_id=self.project_id or "",
        )

    def _add_access(self, d: dict[str, Any]) -> None:
        """ADR-078 access scopes beyond the owning project, when set."""
        access = self.metadata.get("access")
        if isinstance(access, list):
            d["access"] = [str(a) for a in access]
        # ADR-122 D-4: only the non-default base is named.
        if is_owner_base(self):
            d[ACCESS_BASE_KEY] = OWNER_BASE

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API response."""
        owner_type = self.metadata.get("owner_type") or self.metadata.get("tier")
        if owner_type is None:
            owner_type = _default_owner_type(self.project_id)

        tier = self.metadata.get("tier") or owner_type
        d = {
            "project_id": self.project_id,
            "model": self.model,
            "job_id": self.job_id,
            "host": self.host,
            "port": self.port,
            "status": self.status.value,
            "backend_job_id": self.backend_job_id,
            "created_at": self.created_at.isoformat() + "Z",
            "ready_at": _iso_z(self.ready_at),
            "last_used_at": _iso_z(self.last_used_at),
            "expires_at": _iso_z(self.expires_at),
            "backend": self.backend,
            "error_message": self.error_message,
            "litellm_url": self.litellm_url,
            "assistant_url": self.assistant_url,
            "owner_type": str(owner_type),
            "tier": str(tier),
            "active_requests": self.active_requests,
        }
        if self.variant is not None:
            d["variant"] = self.variant
        owner_id = self.metadata.get("owner_id")
        if owner_id is not None:
            d["owner_id"] = str(owner_id)
        self._add_access(d)
        # Include served_model_name if available in metadata
        served = self.metadata.get("served_model_name")
        if served:
            d["served_model_name"] = served
        # WP-06 r2 leg-d: ladder view of the endpoint's owner record
        # (single grammar — consume everywhere instead of inventing dialects).
        scope = self.asset_scope()
        d["asset_scope"] = {
            "kind": scope.kind,
            "owner_id": scope.owner_id,
            "project_id": scope.project_id,
        }
        self._add_serving_fields(d)
        # ADR-122 amendment: hard_deadline, serve_remaining_sec, serve_ceiling_at.
        d.update(window_fields(self))
        return d

    def _add_serving_fields(self, d: dict[str, Any]) -> None:
        """The serving metadata a response names when the row has it."""
        max_model_len = self.metadata.get("max_model_len")
        if isinstance(max_model_len, int) and max_model_len > 0:
            d["max_model_len"] = max_model_len
        for key in (
            "model_type",
            "serving_backend",
            "service_kind",
            "service_url",
            "invoke_base_path",
            "readiness_probe",
            "readiness_path",
            "launch_profiles",
            "container_image",
            "vision_adapter",
            "vision_task",
            "output_format",
        ):
            value = self.metadata.get(key)
            if value not in (None, "", []):
                d[key] = value
        if "service_url" not in d:
            d["service_url"] = self.litellm_url
        detail = self.metadata.get("detail")
        if detail:
            d["detail"] = detail
        job_status = self.metadata.get("job_status")
        if job_status:
            d["job_status"] = job_status


class EndpointRegistry:
    """
    Registry of active Mini-RiVault endpoints.

    Thread-safe. Supports warm endpoint reuse and TTL-based expiration.
    Uses pluggable storage backends (U-109) for persistence.

    Key design decisions:
    - Keyed by (project_id, job_id) for multi-tenant isolation
    - Multiple endpoints per model supported via the ``variant`` field
    - UMRS readiness polling is authoritative (not backend)
    - Warm reuse: existing ready endpoint reused until expires_at
    - Pluggable storage: in-memory (default) or persistent (Postgres/Redis)
    - Least-connections routing: ``select_endpoint()`` picks the endpoint
      with the fewest active_requests among candidates for a model/variant
    """

    def __init__(
        self,
        default_ttl_sec: int = 3600,  # 1 hour default TTL
        min_ttl_for_reuse_sec: int = 60,  # Min 1 minute remaining for reuse
        backend: RegistryBackend | None = None,
    ):
        # In-memory cache (always used for fast lookups)
        self._endpoints: dict[tuple[str, str], RegisteredEndpoint] = {}
        self._by_job_id: dict[str, RegisteredEndpoint] = {}
        self._lock = threading.RLock()
        self._default_ttl_sec = default_ttl_sec
        self._min_ttl_for_reuse_sec = min_ttl_for_reuse_sec

        # Persistent storage backend (U-109)
        self._backend = backend
        # A read-only backend (umrs-rag over the hub table the servers own,
        # U-1 follow-up 2026-10-03) is never written — mark_used & co stay
        # in memory — and list_all re-reads it, so the reader's view is the
        # owners' current rows rather than its boot snapshot.
        self._read_only = getattr(backend, "read_only", False) is True
        # ADR-123 slice 2: release/lease state of run-started rows, beside
        # (never inside) the row metadata; built on first use.
        self._run_release: Any = None
        if backend:
            self._load_from_backend()

    @property
    def run_release(self) -> Any:
        """The release/lease store of run-started rows (ADR-123 slice 2),
        on the same backend as the registry (Postgres or memory)."""
        if self._run_release is None:
            from .run_release_store import store_for_backend

            with self._lock:
                if self._run_release is None:
                    self._run_release = store_for_backend(self._backend)
        return self._run_release

    def _forget_run_release(self, job_id: str) -> None:
        """A removed row takes its release and lease rows with it."""
        if self._read_only:
            return
        try:
            self.run_release.forget(job_id)
        except Exception as e:  # noqa: BLE001 - the row is gone either way
            logger.error(f"Failed to forget run release of {job_id}: {e}")

    def _load_from_backend(self) -> None:
        """Load existing endpoints from persistent backend on startup."""
        if not self._backend:
            return

        try:
            endpoints = self._backend.list_all()
            with self._lock:
                for ep in endpoints:
                    key = (ep.project_id, ep.job_id)
                    self._endpoints[key] = ep
                    self._by_job_id[ep.job_id] = ep
            logger.info(f"Loaded {len(endpoints)} endpoints from backend")
        except Exception as e:
            logger.error(f"Failed to load from backend: {e}")

    def _reload_from_backend(self) -> None:
        """Read-only mode: replace the cache with the backend's current rows,
        so endpoints their owner removed disappear here too. A failed read
        keeps the last view (logged) — a reader never invents state."""
        try:
            endpoints = self._backend.list_all() if self._backend else []
        except Exception as e:  # noqa: BLE001 — keep serving the last view
            logger.warning(f"Read-only registry refresh failed, last view kept: {e}")
            return
        with self._lock:
            self._endpoints.clear()
            self._by_job_id.clear()
            for ep in endpoints:
                self._endpoints[(ep.project_id, ep.job_id)] = ep
                self._by_job_id[ep.job_id] = ep

    def _persist(self, endpoint: RegisteredEndpoint) -> None:
        """Persist endpoint to backend if configured (never a read-only one)."""
        if self._backend and not self._read_only:
            try:
                self._backend.save(endpoint)
            except Exception as e:
                logger.error(f"Failed to persist endpoint {endpoint.job_id}: {e}")

    def _delete_from_backend(self, job_id: str) -> None:
        """Delete endpoint from backend if configured (never a read-only one)."""
        if self._backend and not self._read_only:
            try:
                self._backend.delete(job_id)
            except Exception as e:
                logger.error(f"Failed to delete endpoint {job_id} from backend: {e}")

    def register(
        self,
        project_id: str,
        model: str,
        job_id: str,
        host: str,
        port: int,
        backend: str = "unknown",
        ttl_sec: int | None = None,
        metadata: dict[str, Any] | None = None,
        variant: str | None = None,
    ) -> RegisteredEndpoint:
        """
        Register a new endpoint (status=PROVISIONING).

        Args:
            project_id: Tenant/project identifier.
            model: Model name (e.g. "DeepSeek-V4-Pro").
            job_id: Unique job identifier from the backend.
            host: Compute node hostname.
            port: LiteLLM proxy port.
            backend: Execution backend ("slurm", "kubernetes", "compose").
            ttl_sec: Time-to-live in seconds. 0 = never expires, None = default.
            metadata: Optional metadata dict (tier, owner_id, served_model_name, etc.).
            variant: Deployment variant name (e.g. "128k", "tep-128k").
                     Differentiates multiple endpoints serving the same model
                     with different parameters (ctx length, node count, etc.).
                     ``None`` means the default/sole deployment.

        Returns:
            The registered endpoint.
        """
        metadata = dict(metadata or {})
        idle_ttl_sec = _positive_int(metadata.get("idle_ttl_sec"))
        if idle_ttl_sec is not None:
            metadata["idle_ttl_sec"] = idle_ttl_sec
        # ``ttl_sec == 0`` is an explicit request for a non-expiring endpoint
        # (e.g. system-tier pool models on unlimited-walltime partitions that
        # must never be auto-recycled). ``None`` falls back to the idle/default
        # TTL; positive values are finite TTLs. A non-expiring endpoint stores
        # ``expires_at = None``, which downstream TTL checks treat as "never
        # expired" (see ``ttl_remaining_sec`` / ``get`` / ``list_expired``).
        if ttl_sec is not None and ttl_sec <= 0:
            expires_at = None
        else:
            ttl = _positive_int(ttl_sec) or idle_ttl_sec or self._default_ttl_sec
            expires_at = datetime.utcnow() + timedelta(seconds=ttl)

        endpoint = RegisteredEndpoint(
            project_id=project_id,
            model=model,
            job_id=job_id,
            host=host,
            port=port,
            status=EndpointStatus.PROVISIONING,
            backend=backend,
            expires_at=expires_at,
            variant=variant,
            metadata=metadata,
        )

        key = (project_id, job_id)

        with self._lock:
            # Check by job_id — allow multiple deployments of same model
            old = self._endpoints.get(key)
            if old:
                logger.info(
                    f"Replacing endpoint for ({project_id}, {model}): "
                    f"{old.job_id} -> {job_id}"
                )
                self._by_job_id.pop(old.job_id, None)
                self._delete_from_backend(old.job_id)

            self._endpoints[key] = endpoint
            self._by_job_id[job_id] = endpoint
            # Persist inside the lock so in-memory and backend states stay
            # consistent when concurrent register() calls race for the same
            # (project_id, model).  NOTE: this still does not protect against
            # multi-process races; the caller serialises duplicates.
            self._persist(endpoint)

        logger.info(
            f"Registered endpoint: {project_id}/{model} -> {host}:{port} (job={job_id})"
        )
        return endpoint

    def set_backend_job_id(
        self, job_id: str, backend_job_id: str
    ) -> RegisteredEndpoint | None:
        """ADR-058 D-1: set the backend's own id on the row, exactly once.

        Returns the updated endpoint, or None when the row is absent.
        Refuses to overwrite a *different* already-set value — the row's
        cancellation identity is a truth, never a mutable guess: the caller
        must log-and-forget (a wiring smell) instead of last-writer-wins.
        """
        if not backend_job_id:
            raise ValueError("backend_job_id must be non-empty")
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if endpoint is None:
                return None
            if endpoint.backend_job_id and endpoint.backend_job_id != backend_job_id:
                logger.error(
                    "refusing to overwrite backend_job_id on %s: %r stays, %r dropped",
                    job_id,
                    endpoint.backend_job_id,
                    backend_job_id,
                )
                return endpoint
            if endpoint.backend_job_id == backend_job_id:
                return endpoint
            endpoint.backend_job_id = backend_job_id
            self._persist(endpoint)
            logger.info("backend_job_id set for %s -> %s", job_id, backend_job_id)
            return endpoint

    def update_status(
        self,
        job_id: str,
        status: EndpointStatus,
        error_message: str | None = None,
    ) -> RegisteredEndpoint | None:
        """
        Update endpoint status by job_id.

        Returns:
            Updated endpoint, or None if not found.
        """
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if not endpoint:
                return None

            old_status = endpoint.status
            endpoint.status = status
            endpoint.error_message = error_message

            if status == EndpointStatus.READY and not endpoint.ready_at:
                endpoint.ready_at = datetime.utcnow()
                endpoint.consecutive_failures = 0
                self._start_serve_clock(endpoint)
            elif status == EndpointStatus.FAILED:
                endpoint.consecutive_failures += 1
            _stamp_transition(endpoint, old_status, status)

            # Persist status change
            self._persist(endpoint)

            logger.info(
                f"Endpoint {job_id} status: {old_status.value} -> {status.value}"
            )
            self._follow_status(job_id, status, error_message)
            return endpoint

    def _start_serve_clock(self, endpoint: RegisteredEndpoint) -> None:
        """ADR-122 amendment: a hard-deadline row's window starts at its first
        READY (a READY after DEGRADED included, since ``ready_at`` is unset
        until then); its co-served rows follow the new deadline."""
        if not start_clock(endpoint, endpoint.ready_at):
            return
        for row in self.co_rows(endpoint.job_id):
            row.expires_at = endpoint.expires_at
            self._persist(row)

    def update_location(
        self,
        job_id: str,
        host: str | None = None,
        port: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RegisteredEndpoint | None:
        """Update backend-discovered endpoint coordinates by job_id."""
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if not endpoint:
                return None

            if host is not None:
                endpoint.host = host
            if port is not None:
                endpoint.port = port
            if metadata:
                endpoint.metadata.update(metadata)

            self._persist(endpoint)
            logger.info(
                "Endpoint %s location updated to %s:%s",
                job_id,
                endpoint.host,
                endpoint.port,
            )
            self._follow_location(job_id, endpoint.host)
            return endpoint

    def update_metadata(
        self,
        job_id: str,
        metadata: dict[str, Any],
    ) -> RegisteredEndpoint | None:
        """Merge progress metadata without changing endpoint coordinates."""
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if not endpoint:
                return None

            endpoint.metadata.update(metadata)
            self._persist(endpoint)
            return endpoint

    def _draining(self, job_id: str) -> RegisteredEndpoint | None:
        """The row when it is DRAINING (a probe must not bring it back)."""
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
        if endpoint is not None and endpoint.status == EndpointStatus.DRAINING:
            return endpoint
        return None

    def _awaiting_role_probe(self, job_id: str) -> RegisteredEndpoint | None:
        """The row when it still has to pass its role probe to become READY."""
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
        if (
            endpoint is not None
            and endpoint.status in _BEFORE_READY
            and endpoint.metadata.get("readiness_probe") in ROLE_PROBES
        ):
            return endpoint
        return None

    def mark_draining(self, job_id: str) -> RegisteredEndpoint | None:
        """Stop routing new requests to this endpoint (ADR-106 D-5).

        In-flight requests finish; ``in_flight`` reports them, and the
        relay retires the job once it is drained or the drain times out.
        """
        return self.update_status(job_id, EndpointStatus.DRAINING)

    def in_flight(self, job_id: str) -> int:
        """Requests this server is proxying to the endpoint right now."""
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            return endpoint.active_requests if endpoint else 0

    def mark_ready(self, job_id: str) -> RegisteredEndpoint | None:
        """Mark endpoint as ready (passed readiness check).

        A DRAINING row stays DRAINING: drain is one-way (ADR-106 D-5), so a
        late readiness probe never puts a retiring job back into selection.
        """
        return self._draining(job_id) or self.update_status(
            job_id, EndpointStatus.READY
        )

    def mark_degraded(self, job_id: str) -> RegisteredEndpoint | None:
        """Mark endpoint as degraded (reachable but unhealthy).

        Set when the readiness poller detects the endpoint responds to
        HTTP probes but fails model- or chat-level checks — e.g. expected
        model not in /v1/models, chat probe HTTP error but endpoint alive.
        Degraded endpoints are still ``is_usable`` (they may serve partial
        traffic), and the durable checker will re-poll on the next cycle
        to attempt a recovery transition to READY. A DRAINING row stays
        DRAINING (ADR-106 D-5). A row that was never READY and has a role
        probe (D-67) keeps its status: DEGRADED rows get traffic, and this
        server answered its role wrongly.
        """
        return (
            self._draining(job_id)
            or self._awaiting_role_probe(job_id)
            or self.update_status(job_id, EndpointStatus.DEGRADED)
        )

    def mark_failed(self, job_id: str, error: str) -> RegisteredEndpoint | None:
        """Mark endpoint as failed."""
        return self.update_status(job_id, EndpointStatus.FAILED, error)

    def mark_used(self, job_id: str) -> RegisteredEndpoint | None:
        """Update last_used_at timestamp."""
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if endpoint:
                now = datetime.utcnow()
                endpoint.last_used_at = now
                idle_ttl_sec = _positive_int(endpoint.metadata.get("idle_ttl_sec"))
                if idle_ttl_sec:
                    endpoint.expires_at = now + timedelta(seconds=idle_ttl_sec)
                self._persist(endpoint)
            return endpoint

    def extend_ttl(
        self, job_id: str, new_expires_at: datetime
    ) -> RegisteredEndpoint | None:
        """Extend endpoint TTL to a new expiration time.

        Only extends (never shortens). Returns the updated endpoint or None
        if not found. Used by the janitor to align endpoint TTL with the
        backend job's remaining lifetime.
        """
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if not endpoint:
                return None
            if endpoint.expires_at is None or new_expires_at > endpoint.expires_at:
                endpoint.expires_at = new_expires_at
                self._persist(endpoint)
                logger.debug(
                    "Extended TTL for %s to %s",
                    job_id,
                    new_expires_at.isoformat(),
                )
            for row in self.co_rows(job_id):
                self.extend_ttl(row.job_id, new_expires_at)
            return endpoint

    # ── ADR-109 D-2: co-served rows follow their primary's job ──────────

    def co_rows(self, job_id: str) -> list[RegisteredEndpoint]:
        """The co-served rows whose job is ``job_id`` (its primary's id)."""
        with self._lock:
            return [
                ep
                for ep in self._by_job_id.values()
                if (ep.metadata or {}).get(CO_SERVED_BY_KEY) == job_id
            ]

    def _follow_status(
        self, job_id: str, status: EndpointStatus, error_message: str | None
    ) -> None:
        """A job that drains or ends takes its co-served rows with it.

        Only the way down cascades: a co-served row's own readiness (READY,
        DEGRADED) is its role probe's, and its failure never touches the
        primary.
        """
        if status not in _FOLLOWED_STATUSES:
            return
        detail = f"its job {job_id} is {status.value}"
        if error_message:
            detail = f"{detail}: {error_message}"
        for row in self.co_rows(job_id):
            if row.status != status:
                self.update_status(row.job_id, status, detail)

    def _follow_location(self, job_id: str, host: str) -> None:
        """Co-served rows run on their primary's node, on their own port."""
        if not host or host == "pending":
            return
        for row in self.co_rows(job_id):
            self.update_location(
                row.job_id,
                host=host,
                metadata={"service_url": f"http://{host}:{row.port}"},
            )

    def _project_rows(
        self,
        project_id: str,
        *,
        include_owner_base: bool = False,
        where: RowFilter | None = None,
    ) -> list[RegisteredEndpoint]:
        """The project's rows for project-keyed selection (``_in_project``),
        narrowed by ``where`` when the caller gives one."""
        return [
            ep
            for ep in self._endpoints.values()
            if _in_project(ep, project_id, include_owner_base)
            and (where is None or where(ep))
        ]

    def _find_candidate(
        self,
        project_id: str,
        model: str,
        *,
        include_owner_base: bool = False,
        where: RowFilter | None = None,
    ) -> RegisteredEndpoint | None:
        """Find an endpoint by (project_id, model) or served_model_name fallback."""
        rows = self._project_rows(
            project_id, include_owner_base=include_owner_base, where=where
        )
        for candidate in rows:
            if candidate.model == model:
                return candidate
        # R-15: fall back to served_model_name index.
        for candidate in rows:
            served = candidate.metadata.get("served_model_name")
            if served and served == model:
                return candidate
        return None

    def _find_candidates(
        self,
        project_id: str,
        model: str,
        variant: str | None = None,
        status_filter: list[EndpointStatus] | None = None,
        *,
        include_owner_base: bool = False,
        where: RowFilter | None = None,
    ) -> list[RegisteredEndpoint]:
        """Find all endpoints matching (project_id, model[, variant]).

        Args:
            project_id: Tenant/project identifier.
            model: Model name to match.
            variant: If provided, only return endpoints with this variant.
                     If ``None``, return endpoints regardless of variant.
            status_filter: If provided, only return endpoints with one of
                           these statuses. Typical: ``[READY, DEGRADED]``.
            include_owner_base: Also return owner-base rows (ADR-122 D-5;
                           lifecycle code only, never routing).

        Returns:
            List of matching endpoints (may be empty).
        """
        results: list[RegisteredEndpoint] = []
        for candidate in self._project_rows(
            project_id, include_owner_base=include_owner_base, where=where
        ):
            if candidate.model != model:
                # R-15: also match by served_model_name in metadata
                served = candidate.metadata.get("served_model_name")
                if not served or served != model:
                    continue
            if variant is not None and candidate.variant != variant:
                continue
            if status_filter and candidate.status not in status_filter:
                continue
            results.append(candidate)
        return results

    @staticmethod
    def _warm_enough(ep: RegisteredEndpoint, prefer_warm: bool, min_ttl: float) -> bool:
        if prefer_warm and not ep.is_usable:
            return False
        ttl_remaining = ep.ttl_remaining_sec
        return ttl_remaining is None or ttl_remaining >= min_ttl

    def get(
        self,
        project_id: str,
        model: str,
        prefer_warm: bool = True,
        min_ttl_sec: int | None = None,
        variant: str | None = None,
        *,
        include_owner_base: bool = False,
        where: RowFilter | None = None,
    ) -> RegisteredEndpoint | None:
        """Get an endpoint for (project_id, model[, variant]).

        Supports multiple deployments of the same model within a project.
        When ``variant`` is specified, only considers endpoints with that
        variant. Otherwise returns the first ready, usable match regardless
        of variant (backwards compatible).

        Owner-base rows (ADR-122 D-5) are never returned unless
        ``include_owner_base`` is set — lifecycle code that then applies its
        own owner check; routing reaches them through ``select_shared_endpoint``.
        ``where`` narrows the rows considered (ADR-122 D-5: warm reuse asks
        for the rows that serve the catalog entry it resolved, since a model
        name is not unique across scopes and owners).
        """
        min_ttl = (
            min_ttl_sec if min_ttl_sec is not None else self._min_ttl_for_reuse_sec
        )
        with self._lock:
            if variant is not None:
                # Variant-aware: search candidates directly
                candidates = self._find_candidates(
                    project_id,
                    model,
                    variant=variant,
                    include_owner_base=include_owner_base,
                    where=where,
                )
                for ep in candidates:
                    if self._warm_enough(ep, prefer_warm, min_ttl):
                        return ep
                return None
            # Legacy path: first match (backwards compatible)
            endpoint = self._find_candidate(
                project_id, model, include_owner_base=include_owner_base, where=where
            )
            if endpoint and self._warm_enough(endpoint, prefer_warm, min_ttl):
                return endpoint
            return None

    def select_endpoint(
        self,
        project_id: str,
        model: str,
        variant: str | None = None,
        strategy: str = "least_connections",
        min_ttl_sec: int | None = None,
    ) -> RegisteredEndpoint | None:
        """Select the best endpoint for (project_id, model[, variant]).

        Unlike ``get()`` (which returns the first match), this method
        considers all usable candidates and applies a selection strategy.

        Args:
            project_id: Tenant/project identifier.
            model: Model name.
            variant: If provided, only consider endpoints with this variant.
            strategy: Selection strategy:
                - ``"least_connections"``: Pick the endpoint with the
                  fewest ``active_requests`` among usable candidates.
                - ``"first"``: First usable candidate (same as ``get()``).
            min_ttl_sec: Minimum remaining TTL for candidates.

        Returns:
            Selected endpoint, or ``None`` if no usable candidate exists.
        """
        min_ttl = (
            min_ttl_sec if min_ttl_sec is not None else self._min_ttl_for_reuse_sec
        )
        with self._lock:
            candidates = self._find_candidates(
                project_id,
                model,
                variant=variant,
                status_filter=[EndpointStatus.READY, EndpointStatus.DEGRADED],
            )
            # Filter by TTL
            usable: list[RegisteredEndpoint] = []
            for ep in candidates:
                ttl_remaining = ep.ttl_remaining_sec
                if ttl_remaining is not None and ttl_remaining < min_ttl:
                    continue
                usable.append(ep)
            if not usable:
                return None

            if strategy == "least_connections":
                return min(usable, key=lambda e: e.active_requests)
            # "first" or unknown strategy
            return usable[0]

    def select_shared_endpoint(
        self,
        caller: Any,
        model: str,
        variant: str | None = None,
        min_ttl_sec: int | None = None,
        *,
        where: RowFilter | None = None,
    ) -> RegisteredEndpoint | None:
        """Least-loaded endpoint shared with ``caller`` (ADR-078, ADR-122).

        The fallback after the caller's own project found nothing: matches
        the model by catalog or served name like ``_find_candidates``, keeps
        only rows whose access list admits the caller (``endpoint_access``):
        rows of another project, and owner-base rows of the caller's own.
        ``where`` narrows the rows considered, as in ``get``.
        """
        from .endpoint_access import is_shared_with

        min_ttl = (
            min_ttl_sec if min_ttl_sec is not None else self._min_ttl_for_reuse_sec
        )
        with self._lock:
            rows = list(self._endpoints.values())
        shared = [
            ep
            for ep in rows
            if _serves(ep, model, variant, min_ttl)
            and (where is None or where(ep))
            and is_shared_with(ep, caller)
        ]
        return min(shared, key=lambda e: e.active_requests) if shared else None

    def increment_requests(self, job_id: str) -> None:
        """Atomically increment active_requests for an endpoint.

        Called before proxying a request to track load for least-connections
        routing. No-op if job_id is not found.
        """
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if endpoint:
                endpoint.active_requests += 1

    def decrement_requests(self, job_id: str) -> None:
        """Atomically decrement active_requests for an endpoint.

        Called after a proxied request completes (success or failure).
        No-op if job_id is not found. Never decrements below zero.
        """
        with self._lock:
            endpoint = self._by_job_id.get(job_id)
            if endpoint and endpoint.active_requests > 0:
                endpoint.active_requests -= 1

    def get_by_job_id(self, job_id: str) -> RegisteredEndpoint | None:
        """Get endpoint by job_id."""
        with self._lock:
            return self._by_job_id.get(job_id)

    def remove(self, job_id: str) -> RegisteredEndpoint | None:
        """
        Remove an endpoint by job_id.

        Returns:
            Removed endpoint, or None if not found.
        """
        with self._lock:
            endpoint = self._by_job_id.pop(job_id, None)
            if endpoint:
                key = (endpoint.project_id, endpoint.job_id)
                # Only remove from main index if it's the current endpoint
                if self._endpoints.get(key) is endpoint:
                    del self._endpoints[key]
                # Delete from backend
                self._delete_from_backend(job_id)
                self._forget_run_release(job_id)
                logger.info(f"Removed endpoint: {job_id}")
            # ADR-109 D-2: the job's co-served rows go with it.
            for row in self.co_rows(job_id):
                self.remove(row.job_id)
            return endpoint

    def list_all(
        self,
        project_id: str | None = None,
        status_filter: list[EndpointStatus] | None = None,
        *,
        include_owner_base: bool = False,
    ) -> list[RegisteredEndpoint]:
        """
        List all registered endpoints.

        Args:
            project_id: Filter by project (None = all projects). A project
                filter leaves owner-base rows out (ADR-122 D-5).
            status_filter: Filter by status (None = all statuses).
            include_owner_base: With ``project_id``, also return the
                project's owner-base rows (lifecycle and operator code that
                applies its own owner check). Without a project every row
                is returned regardless.

        Returns:
            List of endpoints.
        """
        if self._read_only:
            self._reload_from_backend()
        with self._lock:
            endpoints = list(self._endpoints.values())

        if project_id:
            endpoints = [
                e for e in endpoints if _in_project(e, project_id, include_owner_base)
            ]

        if status_filter:
            endpoints = [e for e in endpoints if e.status in status_filter]

        return endpoints

    def list_expired(self) -> list[RegisteredEndpoint]:
        """List endpoints that have expired."""
        now = datetime.utcnow()
        with self._lock:
            return [
                e
                for e in self._endpoints.values()
                if e.expires_at and e.expires_at < now
            ]

    def list_idle(self, idle_threshold_sec: int = 1800) -> list[RegisteredEndpoint]:
        """List endpoints that have been idle for too long."""
        threshold = datetime.utcnow() - timedelta(seconds=idle_threshold_sec)
        with self._lock:
            return [
                e
                for e in self._endpoints.values()
                if e.is_usable and e.last_used_at and e.last_used_at < threshold
            ]

    def clear_all(self) -> int:
        """
        Remove all endpoints (used on UMRS restart if backend not persistent).

        Returns:
            Number of endpoints removed.
        """
        with self._lock:
            count = len(self._endpoints)
            self._endpoints.clear()
            self._by_job_id.clear()
            # Also clear backend if configured (a reader never clears it)
            if self._backend and not self._read_only:
                try:
                    self._backend.clear_all()
                except Exception as e:
                    logger.error(f"Failed to clear backend: {e}")
        logger.warning(f"Cleared all {count} endpoints from registry")
        return count

    def stats(self) -> dict[str, Any]:
        """Get registry statistics."""
        with self._lock:
            endpoints = list(self._endpoints.values())

        by_status = {}
        for e in endpoints:
            by_status[e.status.value] = by_status.get(e.status.value, 0) + 1

        by_backend = {}
        for e in endpoints:
            by_backend[e.backend] = by_backend.get(e.backend, 0) + 1

        return {
            "total": len(endpoints),
            "by_status": by_status,
            "by_backend": by_backend,
            "ready_count": sum(1 for e in endpoints if e.is_usable),
        }


# Global singleton instance
_registry: EndpointRegistry | None = None
_registry_lock = threading.Lock()


def get_registry() -> EndpointRegistry:
    """
    Get the global endpoint registry singleton.

    Uses pluggable backend based on UMRS_REGISTRY_BACKEND environment variable:
    - "memory" (default): In-memory only, no persistence
    - "postgres": PostgreSQL backend for HA deployment

    For Postgres, also set UMRS_REGISTRY_POSTGRES_DSN.
    """
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                backend = None
                try:
                    from .registry_backend import InMemoryBackend, get_backend

                    backend = get_backend()
                    if isinstance(backend, InMemoryBackend):
                        backend = None
                except Exception as e:
                    logger.error(f"Failed to initialize registry backend: {e}")
                    logger.warning("Falling back to in-memory registry")

                _registry = EndpointRegistry(backend=backend)
    return _registry
