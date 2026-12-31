"""
HTTP sidecar for the UMRS server.

Serves the endpoint registry REST API alongside the ZMQ server,
allowing the Gateway to discover active endpoints via HTTP.

Usage:
    from umrs.server.http_sidecar import start_http_sidecar

    thread = start_http_sidecar(port=8082)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import pathlib
import threading
import time
from typing import TYPE_CHECKING, Any

from fastapi import Request
from fastapi.staticfiles import StaticFiles

from ..api.web_dashboard import router as web_dashboard_router

if TYPE_CHECKING:
    from umrs.admin.account_cascade import AccountStandingSweep
    from umrs.hosts.janitor import HostMaintenance

logger = logging.getLogger(__name__)

_DEFAULT_PORT = 8082


def _is_tunnel_mode() -> bool:
    """Return True when UMRS_TUNNEL_MODE is enabled."""
    return os.environ.get("UMRS_TUNNEL_MODE", "false").lower() in ("true", "1", "yes")


def _resolve_bind_host(host: str | None) -> str:
    """Resolve the HTTP sidecar bind address.

    In tunnel mode (UMRS_TUNNEL_MODE=true) the sidecar MUST bind to
    127.0.0.1 only — matching the ZMQ invariant in Platform Contract §8.1/§8.4.
    An explicit ``UMRS_HTTP_HOST`` env var can override the default but is
    still clamped to loopback in tunnel mode.
    """
    env_host = os.environ.get("UMRS_HTTP_HOST")
    if _is_tunnel_mode():
        if env_host and env_host.strip() not in ("127.0.0.1", "localhost", "::1"):
            logger.warning(
                "UMRS_TUNNEL_MODE=true — ignoring UMRS_HTTP_HOST=%s, binding 127.0.0.1",
                env_host,
            )
        return "127.0.0.1"
    if env_host:
        return env_host.strip()
    if host is not None:
        return host
    return "127.0.0.1"


def _build_db_pool(app):
    """Resolve the process-shared Postgres pool and attach it to app.state."""
    try:
        from umrs.server.durable_job_runtime import get_runtime_job_store
        from umrs.server.job_tracking_handler import (
            build_durable_job_db_pool_from_env,
        )

        runtime_store = get_runtime_job_store()
        db_pool = (
            runtime_store.db_pool
            if runtime_store is not None
            else build_durable_job_db_pool_from_env()
        )
        app.state.umrs_db_pool = db_pool
        return db_pool
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning("Shared DB pool unavailable in HTTP sidecar")
        return None


def _start_durable_runtime() -> Any:
    """Start the process-owned durable jobs runtime (best-effort).

    ``start_durable_job_runtime_from_env()`` is a no-op when no orchestrator
    backend (Slurm/K8s/Docker) is detected. Without this call the durable-job
    dispatch scheduler never starts on this deployment and durable jobs
    (workflow_run, knowledge_*, data_ingestion) queue forever.

    Returns the runtime this call started, which the lifespan stops on exit;
    None when it reused the process's runtime (``server_umrs.py`` owns and
    stops that one) or none started. Nothing stopped it before 2026-11-24:
    every app lifespan (each ``TestClient(app)`` in the suite) left a live
    runtime registered, and a later loop start in the same worker was
    job-hosted on it (UMRS-org main run 45280814153).
    """
    try:
        from umrs.server.durable_job_runtime import (
            get_runtime,
            start_durable_job_runtime_from_env,
        )

        running = get_runtime()
        started = start_durable_job_runtime_from_env()
    except Exception:
        logger.warning("Durable job runtime start skipped", exc_info=True)
        return None
    return None if started is running else started


def _stop_durable_runtime(runtime: Any) -> None:
    """Shut down the runtime this lifespan started (None: nothing to stop)."""
    if runtime is None:
        return
    try:
        runtime.shutdown()
    except Exception:  # shutdown is best-effort; never mask the exit
        logger.warning("Durable job runtime shutdown failed", exc_info=True)


def _init_catalog_meta_store(db_pool):
    """Initialize the catalog metadata store."""
    from umrs.api.catalog_store import init_catalog_meta_store

    if init_catalog_meta_store(db_pool) is None:
        logger.warning(
            "Catalog store unavailable in HTTP sidecar — /umrs/catalog/* will return 503"
        )


def _init_job_store(db_pool):
    """Bind the API to the runtime store, or initialize a sidecar-only store."""
    try:
        from umrs.api.jobs import set_job_store
        from umrs.jobs.store import JobStore
        from umrs.server.durable_job_runtime import get_runtime_job_store

        runtime_store = get_runtime_job_store()
        set_job_store(runtime_store if runtime_store is not None else JobStore(db_pool))
        logger.info("Job store initialized for HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning(
            "Job store unavailable in HTTP sidecar — /umrs/jobs/* will return 503"
        )
    # ADR-105 D-5: REST cancels reach the job-event emitter too (process-wide,
    # idempotent and best-effort; the scheduler's boot installs it as well).
    from umrs.jobs.job_events import install_job_event_listener

    install_job_event_listener()


def _init_model_store(app, db_pool):
    """Initialize the model registry store."""
    try:
        from umrs.api.models import set_model_store
        from umrs.model_registry import (
            ensure_schema as ensure_model_registry_schema,
        )
        from umrs.model_registry.store import PathValidator, PooledModelStore

        _ensure_schema_on_borrowed_conn(db_pool, ensure_model_registry_schema)
        # WP-06 r2 P10-C3 (console badges): wire the grant-reader seam so the
        # ACL's read_reason surface isn't scope-only — without it every listing
        # stays a scope query (badge chips never carry 'grant' on live rows).
        from umrs.grants import GrantStore
        from umrs.model_registry.store import ACLEnforcer

        def _read_grants_for_acl(asset_kind: str, asset_id: str):
            """Borrow-and-return per call (fail-open grants absent = no grants)."""
            if db_pool is None:
                return []
            conn = db_pool.getconn()
            try:
                return GrantStore(conn).list_for_asset(asset_kind, asset_id)
            finally:
                db_pool.putconn(conn)

        acl = ACLEnforcer(grant_reader=_read_grants_for_acl)
        # Borrow per call, never a boot lease (see _init_mcp_store): the leased
        # connection sat idle in a read transaction until the R-14 reaper
        # killed it, and the next /umrs/models or endpoint-provision lookup
        # 500'd (rccs/bdrt 2026-10-07, found by Ops Watch).
        set_model_store(
            PooledModelStore(db_pool, path_validator=PathValidator(), acl_enforcer=acl)
        )
        logger.info("Model store initialized for HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning(
            "Model store unavailable in HTTP sidecar — /umrs/models/* will return 503"
        )


def _reseal_mcp_credentials(mcp_store) -> None:
    """Seal MCP credentials an older version stored in plaintext.

    Here and not in a migration, because SQL has no key. A failure never stops
    the boot: the registry still serves, and without a key a call that needs a
    credential is refused by name.
    """
    from umrs.mcp.credential_seal import KEY_HELP, MCPCredentialError

    try:
        sealed = mcp_store.reseal_plaintext_credentials()
    except MCPCredentialError as exc:
        logger.error(
            "MCP credentials are stored in PLAINTEXT and not usable (%s): %s, "
            "then restart",
            exc.reason,
            KEY_HELP,
        )
    except Exception as exc:  # noqa: BLE001 — boot must survive per-component failures
        logger.warning("MCP credentials not checked at boot: %s", type(exc).__name__)
    else:
        if sealed:
            logger.info("Sealed the stored credentials of %d MCP server(s)", sealed)


def _init_mcp_store(app, db_pool):
    """Initialize the MCP server store."""
    try:
        from umrs.api.mcp import set_mcp_store
        from umrs.mcp import ensure_schema as ensure_mcp_schema
        from umrs.mcp.store import MCPServerStore

        schema_conn = db_pool.getconn()
        try:
            ensure_mcp_schema(schema_conn)
            schema_conn.commit()
        finally:
            db_pool.putconn(schema_conn)
        # Borrow per call, never a boot lease: the leased connection sat idle
        # in a read transaction until the R-14 reaper killed it and every
        # /umrs/mcp/* call 500'd (live bdrt 2026-09-27).
        mcp_store = MCPServerStore(pool=db_pool)
        _reseal_mcp_credentials(mcp_store)
        set_mcp_store(mcp_store)
        # ADR-053: the jobs-lane D-22 registry rides the same store instance
        # (installed on the jobs adapters module, never an api import).
        from umrs.jobs.adapters import set_mcp_registry

        set_mcp_registry(mcp_store)
        logger.info("MCP server store initialized for HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning(
            "MCP store unavailable in HTTP sidecar — /umrs/mcp/* will return 503"
        )


def _ensure_schema_on_borrowed_conn(db_pool, ensure_schema) -> None:
    """Run a store's boot DDL on a borrowed connection and hand it back."""
    schema_conn = db_pool.getconn()
    try:
        ensure_schema(schema_conn)
        schema_conn.commit()
    finally:
        db_pool.putconn(schema_conn)


def _init_audit_store(app, db_pool):
    """Initialize the audit store."""
    try:
        from umrs.api.audit_events import set_audit_store
        from umrs.api.audit_store import AuditStore, ensure_audit_schema

        _ensure_schema_on_borrowed_conn(db_pool, ensure_audit_schema)
        # Borrow per call, never a boot lease (see _init_mcp_store).
        set_audit_store(AuditStore(pool=db_pool))
        logger.info("Audit store initialized for HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning("Audit store unavailable — using in-memory buffer only")


def _init_governance_store(app, db_pool):
    """Initialize the governance store."""
    try:
        from umrs.api.governance import (
            GovernanceStore,
            ensure_governance_schema,
            set_governance_store,
        )

        gov_conn = db_pool.getconn()
        ensure_governance_schema(gov_conn)
        gov_conn.commit()
        app.state.umrs_governance_store_conn = gov_conn
        gov_store = GovernanceStore(gov_conn, pool=db_pool)
        app.state.umrs_governance_store = gov_store
        set_governance_store(gov_store)
        logger.info("Governance store initialized for HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning("Governance store unavailable — quota enforcement disabled")


def _init_research_sessions_store(app, db_pool):
    """Initialize the research-session store (ADR-025)."""
    try:
        from umrs.api.research_sessions import set_session_store
        from umrs.research_sessions import ensure_schema
        from umrs.research_sessions.store import SessionStore

        _ensure_schema_on_borrowed_conn(db_pool, ensure_schema)
        # Borrow per call, never a boot lease (see _init_mcp_store): on the
        # leased connection no write ever committed on Postgres, and R-14's
        # reaper rolled them back (2026-09-27).
        set_session_store(SessionStore(db_pool))
        logger.info("Research session store initialized for HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning(
            "Research session store unavailable in HTTP sidecar — "
            "/umrs/research/sessions/* will return 503"
        )


def _init_deep_stores(app, db_pool):
    """Pool-backed durable stores that live behind one umbrella call.

    Kept in a helper to hold ``_create_app`` under the McCabe gate (9).
    Order matters for boot logs only; each init is independently fallible.
    The pending-migration check runs first, before any store's boot DDL, and
    is the one step allowed to abort (``UMRS_REQUIRE_MIGRATED=1``).
    """
    from umrs.server.migration_guard import check_pending_migrations

    check_pending_migrations(db_pool)
    _init_job_store(db_pool)
    _init_catalog_meta_store(db_pool)
    _init_model_store(app, db_pool)
    _init_mcp_store(app, db_pool)
    _init_audit_store(app, db_pool)
    _init_governance_store(app, db_pool)
    _init_research_sessions_store(app, db_pool)
    _init_companion_trust_store(app, db_pool)
    _init_usage_pool(db_pool)
    _init_extension_startups(db_pool)
    _init_skill_store(db_pool)


def _init_skill_store(db_pool) -> None:
    """Skill registry on the ``skills`` table (H-10.1, 2026-10-18).

    The REST layer served an in-memory registry: registrations died with the
    process and the D-27 proposals the knowledge jobs write into ``skills``
    never reached ``/umrs/skills/pending``. Borrows per call (see
    ``_init_mcp_store``); the table comes from migrations 0052/0112.
    """
    try:
        from umrs.api.skills import set_skill_store

        set_skill_store(db_pool)
        logger.info("Skill registry backed by Postgres in HTTP sidecar")
    except Exception:  # noqa: BLE001 — boot must survive per-component failures
        logger.warning("Skill store unavailable — in-memory skill registry")


def _init_extension_startups(db_pool) -> dict[str, str] | None:
    """Run extension callbacks once per pool and return isolated failures."""
    try:
        from umrs.extensions import get_extension_context
        from umrs.extensions.seams import run_extension_startups

        return run_extension_startups(get_extension_context(), db_pool)
    except Exception:
        logger.warning("extension startups unavailable in HTTP sidecar", exc_info=True)
        return None


def _init_companion_trust_store(app, db_pool):
    """Companion trust schema (core tables) and the durable approval inbox.

    U3 S4b: the trust allowlist store itself is the r4 extension's; its
    startup (``umrs_r4.init_trust_store``) runs later, in
    ``_init_extension_startups``, once this schema exists.
    """
    try:
        from umrs.companion_trust import ensure_schema

        _ensure_schema_on_borrowed_conn(db_pool, ensure_schema)
        _init_approval_inbox(db_pool)
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning(
            "Companion trust schema unavailable in HTTP sidecar — "
            "approval inbox stays process-local"
        )


def _init_approval_inbox(db_pool) -> None:
    """Durable approval inbox (ADR-036 (a), WP-05) on the shared pool.

    Failure leaves the process-local inbox in place — visible as
    ``durability: process`` on the approvals route, never silent.
    """
    try:
        from umrs.companion_trust.approval_inbox import ApprovalInboxStore
        from umrs.knowledge import tool_approvals

        tool_approvals.configure(ApprovalInboxStore(db_pool))
        logger.info("Companion approval inbox initialized (postgres)")
    except Exception:
        logger.warning(
            "Approval inbox unavailable — staying process-local", exc_info=True
        )


def _init_usage_pool(db_pool):
    """Wire the LLM usage recording pool."""
    try:
        from umrs.api.llm import set_usage_db_pool

        set_usage_db_pool(db_pool)
        logger.info("LLM usage recording pool initialized")
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.warning("LLM usage recording unavailable — usage will not be tracked")


def _hpc_access_caps(scheduler: object) -> dict[str, object]:
    """The declared HPC access mode for clients (ADR-112 A.3.7): mode names
    and whether the service login is a person's; empty when undeclared.
    Never the login, the consent reference or the project list."""
    hpc = getattr(scheduler, "hpc_access", None)
    if hpc is None:
        return {}
    service = getattr(hpc, "service_account", None)
    return {
        "default_mode": str(getattr(hpc, "default_mode", "") or ""),
        "modes_allowed": list(getattr(hpc, "modes_allowed", None) or []),
        "personal": bool(getattr(service, "personal", False)),
    }


def _site_capabilities() -> dict[str, object]:
    """Collect non-secret site capabilities for client discovery.

    ADR-112: ``slurm_delegation``, ``service_pubkey_path`` and
    ``slurm_proxy_path`` are no longer advertised (no client enrols a shared
    key any more); ``hpc_access`` says the declared mode instead.
    """
    caps: dict[str, object] = {}
    try:
        from umrs.orchestrator.site_config import load_site_config

        site = load_site_config()
        caps["scheduler_kind"] = site.scheduler.kind
        caps["site_name"] = site.name
        caps["hpc_access"] = _hpc_access_caps(site.scheduler)
    except Exception:  # noqa: BLE001, S110 — boot/teardown must survive per-component failures
        pass
    zmq_port = os.environ.get("UMRS_CONTROL_PORT")
    if zmq_port:
        with contextlib.suppress(ValueError):
            caps["zmq_control_port"] = int(zmq_port)
    return caps


def _check_database(app):
    """Return the database component status for /health."""
    db_pool = getattr(app.state, "umrs_db_pool", None)
    if db_pool is None:
        return {"status": "not_configured"}
    try:
        conn = db_pool.getconn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.close()
        finally:
            db_pool.putconn(conn)
        return {"status": "ok"}
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "unavailable"}


def _check_registry_health():
    """Return endpoint registry status for /health."""
    try:
        from umrs.orchestrator.endpoint_registry import get_registry

        reg = get_registry()
        all_eps = reg.list_all()
        by_status: dict[str, int] = {}
        for ep in all_eps:
            by_status[ep.status.value] = by_status.get(ep.status.value, 0) + 1
        return {"status": "ok", "total": len(all_eps), **by_status}
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "unavailable"}


def _check_models(app):
    """Return the model store component status."""
    try:
        from umrs.api.models import get_optional_model_store

        store = get_optional_model_store()
        if store is not None:
            return {"status": "ok"}
        return {"status": "not_configured"}
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "unavailable"}


def _check_durable_jobs_health():
    """Return durable jobs component status for /health."""
    try:
        from umrs.jobs.service import get_job_service

        svc = get_job_service()
        if svc is not None and svc._started:
            # Task 2-delta: include liveness heartbeat
            from umrs.server.durable_job_runtime import get_runtime

            rt = get_runtime()
            if rt is not None:
                status = rt.thread_status()
                return {"status": "ok", "liveness": status}
            return {"status": "ok"}
        return {"status": "not_started"}
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "unavailable"}


async def _health(request: Request):
    """Liveness + component summary probe."""
    import time

    app = request.app
    start_time = getattr(app.state, "start_time", None) or 0
    uptime = time.time() - float(start_time) if start_time else 0
    components = {
        "database": _check_database(app),
        "registry": _check_registry_health(),
        "models": _check_models(app),
        "durable_jobs": _check_durable_jobs_health(),
    }
    return {
        "status": "ok",
        "uptime_seconds": round(uptime, 1),
        "site_capabilities": _site_capabilities(),
        "components": components,
    }


async def _metrics():
    """Prometheus metrics endpoint."""
    from fastapi.responses import Response
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


def _check_postgres(app):
    """Return Postgres status and whether it is a critical failure."""
    db_pool = getattr(app.state, "umrs_db_pool", None)
    if db_pool is None:
        return {"status": "not_configured"}, True
    try:
        conn = db_pool.getconn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.close()
        finally:
            db_pool.putconn(conn)
        return {"status": "ok"}, False
    except Exception as exc:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "unavailable", "error": str(exc)[:120]}, True


def _check_job_store(app):
    """Return job store status and whether it is a critical failure."""
    from umrs.api.jobs import get_optional_job_store

    job_store = get_optional_job_store()
    if job_store is None:
        return {"status": "unavailable"}, True
    try:
        pending = (
            job_store.count_by_status("queued")
            if hasattr(job_store, "count_by_status")
            else None
        )
        return {
            "status": "ok",
            "pending_jobs": str(pending) if pending is not None else "unknown",
        }, False
    except Exception as exc:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "error", "error": str(exc)[:120]}, True


def _check_durable_jobs_readiness():
    """Return durable jobs status and whether it is a critical failure."""
    try:
        from umrs.jobs.service import get_job_service

        svc = get_job_service()
        if svc is not None and svc._started:
            # Task 2-delta: include liveness heartbeat
            from umrs.server.durable_job_runtime import get_runtime

            rt = get_runtime()
            if rt is not None:
                status = rt.thread_status()
                if status["error"] is not None:
                    return {"status": "error", "liveness": status}, True
                return {"status": "ok", "liveness": status}, False
            return {"status": "ok"}, False
        return {"status": "not_started"}, True
    except Exception as exc:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "error", "error": str(exc)[:120]}, True


def _check_registry_readiness():
    """Return endpoint registry status for /readiness."""
    try:
        from umrs.orchestrator.endpoint_registry import get_registry

        reg = get_registry()
        all_eps = reg.list_all()
        ready_count = sum(1 for ep in all_eps if ep.status.value == "ready")
        return {
            "status": "ok",
            "total_endpoints": str(len(all_eps)),
            "ready_endpoints": str(ready_count),
        }
    except Exception as exc:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "error", "error": str(exc)[:120]}


def _check_backend():
    """Return backend/site-config status for /readiness."""
    try:
        from umrs.orchestrator.site_config import load_site_config

        site = load_site_config()
        return {"status": "ok", "type": site.scheduler.kind}
    except Exception as exc:  # noqa: BLE001 — boot/teardown must survive per-component failures
        return {"status": "unknown", "error": str(exc)[:120]}


def _degraded_reasons(components: dict[str, dict[str, str]]) -> list[str]:
    """The named reasons of non-critical degraded components (D66-KEY:
    ``plan_key_ephemeral``); readiness stays ``ready`` with them."""
    return [
        str(component["reason"])
        for component in components.values()
        if component.get("status") == "degraded" and component.get("reason")
    ]


async def _readiness(request: Request):
    """Readiness probe — checks subsystem availability."""
    app = request.app
    components: dict[str, dict[str, str]] = {}
    critical_failures: list[str] = []

    postgres, failed = _check_postgres(app)
    components["postgres"] = postgres
    if failed:
        critical_failures.append("postgres")

    job_store, failed = _check_job_store(app)
    components["job_store"] = job_store
    if failed:
        critical_failures.append("job_store")

    components["model_store"] = _check_models(app)

    durable_jobs, failed = _check_durable_jobs_readiness()
    components["durable_jobs"] = durable_jobs
    if failed:
        critical_failures.append("durable_jobs")

    components["registry"] = _check_registry_readiness()
    components["backend"] = _check_backend()
    # D66-KEY: a per-process plan key is degraded, not critical (one worker
    # still signs and verifies its own plans); ``degraded`` names it.
    from umrs.workflow_plans import plan_key_readiness

    components["plan_key"] = plan_key_readiness()

    status = "degraded" if critical_failures else "ready"
    result = {
        "ready": status == "ready",
        "status": status,
        "components": components,
        "degraded": _degraded_reasons(components),
    }
    if critical_failures:
        result["unavailable_required"] = critical_failures
        from fastapi.responses import JSONResponse

        return JSONResponse(content=result, status_code=503)
    return result


async def _wire_a2l_recorder(application) -> None:
    """ADR-034 Phase 2: wire the process-global a2l conservation recorder.

    Pool creation is eager here so the same pool is reused by the lazy
    knowledge pool dependency (same app.state key).
    """
    from umrs.api._asyncpg_pool import _init_json_codecs, _resolve_knowledge_dsn

    try:
        from umrs.a2l.recorder import StoreA2lRecorder, configure_recorder
        from umrs.a2l.store import init_store as init_a2l_store

        dsn, is_local = _resolve_knowledge_dsn()
        if dsn:
            import asyncpg

            from umrs.shared.pg_settings import asyncpg_pool_kwargs

            kwargs: dict = asyncpg_pool_kwargs(
                "a2l-recorder", dsn=dsn, init=_init_json_codecs
            )
            if is_local:
                kwargs["ssl"] = "disable"  # jobs pool parity
            pool = await asyncpg.create_pool(**kwargs)
            application.state.umrs_knowledge_asyncpg_pool = pool
            # The durable runtime's checkers run on their own loop thread;
            # asyncpg is loop-affine, so the recorder bounces store calls
            # home (2026-10-20, ops-watch cross-loop errors).
            configure_recorder(
                StoreA2lRecorder(
                    init_a2l_store(pool), owner_loop=asyncio.get_running_loop()
                )
            )
            logger.info("a2l conservation recorder wired (ADR-034)")
        else:
            logger.info("a2l conservation recorder: no DSN — Null recorder")
    except Exception:
        logger.warning(
            "a2l recorder init failed — conservation disabled", exc_info=True
        )


async def _close_a2l_recorder(application) -> None:
    """Lifespan shutdown: close the pool :func:`_wire_a2l_recorder` opened.

    Nothing closed it, so every app lifespan (each ``TestClient(app)`` in the
    suite) left its connections open for the life of the process (CI
    2026-11-23, ``too many clients``). The recorder goes back to Null: its
    store would call a closed pool on a finished loop.
    """
    from umrs.a2l.recorder import NullA2lRecorder, configure_recorder

    pool = getattr(application.state, "umrs_knowledge_asyncpg_pool", None)
    if pool is None:
        return
    configure_recorder(NullA2lRecorder())
    application.state.umrs_knowledge_asyncpg_pool = None
    try:
        await asyncio.wait_for(pool.close(), timeout=10)
    except Exception:  # shutdown is best-effort; never mask the exit
        logger.warning("a2l pool did not close cleanly; terminating", exc_info=True)
        pool.terminate()


def _upgrade_loop_store() -> None:
    """Durable loops: upgrade to psycopg2 persistence.
    Independent of the a2l pool (psycopg2 for thread safety).
    """
    from umrs.api._asyncpg_pool import _resolve_knowledge_dsn

    try:
        dsn_sync, _ = _resolve_knowledge_dsn()
        if dsn_sync:
            from umrs.api.loop import configure_loop_store_sync

            configure_loop_store_sync(dsn_sync)
            import psycopg2 as _psycopg2

            from umrs.shared.pg_settings import pg_connect_kwargs

            # D-06 accounts: sync JSON users -> Postgres; the PG lane goes
            # read-first (the JSON files stay the bootstrap/recovery lane).
            try:
                from umrs.admin.user_store import configure_user_store_pg, site_venue

                # 0113: rows scoped to this site (umrs-front's servers share umrs_db).
                configure_user_store_pg(
                    _SingleConnPool(
                        lambda: _psycopg2.connect(
                            dsn_sync, **pg_connect_kwargs("user-store")
                        )
                    ),
                    venue=site_venue(),
                )
            except Exception:  # noqa: BLE001 — accounts lane fails open to JSON by contract
                logger.warning(
                    "user store PG lane not wired (JSON stays authoritative)"
                )

            # D-36 leg B: the notification emitter rides the same DSN seam
            # (budget-stop notifications surface through the durable store).
            from umrs.platform_notifications import set_emitter

            set_emitter(
                _SingleConnPool(
                    lambda: _psycopg2.connect(
                        dsn_sync, **pg_connect_kwargs("notifications")
                    )
                )
            )
    except Exception:
        logger.warning("loop store upgrade failed", exc_info=True)


def _security_watch_notice_title(kind: str, row: dict[str, Any]) -> str:
    if kind == "security.incident":
        return f"Security Watch {row.get('rule_id', '')}: {row.get('incident_id', '')}"
    if kind == "security.action":
        return f"Security Watch shadow {row.get('action', '')}: {row.get('incident_id', '')}"
    return "Security Watch degraded"


def _security_watch_boot_degraded(reason: str) -> None:
    """One ids/code-only boot notice; malformed config never stops the API."""
    from umrs.audit.security_events import emit_security
    from umrs.platform_notifications import notify

    emit_security(
        "security.watch_degraded",
        actor="security-watch",
        outcome="error",
        reason=reason,
    )
    notify(
        kind="security.watch_degraded",
        title="Security Watch degraded",
        detail={"reason": reason},
    )


def _security_watch_source_factories() -> dict[str, Any]:
    """Dedicated reader DSNs only: never fall back to the UMRS owner pool."""
    sources = {}
    for source, variable, label in (
        ("audit_events", "UMRS_SECURITY_WATCH_READER_DSN", "security-watch-reader"),
        (
            "gateway_audit_log",
            "UMRS_SECURITY_WATCH_EDGE_READER_DSN",
            "security-watch-edge-reader",
        ),
    ):
        dsn = os.environ.get(variable, "").strip()
        if not dsn:
            continue

        def connect(dsn: str = dsn, label: str = label):
            import psycopg2

            from umrs.shared.pg_settings import pg_connect_kwargs

            return psycopg2.connect(dsn, **pg_connect_kwargs(label))

        sources[source] = connect
    return sources


def _start_security_watch(application) -> Any:
    """Start ADR-088 W1 in the background; never a request-path dependency."""
    try:
        from umrs.orchestrator.site_config import load_site_config
        from umrs.security_watch.runner import (
            SecurityWatchRunner,
            WatchSettings,
            parse_shadow_actions,
            watch_settings,
        )
        from umrs.security_watch.sinks import build_external_sinks

        site = load_site_config()
        block = site.extra.get("security_watch") or {}
        loaded = watch_settings(site.extra, os.environ)
        if not loaded.enabled:
            logger.info("Security Watch disabled (UMRS_SECURITY_WATCH/site config)")
            return None
        settings = WatchSettings(
            venue=site.name,
            enabled=True,
            poll_seconds=loaded.poll_seconds,
        )
        from umrs.audit.security_events import emit_security
        from umrs.platform_notifications import notify

        def admin_notice(kind: str, row: dict[str, Any]) -> None:
            notify(
                kind=kind,
                title=_security_watch_notice_title(kind, dict(row)),
                detail=dict(row),
            )

        pool = getattr(application.state, "umrs_db_pool", None)
        if pool is None:
            _security_watch_boot_degraded("store_unavailable")
            return None
        from umrs.security_watch.incidents import IncidentStore
        from umrs.security_watch.rules import load_rule_pack, site_rules_path
        from umrs.server.security_watch_composition import build_enricher

        store = IncidentStore(pool=pool)
        pack = load_rule_pack(site_rules_path())

        def audit(event: str, row: dict[str, Any]) -> None:
            emit_security(event, actor="security-watch", scope="system", **dict(row))

        runner = SecurityWatchRunner(
            pack=pack,
            store=store,
            settings=settings,
            source_factories=_security_watch_source_factories(),
            sinks=build_external_sinks(block.get("sinks")),
            shadow_actions=parse_shadow_actions(block.get("shadow_actions")),
            admin_notice=admin_notice,
            audit=audit,
            enricher=build_enricher(store=store, pool=pool, block=block, audit=audit),
        )
        runner.start()
        application.state.security_watch_runner = runner
        return runner
    except Exception:  # noqa: BLE001 — D-2: watch boot never blocks admission
        logger.warning("Security Watch not started (config_invalid)")
        _security_watch_boot_degraded("config_invalid")
        return None


def _start_account_sweep() -> AccountStandingSweep | None:
    """RS-0 S-2: the account standing sweep. Disabled accounts and, under
    ``UMRS_PROJECT_MEMBERSHIP=enforce``, ex-members lose their leases, open
    jobs and CURVE sessions within ``UMRS_ACCOUNT_SWEEP_SEC`` (30 s, at most
    60); their remote sessions end on the next status check through the
    revoked lease. Needs the site database; ``UMRS_ACCOUNT_SWEEP_ENABLED=false``
    turns it off."""
    flag = os.environ.get("UMRS_ACCOUNT_SWEEP_ENABLED", "true").strip().lower()
    if flag in ("false", "0", "no"):
        logger.warning("account standing sweep disabled (UMRS_ACCOUNT_SWEEP_ENABLED)")
        return None
    from umrs.api._asyncpg_pool import _resolve_knowledge_dsn

    dsn, _ = _resolve_knowledge_dsn()
    if not dsn:
        logger.info("account standing sweep: no DSN, not started")
        return None
    try:
        import psycopg2 as _psycopg2

        from umrs.admin.account_cascade import AccountStandingSweep
        from umrs.jobs.store import JobStore
        from umrs.shared.pg_settings import pg_connect_kwargs

        pool = _SingleConnPool(
            lambda: _psycopg2.connect(dsn, **pg_connect_kwargs("account-sweep"))
        )
        sweep = AccountStandingSweep(
            pool=pool, job_store_factory=lambda: JobStore(pool)
        )
        sweep.start()
        return sweep
    except Exception:
        logger.warning("account standing sweep not started", exc_info=True)
        return None


def _start_hosts() -> HostMaintenance | None:
    """ADR-098 D-4 (SH-H1a): register this process's own host (``inline``)
    in the hosts registry, then heartbeat it and run the site-scoped hosts
    janitor every ``UMRS_HOST_HEARTBEAT_SEC`` (30 s). Needs the site
    database; ``UMRS_HOSTS_ENABLED=false`` turns it off."""
    from umrs.hosts.janitor import hosts_enabled

    if not hosts_enabled():
        logger.warning("hosts registry disabled (UMRS_HOSTS_ENABLED)")
        return None
    from umrs.api._asyncpg_pool import _resolve_knowledge_dsn

    dsn, _ = _resolve_knowledge_dsn()
    if not dsn:
        logger.info("hosts registry: no DSN, not started")
        return None
    try:
        import psycopg2 as _psycopg2

        from umrs.hosts.janitor import start_inline_host
        from umrs.shared.pg_settings import pg_connect_kwargs

        pool = _SingleConnPool(
            lambda: _psycopg2.connect(dsn, **pg_connect_kwargs("hosts"))
        )
        return start_inline_host(pool)
    except Exception:
        logger.warning("hosts registry not started", exc_info=True)
        return None


def _start_ledger_sweep() -> object:
    """ADR-112 wave D (plan §6 C/D.0 D2): this venue's usage ledger
    recovery sweep every 300 s (``UMRS_LEDGER_SWEEP_ENABLED=false`` turns it
    off). A server without a site has no venue and starts none."""
    try:
        from umrs.hpc_accounts.ledger_sweep import start_usage_ledger_sweep
        from umrs.shared.hpc_user_work_access import current_site

        return start_usage_ledger_sweep(str(getattr(current_site(), "name", "") or ""))
    except Exception:
        logger.warning("usage ledger sweep not started", exc_info=True)
        return None


class _SingleConnPool:
    """Minimal psycopg2 pool: fresh conn per lease (cheap, always-returned)."""

    def __init__(self, factory):
        self._factory = factory

    def getconn(self):
        return self._factory()

    def putconn(self, conn):
        try:
            conn.close()
        except Exception:  # noqa: BLE001, S110 — boot/teardown must survive per-component failures
            pass


def _rehydrate_loop_drivers() -> None:
    """Re-spawn drivers for loops RUNNING/PAUSED at the last shutdown.

    Runs AFTER the durable runtime start (ADR-036 D1): job-hosted loops are
    resumed by reconciler → scheduler → loop_hosting.host, thread-hosted
    ones here; without a runtime, job-hosted loops fall back to threads.
    """
    try:
        from umrs.api.loop import reregister_loop_drivers

        reregister_loop_drivers()
    except Exception:
        logger.warning("loop driver re-registration failed", exc_info=True)


def _boot_reconcile_enabled() -> bool:
    return os.environ.get("UMRS_BOOT_RECONCILE_ENABLED", "true").lower() in (
        "true",
        "1",
        "yes",
    )


#: Seconds the pre-bind boot pass probes each stuck endpoint. Short on
#: purpose: a row whose job is alive but not ready is deferred, and
#: _resume_interrupted_provisions finishes it on the server loop with the full
#: budget. The old 300 s default ran serially before uvicorn bound the port,
#: so bdrt's API was down 15 min after the 2026-10-22 restart while its four
#: endpoints answered 502 (UMRS_RECONCILE_TIMEOUT_SEC still overrides).
_BOOT_RECONCILE_PROBE_SEC = 10


def _boot_reconcile_timeout_sec() -> int:
    raw = os.environ.get("UMRS_RECONCILE_TIMEOUT_SEC", "")
    return int(raw) if raw.strip() else _BOOT_RECONCILE_PROBE_SEC


def _run_boot_reconcile() -> None:
    """Boot-time reconciler: re-resolve endpoints stuck in PROVISIONING/
    STARTING after a UMRS restart (Task 6 Gap B), before uvicorn binds.

    Each row gets a short probe (:func:`_boot_reconcile_timeout_sec`): ready
    rows are promoted, dead ones failed, live-but-loading ones deferred to
    :func:`_resume_interrupted_provisions`. Non-fatal: the sidecar starts
    either way. UMRS_BOOT_RECONCILE_ENABLED gates it ("true" by default).
    """
    if not _boot_reconcile_enabled():
        logger.info("Boot-time reconciler disabled by UMRS_BOOT_RECONCILE_ENABLED")
        return
    try:
        from ..orchestrator.service import get_orchestration_service

        service = get_orchestration_service()
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                service.reconcile_stale_endpoints(
                    timeout_sec=_boot_reconcile_timeout_sec()
                )
            )
            logger.info(
                "Boot-time reconciler: checked=%d ready=%d failed=%d errors=%d",
                result["checked"],
                result["promoted_to_ready"],
                result["marked_failed"],
                len(result["errors"]),
            )
        finally:
            loop.close()
    except Exception:
        logger.exception(
            "Boot-time reconciler failed (non-fatal — sidecar still starts)"
        )


async def _resume_interrupted_provisions() -> None:
    """Finish provisions a restart cut short (the boot reconciler defers rows
    whose backend job is still queued or loading; this runs them to READY or
    to FAILED-and-cancelled on the server's own loop)."""
    if not _boot_reconcile_enabled():
        return
    try:
        from umrs.orchestrator.service import get_orchestration_service

        await get_orchestration_service().resume_unfinished_provisions()
    except Exception:
        logger.warning("resuming interrupted provisions failed", exc_info=True)


def _announce_ingest_allowlist() -> None:
    """Log the knowledge-ingest allowlist in force at start (2026-10-25): a
    misspelt ``@token``, a ``*:port``, a bad denied network and the ``*``
    warning reach the log at deploy time, not at the first ingest."""
    try:
        from umrs.knowledge.ingest_allowlist import (
            announce_site_allowlist,
            load_site_config,
        )

        announce_site_allowlist(load_site_config())
    except Exception:  # a log line must never stop the server
        logger.warning("knowledge ingest allowlist: not announced", exc_info=True)


def _wire_run_release() -> None:
    """ADR-123 slice 2: the janitor's run release reads run state and
    audits through server code (the orchestrator never imports it)."""
    try:
        from umrs.orchestrator.janitor import get_janitor
        from umrs.server.run_state_oracle import wire_run_release

        wire_run_release(get_janitor())
    except Exception:  # boot must survive; leases then stay
        logger.warning("run release: oracle not wired", exc_info=True)


def _wire_intake_janitor(application: Any) -> None:
    """Wave I-3: the janitor expires idle intake uploads and takes up the
    verdicts of completed ones (``umrs.api._intake_janitor``)."""
    try:
        from umrs.api._intake_janitor import wire_janitor
        from umrs.orchestrator.janitor import get_janitor

        wire_janitor(
            get_janitor(), lambda: getattr(application.state, "umrs_db_pool", None)
        )
    except Exception:  # boot must survive; uploads then wait for the next boot
        logger.warning("intake janitor: not wired", exc_info=True)


def _wire_proposal_retention(application: Any) -> None:
    """ADR-118 D-6: the janitor purges old declined knowledge proposals
    (``umrs.knowledge.proposal_retention``)."""
    try:
        from umrs.knowledge.proposal_retention import wire_janitor
        from umrs.orchestrator.janitor import get_janitor

        wire_janitor(
            get_janitor(), lambda: getattr(application.state, "umrs_db_pool", None)
        )
    except Exception:  # boot must survive; the proposals then stay
        logger.warning("proposal retention: not wired", exc_info=True)


def _stop_lifespan_runners(
    application: Any, security_watch: Any, hosts: Any, account_sweep: Any
) -> None:
    """Stop the runners the lifespan started (each may be None), in the
    order the lifespan's shutdown always used."""
    if security_watch is not None and security_watch.stop():
        application.state.security_watch_runner = None
    if hosts is not None:
        hosts.stop()
    if account_sweep is not None:
        account_sweep.stop()


def _tag_metrics_source() -> None:
    """Tag all LLM metrics with the operational source (site name)."""
    try:
        from umrs.metrics import METRICS
        from umrs.orchestrator.site_config import load_site_config

        METRICS.set_source(load_site_config().name)
        logger.info("LLM metrics source tagged: %s", METRICS._source)
    except Exception:  # noqa: BLE001 — boot/teardown must survive per-component failures
        logger.debug("No site config available — LLM metrics will have empty source")


def _mount_extension_routers(app) -> None:
    """U3 S3: extension routers mount after every core router.

    Enabled extensions (``umrs.extensions.loader``) register them; today that
    is the in-tree r4 part (remote sessions, venues, admin sessions, plan-run
    venue). A (method, path) collision with a core route fails app creation
    rather than shadowing it."""
    from umrs.extensions import get_extension_context
    from umrs.extensions.seams import mount_extension_routers

    ctx = get_extension_context()
    families = mount_extension_routers(app, ctx)
    logger.info(
        "extension routers mounted: active=%s families=%s", ctx.active, families
    )


def _create_app():
    """Create a minimal FastAPI app mounting the Gateway-facing UMRS routers."""
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    from umrs.api.knowledge_v2 import router as knowledge_v2_router
    from umrs.knowledge.events_sse import router as events_sse_router
    from umrs.server.structured_logging import configure_structured_logging

    configure_structured_logging()

    from umrs.api.a2l import router as a2l_router
    from umrs.api.a2l_ledger import router as a2l_ledger_router
    from umrs.api.admin_session_policy import router as admin_session_policy_router
    from umrs.api.admin_usage import router as admin_usage_router
    from umrs.api.artifact_routes import router as artifact_router
    from umrs.api.assets import router as assets_router
    from umrs.api.buckets import router as buckets_router
    from umrs.api.bundle_restore import router as bundle_restore_router
    from umrs.api.catalog import router as catalog_router
    from umrs.api.chat import router as chat_router
    from umrs.api.egress_audit import router as egress_audit_router
    from umrs.api.endpoints import router as endpoints_router
    from umrs.api.evidence import router as evidence_router
    from umrs.api.experiment_registry import router as experiment_registry_router
    from umrs.api.files import router as files_router
    from umrs.api.grants import router as grants_router
    from umrs.api.intake_uploads import router as intake_uploads_router
    from umrs.api.jobs import router as jobs_router
    from umrs.api.knowledge import router as knowledge_router
    from umrs.api.knowledge_agent_find import router as knowledge_agent_find_router
    from umrs.api.knowledge_agent_reads import router as knowledge_agent_reads_router
    from umrs.api.knowledge_artifact_delete import (
        router as knowledge_artifact_delete_router,
    )
    from umrs.api.knowledge_attrition import router as knowledge_attrition_router
    from umrs.api.knowledge_graphs import router as knowledge_graphs_router
    from umrs.api.knowledge_lineage import router as knowledge_lineage_router
    from umrs.api.knowledge_ontologies import router as knowledge_ontologies_router
    from umrs.api.knowledge_proposals import router as knowledge_proposals_router
    from umrs.api.knowledge_query import router as knowledge_query_router
    from umrs.api.knowledge_redaction import router as knowledge_redaction_router
    from umrs.api.knowledge_upload import router as knowledge_upload_router
    from umrs.api.llm import router as llm_router
    from umrs.api.loop import router as loops_router
    from umrs.api.mcp import router as mcp_router
    from umrs.api.media import router as media_router
    from umrs.api.models import router as models_router
    from umrs.api.ops import router as ops_router
    from umrs.api.pipelines import router as pipelines_router
    from umrs.api.provenance import router as provenance_router
    from umrs.api.rag import router as rag_router
    from umrs.api.reflective_memory import router as reflective_memory_router
    from umrs.api.research_sessions import router as research_sessions_router
    from umrs.api.scientific_memory import router as scientific_memory_router
    from umrs.api.secret_broker import router as secret_broker_router
    from umrs.api.security_incidents import router as security_incidents_router
    from umrs.api.skills import router as skills_router
    from umrs.api.source_grants import router as source_grants_router
    from umrs.api.sources import router as data_sources_router
    from umrs.api.step_images import router as step_images_router
    from umrs.api.traces import router as traces_router
    from umrs.api.usage import router as usage_router
    from umrs.api.user_sources import router as user_sources_router
    from umrs.api.vision import router as vision_router
    from umrs.api.workflows import router as workflows_router
    from umrs.api.zmq_sessions import router as zmq_sessions_router

    environment = os.environ.get("GATEWAY_ENVIRONMENT", "development").lower()
    enable_docs = environment in ("development", "dev", "test")

    @asynccontextmanager
    async def _lifespan(application: FastAPI):
        _tag_metrics_source()
        from umrs.orchestrator.janitor import start_janitor, stop_janitor
        from umrs.scheduler.service import start_scheduler, stop_scheduler
        from umrs.server.main_loop import set_main_loop

        await _wire_a2l_recorder(application)
        _upgrade_loop_store()
        _announce_ingest_allowlist()

        # Run threads submit provisions here, so the finalize tasks they
        # start outlive the call (umrs.server.main_loop).
        set_main_loop(asyncio.get_running_loop())
        _wire_run_release()
        _wire_intake_janitor(application)
        _wire_proposal_retention(application)
        start_janitor()
        logger.info("Janitor started via lifespan hook")
        from umrs.server.endpoint_relay import start_endpoint_relay, stop_endpoint_relay

        await _resume_interrupted_provisions()  # before the relay plans on them
        if start_endpoint_relay():
            logger.info("Endpoint walltime relay started via lifespan hook")
        if start_scheduler():
            logger.info("Scheduler service started via lifespan hook")
        durable_runtime = _start_durable_runtime()
        _rehydrate_loop_drivers()
        account_sweep = _start_account_sweep()
        _start_ledger_sweep()
        hosts = application.state.host_maintenance = _start_hosts()
        security_watch = _start_security_watch(application)
        try:
            yield
        finally:
            _stop_lifespan_runners(application, security_watch, hosts, account_sweep)
            stop_scheduler()
            _stop_durable_runtime(durable_runtime)
            stop_endpoint_relay()
            stop_janitor()
            set_main_loop(None)
            logger.info("Scheduler service + janitor stopped via lifespan hook")
            await _close_a2l_recorder(application)

    app = FastAPI(
        title="UMRS Endpoint Discovery API",
        description="HTTP sidecar for Gateway endpoint discovery, LLM/RAG/MCP proxy",
        version="0.3.0",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        lifespan=_lifespan,
    )
    # /health and the dashboard health read this; nothing set it, so both
    # reported uptime_seconds 0 for the life of the process (2026-10-21).
    app.state.start_time = time.time()

    # WP-16 r2 problem+json (opt-in): RFC 7807 projection applies only to
    # responses carrying x-platform-error-code; all other shapes unchanged.
    from umrs.api.problem_json import enabled_by_env, install_problem_json_handler

    if enabled_by_env():
        install_problem_json_handler(app)
        logger.info("problem+json projection enabled (UMRS_PROBLEM_JSON)")

    # WP-12 round 2: optional OTel (no-op unless OTEL_EXPORTER_OTLP_ENDPOINT).
    from umrs.server.otel import setup_otel

    setup_otel(app, service_label="umrs-http-sidecar")

    # A signed admin identity counts only with this venue's own record
    # (UMRS_VENUE_ADMIN; read here so a misspelt mode stops the start).
    from umrs.admin.venue_admin import venue_admin_mode
    from umrs.api.venue_admin_gate import VenueAdminMiddleware

    logger.info("venue admin check: %s", venue_admin_mode())
    app.add_middleware(VenueAdminMiddleware)

    # Token classes this server accepts (ADR-137); a wrong setting stops the start.
    from umrs.shared.auth import check_jwt_settings

    logger.info("token settings: %s", check_jwt_settings())

    from umrs.shared.hpc_user_work_access import user_work_record_mode

    logger.info("user work record check: %s", user_work_record_mode())

    # server_umrs.main() checked it before any run was dispatched; an app
    # started without main() is checked here, before its lifespan dispatches.
    from umrs.server.step_executor import step_executor_setting

    logger.info("step executor: %s", step_executor_setting())

    # Correlation ID middleware: extracts X-Request-ID from Gateway (NGINX)
    # or X-Correlation-ID from R4 SDK; makes it available via get_request_id().
    from umrs.server.correlation import CorrelationIDMiddleware

    app.add_middleware(CorrelationIDMiddleware)

    # H-4a: trust the edge venue only with the signed gateway identity.
    # A wrong venues file (UMRS_VENUES_FILE) stops the start.
    from umrs.api.request_venue import RequestVenueMiddleware
    from umrs.config.venues import check_venues

    logger.info("venues: %s", check_venues())
    app.add_middleware(RequestVenueMiddleware)

    # JSON bodies above UMRS_MAX_JSON_BODY_BYTES (default 64 MiB) are a 413
    # before they are read (2026-10-21: a 300 MB body took ~1 GB of RSS).
    from umrs.server.body_limit import JsonBodyLimitMiddleware

    app.add_middleware(JsonBodyLimitMiddleware)

    # Structured error responses: all HTTPException responses include
    # error_id and request_id for distributed tracing and automation.
    from fastapi import HTTPException as _HTTPException

    from umrs.api.error_responses import (
        structured_http_exception_handler,
        structured_warning_exception_handler,
        unhandled_exception_handler,
    )
    from umrs.shared.warnings import UMRSWarningError

    app.add_exception_handler(_HTTPException, structured_http_exception_handler)
    app.add_exception_handler(UMRSWarningError, structured_warning_exception_handler)
    # Anything no route caught: typed 503 for a database outage, 400 for a
    # NUL Postgres cannot store, typed 500 otherwise (was plain text).
    app.add_exception_handler(Exception, unhandled_exception_handler)

    app.include_router(catalog_router)
    app.include_router(a2l_router)
    app.include_router(a2l_ledger_router)
    app.include_router(artifact_router)
    app.include_router(assets_router)
    app.include_router(bundle_restore_router)
    app.include_router(chat_router)
    # Remote sessions, venues (ADR-046 A2), admin sessions (RS-0 C-1) and the
    # plan-run venue mount after the core routers: extension r4 (U3 S3).
    app.include_router(admin_session_policy_router)  # ADR-099 session policy rules
    # ADR-099 (RS-1 lane Q): remote-session token usage, admin only.
    app.include_router(admin_usage_router)
    app.include_router(security_incidents_router)
    app.include_router(egress_audit_router)
    app.include_router(grants_router)
    app.include_router(endpoints_router)
    app.include_router(files_router)
    app.include_router(buckets_router)  # ADR-079 personal buckets
    app.include_router(intake_uploads_router)
    app.include_router(jobs_router)
    app.include_router(knowledge_router)
    app.include_router(knowledge_agent_reads_router)
    app.include_router(knowledge_agent_find_router)
    app.include_router(knowledge_graphs_router)
    app.include_router(knowledge_ontologies_router)  # ADR-116 D-5
    app.include_router(knowledge_lineage_router)
    app.include_router(knowledge_proposals_router)
    app.include_router(knowledge_query_router)
    app.include_router(knowledge_upload_router)
    app.include_router(knowledge_attrition_router)
    app.include_router(knowledge_artifact_delete_router)
    app.include_router(knowledge_redaction_router)  # ADR-118 D-6
    app.include_router(knowledge_v2_router)
    app.include_router(events_sse_router)
    app.include_router(llm_router)
    app.include_router(loops_router)
    app.include_router(mcp_router)
    app.include_router(media_router)
    # NOTE: no separate policy_router — policy endpoints live on the models
    # router itself; mounting it twice was a duplicate-registration of every
    # /umrs/models route (route_inventory captured 19 dupes, belt red 2026-09-16).
    app.include_router(models_router)
    app.include_router(ops_router)
    app.include_router(pipelines_router)
    app.include_router(rag_router)
    app.include_router(skills_router)
    app.include_router(vision_router)
    app.include_router(provenance_router)
    app.include_router(research_sessions_router)
    app.include_router(traces_router)
    app.include_router(usage_router)
    app.include_router(workflows_router)
    app.include_router(zmq_sessions_router)
    app.include_router(web_dashboard_router)
    # Wave T3b m5: venue companion HTTP surface (registry + turn-attempt
    # surface; deployment path is behind /gw/companion/* via NGINX sidecar).
    from umrs.api.companion import router as companion_router

    app.include_router(companion_router)
    # Previously-dormant satellite routers (now durable when DB env present).
    app.include_router(scientific_memory_router)
    app.include_router(reflective_memory_router)
    app.include_router(evidence_router)
    app.include_router(experiment_registry_router)
    # R0/R1 secrets surfaces (enveloped identity enforced router-wide, G-6).
    app.include_router(secret_broker_router)
    app.include_router(user_sources_router)
    app.include_router(data_sources_router)
    app.include_router(source_grants_router)
    app.include_router(step_images_router)
    # ADR-062 amendment 2 (S-D37-3): workstation leases for umrs-infer.
    from umrs.api.infer_leases import router as infer_leases_router

    app.include_router(infer_leases_router)
    # ADR-051 (2026-09-14): self-service durable projects registry.
    from umrs.api.projects import router as projects_router

    app.include_router(projects_router)
    # ADR-105 S4 (D-8, 2026-11-05): the agent's situational brief, under the
    # projects family (/gw/projects/), so no new gateway location.
    from umrs.api.agent_brief import router as agent_brief_router

    app.include_router(agent_brief_router)
    # ADR-108 D-3 (2026-11-04): signed scope tokens of work levels.
    from umrs.api.scope_tokens import router as scopes_router

    app.include_router(scopes_router)
    # ADR-108 D-5: merge or discard what a work level proposed.
    from umrs.api.scope_decisions import router as scope_decisions_router

    app.include_router(scope_decisions_router)
    # ADR-106 amendment (2026-11-07): the public service-model badge, its own
    # anonymous "status" family (nginx /<site>/status/models.json only).
    from umrs.api.status_badge import router as status_badge_router

    app.include_router(status_badge_router)

    # D-39 (2026-09-22): Scientific Catalog registry (gap row D-39, Phase 1).
    from umrs.api.scientific_catalogs import router as scientific_catalogs_router

    app.include_router(scientific_catalogs_router)

    # ADR-051 (2026-09-16): caller-attributed quota gauge (D-2/D-3 read model).
    from umrs.api.quota_status import router as quota_status_router

    app.include_router(quota_status_router)

    # Multi-HPC plan S2 (2026-10-24): the caller's own access/account view of
    # this site, behind verified identity (never in the open /health).
    from umrs.api.sites import router as sites_router

    app.include_router(sites_router)

    # ADR-141 D-3/D-4: the site's measured capability record and its check-up.
    from umrs.api.site_capabilities import router as site_capabilities_router

    app.include_router(site_capabilities_router)

    # ADR-141 D-6 (slice 5): the caller's toolchain sweeps and their tables.
    from umrs.api.workflow_build_sweeps import router as build_sweeps_router

    app.include_router(build_sweeps_router)

    # ADR-112 wave B1 (2026-11-08): the caller's own HPC account at this site
    # (transport key, gate verify, project links), beside /umrs/sites/me.
    from umrs.api.hpc_accounts import router as hpc_accounts_router

    app.include_router(hpc_accounts_router)

    # ADR-112 wave D (2026-11-09): the caller's own HPC usage ledger rows here.
    from umrs.api.hpc_usage import router as hpc_usage_router

    app.include_router(hpc_usage_router)

    # ADR-098 SH-H3a (2026-12-24): agent hosts enroll and heartbeat with their
    # own token; every route is a 404 unless UMRS_HOST_AGENT_API_ENABLED.
    from umrs.api.hosts import router as hosts_router

    app.include_router(hosts_router)

    # ADR-086 (2026-10-05): circles — project-scoped context/audience cells
    # (supersedes the ADR-050 §3 groups authority).
    from umrs.api.circles import router as circles_router

    app.include_router(circles_router)

    # Satellite stores auto-resolve via the shared factories (Postgres when
    # a pool is resolvable, else in-memory). Routers return 503 on failure.
    from umrs.api.evidence import set_store as set_evidence_store
    from umrs.api.experiment_registry import set_registry as set_exp_registry
    from umrs.api.scientific_memory import set_store as set_scientific_memory_store
    from umrs.evidence import build_default_store as build_evidence_store
    from umrs.experiment_registry import build_default_store as build_registry_store
    from umrs.scientific_memory import build_default_store as build_sm_store

    for starter, builder, name in (
        (set_scientific_memory_store, build_sm_store, "scientific memory"),
        (set_evidence_store, build_evidence_store, "evidence"),
        (set_exp_registry, build_registry_store, "experiment registry"),
    ):
        try:
            starter(builder())
        except Exception:
            logger.warning("%s satellite store init failed", name, exc_info=True)

    _mount_extension_routers(app)

    db_pool = _build_db_pool(app)
    if db_pool is not None:
        _init_deep_stores(app, db_pool)

    app.get("/health")(_health)
    app.get("/metrics")(_metrics)
    app.get("/readiness")(_readiness)

    dashboard_dir = pathlib.Path(__file__).resolve().parent / "web_gui"
    if dashboard_dir.is_dir():
        app.mount(
            "/umrs/web",
            StaticFiles(directory=str(dashboard_dir), html=True),
            name="umrs-web",
        )

    return app


# EX_CONFIG (sysexits.h): the database is not migrated for this code.
REFUSE_TO_START_EXIT_CODE = 78


def _create_app_or_refuse():
    """Build the sidecar app on its daemon thread; None disables the sidecar.

    Any build failure leaves the daemon running without its sidecar, except
    a database behind its migrations under ``UMRS_REQUIRE_MIGRATED=1``, a
    misspelt ``UMRS_VENUE_ADMIN``, ``UMRS_USER_WORK_REQUIRES_RECORD`` or
    ``UMRS_STEP_EXECUTOR``, a wrong ``JWT_*`` token setting and a wrong
    ``UMRS_VENUES_FILE``: those stop the whole server process with exit code
    :data:`REFUSE_TO_START_EXIT_CODE`. The sidecar runs on a daemon thread, so
    raising here would stop only the thread; a SIGTERM to itself is ignored
    when the server is PID 1 in a container (no handler is installed, and the
    kernel drops default-action signals to a namespace's init), so it exits
    with ``os._exit`` after flushing the log.
    """
    from umrs.admin.venue_admin import VenueAdminModeError
    from umrs.config.venues import VenuesFileError
    from umrs.server.migration_guard import PendingMigrationsError
    from umrs.server.step_executor import StepExecutorNameError
    from umrs.shared.hpc_user_work_access import UserWorkRecordModeError
    from umrs.shared.site_tokens import JWTSettingsError

    try:
        return _create_app()
    except (
        PendingMigrationsError,
        VenueAdminModeError,
        UserWorkRecordModeError,
        StepExecutorNameError,
        JWTSettingsError,
        VenuesFileError,
    ) as exc:
        logger.critical("UMRS server refuses to start: %s", exc)
        logging.shutdown()
        os._exit(REFUSE_TO_START_EXIT_CODE)
    except Exception as exc:  # noqa: BLE001 — the daemon runs on without its sidecar
        logger.warning("HTTP sidecar disabled — app creation failed: %s", exc)
        return None


def start_http_sidecar(
    port: int | None = None,
    host: str | None = None,
) -> threading.Thread | None:
    """
    Start the HTTP sidecar in a daemon thread.

    Returns the thread, or None if disabled via UMRS_HTTP_SIDECAR_ENABLED=false.

    The bind address respects ``UMRS_TUNNEL_MODE``: when tunnel mode is
    enabled the sidecar is forced to ``127.0.0.1`` regardless of the
    *host* argument (Platform Contract §8.4).
    """
    enabled = os.environ.get("UMRS_HTTP_SIDECAR_ENABLED", "true").lower()
    if enabled not in ("true", "1", "yes"):
        logger.info("HTTP sidecar disabled (UMRS_HTTP_SIDECAR_ENABLED=%s)", enabled)
        return None

    resolved_host = _resolve_bind_host(host)
    port = port or int(os.environ.get("UMRS_HTTP_PORT", str(_DEFAULT_PORT)))

    def _run():
        import uvicorn

        app = _create_app_or_refuse()
        if app is None:
            return
        logger.info("Starting HTTP sidecar on %s:%d", resolved_host, port)

        _run_boot_reconcile()
        uvicorn.run(app, host=resolved_host, port=port, log_level="warning")

    thread = threading.Thread(
        target=_run,
        name="umrs-http-sidecar",
        daemon=True,
    )
    thread.start()
    logger.info("HTTP sidecar thread started on port %d", port)
    return thread
