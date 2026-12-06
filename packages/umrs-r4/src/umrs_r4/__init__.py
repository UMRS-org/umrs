"""umrs-r4: the R4 runtime hosted by UMRS, as a UMRS extension (ADR-117 §6).

Core ``umrs`` never imports this package; the core loader finds it through the
``umrs.extensions`` entry point and calls :func:`register`.

Contents:
- U3 S2: the MCP knowledge-verifier adapter (``umrs_r4.verifiers``), no hook.
- U3 S4b: the companion trust ledger (``umrs_r4.trust``): its routes, its
  startup, the session-archive participant (ADR-035 item 8) and the approval
  listener (D7).
- U3 S5: the remote-session, venue and plan-run cluster (ADR-046 A2,
  ADR-092, ADR-099): the companion session / venue / admin-session / plan-run
  routes, the ``frontend_session`` job lane, the ``plan`` loop iteration kind,
  the plan-loop host startup, ``umrs_r4.venues``, the session cap.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import Any

# The ExtensionContext API version this extension targets (checked at load).
EXTENSION_API_VERSION = 1


class TrustStartupError(RuntimeError):
    """Startup reconciliation failed; trust routes must remain unavailable."""

    code = "companion_trust_startup_failed"

    def __init__(self) -> None:
        super().__init__(f"{self.code}: archive reconciliation did not complete")


def _prepare_startup_store(pool: Any, conn: Any) -> Any:
    """Ensure core-owned tables and build the still-unpublished candidate."""
    from umrs.companion_trust.schema import ensure_schema
    from umrs.research_sessions.store import SessionStore

    from umrs_r4.trust.store import TrustAllowlistStore

    if isinstance(conn, sqlite3.Connection):
        trust = TrustAllowlistStore(conn=conn)
        SessionStore(conn=conn)  # sqlite fallback: ensure the core schema too
        return trust
    ensure_schema(conn)
    return TrustAllowlistStore(pool)


def _rollback_failed_startup(conn: Any) -> None:
    if conn is None:
        return
    # The original startup failure is more useful; returning the borrowed
    # connection is still attempted by the caller.
    with contextlib.suppress(Exception):
        conn.rollback()


def _startup_failures() -> tuple[type[Exception], ...]:
    """Operational database/pool errors normalized at the startup boundary."""
    import psycopg2

    return (RuntimeError, sqlite3.Error, psycopg2.Error)


def _return_startup_connection(pool: Any, conn: Any) -> Exception | None:
    if conn is None:
        return None
    try:
        pool.putconn(conn)
    except Exception as exc:  # noqa: BLE001 — returned for typed startup reporting
        return exc
    return None


def init_trust_store(db_pool: Any) -> None:
    """Commit complete archive reconciliation before publishing trust.

    Clearing the previous global first is deliberate: a failed read, replay,
    revoke, commit or pool return must never expose grants from an earlier
    store. Successful callbacks still use core's once-per-pool startup
    memoization; publication itself happens only after commit and pool return.
    """
    from umrs_r4.trust.access import set_trust_store
    from umrs_r4.trust.archive_participant import reconcile_archives_on_startup

    set_trust_store(None)
    conn = None
    trust = None
    failure = None
    committed = False
    try:
        if db_pool is None:
            raise RuntimeError("R4 companion trust requires a database pool")
        conn = db_pool.getconn()
        trust = _prepare_startup_store(db_pool, conn)
        reconcile_archives_on_startup(trust, conn)
        conn.commit()
        committed = True
    except _startup_failures() as exc:
        failure = exc
    except Exception as exc:  # noqa: BLE001 — normalized after mandatory cleanup
        failure = exc
    finally:
        try:
            if not committed:
                _rollback_failed_startup(conn)
        finally:
            return_failure = _return_startup_connection(db_pool, conn)
            if failure is None:
                failure = return_failure
    if failure is not None:
        set_trust_store(None)
        raise TrustStartupError() from failure
    set_trust_store(trust)


def init_loop_plan_host(db_pool: Any) -> None:
    """ADR-092 slice 8b: the server-hosted loop's plan-run host (the venue
    verbs and the proposal lane). Unwired, a plan loop's iteration stops
    by name (``plan_host_unavailable``), never runs anything else."""
    from umrs_r4.api.plan_run_venue import build_loop_plan_host
    from umrs_r4.knowledge import plan_iteration

    plan_iteration.configure(build_loop_plan_host(db_pool))


def _routers(ext: Any) -> None:
    from umrs_r4.api.admin_sessions import router as admin_sessions_router
    from umrs_r4.api.companion_chat_approvals import router as chat_approvals_router
    from umrs_r4.api.companion_session_create import router as session_create_router
    from umrs_r4.api.companion_sessions import router as companion_sessions_router
    from umrs_r4.api.companion_venue import router as companion_venue_router
    from umrs_r4.api.companion_venue_parity import router as venue_parity_router
    from umrs_r4.api.companion_view_events import router as view_events_router
    from umrs_r4.api.plan_run_traces import router as plan_run_traces_router
    from umrs_r4.api.plan_run_venue import router as plan_run_venue_router
    from umrs_r4.api.trust_routes import router as trust_router

    # Remote sessions and the frontend-venue runtime + worker rail (wave
    # 2026-09-21, ADR-046 A2); ADR-099 D-8 questions + agent settings.
    ext.add_router(companion_sessions_router, family="companion")
    ext.add_router(chat_approvals_router, family="companion")
    ext.add_router(companion_venue_router, family="companion")
    ext.add_router(venue_parity_router, family="companion")
    # UI plan §3.4 (lane UX-V2, ADR-119): server-made sessions, the view-op
    # rail verb and the owner's event stream.
    ext.add_router(session_create_router, family="companion")
    ext.add_router(view_events_router, family="companion")
    ext.add_router(admin_sessions_router, family="admin")  # RS-0 C-1
    ext.add_router(plan_run_traces_router, family="traces")  # ADR-092 slice 7
    ext.add_router(plan_run_venue_router, family="traces")  # ADR-092 slice 8
    ext.add_router(trust_router, family="companion")  # wave T3c, ADR-035


def _job_types(ext: Any) -> None:
    from umrs.extensions.context import JobTypeRegistration

    from umrs_r4.jobs.frontend_session_backend import build_frontend_session_lane

    # ADR-046 A2: remote companion sandboxes; the lane is None where the venue
    # is not configured (UMRS_VENUE_ENABLED), and the claim then skips the rows.
    ext.add_job_type(
        JobTypeRegistration(value="frontend_session", build_lane=build_frontend_session_lane)
    )


def register(ext: Any) -> None:
    """Register the r4 extension's parts with the core ``ExtensionContext``."""
    from umrs_r4.api.loop_plan_iteration import plan_kind
    from umrs_r4.trust.approval_listener import mint_session_trust_on_always
    from umrs_r4.trust.archive_participant import revoke_trust_on_archive
    from umrs_r4.venues.host_sessions import build_host_sessions

    _routers(ext)
    _job_types(ext)
    ext.add_loop_iteration_kind(plan_kind())  # ADR-092 slice 8b
    ext.add_startup(init_trust_store)
    ext.add_startup(init_loop_plan_host)
    ext.add_session_archive_participant(revoke_trust_on_archive)
    ext.add_approval_listener(mint_session_trust_on_always)
    ext.add_host_sessions(build_host_sessions)  # SH-H1a hosts janitor
