"""``frontend_session`` durable backend + status checker (ADR-046 Amendment 2).

One job per remote (frontend-venue) companion session; the single attempt
is the sandbox's life. The lifecycle rides the durable jobs runtime instead
of a private sweeper:

    submit_job   → allocate the session /24, provision (network → lease →
                   secret → sidecar pod → egress ip → worker), project
                   ``running`` onto the 0099 registry row + the session
                   snapshot (venue=frontend, state=ongoing). A provisioning
                   failure raises → the attempt fails with the step name;
                   ``restart_policy=never`` keeps it terminal (the user
                   starts again deliberately).
    check_status → the lease is the liveness authority: revoked/expired →
                   teardown + succeeded(end=lease_ended); idle beyond the
                   policy's ``lifetime.idle_s`` when a rule set it
                   (ADR-099 D-7; else the live ``UMRS_VENUE_IDLE_SECONDS``)
                   → revoke + teardown +
                   succeeded(end=idle); worker reported ``exited`` →
                   teardown + failed; otherwise running(phase, turn_seq).
    cancel       → the in-process cancel bus (``POST /umrs/jobs/{id}/cancel``)
                   tears the sandbox down; the owner's stop route does the
                   same directly, then cancels the job.

The lease's hard cap is the smaller of the policy's ``lifetime.wall_clock_s``
and ``UMRS_VENUE_MAX_LIFETIME_SECONDS`` (ADR-099 D-7). The spec's ``policy``
(the start's resolved session policy) passes through validation unchanged.

A session placed on an agent host (``spec.host_id`` is not this process's
own host; ADR-098 D-3) is never provisioned here: ``submit_job`` offers its
sandbox to that host and the status check follows the assignment
(``umrs_r4.jobs.agent_session_lane``). No path falls back to the inline
runtime.

The job's ``venue`` column carries the SITE that must claim it (the API
container that received the start; every umrs-front container holds the
podman socket, so the claim just has to be exclusive). The session's own
venue word stays ``frontend`` on the snapshot row.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from umrs.jobs.backend_refs import parse_backend_ref
from umrs.jobs.models import Job, JobAttempt, JobType
from umrs.jobs.monitor import AttemptCheckResult, BackendStatusChecker
from umrs.jobs.scheduler import OrchestratorBackend
from umrs.venues.session_audit import audit_session_stop, audit_venue

from umrs_r4.jobs.agent_session_lane import (
    check_on_host,
    offer_to_host,
    spec_host,
    stop_on_host,
)
from umrs_r4.trust.chat_turn_questions import cancel_session_questions
from umrs_r4.venues.agent_sessions import AgentSessions, settle_row

logger = logging.getLogger(__name__)

REF_PREFIX = "frontend_session|"
MAX_SOURCES = 8
# ADR-092 slice 8: the phase a plan-run worker reports when its run ended.
WORKER_DONE_PHASE = "done"


def _clean_list(value: Any) -> list[str]:
    return [str(v) for v in (value or []) if str(v).strip()]


def _spec_sources(spec: dict[str, Any]) -> tuple[list[str], list[str], str, str]:
    source_ids = _clean_list(spec.get("source_ids"))
    source_names = _clean_list(spec.get("source_names"))
    if not source_ids or len(source_ids) != len(source_names):
        raise ValueError("frontend_session spec requires paired source_ids/source_names")
    if len(source_ids) > MAX_SOURCES:
        raise ValueError(f"frontend_session spec allows at most {MAX_SOURCES} sources")
    default_id = str(spec.get("default_source_id") or source_ids[0])
    if default_id not in source_ids:
        raise ValueError("frontend_session default_source_id must be one of source_ids")
    default_name = str(spec.get("default_source_name") or source_names[0])
    return source_ids, source_names, default_id, default_name


def validate_frontend_session_spec(spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise TypeError("frontend_session spec must be an object")
    session_id = str(spec.get("session_id") or "").strip()
    owner = str(spec.get("owner") or "").strip()
    if not session_id or not owner:
        raise ValueError("frontend_session spec requires session_id and owner")
    source_ids, source_names, default_id, default_name = _spec_sources(spec)
    web_policy = str(spec.get("web_policy") or "public")
    if web_policy not in ("public", "allowlist", "none"):
        raise ValueError("frontend_session web_policy must be public|allowlist|none")
    return {
        "session_id": session_id,
        "owner": owner,
        "source_ids": source_ids,
        "source_names": source_names,
        "default_source_id": default_id,
        "default_source_name": default_name,
        "web_policy": web_policy,
        "web_allow_domains": _clean_list(spec.get("web_allow_domains")),
        "project": str(spec.get("project") or ""),
        "plan_run_id": _plan_run_id(spec),
        "policy": _spec_policy(spec),
    }


def _spec_policy(spec: dict[str, Any]) -> dict[str, Any]:
    """The start's resolved session policy (ADR-099), passed through as is."""
    policy = spec.get("policy")
    return policy if isinstance(policy, dict) else {}


def policy_seconds(policy: Any, key: str) -> int | None:
    """``policy.lifetime.<key>`` when set to a positive integer, else None
    (a missing key is the site default; ADR-099 contract §3)."""
    lifetime = policy.get("lifetime") if isinstance(policy, dict) else None
    value = lifetime.get(key) if isinstance(lifetime, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _site_default(policy: Any, field_name: str) -> bool:
    """True when the resolved policy says ``field_name`` is the site default
    (``origin[field_name] == "default"``); a policy without an origin map is
    read as set by a rule."""
    origin = policy.get("origin") if isinstance(policy, dict) else None
    return isinstance(origin, dict) and origin.get(field_name) == "default"


def _bound(policy: Any, field_name: str) -> int | None:
    """``policy.bounds[field_name]`` (an owner's rule a site default beat;
    ADR-099 D-7, Amendment 4) when a positive integer, else None."""
    bounds = policy.get("bounds") if isinstance(policy, dict) else None
    value = bounds.get(field_name) if isinstance(bounds, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _plan_run_id(spec: dict[str, Any]) -> str:
    """ADR-092 slice 8: the team plan run this session's worker hosts ("" =
    a chat session). Validated as a run id: it rides the worker's argv."""
    run_id = str(spec.get("plan_run_id") or "").strip()
    if not run_id:
        return ""
    from umrs_r4.jobs.plan_run_records import check_run_id

    return check_run_id(run_id)


def worker_command_for(spec: dict[str, Any]) -> tuple[str, ...]:
    """The worker's argv after the image (``r4``): the chat loop, or one plan
    run's headless worker (slice 8). Never anything else."""
    run_id = spec.get("plan_run_id") or ""
    return ("venue", "worker", "--plan-run", run_id) if run_id else ("venue", "worker")


def _policy_kwarg(spec: dict[str, Any]) -> dict[str, Any]:
    """``policy=`` for the registry row when the spec carries one (an empty
    policy keeps the row's stored value, as ``policy=None`` does)."""
    return {"policy": spec["policy"]} if spec.get("policy") else {}


class FrontendSessionBackend(OrchestratorBackend):
    """Provision on submit; end (teardown + registry + snapshot) on demand."""

    def __init__(
        self,
        *,
        config: Any,
        provisioner: Any,
        store: Any,
        broker: Any,
        pool: Any,
        work: Any = None,
    ):
        self.config = config
        self.provisioner = provisioner
        self.store = store
        self.broker = broker
        self.pool = pool
        # ``umrs.hosts.work.HostWork`` when agent hosts take work, else None:
        # a session placed on an agent host then fails by name.
        self.agent = AgentSessions(work, store, pool) if work is not None else None

    @property
    def backend_name(self) -> str:
        return "frontend_session"

    async def submit_job(self, job: Job, attempt: JobAttempt) -> str:
        del attempt
        spec = validate_frontend_session_spec(job.spec or {})
        host_id = spec_host(job.spec)
        if host_id:
            return await asyncio.to_thread(self._offer, job.job_id, spec, host_id)
        return await asyncio.to_thread(self._provision, job.job_id, spec)

    def _offer(self, job_id: str, spec: dict[str, Any], host_id: str) -> str:
        """The agent-host form of :meth:`_provision`: an offer, no podman."""
        self._refuse_lost_standing(spec["session_id"], spec["owner"], spec["project"])
        return offer_to_host(self, job_id, spec, host_id)

    def sandbox_config(self, spec: dict[str, Any], subnet: str) -> Any:
        """The session's sandbox config: what the inline runtime provisions
        and what an agent host is offered."""
        return self.config.provision_config(
            session_id=spec["session_id"],
            owner=spec["owner"],
            source_ids=tuple(spec["source_ids"]),
            default_source_id=spec["default_source_id"],
            subnet=subnet,
            web_policy=spec["web_policy"],
            web_allow_domains=tuple(spec["web_allow_domains"]),
            project=spec["project"],
            worker_command=worker_command_for(spec),
            max_lifetime_seconds=policy_seconds(spec["policy"], "wall_clock_s"),
        )

    def _provision(self, job_id: str, spec: dict[str, Any]) -> str:
        from umrs_r4.venues.frontend_config import allocate_subnet
        from umrs_r4.venues.venue_sessions import project_session_state

        sid = spec["session_id"]
        owner = spec["owner"]
        self._refuse_lost_standing(sid, owner, spec["project"])
        row = self.store.get(sid)
        if row is not None and row.job_id == job_id and row.state == "provisioning":
            subnet = row.subnet  # the start route already reserved it
        else:
            subnet = allocate_subnet(self.config.subnet_pool, self.store.taken_subnets())
            self.store.upsert_provisioning(
                session_id=sid,
                user_id=owner,
                subnet=subnet,
                source_names=tuple(spec["source_names"]),
                source_ids=tuple(spec["source_ids"]),
                default_source_id=spec["default_source_id"],
                default_source_name=spec["default_source_name"],
                web_policy=spec["web_policy"],
                job_id=job_id,
                **_policy_kwarg(spec),
            )
        result = self.provisioner.provision(self.sandbox_config(spec, subnet))
        if result.state != "running":
            reason = result.reason or "provision failed"
            self.store.mark_failed(sid, reason)
            project_session_state(self.pool, owner, sid, "error")
            audit_session_stop(
                cause="provision_failed",
                actor="provisioner",
                session_id=sid,
                owner=owner,
                detail=reason,
                job_id=job_id,
            )
            raise RuntimeError(f"frontend_session provision failed: {reason}")
        self.store.mark_running(sid, lease_id=result.lease_id, egress_ip=result.egress_ip)
        project_session_state(self.pool, owner, sid, "ongoing")
        logger.info("frontend_session running: job=%s session=%s", job_id, sid)
        return f"{REF_PREFIX}session_id={sid}|lease_id={result.lease_id}"

    def _refuse_lost_standing(self, sid: str, owner: str, project: str) -> None:
        """RS-0 S-2: a session queued before its owner was disabled (or, under
        ADR-097 ``enforce``, removed from the project) never comes up."""
        from umrs.admin.account_cascade import refusal_for

        from umrs_r4.venues.venue_sessions import project_session_state

        refusal = refusal_for(owner, project, pool=self.pool)
        if not refusal:
            return
        if self.store.get(sid) is not None:
            self.store.mark_failed(sid, refusal)
            project_session_state(self.pool, owner, sid, "error")
        raise RuntimeError(f"frontend_session refused: {refusal}")

    # ── ending a session (idempotent) ─────────────────────────────────

    def end_session(self, row: Any, *, reason: str, cause: str, failed: bool = False) -> None:
        """Teardown + registry + snapshot, and the one ``venue.session.stop``
        audit row (``cause``: idle | lease_end | exit | done | cancel)."""
        from umrs_r4.venues.venue_sessions import project_session_state

        # A failed cleanup leaves the row live for the next monitor/drain pass;
        # no stopped/failed projection or audit completion may claim it is gone.
        self.provisioner.teardown(row.session_id)
        # ADR-099 D-8: no worker polls this session's questions any more.
        cancel_session_questions(self.pool, session_id=row.session_id, user_id=row.user_id)
        if failed:
            self.store.mark_failed(row.session_id, reason)
            project_session_state(self.pool, row.user_id, row.session_id, "error")
        else:
            self.store.mark_stopped(row.session_id, reason=reason)
            project_session_state(self.pool, row.user_id, row.session_id, "stopped")
        audit_session_stop(
            cause=cause,
            actor="monitor",
            session_id=row.session_id,
            owner=row.user_id,
            detail=reason,
            job_id=getattr(row, "job_id", ""),
        )

    def on_cancel(self, job_id: str) -> None:
        """Cancel-bus listener: a durable cancel tears the sandbox down."""
        row = self.store.get_by_job_id(job_id)
        if row is not None and row.holds_sandbox and row.on_agent_host:
            stop_on_host(self, row, cause="cancel", detail="cancelled")
        elif row is not None and row.holds_sandbox:
            self.end_session(row, reason="cancelled", cause="cancel")


class FrontendSessionStatusChecker(BackendStatusChecker):
    """Lease-governed liveness for the single attempt of a session job."""

    def __init__(self, backend: FrontendSessionBackend) -> None:
        self._backend = backend

    @property
    def job_type(self) -> JobType:
        return JobType.FRONTEND_SESSION

    def _idle_seconds(self, job: Job | None) -> int:
        """The session's idle limit: ``spec.policy.lifetime.idle_s`` when a
        rule set it, else the site's live ``UMRS_VENUE_IDLE_SECONDS`` (ADR-099
        D-7, Amendment 2). A value the policy copied from the site default
        (origin ``default``) does not freeze it: an operator's new idle value
        reaches running sessions, as before the policy existed — up to an
        owner's looser rule it lost to (``bounds``, Amendment 4)."""
        spec = getattr(job, "spec", None) or {}
        configured = int(self._backend.config.idle_seconds)
        policy = spec.get("policy")
        if _site_default(policy, "lifetime.idle_s"):
            return min(configured, _bound(policy, "lifetime.idle_s") or configured)
        return policy_seconds(policy, "idle_s") or configured

    @staticmethod
    def _idle(lease: Any, idle_seconds: int) -> bool:
        last = lease.last_accessed_at or lease.issued_at
        return datetime.now(timezone.utc) - last >= timedelta(seconds=idle_seconds)

    async def check_status(self, attempt: JobAttempt, job: Job) -> AttemptCheckResult:
        ref = attempt.backend_ref or ""
        if not ref.startswith(REF_PREFIX):
            return AttemptCheckResult.failed("Unexpected backend reference")
        sid = parse_backend_ref(ref).get("session_id") or ""
        row = self._backend.store.get(sid)
        if row is None:
            return AttemptCheckResult.failed("venue registry row missing")
        if row.on_agent_host:
            row = await asyncio.to_thread(settle_row, self._backend.agent, row)
        ended = _ended_result(row)
        if ended is not None:
            return ended
        if row.on_agent_host:
            idle = self._idle_seconds(job)
            return await asyncio.to_thread(self._check_on_host, row, idle)
        return await asyncio.to_thread(self._check_live, row, self._idle_seconds(job))

    def _check_on_host(self, row: Any, idle_seconds: int) -> AttemptCheckResult:
        """The agent-host form of :meth:`_check_live`: the same rules, a stop
        order to the host where the inline form tears down."""
        after = check_on_host(self._backend, row, idle_seconds, self._idle)
        return _ended_result(after) or AttemptCheckResult.running(
            detail=f"host={after.host_id} {_running_detail(after)}"
        )

    def _check_live(self, row: Any, idle_seconds: int) -> AttemptCheckResult:
        backend = self._backend
        lease = backend.broker.get_lease(row.lease_id) if row.lease_id else None
        if lease is None or not lease.is_valid:
            backend.end_session(row, reason="lease expired or revoked", cause="lease_end")
            return AttemptCheckResult.succeeded(metrics={"end": "lease_ended"})
        if self._idle(lease, idle_seconds):
            # Teardown (including its own revoke) must succeed before the
            # monitor can revoke/report completion. Failure leaves the row live.
            backend.end_session(row, reason=f"idle beyond {idle_seconds}s", cause="idle")
            revoked = backend.broker.revoke_lease(lease.lease_id, actor="monitor")
            if revoked:
                audit_venue(
                    "lease.revoke",
                    actor="monitor",
                    session_id=row.session_id,
                    owner=row.user_id,
                    lease_id=lease.lease_id,
                    via="idle",
                )
            return AttemptCheckResult.succeeded(metrics={"end": "idle"})
        phase = str(row.runtime.get("phase") or "")
        if phase == "exited":
            return self._worker_exited(row)
        if phase == WORKER_DONE_PHASE:
            return self._worker_done(row)
        return AttemptCheckResult.running(detail=_running_detail(row))

    def _worker_done(self, row: Any) -> AttemptCheckResult:
        """A plan-run worker finished its run (slice 8): its session ends.
        The run's own outcome is on the run's record, not here."""
        detail = str(row.runtime.get("detail") or "plan run finished")
        self._backend.end_session(row, reason=detail, cause="done")
        return AttemptCheckResult.succeeded(metrics={"end": "plan_run_done"})

    def _worker_exited(self, row: Any) -> AttemptCheckResult:
        detail = str(row.runtime.get("detail") or "worker exited")
        self._backend.end_session(row, reason=detail, cause="exit", failed=True)
        return AttemptCheckResult.failed(f"worker exited: {detail}")


def _ended_result(row: Any) -> AttemptCheckResult | None:
    """The attempt's result for a row that already ended (None: still live)."""
    if row.state == "failed":
        return AttemptCheckResult.failed(row.reason or "provisioning failed")
    if row.state == "host_lost":  # SH-H1a: the hosts janitor ended it
        return AttemptCheckResult.failed(row.reason or "host_lost")
    if row.state == "stopped":
        return AttemptCheckResult.succeeded(metrics={"end": row.reason or "stopped"})
    return None


def _running_detail(row: Any) -> str:
    phase = str(row.runtime.get("phase") or "-")
    return f"phase={phase} turn_seq={int(row.runtime.get('turn_seq') or 0)}"


def build_frontend_session_lane(pool: Any, config: Any | None = None):
    """(backend, checker) for this server, or None when the venue is disabled.

    The lane owns one pool-bound broker, one registry store and one
    provisioner; the cancel-bus listener is registered here so a durable
    cancel from any surface tears the sandbox down.
    """
    from umrs.jobs.download_safety import register_cancel_listener
    from umrs.jobs.secret_broker import SecretBroker

    from umrs_r4.venues.agent_sessions import build_host_work
    from umrs_r4.venues.frontend_config import FrontendVenueConfig
    from umrs_r4.venues.frontend_podman import FrontendPodmanProvisioner
    from umrs_r4.venues.venue_sessions import VenueSessionStore

    cfg = config or FrontendVenueConfig.from_env()
    if not cfg.enabled or pool is None:
        return None
    broker = SecretBroker(db_pool=pool)
    backend = FrontendSessionBackend(
        config=cfg,
        provisioner=FrontendPodmanProvisioner(broker, session_root=cfg.session_root),
        store=VenueSessionStore(pool),
        broker=broker,
        pool=pool,
        work=build_host_work(pool, broker),
    )
    register_cancel_listener(backend.on_cancel)
    return backend, FrontendSessionStatusChecker(backend)
