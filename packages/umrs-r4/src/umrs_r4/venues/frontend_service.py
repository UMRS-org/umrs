"""Frontend-venue session service: start / status / stop / worker rail.

Glue between the HTTP routes (``umrs/api/companion_venue.py``) and the
already-landed machinery: sealed sources (0086), the broker lease
(0085), the podman provisioner (R1-3) and the venue-session registry
(0099). Pure of FastAPI so the routes stay thin and tests drive it with
fakes (FakePodman, in-memory broker/store, scripted pool).

Errors are raised as ``VenueError(code, message)`` where ``code`` is the
``companionvenue.*`` taxonomy name; the route projects them to typed
HTTP errors.

Lifecycle (ADR-046 A2, 2026-09-21): ``start`` validates, records the
``provisioning`` row and submits ONE durable job of kind
``frontend_session`` (``umrs/jobs/frontend_session_backend.py``); the
durable runtime provisions on claim and its status checker owns the
lease/idle/exit sweep. ``status`` merges the job's status + attempt detail
onto the row; ``stop`` tears down directly (the user is waiting) and
cancels the job so the two records agree.

Agent hosts (ADR-098 D-3, 2026-12-25): where the site enabled them, placement
may choose one. The row records the host; the job then offers the sandbox to
it instead of provisioning, ``status`` and ``stop`` follow the assignment
(``umrs_r4.venues.agent_sessions``), and ``stop`` is an order the host
confirms. This process's podman is never driven for such a session.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Protocol

from umrs.hosts import INLINE_HOST_ID, HostRecord, HostRegistry, HostRuntime
from umrs.hosts.placement import (
    AGENT_LAUNCH_MODES,
    PlacementRefused,
    PlacementRequest,
    parse_cpus,
    parse_memory_gb,
    place,
)
from umrs.session_policy import (
    PolicyRuleStore,
    WebChoice,
    placement_labels,
    resolve_session_policy,
    web_choice_required,
)
from umrs.session_policy.web_check import check_web_choice, limits_for, web_choice
from umrs.shared.project_data_class import (
    PUBLIC_PROVIDER_KINDS,
    DataClassUnreadable,
    data_class_for_project,
    is_institutional_url,
    sensitive_placement,
)
from umrs.shared.site_source import SITE_SOURCE_ID, SITE_SOURCE_NAME
from umrs.shared.venue_placement import declared_cpu_hosts
from umrs.venues.session_audit import audit_session_stop, audit_venue

from umrs_r4.quotas.session_cap import (
    StartInFlight,
    StartLockTimeout,
    local_start_lock,
    start_in_flight,
)
from umrs_r4.trust.chat_turn_questions import cancel_session_questions
from umrs_r4.venues.agent_sessions import AgentSessions, settle_row, stop_pending
from umrs_r4.venues.frontend_config import (
    FrontendVenueConfig,
    SubnetPoolExhausted,
    allocate_subnet,
)
from umrs_r4.venues.start_checks import StartCheck, StartCheckFn, StartLockFn
from umrs_r4.venues.venue_sessions import (
    ENDED_STATES,
    VenueSessionRow,
    VenueSessionStore,
    project_session_state,
)

logger = logging.getLogger(__name__)

MAX_SOURCE_REFS = 8
JOB_TYPE = "frontend_session"


def _gated_public_source(meta: Any) -> bool:
    """ADR-062 + the 2026-10-15 amendment: public-kind and NOT institutional.

    An institutional host (the site's allowlist — Rikyu by default) is
    admitted for sensitive projects; commercial public hosts stay refused.
    """
    if getattr(meta, "provider_kind", "") not in PUBLIC_PROVIDER_KINDS:
        return False
    return not is_institutional_url(getattr(meta, "allow_host", ""))


class JobSubmitter(Protocol):
    """The slice of ``umrs.jobs.store.JobStore`` the service depends on."""

    def create_job(self, *args: Any, **kwargs: Any) -> Any: ...

    def enqueue_job(self, job_id: str) -> Any: ...

    def get_job(self, job_id: str) -> Any: ...

    def get_attempts_for_job(self, job_id: str) -> list[Any]: ...

    def cancel_job(self, job_id: str, reason: str = "") -> Any: ...


def _refuse_while_stopping(row: Any, verb: str) -> None:
    """A session whose agent host was ordered to stop is ending: pausing or
    resuming it would overwrite the row's ``stopping:`` note and tell the
    owner something the host will not do. ``detail.reason`` names it."""
    if stop_pending(row):
        raise VenueError(
            "conflict",
            f"stop_pending: the session is stopping on host {row.host_id} and cannot be {verb}",
            reason="stop_pending",
        )


class VenueError(Exception):
    """Typed refusal; ``code`` is a ``companionvenue.<name>`` taxonomy member."""

    def __init__(self, code: str, message: str, **detail: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = dict(detail)


class FrontendVenueService:
    def __init__(
        self,
        *,
        config: FrontendVenueConfig,
        broker: Any,
        store: VenueSessionStore,
        provisioner: HostRuntime,
        pool: Any,
        sealed_store: Any | None = None,
        job_store: JobSubmitter | None = None,
        site_name: str = "",
        quota_check: StartCheckFn | None = None,
        start_lock: StartLockFn | None = None,
        policy_store: PolicyRuleStore | None = None,
        policy_env: Mapping[str, str] | None = None,
        questions_factory: Callable[[Any], Any] | None = None,
        host_registry: HostRegistry | None = None,
        host_load: Callable[[], Mapping[str, int]] | None = None,
        host_work: Any | None = None,
    ) -> None:
        self.config = config
        self.broker = broker
        self.store = store
        # ADR-098 D-2/D-3 (SH-H0): the host runtime the sandbox runs on —
        # today the inline one (FrontendPodmanProvisioner = core
        # InlineHostRuntime + the r4 worker spec). It provisions on the
        # durable job's claim (frontend_session_backend), not in ``_launch``;
        # this service only tears down on stop.
        self.provisioner = provisioner
        self.pool = pool
        self._sealed = sealed_store
        self.job_store = job_store
        # The site whose durable runtime must claim the session job (the
        # umrs-front container that received the start; every container on
        # the host drives the same podman socket, so exclusivity is all that
        # matters). "" would let ANY site claim it — never submit that.
        self.site_name = site_name
        self._quota_check = quota_check
        # ADR-099 D-6: starts at this venue serialised from the cap's count
        # to the job insert (the routes wire the Postgres advisory lock).
        self._start_lock = start_lock or local_start_lock
        # ADR-099: the limit rules (in memory = no rules when none is given)
        # and the env the site defaults read (None = the process env).
        self.policy_store = policy_store if policy_store is not None else PolicyRuleStore()
        self._policy_env = policy_env
        # ADR-099 D-8: the ask_user questions store on a pooled connection
        # (None = ChatTurnQuestionsStore; tests inject the sqlite one).
        self.questions_factory = questions_factory
        # ADR-098 D-9 (SH-H2): this site's hosts and their live sessions.
        # None = this process's inline host alone, with the site's declared
        # profile (in memory; the routes wire the Postgres registry).
        self.host_registry = host_registry
        self._host_load = host_load
        # ADR-098 D-3: ``umrs.hosts.work.HostWork`` when agent hosts take work
        # (the routes wire it under UMRS_HOST_AGENT_API_ENABLED), else None:
        # placement then chooses inline hosts only and every session is
        # provisioned by this process, as before agent hosts.
        self.agent = (
            AgentSessions(host_work, store, pool, questions_factory=questions_factory)
            if host_work is not None
            else None
        )

    # ── helpers ───────────────────────────────────────────────────────

    @contextmanager
    def _conn(self) -> Iterator[Any]:
        if self.pool is None:
            raise VenueError("unavailable", "database pool unavailable")
        conn = self.pool.getconn()
        try:
            yield conn
        finally:
            self.pool.putconn(conn)

    def _sealed_store(self) -> Any:
        if self._sealed is None:
            from umrs.security.sealed_sources import (
                SealedSourceStore,
                SealedStoreUnavailable,
            )

            try:
                self._sealed = SealedSourceStore(self.pool)
            except SealedStoreUnavailable as exc:
                raise VenueError("unavailable", str(exc)) from exc
        return self._sealed

    def session_exists(self, owner: str, session_id: str) -> bool:
        from umrs_r4.api.companion_sessions import session_owned

        with self._conn() as conn:
            return session_owned(conn, owner, session_id)

    def _project_registry(self, owner: str, session_id: str, *, state: str) -> None:
        """Best-effort projection onto the 0084 venue/state columns."""
        project_session_state(self.pool, owner, session_id, state)

    def _cancel_questions(self, owner: str, session_id: str) -> None:
        """A new worker or a stop: no worker polls the old pending questions
        any more (ADR-099 D-8). Best effort."""
        cancel_session_questions(
            self.pool,
            session_id=session_id,
            user_id=owner,
            factory=self.questions_factory,
        )

    def _job_view(self, job_id: str) -> dict[str, Any] | None:
        """Status + last-attempt detail of the session job (None when unlinked)."""
        if not job_id or self.job_store is None:
            return None
        try:
            job = self.job_store.get_job(job_id)
            attempts = self.job_store.get_attempts_for_job(job_id)
        except Exception:  # the row is the fallback truth
            logger.warning("session job lookup failed for %s", job_id, exc_info=True)
            return None
        last = attempts[-1] if attempts else None
        return {
            "job_id": job_id,
            "status": str(getattr(job.status, "value", job.status)),
            "venue": getattr(job, "venue", ""),
            "attempt_status": (str(getattr(last.status, "value", last.status)) if last else None),
            "attempt_detail": ((last.exit_reason or last.status_detail or None) if last else None),
        }

    def _settled(self, row: VenueSessionRow | None, actor: str = "monitor") -> Any:
        """The row after its agent host's word (ADR-098 D-3); the row itself
        for a session on this process's own host."""
        return settle_row(self.agent, row, actor=actor)

    def _describe(self, row: VenueSessionRow) -> dict[str, Any]:
        out = row.to_dict()
        if row.on_agent_host:
            out["placement"] = {"host_id": row.host_id}
        out["job"] = self._job_view(row.job_id)
        lease = self.broker.get_lease(row.lease_id) if row.lease_id else None
        out["lease"] = (
            {
                "expires_at": lease.expires_at.isoformat() if lease.expires_at else None,
                "last_accessed_at": (
                    lease.last_accessed_at.isoformat() if lease.last_accessed_at else None
                ),
                "max_lifetime_at": (
                    lease.max_lifetime_at.isoformat() if lease.max_lifetime_at else None
                ),
                "is_valid": bool(lease.is_valid),
            }
            if lease is not None
            else None
        )
        return out

    def _resolve_sources(
        self, owner: str, source_refs: list[str]
    ) -> tuple[tuple[str, ...], tuple[str, ...], list[str]]:
        names: list[str] = []
        ids: list[str] = []
        missing: list[str] = []
        sealed = self._sealed_store()
        for name in source_refs:
            if name == SITE_SOURCE_NAME:
                # ADR-092 slice 8b: the site's own registry rows of the
                # session's project (D-63); no pushed credential behind it.
                names.append(name)
                ids.append(SITE_SOURCE_ID)
                continue
            meta = sealed.get_meta(owner, name)
            if meta is None or getattr(meta, "tombstoned_at", None):
                missing.append(name)
                continue
            names.append(name)
            ids.append(str(meta.id))
        return tuple(names), tuple(ids), missing

    # ── user-facing ───────────────────────────────────────────────────

    def start(
        self,
        *,
        owner: str,
        session_id: str,
        source_refs: list[str],
        default_source: str = "",
        web_policy: str = "",
        web_allow_domains: list[str] | None = None,
        project: str = "",
        pin: str = "",
    ) -> dict[str, Any]:
        """Validate, reserve the row, submit the ``frontend_session`` job.

        ``web_policy``/``web_allow_domains`` are the user's web choice
        (ADR-099 D-2; ``""`` = none made); a refusal of it raises
        :class:`PolicyError`. ``pin`` is the host a ``cpu:<host>`` session
        venue pins (ADR-098 D-9): that host or a typed refusal, never
        another host."""
        self._require_configured()
        refs = _validated_refs(source_refs)
        default_name = _validated_default(refs, default_source)
        self._require_startable(owner, session_id)
        return self._launch(
            owner=owner,
            session_id=session_id,
            refs=refs,
            default_name=default_name,
            choice=_web_choice(web_policy, web_allow_domains),
            project=project,
            pin=pin,
        )

    def start_plan_run(
        self,
        *,
        owner: str,
        session_id: str,
        run_id: str,
        run_job_id: str,
        source_refs: list[str],
        default_source: str = "",
        web_policy: str = "",
        web_allow_domains: list[str] | None = None,
        project: str = "",
    ) -> dict[str, Any]:
        """ADR-092 slice 8: a worker session that hosts one team plan run.

        The same path as a chat session's (ADR-046 A2: sandbox, lease token,
        sealed sources, egress sidecar, the ADR-062 gate at start, the
        ADR-051 spawn budget), except that there is no mirrored chat snapshot
        to require: the worker's command runs the run headless
        (``r4 venue worker --plan-run <id>``) and reads its definition from
        the run's durable record through the rail.
        """
        self._require_configured()
        refs = _validated_refs(source_refs)
        default_name = _validated_default(refs, default_source)
        self._require_not_running(owner, session_id)
        return self._launch(
            owner=owner,
            session_id=session_id,
            refs=refs,
            default_name=default_name,
            choice=_web_choice(web_policy, web_allow_domains),
            project=project,
            plan_run=(run_id, run_job_id),
        )

    def _launch(
        self,
        *,
        owner: str,
        session_id: str,
        refs: list[str],
        default_name: str,
        choice: WebChoice,
        project: str,
        plan_run: tuple[str, str] | None = None,
        pin: str = "",
    ) -> dict[str, Any]:
        names, ids, default_id = self._resolve_default(owner, refs, default_name)
        policy = self._resolve_policy(owner, project, choice)
        try:
            with (
                start_in_flight(self.site_name, session_id),
                self._start_lock(self.site_name),
            ):
                job_id = self._reserve_and_submit(
                    owner=owner,
                    session_id=session_id,
                    sources=(names, ids, default_id, default_name),
                    policy=policy,
                    project=project,
                    plan_run=plan_run,
                    pin=pin,
                )
        except StartInFlight as exc:
            raise VenueError("already_running", str(exc), state="starting") from exc
        except StartLockTimeout as exc:
            raise VenueError("unavailable", f"another session start is in progress: {exc}") from exc
        self._cancel_questions(owner, session_id)
        self._enqueue(job_id, session_id)
        audit_venue(
            "session.start",
            actor=owner,
            session_id=session_id,
            owner=owner,
            project=project,
            job_id=job_id,
            web_policy=policy["web"]["mode"],
            policy_web=policy["web"],
            policy_origin=_shaped_by(policy),
            sources=list(names),
            plan_run_id=plan_run[0] if plan_run else "",
        )
        row = self.store.get(session_id)
        assert row is not None
        return self._describe(row)

    def _reserve_and_submit(
        self,
        *,
        owner: str,
        session_id: str,
        sources: tuple[tuple[str, ...], tuple[str, ...], str, str],
        policy: dict[str, Any],
        project: str,
        plan_run: tuple[str, str] | None,
        pin: str = "",
    ) -> str:
        """Under the venue's start lock (ADR-099 D-6): the running check, the
        cap, the data-class gate, the host (ADR-098 D-9), the subnet, the job
        and the row, so a parallel start counts this one and never takes its
        subnet."""
        names, ids, default_id, default_name = sources
        self._require_not_running(owner, session_id)
        self._run_start_check(owner, project, session_id, policy)
        self._enforce_data_class_gate(owner, project, names)
        host = self._place_host(project, policy, pin)
        subnet = self._reserve_subnet()
        spec = _session_spec(
            session_id=session_id,
            owner=owner,
            ids=ids,
            names=names,
            default_id=default_id,
            default_name=default_name,
            policy=policy,
            project=project,
            site=self.site_name,
            subnet=subnet,
        )
        spec["host_id"] = host.host_id
        if plan_run:
            spec["plan_run_id"], spec["plan_run_job_id"] = plan_run
        job_id = self._submit_job(owner, session_id, spec)
        self.store.upsert_provisioning(
            session_id=session_id,
            user_id=owner,
            subnet=subnet,
            source_names=names,
            source_ids=ids,
            default_source_id=default_id,
            default_source_name=default_name,
            web_policy=policy["web"]["mode"],
            job_id=job_id,
            policy=policy,
            host_id=host.host_id,
        )
        return job_id

    def _require_configured(self) -> None:
        blocked = self.config.missing()
        if blocked:
            raise VenueError(
                "unavailable",
                "frontend venue not configured on this server: " + ", ".join(blocked),
                missing=blocked,
            )

    # ── session policy (ADR-099) ──────────────────────────────────────

    def _limits(self, owner: str, project: str) -> dict[str, Any]:
        """Effective limits of a session here; unreadable rules fail closed."""
        return limits_for(
            self.policy_store,
            site=self.site_name,
            owner=owner,
            project=project,
            env=self._policy_env,
        )

    def _resolve_policy(self, owner: str, project: str, choice: WebChoice) -> dict[str, Any]:
        """The resolved session policy (limits + the checked web choice)."""
        return resolve_session_policy(
            self._limits(owner, project),
            choice,
            require_choice=web_choice_required(self._policy_env),
            legacy_default=self.config.web_policy_default,
            now=datetime.now(timezone.utc),
        )

    def _run_start_check(
        self, owner: str, project: str, session_id: str, policy: dict[str, Any]
    ) -> None:
        if self._quota_check is None:
            return
        self._quota_check(
            StartCheck(
                owner=owner,
                project=project,
                venue=self.site_name,
                session_id=session_id,
                policy=policy,
            )
        )

    def check_web_choice(
        self,
        *,
        owner: str,
        project: str,
        web_policy: str,
        web_allow_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        """The policy a start with this web choice would get, or the typed
        :class:`PolicyError` it would raise; nothing is reserved (a loop
        checks its runs' choice at loop start, ADR-099 D-2)."""
        return check_web_choice(
            self.policy_store,
            site=self.site_name,
            owner=owner,
            project=project,
            web_policy=web_policy,
            web_allow_domains=web_allow_domains,
            env=self._policy_env,
            legacy_default=self.config.web_policy_default,
        )

    def policy_preview(self, *, owner: str, session_id: str, project: str) -> dict[str, Any]:
        """What a start of this session may choose (ADR-099 preview route):
        the effective limits, whether a web choice is required, and the
        policy the session's current row carries (None when absent)."""
        limits = self._limits(owner, project)
        row = self.store.get(session_id)
        current = None
        if row is not None and row.user_id == owner and row.policy:
            current = dict(row.policy)
        return {
            "session_id": session_id,
            "project_id": project,
            "choice_required": web_choice_required(self._policy_env),
            "limits": limits,
            "current": current,
        }

    def _require_startable(self, owner: str, session_id: str) -> None:
        from umrs_r4.api._companion_subagents import subagent_payload_kind
        from umrs_r4.api.companion_sessions import snapshot_detail_row

        with self._conn() as conn:
            detail = snapshot_detail_row(conn, owner, session_id)
        if detail is None:
            raise VenueError(
                "not_found",
                "session snapshot not mirrored for this owner (save it first)",
            )
        if subagent_payload_kind(detail["payload"]) == "subagent":
            raise VenueError(
                "conflict", "subagent sessions are read-only and cannot start a venue worker"
            )
        self._require_not_running(owner, session_id)

    def _require_not_running(self, owner: str, session_id: str) -> None:
        existing = self._settled(self.store.get(session_id))
        if existing is not None and existing.user_id != owner:
            raise VenueError("not_found", "session snapshot not mirrored for this owner")
        if existing is not None and existing.holds_sandbox:
            raise VenueError(
                "already_running",
                f"session runtime already {existing.state}",
                state=existing.state,
            )

    def plan_run_binding(self, session_id: str) -> tuple[str, str]:
        """``(run_id, run_job_id)`` of the plan run a session's worker hosts;
        ``("", "")`` for a chat session or none (ADR-092 slice 8).

        Read from the session's own ``frontend_session`` job spec (the record
        UMRS wrote at start), never from anything the worker sends.
        """
        row = self.store.get(session_id)
        if row is None or not row.job_id or self.job_store is None:
            return "", ""
        try:
            job = self.job_store.get_job(row.job_id)
        except Exception:  # an unreadable binding binds nothing
            logger.warning("session job lookup failed for %s", session_id, exc_info=True)
            return "", ""
        spec = getattr(job, "spec", None) or {}
        if not isinstance(spec, dict) or not spec.get("plan_run_id"):
            return "", ""
        return str(spec["plan_run_id"]), str(spec.get("plan_run_job_id") or "")

    def _resolve_default(
        self, owner: str, refs: list[str], default_name: str
    ) -> tuple[tuple[str, ...], tuple[str, ...], str]:
        names, ids, missing = self._resolve_sources(owner, refs)
        if missing:
            raise VenueError(
                "source_not_pushed",
                "sources not pushed: " + ", ".join(missing) + " (run `r4 source push <name>`)",
                missing=missing,
            )
        return names, ids, ids[names.index(default_name)]

    def _enforce_data_class_gate(self, owner: str, project: str, names: tuple[str, ...]) -> None:
        """ADR-062 (D-51 gate, first seam): a SENSITIVE project's session
        must not reach public-kind inference sources — refuse by name at
        venue start (the project claim rides the start body; no claim →
        no gate, the pre-gate behavior). A source whose host is on the
        site's institutional-provider allowlist is admitted (amendment
        2026-10-15); in a mixed set only the other sources are refused.
        A class that cannot be read refuses the same sources as
        ``unavailable`` (503, try again)."""
        if not project or not names:
            return
        unreadable = ""
        try:
            data_class = data_class_for_project(self.pool, project)
        except DataClassUnreadable as exc:
            data_class, unreadable = "", str(exc)
        if data_class != "sensitive" and not unreadable:
            return
        public = self._gated_public_names(owner, names)
        if public and unreadable:
            raise VenueError("unavailable", unreadable, project=project, refused=public)
        if public:
            raise VenueError(
                "source_class_refused",
                "project " + project + " is data_class=sensitive (ADR-062): public-kind sources "
                "refused for its sessions — self-deployed models and the "
                "site's institutional providers only "
                "(offenders: " + ", ".join(public) + ")",
                project=project,
                data_class=data_class,
                refused=public,
            )

    def _gated_public_names(self, owner: str, names: tuple[str, ...]) -> list[str]:
        """The sources of *names* that lead to a public provider."""
        sealed = self._sealed_store()
        return [
            n
            for n in names
            # the site source is the site's own rows; the proxy gates a
            # public-passthrough row per request (slice 8b)
            if n != SITE_SOURCE_NAME
            and (m := sealed.get_meta(owner, n))
            and _gated_public_source(m)
        ]

    # ── host placement (ADR-098 D-7, D-9; SH-H2) ──────────────────────

    def _registry(self) -> HostRegistry:
        if self.host_registry is None:
            self.host_registry = inline_only_registry(self.site_name)
        return self.host_registry

    def _place_host(self, project: str, policy: dict[str, Any], pin: str) -> HostRecord:
        """The host this session runs on: resources, then the policy's
        labels and the data-class isolation floor, then the least loaded;
        a pin is that host or a typed refusal (``host_unavailable``), never
        another; no eligible host is ``no_host``. An agent host is a
        candidate only where this service can hand it work."""
        sensitive, note = sensitive_placement(self.pool, project)
        modes = {"launch_modes": AGENT_LAUNCH_MODES} if self.agent is not None else {}
        request = PlacementRequest(
            role="session",
            pin=pin,
            declared=frozenset(declared_cpu_hosts()) if pin else frozenset(),
            cpus=parse_cpus(self.config.worker_cpus),
            memory_gb=parse_memory_gb(self.config.worker_memory),
            labels=placement_labels(policy),
            sensitive=sensitive,
            **modes,
        )
        load = self._host_load() if self._host_load is not None else {}
        try:
            return place(self._registry().hosts(), request, load)
        except PlacementRefused as exc:
            raise VenueError(exc.code, exc.message + note, **exc.detail) from exc

    def _reserve_subnet(self) -> str:
        try:
            return allocate_subnet(self.config.subnet_pool, self.store.taken_subnets())
        except SubnetPoolExhausted as exc:
            raise VenueError("unavailable", str(exc)) from exc

    def _submit_job(self, owner: str, session_id: str, spec: dict[str, Any]) -> str:
        """Create the ``frontend_session`` job (quota first). Returns job_id."""
        if self.job_store is None:
            raise VenueError("unavailable", "durable job store unavailable on this server")
        if not self.site_name:
            raise VenueError("unavailable", "site name unresolved; refusing an any-site job")
        try:
            # JobStore.create_job answers the job_id (str); tolerate a Job too.
            created = self.job_store.create_job(
                project_id=spec.get("project") or "default",
                user_id=owner,
                job_type=self._job_type(),
                spec=spec,
                idempotency_key=_idempotency_key(session_id),
                max_attempts=1,
                restart_policy=self._restart_never(),
            )
        except Exception as exc:  # surfaced as a typed 503
            raise VenueError("unavailable", f"session job not accepted: {exc}") from exc
        job_id = str(getattr(created, "job_id", created) or "")
        if not job_id:
            raise VenueError("unavailable", "session job not accepted: empty job id")
        return job_id

    def _enqueue(self, job_id: str, session_id: str) -> None:
        try:
            self.job_store.enqueue_job(job_id)  # type: ignore[union-attr]
        except Exception as exc:
            self.store.mark_failed(session_id, f"enqueue: {exc}")
            raise VenueError("unavailable", f"session job not enqueued: {exc}") from exc

    @staticmethod
    def _job_type() -> Any:
        from umrs.jobs.models import JobType

        return JobType.FRONTEND_SESSION

    @staticmethod
    def _restart_never() -> Any:
        from umrs.jobs.models import RestartPolicy

        return RestartPolicy.NEVER

    def status(self, *, owner: str, session_id: str) -> dict[str, Any] | None:
        row = self.store.get(session_id)
        if row is None or row.user_id != owner:
            return None
        return self._describe(self._settle_dead_job(self._settled(row)))

    def _settle_dead_job(self, row: VenueSessionRow) -> VenueSessionRow:
        """A job that died before its backend ran (claim refused, lane absent,
        cancelled while queued) never touches the row, which would sit in
        ``provisioning`` forever — project the job's verdict onto it."""
        if row.state != "provisioning" or not row.job_id or self._held_by_host(row):
            return row
        view = self._job_view(row.job_id)
        if not view or view["status"] not in ("failed", "cancelled"):
            return row
        reason = view.get("attempt_detail") or f"session job {view['status']}"
        failed = self.store.mark_failed(row.session_id, str(reason)[:400])
        self._project_registry(row.user_id, row.session_id, state="error")
        return failed or row

    def _held_by_host(self, row: VenueSessionRow) -> bool:
        """True while an agent host may still hold the session's sandbox: its
        end is the assignment's, whatever became of the job meanwhile."""
        if not row.on_agent_host:
            return False
        return self.agent is None or self.agent.holds(row)

    def stop(
        self,
        *,
        owner: str,
        session_id: str,
        actor: str = "user",
        cause: str = "owner",
        actor_id: str = "",
    ) -> dict[str, Any]:
        """Tear down + revoke + settle the job. ``cause`` and ``actor_id``
        (who stopped it; the owner by default) go to the audit row only."""
        row = self.store.get(session_id)
        if row is None or row.user_id != owner:
            raise VenueError("not_found", "no venue runtime for this session")
        self._require_session_in_site(row)
        row = self._settled(row)
        if row.state in ENDED_STATES:
            return self._describe(row)
        if row.on_agent_host:
            return self._stop_on_host(row, actor=actor, cause=cause, actor_id=actor_id)
        self._require_teardown(session_id)
        stopped = self.store.mark_stopped(session_id, reason=f"stopped by {actor}")
        self._project_registry(owner, session_id, state="stopped")
        self._cancel_questions(owner, session_id)
        audit_session_stop(
            cause=cause,
            actor=actor_id or owner,
            session_id=session_id,
            owner=owner,
            detail=f"stopped by {actor}",
            job_id=row.job_id,
        )
        self._cancel_job(row.job_id, actor)
        assert stopped is not None
        return self._describe(stopped)

    def _stop_on_host(
        self, row: VenueSessionRow, *, actor: str, cause: str, actor_id: str
    ) -> dict[str, Any]:
        """Stop a session on an agent host: an order to that host, never this
        process's podman. The lease is revoked at once; the row is ``stopped``
        only when the host confirmed or nothing was left on it, else it is
        answered as it is (reason ``stopping: …``) and ends when the host
        confirms."""
        if self.agent is None:
            raise VenueError(
                "unavailable",
                f"session runs on host {row.host_id!r} and agent hosts are not "
                "enabled on this server; enable them to stop it",
            )
        who = actor_id or row.user_id
        after = self.agent.request_stop(
            row,
            cause="owner" if cause == "owner" else "admin",
            detail=f"stopped by {actor}",
            actor=who,
        )
        if after.state in ENDED_STATES:
            self._cancel_job(row.job_id, actor)
        else:
            audit_venue(
                "session.stop_requested",
                actor=who,
                session_id=row.session_id,
                owner=row.user_id,
                cause=cause,
                host_id=row.host_id,
                job_id=row.job_id,
            )
        return self._describe(after)

    def _require_teardown(self, session_id: str) -> None:
        """Raise a sanitized retryable error before any stopped/cancel metadata."""
        try:
            self.provisioner.teardown(session_id)
        except Exception as exc:  # normalize host/broker errors
            logger.warning(
                "venue teardown incomplete for %s (%s); row remains live",
                session_id,
                type(exc).__name__,
            )
            raise VenueError(
                "unavailable",
                "session cleanup is incomplete; retry the stop or admin drain",
            ) from exc

    def pause(
        self, *, owner: str, session_id: str, actor: str = "user", actor_id: str = ""
    ) -> dict[str, Any]:
        """D-09 pause verb: running → paused; idempotent on paused rows and
        refused while the sandbox is still coming up.
        ``actor_id`` (who paused it; the owner by default) goes to the
        audit row, ``details.cause`` is ``admin`` when it is not the owner."""
        row = self.store.get(session_id)
        if row is None or row.user_id != owner:
            raise VenueError("not_found", "no venue runtime for this session")
        _refuse_while_stopping(row, "paused")
        if row.state == "paused":
            return self._describe(row)
        paused = self.store.mark_paused(session_id, reason=f"paused by {actor}")
        if paused is None:
            raise VenueError("conflict", f"cannot pause from state {row.state!r}")
        self._project_registry(owner, session_id, state="paused")
        _audit_owner_verb("session.pause", owner, session_id, actor, actor_id)
        return self._describe(paused)

    def resume(
        self, *, owner: str, session_id: str, actor: str = "user", actor_id: str = ""
    ) -> dict[str, Any]:
        """D-09 resume verb: paused → running; only from paused (audit
        actor as for ``pause``)."""
        row = self.store.get(session_id)
        if row is None or row.user_id != owner:
            raise VenueError("not_found", "no venue runtime for this session")
        _refuse_while_stopping(row, "resumed")
        resumed = self.store.mark_resumed(session_id)
        if resumed is None:
            raise VenueError("conflict", f"cannot resume from state {row.state!r}")
        self._project_registry(owner, session_id, state="ongoing")
        _audit_owner_verb("session.resume", owner, session_id, actor, actor_id)
        return self._describe(resumed)

    # ── admin (C-1, remote-session plan RS-0) ─────────────────────────

    def _job_in_site(self, job: Any) -> bool:
        return str(getattr(job, "venue", "") or "") in ("", self.site_name)

    def _session_in_site(self, row: VenueSessionRow) -> bool:
        """Resolve a session's site through its one authoritative job link.

        Unlinked and dangling rows are legacy shared work: every site drains
        them rather than silently leaving their resources behind. Other job
        read failures fail closed; a foreign linked row is never local work.
        """
        if not row.job_id:
            return True
        if self.job_store is None:
            raise VenueError("unavailable", "session site could not be verified; retry")
        from umrs.jobs.store import JobNotFoundError

        try:
            job = self.job_store.get_job(row.job_id)
        except JobNotFoundError:
            return True
        except Exception as exc:
            raise VenueError("unavailable", "session site could not be verified; retry") from exc
        return self._job_in_site(job)

    def _require_session_in_site(self, row: VenueSessionRow) -> None:
        if not self._session_in_site(row):
            raise VenueError("not_found", "no venue runtime for this session")

    def admin_list(
        self, *, user_id: str = "", state: str = "", project: str = "", limit: int = 100
    ) -> list[dict[str, Any]]:
        """Every user's session rows (newest first) with owner and project.

        A list view: no per-row job or lease lookups (``admin_status`` has
        those)."""
        rows = self.store.list_for_admin(user_id=user_id, state=state, project=project, limit=limit)
        return [_admin_row(row, row_project) for row, row_project in rows]

    def admin_status(self, session_id: str) -> dict[str, Any] | None:
        """One session of any owner: the owner view plus owner and project."""
        row = self.store.get(session_id)
        if row is None:
            return None
        out = self._describe(self._settle_dead_job(self._settled(row)))
        out["user_id"] = row.user_id
        out["project"] = self._job_project(row.job_id)
        return admin_view(out, row.host_id)

    def admin_stop(self, *, session_id: str, admin: str, note: str = "") -> dict[str, Any]:
        """Stop any user's session (the owner stop path, actor = the admin)."""
        row = self.store.get(session_id)
        if row is None:
            raise VenueError("not_found", "no venue runtime for this session")
        label = f"admin {admin}" + (f": {note[:200]}" if note else "")
        out = self.stop(
            owner=row.user_id,
            session_id=session_id,
            actor=label,
            cause="admin",
            actor_id=admin,
        )
        out["user_id"] = row.user_id
        out["project"] = self._job_project(row.job_id)
        return admin_view(out, row.host_id)

    def admin_drain(self, *, admin: str, note: str = "") -> dict[str, Any]:
        """Actually tear down every frontend sandbox before R4 is disabled.

        Linked and unlinked resources are covered.  Already-terminal jobs keep
        their outcome; only their still-active attempts become LOST with the
        dedicated ignore reason.  A fresh read, not completed loop iterations,
        decides whether disabling is safe.
        """
        jobs = self._live_frontend_jobs()
        rows = [row for row in self.store.list_for_drain() if self._session_in_site(row)]
        for row in rows:
            self.admin_stop(session_id=row.session_id, admin=admin, note=note)
        actor = f"extension drain by admin {admin}"
        for job in jobs:
            self._drain_frontend_job(job, actor)
        remaining = self._drain_remaining()
        if any(remaining.values()):
            raise VenueError(
                "unavailable",
                "extension_drain_incomplete; retry the R4 admin drain",
            )
        return {
            "action": "extension_drain",
            "safe_to_disable": True,
            "drained_session_ids": sorted({row.session_id for row in rows}),
            "drained_job_ids": sorted({job.job_id for job in jobs}),
            "remaining": remaining,
        }

    def _live_frontend_jobs(self) -> list[Any]:
        """Read live durable work; no readable answer is never an empty answer."""
        if self.job_store is None:
            raise VenueError(
                "unavailable",
                "extension drain could not verify durable jobs; retry the drain",
            )
        from umrs.jobs.models import JobType

        try:
            jobs = self.job_store.live_extension_jobs(JobType.FRONTEND_SESSION)
            return [job for job in jobs if self._job_in_site(job)]
        except Exception as exc:  # unreadable certification is retryable
            logger.warning("extension drain job lookup failed (%s)", type(exc).__name__)
            raise VenueError(
                "unavailable",
                "extension drain could not verify durable jobs; retry the drain",
            ) from exc

    def _drain_frontend_job(self, job: Any, actor: str) -> None:
        session_id = str((getattr(job, "spec", None) or {}).get("session_id") or "")
        if self._session_teardown_required(session_id):
            self._require_teardown(session_id)
        if not self._cancel_nonterminal_job(job, actor):
            return
        try:
            self.job_store.settle_terminal_job_attempts_for_drain(  # type: ignore[union-attr]
                job.job_id, reason=actor
            )
        except Exception as exc:  # typed, secret-free retry
            raise VenueError(
                "unavailable",
                "extension drain could not settle durable attempts; retry the drain",
            ) from exc

    def _session_teardown_required(self, session_id: str) -> bool:
        """Only a local session on a live host may drive this process's podman."""
        if not session_id:
            return False
        row = self.store.get(session_id)
        if row is None:
            return True  # a job without its legacy row still owns named resources
        if row.on_agent_host:
            return False  # another machine's sandbox: stopped by order only
        return row.state != "host_lost" and self._session_in_site(row)

    def _cancel_nonterminal_job(self, job: Any, actor: str) -> bool:
        from umrs.jobs.models import TERMINAL_JOB_STATUSES

        try:
            current = self.job_store.get_job(job.job_id)  # type: ignore[union-attr]
        except Exception as exc:  # typed, secret-free retry
            raise VenueError(
                "unavailable",
                "extension drain could not re-read a job; retry the drain",
            ) from exc
        if not self._job_in_site(current):
            return False
        status = getattr(current.status, "value", current.status)
        terminal = {item.value for item in TERMINAL_JOB_STATUSES}
        if status in terminal:
            return True
        self._cancel_job(job.job_id, actor, required=True)
        return True

    def _drain_remaining(self) -> dict[str, Any]:
        """A fresh database/broker read proving there is nothing left live."""
        lease_session_ids = self._valid_lease_session_ids()
        return {
            "session_ids": [
                row.session_id for row in self.store.list_for_drain() if self._session_in_site(row)
            ],
            "job_ids": [job.job_id for job in self._live_frontend_jobs()],
            "lease_session_ids": lease_session_ids,
        }

    def _valid_lease_session_ids(self) -> list[str]:
        live: list[str] = []
        try:
            for row in self.store.list_lease_sessions():
                if not self._session_in_site(row):
                    continue
                lease = self.broker.get_lease(row.lease_id) if row.lease_id else None
                if lease is not None and lease.is_valid:
                    live.append(row.session_id)
        except Exception as exc:  # unreadable proof is not safe
            raise VenueError(
                "unavailable",
                "extension drain could not verify leases; retry the drain",
            ) from exc
        return live

    def _job_project(self, job_id: str) -> str:
        if not job_id or self.job_store is None:
            return ""
        try:
            job = self.job_store.get_job(job_id)
        except Exception:  # an unreadable job names no project
            logger.warning("session job lookup failed for %s", job_id, exc_info=True)
            return ""
        return str(getattr(job, "project_id", "") or "")

    def _cancel_job(self, job_id: str, actor: str, *, required: bool = False) -> None:
        """Settle the durable record after a direct stop (terminal → no-op)."""
        if not job_id or self.job_store is None:
            return
        try:
            self.job_store.cancel_job(job_id, reason=f"stopped by {actor}")
        except Exception as exc:  # normalized when drain requires it
            logger.info("session job %s not cancelled (%s)", job_id, type(exc).__name__)
            if required:
                raise VenueError(
                    "unavailable",
                    "extension drain could not cancel a job; retry the drain",
                ) from exc

    # ── worker rail ───────────────────────────────────────────────────

    def heartbeat(
        self,
        *,
        session_id: str,
        lease_id: str,
        phase: str = "idle",
        turn_seq: int = 0,
        partial: str = "",
        detail: str = "",
        extend_seconds: int = 0,
        tool_activity: list[str] | None = None,
    ) -> dict[str, Any]:
        extend = extend_seconds or self.config.rail_extend_seconds
        renewed = bool(self.broker.renew_lease(lease_id, extend, actor="worker"))
        row = self.store.update_runtime(
            session_id,
            _runtime_report(phase, turn_seq, partial, detail, tool_activity=tool_activity),
        )
        lease = self.broker.get_lease(lease_id)
        stop_requested = row is None or row.state in ENDED_STATES
        return {
            "ok": True,
            "renewed": renewed,
            "lease_expires_at": _expires_iso(lease),
            "stop_requested": stop_requested,
            # D-09 pause: the worker waits between turns while paused —
            # never a stop; the lease stays warm (heartbeats keep renewing).
            "paused": row is not None and row.state == "paused",
            "state": row.state if row is not None else "unknown",
        }

    def note_worker_exit(self, *, session_id: str, reason: str) -> None:
        """Worker announced it is exiting (error/lease refusal): record honestly."""
        row = self.store.get(session_id)
        if row is not None and row.is_active:
            self.store.update_runtime(session_id, {"phase": "exited", "detail": reason[:400]})


# ── module helpers (kept flat for the ADR-052 ratchet) ────────────────────


IDEMPOTENCY_KEY_MAX = 64  # jobs.idempotency_key VARCHAR(64)

# The host an admin view names when a row carries none: the API's own podman
# host (ADR-098 inline mode). The placed host is on the session row and the
# job spec (``host_id``); it is an agent host only where agent hosts take
# work (2026-12-25, SH-H3c; before, placement chose inline hosts only).
SESSION_HOST = INLINE_HOST_ID


def inline_only_registry(site_name: str) -> HostRegistry:
    """An in-memory registry holding this process's inline host with the
    site's declared profile (a service built without the Postgres one)."""
    from umrs.hosts.janitor import site_inline_profile

    registry = HostRegistry(None, venue=site_name)
    registry.register(
        INLINE_HOST_ID,
        launch_mode="inline",
        roles=("session",),
        **site_inline_profile(),
    )
    return registry


# Worker-reported runtime fields an admin view leaves out: the live
# assistant text and tool lines are the user's conversation, not control data.
_ADMIN_HIDDEN_RUNTIME = ("partial", "tool_activity")
# Phases whose ``detail`` may carry conversation content (ADR-099 D-8): an
# ask_user question, or an approval card's description (the call's
# arguments: a shell command, python code, the question again). An admin
# sees the phase, never the detail — whatever a worker sends.
_ADMIN_HIDDEN_DETAIL_PHASES = ("awaiting_user", "awaiting_approval")


def admin_view(out: dict[str, Any], host: str = SESSION_HOST) -> dict[str, Any]:
    """An owner-shaped session dict made fit for an admin (host + no content)."""
    runtime = {
        k: v for k, v in (out.get("runtime") or {}).items() if k not in _ADMIN_HIDDEN_RUNTIME
    }
    if runtime.get("phase") in _ADMIN_HIDDEN_DETAIL_PHASES and "detail" in runtime:
        runtime["detail"] = ""
    return {**out, "runtime": runtime, "host": host}


def _audit_owner_verb(event: str, owner: str, session_id: str, actor: str, actor_id: str) -> None:
    """Audit a pause/resume with who did it: the owner, or an admin
    (``actor_id`` set and not the owner; RS-0 P-4, 2026-11-24)."""
    who = actor_id or owner
    cause = "owner" if who == owner else "admin"
    audit_venue(event, actor=who, session_id=session_id, owner=owner, cause=cause, by=actor)


def _admin_row(row: VenueSessionRow, project: str) -> dict[str, Any]:
    shown = {**row.to_dict(), "user_id": row.user_id, "project": project}
    return admin_view(shown, row.host_id)


def _idempotency_key(session_id: str) -> str:
    """``fs:<session_id>:<8 hex>`` — a fresh key per start (a session may be
    restarted after stop/failure), always within the column width. The live
    receipt of 2026-09-21 hit ``value too long for type character varying(64)``
    with the earlier ``frontend_session:<uuid>:<12 hex>`` (66 chars)."""
    key = f"fs:{session_id}:{uuid.uuid4().hex[:8]}"
    return key[:IDEMPOTENCY_KEY_MAX]


def _validated_refs(source_refs: list[str]) -> list[str]:
    refs = [r.strip() for r in source_refs if r and r.strip()]
    if not refs:
        raise VenueError("bad_request", "source_refs must name at least one pushed source")
    if len(refs) > MAX_SOURCE_REFS:
        raise VenueError("bad_request", f"at most {MAX_SOURCE_REFS} sources per session")
    return refs


def _validated_default(refs: list[str], default_source: str) -> str:
    default_name = (default_source or refs[0]).strip()
    if default_name not in refs:
        raise VenueError("bad_request", "default_source must be one of source_refs")
    return default_name


def _shaped_by(policy: dict[str, Any]) -> dict[str, str]:
    """The policy fields a rule or the choice set (the audit's origin; the
    full map, defaults included, is on the session row)."""
    return {k: v for k, v in policy.get("origin", {}).items() if v != "default"}


_web_choice = web_choice  # core since U3 S1 item 5


def _session_spec(
    *,
    session_id: str,
    owner: str,
    ids: tuple[str, ...],
    names: tuple[str, ...],
    default_id: str,
    default_name: str,
    policy: dict[str, Any],
    project: str,
    site: str,
    subnet: str,
) -> dict[str, Any]:
    """The ``frontend_session`` job spec (validated again by the backend).

    ``web_policy``/``web_allow_domains`` are the resolved choice squid
    enforces; ``policy`` is the whole resolved session policy (ADR-099)."""
    return {
        "session_id": session_id,
        "owner": owner,
        "source_ids": list(ids),
        "source_names": list(names),
        "default_source_id": default_id,
        "default_source_name": default_name,
        "web_policy": policy["web"]["mode"],
        "web_allow_domains": list(policy["web"]["domains"]),
        "project": project,
        "venue": site,
        "subnet_hint": subnet,
        "policy": policy,
    }


def _runtime_report(
    phase: str,
    turn_seq: int,
    partial: str,
    detail: str,
    *,
    tool_activity: list[str] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "phase": (phase or "idle")[:32],
        "turn_seq": int(turn_seq or 0),
        "partial": (partial or "")[-4000:],
        "detail": (detail or "")[:400],
    }
    if tool_activity:
        # Honest absence: the key lands only when the worker really sent
        # lines; bounded here too (never trust the wire's own caps).
        report["tool_activity"] = [str(line)[:200] for line in tool_activity[:24]]
    return report


def _expires_iso(lease: Any) -> str | None:
    if lease is None or not lease.expires_at:
        return None
    return lease.expires_at.isoformat()
