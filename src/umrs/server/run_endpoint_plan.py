"""A run's endpoint plan: when each endpoint its steps need is started
(ADR-123 slice 3, start modes and per-step triggers).

Every step that consumes a registry endpoint (``requires`` / ``model_type``
/ ``model``, no pinned ``api_base``) is a CONSUMER of one key ``(model,
variant)``. Each consumer fires its key when its own start condition holds
(no merge of start modes, O6):

* ``at_trigger``: before wave 0 (gates do not matter);
* ``after_gate``: every gate upstream of the consumer has passed;
* ``before_step``: the wave holding the consumer's latest predecessor has
  started (no predecessor: before wave 0) and every upstream gate passed.

A step with no ``start`` takes ``after_gate`` when a gate (``gate`` or
``manual_gate``) sits upstream of it, else ``at_trigger``
(:func:`umrs_protocol.endpoint_policy.effective_start`). A rejected gate
fails its wave, so no wave after it starts and nothing downstream fires.
A ``model``-only step starts at trigger as before (O9): the router does not
route it through the registry, so it gets no lease and no catch-up.

A key fires once per run with its policy merged over ALL its consumers
(the longest serve, ``keep: window`` if any asks for it). A key the ensure
refused, or whose run-start interest lease was refused (a row being
released), stays UNFIRED: a consumer reaching execution fires it again
(catch-up, :meth:`EndpointPlan.before_execute`). The ensure is idempotent
(a usable row is never started twice); a service key's relay is asked at
most once per run.

Interest: at run start every usable row of every key is leased (deferred
keys too), and the plan remembers the physical jobs per key, plus the job
each consumer was routed to. When the last consumer of every key mapped to
a physical job is done, the run's lease on it is dropped (the janitor may
then stop it), unless a consumer still executing was routed to it (or has
not settled its routing yet): routing leases a row under the same holder,
so the drop waits for that consumer's end. The run's end drops the rest
(``release_run_endpoints``).

A catch-up waits for an ensure of its key already in flight (a sibling
consumer's catch-up) before its step routes. An ``unleased`` mark is taken
at run start: for a key fired only after a gate it may be stale by then,
which costs one extra (idempotent) ensure call at catch-up.

The plan lives in a process-local map keyed ``(execution_id,
dispatch_token)``; the runner registers it in ``_prepare_run`` and clears it
in its ``finally``. Every public method never raises: endpoint bookkeeping
never fails a run (the steps still route, and fail, by name).
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from umrs_protocol.endpoint_policy import (
    EndpointPolicy,
    effective_start,
    is_gate_step,
    merge_policies,
)

logger = logging.getLogger(__name__)

#: ``(model, variant)``: one endpoint per key.
Key = tuple[str, "str | None"]

#: Runner-private key of a canonical step spec: its dependency closure.
UPSTREAM_SPEC_KEY = "__upstream_steps__"

#: ``record.results`` key listing what the run's ensure started (or refused).
ENSURE_RESULTS_KEY = "_endpoint_ensure"

#: Ensure outcomes that leave a key unfired (catch-up asks again).
_UNFIRED_OUTCOMES = frozenset({"refused", "failed"})

#: A user-tier start's outcomes that leave a usable (or starting) row: any
#: other status the provision answers with (``error``, ``stopping``, ...)
#: leaves the key unfired too.
_USER_STARTED_OUTCOMES = frozenset({"provisioned", "reused", "ready"})


def _unfired(row: Mapping[str, Any]) -> bool:
    """The ensure did not leave this row's key usable (a service relay's
    answer never counts: it is asked once per run)."""
    via, outcome = row.get("via"), row.get("outcome")
    if via == "service":
        return False
    if outcome in _UNFIRED_OUTCOMES:
        return True
    return via == "user" and outcome not in _USER_STARTED_OUTCOMES


#: Lease answer of a row being released (``run_release_store.LEASE_RELEASING``).
_RELEASING = "releasing"


@dataclass(frozen=True)
class Consumer:
    """One step that consumes a key, with its own start condition."""

    name: str
    key: Key
    names: tuple[str, ...]
    routed: bool
    start: str
    gates: frozenset[str]
    pred_wave: int | None
    policy: EndpointPolicy


@dataclass(frozen=True)
class PlanHooks:
    """What the plan calls out to (the handler binds them to the run).

    *consumer_key*: ``(key, candidate names, routed)`` of a step, else None.
    *policy*: a step's parsed ``endpoint`` block. *ensure*: start the
    endpoints of these specs with these per-key policies (result rows).
    *interest*: lease every usable row of ``(names, variant)``
    (``physical job -> answer``). *drop*: drop the run's lease on a
    physical job. *physical*: a row id's physical job. *routed_job*: the
    physical job a step was routed to (None if none). *report*: append
    ensure result rows to the run's record."""

    consumer_key: Callable[[dict[str, Any]], Any]
    policy: Callable[[Mapping[str, Any]], EndpointPolicy]
    ensure: Callable[
        [list[dict[str, Any]], dict[Key, EndpointPolicy]], list[dict[str, Any]]
    ]
    interest: Callable[[tuple[str, ...], str | None], dict[str, str]]
    drop: Callable[[str], None]
    physical: Callable[[str], str]
    routed_job: Callable[[str], str | None]
    report: Callable[[list[dict[str, Any]]], None]


def _never_raises(method: Callable[..., None]) -> Callable[..., None]:
    """Endpoint bookkeeping never fails a run: log and go on."""

    @functools.wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> None:
        try:
            method(self, *args, **kwargs)
        except Exception:
            logger.exception(
                "endpoint plan of %s: %s failed", self.execution_id, method.__name__
            )

    return guarded


class _NullPlan:
    """No endpoints to start (the factory declined): every hook is a no-op,
    and no ensure is ever called."""

    execution_id = ""

    def initial(self) -> None:
        return None

    def wave_starting(self, _wave: int) -> None:
        return None

    def before_execute(self, _spec: Mapping[str, Any]) -> None:
        return None

    def step_done(self, _name: str, _err: str | None, _is_gate: bool) -> None:
        return None

    def step_states(self) -> dict[str, dict[str, Any]]:
        return {}


class _LegacyPlan(_NullPlan):
    """A ``prelaunch(record)`` callable (``run_workflow_record(prelaunch=)``):
    it runs once, at :meth:`initial`."""

    def __init__(self, prelaunch: Callable[[Any], None], record: Any) -> None:
        self._prelaunch = prelaunch
        self._record = record
        self.execution_id = str(getattr(record, "execution_id", "") or "")

    @_never_raises
    def initial(self) -> None:
        self._prelaunch(self._record)


def _wave_index(levels: Iterable[Iterable[Mapping[str, Any]]]) -> dict[str, int]:
    return {
        str(spec.get("name")): index
        for index, level in enumerate(levels)
        for spec in level
    }


def _upstream_facts(
    spec: Mapping[str, Any],
    by_name: Mapping[str, Mapping[str, Any]],
    wave_of: Mapping[str, int],
) -> tuple[frozenset[str], int | None]:
    """The gates upstream of a step (either spelling) and the wave of its
    latest predecessor (None: no predecessor), from its dependency closure
    (the runner's linear fallback included)."""
    upstream = [str(u) for u in spec.get(UPSTREAM_SPEC_KEY) or ()]
    gates = frozenset(u for u in upstream if is_gate_step(by_name.get(u) or {}))
    waves = [wave_of[u] for u in upstream if u in wave_of]
    return gates, (max(waves) if waves else None)


class EndpointPlan:
    """The run's per-key endpoint state (see the module docstring)."""

    def __init__(
        self,
        specs: Iterable[Mapping[str, Any]],
        levels: Iterable[Iterable[Mapping[str, Any]]],
        *,
        hooks: PlanHooks,
        execution_id: str = "",
        token: str = "",
    ) -> None:
        self.hooks = hooks
        self.execution_id = execution_id
        self.token = token
        self.lock = threading.Lock()
        #: Notified when an ensure settles (a catch-up waits on it).
        self.settled = threading.Condition(self.lock)
        self.specs = [dict(spec) for spec in specs]
        self.consumers: dict[str, Consumer] = {}
        self.policy_of: dict[Key, EndpointPolicy] = {}
        self.remaining: dict[Key, int] = {}
        self.phys_of: dict[Key, set[str]] = {}
        self.passed_gates: set[str] = set()
        self.started_waves: set[int] = set()
        self.attempted: set[Key] = set()
        self.fired: set[Key] = set()
        self.pending: set[Key] = set()
        self.unleased: set[Key] = set()
        self.refused: dict[Key, str] = {}
        self.executing: set[str] = set()
        self._derive(_wave_index(levels))

    # ── derived once from the canonical specs ──────────────────────────

    def _derive(self, wave_of: dict[str, int]) -> None:
        by_name = {str(spec.get("name")): spec for spec in self.specs}
        for spec in self.specs:
            consumer = self._consumer(spec, by_name, wave_of)
            if consumer is not None:
                self._add(consumer)

    def _consumer(
        self,
        spec: dict[str, Any],
        by_name: Mapping[str, Mapping[str, Any]],
        wave_of: Mapping[str, int],
    ) -> Consumer | None:
        found = self.hooks.consumer_key(spec)
        if found is None:
            return None
        key, names, routed = found
        gates, pred_wave = _upstream_facts(spec, by_name, wave_of)
        policy = self.hooks.policy(spec)
        # O9: a model-only step starts at trigger, whatever its block says.
        start = effective_start(policy, bool(gates)) if routed else "at_trigger"
        return Consumer(
            name=str(spec.get("name")),
            key=key,
            names=tuple(names),
            routed=routed,
            start=start,
            gates=gates,
            pred_wave=pred_wave,
            policy=policy,
        )

    def _add(self, consumer: Consumer) -> None:
        key = consumer.key
        self.consumers[consumer.name] = consumer
        prior = self.policy_of.get(key)
        self.policy_of[key] = (
            consumer.policy if prior is None else merge_policies(prior, consumer.policy)
        )
        self.remaining[key] = self.remaining.get(key, 0) + 1
        self.phys_of.setdefault(key, set())

    # ── conditions ─────────────────────────────────────────────────────

    def _ready(self, consumer: Consumer) -> bool:
        if consumer.start == "at_trigger":
            return True
        if not consumer.gates <= self.passed_gates:
            return False
        if consumer.start == "after_gate" or consumer.pred_wave is None:
            return True
        return consumer.pred_wave in self.started_waves

    def _ready_keys(self) -> list[Key]:
        """Keys never asked for that some consumer is now ready for."""
        with self.lock:
            keys = [
                c.key
                for c in self.consumers.values()
                if c.key not in self.attempted and self._ready(c)
            ]
        return list(dict.fromkeys(keys))

    # ── firing ─────────────────────────────────────────────────────────

    def _claim(self, keys: Iterable[Key], catch_up: bool) -> list[Key]:
        """The keys this call fires: not in flight; a trigger fires a key
        once, a catch-up fires a key not yet fired (refused, unleased).

        A catch-up first waits for an ensure of its key already in flight
        (another consumer's catch-up): routing before that ensure settles
        would find no row and fail the step while its endpoint starts."""
        wanted = list(dict.fromkeys(keys))
        with self.settled:
            if catch_up:
                self.settled.wait_for(lambda: self.pending.isdisjoint(wanted))
            done = self.fired if catch_up else self.attempted
            claimed = [k for k in wanted if k not in done | self.pending]
            self.attempted.update(claimed)
            self.pending.update(claimed)
        return claimed

    def _specs_of(self, keys: list[Key]) -> list[dict[str, Any]]:
        """Every consumer of *keys*: the ensure's result rows name them all."""
        names = {c.name for c in self.consumers.values() if c.key in keys}
        return [spec for spec in self.specs if spec.get("name") in names]

    def _fire(self, keys: Iterable[Key], *, catch_up: bool = False) -> None:
        """Ensure *keys* with their whole-run policies (outside the lock:
        the ensure takes its own process lock)."""
        claimed = self._claim(keys, catch_up)
        if not claimed:
            return
        rows: list[dict[str, Any]] | None = None
        try:
            rows = self.hooks.ensure(
                self._specs_of(claimed), {k: self.policy_of[k] for k in claimed}
            )
        except Exception:
            logger.exception("endpoint plan of %s: ensure failed", self.execution_id)
        self._settle(claimed, rows)

    def _settle(self, claimed: list[Key], rows: list[dict[str, Any]] | None) -> None:
        with self.settled:
            self.pending.difference_update(claimed)
            self.settled.notify_all()
            if rows is None:
                return
            self.hooks.report(rows)
            failed = self._absorb(rows)
            for key in claimed:
                self._mark(key, failed)

    def _mark(self, key: Key, failed: set[Key]) -> None:
        """A key is fired unless the ensure refused it or its interest
        lease was refused (A5): then a consumer's catch-up asks again."""
        if key in failed:
            return
        if key in self.unleased:
            self.unleased.discard(key)
            return
        self.fired.add(key)
        self.refused.pop(key, None)

    def _absorb(self, rows: list[dict[str, Any]]) -> set[Key]:
        failed: set[Key] = set()
        for row in rows:
            key = (str(row.get("model")), row.get("variant"))
            if _unfired(row):
                self.refused[key] = str(row.get("error") or "")
                failed.add(key)
            elif row.get("via") == "user" and row.get("job_id"):
                self.phys_of.setdefault(key, set()).add(
                    self.hooks.physical(str(row["job_id"]))
                )
        return failed

    # ── interest ───────────────────────────────────────────────────────

    @_never_raises
    def _lease_interest(self) -> None:
        """Lease every usable row of every routed key (deferred keys too).
        A lease-store error still lets the run-start keys fire."""
        seen: set[Key] = set()
        for consumer in self.consumers.values():
            if not consumer.routed or consumer.key in seen:
                continue
            seen.add(consumer.key)
            self._absorb_interest(
                consumer.key, self.hooks.interest(consumer.names, consumer.key[1])
            )

    def _absorb_interest(self, key: Key, answers: Mapping[str, str]) -> None:
        with self.lock:
            for job, answer in answers.items():
                if answer == _RELEASING:
                    self.unleased.add(key)
                elif answer == "ok":
                    self.phys_of[key].add(job)

    # ── lease drops ────────────────────────────────────────────────────

    def _consumed(self, consumer: Consumer) -> None:
        """Count *consumer* done; drop the run's lease on every physical job
        nothing needs any more (see :meth:`_drop_idle`)."""
        job = self.hooks.routed_job(consumer.name) if consumer.routed else None
        with self.lock:
            self.executing.discard(consumer.name)
            if job:
                self.phys_of[consumer.key].add(job)
            self.remaining[consumer.key] -= 1
            self._drop_idle()

    def _busy_jobs(self) -> set[str] | None:
        """The jobs the consumers still executing were routed to; None when
        one has not settled its routing yet (it may land on any job)."""
        busy: set[str] = set()
        for name in self.executing:
            job = self.hooks.routed_job(name)
            if job is None:
                return None
            busy.add(job)
        return busy

    def _drop_idle(self) -> None:
        """Under the lock: drop the lease on every job whose keys have no
        consumer left and that no executing consumer was routed to (its
        routing lease has the run's holder, so a drop would remove it).
        A job held back is dropped at a later consumer's end, or at the
        run's end. The drop runs under the lock, so a consumer cannot start
        executing (and lease the job by routing) between check and drop."""
        busy = self._busy_jobs()
        if busy is None:
            return
        idle = {
            j
            for jobs in self.phys_of.values()
            for j in jobs
            if j not in busy and self._idle(j)
        }
        for jobs in self.phys_of.values():
            jobs.difference_update(idle)
        for job in sorted(idle):
            self.hooks.drop(job)

    def _idle(self, job: str) -> bool:
        """No key mapped to *job* (a co-served row's primary counts once)
        has a consumer left."""
        return all(
            self.remaining.get(key, 0) <= 0
            for key, jobs in self.phys_of.items()
            if job in jobs
        )

    # ── the runner's hooks ─────────────────────────────────────────────

    @_never_raises
    def initial(self) -> None:
        """Run start: interest leases for every key, then the keys whose
        consumers are ready (``at_trigger``, and ungated ``before_step``
        consumers with no predecessor)."""
        self.hooks.report([])
        self._lease_interest()
        self._fire(self._ready_keys())

    @_never_raises
    def wave_starting(self, wave: int) -> None:
        """Wave *wave* starts: ``before_step`` consumers whose predecessor
        sits in it (and whose gates passed) fire."""
        with self.lock:
            self.started_waves.add(wave)
        self._fire(self._ready_keys())

    @_never_raises
    def before_execute(self, spec: Mapping[str, Any]) -> None:
        """Catch-up: a routed consumer about to run fires its key if it is
        not fired yet (refused, unleased, or its trigger never came)."""
        consumer = self.consumers.get(str(spec.get("name")))
        if consumer is None or not consumer.routed:
            return
        with self.lock:
            self.executing.add(consumer.name)
        self._fire([consumer.key], catch_up=True)

    @_never_raises
    def step_done(self, name: str, err: str | None, is_gate: bool) -> None:
        """A passed gate fires the consumers waiting on it; a consumer done
        drops the run's lease on jobs no consumer needs any more."""
        if is_gate and err is None:
            with self.lock:
                self.passed_gates.add(name)
            self._fire(self._ready_keys())
        consumer = self.consumers.get(name)
        if consumer is not None:
            self._consumed(consumer)

    # ── read-only view (the run's serving status, slice 5) ─────────────

    def step_states(self) -> dict[str, dict[str, Any]]:
        """Per consumer step: its effective ``start``, whether its start
        condition holds (``ready``), whether its key was asked for
        (``attempted``) or is usable (``fired``), and the upstream gates
        not passed yet (``gates_pending``). Step names only: no key, no
        job, no policy."""
        with self.lock:
            return {
                c.name: {
                    "start": c.start,
                    "ready": self._ready(c),
                    "attempted": c.key in self.attempted,
                    "fired": c.key in self.fired,
                    "gates_pending": sorted(c.gates - self.passed_gates),
                }
                for c in self.consumers.values()
            }


# ── the process-local plan map ───────────────────────────────────────────

_PLANS: dict[tuple[str, str], Any] = {}
_PLANS_LOCK = threading.Lock()
_NULL = _NullPlan()

#: Tests only (E4): a running record with no plan registered is a bug.
STRICT_ENV = "UMRS_TEST_STRICT_PLAN"


def _plan_key(record: Any) -> tuple[str, str]:
    return (
        str(getattr(record, "execution_id", "") or ""),
        str(getattr(record, "dispatch_token", "") or ""),
    )


def register_plan(record: Any, plan: Any) -> None:
    with _PLANS_LOCK:
        _PLANS[_plan_key(record)] = plan


def plan_for(record: Any) -> Any:
    """The plan of *record*'s dispatch, else a no-op plan."""
    with _PLANS_LOCK:
        plan = _PLANS.get(_plan_key(record))
    if plan is not None:
        return plan
    strict = os.environ.get(STRICT_ENV) == "1"
    if strict and getattr(record, "status", None) == "running":
        raise AssertionError(f"no endpoint plan registered for {_plan_key(record)}")
    return _NULL


def plan_step_states(record: Any) -> dict[str, dict[str, Any]]:
    """:meth:`EndpointPlan.step_states` of *record*'s dispatch; {} when no
    plan is registered here (another process runs it, or it ended). Never
    raises (a status read must not fail on it, strict mode included)."""
    with _PLANS_LOCK:
        plan = _PLANS.get(_plan_key(record))
    reader = getattr(plan, "step_states", None)
    if not callable(reader):
        return {}
    try:
        return dict(reader())
    except Exception:
        logger.exception("endpoint plan states of %s unreadable", _plan_key(record))
        return {}


def forget_plan(record: Any) -> None:
    with _PLANS_LOCK:
        _PLANS.pop(_plan_key(record), None)


def _make_plan(
    factory: Callable[..., Any] | None,
    prelaunch: Callable[[Any], None] | None,
    record: Any,
    specs: list[dict[str, Any]],
    levels: list[list[dict[str, Any]]],
) -> Any:
    plan = None
    try:
        plan = factory(record, specs, levels) if factory is not None else None
    except Exception:
        logger.exception(
            "endpoint plan of %s not built", getattr(record, "execution_id", "?")
        )
    if plan is not None:
        return plan
    return _LegacyPlan(prelaunch, record) if prelaunch is not None else _NULL


def build_run_plan(
    hooks: tuple[Any, Any],
    record: Any,
    specs: list[dict[str, Any]],
    levels: list[list[dict[str, Any]]],
) -> Any:
    """The dispatch's plan, registered under ``(execution_id, token)``.

    *hooks* is ``(plan factory, legacy prelaunch)``: the factory
    (``factory(record, specs, levels)``) wins; a legacy ``prelaunch(record)``
    callable runs once at :meth:`initial`; neither: a no-op plan."""
    plan = _make_plan(hooks[0], hooks[1], record, specs, levels)
    register_plan(record, plan)
    return plan


def start_plan(plan: Any, record: Any) -> None:
    """``plan.initial()``; never raises (a legacy hook's error is logged)."""
    try:
        plan.initial()
    except Exception:
        logger.exception("prelaunch of %s failed", getattr(record, "execution_id", "?"))


# ── the handler's binding ────────────────────────────────────────────────


def _routed_job_of(record: Any, name: str) -> str | None:
    from umrs.server.run_endpoint_lease import physical_of

    routing = (getattr(record, "results", None) or {}).get("_routing") or {}
    job = (routing.get(name) or {}).get("endpoint_id")
    return physical_of(str(job)) if job else None


def _reporter(record: Any) -> Callable[[list[dict[str, Any]]], None]:
    """Append ensure rows to *record*'s results. The dispatch starts a
    fresh list: a re-dispatched record (its results back from the store)
    must not carry an earlier dispatch's refusals into its step errors."""
    record.results[ENSURE_RESULTS_KEY] = []

    def report(rows: list[dict[str, Any]]) -> None:
        record.results.setdefault(ENSURE_RESULTS_KEY, []).extend(rows)

    return report


def run_plan_hooks(
    record: Any,
    router: Any,
    *,
    project_id: str,
    user_id: str,
    overrides: Mapping[str, Any] | None,
) -> PlanHooks:
    """The production hooks of one dispatch: the registry router, the
    trigger-time ensure and the run-release store."""
    from umrs.server import run_endpoint_lease as lease
    from umrs.server import step_endpoint_ensure as ensure

    token = str(getattr(record, "dispatch_token", "") or "")
    return PlanHooks(
        consumer_key=lambda spec: ensure.consumer_key(spec, router),
        policy=ensure.step_policy,
        ensure=lambda specs, policies: ensure.ensure_step_endpoints(
            specs,
            router=router,
            project_id=project_id,
            user_id=user_id,
            execution_id=record.execution_id,
            policies=policies,
            overrides=overrides,
            dispatch_token=token,
        ),
        interest=lambda names, variant: lease.lease_key_interest(
            names, variant, router, project_id=project_id, record=record
        ),
        drop=lambda job: lease.drop_run_lease(job, record),
        physical=lease.physical_of,
        routed_job=lambda name: _routed_job_of(record, name),
        report=_reporter(record),
    )


def plan_from_steps(
    factory: Callable[..., Any], record: Any, steps: list[dict[str, Any]]
) -> Any:
    """A plan from a workflow's raw steps (the runner's own DAG levels), for
    a caller that holds no canonical specs (``_endpoint_prelaunch``)."""
    from umrs.server.workflow_runner import _build_levels

    levels, specs = _build_levels(list(steps))
    return factory(record, specs, levels)
