"""Trigger-time endpoint ensure (ADR-109 D-4, per-step endpoint policy).

When a workflow run starts, every step that will route through the registry
(``requires`` / ``model_type`` / ``model``, no ``api_base`` of its own) gets
its endpoint started now, so the step waits for it (bounded, see
:func:`umrs.server.step_router.resolve_waiting`) instead of failing with "no
matching active endpoint".

Targets are keyed by ``(model, variant)``: steps sharing one share one
endpoint, and their ``endpoint`` blocks merge
(:func:`umrs_protocol.endpoint_policy.merge_policies`: the longest serve,
``keep: window`` if any asks for it). A caller may pass the policy per key
(``policies``; the whole-run merge) and the trigger's overrides
(``endpoint_overrides``: ``serve_sec`` replaces serve, ``keep: window``
forces window).

For each target with registry candidates but no live or starting endpoint
the run's user may use (own project, or shared with them: ADR-078) of the
key's variant and with at least the wanted window left:

* a service model (a ``svc-*`` role alias, or a model whose roster entry
  carries a ``service`` block) -> the relay starts one replica
  (:func:`umrs.server.endpoint_relay.ensure_service_replica`); it stays the
  one owner of service lifetime (ADR-106 D-3): serve and keep do not apply
  (``policy_applied: false``) and the row is never tagged;
* any other registered model -> ``provision_endpoint`` as the triggering
  user, user tier, ``wait=False``, a finite ``serve_sec``
  (:func:`umrs.orchestrator.serve_window.run_endpoint_serve`), marked
  run-started (its walltime is the window plus headroom), ``access:
  [project:<run project>]``; for the user's own user-scope model ``access:
  []`` instead, so the endpoint stays owner-only (ADR-122 D-4: the run's
  steps reach it as the triggering user, and only the owner widens). The
  handler's own checks (model scope, quota, user gate, failure cap, recipe
  policy) decide; nothing here widens them.

A variant the site's roster does not serve is refused here (outcome
``refused``), never provisioned. ``metadata.started_by_run`` names the run
that started a row, and only a row this call provably started: a user-tier
answer ``provisioned`` (not a dedupe ``reused``) whose row the user owns and
that was created after the call began. Plans are made and executed under one
process lock and re-read the registry, so two triggers never start two
endpoints for one key (the second sees the first's PROVISIONING row). A step
pinning nothing, with several candidate models, starts nothing (the choice
is the author's).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from umrs_protocol.endpoint_policy import (
    ENDPOINT_OVERRIDES_KEY,
    EndpointPolicy,
    merge_policies,
    parse_endpoint_policy,
)

from umrs.orchestrator.run_release_store import (
    STARTED_BY_RUN_KEY as _STARTED_BY_RUN_KEY,
)
from umrs.pipeline_sdk.workflow import StepSpec
from umrs.server.main_loop import run_on_main_loop
from umrs.server.step_router import StepRouter

logger = logging.getLogger(__name__)

#: Endpoint metadata naming the run whose trigger started the endpoint
#: (re-exported; the run-release store owns the name).
STARTED_BY_RUN_KEY = _STARTED_BY_RUN_KEY

#: ``record.results`` key listing what the run's ensure started (or refused).
ENSURE_RESULTS_KEY = "_endpoint_ensure"

#: One ensure at a time in this process: plan + provision under the lock, so
#: a concurrent trigger sees the row the first one registered.
_ENSURE_LOCK = threading.Lock()

#: ``(model, variant)``: one endpoint per key.
Key = tuple[str, "str | None"]


@dataclass(frozen=True)
class EnsureTarget:
    """One endpoint to start: *model* is a registry model or a role alias.

    *steps* are every consumer step of the key; *refusal* is a plan-time
    refusal (a variant this site does not serve): nothing is started."""

    steps: tuple[str, ...]
    model: str
    variant: str | None = None
    service_alias: bool = False
    policy: EndpointPolicy = field(default_factory=EndpointPolicy)
    refusal: str | None = None

    @property
    def key(self) -> Key:
        return (self.model, self.variant)

    @property
    def step(self) -> str:
        """The first consumer (the name older result readers expect)."""
        return self.steps[0]


def step_policy(spec: Mapping[str, Any]) -> EndpointPolicy:
    """The step's ``endpoint`` block, else the defaults. A malformed block
    (an upload refuses it; an older registration may still carry one) logs
    and counts as no block."""
    try:
        policy = parse_endpoint_policy(spec.get("endpoint"), str(spec.get("name")))
    except ValueError as exc:
        logger.warning("ensure: %s; using the default endpoint policy", exc)
        return EndpointPolicy()
    return policy or EndpointPolicy()


def _routed_step(spec: dict[str, Any]) -> StepSpec | None:
    """The step when the router will resolve it through the registry."""
    if spec.get("gate") or spec.get("manual_gate"):
        return None
    if (spec.get("config") or {}).get("api_base"):
        return None  # the author pinned the upstream (explicit_config)
    step = _step_without_block(spec)
    if step is None:
        return None
    return step if (step.requires or step.model_type or step.model) else None


#: Public name (ADR-123 slice 2 interest leases use the same rule).
routed_step = _routed_step


def consumer_key(
    spec: dict[str, Any], router: StepRouter
) -> tuple[Key, tuple[str, ...], bool] | None:
    """``(key, candidate names, routed)`` of a step that consumes a registry
    endpoint, else None (ADR-123 slice 3: the run's endpoint plan).

    The key is the one :func:`plan_ensure` starts the step's endpoint
    under: ``(model, variant)``, the model as :func:`_target_model` picks it
    (a step that pins nothing among several candidates gets the candidate
    names joined: the plan tracks it, the ensure starts nothing for it).
    *routed* is False for a ``model``-only step (O9: no lease, no catch-up)."""
    step = _routed_step(spec)
    if step is None:
        return None
    names = [
        str(c.get("name")) for c in router.registry_candidates(step) if c.get("name")
    ]
    if not names:
        return None
    chosen = _target_model(step, names, router)
    model = chosen[0] if chosen else "|".join(names)
    routed = bool(step.requires or step.model_type)
    return (model, step_policy(spec).variant), tuple(names), routed


def _step_without_block(spec: dict[str, Any]) -> StepSpec | None:
    """The step's spec; its ``endpoint`` block is read by :func:`step_policy`
    (a malformed one must not drop the step's endpoint)."""
    try:
        return StepSpec.from_dict({k: v for k, v in spec.items() if k != "endpoint"})
    except Exception:  # noqa: BLE001 - the runner reports a malformed step
        return None


def _target_model(
    step: StepSpec, names: list[str], router: StepRouter
) -> tuple[str, bool] | None:
    """``(model, is_alias)`` to start, or None when the choice is not the
    step's: a pinned model (or role alias) among the candidates, else the
    only candidate of a step that pinned nothing."""
    pinned = router.pinned_names(step)
    if step.model and any(name in pinned for name in names):
        return step.model, step.model not in names  # not a candidate: an alias
    if not step.model and len(names) == 1:
        return names[0], False
    return None


def _variant_refusal(model: str, variant: str | None) -> str | None:
    """Why a key cannot start: a variant the site's roster does not serve.
    No roster published: a variant is only a label, never refused."""
    if variant is None:
        return None
    from umrs.orchestrator import provision_roster

    served = provision_roster.roster_variants()
    if served is None or (model, variant) in served:
        return None
    return f"unknown variant {variant!r} of {model} on this site"


#: A row that has used less than this share of the wanted window still
#: serves the step: compared with the whole window, a row started by the
#: previous trigger (seconds or minutes ago) never counted, and every
#: trigger started another GPU job.
REUSE_SLACK_FRACTION = 0.1


def _wanted_remaining_sec(policy: EndpointPolicy) -> int:
    """The window an existing row must still have to serve the step.

    The window a new row would get (the step's ``serve`` clamped to the
    site ceiling, :func:`_run_serve`; unclamped, no row could ever have a
    ``serve`` above the ceiling left), less :data:`REUSE_SLACK_FRACTION`
    of it. 0 when the step names no ``serve``."""
    if not policy.serve_sec:
        return 0
    wanted = _run_serve(policy)[0]
    return wanted - int(wanted * REUSE_SLACK_FRACTION)


def _target_for(
    step: StepSpec, policy: EndpointPolicy, router: StepRouter, project_id: str
) -> EnsureTarget | None:
    names = [
        str(c.get("name")) for c in router.registry_candidates(step) if c.get("name")
    ]
    if not names or router.has_usable_endpoint(
        names,
        project_id,
        variant=policy.variant,
        min_remaining_sec=_wanted_remaining_sec(policy),
    ):
        return None
    chosen = _target_model(step, names, router)
    if chosen is None:
        logger.info(
            "ensure: step %s names no single model of %d candidates; nothing started",
            step.name,
            len(names),
        )
        return None
    model, alias = chosen
    return EnsureTarget(
        steps=(step.name,),
        model=model,
        variant=policy.variant,
        service_alias=alias,
        policy=policy,
        refusal=_variant_refusal(model, policy.variant),
    )


def apply_overrides(
    policy: EndpointPolicy, overrides: Mapping[str, Any] | None
) -> EndpointPolicy:
    """The trigger's overrides on a policy: ``serve_sec`` replaces serve,
    ``keep: window`` forces window (``--serve-for`` / ``--keep-endpoints``)."""
    if not overrides:
        return policy
    serve = overrides.get("serve_sec")
    keep = "window" if overrides.get("keep") == "window" else policy.keep
    return replace(
        policy, serve_sec=int(serve) if serve else policy.serve_sec, keep=keep
    )


def run_overrides(params: Mapping[str, Any] | None) -> dict[str, Any]:
    """The run's ``endpoint_overrides`` parameter ({} when absent or not an object)."""
    raw = (params or {}).get(ENDPOINT_OVERRIDES_KEY)
    return dict(raw) if isinstance(raw, Mapping) else {}


def _spec_target(
    spec: dict[str, Any],
    router: StepRouter,
    project_id: str,
    overrides: Mapping[str, Any] | None,
) -> EnsureTarget | None:
    step = _routed_step(spec)
    if step is None:
        return None
    policy = apply_overrides(step_policy(spec), overrides)
    return _target_for(step, policy, router, project_id)


def _merge_target(
    targets: dict[Key, EnsureTarget],
    target: EnsureTarget,
    policies: Mapping[Key, EndpointPolicy] | None,
) -> None:
    """Add *target* under its key: a second consumer joins the first's
    steps and merges its policy, unless *policies* names the key's policy."""
    given = (policies or {}).get(target.key)
    prior = targets.get(target.key)
    if prior is None:
        targets[target.key] = replace(target, policy=given or target.policy)
        return
    merged = given or merge_policies(prior.policy, target.policy)
    targets[target.key] = replace(
        prior, steps=prior.steps + target.steps, policy=merged
    )


def plan_ensure(
    steps_spec: Iterable[dict[str, Any]],
    router: StepRouter,
    project_id: str,
    *,
    policies: Mapping[Key, EndpointPolicy] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> list[EnsureTarget]:
    """The endpoints to start for these steps, one per ``(model, variant)``."""
    targets: dict[Key, EnsureTarget] = {}
    for spec in steps_spec:
        target = _spec_target(spec, router, project_id, overrides)
        if target is not None:
            _merge_target(targets, target, policies)
    return [
        replace(t, policy=apply_overrides(t.policy, overrides))
        for t in targets.values()
    ]


def _utc_now() -> datetime:
    """Naive UTC, as the registry keeps ``created_at``."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _ours(result: Mapping[str, Any], row: Any, user_id: str, since: datetime) -> bool:
    """A row this call started: a user-tier submit (not a dedupe answer, not
    a service replica) of a row the user owns, created after *since*."""
    from umrs.orchestrator.endpoint_access import endpoint_owner_id

    return (
        result.get("via") == "user"
        and result.get("outcome") == "provisioned"
        and row is not None
        and endpoint_owner_id(row) == user_id
        and row.created_at >= since
    )


def _record_run_release(
    registry: Any, row: Any, keep: str, run: Mapping[str, str]
) -> None:
    """ADR-123 slice 2: a ``keep: run`` row gets its release row (state
    ``run``) and the run's lease on it, keyed by the physical job, in ONE
    store call: a janitor pass between two calls would find a release row
    with no lease and stop the row the run just started. The store, not the
    ``started_by_run`` tag, is the authority to release; a store error
    leaves the row unreleased (its finite window still ends it)."""
    from umrs.orchestrator.run_release_store import physical_job_id

    job = physical_job_id(row)
    try:
        registry.run_release.mark_run_started(
            job,
            run["execution_id"],
            run["token"],
            run["user_id"],
            run["project_id"],
            keep,
            lease=True,
        )
    except Exception as exc:  # noqa: BLE001 - never fail the run on bookkeeping
        logger.warning("ensure: release state of %s not recorded: %s", job, exc)


def _lease_answer_row(
    registry: Any, row: Any, job_id: str, run: Mapping[str, str]
) -> None:
    """Lease a row the ensure answered with but did not start (a dedupe
    answer: another run's in-flight row), so that run's end does not stop
    the row this run waits for. ``untracked`` (no release row) writes
    nothing; a store error is logged only."""
    from umrs.orchestrator.run_release_store import physical_job_id

    job = physical_job_id(row) if row is not None else str(job_id)
    try:
        registry.run_release.add_lease(
            job, run["execution_id"], run["token"], run["project_id"]
        )
    except Exception as exc:  # noqa: BLE001 - never fail the run on bookkeeping
        logger.warning("ensure: lease on %s not recorded: %s", job, exc)


def _tag_started_by_run(
    result: Mapping[str, Any], *, run: Mapping[str, str], since: datetime
) -> None:
    """Record the run on a row it started (never over an earlier record):
    the display tag, and the release state its ``keep`` asks for. Any other
    answered row gets this run's lease (a no-op where nothing releases it)."""
    job_id = result.get("job_id")
    if not job_id:
        return
    from umrs.orchestrator.endpoint_registry import get_registry

    registry = get_registry()
    row = registry.get_by_job_id(job_id)
    if not _ours(result, row, run["user_id"], since) or STARTED_BY_RUN_KEY in (
        row.metadata or {}
    ):
        _lease_answer_row(registry, row, job_id, run)
        return
    registry.update_metadata(job_id, {STARTED_BY_RUN_KEY: run["execution_id"]})
    _record_run_release(registry, row, str(result.get("keep") or ""), run)


#: Statuses of a row that holds (or is about to hold) GPUs.
_LIVE_STATUSES = frozenset(
    {"pending", "provisioning", "starting", "ready", "degraded", "draining"}
)


def _live_run_started_jobs(user_id: str) -> set[str]:
    """The physical jobs of the user's live run-started rows (a co-served
    row shares its primary's job, so it is counted once)."""
    from umrs.orchestrator.endpoint_access import endpoint_owner_id
    from umrs.orchestrator.endpoint_registry import get_registry

    return {
        str(getattr(row, "backend_job_id", None) or row.job_id)
        for row in get_registry().list_all()
        if STARTED_BY_RUN_KEY in (row.metadata or {})
        and endpoint_owner_id(row) == user_id
        and str(getattr(row.status, "value", row.status)) in _LIVE_STATUSES
    }


def _per_user_cap_refusal(user_id: str) -> str | None:
    """Why the user may start no more run endpoints: the site's
    ``scheduler.run_endpoint_max_per_user`` (0 = no cap) of live
    run-started endpoints is reached. Service replicas never count."""
    from umrs.orchestrator.site_config import get_site_config

    cap = int(getattr(get_site_config().scheduler, "run_endpoint_max_per_user", 0) or 0)
    if cap <= 0:
        return None
    live = len(_live_run_started_jobs(user_id))
    if live < cap:
        return None
    return (
        f"per-user cap of {cap} run-started endpoints on this site reached "
        f"({live} live); stop one (r4 endpoint down) or wait for a window to end"
    )


def _run_access(model: str, *, project_id: str, user_id: str) -> list[str]:
    """The access list a run-started endpoint asks for.

    ``[project:<run project>]`` restates the project base of a project or
    system model. On the user's own user-scope model (owner base, ADR-122
    D-4) that entry would open a private model to every member without the
    owner asking, so the list is empty there: explicit, so no roster default
    applies either. A name that resolves to no entry here (store error) also
    gets the empty list: fail closed, never a widening on a guess.
    """
    from umrs.api.endpoints import _resolve_registered_model_entry

    entry = _resolve_registered_model_entry(model, user_id, project_id) or {}
    scope = str(entry.get("scope") or "")
    return [f"project:{project_id}"] if scope in ("project", "system") else []


def _outcome(answer: Mapping[str, Any]) -> str:
    """``provisioned`` for a new submit, ``reused`` for the 202 of a submit
    already in flight (``_dedupe_in_flight``), else the answer's status."""
    status = answer.get("status")
    if status == "provisioning":
        return "reused" if answer.get("reused") else "provisioned"
    return str(status or "failed")


async def _provision_user_tier(
    model: str,
    *,
    project_id: str,
    user_id: str,
    variant: str | None = None,
    serve_sec: int | None = None,
    run_started: bool = True,
) -> dict[str, Any]:
    """The ``r4 endpoint up`` handler as the triggering user (never admin).

    With a window (*serve_sec*, every run-started ensure) ``prefer_warm`` is
    off: the router already found no usable row with that window left, and a
    warm reuse would hand back the row it set aside. An in-flight row of the
    same key is still answered by the handler's dedupe (outcome ``reused``)."""
    from umrs.api.endpoints import ProvisionRequest, provision_endpoint
    from umrs.orchestrator.endpoint_registry import get_registry
    from umrs.server.endpoint_relay import provision_result

    request = ProvisionRequest(
        model=model,
        project_id=project_id,
        tier="user",
        ttl_sec=0,
        serve_sec=serve_sec,
        variant=variant,
        prefer_warm=serve_sec is None,
        access=_run_access(model, project_id=project_id, user_id=user_id),
        wait=False,
    )
    # Private: no HTTP body can set it (pydantic PrivateAttr).
    request._run_started = run_started
    result = await provision_endpoint(
        request=request,
        project_id=project_id,
        is_admin=False,
        requesting_user=user_id,
        registry=get_registry(),
    )
    answer = provision_result(result)
    outcome = _outcome(answer)
    return {
        "outcome": outcome,
        "model": model,
        "variant": variant,
        "job_id": answer.get("job_id")
        if answer.get("status") == "provisioning"
        else None,
        "error": answer.get("error"),
    }


def _policy_fields(target: EnsureTarget, applied: bool) -> dict[str, Any]:
    return {
        "steps": list(target.steps),
        "step": target.step,
        "variant": target.variant,
        "keep": target.policy.keep,
        "policy_applied": applied,
    }


def _run_serve(policy: EndpointPolicy) -> tuple[int, str]:
    """The finite window of a run-started row (site defaults and ceiling)."""
    from umrs.orchestrator.serve_window import run_endpoint_serve
    from umrs.orchestrator.site_config import get_site_config

    return run_endpoint_serve(policy.serve_sec, get_site_config().scheduler)


async def _ensure_target(
    target: EnsureTarget, *, project_id: str, user_id: str, execution_id: str
) -> dict[str, Any]:
    from umrs.orchestrator.endpoint_access import EndpointCaller
    from umrs.server.endpoint_relay import ensure_service_replica

    reason = f"run {execution_id} step {target.step}"
    caller = EndpointCaller(user_id=user_id, project_id=project_id)
    answer = await ensure_service_replica(target.model, reason=reason, caller=caller)
    if answer["outcome"] != "no_service":
        # ADR-106 D-3: the relay owns a replica's lifetime; serve/keep do not apply.
        return {"via": "service", **answer, **_policy_fields(target, False)}
    if target.service_alias:
        # A role alias no service entry carries: nothing to start (a user-tier
        # copy would bypass the replica controller, ADR-109 alternatives).
        return {"via": "none", **answer, **_policy_fields(target, False)}
    cap_refusal = _per_user_cap_refusal(user_id)
    if cap_refusal:
        logger.warning("ensure: %s for steps %s refused", cap_refusal, target.steps)
        return _refused(target, cap_refusal)
    serve_sec, note = _run_serve(target.policy)
    answer = await _provision_user_tier(
        target.model,
        project_id=project_id,
        user_id=user_id,
        variant=target.variant,
        serve_sec=serve_sec,
    )
    return {
        "via": "user",
        **answer,
        **_policy_fields(target, True),
        "serve_sec": serve_sec,
        "serve_note": note,
    }


def _refused(target: EnsureTarget, error: str) -> dict[str, Any]:
    return {
        "model": target.model,
        "via": "none",
        "outcome": "refused",
        "job_id": None,
        "error": error,
        **_policy_fields(target, False),
    }


def _run_one(
    target: EnsureTarget,
    *,
    project_id: str,
    user_id: str,
    execution_id: str,
    dispatch_token: str = "",
) -> dict[str, Any]:
    if target.refusal:
        logger.warning("ensure: %s for steps %s refused", target.refusal, target.steps)
        return _refused(target, target.refusal)
    since = _utc_now()
    try:
        # On the server's main loop, not a private one: the provision's
        # finalize task must outlive this call (umrs.server.main_loop).
        result = run_on_main_loop(
            _ensure_target(
                target,
                project_id=project_id,
                user_id=user_id,
                execution_id=execution_id,
            )
        )
    except Exception as exc:  # noqa: BLE001 - a refused start fails its step by name later
        logger.warning(
            "ensure: %s for steps %s refused: %s", target.model, target.steps, exc
        )
        return _refused(target, str(exc))
    run = {
        "project_id": project_id,
        "user_id": user_id,
        "execution_id": execution_id,
        "token": dispatch_token,
    }
    _tag_started_by_run(result, run=run, since=since)
    return result


def refusal_note(results: Any, step_name: str) -> str:
    """``"; endpoint for <model>[<variant>] was refused: <error>"`` when the
    run's ensure refused the endpoint *step_name* consumes, else "".

    The newest row naming the step decides: the run's plan appends a row
    per ensure, and a catch-up that started the endpoint after an earlier
    refusal must not leave the step's error naming that refusal."""
    rows = results if isinstance(results, list) else []
    row = next((r for r in reversed(rows) if step_name in (r.get("steps") or ())), None)
    if row is None or row.get("outcome") != "refused":
        return ""
    variant = f"[{row['variant']}]" if row.get("variant") else ""
    return f"; endpoint for {row.get('model')}{variant} was refused: {row.get('error')}"


def ensure_step_endpoints(
    steps_spec: Iterable[dict[str, Any]],
    *,
    router: StepRouter,
    project_id: str,
    user_id: str,
    execution_id: str,
    policies: Mapping[Key, EndpointPolicy] | None = None,
    overrides: Mapping[str, Any] | None = None,
    dispatch_token: str = "",
) -> list[dict[str, Any]]:
    """Start the endpoints these steps need; one result row per key.

    Runs in the run's own thread (never on the trigger path) and never waits
    for readiness: provisions submit and return. A row: ``steps``, ``model``,
    ``variant``, ``via``, ``outcome``, ``job_id``, ``error``, ``keep``,
    ``policy_applied`` and, for a user-tier start, ``serve_sec`` and
    ``serve_note``. A row the run provably started is tagged and, with
    ``keep: run``, gets its release row and the run's lease (dispatch
    *dispatch_token*) in the registry's run-release store.
    """
    steps = list(steps_spec)
    with _ENSURE_LOCK:
        targets = plan_ensure(
            steps, router, project_id, policies=policies, overrides=overrides
        )
        results = [
            _run_one(
                target,
                project_id=project_id,
                user_id=user_id,
                execution_id=execution_id,
                dispatch_token=dispatch_token,
            )
            for target in targets
        ]
    for row in results:
        logger.info("ensure for run %s: %s", execution_id, row)
    return results
