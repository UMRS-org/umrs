"""The endpoints a run would start, read before it runs (per-step endpoint
policy, 2026-12-05).

Two readers: the trigger echo (``endpoint_plan`` in the trigger answer, with
the trigger's ``endpoint_overrides`` applied and checked) and the plan quote
(``endpoints`` in ``POST .../plan``). Both list, per endpoint key, the steps
that consume it and the window, keep and start mode the run gives it. The
model is the one a step names; a step that routes by capability only shows
its ``model_type`` / ``requires``, since the router picks the model at run
time. Nothing here prices serving time (a known gap of the plan quote).

The trigger's overrides are checked here, before the run is accepted:

* the value must be ``{"serve_sec": int?, "keep": "window"?}`` (400);
* a run started by an agent session (``_origin_session_id``) may not carry
  them: ``workflows.endpoint_overrides_need_provision`` (403); the server
  knows no session's permission mode, so it refuses all of them;
* a ``serve_sec`` above the site's ceiling for run-started endpoints is
  refused, ``workflows.serve_for_above_ceiling`` (422), for a run that
  starts an endpoint (:func:`run_starts_endpoints`, and a routed step);
  elsewhere the override changes nothing and is not checked. An author's
  ``serve`` above it is clamped instead, with a note (authors cannot know a
  site's ceiling).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from umrs_protocol.endpoint_policy import (
    ENDPOINT_OVERRIDES_KEY,
    MAX_SERVE_SEC,
    EndpointPolicy,
    effective_start,
    is_gate_step,
    merge_policies,
)
from umrs_protocol.workflow_package import upstream_gate_map

_OVERRIDE_KEYS = frozenset({"serve_sec", "keep"})

BAD_OVERRIDES = "workflows.bad_request"
NEED_PROVISION = "workflows.endpoint_overrides_need_provision"
ABOVE_CEILING = "workflows.serve_for_above_ceiling"


class EndpointPlanRefused(ValueError):
    """A trigger refused for its endpoint overrides (``code``: the typed
    ``workflows.*`` error the HTTP route raises)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _scheduler() -> Any:
    from umrs.orchestrator.site_config import get_site_config

    return get_site_config().scheduler


def routed_steps(steps: Sequence[Any]) -> list[dict[str, Any]]:
    """The steps a run starts an endpoint for: they name a model, a model
    type or capability tags, are no gate and pin no ``api_base``."""
    return [step for step in steps if _routes(step)]


def _names_a_model(step: Mapping[str, Any]) -> bool:
    return bool(step.get("requires") or step.get("model_type") or step.get("model"))


def _routes(step: Any) -> bool:
    if not isinstance(step, dict) or not step.get("name") or is_gate_step(step):
        return False
    return _names_a_model(step) and not (step.get("config") or {}).get("api_base")


def _route(step: Mapping[str, Any]) -> dict[str, Any]:
    if step.get("model"):
        return {"model": step["model"]}
    requires = step.get("requires")
    return {
        "model": None,
        "model_type": step.get("model_type"),
        "requires": sorted(map(str, requires)) if isinstance(requires, list) else [],
    }


def _key(step: Mapping[str, Any], policy: EndpointPolicy) -> tuple[str, str | None]:
    return (repr(sorted(_route(step).items())), policy.variant)


def _consumer(
    rows: dict[tuple, dict[str, Any]],
    step: Mapping[str, Any],
    policy: EndpointPolicy,
    gated: bool,
) -> None:
    row = rows.setdefault(
        _key(step, policy), {**_route(step), "steps": [], "starts": {}}
    )
    row["policy"] = merge_policies(row["policy"], policy) if "policy" in row else policy
    row["steps"].append(str(step["name"]))
    row["starts"][str(step["name"])] = effective_start(policy, gated)


def _finish(row: dict[str, Any], sched: Any) -> dict[str, Any]:
    from umrs.orchestrator.serve_window import run_endpoint_serve

    policy: EndpointPolicy = row.pop("policy")
    serve_sec, note = run_endpoint_serve(policy.serve_sec, sched)
    first = row["steps"][0]
    return {
        **row,
        "variant": policy.variant,
        "serve_sec": serve_sec,
        "keep": policy.keep,
        "start": row["starts"][first],
        "note": note,
    }


def endpoint_listing(
    steps: Sequence[Any],
    *,
    overrides: Mapping[str, Any] | None = None,
    sched: Any = None,
) -> list[dict[str, Any]]:
    """One row per endpoint key: ``model`` (or ``model_type`` and
    ``requires``), ``variant``, ``serve_sec`` (the finite window the run
    gives it), ``keep``, ``start`` (its first consumer's) and ``starts`` (per
    consumer), ``steps`` and ``note`` (a clamp)."""
    from umrs.server.step_endpoint_ensure import apply_overrides, step_policy

    gates = upstream_gate_map([s for s in steps if isinstance(s, dict)])
    rows: dict[tuple, dict[str, Any]] = {}
    for step in routed_steps(steps):
        policy = apply_overrides(step_policy(step), overrides)
        _consumer(rows, step, policy, gates.get(str(step["name"]), False))
    sched = sched if sched is not None else _scheduler()
    return [_finish(row, sched) for row in rows.values()]


def _shape_problem(raw: Any) -> str | None:
    """Why *raw* is not ``{"serve_sec": int?, "keep": "window"?}``."""
    if not isinstance(raw, Mapping):
        return f"{ENDPOINT_OVERRIDES_KEY} must be an object"
    unknown = sorted(str(k) for k in raw if k not in _OVERRIDE_KEYS)
    if unknown:
        return f"{ENDPOINT_OVERRIDES_KEY} has unknown key(s) {', '.join(unknown)}"
    if not _serve_ok(raw.get("serve_sec")):
        return (
            f"{ENDPOINT_OVERRIDES_KEY}.serve_sec must be 1 .. {MAX_SERVE_SEC} seconds"
        )
    if raw.get("keep") not in (None, "window"):
        return f"{ENDPOINT_OVERRIDES_KEY}.keep may only be 'window'"
    return None


def _serve_ok(serve: Any) -> bool:
    """Absent, or whole seconds (not a bool) within the field's bound."""
    if serve is None:
        return True
    if isinstance(serve, bool) or not isinstance(serve, int):
        return False
    return 1 <= serve <= MAX_SERVE_SEC


def check_overrides(raw: Any, *, agent_session: bool) -> dict[str, Any]:
    """The trigger's overrides, shape and origin checked (see the module
    docstring); {} when the trigger carries none. Raises
    :class:`EndpointPlanRefused`. The ceiling is :func:`check_ceiling`'s."""
    if raw is None:
        return {}
    problem = _shape_problem(raw)
    if problem:
        raise EndpointPlanRefused(BAD_OVERRIDES, problem)
    if agent_session:
        raise EndpointPlanRefused(
            NEED_PROVISION,
            "an agent session may not set --serve-for / --keep-endpoints; "
            "trigger the run yourself to change how its endpoints are served",
        )
    return dict(raw)


def check_ceiling(overrides: Mapping[str, Any], sched: Any) -> None:
    """Refuse a ``serve_sec`` override above the site's ceiling for
    run-started endpoints (422). Checked only for a run that starts an
    endpoint: elsewhere the override changes nothing."""
    from umrs.orchestrator.serve_window import run_endpoint_ceiling_sec

    ceiling = run_endpoint_ceiling_sec(sched)
    if (overrides.get("serve_sec") or 0) > ceiling:
        raise EndpointPlanRefused(
            ABOVE_CEILING,
            f"--serve-for {overrides['serve_sec']} s is above this site's ceiling of "
            f"{ceiling} s for endpoints a run starts; ask for at most {ceiling} s",
        )


def ensure_enabled() -> bool:
    """``UMRS_STEP_ENDPOINT_ENSURE`` (default on): runs start their endpoints."""
    flag = os.getenv("UMRS_STEP_ENDPOINT_ENSURE", "true").lower()
    return flag not in ("0", "false", "no")


def run_starts_endpoints(
    *, client_id: str | None, verified_project: str | None, intent: Any
) -> bool:
    """Whether a run starts its steps' endpoints at all: a gateway-verified
    project and a caller, no signed intent or grant (ADR-112 B2), and
    :func:`ensure_enabled`. The run's prelaunch and the trigger echo both
    ask this, so the echo never lists endpoints the run will not start."""
    return bool(verified_project and client_id and not intent) and ensure_enabled()


def check_trigger_overrides(
    params: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    """The trigger's overrides, shape and origin checked, before anything
    else of the run is decided. Raises :class:`EndpointPlanRefused`."""
    return check_overrides(
        params.get(ENDPOINT_OVERRIDES_KEY),
        agent_session=bool(payload.get("_origin_session_id")),
    )


def trigger_endpoint_plan(
    workflow_json: Mapping[str, Any],
    params: Mapping[str, Any],
    payload: Mapping[str, Any],
    *,
    starts_endpoints: bool = True,
) -> dict[str, Any]:
    """The trigger answer's endpoint fields: ``endpoint_plan`` (when the run
    starts any endpoint) and ``endpoint_overrides_applied`` (when the
    trigger's overrides apply to one). Raises :class:`EndpointPlanRefused`.

    *starts_endpoints* is :func:`run_starts_endpoints` for the run. When
    False (an intent or grant run, an unverified project, ensure off) the
    echo is empty and an override's ceiling is not checked: the run starts
    nothing the override would change. Likewise for a workflow with no
    routed step."""
    overrides = check_trigger_overrides(params, payload)
    if not starts_endpoints:
        return {}
    sched = _scheduler()
    steps = workflow_json.get("steps")
    plan = endpoint_listing(
        steps if isinstance(steps, list) else [], overrides=overrides, sched=sched
    )
    if not plan:
        return {}
    check_ceiling(overrides, sched)
    echo: dict[str, Any] = {"endpoint_plan": plan}
    if overrides:
        echo["endpoint_overrides_applied"] = True
    return echo
