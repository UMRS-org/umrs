"""A workflow run's serving status: ``execution.serving`` (slice 5a).

The status routes (``GET /workflows/executions/{id}``, ZMQ
``WORKFLOW_STATUS``) add one allowlisted block, computed here, so clients
only format it (no client-side join against ``/endpoints``)::

    {"v": 1, "run_terminal": false,
     "endpoints": [{"key": "e1", "model": ..., "origin": ..., "visibility": ...,
                    ..., "steps": [...]}],
     "steps": {"segment": {"endpoint": "e1", "phase": "routed"}, ...}}

Three signals clients can tell apart: no ``serving`` key (an older
server), ``{"v": 1, "unavailable": <reason>}`` (the run record is not in
this process's memory, or the view failed), and an empty block (no step
serves a model: print nothing).

Sources, all the run's own:

* ``record.results["_serving_plan"]``: the serving steps, written once at
  prepare (:func:`record_serving_plan`) from the assembled step specs with
  the router's own candidate rule and the trigger's endpoint overrides;
* ``_routing`` (where each step was routed) and ``_endpoint_ensure`` (what
  the run's endpoint plan started or was refused), snapshotted first;
* the step's ``endpoint_wait`` facts (:class:`WaitFacts`), the live
  endpoint plan's per-step start state
  (:func:`umrs.server.run_endpoint_plan.plan_step_states`: ``deferred``),
  the live registry row (looked up by job id, once per call) and the
  run-release store (``keep`` / ``release``, ADR-123 slice 2).

Security: every row is built from an allowlist (never ``to_dict()``), and
what a row shows depends on what the RUN may see: the caller is the run's
own user in the run's own project, never admin, whoever reads the status.
``hidden``: the run may not use the row (no identifiers, no state);
``shared``: usable but not the run project's to manage (status and
remaining time only); ``full``: everything allowlisted. No host, port,
URL, backend job id, api base or access list ever appears.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from umrs_protocol.endpoint_policy import effective_start, is_gate_step

logger = logging.getLogger(__name__)

#: Version of the ``serving`` block.
SERVING_VERSION = 1

#: ``record.results`` keys (runner-private: the results routes strip them).
SERVING_PLAN_KEY = "_serving_plan"
ROUTING_KEY = "_routing"
ENSURE_KEY = "_endpoint_ensure"

#: ``StepProgress.extra`` key of a step's endpoint wait facts, per model.
WAIT_KEY = "endpoint_wait"

#: ``unavailable`` reasons.
RECORD_NOT_IN_MEMORY = "record_not_in_memory"
VIEW_ERROR = "error"

REGISTRY_VIA = "registry_capability"
ROUTING_ERROR_VIA = "routing_error"
#: ``_mark_wave_skipped``: the step never ran (an earlier wave failed).
SKIPPED_VIA = "skipped"
#: Routing entries that name no endpoint the step ran on.
_NOT_ROUTED = frozenset({ROUTING_ERROR_VIA, SKIPPED_VIA})

#: An ensure row's outcome -> the row's origin (``no_service`` is absent:
#: the relay serves no such model, the user tier applies). Unknown: planned.
ENSURE_ORIGIN: dict[str, str] = {
    "provisioned": "started",
    "present": "reused",
    "reused": "reused",
    "ready": "reused",
    "forbidden": "refused",
    "failed": "refused",
    "refused": "refused",
}

#: An error string is cut to this many characters (after cleaning).
ERROR_CAP = 160

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

#: Statuses of a row that still holds (or is about to hold) GPUs.
_LIVE_STATUSES = frozenset(
    {"pending", "provisioning", "starting", "ready", "degraded", "draining"}
)


def unavailable(reason: str) -> dict[str, Any]:
    return {"v": SERVING_VERSION, "unavailable": reason}


def job_only_serving() -> dict[str, Any]:
    """The block of a run known only from its durable job (the record left
    this process's memory): nothing to project from."""
    return unavailable(RECORD_NOT_IN_MEMORY)


def clean_text(value: Any, cap: int = ERROR_CAP) -> str:
    """Control characters (C0, C1, ESC, DEL) dropped, then capped."""
    return _CONTROL_RE.sub("", str(value))[:cap]


#: Where an endpoint lives, in the forms raw exception text writes it
#: (``error_message`` stores ``str(exc)``), in the order they are replaced:
#: a URL; a bracketed IPv6 address (port optional); an ``('addr', port)``
#: tuple (``OSError`` / asyncio connect errors); a ``node`` / ``host`` word
#: and the name after it (``on node gpu-n01``, ``host='10.2.3.4'``,
#: ``Cannot connect to host x:8000``); ``port=N``; a ``host:port`` pair; an
#: IPv4 literal; a bare IPv6 address. Over-redaction is the safe side.
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+"), "<redacted>"),
    (re.compile(r"\[[0-9A-Fa-f:.%]+\](?::\d+)?"), "<redacted>"),
    (re.compile(r"\(\s*(['\"])[^'\"]*\1\s*,\s*\d+[^)]*\)"), "(<redacted>)"),
    (
        re.compile(
            r"(?i)\b(nodes?|nodelist|hosts?|hostname)\b(\s*[=:]\s*|\s+)"
            r"['\"]?[A-Za-z0-9][\w.\-\[\],:%]*['\"]?"
        ),
        r"\1\2<redacted>",
    ),
    (re.compile(r"(?i)\bport\s*=\s*\d+"), "port=<redacted>"),
    (re.compile(r"\b[A-Za-z0-9][A-Za-z0-9.-]*:\d{2,5}\b"), "<redacted>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<redacted>"),
    (
        re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])"),
        "<redacted>",
    ),
)


def clean_error(value: Any) -> str:
    """An error for the view: every endpoint location (:data:`_REDACTIONS`)
    replaced by ``<redacted>``, then :func:`clean_text`."""
    text = _CONTROL_RE.sub("", str(value))
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return clean_text(text)


def _utc_now() -> datetime:
    """Naive UTC, as the registry keeps its timestamps."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _epoch(moment: datetime) -> float:
    return moment.replace(tzinfo=timezone.utc).timestamp()


# ── the plan: which steps serve a model (written at prepare) ─────────────


def _keep_source(spec: Mapping[str, Any], overrides: Mapping[str, Any]) -> str:
    """``trigger`` (``--keep-endpoints``), ``policy`` (the step's block names
    ``keep``) or ``default`` (:data:`umrs_protocol.endpoint_policy.DEFAULT_KEEP`)."""
    if overrides.get("keep") == "window":
        return "trigger"
    block = spec.get("endpoint")
    return "policy" if isinstance(block, Mapping) and "keep" in block else "default"


def _has_upstream_gate(
    spec: Mapping[str, Any], by_name: Mapping[str, Mapping[str, Any]]
) -> bool:
    from umrs.server.run_endpoint_plan import UPSTREAM_SPEC_KEY

    upstream = spec.get(UPSTREAM_SPEC_KEY) or ()
    return any(is_gate_step(by_name.get(str(u)) or {}) for u in upstream)


def _assembled(spec: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """The step as the runner routes it: its config with the trigger's
    params merged (the runner's own rule; reserved keys never merge)."""
    from umrs.server.workflow_runner import _assemble_step_config

    return {**spec, "config": _assemble_step_config(dict(spec), dict(params))}


def _plan_entry(
    spec: Mapping[str, Any],
    router: Any,
    by_name: Mapping[str, Mapping[str, Any]],
    params: Mapping[str, Any],
) -> dict[str, Any] | None:
    """A serving step's entry, else None (the ensure's own consumer rule:
    registry candidates, no pinned ``api_base``, not a gate)."""
    from umrs.server import step_endpoint_ensure as ensure

    found = ensure.consumer_key(_assembled(spec, params), router)
    if found is None:
        return None
    (_model, variant), _names, routed = found
    overrides = ensure.run_overrides(params)
    policy = ensure.apply_overrides(ensure.step_policy(spec), overrides)
    gated = _has_upstream_gate(spec, by_name)
    return {
        "model": spec.get("model") or None,
        "variant": variant,
        "requires": [str(tag) for tag in spec.get("requires") or ()],
        "model_type": spec.get("model_type"),
        "policy": {
            "serve_sec": policy.serve_sec,
            "start": effective_start(policy, gated) if routed else "at_trigger",
            "lead_sec": policy.lead_sec,
            "keep": policy.keep,
            "keep_source": _keep_source(spec, overrides),
        },
    }


def serving_plan(
    specs: Iterable[Mapping[str, Any]],
    router: Any,
    params: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """``{step: {model|None, variant, requires, model_type, policy}}`` of
    every step that serves a registry model, in plan (wave) order. A step
    with only ``requires`` / ``model_type`` has ``model: None`` (any model
    of that kind)."""
    listed = [dict(spec) for spec in specs]
    by_name = {str(spec.get("name")): spec for spec in listed}
    plan: dict[str, dict[str, Any]] = {}
    for spec in listed:
        entry = _plan_entry(spec, router, by_name, params or {})
        if entry is not None:
            plan[str(spec.get("name"))] = entry
    return plan


def record_serving_plan(
    record: Any, levels: Iterable[Iterable[Any]], router: Any
) -> None:
    """Write ``_serving_plan`` once (a re-dispatch keeps the first); never
    raises (the status then shows the routed steps only)."""
    if SERVING_PLAN_KEY in record.results:
        return
    try:
        specs = [spec for level in levels for spec in level]
        record.results[SERVING_PLAN_KEY] = serving_plan(specs, router, record.params)
    except Exception:
        logger.exception("serving plan of %s not recorded", record.execution_id)


# ── wait facts (the runner records them while a step waits) ──────────────


class WaitFacts:
    """A step's endpoint wait, in ``extra["endpoint_wait"][<model>]``:
    ``status``, ``since`` (epoch, first pending answer), ``gives_up_at``
    (epoch), then ``resolved`` or ``gave_up`` once the wait is over."""

    def __init__(self, record: Any, step_name: str) -> None:
        self.record = record
        self.step = step_name
        self.models: list[str] = []

    def on_pending(self, pending: Any, gives_up_at: float) -> None:
        if self.record is None:
            return
        model = str(pending.model)
        facts: dict[str, Any] = {
            "status": str(pending.status or "starting"),
            "gives_up_at": float(gives_up_at),
            "resolved": False,
            "gave_up": False,
        }
        if model not in self.models:
            self.models.append(model)
            facts["since"] = time.time()
        self.record.update_step_entry(self.step, WAIT_KEY, model, facts)

    def settle(self, *, gave_up: bool) -> None:
        for model in self.models:
            self.record.update_step_entry(
                self.step,
                WAIT_KEY,
                model,
                {"resolved": not gave_up, "gave_up": gave_up},
            )

    def track(self, call: Callable[[], Any]) -> Any:
        """``call()``; the wait is ``gave_up`` when it raises (timeout,
        cancel, a routing error), else ``resolved``."""
        try:
            result = call()
        except BaseException:
            self.settle(gave_up=True)
            raise
        self.settle(gave_up=False)
        return result


# ── origin and visibility ─────────────────────────────────────────────────


def _is_service_row(ep: Any) -> bool:
    from umrs.orchestrator.service_controller import DIGEST_KEY

    return bool((ep.metadata or {}).get(DIGEST_KEY))


def endpoint_origin(
    live: Any, execution_id: str, ensure_row: Mapping[str, Any] | None
) -> str:
    """``started`` (this run's row: tagged by its ensure, or a service
    replica its ensure had the relay start), ``reused`` or ``gone``."""
    from umrs.orchestrator.run_release_store import STARTED_BY_RUN_KEY

    if live is None:
        return "gone"
    if (live.metadata or {}).get(STARTED_BY_RUN_KEY) == execution_id:
        return "started"
    row = ensure_row or {}
    if row.get("via") == "service" and row.get("outcome") == "provisioned":
        return "started"
    return "reused"


def endpoint_visibility(ep: Any, caller: Any, run_project: str, run_user: str) -> str:
    """What the run may see of *ep*: ``hidden`` (it may not use it),
    ``full`` (its own project's row it may manage; never as admin), else
    ``shared``."""
    from umrs.orchestrator.endpoint_access import can_use, may_manage

    if not can_use(ep, caller):
        return "hidden"
    if (
        run_project
        and ep.project_id == run_project
        and may_manage(ep, user_id=run_user, is_admin=False)
    ):
        return "full"
    return "shared"


def _status(ep: Any) -> str:
    status = getattr(ep, "status", None)
    return str(getattr(status, "value", status) or "unknown").lower()


def _expires_in(ep: Any, now: datetime) -> int | None:
    expires_at = getattr(ep, "expires_at", None)
    if expires_at is None:
        return None
    return max(0, int((expires_at - now).total_seconds()))


def scoped_endpoint(ep: Any, visibility: str, now: datetime) -> dict[str, Any]:
    """The allowlisted fields of a live row for *visibility* (no key,
    origin, steps or keep: the caller adds them)."""
    from umrs.orchestrator.serve_window import window_fields

    if visibility == "hidden":
        return {}
    window = window_fields(ep, now)
    out: dict[str, Any] = {
        "model": ep.model,
        "variant": ep.variant,
        "status": _status(ep),
        "hard_deadline": window["hard_deadline"],
        "serve_remaining_sec": window["serve_remaining_sec"],
    }
    if visibility != "full":
        return out
    out["job_id"] = ep.job_id
    out["serve_ceiling_at"] = window["serve_ceiling_at"]
    if not window["hard_deadline"]:
        out["expires_in_sec"] = _expires_in(ep, now)
    if ep.error_message:
        out["error"] = clean_error(ep.error_message)
    return out


# ── keep and release ──────────────────────────────────────────────────────


def _policy_keep(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    if not policy:
        return {}
    return {"keep": policy.get("keep"), "keep_source": policy.get("keep_source")}


def _start_fields(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    """``start`` and, when the block names one, ``lead_sec``."""
    if not policy:
        return {}
    out: dict[str, Any] = {"start": policy.get("start")}
    if policy.get("lead_sec"):
        out["lead_sec"] = int(policy["lead_sec"])
    return out


def _release_word(state: str, leases: int, status: str) -> str | None:
    """``releasing`` (the janitor is stopping it), ``pending`` (a ``run``
    row nothing leases any more, still live: the janitor's next pass),
    else None. *leases* is the store's count over every project
    (``views``), while the janitor's claim waits only on leases from the
    row's own project: with another project's run still leasing it,
    ``pending`` is not shown though the row will be released (an
    under-report, never a false ``pending``)."""
    from umrs.orchestrator.run_release_store import RELEASING

    if state == RELEASING:
        return "releasing"
    if leases <= 0 and status in _LIVE_STATUSES:
        return "pending"
    return None


def keep_fields(
    ep: Any,
    view: tuple[str, int] | None,
    *,
    started: bool,
    policy: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """``keep`` / ``keep_source`` / ``release`` of a full row, from the
    run-release store (the authority, ADR-123 slice 2): ``kept`` -> keep
    ``window`` (a person kept it); ``run`` / ``releasing`` -> keep ``run``,
    from this run's policy if it started the row, else ``other_run``. No
    release row: this run's policy for a row it started (``keep: window``
    writes none), nothing for a row it reused. A service replica: keep
    ``service`` (the relay owns its lifetime; never released by a run)."""
    from umrs.orchestrator.run_release_store import KEPT

    if _is_service_row(ep):
        return {"keep": "service", "keep_source": "service"}
    if view is None:
        return _policy_keep(policy) if started else {}
    state, leases = view
    if state == KEPT:
        return {"keep": "window", "keep_source": "kept"}
    source = _policy_keep(policy).get("keep_source") if started else None
    out: dict[str, Any] = {"keep": "run", "keep_source": source or "other_run"}
    release = _release_word(state, leases, _status(ep))
    if release:
        out["release"] = release
    return out


# ── step phases ───────────────────────────────────────────────────────────


def _is_open(facts: Mapping[str, Any]) -> bool:
    """A wait that neither resolved nor gave up."""
    return not (facts.get("resolved") or facts.get("gave_up"))


def _gave_up(facts: Mapping[str, Any]) -> bool:
    return bool(facts.get("gave_up"))


def _current_wait(waits: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The step's wait that is still open, else one that gave up, else any."""
    facts = [dict(f) for f in (waits or {}).values() if isinstance(f, Mapping)]
    for wanted in (_is_open, _gave_up):
        picked = [f for f in facts if wanted(f)]
        if picked:
            return picked[-1]
    return facts[-1] if facts else None


def _waiting(facts: Mapping[str, Any], now_epoch: float) -> dict[str, Any]:
    wait: dict[str, Any] = {"status": clean_text(facts.get("status") or "starting")}
    if facts.get("since") is not None:
        wait["since"] = float(facts["since"])
    if facts.get("gives_up_at") is not None:
        wait["gives_up_in_sec"] = max(0, int(float(facts["gives_up_at"]) - now_epoch))
    return {"phase": "waiting", "wait": wait}


def _deferred(state: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``deferred`` when the run's plan has not asked for the step's
    endpoint because its start condition (``after_gate`` / ``before_step``)
    does not hold yet."""
    if not state or state.get("attempted") or state.get("ready"):
        return None
    return {
        "phase": "deferred",
        "start": state.get("start"),
        "waits_for": [str(g) for g in state.get("gates_pending") or ()],
    }


def step_phase(
    route: Mapping[str, Any] | None,
    waits: Mapping[str, Any] | None,
    *,
    terminal: bool,
    now_epoch: float,
    plan_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """First match: gave_up (the runner writes ``routing_error`` when the
    wait for its endpoint gives up: the wait facts tell the two apart),
    routing_error, not_run (skipped after an earlier failure), routed,
    then waiting, gave_up, not_run (the run ended first), deferred,
    planned."""
    via = (route or {}).get("resolved_via")
    if via == ROUTING_ERROR_VIA:
        gave_up = _gave_up(_current_wait(waits) or {})
        return {"phase": "gave_up" if gave_up else ROUTING_ERROR_VIA}
    if via == SKIPPED_VIA:
        return {"phase": "not_run"}
    if via:
        return {"phase": "routed"}
    return _unrouted_phase(waits, terminal, now_epoch, plan_state)


def _unrouted_phase(
    waits: Mapping[str, Any] | None,
    terminal: bool,
    now_epoch: float,
    plan_state: Mapping[str, Any] | None,
) -> dict[str, Any]:
    facts = _current_wait(waits) or {}
    if facts and not terminal and _is_open(facts):
        return _waiting(facts, now_epoch)
    if _gave_up(facts):
        return {"phase": "gave_up"}
    if terminal:
        return {"phase": "not_run"}
    return _deferred(plan_state) or {"phase": "planned"}


# ── the projection ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ViewScope:
    """What the projection looks up, and as whom (the run, never admin).
    *lookup* is the registry's ``get_by_job_id`` (deduped per call here)."""

    lookup: Callable[[str], Any]
    release_views: Callable[[set[str]], dict[str, tuple[str, int]]]
    caller: Any
    run_project: str
    run_user: str
    execution_id: str
    terminal: bool
    now: datetime
    #: The run's key memo (:func:`run_keys`): a row keeps its key across
    #: polls. None: fresh keys (one call).
    keys: dict[str, str] | None = None


#: Per-run key memos, newest last (bounded: a run whose memo was dropped
#: numbers its rows afresh; its record has usually left memory by then).
_KEY_MEMOS: OrderedDict[str, dict[str, str]] = OrderedDict()
_KEY_MEMO_CAP = 1024
_KEYS_LOCK = threading.Lock()


def run_keys(execution_id: str) -> dict[str, str]:
    """The run's key memo (``ref id -> "eN"``), created on first use."""
    with _KEYS_LOCK:
        memo = _KEY_MEMOS.pop(execution_id, None)
        memo = {} if memo is None else memo
        _KEY_MEMOS[execution_id] = memo
        while len(_KEY_MEMOS) > _KEY_MEMO_CAP:
            _KEY_MEMOS.popitem(last=False)
        return memo


@dataclass
class _Inputs:
    plan: dict[str, dict[str, Any]]
    routing: dict[str, Any]
    ensure_by_step: dict[str, dict[str, Any]]
    ensure_by_job: dict[str, dict[str, Any]]
    started_jobs: list[str]


def _ensure_maps(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """``(newest row per step, newest row per job id)``."""
    by_step: dict[str, dict[str, Any]] = {}
    by_job: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_step.update({str(s): row for s in row.get("steps") or ()})
        if row.get("job_id"):
            by_job[str(row["job_id"])] = row
    return by_step, by_job


def _snapshot(results: Mapping[str, Any]) -> _Inputs:
    """Copies of the run's results (the runner's threads keep writing)."""
    plan = results.get(SERVING_PLAN_KEY)
    raw = list(results.get(ENSURE_KEY) or [])
    by_step, by_job = _ensure_maps([dict(r) for r in raw if isinstance(r, Mapping)])
    started = [j for j, row in by_job.items() if row.get("outcome") == "provisioned"]
    return _Inputs(
        dict(plan) if isinstance(plan, Mapping) else {},
        dict(results.get(ROUTING_KEY) or {}),
        by_step,
        by_job,
        started,
    )


def _serving_steps(inputs: _Inputs) -> list[str]:
    """The plan's steps, then any other step routed through the registry
    (a run whose plan was not recorded)."""
    extra = [
        name
        for name, route in inputs.routing.items()
        if name not in inputs.plan
        and isinstance(route, Mapping)
        and route.get("resolved_via") == REGISTRY_VIA
    ]
    return list(inputs.plan) + extra


def _ensure_ref(row: Mapping[str, Any] | None) -> tuple[str, ...] | None:
    if row is None or row.get("outcome") == "no_service":
        return None
    if row.get("job_id"):
        return ("job", str(row["job_id"]))
    return ("ensure", str(row.get("model") or ""), str(row.get("variant") or ""))


def _step_ref(name: str, inputs: _Inputs) -> tuple[str, ...] | None:
    """Where the step's endpoint row comes from: its routed job, an
    external upstream (no lookup), else its ensure row."""
    route = inputs.routing.get(name)
    via = route.get("resolved_via") if isinstance(route, Mapping) else None
    if via and via not in _NOT_ROUTED:
        if via == REGISTRY_VIA and route.get("endpoint_id"):
            return ("job", str(route["endpoint_id"]))
        return ("external", str(route.get("model") or ""))
    return _ensure_ref(inputs.ensure_by_step.get(name))


def _ref_id(ref: tuple[str, ...]) -> str:
    return "\x1f".join(ref)


def _keys(
    steps: list[str],
    refs: dict[str, Any],
    started: list[str],
    memo: dict[str, str] | None,
) -> dict[Any, str]:
    """``e1``, ``e2``, ... A ref seen before keeps its key (*memo*: a
    rerouted step or a newly started row never renumbers the others); a
    new one takes the next number, in plan step order, then this run's
    started rows no step points at (by job id). Ordered by key."""
    order = [refs[s] for s in steps if refs.get(s) is not None]
    order += [("job", job) for job in sorted(started)]
    unique = list(dict.fromkeys(order))
    seen = {} if memo is None else memo
    with _KEYS_LOCK:
        for ref in unique:
            seen.setdefault(_ref_id(ref), f"e{len(seen) + 1}")
        keys = {ref: seen[_ref_id(ref)] for ref in unique}
    return dict(sorted(keys.items(), key=lambda item: int(item[1][1:])))


def _deduped(lookup: Callable[[str], Any]) -> Callable[[str], Any]:
    """One lookup per job id per call (a lookup error is remembered too)."""
    seen: dict[str, Any] = {}

    def once(job_id: str) -> Any:
        if job_id not in seen:
            try:
                seen[job_id] = ("ok", lookup(job_id))
            except Exception as exc:  # noqa: BLE001 - the row shows unknown
                logger.warning("serving view: lookup of %s failed: %s", job_id, exc)
                seen[job_id] = ("error", None)
        return seen[job_id]

    return once


@dataclass(frozen=True)
class _Fetched:
    """The call's deduped lookup (``("ok"|"error", row)``) and the
    release views of the rows it found."""

    fetch: Callable[[str], Any]
    views: dict[str, tuple[str, int]]


@dataclass
class _Row:
    ref: tuple[str, ...]
    key: str
    steps: list[str]
    model: str | None
    policy: dict[str, Any] | None


def _hidden(row: _Row, origin: str) -> dict[str, Any]:
    return {"model": row.model, "origin": origin, "visibility": "hidden"}


def _live_row(
    row: _Row, inputs: _Inputs, scope: ViewScope, ctx: _Fetched
) -> dict[str, Any]:
    from umrs.orchestrator.run_release_store import physical_job_id

    outcome, ep = ctx.fetch(row.ref[1])
    if outcome == "error":
        return _hidden(row, "unknown")
    origin = endpoint_origin(
        ep, scope.execution_id, inputs.ensure_by_job.get(row.ref[1])
    )
    if ep is None:
        return _hidden(row, origin)
    visibility = endpoint_visibility(
        ep, scope.caller, scope.run_project, scope.run_user
    )
    if visibility == "hidden":
        return _hidden(row, origin)
    out = {
        "origin": origin,
        "visibility": visibility,
        **scoped_endpoint(ep, visibility, scope.now),
    }
    keep = keep_fields(
        ep,
        ctx.views.get(physical_job_id(ep)),
        started=origin == "started",
        policy=row.policy,
    )
    if visibility == "full":
        out.update(keep)
        out.update(_start_fields(row.policy))
    elif keep.get("keep") == "service":
        out["keep"] = "service"
    return out


def _ensure_only_row(row: _Row, inputs: _Inputs) -> dict[str, Any]:
    """A key the plan asked for that has no row: the run's own facts. Keep
    fields only for a row this run starts (``planned`` / ``started``): its
    policy does not govern a row it reused or was refused."""
    ensure = _row_ensure(row.ref, row.steps, inputs)
    out: dict[str, Any] = {
        "model": ensure.get("model") or row.model,
        "variant": ensure.get("variant"),
        "origin": ENSURE_ORIGIN.get(str(ensure.get("outcome")), "planned"),
        "visibility": "full",
    }
    if out["origin"] in ("planned", "started"):
        service = ensure.get("via") == "service"
        keep = {"keep": "service", "keep_source": "service"} if service else None
        out.update(keep or _policy_keep(row.policy))
    out.update(_start_fields(row.policy))
    if ensure.get("error") and out["origin"] == "refused":
        out["error"] = clean_error(ensure["error"])
    return out


def _endpoint_row(
    row: _Row, inputs: _Inputs, scope: ViewScope, ctx: _Fetched
) -> dict[str, Any]:
    kind = row.ref[0]
    if kind == "job":
        body = _live_row(row, inputs, scope, ctx)
    elif kind == "external":
        body = {
            "model": row.ref[1] or row.model,
            "origin": "external",
            "visibility": "full",
        }
    else:
        body = _ensure_only_row(row, inputs)
    return {"key": row.key, **body, "steps": list(row.steps)}


def _release_views(
    rows: list[_Row], scope: ViewScope, fetch: Callable[[str], Any]
) -> dict[str, tuple[str, int]]:
    """Run-release views of the live rows, by physical job (one store call;
    a store error shows no release state)."""
    from umrs.orchestrator.run_release_store import physical_job_id

    jobs: set[str] = set()
    for row in rows:
        if row.ref[0] != "job":
            continue
        outcome, ep = fetch(row.ref[1])
        if outcome == "ok" and ep is not None:
            jobs.add(physical_job_id(ep))
    if not jobs:
        return {}
    try:
        return dict(scope.release_views(jobs))
    except Exception as exc:  # noqa: BLE001 - the view never fails on it
        logger.warning("serving view: release state unavailable: %s", exc)
        return {}


def _row_ensure(
    ref: tuple[str, ...], steps: list[str], inputs: _Inputs
) -> dict[str, Any]:
    """The ensure row behind a row: its job's, else its first step's."""
    if ref[0] == "job":
        return inputs.ensure_by_job.get(ref[1]) or {}
    found = (inputs.ensure_by_step.get(s) for s in steps)
    return next((r for r in found if r is not None), {})


def _row_policies(
    steps: list[str], ensure: Mapping[str, Any], inputs: _Inputs
) -> list[dict[str, Any]]:
    """The plan policies of every consumer of the row: its steps and the
    steps its ensure row served (one key, several steps)."""
    names = dict.fromkeys([*steps, *(str(s) for s in ensure.get("steps") or ())])
    entries = [inputs.plan.get(name) or {} for name in names]
    return [dict(e["policy"]) for e in entries if isinstance(e.get("policy"), Mapping)]


def merged_policy(
    policies: list[dict[str, Any]], ensure_keep: Any = None
) -> dict[str, Any] | None:
    """One row's policy over its consumers, by the run plan's rule
    (:func:`umrs_protocol.endpoint_policy.merge_policies`: ``keep: window``
    if any consumer asks for it, the longer lead, the first's start). The
    ensure's recorded ``keep`` (the merged keep it started the row with)
    wins when there is one; ``keep_source`` is the source of a consumer
    that asked for that keep."""
    if not policies:
        return None
    asks_window = any(p.get("keep") == "window" for p in policies)
    keep = ensure_keep or ("window" if asks_window else policies[0].get("keep"))
    sources = (p.get("keep_source") for p in policies if p.get("keep") == keep)
    lead = max(int(p.get("lead_sec") or 0) for p in policies)
    return {
        **policies[0],
        "keep": keep,
        "keep_source": next(sources, "policy"),
        "lead_sec": lead,
    }


def _row_label(
    ref: tuple[str, ...], steps: list[str], inputs: _Inputs
) -> tuple[str | None, dict | None]:
    """The model the plan names for these steps, and the row's policy."""
    entries = [inputs.plan.get(s) for s in steps if inputs.plan.get(s)]
    model = next((e.get("model") for e in entries if e.get("model")), None)
    ensure = _row_ensure(ref, steps, inputs)
    policies = _row_policies(steps, ensure, inputs)
    return model, merged_policy(policies, ensure.get("keep"))


def _rows(
    steps: list[str], refs: dict[str, Any], inputs: _Inputs, memo: dict | None
) -> list[_Row]:
    keys = _keys(steps, refs, inputs.started_jobs, memo)
    members: dict[Any, list[str]] = {ref: [] for ref in keys}
    for step in steps:
        if refs.get(step) is not None:
            members[refs[step]].append(step)
    rows = []
    for ref, key in keys.items():
        model, policy = _row_label(ref, members[ref], inputs)
        rows.append(_Row(ref, key, members[ref], model, policy))
    return rows


def _step_entry(
    name: str,
    inputs: _Inputs,
    key: str | None,
    scope: ViewScope,
    facts: tuple[Mapping[str, Any] | None, Mapping[str, Any] | None],
) -> dict[str, Any]:
    """*facts*: the step's ``(wait facts, plan state)``."""
    route = inputs.routing.get(name)
    entry: dict[str, Any] = {"endpoint": key}
    entry.update(
        step_phase(
            route if isinstance(route, Mapping) else None,
            facts[0],
            terminal=scope.terminal,
            now_epoch=_epoch(scope.now),
            plan_state=facts[1],
        )
    )
    if key is None:
        planned = inputs.plan.get(name) or {}
        entry["model"] = planned.get("model")
        entry["requires"] = list(planned.get("requires") or [])
    return entry


def serving_projection(
    results: Mapping[str, Any],
    waits: Mapping[str, Mapping[str, Any]],
    scope: ViewScope,
    plan_states: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The ``serving`` block (see the module docstring). *waits* is
    ``{step: extra["endpoint_wait"]}``; *plan_states* the live plan's
    :meth:`~umrs.server.run_endpoint_plan.EndpointPlan.step_states`."""
    inputs = _snapshot(results)
    steps = _serving_steps(inputs)
    refs = {name: _step_ref(name, inputs) for name in steps}
    rows = _rows(steps, refs, inputs, scope.keys)
    fetch = _deduped(scope.lookup)
    ctx = _Fetched(fetch, _release_views(rows, scope, fetch))
    key_of = {row.ref: row.key for row in rows}
    states = plan_states or {}
    return {
        "v": SERVING_VERSION,
        "run_terminal": scope.terminal,
        "endpoints": [_endpoint_row(row, inputs, scope, ctx) for row in rows],
        "steps": {
            name: _step_entry(
                name,
                inputs,
                key_of.get(refs[name]),
                scope,
                (waits.get(name), states.get(name)),
            )
            for name in steps
        },
    }


# ── the route's one call ──────────────────────────────────────────────────


def _step_waits(record: Any) -> dict[str, Any]:
    steps = dict(getattr(record, "steps", None) or {})
    return {
        name: dict((step.extra or {}).get(WAIT_KEY) or {})
        for name, step in steps.items()
        if (step.extra or {}).get(WAIT_KEY)
    }


def run_scope(
    record: Any, job: Any, registry: Any, now: datetime | None = None
) -> ViewScope:
    """The run's own user in the run's own project (never admin)."""
    from umrs.api.workflow_auth import execution_project_id
    from umrs.orchestrator.endpoint_access import EndpointCaller

    project = execution_project_id(record=record, job=job) or ""
    user = str(getattr(record, "user_id", "") or "")
    return ViewScope(
        lookup=registry.get_by_job_id,
        release_views=lambda jobs: registry.run_release.views(jobs),
        caller=EndpointCaller(user_id=user, project_id=project),
        run_project=project,
        run_user=user,
        execution_id=str(record.execution_id),
        terminal=bool(record.is_terminal()),
        now=now or _utc_now(),
        keys=run_keys(str(record.execution_id)),
    )


def safe_serving(
    record: Any, job: Any = None, *, registry: Any = None, now: datetime | None = None
) -> dict[str, Any]:
    """``execution.serving`` of an in-memory run record; on any error
    ``{"v": 1, "unavailable": "error"}`` (logged), never an exception."""
    from umrs.server.run_endpoint_plan import plan_step_states

    try:
        if registry is None:
            from umrs.orchestrator.endpoint_registry import get_registry

            registry = get_registry()
        return serving_projection(
            dict(record.results),
            _step_waits(record),
            run_scope(record, job, registry, now),
            plan_step_states(record),
        )
    except Exception:
        logger.exception(
            "serving view of %s failed", getattr(record, "execution_id", "?")
        )
        return unavailable(VIEW_ERROR)
