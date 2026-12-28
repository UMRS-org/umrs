"""A step's ``endpoint`` block: how long, from when, and until when the
model endpoint it routes to is served (per-step endpoint policy, 2026-12-05).

A workflow step that routes through the endpoint registry (``requires`` /
``model_type`` / ``model``) may say how the run should start its endpoint::

    {"name": "segment", "model_type": "vision", "requires": ["vision"],
     "endpoint": {"serve": "2h", "start": "after_gate", "keep": "run"}}

Fields (all optional):

- ``serve``: the serving window, seconds or ``<n>s|m|h|d`` (1 s .. 30 days).
  Absent: the site's default window for run-started endpoints.
- ``start``: ``at_trigger`` (before the first wave), ``after_gate`` (once
  every gate upstream of the step has passed) or ``before_step`` (when the
  wave holding the step's latest predecessor starts, its upstream gates
  passed). Absent: ``after_gate`` when the step has an upstream gate, else
  ``at_trigger``. The parser leaves it ``None`` so the run plan resolves
  that default from the graph.
- ``lead``: a duration, only with ``start: before_step`` (stored; a
  predecessor shorter than ``lead`` gives less lead).
- ``keep``: ``run`` (default: the endpoint stops when the run that started
  it ends) or ``window`` (it serves its whole window).
- ``variant``: the deployment variant to start (as ``r4 endpoint up
  --variant``). Checked for syntax only here; the site's roster decides.

Steps sharing one (model, variant) share one endpoint: the policies merge
(:func:`merge_policies`). A gate step carries no ``endpoint`` block.

Pure stdlib (the r4-contracts rule): UMRS and r4 both import it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

START_MODES = frozenset({"at_trigger", "after_gate", "before_step"})
KEEP_MODES = frozenset({"run", "window"})
POLICY_KEYS = frozenset({"serve", "start", "lead", "keep", "variant"})

#: Upper bound of ``serve`` and ``lead``; equals
#: ``umrs.api.endpoints.MAX_SERVE_FIELD_SEC`` (pinned by a UMRS test).
MAX_SERVE_SEC = 30 * 24 * 3600

#: Maintainer decision (2026-12-05): an endpoint a run starts stops with
#: the run unless the author (``keep: window``) or the trigger asks otherwise.
DEFAULT_KEEP = "run"

#: Run parameter carrying the trigger's overrides (``--serve-for``,
#: ``--keep-endpoints``): ``{"serve_sec": int?, "keep": "window"?}``. The
#: platform injects it; a step config never receives it as a key.
ENDPOINT_OVERRIDES_KEY = "endpoint_overrides"

#: Every key a step object may carry: the StepSpec fields plus the keys the
#: runner and the planners read from the raw step dict (``manual_gate``,
#: ``gate_timeout_seconds``, ``description``). Anything else is ignored by
#: the platform; an upload warns about it.
KNOWN_STEP_KEYS = frozenset(
    {
        "name",
        "entrypoint",
        "config",
        "extends",
        "depends_on",
        "max_retries",
        "retry_delay",
        "timeout_seconds",
        "gate",
        "manual_gate",
        "gate_timeout_seconds",
        "description",
        "requires",
        "resources",
        "model",
        "lora",
        "model_type",
        "image",
        "routing_hints",
        "stage_inputs",
        "endpoint",
    }
)

_DURATION_RE = re.compile(r"^(\d+)([smhd]?)$")
_UNIT_SEC = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
_VARIANT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class EndpointPolicy:
    """A parsed ``endpoint`` block. ``start`` None = resolved from the graph."""

    serve_sec: int | None = None
    start: str | None = None
    lead_sec: int = 0
    keep: str = DEFAULT_KEEP
    variant: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The block with defaults omitted (byte-stable round trips)."""
        out: dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value != field.default:
                out[_DICT_KEYS[field.name]] = value
        return out


_DICT_KEYS = {
    "serve_sec": "serve",
    "start": "start",
    "lead_sec": "lead",
    "keep": "keep",
    "variant": "variant",
}


def parse_duration_seconds(value: Any) -> int:
    """Seconds from an int (not bool) or ``"<n>"`` / ``"<n>s|m|h|d"``."""
    if isinstance(value, bool):
        raise ValueError(f"{value!r} is not a duration")
    if isinstance(value, int):
        return value
    match = _DURATION_RE.match(value.strip()) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"{value!r} is not a duration (seconds, or e.g. 30m, 2h, 1d)")
    return int(match.group(1)) * _UNIT_SEC[match.group(2)]


def _where(step_name: str, field: str) -> str:
    return f"Step '{step_name}': endpoint.{field}"


def _bounded_duration(raw: Any, step_name: str, field: str, minimum: int) -> int:
    try:
        seconds = parse_duration_seconds(raw)
    except ValueError as exc:
        raise ValueError(f"{_where(step_name, field)} {exc}") from None
    if not minimum <= seconds <= MAX_SERVE_SEC:
        raise ValueError(
            f"{_where(step_name, field)} must be {minimum}s .. {MAX_SERVE_SEC}s (30d), "
            f"got {seconds}s"
        )
    return seconds


def _serve(raw: Mapping[str, Any], step_name: str) -> int | None:
    if raw.get("serve") is None:
        return None
    return _bounded_duration(raw["serve"], step_name, "serve", 1)


def _choice(raw: Mapping[str, Any], step_name: str, field: str, allowed: frozenset) -> Any:
    value = raw.get(field)
    if value is None or value in allowed:
        return value
    raise ValueError(
        f"{_where(step_name, field)} must be one of {', '.join(sorted(allowed))}, got {value!r}"
    )


def _start(raw: Mapping[str, Any], step_name: str) -> str | None:
    return _choice(raw, step_name, "start", START_MODES)


def _keep(raw: Mapping[str, Any], step_name: str) -> str:
    return _choice(raw, step_name, "keep", KEEP_MODES) or DEFAULT_KEEP


def _lead(raw: Mapping[str, Any], step_name: str, start: str | None) -> int:
    if raw.get("lead") is None:
        return 0
    if start != "before_step":
        raise ValueError(f"{_where(step_name, 'lead')} needs start: before_step")
    return _bounded_duration(raw["lead"], step_name, "lead", 0)


def _variant(raw: Mapping[str, Any], step_name: str) -> str | None:
    value = raw.get("variant")
    if value is None or (isinstance(value, str) and _VARIANT_RE.match(value)):
        return value
    raise ValueError(
        f"{_where(step_name, 'variant')} must be a variant name "
        f"(letters, digits, '.', '_', '-'), got {value!r}"
    )


def _unknown_keys(raw: Mapping[str, Any], step_name: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in POLICY_KEYS)
    if unknown:
        raise ValueError(
            f"Step '{step_name}': endpoint has unknown key(s) {', '.join(unknown)} "
            f"(known: {', '.join(sorted(POLICY_KEYS))})"
        )


def parse_endpoint_policy(raw: Any, step_name: str) -> EndpointPolicy | None:
    """The step's policy; None when it has no block. ValueError names the field."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"Step '{step_name}': endpoint must be an object")
    _unknown_keys(raw, step_name)
    start = _start(raw, step_name)
    return EndpointPolicy(
        serve_sec=_serve(raw, step_name),
        start=start,
        lead_sec=_lead(raw, step_name, start),
        keep=_keep(raw, step_name),
        variant=_variant(raw, step_name),
    )


def _max_serve(a: int | None, b: int | None) -> int | None:
    if a is None or b is None:
        return a if b is None else b
    return max(a, b)


def merge_policies(a: EndpointPolicy, b: EndpointPolicy) -> EndpointPolicy:
    """Two consumers of one endpoint: the longer serve, ``keep: window`` if
    either asks for it, the longer lead. ``start`` and ``variant`` are not
    merged (the key carries the variant, start is per consumer): *a*'s stay."""
    return EndpointPolicy(
        serve_sec=_max_serve(a.serve_sec, b.serve_sec),
        start=a.start,
        lead_sec=max(a.lead_sec, b.lead_sec),
        keep="window" if "window" in (a.keep, b.keep) else DEFAULT_KEEP,
        variant=a.variant,
    )


def effective_start(policy: EndpointPolicy | None, upstream_gate: bool) -> str:
    """The start mode a consumer step uses: its own ``start``, else (the
    maintainer default, 2026-12-05) ``after_gate`` when a gate sits
    upstream of it, else ``at_trigger``."""
    start = policy.start if policy is not None else None
    return start or ("after_gate" if upstream_gate else "at_trigger")


def is_gate_step(step: Mapping[str, Any]) -> bool:
    """A manual-approval step, under either spelling."""
    return bool(step.get("gate") or step.get("manual_gate"))


def _finding(code: str, where: str, message: str, severity: str = ERROR) -> dict[str, str]:
    return {"code": code, "where": where, "message": message, "severity": severity}


def _routing_warnings(step: Mapping[str, Any], where: str) -> list[dict[str, str]]:
    if step.get("requires") or step.get("model_type"):
        return []
    if step.get("model"):
        return [
            _finding(
                "endpoint_unrouted",
                where,
                "the step names only a model: a run starts its endpoint at trigger, "
                "but start, lead and keep need requires or model_type",
                WARNING,
            )
        ]
    return [
        _finding(
            "endpoint_without_model",
            where,
            "the step names no requires, model_type or model, so no endpoint is started",
            WARNING,
        )
    ]


def _gate_finding(
    policy: EndpointPolicy, where: str, upstream_gates: bool | None
) -> list[dict[str, str]]:
    if policy.start != "after_gate" or upstream_gates is not False:
        return []
    return [
        _finding(
            "after_gate_without_gate",
            f"{where}.start",
            "after_gate with no gate upstream of the step starts at trigger",
            WARNING,
        )
    ]


def endpoint_policy_problems(
    step: Mapping[str, Any], label: str, upstream_gates: bool | None
) -> list[dict[str, str]]:
    """Findings for one step's ``endpoint`` block, as dicts with ``code``,
    ``where``, ``message`` and ``severity``. *upstream_gates*: whether a gate
    sits upstream of the step (None = unknown, no gate advice)."""
    if step.get("endpoint") is None:
        return []
    where = f"{label}.endpoint"
    if is_gate_step(step):
        return [_finding("endpoint_on_gate", where, "a gate step starts no endpoint")]
    try:
        policy = parse_endpoint_policy(step["endpoint"], str(step.get("name") or label))
    except ValueError as exc:
        return [_finding("bad_endpoint", where, str(exc))]
    if policy is None:  # unreachable: the block is not None
        return []
    return _routing_warnings(step, where) + _gate_finding(policy, where, upstream_gates)
