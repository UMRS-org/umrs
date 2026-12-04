"""A run's endpoint plan (ADR-123 slice 3): start modes and per-step triggers.

Each consumer step fires its key ``(model, variant)`` when its own start
condition holds: ``at_trigger`` before wave 0, ``after_gate`` once every
upstream gate passed, ``before_step`` when its latest predecessor's wave
starts (gates passed). No ``start``: ``after_gate`` below a gate, else
``at_trigger`` (maintainer rule, 2026-12-05). A key fires once, with its
policy merged over all its consumers; a refused or unleased key is fired
again by its consumer's catch-up; a key's last consumer drops the lease.

The plan is driven here directly (fake hooks, the runner's real DAG levels
and the real consumer key), and through ``run_workflow_record``.
"""

from __future__ import annotations

import sys
import threading
import types
from typing import Any

import pytest
from umrs.pipeline_sdk.step import Step, StepContext, StepResult
from umrs.server import run_endpoint_plan as rp
from umrs.server import step_endpoint_ensure as ensure
from umrs.server import step_router as sr
from umrs.server.workflow_execution_registry import (
    get_execution_registry,
    reset_execution_registry_for_tests,
)
from umrs.server.workflow_runner import _build_levels, run_workflow_record

MODELS = [
    {"name": "hmae", "scope": "system", "model_type": "vision"},
    {"name": "sam", "scope": "system", "model_type": "vision"},
]


def _router(endpoint=None) -> sr.StepRouter:
    return sr.StepRouter(
        find_models=lambda *_a: list(MODELS),
        find_endpoint=endpoint or (lambda *_a: {"litellm_url": "http://v", "job_id": "j1"}),
    )


def _seg(name: str, model: str = "hmae", after: Any = None, **extra: Any) -> dict[str, Any]:
    step: dict[str, Any] = {
        "name": name,
        "entrypoint": "_plan_probe:_Seg",
        "requires": ["vision"],
        "model_type": "vision",
        "model": model,
        **extra,
    }
    if after is not None:
        step["depends_on"] = list(after)
    return step


def _plain(name: str, after: Any = None) -> dict[str, Any]:
    step: dict[str, Any] = {"name": name, "entrypoint": "_plan_probe:_Plain"}
    if after is not None:
        step["depends_on"] = list(after)
    return step


def _gate(name: str, after: Any = None, spelling: str = "gate") -> dict[str, Any]:
    step: dict[str, Any] = {"name": name, spelling: True}
    if after is not None:
        step["depends_on"] = list(after)
    return step


class _Hooks:
    """Fake plan hooks: record every ensure, answer as configured."""

    def __init__(self, router: sr.StepRouter | None = None) -> None:
        self.router = router or _router()
        self.ensures: list[tuple[list[str], dict[Any, Any]]] = []
        self.outcomes: dict[str, list[str]] = {}  # model -> outcomes in turn
        self.via: dict[str, str] = {}
        self.interest_answers: dict[str, dict[str, str]] = {}
        self.physical_map: dict[str, str] = {}
        self.routed: dict[str, str] = {}
        self.dropped: list[str] = []
        self.reported: list[dict[str, Any]] = []
        self.raise_once = False
        self.silent: set[str] = set()  # models the ensure answers no row for
        self.entered = threading.Event()
        self.release: threading.Event | None = None  # set: the ensure blocks

    def _ensure(self, specs: list[dict[str, Any]], policies: dict[Any, Any]) -> list[dict]:
        self.ensures.append((sorted(s["name"] for s in specs), dict(policies)))
        if self.raise_once:
            self.raise_once = False
            raise RuntimeError("relay unreachable")
        self._maybe_block()
        return [self._row(key, specs) for key in policies if key[0] not in self.silent]

    def _maybe_block(self) -> None:
        self.entered.set()
        if self.release is not None:
            assert self.release.wait(5), "the test never released the ensure"

    def _row(self, key: Any, specs: list[dict[str, Any]]) -> dict[str, Any]:
        turns = self.outcomes.get(key[0]) or ["provisioned"]
        outcome = turns.pop(0) if len(turns) > 1 else turns[0]
        return {
            "model": key[0],
            "variant": key[1],
            "via": self.via.get(key[0], "user"),
            "outcome": outcome,
            "job_id": f"job-{key[0]}" if outcome == "provisioned" else None,
            "error": "refused here" if outcome == "refused" else None,
            "steps": [s["name"] for s in specs if s.get("model") == key[0]],
        }

    def hooks(self) -> rp.PlanHooks:
        return rp.PlanHooks(
            consumer_key=lambda spec: ensure.consumer_key(spec, self.router),
            policy=ensure.step_policy,
            ensure=self._ensure,
            interest=lambda names, _v: dict(self.interest_answers.get(names[0], {})),
            drop=self.dropped.append,
            physical=lambda job: self.physical_map.get(job, job),
            routed_job=lambda name: self.routed.get(name),
            report=self.reported.extend,
        )

    def fired_steps(self) -> list[list[str]]:
        return [names for names, _p in self.ensures]


def _plan(
    steps: list[dict[str, Any]], hooks: _Hooks | None = None
) -> tuple[rp.EndpointPlan, _Hooks]:
    fake = hooks or _Hooks()
    levels, specs = _build_levels(steps)
    return rp.EndpointPlan(specs, levels, hooks=fake.hooks(), execution_id="wf-1"), fake


# ── start modes ──────────────────────────────────────────────────────────


def test_at_trigger_fires_before_wave0():
    plan, hooks = _plan([_seg("seg", endpoint={"start": "at_trigger"})])

    plan.initial()

    assert hooks.fired_steps() == [["seg"]]
    assert hooks.reported[0]["job_id"] == "job-hmae"


def test_after_gate_not_started_before_approval():
    """Before slice 3 every endpoint started at trigger, also the one only a
    step behind a gate needs (a GPU billed while the run waits for a person)."""
    plan, hooks = _plan(
        [_plain("prep"), _gate("approve", ["prep"]), _seg("seg", after=["approve"])]
    )

    plan.initial()
    plan.wave_starting(0)
    plan.step_done("prep", None, False)
    plan.wave_starting(1)

    assert hooks.ensures == []


def test_after_gate_starts_on_approval():
    plan, hooks = _plan([_gate("approve"), _seg("seg", after=["approve"])])
    plan.initial()
    plan.wave_starting(0)

    plan.step_done("approve", None, True)

    assert hooks.fired_steps() == [["seg"]]


def test_after_gate_needs_all_upstream_gates():
    plan, hooks = _plan(
        [
            _gate("g1"),
            _gate("g2"),
            _seg("seg", after=["g1", "g2"], endpoint={"start": "after_gate"}),
        ]
    )
    plan.initial()

    plan.step_done("g1", None, True)
    assert hooks.ensures == []
    plan.step_done("g2", None, True)
    assert hooks.fired_steps() == [["seg"]]


def test_rejected_gate_never_starts_endpoint():
    plan, hooks = _plan([_gate("approve"), _seg("seg", after=["approve"])])
    plan.initial()

    plan.step_done("approve", "manual gate 'approve' rejected by bob", True)

    assert hooks.ensures == []


def test_before_step_fires_at_predecessor_wave_start():
    plan, hooks = _plan(
        [
            _plain("a"),
            _plain("b", ["a"]),
            _seg("seg", after=["b"], endpoint={"start": "before_step", "lead": "10m"}),
        ]
    )
    plan.initial()
    plan.wave_starting(0)
    assert hooks.ensures == []

    plan.wave_starting(1)  # the wave of b, seg's latest predecessor

    assert hooks.fired_steps() == [["seg"]]


def test_before_step_not_at_trigger():
    plan, hooks = _plan([_plain("a"), _seg("seg", after=["a"], endpoint={"start": "before_step"})])

    plan.initial()

    assert hooks.ensures == []
    assert plan.consumers["seg"].pred_wave == 0


def test_before_step_without_predecessor_fires_at_run_start():
    plan, hooks = _plan([_seg("seg", endpoint={"start": "before_step"})])

    plan.initial()

    assert hooks.fired_steps() == [["seg"]]


def test_before_step_waits_for_upstream_gate():
    plan, hooks = _plan(
        [
            _gate("approve"),
            _plain("b", ["approve"]),
            _seg("seg", after=["b"], endpoint={"start": "before_step"}),
        ]
    )
    plan.initial()
    plan.wave_starting(0)
    plan.wave_starting(1)  # (a run reaches wave 1 only past the gate; the plan checks both)
    assert hooks.ensures == []

    plan.step_done("approve", None, True)

    assert hooks.fired_steps() == [["seg"]]


def test_linear_fallback_uses_upstream_key():
    """No step declares depends_on: the runner chains them, so the step after
    the gate is downstream of it (default after_gate), the one before is not."""
    plan, hooks = _plan([_seg("early", "sam"), _gate("approve"), _seg("late", "hmae")])

    plan.initial()

    assert plan.consumers["late"].gates == frozenset({"approve"})
    assert (plan.consumers["early"].start, plan.consumers["late"].start) == (
        "at_trigger",
        "after_gate",
    )
    assert hooks.fired_steps() == [["early"]]
    plan.step_done("approve", None, True)
    assert hooks.fired_steps() == [["early"], ["late"]]


def test_manual_gate_spelling_counts_as_gate():
    plan, hooks = _plan([_gate("approve", spelling="manual_gate"), _seg("seg", after=["approve"])])

    plan.initial()

    assert (plan.consumers["seg"].start, hooks.ensures) == ("after_gate", [])
    plan.step_done("approve", None, True)
    assert hooks.fired_steps() == [["seg"]]


def test_explicit_at_trigger_below_a_gate_ignores_it():
    plan, hooks = _plan(
        [_gate("approve"), _seg("seg", after=["approve"], endpoint={"start": "at_trigger"})]
    )

    plan.initial()

    assert hooks.fired_steps() == [["seg"]]


# ── one key, many consumers ──────────────────────────────────────────────


def test_shared_model_earliest_consumer_fires_once():
    plan, hooks = _plan(
        [_seg("first"), _gate("approve", ["first"]), _seg("second", after=["approve"])]
    )

    plan.initial()
    plan.step_done("first", None, False)
    plan.step_done("approve", None, True)
    plan.before_execute(plan.specs[2])

    assert hooks.fired_steps() == [["first", "second"]]  # every consumer, one ensure


def test_later_consumer_serve_and_keep_merged_at_first_fire():
    plan, hooks = _plan(
        [
            _seg("first", endpoint={"serve": "1h"}),
            _gate("approve", ["first"]),
            _seg("second", after=["approve"], endpoint={"serve": "4h", "keep": "window"}),
        ]
    )

    plan.initial()

    ((_names, policies),) = hooks.ensures
    policy = policies[("hmae", None)]
    assert (policy.serve_sec, policy.keep) == (4 * 3600, "window")


def test_parallel_branches_fire_their_own_models():
    plan, hooks = _plan(
        [
            _gate("g1"),
            _gate("g2"),
            _seg("seg_a", "hmae", after=["g1"]),
            _seg("seg_b", "sam", after=["g2"]),
        ]
    )
    plan.initial()

    plan.step_done("g2", None, True)

    assert hooks.fired_steps() == [["seg_b"]]
    assert list(hooks.ensures[0][1]) == [("sam", None)]


# ── catch-up, refusals, leases ───────────────────────────────────────────


def test_catch_up_fires_a_refused_key_again():
    hooks = _Hooks()
    hooks.outcomes["hmae"] = ["refused", "provisioned"]
    plan, _ = _plan([_seg("seg")], hooks)
    plan.initial()
    assert ("hmae", None) in plan.refused

    plan.before_execute(plan.specs[0])

    assert len(hooks.ensures) == 2
    assert ("hmae", None) in plan.fired and not plan.refused


def test_catch_up_after_an_ensure_error():
    hooks = _Hooks()
    hooks.raise_once = True
    plan, _ = _plan([_seg("seg")], hooks)
    plan.initial()  # never raises

    plan.before_execute(plan.specs[0])

    assert len(hooks.ensures) == 2 and ("hmae", None) in plan.fired


def test_catch_up_skips_model_only_steps():
    hooks = _Hooks()
    hooks.outcomes["hmae"] = ["refused"]
    model_only = {"name": "m", "entrypoint": "_plan_probe:_Seg", "model": "hmae"}
    plan, _ = _plan([model_only], hooks)

    plan.initial()  # O9: a model-only step starts at trigger, as before
    plan.before_execute(plan.specs[0])

    assert len(hooks.ensures) == 1


def test_model_only_step_starts_at_trigger_even_below_a_gate():
    model_only = {
        "name": "m",
        "entrypoint": "x:Y",
        "model": "hmae",
        "endpoint": {"start": "after_gate"},
    }
    plan, hooks = _plan([_gate("approve"), model_only])

    plan.initial()

    assert hooks.fired_steps() == [["m"]]


def test_plan_lease_refused_leaves_key_unfired():
    """A row being released answers the interest lease ``releasing``. It
    is marked DRAINING then, and routing never picks it; this guards the
    race in which the ensure ran before the mark, still saw the row usable
    and started nothing: the key must stay unfired for the consumer's
    catch-up (slice 2 left the step to fail)."""
    hooks = _Hooks()
    hooks.interest_answers["hmae"] = {"j1": "releasing"}
    plan, _ = _plan([_seg("seg")], hooks)
    plan.initial()
    assert ("hmae", None) not in plan.fired

    plan.before_execute(plan.specs[0])

    assert len(hooks.ensures) == 2
    assert ("hmae", None) in plan.fired


def test_a_consumer_already_fired_makes_no_catch_up_call():
    plan, hooks = _plan([_seg("seg")])
    plan.initial()

    plan.before_execute(plan.specs[0])

    assert len(hooks.ensures) == 1


def test_last_consumer_drops_the_lease():
    hooks = _Hooks()
    hooks.interest_answers["hmae"] = {"j1": "ok"}
    plan, _ = _plan(
        [_seg("first"), _seg("second", after=["first"]), _plain("tail", ["second"])], hooks
    )
    plan.initial()

    plan.step_done("first", None, False)
    assert hooks.dropped == []
    plan.step_done("second", None, False)

    assert sorted(hooks.dropped) == ["j1", "job-hmae"]


def test_routed_job_is_dropped_with_its_key():
    hooks = _Hooks()
    hooks.routed["seg"] = "j7"
    plan, _ = _plan([_seg("seg", endpoint={"start": "at_trigger"})], hooks)
    hooks.outcomes["hmae"] = ["reused"]  # a row with no job of its own
    plan.initial()

    plan.step_done("seg", None, False)

    assert hooks.dropped == ["j7"]


def test_co_served_and_primary_keys_share_one_physical_count():
    """A co-served model's row and its primary are one physical job: the
    lease stays while either key still has a consumer."""
    hooks = _Hooks()
    hooks.interest_answers = {"hmae": {"P": "ok"}, "sam": {"P": "ok"}}
    hooks.outcomes = {"hmae": ["reused"], "sam": ["reused"]}
    plan, _ = _plan([_seg("seg_a", "hmae"), _seg("seg_b", "sam", after=["seg_a"])], hooks)
    plan.initial()

    plan.step_done("seg_a", None, False)
    assert hooks.dropped == []
    plan.step_done("seg_b", None, False)

    assert hooks.dropped == ["P"]


def _unpinned(name: str) -> dict[str, Any]:
    """A vision step that pins no model: its key is the candidates joined
    (the ensure starts nothing for it; routing picks a row)."""
    return {
        "name": name,
        "entrypoint": "_plan_probe:_Seg",
        "requires": ["vision"],
        "model_type": "vision",
    }


def test_a_job_a_running_sibling_was_routed_to_keeps_its_lease():
    """X (unpinned) and Y (``sam``) run in parallel and both land on the
    row Y's key started. Y's end must not drop the lease X still routes
    through (the routing lease has the same holder): it goes at X's end."""
    hooks = _Hooks()
    hooks.silent.add("hmae|sam")
    plan, _ = _plan([_unpinned("x"), _seg("y", "sam")], hooks)
    assert plan.consumers["x"].key == ("hmae|sam", None)
    plan.initial()
    for spec in plan.specs:
        plan.before_execute(spec)
    hooks.routed = {"x": "job-sam", "y": "job-sam"}

    plan.step_done("y", None, False)
    assert hooks.dropped == []
    plan.step_done("x", None, False)

    assert hooks.dropped == ["job-sam"]


def test_a_sibling_not_routed_yet_holds_back_the_drop():
    """A consumer still executing whose routing has not settled may land
    on any job: nothing is dropped until it is done."""
    hooks = _Hooks()
    hooks.silent.add("hmae|sam")
    plan, _ = _plan([_unpinned("x"), _seg("y", "sam")], hooks)
    plan.initial()
    for spec in plan.specs:
        plan.before_execute(spec)
    hooks.routed = {"y": "job-sam"}

    plan.step_done("y", None, False)
    assert hooks.dropped == []
    plan.step_done("x", None, False)

    assert hooks.dropped == ["job-sam"]


def test_a_catch_up_waits_for_a_sibling_ensure_in_flight():
    """Two consumers of a key refused at run start: the second one's
    catch-up must not return (and route, finding no row yet) while the
    first one's ensure is still starting the endpoint."""
    hooks = _Hooks()
    hooks.outcomes["hmae"] = ["refused", "provisioned"]
    plan, _ = _plan([_seg("a"), _seg("b")], hooks)
    plan.initial()
    hooks.entered.clear()
    hooks.release = threading.Event()
    first = threading.Thread(target=plan.before_execute, args=(plan.specs[0],))
    first.start()
    assert hooks.entered.wait(5)
    second = threading.Thread(target=plan.before_execute, args=(plan.specs[1],))
    second.start()

    second.join(0.3)
    waited = second.is_alive()
    hooks.release.set()
    first.join(5)
    second.join(5)

    assert waited, "the second catch-up returned while the ensure was in flight"
    assert len(hooks.ensures) == 2 and ("hmae", None) in plan.fired


def test_an_unhappy_user_tier_status_leaves_the_key_unfired():
    """A provision answering a status other than a start (``error``,
    ``stopping``) leaves no usable row: the consumer's catch-up asks again."""
    hooks = _Hooks()
    hooks.outcomes["hmae"] = ["error", "provisioned"]
    plan, _ = _plan([_seg("seg")], hooks)
    plan.initial()
    assert ("hmae", None) not in plan.fired

    plan.before_execute(plan.specs[0])

    assert len(hooks.ensures) == 2 and ("hmae", None) in plan.fired


def test_service_key_relay_called_once_per_run():
    hooks = _Hooks()
    hooks.via["hmae"] = "service"
    hooks.outcomes["hmae"] = ["failed"]  # even an unhappy relay answer
    plan, _ = _plan([_seg("a"), _gate("approve", ["a"]), _seg("b", after=["approve"])], hooks)

    plan.initial()
    plan.before_execute(plan.specs[0])
    plan.step_done("approve", None, True)
    plan.before_execute(plan.specs[2])

    assert len(hooks.ensures) == 1


def test_null_plan_makes_no_ensure_call():
    null = rp._NULL
    null.initial()
    null.wave_starting(0)
    null.before_execute({"name": "seg"})
    null.step_done("seg", None, False)

    record = types.SimpleNamespace(execution_id="wf-n", dispatch_token="t")
    assert rp.build_run_plan((None, None), record, [], []) is rp._NULL
    assert rp.build_run_plan((lambda *_a: None, None), record, [], []) is rp._NULL
    rp.forget_plan(record)


def test_a_failing_hook_never_raises():
    hooks = _Hooks()
    plan, _ = _plan([_seg("seg")], hooks)
    plan.hooks = rp.PlanHooks(**{**plan.hooks.__dict__, "interest": _boom})

    plan.initial()
    plan.step_done("seg", None, False)

    assert len(hooks.ensures) == 1  # a lease-store error still fires run-start keys


def _boom(*_a: Any) -> Any:
    raise RuntimeError("store down")


def test_plan_map_is_keyed_by_execution_and_dispatch_token(monkeypatch):
    first = types.SimpleNamespace(execution_id="wf-1", dispatch_token="a", status="running")
    again = types.SimpleNamespace(execution_id="wf-1", dispatch_token="b", status="running")
    plan = object()
    rp.register_plan(first, plan)
    try:
        assert rp.plan_for(first) is plan
        assert rp.plan_for(again) is rp._NULL
        monkeypatch.setenv(rp.STRICT_ENV, "1")
        with pytest.raises(AssertionError):
            rp.plan_for(again)
    finally:
        rp.forget_plan(first)
    assert rp.plan_for(types.SimpleNamespace(execution_id="wf-1", dispatch_token="a")) is rp._NULL


# ── through the runner ───────────────────────────────────────────────────

ORDER: list[str] = []


class _Seg(Step):
    name = "seg"

    def run(self, ctx: StepContext) -> StepResult:
        ORDER.append(f"run:{ctx.config.get('api_base')}")
        return StepResult(extra={})


class _Plain(Step):
    name = "plain"

    def run(self, _ctx: StepContext) -> StepResult:
        ORDER.append("plain")
        return StepResult(extra={})


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.delenv("UMRS_STEP_ROUTER_MOCK", raising=False)
    monkeypatch.delenv(rp.STRICT_ENV, raising=False)
    monkeypatch.setenv("UMRS_ROUTER_UCB_WEIGHT", "0")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_POLL_SEC", "0.01")
    monkeypatch.setenv("UMRS_STEP_ENDPOINT_WAIT_SEC", "0.05")
    mod = types.ModuleType("_plan_probe")
    mod._Seg = _Seg  # type: ignore[attr-defined]
    mod._Plain = _Plain  # type: ignore[attr-defined]
    sys.modules["_plan_probe"] = mod
    ORDER.clear()
    reset_execution_registry_for_tests()
    yield
    sys.modules.pop("_plan_probe", None)
    reset_execution_registry_for_tests()


def _factory(hooks: _Hooks) -> Any:
    def factory(record: Any, specs: list[dict], levels: list) -> rp.EndpointPlan:
        def report(rows: list[dict]) -> None:
            ORDER.extend(f"ensure:{r['model']}" for r in rows)
            record.results.setdefault(rp.ENSURE_RESULTS_KEY, []).extend(rows)

        bound = rp.PlanHooks(**{**hooks.hooks().__dict__, "report": report})
        return rp.EndpointPlan(specs, levels, hooks=bound, execution_id=record.execution_id)

    return factory


def _run(steps, hooks: _Hooks, tmp_path, gates: dict[str, bool] | None = None, **kwargs: Any):
    record = get_execution_registry().create(workflow_name="w", user_id="alice")
    for gate, approved in (gates or {}).items():
        record.gate_decisions[gate] = {"approved": approved, "approver": "bob"}
    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": steps},
        router=hooks.router,
        project_id="p",
        endpoint_plan=_factory(hooks),
        **kwargs,
    )
    return record


def test_runner_starts_a_gated_consumer_only_after_approval(runner, tmp_path, monkeypatch):
    monkeypatch.setenv(rp.STRICT_ENV, "1")  # every step finds the dispatch's plan
    hooks = _Hooks()

    record = _run(
        [_plain("prep"), _gate("approve", ["prep"]), _seg("seg", after=["approve"])],
        hooks,
        tmp_path,
        gates={"approve": True},
    )

    assert record.status == "succeeded", record.error
    assert ORDER == ["plain", "ensure:hmae", "run:http://v"]
    assert rp.plan_for(record) is rp._NULL  # cleared in the finally


def test_runner_rejected_gate_starts_nothing(runner, tmp_path):
    hooks = _Hooks()

    record = _run(
        [_gate("approve"), _seg("seg", after=["approve"])],
        hooks,
        tmp_path,
        gates={"approve": False},
    )

    assert record.status == "failed"
    assert hooks.ensures == []


def test_runner_before_step_fires_when_the_predecessor_wave_starts(runner, tmp_path):
    hooks = _Hooks()

    record = _run(
        [
            _plain("a"),
            _plain("b", ["a"]),
            _seg("seg", after=["b"], endpoint={"start": "before_step"}),
        ],
        hooks,
        tmp_path,
    )

    assert record.status == "succeeded", record.error
    assert ORDER == ["plain", "ensure:hmae", "plain", "run:http://v"]


def test_catch_up_ensure_when_step_reaches_routing_unfired(runner, tmp_path):
    """The run-start ensure failed (relay unreachable): the step's own
    catch-up starts the endpoint and the step waits for it. Before slice 3
    nothing asked again, and the step failed at once with no endpoint."""
    started: list[bool] = []
    hooks = _Hooks(
        _router(lambda *_a: {"litellm_url": "http://v", "job_id": "j1"} if started else None)
    )
    hooks.raise_once = True
    plain_ensure = hooks._ensure

    def ensure_then_up(specs, policies):
        rows = plain_ensure(specs, policies)
        started.append(True)
        return rows

    hooks._ensure = ensure_then_up  # type: ignore[method-assign]

    record = _run([_seg("seg")], hooks, tmp_path)

    assert record.status == "succeeded", record.error
    assert len(hooks.ensures) == 2


def test_refused_key_fails_only_its_steps_siblings_continue(runner, tmp_path):
    def endpoint(name, *_a):
        return {"litellm_url": "http://sam", "job_id": "js"} if name == "sam" else None

    hooks = _Hooks(_router(endpoint))
    hooks.outcomes["hmae"] = ["refused"]

    record = _run(
        [_seg("seg_a", "hmae", after=[]), _seg("seg_b", "sam", after=[])], hooks, tmp_path
    )

    assert record.status == "failed"
    assert record.steps["seg_b"].status == "succeeded"
    assert record.steps["seg_a"].status == "failed"
    assert "endpoint for hmae was refused: refused here" in str(record.steps["seg_a"].error)


def test_legacy_prelaunch_param_still_runs(runner, tmp_path):
    seen: list[str] = []
    record = get_execution_registry().create(workflow_name="w", user_id="alice")

    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": [_seg("seg")]},
        router=_router(),
        project_id="p",
        prelaunch=lambda rec: seen.append(rec.execution_id),
    )

    assert record.status == "succeeded", record.error
    assert seen == [record.execution_id]


def test_runner_without_a_factory_calls_no_ensure(runner, tmp_path, monkeypatch):
    def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("no ensure without a plan")

    monkeypatch.setattr(ensure, "ensure_step_endpoints", never)
    record = get_execution_registry().create(workflow_name="w", user_id="alice")

    run_workflow_record(
        record,
        source_path=str(tmp_path),
        workflow_json={"name": "w", "steps": [_seg("seg")]},
        router=_router(),
        project_id="p",
        endpoint_plan=lambda *_a: None,
    )

    assert record.status == "succeeded", record.error


# ── slice 5: the plan's read-only step states (the run's serving status) ──


def test_step_states_say_deferred_until_the_gate_passes():
    plan, _fake = _plan(
        [_plain("prep"), _gate("approve", ["prep"]), _seg("seg", after=["approve"])]
    )
    plan.initial()
    before = plan.step_states()["seg"]
    plan.step_done("approve", None, True)
    after = plan.step_states()["seg"]

    assert before == {
        "start": "after_gate",
        "ready": False,
        "attempted": False,
        "fired": False,
        "gates_pending": ["approve"],
    }
    assert (after["ready"], after["attempted"], after["fired"], after["gates_pending"]) == (
        True,
        True,
        True,
        [],
    )


def test_plan_step_states_of_a_record_never_raises(monkeypatch):
    record = types.SimpleNamespace(execution_id="wf-9", dispatch_token="t", status="running")
    monkeypatch.setenv(rp.STRICT_ENV, "1")
    assert rp.plan_step_states(record) == {}  # no plan: strict mode does not raise

    plan, _fake = _plan([_seg("seg")])
    rp.register_plan(record, plan)
    try:
        assert rp.plan_step_states(record)["seg"]["start"] == "at_trigger"
        monkeypatch.setattr(plan, "step_states", lambda: 1 / 0)
        assert rp.plan_step_states(record) == {}
    finally:
        rp.forget_plan(record)
