"""Slice 5a: a run's serving status (``execution.serving``) projection.

Every row is built from an allowlist, as the RUN (its own user in its own
project, never admin) may see it; the release/keep facts come from the
run-release store (ADR-123 slice 2) and ``deferred`` from the run's live
endpoint plan (slice 3).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import pytest
from umrs.orchestrator.endpoint_access import ACCESS_BASE_KEY, OWNER_BASE, EndpointCaller
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.serve_window import (
    HARD_DEADLINE_KEY,
    SERVE_CEILING_SEC_KEY,
    SERVE_SEC_KEY,
    start_clock,
)
from umrs.orchestrator.service_controller import DIGEST_KEY
from umrs.server import workflow_serving_view as sv

RUN = "wf-run-1"
PROJ = "proj-a"
USER = "alice"
NOW = datetime(2026, 12, 5, 12, 0, 0)
API_BASE = "http://node-7.internal:4111/v1"
TRANSPORT = ("node-7", "4111", "litellm_url", "assistant_url", "backend_job_id", "api_base", "http")


@pytest.fixture
def reg() -> EndpointRegistry:
    return EndpointRegistry()


def _row(
    reg: EndpointRegistry,
    job: str,
    *,
    model: str = "sam3.1",
    project: str = PROJ,
    owner: str = USER,
    status: EndpointStatus = EndpointStatus.READY,
    metadata: dict[str, Any] | None = None,
    variant: str | None = None,
    ttl: int = 0,
) -> Any:
    reg.register(
        project_id=project,
        model=model,
        job_id=job,
        host="node-7.internal",
        port=4111,
        backend="slurm",
        ttl_sec=ttl,
        metadata={"owner_id": owner, **(metadata or {})},
        variant=variant,
    )
    ep = reg.get_by_job_id(job)
    ep.status = status
    ep.backend_job_id = "slurm-998877"
    return ep


def _hard(reg: EndpointRegistry, job: str, *, ready: bool, **kw: Any) -> Any:
    meta = {HARD_DEADLINE_KEY: True, SERVE_SEC_KEY: 7200, SERVE_CEILING_SEC_KEY: 9000}
    status = EndpointStatus.READY if ready else EndpointStatus.PROVISIONING
    ep = _row(reg, job, metadata={**meta, **kw.pop("metadata", {})}, status=status, **kw)
    if ready:
        start_clock(ep, NOW - timedelta(minutes=48))
    return ep


def _scope(reg: EndpointRegistry, **kw: Any) -> sv.ViewScope:
    user = kw.get("user", USER)
    project = kw.get("project", PROJ)
    return sv.ViewScope(
        lookup=kw.get("lookup", reg.get_by_job_id),
        release_views=lambda jobs: reg.run_release.views(jobs),
        caller=EndpointCaller(user_id=user, project_id=project),
        run_project=project,
        run_user=user,
        execution_id=RUN,
        terminal=kw.get("terminal", False),
        now=NOW,
        keys=kw.get("keys"),
    )


def _entry(model: str | None = "sam3.1", **policy: Any) -> dict[str, Any]:
    base = {
        "serve_sec": None,
        "start": "at_trigger",
        "lead_sec": 0,
        "keep": "run",
        "keep_source": "default",
    }
    return {
        "model": model,
        "variant": None,
        "requires": ["vision"],
        "model_type": "vision",
        "policy": {**base, **policy},
    }


def _routed(job: str, model: str = "sam3.1") -> dict[str, Any]:
    return {
        "resolved_via": "registry_capability",
        "endpoint_id": job,
        "model": model,
        "api_base": API_BASE,
        "api_key": "<redacted>",
    }


def _results(plan=None, routing=None, ensure=None) -> dict[str, Any]:
    out: dict[str, Any] = {"steps": {}}
    if plan is not None:
        out["_serving_plan"] = plan
    if routing is not None:
        out["_routing"] = routing
    if ensure is not None:
        out["_endpoint_ensure"] = ensure
    return out


def _view(reg, results, waits=None, plan_states=None, **kw) -> dict[str, Any]:
    return sv.serving_projection(results, waits or {}, _scope(reg, **kw), plan_states)


def _only(view: dict[str, Any]) -> dict[str, Any]:
    (row,) = view["endpoints"]
    return row


# ── origin and visibility ─────────────────────────────────────────────────


def test_started_by_this_run_full_has_job_id(reg):
    _hard(reg, "ep-7f3a", ready=True, metadata={"started_by_run": RUN})
    view = _view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-7f3a")}))

    row = _only(view)
    assert (row["key"], row["origin"], row["visibility"], row["job_id"]) == (
        "e1",
        "started",
        "full",
        "ep-7f3a",
    )
    assert (row["status"], row["hard_deadline"], row["serve_remaining_sec"]) == (
        "ready",
        True,
        72 * 60,
    )
    assert view["steps"] == {"seg": {"endpoint": "e1", "phase": "routed"}}
    assert view["v"] == 1 and view["run_terminal"] is False


def test_started_by_earlier_run_is_reused(reg):
    _row(reg, "ep-old", metadata={"started_by_run": "wf-earlier"})
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-old")})))
    assert (row["origin"], row["visibility"]) == ("reused", "full")


def test_service_replica_started_by_run_is_shared_without_job_id(reg):
    _row(
        reg,
        "svc-1",
        project="platform",
        owner="svcuser",
        metadata={DIGEST_KEY: "abc", "access": ["system"]},
    )
    ensure = [
        {
            "via": "service",
            "outcome": "provisioned",
            "model": "sam3.1",
            "job_id": "svc-1",
            "steps": ["seg"],
        }
    ]
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("svc-1")}, ensure)))
    assert (row["origin"], row["visibility"], row["keep"]) == ("started", "shared", "service")
    assert "job_id" not in row and "release" not in row


def test_shared_owner_base_row_hides_ids_ceiling_expiry_error(reg):
    ep = _hard(
        reg,
        "ep-bob",
        ready=True,
        owner="bob",
        metadata={ACCESS_BASE_KEY: OWNER_BASE, "access": [f"user:{USER}"]},
    )
    ep.error_message = "upstream hiccup"
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-bob")})))
    assert row["visibility"] == "shared"
    assert set(row) == {
        "key",
        "model",
        "variant",
        "origin",
        "visibility",
        "status",
        "hard_deadline",
        "serve_remaining_sec",
        "steps",
    }


def test_admin_viewer_sees_run_scope(reg):
    """The view is the run's, whoever reads it: no admin flag reaches it,
    so another user's owner-base row stays shared (no job id)."""
    _row(
        reg,
        "ep-bob",
        owner="bob",
        metadata={ACCESS_BASE_KEY: OWNER_BASE, "access": [f"user:{USER}"]},
    )

    class _Record:
        execution_id = RUN
        user_id = USER
        params = {"project_id": PROJ}
        results = _results({"seg": _entry()}, {"seg": _routed("ep-bob")})
        steps: dict[str, Any] = {}

        def is_terminal(self) -> bool:
            return False

    view = sv.safe_serving(_Record(), None, registry=reg, now=NOW)
    row = _only(view)
    assert row["visibility"] == "shared" and "job_id" not in row


def test_cannot_use_row_is_hidden(reg):
    _row(reg, "ep-x", project="proj-other", owner="carol")
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-x")})))
    assert row == {
        "key": "e1",
        "model": "sam3.1",
        "origin": "reused",
        "visibility": "hidden",
        "steps": ["seg"],
    }


def _case(reg, kind: str) -> dict[str, Any]:
    """One run whose single step lands on a row of *kind*."""
    if kind == "full":
        _hard(reg, "ep-1", ready=True, metadata={"started_by_run": RUN})
        return _results({"seg": _entry()}, {"seg": _routed("ep-1")})
    if kind == "shared":
        _row(
            reg,
            "ep-1",
            owner="bob",
            metadata={ACCESS_BASE_KEY: OWNER_BASE, "access": [f"user:{USER}"]},
        )
        return _results({"seg": _entry()}, {"seg": _routed("ep-1")})
    if kind == "hidden":
        _row(reg, "ep-1", project="proj-other", owner="carol")
        return _results({"seg": _entry()}, {"seg": _routed("ep-1")})
    if kind == "gone":
        return _results({"seg": _entry()}, {"seg": _routed("ep-1")})
    if kind == "external":
        route = {"resolved_via": "explicit_config", "api_base": API_BASE, "model": "m"}
        return _results({"seg": _entry()}, {"seg": route})
    ensure = [
        {
            "via": "none",
            "outcome": kind,
            "model": "sam3.1",
            "job_id": None,
            "steps": ["seg"],
            "error": f"no at {API_BASE}",
        }
    ]
    return _results({"seg": _entry()}, {}, ensure)


@pytest.mark.parametrize(
    "kind", ["full", "shared", "hidden", "gone", "external", "refused", "failed", "weird"]
)
def test_never_leaks_transport_fields(reg, kind):
    view = _view(reg, _case(reg, kind))
    text = json.dumps(view)
    assert not [word for word in TRANSPORT if word in text], text


@pytest.mark.parametrize(
    "via", ["explicit_config", "env_fallback", "env_fallback_after_error", "mock"]
)
def test_external_route_no_lookup(reg, via):
    calls: list[str] = []

    def lookup(job: str) -> Any:
        calls.append(job)
        return None

    route = {"resolved_via": via, "endpoint_id": "ep-9", "model": "m1", "api_base": API_BASE}
    view = _view(reg, _results({"seg": _entry()}, {"seg": route}), lookup=lookup)
    assert calls == []
    assert _only(view) == {
        "key": "e1",
        "model": "m1",
        "origin": "external",
        "visibility": "full",
        "steps": ["seg"],
    }


def test_alias_step_and_served_name_are_one_row(reg):
    _row(reg, "svc-1", model="SAM3.1", metadata={"started_by_run": RUN})
    plan = {"a": _entry("svc-vision2"), "b": _entry(None)}
    routing = {"a": _routed("svc-1", "SAM3.1"), "b": _routed("svc-1", "SAM3.1")}
    view = _view(reg, _results(plan, routing))
    assert _only(view)["steps"] == ["a", "b"]
    assert view["steps"]["a"]["endpoint"] == view["steps"]["b"]["endpoint"] == "e1"


def test_same_model_two_endpoints_two_rows(reg):
    _row(reg, "ep-1", metadata={"started_by_run": RUN})
    _row(reg, "ep-2")
    plan = {"a": _entry(), "b": _entry()}
    view = _view(reg, _results(plan, {"a": _routed("ep-1"), "b": _routed("ep-2")}))
    assert [(r["key"], r["job_id"], r["steps"]) for r in view["endpoints"]] == [
        ("e1", "ep-1", ["a"]),
        ("e2", "ep-2", ["b"]),
    ]


def test_keys_stable_when_later_step_routes(reg):
    _row(reg, "ep-1", metadata={"started_by_run": RUN})
    _row(reg, "ep-2", model="qwen", status=EndpointStatus.PROVISIONING)
    plan = {"a": _entry(), "b": _entry("qwen")}
    ensure = [
        {"via": "user", "outcome": "provisioned", "model": "qwen", "job_id": "ep-2", "steps": ["b"]}
    ]
    before = _view(reg, _results(plan, {"a": _routed("ep-1")}, ensure))
    after = _view(reg, _results(plan, {"a": _routed("ep-1"), "b": _routed("ep-2", "qwen")}, ensure))
    keys = [{r["job_id"]: r["key"] for r in v["endpoints"]} for v in (before, after)]
    assert keys[0] == keys[1] == {"ep-1": "e1", "ep-2": "e2"}


@pytest.mark.parametrize(
    ("outcome", "origin"),
    [
        ("provisioned", "started"),
        ("present", "reused"),
        ("forbidden", "refused"),
        ("failed", "refused"),
        ("refused", "refused"),
        ("no_service", None),
    ],
)
def test_ensure_outcomes_map(reg, outcome, origin):
    ensure = [
        {"via": "none", "outcome": outcome, "model": "sam3.1", "job_id": None, "steps": ["seg"]}
    ]
    view = _view(reg, _results({"seg": _entry()}, {}, ensure))
    if origin is None:  # the relay serves no such model: no row, the plan's step
        assert view["endpoints"] == []
        assert view["steps"]["seg"]["endpoint"] is None
        return
    assert _only(view)["origin"] == origin


def test_requires_only_step_model_null(reg):
    view = _view(reg, _results({"report": {**_entry(None), "requires": ["llm"]}}))
    assert view["endpoints"] == []
    assert view["steps"]["report"] == {
        "endpoint": None,
        "phase": "planned",
        "model": None,
        "requires": ["llm"],
    }


def test_terminal_run_planned_becomes_not_run(reg):
    view = _view(reg, _results({"seg": _entry()}), terminal=True)
    assert view["steps"]["seg"]["phase"] == "not_run"
    assert view["run_terminal"] is True


def test_terminal_run_live_keep_run_release_pending(reg):
    _row(reg, "ep-1", metadata={"started_by_run": RUN})
    reg.run_release.mark_run_started("ep-1", RUN, "tok", USER, PROJ, "run", lease=True)
    results = _results({"seg": _entry()}, {"seg": _routed("ep-1")})

    live = _only(_view(reg, results))
    reg.run_release.drop_leases_of(RUN, "tok")  # the run's end
    ended = _only(_view(reg, results, terminal=True))

    assert (live["keep"], live["keep_source"], "release" in live) == ("run", "default", False)
    assert (ended["keep"], ended["release"]) == ("run", "pending")


def test_release_releasing_and_kept_come_from_the_store(reg):
    _row(reg, "ep-1", metadata={"started_by_run": RUN})
    _row(reg, "ep-2", metadata={"started_by_run": RUN})
    store = reg.run_release
    store.mark_run_started("ep-1", RUN, "tok", USER, PROJ, "run")
    store.mark_run_started("ep-2", RUN, "tok", USER, PROJ, "run")
    assert store.claim("ep-1")
    store.keep("ep-2", USER, "demo")
    view = _view(
        reg, _results({"a": _entry(), "b": _entry()}, {"a": _routed("ep-1"), "b": _routed("ep-2")})
    )
    rows = {r["job_id"]: r for r in view["endpoints"]}
    assert (rows["ep-1"]["keep"], rows["ep-1"]["release"]) == ("run", "releasing")
    assert (rows["ep-2"]["keep"], rows["ep-2"]["keep_source"]) == ("window", "kept")
    assert "release" not in rows["ep-2"]


def test_hard_pre_ready_no_remaining(reg):
    """Guard (5a-0 is verified false: a hard row registers with ttl 0)."""
    _hard(reg, "ep-1", ready=False, metadata={"started_by_run": RUN})
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")})))
    assert (row["hard_deadline"], row["serve_remaining_sec"], row["serve_ceiling_at"]) == (
        True,
        None,
        None,
    )


def test_soft_row_expires_in_sec(reg):
    _row(reg, "ep-1", ttl=2400, metadata={"started_by_run": RUN})
    reg.get_by_job_id("ep-1").expires_at = NOW + timedelta(seconds=2400)
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")})))
    assert (row["hard_deadline"], row["expires_in_sec"], row["serve_remaining_sec"]) == (
        False,
        2400,
        None,
    )


def test_lookup_error_row_unknown(reg):
    def lookup(_job: str) -> Any:
        raise RuntimeError("registry down")

    view = _view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")}), lookup=lookup)
    assert _only(view) == {
        "key": "e1",
        "model": "sam3.1",
        "origin": "unknown",
        "visibility": "hidden",
        "steps": ["seg"],
    }


def test_mutating_routing_dict_does_not_raise(reg):
    routing = {"a": _routed("ep-1")}
    results = _results({"a": _entry(), "b": _entry()}, routing)

    def lookup(job: str) -> Any:
        routing["b"] = _routed("ep-2")  # a runner thread routes a sibling
        return reg.get_by_job_id(job)

    _row(reg, "ep-1")
    view = _view(reg, results, lookup=lookup)
    assert [r["steps"] for r in view["endpoints"]] == [["a"]]


def test_dedupes_lookups(reg):
    _row(reg, "ep-1")
    calls: list[str] = []

    def lookup(job: str) -> Any:
        calls.append(job)
        return reg.get_by_job_id(job)

    plan = {name: _entry() for name in ("a", "b", "c")}
    routing = {name: _routed("ep-1") for name in plan}
    _view(reg, _results(plan, routing), lookup=lookup)
    assert calls == ["ep-1"]


def test_policy_fields_and_keep_source_default(reg):
    _row(reg, "ep-1", metadata={"started_by_run": RUN})
    plan = {"seg": _entry(start="before_step", lead_sec=600, keep="window", keep_source="policy")}
    row = _only(_view(reg, _results(plan, {"seg": _routed("ep-1")})))
    assert (row["start"], row["lead_sec"], row["keep"], row["keep_source"]) == (
        "before_step",
        600,
        "window",
        "policy",
    )
    ensure = [
        {"via": "none", "outcome": "queued", "model": "sam3.1", "job_id": None, "steps": ["seg"]}
    ]
    planned = _only(_view(reg, _results({"seg": _entry()}, {}, ensure)))
    assert (planned["origin"], planned["keep"], planned["keep_source"], planned["start"]) == (
        "planned",
        "run",
        "default",
        "at_trigger",
    )
    assert "lead_sec" not in planned


@pytest.mark.parametrize(
    ("via", "outcome"),
    [("user", "present"), ("user", "reused"), ("service", "forbidden"), ("user", "failed")],
)
def test_ensure_only_row_not_started_has_no_keep(reg, via, outcome):
    """FAIL-OLD: a row the run reused or was refused is not governed by the
    run's keep (old: ``run`` / ``default``, or ``service`` on a refusal)."""
    ensure = [{"via": via, "outcome": outcome, "model": "sam3.1", "job_id": None, "steps": ["seg"]}]
    row = _only(_view(reg, _results({"seg": _entry()}, {}, ensure)))
    assert "keep" not in row and "keep_source" not in row
    assert row["start"] == "at_trigger"


def test_started_row_keep_is_the_merged_policy(reg):
    """FAIL-OLD: two steps of one key, a (keep: run) and b (keep: window):
    the run plan merged them (window wins) and started the row with keep
    window, writing no release row. Old: step a's ``run``/``default``."""
    _row(reg, "ep-1", metadata={"started_by_run": RUN})
    plan = {"a": _entry(), "b": _entry(keep="window", keep_source="policy", lead_sec=300)}
    ensure = [
        {
            "via": "user",
            "outcome": "provisioned",
            "model": "sam3.1",
            "job_id": "ep-1",
            "steps": ["a", "b"],
            "keep": "window",
        }
    ]
    routed = _only(_view(reg, _results(plan, {"a": _routed("ep-1")}, ensure)))
    assert (routed["keep"], routed["keep_source"], routed["lead_sec"]) == ("window", "policy", 300)
    assert routed["steps"] == ["a", "b"] and "release" not in routed
    # Before any step routes: the same row, from the ensure alone.
    waiting = _only(_view(reg, _results(plan, {}, ensure)))
    assert (waiting["keep"], waiting["keep_source"]) == ("window", "policy")


def test_merged_policy_without_ensure_keep():
    run = {"keep": "run", "keep_source": "default", "lead_sec": 0, "start": "at_trigger"}
    window = {"keep": "window", "keep_source": "trigger", "lead_sec": 0, "start": "after_gate"}
    merged = sv.merged_policy([run, window])
    assert (merged["keep"], merged["keep_source"], merged["start"]) == (
        "window",
        "trigger",
        "at_trigger",
    )
    assert sv.merged_policy([]) is None


def test_error_capped_and_cleaned(reg):
    ep = _row(reg, "ep-1", status=EndpointStatus.FAILED)
    ep.error_message = "\x1b[31mboom\x07\x9b" + "x" * 400
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")})))
    assert row["error"].startswith("[31mboom") and len(row["error"]) == 160
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in row["error"])


def test_error_redacts_locations(reg):
    ep = _row(reg, "ep-1", status=EndpointStatus.FAILED)
    ep.error_message = "probe http://node-7.internal:4111/v1/models failed; 10.0.0.7:8000 refused"
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")})))
    assert row["error"] == "probe <redacted> failed; <redacted> refused"


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        (
            "[Errno 111] Connect call failed ('10.0.0.5', 8000)",
            "[Errno 111] Connect call failed (<redacted>)",
        ),
        (
            "HTTPConnectionPool(host='10.2.3.4', port=8001): Max retries",
            "HTTPConnectionPool(host=<redacted>, port=<redacted>): Max retries",
        ),
        ("health check failed for [fe80::1]:8000", "health check failed for <redacted>"),
        ("Job 123456 failed on node gpu-n01", "Job 123456 failed on node <redacted>"),
        (
            "Cannot connect to host 10.0.0.5:8000 ssl:default",
            "Cannot connect to host <redacted> ssl:default",
        ),
        ("probe to 10.9.8.7 timed out", "probe to <redacted> timed out"),
        ("connect to fe80::1 failed", "connect to <redacted> failed"),
        ("CUDA out of memory loading sam3.1", "CUDA out of memory loading sam3.1"),
    ],
)
def test_error_redacts_every_address_form(reg, raw, cleaned):
    """FAIL-OLD: raw exception text (``mark_failed(job, str(e))``, the
    readiness probe's ``Connection error: {e}``) writes addresses as tuples,
    keyword args, bracketed IPv6 and node names: the old regexes (URL and
    ``host:port`` only) let them through."""
    ep = _row(reg, "ep-1", status=EndpointStatus.FAILED)
    ep.error_message = raw
    row = _only(_view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")})))
    assert row["error"] == cleaned
    assert sv.clean_error(raw) == cleaned


# ── step phases: waiting, gave_up, deferred ──────────────────────────────


def test_waiting_step_carries_wait_facts(reg):
    _row(
        reg,
        "ep-2",
        model="qwen",
        status=EndpointStatus.PROVISIONING,
        metadata={"started_by_run": RUN},
    )
    ensure = [
        {
            "via": "user",
            "outcome": "provisioned",
            "model": "qwen",
            "job_id": "ep-2",
            "steps": ["measure"],
        }
    ]
    gives_up = NOW.replace(tzinfo=None) + timedelta(minutes=40)
    epoch = sv._epoch(gives_up)
    waits = {
        "measure": {
            "qwen": {
                "status": "provisioning",
                "since": 1.0,
                "gives_up_at": epoch,
                "resolved": False,
                "gave_up": False,
            }
        }
    }
    view = _view(reg, _results({"measure": _entry("qwen")}, {}, ensure), waits)
    assert view["steps"]["measure"] == {
        "endpoint": "e1",
        "phase": "waiting",
        "wait": {"status": "provisioning", "since": 1.0, "gives_up_in_sec": 2400},
    }
    assert _only(view)["status"] == "provisioning"


def test_gave_up_and_terminal_drop_the_countdown(reg):
    waits = {"seg": {"sam3.1": {"status": "starting", "gives_up_at": 9e12, "gave_up": True}}}
    assert _view(reg, _results({"seg": _entry()}), waits)["steps"]["seg"]["phase"] == "gave_up"
    open_ = {"seg": {"sam3.1": {"status": "starting", "gives_up_at": 9e12}}}
    ended = _view(reg, _results({"seg": _entry()}), open_, terminal=True)["steps"]["seg"]
    assert ended == {
        "endpoint": None,
        "phase": "not_run",
        "model": "sam3.1",
        "requires": ["vision"],
    }


def test_gave_up_wait_beats_the_routing_error_the_runner_writes(reg):
    """FAIL-OLD: a wait that gives up raises StepRoutingError, and the
    runner then writes ``_routing[step] = {"resolved_via": "routing_error"}``
    (workflow_runner ``_resolve_step_decision``). Old: always
    ``routing_error``, so ``gave_up`` never showed in a real run."""
    waits = {"seg": {"sam3.1": {"status": "starting", "gives_up_at": 1.0, "gave_up": True}}}
    route = {"resolved_via": "routing_error", "error": "no endpoint", "wave_index": 0}
    gave_up = _view(reg, _results({"seg": _entry()}, {"seg": route}), waits)
    assert gave_up["steps"]["seg"]["phase"] == "gave_up"
    plain = _view(reg, _results({"seg": _entry()}, {"seg": route}))
    assert plain["steps"]["seg"]["phase"] == "routing_error"


def test_skipped_step_is_not_run_without_a_row(reg):
    """FAIL-OLD: ``_mark_wave_skipped`` writes ``resolved_via: skipped``;
    old: phase ``routed`` and an ``external`` row with no model."""
    route = {"resolved_via": "skipped", "wave_index": 1}
    view = _view(reg, _results({"seg": _entry()}, {"seg": route}), terminal=True)
    assert view["endpoints"] == []
    assert view["steps"]["seg"]["phase"] == "not_run"


def test_row_keys_survive_a_reroute_across_polls(reg):
    """FAIL-OLD: seg waits on the row its ensure started (ep-9 = e1), then
    routes to a reused row (ep-1). Old: ep-1 became e1 and ep-9 e2, so a
    client tracking rows by key moved state onto the wrong endpoint."""
    _row(reg, "ep-1")
    _row(reg, "ep-9", status=EndpointStatus.PROVISIONING, metadata={"started_by_run": RUN})
    ensure = [
        {
            "via": "user",
            "outcome": "provisioned",
            "model": "sam3.1",
            "job_id": "ep-9",
            "steps": ["seg"],
        }
    ]
    memo: dict[str, str] = {}
    first = _view(reg, _results({"seg": _entry()}, {}, ensure), keys=memo)
    later = _view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")}, ensure), keys=memo)
    assert [(r["key"], r["job_id"]) for r in first["endpoints"]] == [("e1", "ep-9")]
    assert [(r["key"], r["job_id"]) for r in later["endpoints"]] == [("e1", "ep-9"), ("e2", "ep-1")]
    assert later["steps"]["seg"]["endpoint"] == "e2"


def test_run_keys_memo_is_per_run_and_used_by_run_scope(reg):
    memo = sv.run_keys("wf-keys-a")
    assert sv.run_keys("wf-keys-a") is memo and sv.run_keys("wf-keys-b") is not memo

    class _Record:
        execution_id = "wf-keys-a"
        user_id = USER
        params = {"project_id": PROJ}
        steps: dict[str, Any] = {}

        def is_terminal(self) -> bool:
            return False

    assert sv.run_scope(_Record(), None, reg, NOW).keys is memo


def test_deferred_until_the_gate_passes(reg):
    plan = {"seg": _entry(start="after_gate")}
    states = {
        "seg": {
            "start": "after_gate",
            "ready": False,
            "attempted": False,
            "fired": False,
            "gates_pending": ["approve"],
        }
    }
    deferred = _view(reg, _results(plan), plan_states=states)["steps"]["seg"]
    states["seg"].update(ready=True, attempted=True, gates_pending=[])
    planned = _view(reg, _results(plan), plan_states=states)["steps"]["seg"]
    assert deferred == {
        "endpoint": None,
        "phase": "deferred",
        "start": "after_gate",
        "waits_for": ["approve"],
        "model": "sam3.1",
        "requires": ["vision"],
    }
    assert planned["phase"] == "planned"


def test_unreferenced_started_row_still_listed(reg):
    """A row this run's ensure started that no step routed to (it routed to
    another) still costs GPU time: it stays in the view, after the steps'."""
    _row(reg, "ep-1")
    _row(reg, "ep-9", status=EndpointStatus.PROVISIONING, metadata={"started_by_run": RUN})
    ensure = [
        {
            "via": "user",
            "outcome": "provisioned",
            "model": "sam3.1",
            "job_id": "ep-9",
            "steps": ["seg"],
        }
    ]
    view = _view(reg, _results({"seg": _entry()}, {"seg": _routed("ep-1")}, ensure))
    assert [(r["key"], r["job_id"], r["origin"], r["steps"]) for r in view["endpoints"]] == [
        ("e1", "ep-1", "reused", ["seg"]),
        ("e2", "ep-9", "started", []),
    ]


def test_empty_results_give_an_empty_block(reg):
    assert _view(reg, {}) == {"v": 1, "run_terminal": False, "endpoints": [], "steps": {}}


def test_safe_serving_never_raises(reg):
    class _Broken:
        execution_id = RUN

        @property
        def results(self) -> Any:
            raise RuntimeError("boom")

    assert sv.safe_serving(_Broken(), registry=reg) == {"v": 1, "unavailable": "error"}
