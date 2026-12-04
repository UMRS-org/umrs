"""A step's ``endpoint`` block (umrs_protocol.endpoint_policy, 2026-12-05)."""

from __future__ import annotations

import pytest

from umrs_protocol.endpoint_policy import (
    DEFAULT_KEEP,
    MAX_SERVE_SEC,
    EndpointPolicy,
    endpoint_policy_problems,
    is_gate_step,
    merge_policies,
    parse_duration_seconds,
    parse_endpoint_policy,
)


def test_parse_full_block():
    policy = parse_endpoint_policy(
        {"serve": "2h", "start": "before_step", "lead": "10m", "keep": "window", "variant": "128k"},
        "seg",
    )
    assert policy == EndpointPolicy(
        serve_sec=7200, start="before_step", lead_sec=600, keep="window", variant="128k"
    )


def test_absent_block_is_none_and_empty_block_takes_the_defaults():
    assert parse_endpoint_policy(None, "seg") is None
    policy = parse_endpoint_policy({}, "seg")
    # start stays unset: the run plan resolves it from the graph (after_gate
    # with an upstream gate, else at_trigger); keep defaults to "run".
    assert policy == EndpointPolicy(serve_sec=None, start=None, lead_sec=0, keep="run")
    assert DEFAULT_KEEP == "run"


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [
        (90, 90),
        ("90", 90),
        ("45s", 45),
        ("30m", 1800),
        ("2h", 7200),
        ("1d", 86400),
        (" 3h ", 10800),
    ],
)
def test_duration_grammar(raw, seconds):
    assert parse_duration_seconds(raw) == seconds


@pytest.mark.parametrize("raw", [True, "2 hours", "1.5h", "-5", "h", "", None, 1.5, "2w"])
def test_duration_grammar_refuses(raw):
    with pytest.raises(ValueError, match="duration"):
        parse_duration_seconds(raw)


def test_lead_requires_before_step():
    with pytest.raises(ValueError, match=r"Step 'seg': endpoint.lead needs start: before_step"):
        parse_endpoint_policy({"lead": "5m", "start": "after_gate"}, "seg")
    with pytest.raises(ValueError, match="endpoint.lead"):
        parse_endpoint_policy({"lead": "5m"}, "seg")


def test_unknown_policy_key_refused():
    with pytest.raises(ValueError, match=r"Step 'seg': endpoint has unknown key\(s\) server"):
        parse_endpoint_policy({"server": "2h"}, "seg")


@pytest.mark.parametrize(
    ("block", "field"),
    [
        ({"serve": 0}, "endpoint.serve"),
        ({"serve": MAX_SERVE_SEC + 1}, "endpoint.serve"),
        ({"serve": "soon"}, "endpoint.serve"),
        ({"start": "now"}, "endpoint.start"),
        ({"keep": "forever"}, "endpoint.keep"),
        ({"variant": "a b"}, "endpoint.variant"),
        ({"variant": 7}, "endpoint.variant"),
    ],
)
def test_each_bad_field_is_named(block, field):
    with pytest.raises(ValueError, match=rf"Step 'seg': {field}"):
        parse_endpoint_policy(block, "seg")


def test_a_non_object_block_is_refused():
    with pytest.raises(ValueError, match="endpoint must be an object"):
        parse_endpoint_policy("2h", "seg")


def test_serve_bounds():
    assert parse_endpoint_policy({"serve": MAX_SERVE_SEC}, "s").serve_sec == MAX_SERVE_SEC
    assert parse_endpoint_policy({"serve": "30d"}, "s").serve_sec == MAX_SERVE_SEC


def test_merge_rules():
    a = EndpointPolicy(serve_sec=3600, start="after_gate", keep="run", variant="v1")
    b = EndpointPolicy(serve_sec=7200, start="at_trigger", lead_sec=60, keep="window")
    merged = merge_policies(a, b)
    assert merged == EndpointPolicy(
        serve_sec=7200, start="after_gate", lead_sec=60, keep="window", variant="v1"
    )
    # None is the lowest serve; run + run stays run.
    assert merge_policies(EndpointPolicy(), EndpointPolicy(serve_sec=60)).serve_sec == 60
    assert merge_policies(EndpointPolicy(serve_sec=60), EndpointPolicy()).serve_sec == 60
    assert merge_policies(EndpointPolicy(), EndpointPolicy()).keep == "run"


def test_is_gate_step_both_spellings():
    assert is_gate_step({"gate": True})
    assert is_gate_step({"manual_gate": True})
    assert not is_gate_step({"name": "x"})


def test_to_dict_omits_defaults():
    assert EndpointPolicy().to_dict() == {}
    assert EndpointPolicy(serve_sec=60, keep="window", variant="v").to_dict() == {
        "serve": 60,
        "keep": "window",
        "variant": "v",
    }


def _codes(step, upstream_gates=None):
    return [p["code"] for p in endpoint_policy_problems(step, "steps[0]", upstream_gates)]


_ROUTED = {"name": "s", "model_type": "vision"}
_AFTER_GATE = {**_ROUTED, "endpoint": {"start": "after_gate"}}


@pytest.mark.parametrize(
    ("step", "upstream_gates", "codes"),
    [
        (_ROUTED, None, []),
        ({**_ROUTED, "endpoint": {"serve": "1h"}}, None, []),
        ({**_ROUTED, "endpoint": {"serve": "x"}}, None, ["bad_endpoint"]),
        ({"name": "g", "gate": True, "endpoint": {}}, None, ["endpoint_on_gate"]),
        ({"name": "g", "manual_gate": True, "endpoint": {}}, None, ["endpoint_on_gate"]),
        ({"name": "s", "endpoint": {}}, None, ["endpoint_without_model"]),
        ({"name": "s", "model": "m", "endpoint": {}}, None, ["endpoint_unrouted"]),
        (_AFTER_GATE, False, ["after_gate_without_gate"]),
        (_AFTER_GATE, True, []),
        (_AFTER_GATE, None, []),
    ],
)
def test_problems(step, upstream_gates, codes):
    assert _codes(step, upstream_gates) == codes


def test_effective_start_resolves_from_the_graph():
    from umrs_protocol.endpoint_policy import EndpointPolicy, effective_start

    assert effective_start(None, False) == "at_trigger"
    assert effective_start(EndpointPolicy(), True) == "after_gate"
    assert effective_start(EndpointPolicy(start="before_step"), True) == "before_step"
    assert effective_start(EndpointPolicy(start="at_trigger"), True) == "at_trigger"


def test_upstream_gate_map_is_public():
    from umrs_protocol.workflow_package import upstream_gate_map

    steps = [
        {"name": "a", "entrypoint": "m:A"},
        {"name": "g", "entrypoint": "m:G", "gate": True},
        {"name": "b", "entrypoint": "m:B"},
    ]
    assert upstream_gate_map(steps) == {"a": False, "g": False, "b": True}


def _chain(n: int, gate_at: int | None = None) -> list[dict]:
    """A ``depends_on`` chain s0 <- s1 <- ... listed last step first."""
    steps = [
        {
            "name": f"s{i}",
            "entrypoint": "m:S",
            "depends_on": [f"s{i - 1}"] if i else [],
            **({"gate": True} if i == gate_at else {}),
        }
        for i in range(n)
    ]
    return steps[::-1]


def test_upstream_gate_map_handles_a_deep_chain():
    """Before, the closure recursed once per level: a 1000-step chain listed
    in reverse raised RecursionError on upload and on trigger."""
    from umrs_protocol.workflow_package import upstream_gate_map, workflow_package_problems

    gates = upstream_gate_map(_chain(1000, gate_at=3))

    assert [gates[f"s{i}"] for i in (0, 3, 4, 999)] == [False, False, True, True]
    # The upload check as a whole: 600 is what the (older, recursive) cycle
    # check handled before; the gate closure must not lower it.
    workflow_package_problems({"name": "deep", "steps": _chain(600)})


def test_upstream_gate_map_survives_a_cycle():
    from umrs_protocol.workflow_package import upstream_gate_map

    steps = [
        {"name": "a", "entrypoint": "m:A", "depends_on": ["b"]},
        {"name": "b", "entrypoint": "m:B", "depends_on": ["a"]},
        {"name": "c", "entrypoint": "m:C", "depends_on": ["b"], "gate": True},
        {"name": "d", "entrypoint": "m:D", "depends_on": ["c"]},
    ]
    assert upstream_gate_map(steps) == {"a": False, "b": False, "c": False, "d": True}
