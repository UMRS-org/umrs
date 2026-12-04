"""The upload contract checks a step's ``endpoint`` block (2026-12-05).

A malformed block, or one on a gate step, refuses the upload by step name;
advice (no model to start, ``after_gate`` with no gate upstream, a key the
platform does not read, steps that share an endpoint but ask different
``serve``, a variant this site's roster does not serve) never refuses.
"""

from __future__ import annotations

import json
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from umrs.server import file_handling
from umrs.server.file_handling import handle_upload_workflow

from umrs_protocol.endpoint_policy import MAX_SERVE_SEC, parse_duration_seconds
from umrs_protocol.workflow_package import workflow_package_problems


def _step(name: str, deps: list[str], **extra: Any) -> dict[str, Any]:
    return {"name": name, "entrypoint": "steps:S", "depends_on": deps, **extra}


def _workflow(*steps: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "ep",
        "version": "1.0.0",
        "description": "Segments, after a review, then measures.",
        "source": {"type": "local_path", "path": "."},
        "steps": list(steps),
    }


def _codes(workflow: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(p.code, p.severity, p.where) for p in workflow_package_problems(workflow)]


def _zip(tmp_path: Path, workflow: dict) -> str:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("workflow.json", json.dumps(workflow))
        zf.writestr("steps.py", "class S: pass\n")
    path = tmp_path / "upload.zip"
    path.write_bytes(buffer.getvalue())
    return str(path)


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **_kw: pytest.fail(f"host process {a!r}"))
    monkeypatch.delenv("UMRS_PROVISION_ROSTER", raising=False)  # no roster unless published


def _upload(tmp_path, workflow):
    return handle_upload_workflow("alice", _zip(tmp_path, workflow), "ep")


VISION = {"model_type": "vision", "requires": ["vision"]}


def test_upload_refuses_bad_endpoint_by_step_name(tmp_path):
    wf = _workflow(_step("seg", [], **VISION, endpoint={"serve": "soon"}))
    ok, dest, message = _upload(tmp_path, wf)
    assert not ok and dest is None
    assert 'steps[0] "seg".endpoint' in message
    assert "endpoint.serve" in message


def test_endpoint_on_gate_refused(tmp_path):
    wf = _workflow(
        {"name": "review", "gate": True, "depends_on": [], "endpoint": {"serve": "1h"}},
        _step("seg", ["review"], **VISION),
    )
    ok, _dest, message = _upload(tmp_path, wf)
    assert not ok
    assert 'steps[0] "review".endpoint: a gate step starts no endpoint' in message


def test_after_gate_without_upstream_gate_warns():
    wf = _workflow(_step("seg", [], **VISION, endpoint={"start": "after_gate"}))
    assert ("after_gate_without_gate", "warning", 'steps[0] "seg".endpoint.start') in _codes(wf)


def test_after_gate_with_a_gate_upstream_through_a_chain_is_quiet():
    wf = _workflow(
        {"name": "review", "gate": True, "depends_on": []},
        _step("prep", ["review"]),
        _step("seg", ["prep"], **VISION, endpoint={"start": "after_gate"}),
    )
    assert _codes(wf) == []


def test_upstream_gate_follows_the_linear_chain_without_depends_on():
    wf = _workflow(
        {"name": "review", "manual_gate": True, "entrypoint": "steps:S"},
        {"name": "seg", "entrypoint": "steps:S", **VISION, "endpoint": {"start": "after_gate"}},
    )
    codes = {c for c, _s, _w in _codes(wf)}
    assert "missing_depends_on" in codes  # an upload spells the graph out
    assert "after_gate_without_gate" not in codes


def test_unknown_step_key_warns(tmp_path):
    wf = _workflow(_step("seg", [], **VISION, endpoints={"serve": "1h"}))
    assert ("unknown_step_key", "warning", 'steps[0] "seg".endpoints') in _codes(wf)
    ok, _dest, notice = _upload(tmp_path, wf)
    assert ok and "endpoints: not a step key the platform reads" in notice


def test_unknown_step_key_ignores_runner_raw_keys():
    wf = _workflow(
        {
            "name": "review",
            "manual_gate": True,
            "gate_timeout_seconds": 60,
            "description": "a person checks the input",
            "entrypoint": "steps:S",
            "depends_on": [],
        },
        _step(
            "seg",
            ["review"],
            **VISION,
            model="m",
            lora="a",
            image="x.sif",
            routing_hints={},
            stage_inputs={},
            max_retries=1,
            retry_delay=2,
            timeout_seconds=5,
            config={},
            extends="s@1",
        ),
    )
    assert [c for c in _codes(wf) if c[0] == "unknown_step_key"] == []


def test_serve_merged_warns():
    wf = _workflow(
        _step("a", [], **VISION, endpoint={"serve": "1h"}),
        _step("b", ["a"], **VISION, endpoint={"serve": "3h"}),
        _step("c", ["b"], model_type="llm", endpoint={"serve": "1h"}),
    )
    merged = [w for c, _s, w in _codes(wf) if c == "endpoint_serve_merged"]
    assert merged == ['steps[0] "a".endpoint.serve']


def test_endpoint_without_model_and_model_only_warn():
    wf = _workflow(
        _step("a", [], endpoint={}),
        _step("b", ["a"], model="m", endpoint={}),
    )
    codes = [c for c, _s, _w in _codes(wf)]
    assert codes == ["endpoint_without_model", "endpoint_unrouted"]


def test_serve_bounds_match_endpoints_max():
    from umrs.api.endpoints import MAX_SERVE_FIELD_SEC

    assert MAX_SERVE_SEC == MAX_SERVE_FIELD_SEC


@pytest.mark.parametrize("raw", ["45", "45s", "30m", "2h", "1d", 90])
def test_the_cli_duration_parser_agrees_with_the_shared_grammar(raw):
    from umrs.client.control_commands import parse_duration_seconds as cli_parse

    assert cli_parse(raw) == parse_duration_seconds(raw)


@pytest.mark.parametrize(
    ("raw", "seconds"), [("30 minutes", 1800), ("2 hours", 7200), ("1 day", 86400)]
)
def test_the_cli_duration_parser_keeps_its_long_units(raw, seconds):
    from umrs.client.control_commands import parse_duration_seconds as cli_parse

    assert cli_parse(raw) == seconds


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ("", "must not be empty"),
        ("soon", "Invalid ttl"),
        (True, "positive duration"),
        (0, "must be positive"),
    ],
)
def test_the_cli_duration_parser_keeps_its_messages(raw, needle):
    from umrs.client.control_commands import parse_duration_seconds as cli_parse

    with pytest.raises(ValueError, match=needle):
        cli_parse(raw, field_name="ttl")


def _roster(monkeypatch, tmp_path: Path, *entries: dict[str, Any]) -> None:
    """Publish a real roster file: an entry's variant is its ``name``."""
    path = tmp_path / "roster.yaml"
    path.write_text(json.dumps({"endpoints": list(entries)}))  # JSON is YAML
    monkeypatch.setenv("UMRS_PROVISION_ROSTER", str(path))


def test_unknown_variant_is_advice_not_a_refusal(tmp_path, monkeypatch):
    """Before, a real roster (variant = an entry's ``name``) gave no advice
    at all: the check read a ``variant`` key no entry has."""
    _roster(monkeypatch, tmp_path, {"model": "hmae", "name": "128k"})
    wf = _workflow(_step("seg", [], **VISION, model="hmae", endpoint={"variant": "1m"}))
    ok, _dest, notice = _upload(tmp_path, wf)
    assert ok
    assert 'steps[0] "seg".endpoint.variant: "1m"' in notice
    assert "endpoint_variant_unknown_here" in notice


def test_a_served_variant_gets_no_advice(monkeypatch, tmp_path):
    _roster(monkeypatch, tmp_path, {"model": "hmae", "name": "128k"})
    with_model = {"steps": [{"name": "s", "model": "hmae", "endpoint": {"variant": "128k"}}]}
    any_model = {"steps": [{"name": "s", "model_type": "llm", "endpoint": {"variant": "128k"}}]}
    assert file_handling._variant_advice(with_model) == []
    assert file_handling._variant_advice(any_model) == []


def test_no_roster_no_variant_advice():
    wf = {"steps": [{"name": "s", "model": "hmae", "endpoint": {"variant": "1m"}}]}
    assert file_handling._variant_advice(wf) == []
