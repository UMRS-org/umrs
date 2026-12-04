"""The trigger's endpoint overrides are a platform parameter (2026-12-05).

``endpoint_overrides`` (``r4 workflow run --serve-for / --keep-endpoints``)
is injected by the platform: a workflow's parameter schema never has to
declare it (api/workflows), and a trigger parameter of that name never
becomes a step config key (workflow_runner). Both sets name it through the
one protocol constant. The r4 client's ``INJECTED_PARAMETER_KEYS``
(r4-contracts) is checked by the superproject.
"""

from __future__ import annotations

from umrs.api.workflows import _PLATFORM_INJECTED_PARAMS, _params_validation_view
from umrs.server.workflow_runner import _PARAM_RESERVED_KEYS, _assemble_step_config

from umrs_protocol.endpoint_policy import ENDPOINT_OVERRIDES_KEY


def test_injected_params_parity():
    assert ENDPOINT_OVERRIDES_KEY == "endpoint_overrides"
    assert ENDPOINT_OVERRIDES_KEY in _PLATFORM_INJECTED_PARAMS
    assert ENDPOINT_OVERRIDES_KEY in _PARAM_RESERVED_KEYS


def test_a_closed_schema_accepts_the_overrides():
    schema = {"type": "object", "properties": {"x": {}}, "additionalProperties": False}
    params = {"x": 1, ENDPOINT_OVERRIDES_KEY: {"serve_sec": 3600}}
    assert _params_validation_view(params, schema) == {"x": 1}


def test_the_overrides_never_become_a_step_config_key():
    params = {"x": 1, ENDPOINT_OVERRIDES_KEY: {"keep": "window"}}
    config = _assemble_step_config({"name": "s", "config": {}}, params)
    assert ENDPOINT_OVERRIDES_KEY not in config
    assert config["x"] == 1
    assert config["_workflow_params"][ENDPOINT_OVERRIDES_KEY] == {"keep": "window"}
