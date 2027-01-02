"""The standalone MCP role validates offers before using its injected runtime."""

from __future__ import annotations

from typing import Any

import pytest
from umrs.hosts.agent.guard import OfferRefused
from umrs.hosts.agent.mcp_role import McpRole
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.work import mcp_document
from umrs.mcp.credential_seal import InstanceCredentials

IMAGE = "registry.example.org/mcp-trusted@sha256:" + "a" * 64
PROXY = "registry.example.org/squid@sha256:" + "b" * 64
ALLOWED = frozenset({IMAGE, PROXY})


def _config() -> McpInstanceConfig:
    return McpInstanceConfig(
        instance_id="job-mcp-1",
        attempt_id="att-1",
        server_name="docs",
        image=IMAGE,
        egress=("api.example.org",),
        readonly_mounts=("/data/manuals",),
        proxy_image=PROXY,
        credentials=("API_KEY",),
        memory="2g",
        cpus="1",
        pids=512,
    )


def _offer() -> dict[str, Any]:
    return {
        "assignment_id": "asg-" + "1" * 32,
        "role": "mcp",
        "job_id": "job-mcp-1",
        "mcp": mcp_document(_config()),
        "lease": {
            "lease_id": "lease-1",
            "token": "lease-token",
            "expires_at": "2027-01-01T00:00:00+00:00",
            "max_lifetime_at": "2027-01-02T00:00:00+00:00",
        },
    }


class _Runtime:
    def __init__(self) -> None:
        self.launches: list[tuple[McpInstanceConfig, InstanceCredentials | None]] = []
        self.teardowns: list[tuple[str, str]] = []
        self.session_sandbox_operations: list[tuple[str, Any]] = []

    def launch_mcp(self, cfg: McpInstanceConfig, credentials: InstanceCredentials | None) -> str:
        self.launches.append((cfg, credentials))
        return "127.0.0.1:41231"

    def teardown_attempt(self, instance_id: str, attempt_id: str) -> None:
        self.teardowns.append((instance_id, attempt_id))

    def provision(self, cfg: Any) -> None:
        self.session_sandbox_operations.append(("provision", cfg))

    def teardown(self, session_id: str) -> None:
        self.session_sandbox_operations.append(("teardown", session_id))


def _role(runtime: _Runtime, provider: Any = None) -> McpRole:
    return McpRole(runtime, provider, ALLOWED)


def _refusal(role: McpRole, document: Any) -> str:
    with pytest.raises(OfferRefused) as refused:
        role.launch(document)
    return refused.value.name


def test_mcp_role_launches_only_assigned_instance() -> None:
    runtime = _Runtime()
    opened = InstanceCredentials({"API_KEY": "opened-value"})
    provider_calls: list[tuple[str, ...]] = []

    def provider(keys: tuple[str, ...]) -> InstanceCredentials:
        provider_calls.append(keys)
        return opened

    assert _role(runtime, provider).launch(_offer()) == "127.0.0.1:41231"

    assert provider_calls == [("API_KEY",)]
    assert len(runtime.launches) == 1
    cfg, credentials = runtime.launches[0]
    assert cfg == _config()
    assert (cfg.instance_id, cfg.attempt_id) == ("job-mcp-1", "att-1")
    assert credentials is opened
    assert runtime.teardowns == []
    assert runtime.session_sandbox_operations == []


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (lambda document: document.update(role="session"), "role_not_served"),
        (
            lambda document: document.update(url="https://upstream.invalid"),
            "assignment_field_unknown",
        ),
        (lambda document: document["mcp"].update(unknown=True), "mcp_field_unknown"),
        (
            lambda document: document["mcp"].update(instance_id="../escape"),
            "instance_id_invalid",
        ),
    ],
)
def test_invalid_offer_is_refused_before_launch(change: Any, name: str) -> None:
    document = _offer()
    change(document)
    runtime = _Runtime()

    assert _refusal(_role(runtime), document) == name
    assert runtime.launches == []


def test_missing_credential_provider_is_refused_before_launch() -> None:
    runtime = _Runtime()

    assert _refusal(_role(runtime), _offer()) == "credential_provider_unavailable"
    assert runtime.launches == []


def test_credential_provider_exception_is_refused_before_launch() -> None:
    runtime = _Runtime()

    def provider(_keys: tuple[str, ...]) -> InstanceCredentials:
        raise RuntimeError("provider unavailable")

    assert _refusal(_role(runtime, provider), _offer()) == "credential_provider_failed"
    assert runtime.launches == []


@pytest.mark.parametrize(
    ("result", "name"),
    [
        (None, "credentials_unavailable"),
        (object(), "credentials_invalid"),
        (InstanceCredentials({}), "credentials_invalid"),
        (
            InstanceCredentials({"API_KEY": "opened-value", "OTHER": "other-value"}),
            "credentials_invalid",
        ),
    ],
)
def test_invalid_provider_result_is_refused_before_launch(result: Any, name: str) -> None:
    runtime = _Runtime()

    assert _refusal(_role(runtime, lambda _keys: result), _offer()) == name
    assert runtime.launches == []


def test_no_credential_keys_skip_provider_and_pass_none() -> None:
    document = _offer()
    document["mcp"]["credentials"] = []
    runtime = _Runtime()
    provider_calls: list[tuple[str, ...]] = []

    def provider(keys: tuple[str, ...]) -> InstanceCredentials:
        provider_calls.append(keys)
        return InstanceCredentials({"UNEXPECTED": "opened-value"})

    assert _role(runtime, provider).launch(document) == "127.0.0.1:41231"
    assert provider_calls == []
    assert runtime.launches == [(_config_without_credentials(), None)]


def _config_without_credentials() -> McpInstanceConfig:
    values = vars(_config()).copy()
    values["credentials"] = ()
    return McpInstanceConfig(**values)


def test_teardown_targets_only_the_offered_instance_and_attempt() -> None:
    runtime = _Runtime()

    _role(runtime).teardown(_offer())

    assert runtime.teardowns == [("job-mcp-1", "att-1")]
    assert runtime.launches == []
    assert runtime.session_sandbox_operations == []


def test_runtime_launch_failure_is_not_converted_to_success() -> None:
    runtime = _Runtime()
    failure = RuntimeError("launch failed")

    def fail_launch(_cfg: McpInstanceConfig, _credentials: Any) -> str:
        raise failure

    runtime.launch_mcp = fail_launch  # type: ignore[method-assign]

    with pytest.raises(RuntimeError) as raised:
        _role(runtime, lambda _keys: InstanceCredentials({"API_KEY": "x"})).launch(_offer())
    assert raised.value is failure
