"""ADR-088 W4a: MCP admission telemetry stays shadow-only (2026-12-03).

One successful registration emits one ids/codes/counts-only observation. It is
not a review verdict and cannot hold, approve or change the admitted server.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.audit.security_events import redact_details
from umrs.mcp.models import MCPServer, MCPTool
from umrs.security_watch.rules import load_rule_pack

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "mcp-admission-shadow-secret"
PREFIX = "/umrs/mcp/servers"


def _headers(user: str = "alice", project: str = "proj-a") -> dict[str, str]:
    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, False),
    }


def _body(placement: str = "cpu:10.0.0.1") -> dict[str, Any]:
    return {
        "name": "server-sentinel",
        "url": "https://public.example.org/mcp?token=url-sentinel",
        "version": "version-sentinel",
        "description": "description-sentinel",
        "auth_type": "api_key",
        "auth_config": {"token": "auth-config-sentinel"},
        "metadata": {"note": "metadata-sentinel"},
        "tools": [
            {
                "name": "tool-sentinel",
                "description": "tool-description-sentinel",
                "inputSchema": {"note": "schema-sentinel"},
            },
            {"description": "nameless-sentinel"},
        ],
        "placement": placement,
        "trust_class": "local-safe",
    }


class _Store:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.server = MCPServer(
            server_id="mcp-0123456789ab",
            name="server-sentinel",
            url="https://public.example.org/mcp?token=url-sentinel",
            tools=[
                MCPTool(
                    tool_id="tool-0123456789ab",
                    server_id="mcp-0123456789ab",
                    name="tool-sentinel",
                )
            ],
        )

    def register_server(self, **kwargs: Any) -> MCPServer:
        self.calls.append(kwargs)
        self.server.project_id = kwargs.get("project_id")
        self.server.placement = kwargs.get("placement", "local")
        self.server.trust_class = kwargs.get("trust_class", "local-safe")
        # Deliberately not derived from req.tools: this is the persisted count.
        return self.server


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Any:
    from umrs.api import audit_events, governance, mcp

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    store = _Store()
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(mcp, "_get_store", lambda: store)
    monkeypatch.setattr(governance, "check_quota", lambda *_args: None)
    monkeypatch.setattr(governance, "record_resource_created", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        audit_events,
        "emit_audit",
        lambda event, **fields: events.append((event, fields)),
    )
    app = FastAPI()
    app.include_router(mcp.router)
    return SimpleNamespace(client=TestClient(app), store=store, events=events)


def _admissions(api: Any) -> list[dict[str, Any]]:
    return [fields for event, fields in api.events if event == "admission.mcp_registered"]


def test_successful_registration_emits_exact_ids_only_shadow_event(api: Any) -> None:
    response = api.client.post(PREFIX, json=_body(), headers=_headers())
    assert response.status_code == 201
    (admission,) = _admissions(api)
    assert (admission["actor"], admission["project_id"]) == ("alice", "proj-a")
    assert (admission["outcome"], admission["scope"]) == ("success", "project")
    details = admission["details"]
    assert set(details) == {
        "review_id",
        "server_id",
        "tool_count",
        "trust_class",
        "placement_kind",
        "severity",
        "mode",
        "security_schema",
    }
    assert (details["server_id"], details["tool_count"], details["trust_class"]) == (
        "mcp-0123456789ab",
        1,
        "local-safe",
    )
    assert (details["severity"], details["mode"]) == ("info", "shadow")


def test_admission_event_has_unique_id_and_observer_only_ordering(api: Any) -> None:
    assert api.client.post(PREFIX, json=_body(), headers=_headers()).status_code == 201
    (admission,) = _admissions(api)
    assert re.fullmatch(r"review-[0-9a-f]{32}", admission["details"]["review_id"])
    assert api.events[-1][0] == "admission.mcp_registered"
    assert not [event for event, _ in api.events if event.startswith("security.")]


def test_admission_event_excludes_registration_content(api: Any) -> None:
    response = api.client.post(PREFIX, json=_body(), headers=_headers())
    (admission,) = _admissions(api)
    serialized = json.dumps(admission)
    for sentinel in (
        "server-sentinel",
        "url-sentinel",
        "version-sentinel",
        "description-sentinel",
        "auth-config-sentinel",
        "metadata-sentinel",
        "tool-sentinel",
        "tool-description-sentinel",
        "schema-sentinel",
        "nameless-sentinel",
        "10.0.0.1",
    ):
        assert sentinel not in serialized
    assert "review_id" not in response.json()


def test_each_successful_upsert_gets_a_fresh_review_id_without_response_change(api: Any) -> None:
    first = api.client.post(PREFIX, json=_body("local"), headers=_headers())
    second = api.client.post(PREFIX, json=_body("local"), headers=_headers())
    assert (first.status_code, second.status_code) == (201, 201)
    admissions = _admissions(api)
    assert len(admissions) == 2
    first_id, second_id = (row["details"]["review_id"] for row in admissions)
    assert first_id != second_id
    assert {row["details"]["server_id"] for row in admissions} == {"mcp-0123456789ab"}
    for response in (first, second):
        assert {"review_id", "hold", "approval", "review_status"}.isdisjoint(response.json())


def test_observer_failure_does_not_change_completed_registration(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    def outage(_event: str, **_kwargs: Any) -> None:
        nonlocal called
        called = True
        raise RuntimeError("synthetic observer outage")

    monkeypatch.setattr("umrs.audit.security_events.emit_security", outage)
    response = api.client.post(PREFIX, json=_body("local"), headers=_headers())
    assert response.status_code == 201
    assert response.json()["server_id"] == "mcp-0123456789ab"
    assert called and len(api.store.calls) == 1


@pytest.mark.parametrize(
    ("placement", "expected"),
    [
        ("local", "local"),
        ("frontend", "frontend"),
        ("cluster:research", "cluster"),
        ("cpu:10.0.0.1", "cpu"),
        ("trusted:lab-host.example", "trusted"),
        ("unexpected:value", "other"),
    ],
)
def test_placement_is_only_a_kind(api: Any, placement: str, expected: str) -> None:
    response = api.client.post(PREFIX, json=_body(placement), headers=_headers())
    assert response.status_code == 201
    (admission,) = _admissions(api)
    assert admission["details"]["placement_kind"] == expected
    if ":" in placement:
        assert placement not in json.dumps(admission)


def test_schema_drops_unexpected_registration_content() -> None:
    clean = redact_details(
        "admission.mcp_registered",
        {
            "review_id": "review-0123456789abcdef0123456789abcdef",
            "server_id": "mcp-0123456789ab",
            "tool_count": 1,
            "trust_class": "local-safe",
            "placement_kind": "cpu",
            "severity": "info",
            "mode": "shadow",
            "url": "https://public.example.org/?token=raw-secret",
            "auth_config": {"token": "raw-secret"},
            "metadata": {"note": "private"},
            "tools": [{"name": "private-tool"}],
        },
    )
    assert clean["dropped_keys"] == 4
    assert set(clean) == {
        "review_id",
        "server_id",
        "tool_count",
        "trust_class",
        "placement_kind",
        "severity",
        "mode",
        "security_schema",
        "dropped_keys",
    }
    assert "raw-secret" not in json.dumps(clean)
    assert "private" not in json.dumps(clean)


def test_default_rules_do_not_turn_admission_events_into_incidents() -> None:
    assert all("admission.mcp_registered" not in rule.events for rule in load_rule_pack().enabled())
