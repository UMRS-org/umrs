"""R4 venue and rail identity minting honour verified project scope (H-1)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_h1_identity_minting_scope import SECRET, _headers


@pytest.fixture(autouse=True)
def _strict(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)


@pytest.fixture
def venue_client(monkeypatch):
    from umrs_r4.api import companion_sessions, companion_venue

    service = MagicMock()
    service.start.return_value = {"state": "provisioning"}
    app = FastAPI()
    app.include_router(companion_venue.router)
    monkeypatch.setattr(companion_sessions, "snapshot_detail_row", lambda *_a: None)
    app.state.umrs_db_pool = MagicMock()
    app.state.companion_venue_service = service
    return TestClient(app), service


def _start(client, headers, project=None):
    body = {"source_refs": []}
    if project is not None:
        body["project"] = project
    return client.post("/umrs/companion/sessions/s1/venue/start", json=body, headers=headers)


def test_venue_start_for_another_project_is_refused(venue_client):
    client, service = venue_client
    resp = _start(client, _headers("alice", "proj-a"), project="proj-b")
    assert resp.status_code == 403
    service.start.assert_not_called()


def test_venue_start_binds_own_or_named_writable_project(venue_client):
    client, service = venue_client
    assert _start(client, _headers("alice", "proj-a")).status_code == 200
    assert service.start.call_args.kwargs["project"] == "proj-a"
    assert _start(client, _headers("alice", "proj-a"), project="proj-a").status_code == 200
    assert service.start.call_args.kwargs["project"] == "proj-a"


def test_rail_never_takes_the_project_from_the_client_written_snapshot(monkeypatch):
    from umrs_r4.api import companion_venue

    monkeypatch.setenv("JWT_DEFAULT_PROJECT", "default")
    legacy = SimpleNamespace(lease=SimpleNamespace(project=""), owner="alice", session_id="s1")
    request = MagicMock()
    assert companion_venue.rail_project_for(legacy, request) == "default"
    checked = SimpleNamespace(
        lease=SimpleNamespace(project="proj-a"), owner="alice", session_id="s1"
    )
    assert companion_venue.rail_project_for(checked, request) == "proj-a"
