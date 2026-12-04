"""The shared ``default`` project is no sharing audience (2026-12-04).

Every account starts with the project claim ``default``. The trigger and
ZMQ paths never treated it as a verified project, but the REST read paths
(list, describe, access, package, export) passed the header through, so a
row carrying ``project:default`` was listed, described and exported to
every account without a project of its own. Now no read path admits
through it, and the access route refuses to store it.

Rows are written with ``wrh.set_workflow_access`` (no validation), as a
row stored before the write refusal existed.
"""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.workflows import router
from umrs.server import workflow_registry_handler as wrh

SECRET = "test-secret"
NAME = "ct-analysis"
CODE = "x-platform-error-code"
READ_PATHS = ("", "/access", "/package", "/export", "/triggers")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(tmp_path / "state"))
    catalog_file = str(tmp_path / "workflow_catalog.json")
    monkeypatch.setattr(wrh, "_catalog_path", lambda: catalog_file)
    wrh.set_workflow_circles_resolver(lambda _user: [])
    yield
    wrh.set_workflow_circles_resolver(lambda _user: [])


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _headers(user: str, project: str, admin: bool = False) -> dict[str, str]:
    from umrs_protocol.handshake_hmac import sign_claims

    return {
        "X-User-ID": user,
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, user, project, admin),
    }


def _register(tmp_path, access: list[str]) -> None:
    source = tmp_path / "alice-src"
    (source / "steps").mkdir(parents=True)
    definition = {
        "name": NAME,
        "version": "1.0.0",
        "description": "commons test",
        "source": {"type": "uploaded", "path": str(source.resolve())},
        "steps": [{"name": "segment", "entrypoint": "steps.segment:Seg", "depends_on": []}],
    }
    (source / "workflow.json").write_text(json.dumps(definition))
    (source / "steps" / "segment.py").write_text("class Seg:\n    pass\n")
    wrh.register_workflow(
        workflow_name=NAME,
        version="1.0.0",
        user_id="alice",
        source_path=str(source),
        workflow_json=definition,
    )
    wrh.set_workflow_access(NAME, "alice", access)


def _listed(client, headers) -> list[str]:
    response = client.get("/umrs/workflows", headers=headers)
    assert response.status_code == 200, response.text
    return [w["name"] for w in response.json()["workflows"]]


def _get(client, path: str, headers):
    return client.get(f"/umrs/workflows/{NAME}{path}", headers=headers)


# ── a stored project:default row ──────────────────────────────────────────


def test_list_does_not_show_it_to_another_default_user(client, tmp_path):
    _register(tmp_path, ["project:default"])
    assert _listed(client, _headers("bob", "default")) == []
    assert _listed(client, _headers("alice", "default")) == [NAME]


@pytest.mark.parametrize("path", READ_PATHS)
def test_no_read_path_admits_another_default_user(client, tmp_path, path):
    _register(tmp_path, ["project:default"])
    response = _get(client, path, _headers("bob", "default"))
    assert response.status_code == 404, response.text
    assert response.headers[CODE] == "workflows.not_found"


def test_export_ships_no_code_to_another_default_user(client, tmp_path):
    _register(tmp_path, ["project:default"])
    response = _get(client, "/export", _headers("bob", "default"))
    assert response.status_code == 404
    assert b"class Seg" not in response.content


@pytest.mark.parametrize("path", READ_PATHS)
def test_the_owner_still_reads_their_own_workflow(client, tmp_path, path):
    _register(tmp_path, ["project:default"])
    response = _get(client, path, _headers("alice", "default"))
    assert response.status_code == 200, response.text


# ── what must keep working ────────────────────────────────────────────────


def test_a_real_project_share_still_admits_its_members(client, tmp_path):
    _register(tmp_path, ["project:default", "project:opossum"])
    member = _headers("bob", "opossum")
    assert _listed(client, member) == [NAME]
    assert _get(client, "", member).status_code == 200
    export = _get(client, "/export", member)
    assert export.status_code == 200, export.text
    assert "steps/segment.py" in zipfile.ZipFile(io.BytesIO(export.content)).namelist()
    assert _get(client, "", _headers("carol", "other")).status_code == 404


def test_a_user_share_still_admits_a_default_user(client, tmp_path):
    _register(tmp_path, ["user:bob"])
    assert _listed(client, _headers("bob", "default")) == [NAME]
    assert _get(client, "/export", _headers("bob", "default")).status_code == 200
    assert _get(client, "", _headers("carol", "default")).status_code == 404


# ── the write refusal ─────────────────────────────────────────────────────


@pytest.mark.parametrize("admin", [False, True])
def test_the_access_route_refuses_project_default(client, tmp_path, admin):
    _register(tmp_path, [])
    response = client.put(
        f"/umrs/workflows/{NAME}/access",
        headers=_headers("alice", "default", admin),
        json={"access": ["project:default"]},
    )
    assert response.status_code == 403, response.text
    assert "project:default is the shared starting project of every account" in response.text
    assert "r4 project register <id>" in response.text
    assert wrh.resolve_workflow_for_caller(NAME, "alice")["access"] == []


# ── the ZMQ list payload and the resolver (defence in depth) ──────────────


def test_the_handler_listing_ignores_a_default_verified_project(tmp_path):
    _register(tmp_path, ["project:default"])
    payload = {"user_id": "bob", "include_shared_for": "bob", "verified_project": "default"}
    out = json.loads(wrh._handle_list_workflows("bob", json.dumps(payload)))
    assert out["workflows"] == []


def test_the_resolver_ignores_a_default_caller_project(tmp_path):
    _register(tmp_path, ["project:default"])
    assert wrh.resolve_workflow_for_caller(NAME, "bob", caller_project="default") is None
    assert wrh.resolve_workflow_for_caller(NAME, "alice", caller_project="default")
