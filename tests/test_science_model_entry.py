"""A science model entry through the store, the API, the CLI and ZeroMQ, and
the refusal to serve it (2026-12-18, plan step B1). Runs without services."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import client_umrs
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from tests.model_catalog_fake import FakeCatalog, catalog_client, catalog_store
from umrs.api import endpoints as endpoints_api
from umrs.api import models as models_api
from umrs.api.jobs import get_job_store
from umrs.client.control_api import UMRSControlAPI
from umrs.client.control_commands import build_control_command_parser
from umrs.client.model_script import MAX_FILE_BYTES, read_script_file, register_fields
from umrs.jobs.models import Job, JobAttempt, JobType
from umrs.model_registry import schema, script_contract
from umrs.model_registry.models import (
    MODEL_TYPE_VALUES,
    ModelEntry,
    ModelPolicy,
    ModelScope,
    ModelType,
)
from umrs.model_registry.script_contract import ModelScript
from umrs.model_registry.store import AccessContext, PathValidator
from umrs.orchestrator.endpoint_registry import EndpointRegistry, get_registry
from umrs.server import model_registry_handler as handler

ENTRY = json.loads((Path(__file__).parent / "fixtures/science_model/linear-demo.json").read_text())
SCRIPT = ENTRY["script"]
ALICE = {"user_id": "alice"}
ADMIN = AccessContext(user_id="", is_admin=True)
NEW_SCRIPT = {**SCRIPT, "file": "run_v2.py"}


@pytest.fixture
def catalog(monkeypatch) -> FakeCatalog:
    """One fake table behind the API, the endpoint routes and the router."""
    fake = FakeCatalog()
    monkeypatch.setattr(models_api, "_model_store", catalog_store(fake))
    return fake


@pytest.fixture
def client(catalog) -> TestClient:
    return catalog_client(catalog_store(catalog))


def _created(client: TestClient, **changes) -> dict:
    response = client.post("/umrs/models", params=ALICE, json=ENTRY | changes)
    assert response.status_code == 201, response.text
    return response.json()


# -- schema ------------------------------------------------------------------


def test_migration_11_adds_the_type_and_the_column():
    statements: list[str] = []
    schema._migrate_to_v11(SimpleNamespace(execute=statements.append))
    text = " ".join(" ".join(statements).split())
    assert "ADD COLUMN IF NOT EXISTS script JSONB DEFAULT NULL" in text
    assert all(f"'{name}'" in text for name in MODEL_TYPE_VALUES)
    assert "UPDATE" not in text
    assert "DROP COLUMN" not in text


def test_migration_11_runs_once_from_version_10():
    statements: list[str] = []
    cur = SimpleNamespace(execute=statements.append)
    schema._migrate_schema(cur, 10, schema.MODEL_REGISTRY_SCHEMA_VERSION)
    assert len(statements) == 5
    schema._migrate_schema(cur, 11, schema.MODEL_REGISTRY_SCHEMA_VERSION)
    assert len(statements) == 6
    assert "ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ" in statements[-1]


# -- API and store -----------------------------------------------------------


def test_create_get_and_list_return_the_script(client, catalog):
    model = _created(client)
    assert model["model_type"] == "science"
    assert model["script"] == SCRIPT
    assert catalog.rows[model["model_id"]]["script"] == SCRIPT
    one = client.get(f"/umrs/models/{model['model_id']}", params=ALICE).json()
    listed = client.get("/umrs/models", params=ALICE).json()["models"]
    assert [one["script"], listed[0]["script"]] == [SCRIPT, SCRIPT]


def test_reading_a_stored_row_checks_no_schema(client, catalog, monkeypatch):
    """A name lookup reads up to 500 rows of all users, so a read must be cheap."""
    script = SCRIPT | {"parameters": {"type": "object"}}
    model_id = _created(client, script=script)["model_id"]

    def no_check(*_args, **_kwargs):
        raise AssertionError("a stored script block was checked again")

    monkeypatch.setattr(script_contract.Draft202012Validator, "check_schema", no_check)
    store = catalog_store(catalog)
    entry = store.get_model(model_id)
    assert entry.script.to_dict() == script
    assert [row.script for row in store.list_models(ADMIN)] == [entry.script]
    assert ModelEntry.from_dict(entry.to_dict()) == entry
    response = client.get(f"/umrs/models/{model_id}", params=ALICE)
    assert response.json()["script"] == script


def test_a_served_model_has_no_script(client, catalog):
    model = _created(client, model_type="llm", script=None)
    assert model["script"] is None
    assert catalog.rows[model["model_id"]]["script"] is None


def test_every_lookup_reads_the_script(catalog):
    store = catalog_store(catalog)
    script = ModelScript.from_dict(SCRIPT)
    scopes = {
        ModelScope.SYSTEM: {},
        ModelScope.PROJECT: {"project_id": "p1"},
        ModelScope.USER: {"owner_id": "alice"},
    }
    for scope, owner in scopes.items():
        catalog.rows.clear()
        store.create_model("m", scope, "/models/m", ModelType.SCIENCE, script=script, **owner)
        assert store.get_model_by_name("m", scope, **owner).script == script
    granted = store._grant_model_candidates(
        SimpleNamespace(user_id="alice", project_memberships=set())
    )
    assert [model.script for model in granted] == [script]


def test_a_system_model_with_a_policy_may_be_a_science_model(catalog, monkeypatch):
    store = catalog_store(catalog)
    monkeypatch.setattr(store, "get_policy", lambda _id: ModelPolicy("pol-1", "linear-demo"))
    body = {key: ENTRY[key] for key in ("name", "storage_ref", "model_type", "script")}
    admin = {"user_id": "admin", "is_admin": "true"}
    client = catalog_client(store)
    created = client.post("/umrs/models/system", params=admin, json=body)
    assert created.status_code == 201, created.text
    assert created.json()["model"]["script"] == SCRIPT
    del body["script"]
    refused = client.post("/umrs/models/system", params=admin, json=body)
    assert refused.status_code == 400
    assert "needs a script block" in refused.json()["detail"]


def test_a_copy_of_a_system_model_keeps_the_script(catalog):
    store = catalog_store(catalog)
    store.create_model(
        "linear-demo",
        ModelScope.SYSTEM,
        "/models/linear-demo",
        ModelType.SCIENCE,
        script=ModelScript.from_dict(SCRIPT),
    )
    store.path_validator = PathValidator(["/shared/*/*/*/*"])
    client = catalog_client(store)
    jobs = MagicMock()
    jobs.create_job.return_value = "job-1"
    client.app.dependency_overrides[get_job_store] = lambda: jobs
    store.check_policy_access = lambda *_a: (True, None)
    response = client.post("/umrs/models/linear-demo/download", params=ALICE, json={})
    assert response.status_code == 202, response.text
    copies = [row for row in catalog.rows.values() if row["scope"] == "user"]
    assert [row["script"] for row in copies] == [SCRIPT]


def test_no_language_model_capability_is_guessed(client):
    caps = _created(client, name="qwen3-demo")["capabilities"]
    assert not any(value is True for value in caps.values())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"script": None}, "needs a script block"),
        ({"model_type": "llm"}, "needs model type 'science', not 'llm'"),
        ({"script": SCRIPT | {"file": "../x.py"}}, "script.file"),
        ({"script": SCRIPT | {"entry": 1}}, "unknown key(s): entry"),
        ({"script": SCRIPT | {"parameters": {"type": "object", "title": "\x00"}}}, "NUL"),
    ],
)
def test_create_refuses_a_bad_entry(client, catalog, changes, message):
    response = client.post("/umrs/models", params=ALICE, json=ENTRY | changes)
    assert response.status_code == 400
    assert response.headers["x-platform-error-code"] == "models.bad_request"
    assert message in response.json()["detail"]
    assert catalog.rows == {}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"description": "new"}, SCRIPT),
        ({"script": None}, SCRIPT),
        ({"script": NEW_SCRIPT}, NEW_SCRIPT),
    ],
)
def test_patch_changes_only_a_script_that_is_sent(client, catalog, body, expected):
    model_id = _created(client)["model_id"]
    response = client.patch(f"/umrs/models/{model_id}", params=ALICE, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["script"] == expected
    assert catalog.rows[model_id]["script"] == expected


@pytest.mark.parametrize("script", [SCRIPT, SCRIPT | {"file": "/x.py"}])
def test_patch_refuses_a_script_on_a_served_model_and_a_bad_one(client, script):
    model_id = _created(client, model_type="llm", script=None)["model_id"]
    response = client.patch(f"/umrs/models/{model_id}", params=ALICE, json={"script": script})
    assert response.status_code == 400
    assert "script" in response.json()["detail"]


# -- no endpoint for a science model -------------------------------------------


def _refused(exc: HTTPException) -> bool:
    code = exc.headers["x-platform-error-code"]
    return code == "endpoints.model_not_servable" and "'linear-demo'" in str(exc.detail)


@pytest.fixture
def endpoint_client() -> TestClient:
    registry = EndpointRegistry()
    registry.register(project_id="p1", model="m", job_id="job-1", host="h", port=1, backend="slurm")
    app = FastAPI()
    app.include_router(endpoints_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    return TestClient(app)


@pytest.mark.parametrize(
    ("route", "body"),
    [
        ("provision", {"project_id": "p1", "model": "linear-demo"}),
        ("job-1/upgrade?project_id=p1", {"model_path": "/models/linear-demo"}),
    ],
)
def test_endpoint_routes_refuse_it_by_name(catalog, endpoint_client, monkeypatch, route, body):
    def no_launch():
        raise AssertionError("a science model reached the launcher")

    monkeypatch.setattr("umrs.orchestrator.service.get_orchestration_service", no_launch)
    catalog_store(catalog).create_model(
        "linear-demo",
        ModelScope.SYSTEM,
        "/models/linear-demo",
        ModelType.SCIENCE,
        script=ModelScript.from_dict(SCRIPT),
    )
    response = endpoint_client.post(f"/umrs/endpoints/{route}", json=body)
    assert response.status_code == 422, response.text
    assert response.headers["x-platform-error-code"] == "endpoints.model_not_servable"
    assert "'linear-demo' is a science model" in response.json()["detail"]


@pytest.mark.parametrize("science_name", ["a-analysis", "z-analysis"])
def test_upgrade_takes_a_folder_that_also_holds_a_served_model(
    catalog, endpoint_client, monkeypatch, science_name
):
    """A script may lie next to the weights; the order of the names is no rule."""
    store = catalog_store(catalog)
    script = ModelScript.from_dict(SCRIPT)
    for name, model_type, block in sorted(
        [(science_name, ModelType.SCIENCE, script), ("base", ModelType.LLM, None)],
        key=lambda row: row[0],
    ):
        store.create_model(name, ModelScope.SYSTEM, "/models/base", model_type, script=block)

    def launcher():
        raise HTTPException(418, "reached the launcher")

    monkeypatch.setattr("umrs.orchestrator.service.get_orchestration_service", launcher)
    response = endpoint_client.post(
        "/umrs/endpoints/job-1/upgrade?project_id=p1", json={"model_path": "/models/base"}
    )
    assert response.status_code == 418, response.text


def test_a_queued_endpoint_job_is_refused_at_submit(client):
    from umrs.api.endpoint_policy import _check_endpoint_spec_model

    _created(client)
    with pytest.raises(HTTPException) as caught:
        _check_endpoint_spec_model({"model": "linear-demo"}, "alice", "p1")
    assert _refused(caught.value)


def test_another_users_science_model_keeps_the_scope_refusal(client):
    """The scope check comes first: the type of a hidden model is not told."""
    from umrs.api.endpoint_policy import _check_endpoint_spec_model

    _created(client)
    with pytest.raises(HTTPException) as caught:
        _check_endpoint_spec_model({"model": "linear-demo"}, "bob", "p1")
    assert caught.value.status_code == 403


async def test_the_endpoint_job_executor_refuses_it(client, catalog, monkeypatch):
    from umrs.jobs import adapters

    model_id = _created(client)["model_id"]
    entry = catalog_store(catalog).get_model(model_id)
    monkeypatch.setattr(adapters, "_resolve_model_entry", lambda *_a: entry)
    backend = adapters.EndpointProvisionBackend(None, None, None)
    job = Job(
        job_id="j1",
        project_id="p1",
        user_id="alice",
        job_type=JobType.ENDPOINT_PROVISION,
        spec={"model": "linear-demo"},
        idempotency_key="k1",
    )
    with pytest.raises(RuntimeError, match="model_not_servable.*'linear-demo'"):
        await backend.submit_job(
            job, JobAttempt(attempt_id="a1", job_id="j1", attempt_no=1, backend="slurm")
        )


def test_a_step_is_never_routed_to_it(client):
    from umrs.server.step_router import _registry_models

    _created(client)
    _created(client, name="served", model_type="llm", script=None)
    assert [entry["name"] for entry in _registry_models(["gpu"], None)] == ["served"]


# -- CLI and ZeroMQ ------------------------------------------------------------


def _args(*extra: str) -> argparse.Namespace:
    line = ["model", "register", "linear-demo", "/models/linear-demo", *extra]
    return build_control_command_parser().parse_args(line)


@pytest.fixture
def script_yaml(tmp_path) -> str:
    path = tmp_path / "entry.yaml"
    path.write_text(
        "script:\n  file: run_model.py\n  input: {prefix: inputs/}\n"
        "  output: {globs: ['outputs/*_pred.npy', outputs/summary.json]}\n"
        "  image: ''\n  resources: {gpu_count: 0, timeout_seconds: 600}\n"
    )
    return str(path)


def test_the_script_file_may_be_yaml_or_json_with_or_without_the_key(tmp_path, script_yaml):
    path = tmp_path / "entry.json"
    path.write_text(json.dumps(SCRIPT))
    assert read_script_file(script_yaml) == read_script_file(str(path)) == SCRIPT


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- a\n", "must hold one object"),
        ("a: [", "Cannot read script file"),
        ("day: 2026-12-18\n", "Cannot read script file"),
        ("a: " + "x" * MAX_FILE_BYTES, "larger than"),
    ],
)
def test_a_bad_script_file_is_refused(tmp_path, text, message):
    path = tmp_path / "entry.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_script_file(str(path))


@pytest.mark.parametrize("extra", [("--type", "science"), ("--script-file", "x.yaml")])
def test_type_and_script_file_go_together(extra):
    with pytest.raises(ValueError, match="go together"):
        register_fields(_args(*extra))


def test_register_over_https_sends_the_script(monkeypatch, script_yaml):
    sent = []

    def fake_urlopen(request, timeout=None):  # noqa: ARG001 — urlopen signature
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"name": "linear-demo", "status": "available"}).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(client_umrs, "_get_gateway_url_from_ctx", lambda _c: "http://gw.example")
    monkeypatch.setattr(client_umrs, "_resolve_session_jwt", lambda _c: None)
    args = _args("--type", "science", "--script-file", script_yaml)
    ctx = SimpleNamespace(args=args, control_mq=None, connection=None)
    assert client_umrs._register_model(ctx, None)["status"] == "ok"
    assert sent[0]["model_type"] == "science"
    assert sent[0]["script"] == SCRIPT


def test_register_over_zeromq_stores_the_script(catalog, monkeypatch, script_yaml):
    monkeypatch.setenv("MODEL_ALLOWED_PATHS", "/models/*")
    backend = handler.DurableModelCommandBackend.__new__(handler.DurableModelCommandBackend)
    backend._with_store = lambda callback: callback(catalog_store(catalog))
    api = UMRSControlAPI(None, "alice")
    api._request_json = lambda _cmd, payload: json.loads(backend.register("alice", payload))
    args = _args("--type", "science", "--script-file", script_yaml)
    answer = api.register_model(**register_fields(args))
    assert answer["status"] == "ok", answer
    assert answer["model"]["script"] == SCRIPT
    assert [row["script"] for row in catalog.rows.values()] == [SCRIPT]


@pytest.mark.parametrize(
    ("changes", "status"),
    [
        ({}, "ok"),
        ({"script": None}, "error"),
        ({"model_type": "embedding"}, "error"),
        ({"script": {"file": "run.py"}}, "error"),
    ],
)
def test_the_json_catalog_checks_the_script_too(tmp_path, monkeypatch, changes, status):
    monkeypatch.setenv("MODEL_ALLOWED_PATHS", "/models/*")
    monkeypatch.setattr(handler, "_catalog_path", lambda: str(tmp_path / "catalog.json"))
    monkeypatch.setattr(
        "umrs.shared.model_catalog._catalog_path", lambda: str(tmp_path / "catalog.json")
    )
    payload = {"name": "linear-demo", "path": "/models/linear-demo"}
    payload |= {"model_type": "science", "script": SCRIPT} | changes
    answer = json.loads(handler._handle_register("alice", json.dumps(payload)))
    assert answer["status"] == status, answer
    if status == "ok":
        assert answer["model"]["script"] == SCRIPT
