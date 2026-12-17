"""ADR-124 A3: typed, read-only model and endpoint discovery."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from umrs.api import endpoints as endpoints_api
from umrs.api import models as models_api
from umrs.api.agent_brief import router as agent_brief_router
from umrs.grants import AssetGrant
from umrs.model_registry.models import ModelEntry, ModelScope, ModelStatus, ModelType
from umrs.model_registry.store.acl import AccessContext, ACLEnforcer
from umrs.model_registry.store.crud import ModelStore
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus, get_registry

from umrs_protocol.agent_tools import build_operation


def _model(
    model_id: str,
    *,
    name: str | None = None,
    scope: ModelScope = ModelScope.SYSTEM,
    project_id: str | None = None,
    owner_id: str | None = None,
    model_type: ModelType = ModelType.LLM,
    status: ModelStatus = ModelStatus.AVAILABLE,
) -> ModelEntry:
    if scope == ModelScope.USER:
        owner_id = owner_id or "owner-other"
    return ModelEntry(
        model_id=model_id,
        name=name or model_id,
        scope=scope,
        owner_id=owner_id,
        project_id=project_id,
        model_type=model_type,
        status=status,
    )


def _row(model: ModelEntry) -> tuple:
    return (
        model.model_id,
        model.name,
        model.scope.value,
        model.owner_id,
        model.project_id,
        model.storage_ref,
        model.model_type.value,
        model.huggingface_id,
        model.description,
        model.serving_profile.to_dict(),
        model.status.value,
        None,
        model.execution_authority_default.value,
        model.created_at,
        model.updated_at,
        model.capabilities.to_dict(),
        model.runtime_config.to_dict(),
    )


class _GrantCursor:
    def __init__(self, models: list[ModelEntry]) -> None:
        self._rows = [_row(model) for model in models]
        self.query = ""
        self.params: list = []

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def execute(self, query: str, params: list) -> None:
        self.query = query
        self.params = params

    def fetchall(self) -> list[tuple]:
        return self._rows


class _GrantConnection:
    closed = False

    def __init__(self, models: list[ModelEntry]) -> None:
        self.grant_cursor = _GrantCursor(models)

    def cursor(self) -> _GrantCursor:
        return self.grant_cursor


def _live_grant(_kind: str, model_id: str) -> list[AssetGrant]:
    return [
        AssetGrant(
            grant_id=f"grant-{model_id}",
            asset_kind="model",
            asset_id=model_id,
            grantee_kind="user",
            grantee_id="ally",
            created_by="owner",
            created_at=None,
            tombstoned_at=None,
            expires_at=None,
        )
    ]


def _reasoned_store(grant_rows: list[ModelEntry]) -> ModelStore:
    store = ModelStore(
        _GrantConnection(grant_rows),
        acl_enforcer=ACLEnforcer(grant_reader=_live_grant),
    )
    store.list_models = MagicMock(return_value=[])
    return store


def test_reasoned_models_merge_grant_rows_before_pagination_without_duplicates():
    base = [_model("base-a"), _model("base-c")]
    granted = _model("grant-b", scope=ModelScope.USER)
    rows = [
        granted,
        granted,
        _model("base-a"),
        _model("grant-z", scope=ModelScope.USER, model_type=ModelType.EMBEDDING),
    ]
    store = _reasoned_store(rows)
    store.list_models.return_value = base
    ctx = AccessContext(user_id="ally")

    result = store.list_models_with_reasons(
        ctx,
        model_type=ModelType.LLM,
        status=ModelStatus.AVAILABLE,
        limit=2,
        offset=1,
    )

    assert [(model.model_id, reason) for model, reason in result] == [
        ("base-c", "system"),
        ("grant-b", "grant"),
    ]
    store.list_models.assert_called_once_with(
        ctx,
        scope=None,
        model_type=ModelType.LLM,
        status=ModelStatus.AVAILABLE,
        project_id=None,
        limit=3,
        offset=0,
    )


def test_reasoned_models_apply_every_filter_to_grant_rows():
    matching = _model(
        "matching",
        scope=ModelScope.PROJECT,
        project_id="proj-b",
        model_type=ModelType.VISION,
        status=ModelStatus.DEPRECATED,
    )
    rows = [
        matching,
        _model(
            "wrong-scope",
            scope=ModelScope.USER,
            project_id="proj-b",
            model_type=ModelType.VISION,
            status=ModelStatus.DEPRECATED,
        ),
        _model(
            "wrong-project",
            scope=ModelScope.PROJECT,
            project_id="proj-a",
            model_type=ModelType.VISION,
            status=ModelStatus.DEPRECATED,
        ),
        _model(
            "wrong-type",
            scope=ModelScope.PROJECT,
            project_id="proj-b",
            status=ModelStatus.DEPRECATED,
        ),
        _model(
            "wrong-status",
            scope=ModelScope.PROJECT,
            project_id="proj-b",
            model_type=ModelType.VISION,
        ),
    ]
    store = _reasoned_store(rows)
    ctx = AccessContext(user_id="ally")

    result = store.list_models_with_reasons(
        ctx,
        scope=ModelScope.PROJECT,
        model_type=ModelType.VISION,
        status=ModelStatus.DEPRECATED,
        project_id="proj-b",
        limit=10,
        offset=0,
    )

    assert [model.model_id for model, _reason in result] == ["matching"]
    store.list_models.assert_called_once_with(
        ctx,
        scope=ModelScope.PROJECT,
        model_type=ModelType.VISION,
        status=ModelStatus.DEPRECATED,
        project_id="proj-b",
        limit=10,
        offset=0,
    )


def test_model_list_route_forwards_filters_to_the_reasoned_store():
    model = _model(
        "matching",
        scope=ModelScope.PROJECT,
        project_id="proj-b",
        model_type=ModelType.VISION,
        status=ModelStatus.DEPRECATED,
    )
    store = MagicMock()
    store.list_models_with_reasons.return_value = [(model, "grant")]
    ctx = AccessContext(user_id="ally", project_memberships={"proj-b"})

    response = asyncio.run(
        models_api.list_models(
            scope="project",
            model_type="vision",
            status="deprecated",
            project_id="proj-b",
            limit=7,
            offset=0,
            ctx=ctx,
            store=store,
        )
    )

    assert [item.model_id for item in response.models] == ["matching"]
    assert response.total == 1
    store.list_models_with_reasons.assert_called_once_with(
        ctx,
        scope=ModelScope.PROJECT,
        model_type=ModelType.VISION,
        status=ModelStatus.DEPRECATED,
        project_id="proj-b",
        limit=models_api._MODEL_SCAN_PAGE_SIZE,
        offset=0,
    )


def _base_model_page(
    models: list[ModelEntry],
    _ctx: AccessContext,
    *,
    scope: ModelScope | None = None,
    model_type: ModelType | None = None,
    status: ModelStatus | None = None,
    project_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[ModelEntry]:
    expected = (
        ("scope", scope),
        ("model_type", model_type),
        ("status", status),
        ("project_id", project_id),
    )
    rows = [
        model
        for model in models
        if all(value is None or getattr(model, key) == value for key, value in expected)
    ]
    rows.sort(key=lambda model: (model.scope.value, model.name, model.model_id))
    return rows[offset : offset + limit]


def _paged_reasoned_store(base: list[ModelEntry], grants: list[ModelEntry]) -> ModelStore:
    store = _reasoned_store(grants)
    store.list_models.side_effect = lambda ctx, **kwargs: _base_model_page(base, ctx, **kwargs)
    return store


@pytest.mark.parametrize(
    ("offset", "expected_id"),
    [(0, "b-visible"), (1, "d-visible"), (2, None)],
    ids=["first-page", "second-page", "past-end"],
)
def test_model_list_filters_visibility_before_pagination_and_counts_collection(
    monkeypatch, offset: int, expected_id: str | None
):
    """Hidden rows never shorten an intermediate page used by native name lookup."""
    monkeypatch.setenv("UMRS_MODEL_ALLOWLIST", "b-visible,d-visible")
    base = [
        _model("a-hidden"),
        _model("b-visible"),
        _model("c-hidden"),
    ]
    granted = _model("d-visible", scope=ModelScope.USER)
    store = _paged_reasoned_store(base, [granted, granted])

    response = asyncio.run(
        models_api.list_models(
            scope=None,
            model_type=None,
            status=None,
            project_id=None,
            limit=1,
            offset=offset,
            ctx=AccessContext(user_id="ally"),
            store=store,
        )
    )

    assert response.total == 2
    assert [model.model_id for model in response.models] == ([expected_id] if expected_id else [])
    if expected_id == "d-visible":
        assert response.models[0].visibility_source == "grant"


@pytest.fixture
def discovery_client(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    registry = EndpointRegistry()
    for job_id, model, status in (
        ("ready-a", "model-a", EndpointStatus.READY),
        ("ready-b", "model-b", EndpointStatus.DEGRADED),
        ("stopped-a", "model-a", EndpointStatus.TERMINATED),
        ("pending-c", "model-c", EndpointStatus.PENDING),
    ):
        registry.register(
            project_id="proj-a",
            model=model,
            job_id=job_id,
            host="node",
            port=8000,
            backend="slurm",
        )
        registry.update_status(job_id, status)

    async def all_live(_registry, endpoints):
        return endpoints

    monkeypatch.setattr(endpoints_api, "_filter_live_ready_endpoints", all_live)
    app = FastAPI()
    app.include_router(endpoints_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    with TestClient(app) as client:
        yield client


def _jobs(response) -> list[str]:
    assert response.status_code == 200, response.text
    return sorted(row["job_id"] for row in response.json()["endpoints"])


def test_endpoint_list_defaults_to_the_ready_and_degraded_discovery_view(discovery_client):
    response = discovery_client.get("/umrs/endpoints", headers={"X-Project-ID": "proj-a"})
    assert _jobs(response) == ["ready-a", "ready-b"]


def test_endpoint_list_honours_model_and_include_stopped(discovery_client):
    response = discovery_client.get(
        "/umrs/endpoints",
        headers={"X-Project-ID": "proj-a"},
        params={"model": "model-a", "include_stopped": "true"},
    )
    assert _jobs(response) == ["ready-a", "stopped-a"]


def test_endpoint_list_include_stopped_covers_pending_and_terminal_rows(discovery_client):
    response = discovery_client.get(
        "/umrs/endpoints",
        headers={"X-Project-ID": "proj-a"},
        params={"include_stopped": "true"},
    )
    assert _jobs(response) == ["pending-c", "ready-a", "ready-b", "stopped-a"]


def test_endpoint_list_explicit_status_filter_still_wins(discovery_client):
    response = discovery_client.get(
        "/umrs/endpoints",
        headers={"X-Project-ID": "proj-a"},
        params={"status_filter": "terminated"},
    )
    assert _jobs(response) == ["stopped-a"]


def test_endpoint_list_unknown_filters_fail_safely(discovery_client):
    headers = {"X-Project-ID": "proj-a"}
    unknown_status = discovery_client.get(
        "/umrs/endpoints", headers=headers, params={"status_filter": "invented"}
    )
    unknown_model = discovery_client.get(
        "/umrs/endpoints", headers=headers, params={"model": "invented"}
    )
    assert unknown_status.status_code == 400
    assert _jobs(unknown_model) == []


@pytest.mark.parametrize(
    ("router", "path", "operation_id", "response_model"),
    [
        (models_api.router, "/umrs/models", "model_list", models_api.ModelListResponse),
        (models_api.router, "/umrs/models/{model_id}", "model_details", models_api.ModelResponse),
        (
            endpoints_api.router,
            "/umrs/endpoints",
            "endpoint_list",
            endpoints_api.EndpointsListResponse,
        ),
        (
            endpoints_api.router,
            "/umrs/endpoints/{job_id}",
            "endpoint_status",
            endpoints_api.EndpointResponse,
        ),
    ],
)
def test_discovery_routes_have_explicit_ids_and_typed_responses(
    router, path: str, operation_id: str, response_model
):
    route = next(route for route in router.routes if route.path == path and "GET" in route.methods)
    assert route.operation_id == operation_id
    assert route.response_model is response_model


def test_agent_brief_route_is_already_explicit_and_typed():
    route = next(
        route
        for route in agent_brief_router.routes
        if route.path == "/umrs/projects/{project_id}/agent-brief" and "GET" in route.methods
    )
    assert route.operation_id == "agent_brief"
    assert route.response_model.__name__ == "AgentBriefResponse"


def _parameter_enum(document: dict, name: str) -> set[str]:
    operation = document["paths"]["/umrs/models"]["get"]
    parameter = next(row for row in operation["parameters"] if row["name"] == name)
    schema = parameter["schema"]
    values: set[str] = set()
    for branch in schema.get("anyOf", [schema]):
        if "$ref" in branch:
            component = branch["$ref"].rsplit("/", 1)[-1]
            branch = document["components"]["schemas"][component]
        values.update(branch.get("enum", []))
    return values


def test_model_list_query_enums_constrain_the_generated_operation_input_schema():
    app = FastAPI()
    app.include_router(models_api.router)
    document = app.openapi()
    expected = {
        "scope": {"system", "project", "user"},
        "model_type": {"llm", "embedding", "vision", "reranker", "ocr", "vlm", "science"},
        "status": {"staging", "available", "deprecated"},
    }
    for name, values in expected.items():
        assert _parameter_enum(document, name) == values

    operation = build_operation(
        {
            "operation_id": "model_list",
            "method": "GET",
            "path": "/umrs/models",
            "risk": "safe",
            "taint": "none",
            "tool": "model_list",
        },
        document["paths"]["/umrs/models"]["get"],
        document["components"]["schemas"],
    )
    validator = Draft202012Validator(operation.input_schema)
    for name, values in expected.items():
        assert set(operation.input_schema["properties"][name]["enum"]) == values
        assert validator.is_valid({name: sorted(values)[0]})
        assert not validator.is_valid({name: "invented"})


@pytest.mark.parametrize("parameter", ["scope", "model_type", "status"])
def test_model_list_invalid_enum_filters_are_request_validation_errors(parameter: str):
    store = MagicMock()
    app = FastAPI()
    app.include_router(models_api.router)
    app.dependency_overrides[models_api.get_model_store] = lambda: store

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/umrs/models", params={parameter: "invented"})

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["type"] == "enum"
    assert error["loc"] == ["query", parameter]
    store.list_models_with_reasons.assert_not_called()
