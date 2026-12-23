"""Authorization tests for ownership of newly registered user models."""

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.models import get_model_store, router
from umrs.model_registry.models import ModelEntry, ModelScope


@pytest.fixture(autouse=True)
def _mvp_auth(monkeypatch):
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")


def _client(store: MagicMock) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_model_store] = lambda: store
    return TestClient(app)


def _store_with_entry(owner_id: str) -> MagicMock:
    store = MagicMock()
    store.create_model.return_value = ModelEntry(
        model_id="mdl-user-1",
        name="example",
        scope=ModelScope.USER,
        owner_id=owner_id,
        storage_ref="/models/example",
    )
    return store


def _request(owner_id: str | None = None) -> dict:
    payload = {
        "name": "example",
        "scope": "user",
        "storage_ref": "/models/example",
    }
    if owner_id is not None:
        payload["owner_id"] = owner_id
    return payload


def test_non_admin_cannot_register_user_model_for_another_owner():
    store = _store_with_entry("bob")

    with _client(store) as client:
        response = client.post(
            "/umrs/models",
            params={"user_id": "alice"},
            json=_request("bob"),
        )

    assert response.status_code == 403
    store.create_model.assert_not_called()


def test_non_admin_registering_without_owner_owns_the_model():
    store = _store_with_entry("alice")

    with _client(store) as client:
        response = client.post(
            "/umrs/models",
            params={"user_id": "alice"},
            json=_request(),
        )

    assert response.status_code == 201
    assert store.create_model.call_args.kwargs["owner_id"] == "alice"
    assert response.json()["owner_id"] == "alice"


def test_non_admin_can_register_user_model_for_self():
    store = _store_with_entry("alice")

    with _client(store) as client:
        response = client.post(
            "/umrs/models",
            params={"user_id": "alice"},
            json=_request("alice"),
        )

    assert response.status_code == 201
    assert store.create_model.call_args.kwargs["owner_id"] == "alice"
    assert response.json()["owner_id"] == "alice"


def test_admin_can_register_user_model_for_another_owner():
    store = _store_with_entry("bob")

    with _client(store) as client:
        response = client.post(
            "/umrs/models",
            params={"user_id": "admin", "is_admin": "true"},
            json=_request("bob"),
        )

    assert response.status_code == 201
    assert store.create_model.call_args.kwargs["owner_id"] == "bob"
    assert response.json()["owner_id"] == "bob"
