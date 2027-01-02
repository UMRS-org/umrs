"""Scientific Catalog access responses identify the owning project."""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import scientific_catalogs
from umrs.api.jobs import CallerIdentity

_ROW = {
    "catalog_id": "scat-1",
    "project_id": "proj-a",
    "access": [],
    "access_confirmed": [],
}


def _client(store: MagicMock) -> TestClient:
    app = FastAPI()
    app.include_router(scientific_catalogs.router)
    app.dependency_overrides[scientific_catalogs._store_dep] = lambda: store
    app.dependency_overrides[scientific_catalogs.get_caller_identity] = lambda: CallerIdentity(
        user_id="alice", project_id="proj-a"
    )
    return TestClient(app)


def test_get_and_put_access_name_the_owning_project(monkeypatch) -> None:
    store = MagicMock()
    store.get.return_value = dict(_ROW)
    store.set_access.return_value = dict(_ROW)
    monkeypatch.setattr(scientific_catalogs, "confirmed_entries", lambda *_args: [])
    client = _client(store)

    get_response = client.get("/umrs/scientific-catalogs/scat-1/access")
    assert get_response.status_code == 200, get_response.text
    assert get_response.json() == {
        "catalog_id": "scat-1",
        "project_id": "proj-a",
        "access": [],
    }

    put_response = client.put("/umrs/scientific-catalogs/scat-1/access", json={"access": []})
    assert put_response.status_code == 200, put_response.text
    assert put_response.json() == {
        **_ROW,
        "effective_readers": {
            "tier": "live members of project proj-a",
            "entries": [],
        },
    }
