from __future__ import annotations

import json

import pytest
from umrs.core.TaskCmdStatus import TaskCmd
from umrs.model_registry.models import ModelScope
from umrs.server import model_registry_handler as handler


def test_membership_mapping_rejects_a_non_object_as_a_type_error():
    with pytest.raises(TypeError, match="must be a JSON object"):
        handler._normalize_project_memberships([])


def test_handle_register_rejects_system_scope_for_non_admin(tmp_path, monkeypatch):
    model_dir = tmp_path / "system-model"
    model_dir.mkdir()

    monkeypatch.setenv("MODEL_ALLOWED_PATHS", f"{tmp_path}/*")
    monkeypatch.setattr(handler, "_catalog_path", lambda: str(tmp_path / "catalog.json"))

    payload = json.dumps(
        {
            "name": "system-model",
            "path": str(model_dir),
            "scope": ModelScope.SYSTEM.value,
        }
    )

    result = json.loads(handler._handle_register("alice", payload))

    assert result["status"] == "error"
    assert "system" in result["message"].lower()


def test_handle_register_rejects_unapproved_project_path(tmp_path, monkeypatch):
    model_dir = tmp_path / "outside-project-root"
    model_dir.mkdir()

    monkeypatch.setenv("MODEL_ALLOWED_PATHS", f"{tmp_path}/*")
    monkeypatch.setenv("UMRS_MODEL_PROJECT_MEMBERSHIPS", json.dumps({"alice": ["proj-123"]}))
    monkeypatch.setattr(handler, "_catalog_path", lambda: str(tmp_path / "catalog.json"))

    payload = json.dumps(
        {
            "name": "project-model",
            "path": str(model_dir),
            "scope": ModelScope.PROJECT.value,
            "project_id": "proj-123",
        }
    )

    result = json.loads(handler._handle_register("alice", payload))

    assert result["status"] == "error"
    assert "allowed" in result["message"].lower()


def test_handle_download_rejects_project_scope_without_membership(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "MODEL_ALLOWED_PATHS",
        "/shared/projects/{project_id}/models/*:/shared/users/{owner_id}/models/*",
    )
    monkeypatch.setenv("UMRS_MODEL_PROJECT_MEMBERSHIPS", json.dumps({"alice": ["proj-123"]}))
    monkeypatch.setattr(handler, "_catalog_path", lambda: str(tmp_path / "catalog.json"))

    payload = json.dumps(
        {
            "repo_id": "org/demo-model",
            "name": "demo-model",
            "scope": ModelScope.PROJECT.value,
            "project_id": "proj-999",
            "staging_dir": "/shared/projects/proj-999/models/experimental",
        }
    )

    result = json.loads(handler._handle_download("alice", payload))

    assert result["status"] == "error"
    assert "project" in result["message"].lower()


def test_handle_list_filters_models_by_visibility(tmp_path, monkeypatch):
    monkeypatch.setattr(handler, "_catalog_path", lambda: str(tmp_path / "catalog.json"))
    monkeypatch.setenv("UMRS_MODEL_PROJECT_MEMBERSHIPS", json.dumps({"alice": ["proj-123"]}))

    handler._save_catalog(
        {
            "models": [
                {"name": "sys", "scope": "system", "storage_ref": "/models/sys"},
                {
                    "name": "mine",
                    "scope": "user",
                    "owner_id": "alice",
                    "storage_ref": "/shared/users/alice/models/mine",
                },
                {
                    "name": "other",
                    "scope": "user",
                    "owner_id": "bob",
                    "storage_ref": "/shared/users/bob/models/other",
                },
                {
                    "name": "team",
                    "scope": "project",
                    "project_id": "proj-123",
                    "storage_ref": "/shared/projects/proj-123/models/team",
                },
                {
                    "name": "secret-team",
                    "scope": "project",
                    "project_id": "proj-999",
                    "storage_ref": "/shared/projects/proj-999/models/secret",
                },
            ]
        }
    )

    result = json.loads(handler._handle_list("alice", "{}"))

    assert result["status"] == "ok"
    assert [model["name"] for model in result["models"]] == ["sys", "mine", "team"]


def test_handle_model_command_prefers_backend_for_list():
    class DummyBackend:
        def __init__(self):
            self.calls = []

        def list_models(self, client_id, payload_str):
            self.calls.append((client_id, payload_str))
            return json.dumps({"status": "ok", "models": [{"name": "shared-model"}]})

    backend = DummyBackend()

    result = json.loads(
        handler.handle_model_command(TaskCmd.MODEL_LIST, "alice", "{}", backend=backend)
    )

    assert result["status"] == "ok"
    assert result["models"] == [{"name": "shared-model"}]
    assert backend.calls == [("alice", "{}")]


class _ListRow:
    def __init__(self, name: str) -> None:
        self.name = name

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name}


class _PageStore:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.calls = []

    def list_models(self, *, ctx, scope=None, limit=100, offset=0):
        self.calls.append((ctx.user_id, scope, limit, offset))
        return [_ListRow(name) for name in self.names[offset : offset + limit]]


def _durable_backend(store, monkeypatch):
    backend = object.__new__(handler.DurableModelCommandBackend)
    monkeypatch.setattr(backend, "_with_store", lambda callback: callback(store))
    return backend


def test_direct_lookup_finds_a_row_beyond_the_store_default_page(monkeypatch):
    store = _PageStore([f"model-{index:03d}" for index in range(201)])
    backend = _durable_backend(store, monkeypatch)

    first = json.loads(backend.list_models("alice", json.dumps({"limit": 200, "offset": 0})))
    second = json.loads(backend.list_models("alice", json.dumps({"limit": 200, "offset": 200})))

    assert len(first["models"]) == 200
    assert {"name": "model-200"} not in first["models"]
    assert {"name": "model-200"} in second["models"]
    assert [(call[2], call[3]) for call in store.calls] == [(200, 0), (200, 200)]
    assert {call[0] for call in store.calls} == {"alice"}


@pytest.mark.parametrize("durable", [False, True])
@pytest.mark.parametrize(
    "bounds",
    [
        {"limit": 0},
        {"limit": 1001},
        {"limit": "200"},
        {"limit": True},
        {"offset": -1},
        {"offset": 1.5},
        {"offset": False},
    ],
)
def test_handle_list_rejects_malformed_bounds(bounds, durable, tmp_path, monkeypatch):
    store = _PageStore([])
    backend = _durable_backend(store, monkeypatch) if durable else None
    monkeypatch.setattr(handler, "_catalog_path", lambda: str(tmp_path / "catalog.json"))

    result = json.loads(handler._handle_list("alice", json.dumps(bounds), backend=backend))

    field = next(iter(bounds))
    assert result["status"] == "error"
    assert field in result["message"]
    assert store.calls == []
