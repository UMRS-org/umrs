"""The bucket pipeline route takes a registered system embedding model
(parent ADR-128, step A6). The model store and the pipeline are the real ones;
the catalog table, the SQL tables, the model and the object store are fakes.
"""

from __future__ import annotations

import json

import pytest
from model_catalog_fake import FakeCatalog, catalog_store
from pipeline_http_fakes import client
from psycopg2 import OperationalError
from test_bucket_pipeline_settings import BUCKET, NEW, URL, Server
from umrs.api import models as models_api
from umrs.model_registry.models import ModelEntry, ModelScope, ModelStatus, ModelType

CODE = "x-platform-error-code"
MODEL_ID = "mdl-0123456789ab"
NAME = "local-encoder"


@pytest.fixture
def server(monkeypatch):
    running = Server(monkeypatch)
    yield running
    for threads in running.threads:
        threads.close()


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 384}))
    return tmp_path


@pytest.fixture
def catalog(monkeypatch, folder):
    """The registry with one usable model; ``change`` edits its row."""
    table = FakeCatalog()
    monkeypatch.setattr(models_api, "_model_store", catalog_store(table))
    entry = ModelEntry(
        model_id=MODEL_ID,
        name=NAME,
        scope=ModelScope.SYSTEM,
        storage_ref=str(folder),
        model_type=ModelType.EMBEDDING,
        status=ModelStatus.AVAILABLE,
    )
    table.rows[MODEL_ID] = {**dict.fromkeys(_COLUMNS), **_row(entry)}
    table.change = table.rows[MODEL_ID].update
    return table


_COLUMNS = (
    "owner_id",
    "project_id",
    "huggingface_id",
    "description",
    "serving_profile",
    "model_ref_json",
    "execution_authority_default",
    "created_at",
    "updated_at",
    "capabilities",
    "runtime_config",
    "script",
)


_SCRIPT = {
    "file": "run.py",
    "input": {"prefix": "in/"},
    "output": {"globs": ["*.csv"]},
    "image": None,
    "resources": {},
}


def _row(entry: ModelEntry) -> dict:
    return {
        "model_id": entry.model_id,
        "name": entry.name,
        "scope": entry.scope.value,
        "storage_ref": entry.storage_ref,
        "model_type": entry.model_type.value,
        "status": entry.status.value,
    }


def _put(**body):
    return client().put(f"{URL}/pipeline", json={"modality": "text_file", **body})


def _refusal(response, status=400, code="files.pipeline_settings_invalid") -> str:
    assert (response.status_code, response.headers.get(CODE)) == (status, code), response.text
    return response.json()["detail"]


@pytest.mark.parametrize("ref", [NAME, MODEL_ID])
def test_a_registered_model_is_set_and_shown(server, catalog, folder, ref):
    client().post("/umrs/buckets", json=NEW)

    answer = _put(registered_model=ref)

    assert answer.status_code == 200, answer.text
    chosen = {"id": MODEL_ID, "name": NAME}
    assert (answer.json()["model"], answer.json()["registered_model"]) == (NAME, chosen)
    status = client().get(f"{URL}/status").json()
    assert (status["model"], status["registered_model"]) == (NAME, chosen)
    assert str(folder) not in answer.text + json.dumps(status)
    assert set(server.loaded) == {("TransformerEncoder", str(folder), "text_file", "embedding")}
    assert server.rows.pipelines[BUCKET]["registered_model"]["vector_size"] == 384


def test_a_bucket_is_created_with_a_registered_model(server, catalog):
    body = {**NEW, "modality": "text", "registered_model": NAME}

    created = client().post("/umrs/buckets", json=body)

    assert created.status_code == 201, created.text
    assert created.json()["pipeline"]["registered_model"]["id"] == MODEL_ID


def test_a_create_with_a_refused_model_makes_no_bucket(server, catalog):
    for more in ({"registered_model": NAME}, {"modality": "text", "registered_model": "none"}):
        _refusal(client().post("/umrs/buckets", json={**NEW, **more}))
    assert server.store.buckets == set()


def test_an_unknown_and_an_unreadable_model_get_the_same_refusal(server, catalog):
    client().post("/umrs/buckets", json=NEW)
    unknown = _refusal(_put(registered_model="mdl-ffffffffffff"))

    catalog.change({"scope": "user", "owner_id": "bob"})

    unreadable = _refusal(_put(registered_model=MODEL_ID))
    assert unreadable.replace(MODEL_ID, "mdl-ffffffffffff") == unknown


@pytest.mark.parametrize(
    "change",
    [
        {"scope": "user", "owner_id": "alice"},
        {"scope": "project", "project_id": "default"},
        {"model_type": "llm"},
        {"model_type": "science", "script": _SCRIPT},
        {"status": "staging"},
        {"status": "deprecated"},
        {"storage_ref": "", "model_ref_json": {"type": "s3", "uri": "s3://alice.xp.models/m"}},
        {"storage_ref": "s3://alice.xp.models/m"},
    ],
    ids=lambda change: "-".join(str(value) for value in change.values())[:30],
)
def test_a_model_the_server_must_not_load_is_refused(server, catalog, change):
    client().post("/umrs/buckets", json=NEW)
    catalog.change(change)

    _refusal(_put(registered_model=MODEL_ID))

    assert (server.loaded, server.rows.pipelines) == ([], {})


@pytest.mark.parametrize("content", [None, "no json", "[]", "{}", '{"hidden_size": "384"}'])
def test_a_folder_without_a_vector_size_is_refused(server, catalog, folder, content):
    client().post("/umrs/buckets", json=NEW)
    (folder / "config.json").unlink()
    if content is not None:
        (folder / "config.json").write_text(content)

    assert str(folder) not in _refusal(_put(registered_model=NAME))


def test_a_preset_and_a_registered_model_are_not_sent_together(server, catalog):
    client().post("/umrs/buckets", json=NEW)
    _refusal(_put(model="e5-base-v2", registered_model=NAME))
    _refusal(_put(modality="image", registered_model=NAME))
    assert _put(storage_ref="/models/x").status_code == 422


def test_a_server_without_a_readable_registry_is_unavailable(server, catalog, monkeypatch):
    client().post("/umrs/buckets", json=NEW)

    def down():
        raise OperationalError("connection lost")

    monkeypatch.setattr(catalog, "cursor", down)
    _refusal(_put(registered_model=NAME), 503, "files.pipeline_unavailable")
    monkeypatch.setattr(models_api, "_model_store", None)
    _refusal(_put(registered_model=NAME), 503, "files.pipeline_unavailable")
