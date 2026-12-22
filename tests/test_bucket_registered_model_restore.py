"""Stored registered-model settings are resolved again at start and reload."""

from __future__ import annotations

import json

import pytest
from model_catalog_fake import FakeCatalog, catalog_store
from pipeline_http_fakes import client
from test_bucket_pipeline_settings import BUCKET, NEW, Server
from umrs.api import models as models_api

CODE = "x-platform-error-code"
MODEL_ID = "mdl-0123456789ab"
NAME = "local-encoder"


@pytest.fixture
def catalog():
    running = FakeCatalog()
    running.rows[MODEL_ID] = {
        "model_id": MODEL_ID,
        "name": NAME,
        "scope": "system",
        "owner_id": None,
        "project_id": None,
        "storage_ref": "/models/local-encoder",
        "model_type": "embedding",
        "huggingface_id": None,
        "description": None,
        "serving_profile": {},
        "status": "available",
        "model_ref_json": None,
        "execution_authority_default": "compose",
        "created_at": None,
        "updated_at": None,
        "capabilities": {},
        "runtime_config": {},
        "script": None,
    }
    return running


@pytest.fixture
def server(monkeypatch, catalog, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 384}))
    catalog.rows[MODEL_ID]["storage_ref"] = str(tmp_path)
    monkeypatch.setattr(models_api, "_model_store", catalog_store(catalog))
    running = Server(monkeypatch)
    yield running
    for threads in running.threads:
        threads.close()


def _create(registered=True):
    settings = {"modality": "text"}
    if registered:
        settings["registered_model"] = NAME
    response = client().post("/umrs/buckets", json={**NEW, **settings})
    assert response.status_code == 201, response.text


def _status():
    return client().get(f"/umrs/buckets/{BUCKET}/status")


def _break_registry_entry(catalog, change):
    if change == "deleted":
        del catalog.rows[MODEL_ID]
    elif change == "unavailable":
        catalog.rows[MODEL_ID]["status"] = "deprecated"
    else:
        catalog.rows[MODEL_ID]["scope"] = "user"
        catalog.rows[MODEL_ID]["owner_id"] = "alice"


def _assert_unusable(change):
    response = _status()
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pipeline_configured"] is False
    reason = body["reason"]
    assert MODEL_ID in reason and NAME in reason
    expected = {
        "deleted": "no longer registered",
        "unavailable": "deprecated",
        "not_system": "not a system model",
    }
    assert expected[change] in reason


def test_restart_waits_for_the_model_store_then_restores(server, monkeypatch, catalog):
    _create()
    monkeypatch.setattr(models_api, "_model_store", None)

    server.restart()
    assert server.cfg.get(BUCKET) is None
    unavailable = _status()
    assert unavailable.status_code == 503
    assert unavailable.headers[CODE] == "files.pipeline_unavailable"

    monkeypatch.setattr(models_api, "_model_store", catalog_store(catalog))
    restored = _status()
    assert restored.status_code == 200, restored.text
    assert restored.json()["pipeline_configured"] is True
    assert restored.json()["registered_model"] == {"id": MODEL_ID, "name": NAME}

    entry = server.cfg.get(BUCKET)
    server.reload()
    assert server.cfg.get(BUCKET) is entry


@pytest.mark.parametrize("change", ["deleted", "unavailable", "not_system"])
def test_an_unusable_registry_entry_after_restart_has_a_status_reason(server, catalog, change):
    _create()
    _break_registry_entry(catalog, change)

    server.restart()

    assert server.cfg.get(BUCKET) is None
    _assert_unusable(change)


@pytest.mark.parametrize("change", ["deleted", "unavailable", "not_system"])
def test_an_unusable_registry_entry_during_reload_withdraws_the_live_entry(server, catalog, change):
    _create()
    assert server.cfg.get(BUCKET) is not None
    _break_registry_entry(catalog, change)

    server.reload(fails=True)

    assert server.cfg.get(BUCKET) is None
    _assert_unusable(change)


def test_a_transient_registry_failure_during_reload_keeps_the_live_entry(server, monkeypatch):
    _create()
    entry = server.cfg.get(BUCKET)

    def unavailable():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(models_api, "get_optional_model_store", unavailable)
    server.reload(fails=True)

    assert server.cfg.get(BUCKET) is entry
    assert _status().json()["pipeline_configured"] is True


def test_preset_restoration_does_not_need_the_model_store(server, monkeypatch):
    _create(registered=False)
    monkeypatch.setattr(models_api, "_model_store", None)

    for restore in (server.reload, server.restart):
        restore()
        response = _status()
        assert response.status_code == 200, response.text
        assert response.json()["pipeline_configured"] is True
        assert "reason" not in response.json()
