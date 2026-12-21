"""Resolved registered models in API bucket pipeline settings (ADR-128 A6)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from pipeline_http_fakes import bucket_entry, make_pipeline
from umrs.server import bucket_pipeline

BUCKET = "alice.proj.notes"
MODEL_ID = "mdl-0123456789ab"


def _registered(**changes):
    model = {
        "id": MODEL_ID,
        "name": "local-encoder",
        "storage_ref": "/models/local-encoder",
        "vector_size": 384,
    }
    model.update(changes)
    return model


def _settings(modality="text", **changes):
    return bucket_pipeline.checked_settings(modality, registered_model=_registered(**changes))


def test_registered_settings_are_accepted_and_survive_a_stored_row():
    settings = _settings("text_file")

    assert settings == {
        "modality": "text_file",
        "task": "embedding",
        "registered_model": _registered(),
    }
    assert bucket_pipeline._checked_row(settings) == settings


def test_registered_entry_loads_the_local_transformer(monkeypatch):
    settings = _settings()
    calls = []

    def fake_load(cfg, modality, task=None):
        calls.append((cfg, modality, task))
        return SimpleNamespace(model=object(), return_type="embedding")

    monkeypatch.setattr(bucket_pipeline, "load_model", fake_load)
    monkeypatch.setattr(
        bucket_pipeline,
        "create_db",
        lambda *_args: (
            SimpleNamespace(
                has_column=lambda _table, _column: True,
                count_s3_objects=lambda _table: 0,
            ),
            "alice_db",
        ),
    )
    monkeypatch.setattr(bucket_pipeline, "create_db_user", lambda *_args: None)
    monkeypatch.setattr(
        bucket_pipeline,
        "configure_table",
        lambda _db, cfg, _modality, _model: (cfg["table_name"], True, []),
    )
    make_pipeline(monkeypatch, {BUCKET: bucket_entry(BUCKET)})

    entry = bucket_pipeline.build_entry(BUCKET, "alice", settings, object())

    assert calls == [
        (
            {
                "model_name": "/models/local-encoder",
                "model_type": "TransformerEncoder",
                "vector_size": 384,
                "return_type": None,
            },
            "text",
            "embedding",
        )
    ]
    assert entry.model.model is not None
    assert entry.api_settings == settings
    assert entry.table_name == bucket_pipeline.table_name(BUCKET, settings)


def test_apply_settings_loads_a_registered_model(monkeypatch):
    settings = _settings()
    loads = []
    entry = bucket_entry(BUCKET, api_settings=settings)
    store = SimpleNamespace(set_pipeline=lambda _bucket, _settings: True)
    monkeypatch.setattr(
        bucket_pipeline,
        "_load_settings",
        lambda received: loads.append(received),
    )
    monkeypatch.setattr(bucket_pipeline, "build_entry", lambda *_args: entry)
    pipeline = make_pipeline(monkeypatch, {})

    applied = bucket_pipeline.apply_settings(
        pipeline.cfg, store, BUCKET, "alice", settings, object()
    )

    assert loads == [settings]
    assert applied.entry is entry
    assert pipeline.cfg.get(BUCKET) is entry


def test_registered_table_name_depends_on_the_id_not_its_metadata():
    settings = _settings()
    expected = bucket_pipeline.table_name(BUCKET, settings)

    assert bucket_pipeline.table_name(BUCKET, _settings(name="renamed")) == expected
    assert bucket_pipeline.table_name(BUCKET, _settings(storage_ref="/models/moved")) == expected
    assert bucket_pipeline.table_name(BUCKET, _settings(vector_size=768)) == expected
    assert bucket_pipeline.table_name(BUCKET, _settings(id="mdl-fedcba987654")) != expected


@pytest.mark.parametrize("field", ["id", "name", "storage_ref", "vector_size"])
def test_a_missing_registered_field_is_refused(field):
    model = _registered()
    del model[field]

    with pytest.raises(bucket_pipeline.SettingsError):
        bucket_pipeline.checked_settings("text", registered_model=model)


@pytest.mark.parametrize(
    "model",
    [
        _registered(id="not-a-model-id"),
        _registered(name=""),
        _registered(storage_ref="models/local-encoder"),
        _registered(vector_size=0),
        _registered(vector_size=-1),
        _registered(vector_size="384"),
    ],
)
def test_an_invalid_registered_value_is_refused(model):
    with pytest.raises(bucket_pipeline.SettingsError):
        bucket_pipeline.checked_settings("text", registered_model=model)


@pytest.mark.parametrize("modality", ["image", "volume"])
def test_a_registered_model_only_takes_text_modalities(modality):
    with pytest.raises(bucket_pipeline.SettingsError):
        _settings(modality)


def test_a_preset_and_a_registered_model_together_are_refused():
    with pytest.raises(bucket_pipeline.SettingsError):
        bucket_pipeline.checked_settings("text", model="e5-base-v2", registered_model=_registered())


def test_an_unknown_registered_field_is_refused():
    with pytest.raises(bucket_pipeline.SettingsError):
        _settings(model_type="SentenceTransformer")


def test_a_stored_registered_row_is_checked_again():
    settings = _settings()
    stored = copy.deepcopy(settings)
    stored["registered_model"]["storage_ref"] = "relative/folder"

    with pytest.raises(bucket_pipeline.SettingsError):
        bucket_pipeline._checked_row(stored)
