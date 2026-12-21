"""ADR-128 B5: approved model-folder roots for non-admin user models."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import pytest
import yaml
from tests.model_catalog_fake import FakeCatalog
from tests.test_science_model_entry import SCRIPT
from umrs.model_registry.models import ModelRef, ModelScope, ModelType
from umrs.model_registry.script_contract import ModelScript
from umrs.model_registry.store import AccessContext, ModelStore, PathValidator
from umrs.model_registry.store.errors import PathNotAllowedError
from umrs.orchestrator.site_config import load_site_config

ALICE = AccessContext(user_id="alice")
SCHEMA = Path(__file__).resolve().parents[1] / "src/umrs/orchestrator/site-config.schema.json"


def _configure(monkeypatch: pytest.MonkeyPatch, roots: list[str] | None) -> None:
    folders = None if roots is None else SimpleNamespace(approved_roots=roots)
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.get_site_config",
        lambda: SimpleNamespace(model_folders=folders),
    )


def _store(patterns: list[str]) -> ModelStore:
    return ModelStore(FakeCatalog(), path_validator=PathValidator(patterns))


def _create(
    store: ModelStore,
    storage_ref: str,
    ctx: AccessContext = ALICE,
):
    return store.create_model(
        "own-model",
        ModelScope.USER,
        storage_ref,
        owner_id=ctx.user_id,
        ctx=ctx,
    )


def _visible_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModelStore, Path]:
    root = tmp_path / "approved/{user_id}/models"
    model = tmp_path / "approved/alice/models/model"
    model.mkdir(parents=True)
    _configure(monkeypatch, [str(root)])
    store = _store([str(tmp_path / "approved/{owner_id}/models/*")])
    return store, model


def test_site_config_defaults_to_no_model_folder_policy(tmp_path: Path) -> None:
    path = tmp_path / "site.yaml"
    path.write_text("name: model-folders\n")

    assert load_site_config(str(path)).model_folders is None


def test_site_config_parses_approved_roots(tmp_path: Path) -> None:
    path = tmp_path / "site.yaml"
    path.write_text(
        "name: model-folders\n"
        "model_folders:\n"
        "  approved_roots: ['/shared/users/{user_id}/models', '/home/{user_id}/models']\n"
    )

    cfg = load_site_config(str(path))

    assert cfg.model_folders is not None
    assert cfg.model_folders.approved_roots == [
        "/shared/users/{user_id}/models",
        "/home/{user_id}/models",
    ]


@pytest.mark.parametrize(
    "block",
    [
        "model_folders:\n  approved_roots: ['/shared/{user_id}']\n  unknown: true\n",
        "model_folders: {}\n",
        "model_folders:\n  approved_roots: []\n",
        "model_folders:\n  approved_roots: ['relative/{user_id}']\n",
        "model_folders:\n  approved_roots: ['/shared/{user_id}', '/shared/{user_id}']\n",
        "model_folders:\n  approved_roots: ['/shared/{user_id}', '']\n",
    ],
)
def test_invalid_model_folder_blocks_are_refused(tmp_path: Path, block: str) -> None:
    path = tmp_path / "site.yaml"
    path.write_text("name: model-folders\n" + block)

    with pytest.raises(ValueError, match=r"^site\.yaml model_folders"):
        load_site_config(str(path))


def test_schema_accepts_the_block_and_refuses_unknown_keys() -> None:
    schema = json.loads(SCHEMA.read_text())
    valid = {
        "name": "model-folders",
        "model_folders": {"approved_roots": ["/shared/users/{user_id}/models"]},
    }

    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(valid, schema)
    invalid = {
        "name": "model-folders",
        "model_folders": {"approved_roots": ["/shared"], "extra": True},
    }
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(invalid, schema)


def test_non_admin_user_path_below_the_callers_root_registers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure(monkeypatch, ["/approved/{user_id}/models"])
    store = _store(["/approved/{owner_id}/models/*"])

    entry = _create(store, "/approved/alice/models/model")

    assert entry.storage_ref == "/approved/alice/models/model"


@pytest.mark.parametrize(
    "storage_ref",
    [
        "/approved/bob/models/model",
        "/elsewhere/alice/models/model",
        "/approved/alice/models/../model",
        "approved/alice/models/model",
        "/approved/alice/models",
    ],
)
def test_non_admin_user_path_outside_its_expanded_root_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    storage_ref: str,
) -> None:
    _configure(monkeypatch, ["/approved/{user_id}/models"])
    store = _store(["/*"])

    with pytest.raises(PathNotAllowedError):
        _create(store, storage_ref)
    assert not store.conn.rows


def test_an_unsafe_caller_id_has_no_approved_root(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, ["/approved/{user_id}/models"])
    store = _store(["/*"])
    ctx = AccessContext(user_id="alice/bob")

    with pytest.raises(PathNotAllowedError):
        _create(store, "/approved/alice/bob/models/model", ctx)


@pytest.mark.parametrize(
    "path",
    ["/approved/alice/models-other/model", "/approved/alice/models", "/approved/alice/models/"],
)
def test_a_sibling_of_a_root_and_the_root_itself_are_refused(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    _configure(monkeypatch, ["/approved/{user_id}/models"])
    store = _store(["/*"])

    with pytest.raises(PathNotAllowedError):
        _create(store, path)


def test_a_missing_server_path_is_accepted_lexically(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, ["/not-mounted/{user_id}/models"])
    store = _store(["/not-mounted/{owner_id}/models/*"])

    entry = _create(store, "/not-mounted/alice/models/model")

    assert entry.storage_ref == "/not-mounted/alice/models/model"


def test_a_visible_directory_registers_its_realpath(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, model = _visible_store(tmp_path, monkeypatch)

    entry = _create(store, str(model))

    assert entry.storage_ref == os.path.realpath(model)


def test_a_visible_symlink_component_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, model = _visible_store(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    model.rmdir()
    model.symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathNotAllowedError):
        _create(store, str(model))


def test_a_symlink_inside_a_visible_model_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, model = _visible_store(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (model / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(PathNotAllowedError):
        _create(store, str(model))


def test_a_visible_regular_file_is_not_a_model_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, model = _visible_store(tmp_path, monkeypatch)
    model.rmdir()
    model.write_text("not a directory")

    with pytest.raises(PathNotAllowedError):
        _create(store, str(model))


@pytest.mark.parametrize(
    "error",
    [
        ValueError("malformed model_folders"),
        yaml.YAMLError("malformed site.yaml"),
        OSError("site.yaml is unreadable"),
    ],
)
def test_configuration_errors_do_not_disable_the_policy(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    store = _store(["/legacy/{owner_id}/models/*"])

    def broken_config():
        raise error

    monkeypatch.setattr("umrs.orchestrator.site_config.get_site_config", broken_config)

    with pytest.raises(type(error), match=str(error)):
        _create(store, "/legacy/alice/models/model")
    assert not store.conn.rows


def test_a_site_without_the_block_keeps_legacy_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure(monkeypatch, None)
    store = _store(["/legacy/{owner_id}/models/*"])
    original = "/legacy/alice/models/nested/../model"

    entry = _create(store, original)

    assert entry.storage_ref == original


def test_administrator_user_registration_keeps_the_legacy_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure(monkeypatch, ["/approved/{user_id}/models"])
    store = _store(["/legacy/{owner_id}/models/*"])
    admin = AccessContext(user_id="admin", is_admin=True)

    entry = _create(store, "/legacy/admin/models/model", admin)

    assert entry.storage_ref == "/legacy/admin/models/model"


def test_system_and_project_registration_do_not_read_the_new_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(["/legacy/system/*", "/legacy/projects/{project_id}/models/*"])
    monkeypatch.setattr(
        "umrs.orchestrator.site_config.get_site_config",
        lambda: (_ for _ in ()).throw(AssertionError("policy must not be read")),
    )
    admin = AccessContext(user_id="admin", is_admin=True)

    system = store.create_model("system", ModelScope.SYSTEM, "/legacy/system/model", ctx=admin)
    project = store.create_model(
        "project",
        ModelScope.PROJECT,
        "/legacy/projects/team/models/model",
        project_id="team",
        ctx=AccessContext(user_id="alice", project_memberships={"team"}),
    )

    assert system.storage_ref == "/legacy/system/model"
    assert project.storage_ref == "/legacy/projects/team/models/model"


def test_bucket_folder_science_registration_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure(monkeypatch, ["/approved/{user_id}/models"])
    store = _store(["/unused/*"])
    folder = ModelRef.from_dict({"type": "s3_ref", "bucket": "alice.models", "key": "models/demo/"})

    entry = store.create_model(
        "science",
        ModelScope.USER,
        "",
        model_type=ModelType.SCIENCE,
        owner_id="alice",
        model_ref=folder,
        script=ModelScript.from_dict(SCRIPT),
        ctx=ALICE,
    )

    assert entry.storage_ref == ""
    assert entry.model_ref == folder
