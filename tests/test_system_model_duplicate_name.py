"""Duplicate system-model registration uses the normal model conflict."""

from tests.model_catalog_fake import FakeCatalog, catalog_client, catalog_store
from umrs.model_registry.models import ModelScope


def test_duplicate_system_model_registration_answers_409():
    store = catalog_store(FakeCatalog())
    store.create_model(
        name="shared-model",
        scope=ModelScope.SYSTEM,
        storage_ref="/models/existing",
    )
    client = catalog_client(store)

    response = client.post(
        "/umrs/models/system",
        params={"user_id": "admin", "is_admin": "true"},
        json={"name": "shared-model", "storage_ref": "/models/duplicate"},
    )

    assert response.status_code == 409, response.text
    assert response.json() == {"detail": "Model 'shared-model' already exists in system scope"}
    assert response.headers["x-platform-error-code"] == "models.conflict"


def test_two_users_can_register_models_with_the_same_name():
    store = catalog_store(FakeCatalog())

    alice_model = store.create_model(
        name="shared-model",
        scope=ModelScope.USER,
        storage_ref="/models/alice",
        owner_id="alice",
    )
    bob_model = store.create_model(
        name="shared-model",
        scope=ModelScope.USER,
        storage_ref="/models/bob",
        owner_id="bob",
    )

    assert alice_model.model_id != bob_model.model_id
    assert (alice_model.owner_id, bob_model.owner_id) == ("alice", "bob")
