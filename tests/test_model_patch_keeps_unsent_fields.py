"""``PATCH /umrs/models/{id}`` changes only the serving fields it is sent.

Until 2026-12-18 the route built a whole ``ServingProfile`` from the request.
Every field the caller left out went back to its default, and three fields the
request model does not know (``pipeline_parallel_size``, ``api_base``,
``recommended_node_count``) were erased by every PATCH.
"""

from __future__ import annotations

import pytest
from tests.model_catalog_fake import FakeCatalog, catalog_client, catalog_store
from umrs.model_registry.models import ModelScope, ServingProfile

ADMIN = {"user_id": "admin", "is_admin": "true"}
STORED = ServingProfile(
    tensor_parallel_size=4,
    pipeline_parallel_size=2,
    max_model_len=32768,
    dtype="bfloat16",
    api_base="http://model.example/v1",
    recommended_gpu_count=4,
    recommended_node_count=2,
)


@pytest.fixture
def patched():
    catalog = FakeCatalog()
    store = catalog_store(catalog)
    model = store.create_model(
        name="large",
        scope=ModelScope.SYSTEM,
        storage_ref="/models/large",
        serving_profile=STORED,
    )
    client = catalog_client(store)

    def send(body: dict) -> dict:
        response = client.patch(f"/umrs/models/{model.model_id}", params=ADMIN, json=body)
        assert response.status_code == 200, response.text
        stored = catalog.rows[model.model_id]["serving_profile"]
        assert response.json()["serving_profile"] == stored
        return stored

    return send


def test_unsent_serving_fields_are_kept(patched):
    stored = patched({"serving_profile": {"max_model_len": 8192}})
    assert stored == STORED.to_dict() | {"max_model_len": 8192}


def test_an_explicit_null_clears_a_field(patched):
    stored = patched({"serving_profile": {"max_model_len": None}})
    assert stored == STORED.to_dict() | {"max_model_len": None}


def test_a_patch_without_a_serving_profile_leaves_it_alone(patched):
    assert patched({"description": "new text"}) == STORED.to_dict()
