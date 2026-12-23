"""``PATCH /umrs/models/{id}`` changes only the capabilities it is sent.

Building a whole ``ModelCapabilities`` from the request resets every omitted
flag to its default. In particular, the runtime requirements are not fields
on ``CapabilitiesRequest``, so every capabilities PATCH used to clear them.
"""

from __future__ import annotations

import pytest
from tests.model_catalog_fake import FakeCatalog, catalog_client, catalog_store
from umrs.model_registry.capabilities import ModelCapabilities
from umrs.model_registry.models import ModelScope

ADMIN = {"user_id": "admin", "is_admin": "true"}
STORED = ModelCapabilities(
    supports_tool_calling=True,
    supports_vision=True,
    supports_reasoning=True,
    requires_eager_mode=True,
    requires_triton_moe_fallback=True,
    requires_fp8_kv_cache=True,
    requires_chat_template_string=True,
    requires_mm_encoder_tp_data=True,
    model_family="example",
    max_output_tokens=4096,
    max_position_embeddings=32768,
    reasoning_effort_levels=["low", "high"],
    reasoning_effort_default="low",
)


@pytest.fixture
def patched():
    catalog = FakeCatalog()
    store = catalog_store(catalog)
    model = store.create_model(
        name="capable",
        scope=ModelScope.SYSTEM,
        storage_ref="/models/capable",
        capabilities=STORED,
    )
    client = catalog_client(store)

    def send(body: dict) -> dict:
        response = client.patch(f"/umrs/models/{model.model_id}", params=ADMIN, json=body)
        assert response.status_code == 200, response.text
        stored = catalog.rows[model.model_id]["capabilities"]
        assert response.json()["capabilities"] == stored
        fetched = client.get(f"/umrs/models/{model.model_id}", params=ADMIN)
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["capabilities"] == stored
        return stored

    return send


def test_unsent_capability_requirements_are_kept(patched):
    stored = patched({"capabilities": {"supports_structured_output": True}})
    assert stored == STORED.to_dict() | {"supports_structured_output": True}


def test_an_explicit_false_is_stored(patched):
    stored = patched({"capabilities": {"supports_vision": False}})
    assert stored == STORED.to_dict() | {"supports_vision": False}


def test_an_explicit_null_clears_a_field(patched):
    stored = patched({"capabilities": {"max_output_tokens": None}})
    expected = STORED.to_dict()
    expected.pop("max_output_tokens")
    assert stored == expected


def test_a_patch_without_capabilities_leaves_them_alone(patched):
    assert patched({"description": "new text"}) == STORED.to_dict()
