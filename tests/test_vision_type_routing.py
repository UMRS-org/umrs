"""A step that asks for a model of type ``vision`` finds one whose
``supports_vision`` flag is unset (live, 2027-01-02: a ready segmentation
model was passed over and the run failed with "no matching active endpoint").
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from umrs.api import endpoints, models
from umrs.server import step_router


def _entry(name: str, model_type: str, vision: bool) -> dict[str, Any]:
    return {
        "name": name,
        "model_type": model_type,
        "capabilities": {"supports_vision": vision, "supports_tool_calling": False},
    }


CATALOG = {
    entry["name"]: entry
    for entry in (
        _entry("segmenter", "vision", vision=False),
        _entry("image-chat", "chat", vision=True),
        _entry("text-chat", "chat", vision=False),
    )
}

CASES = [
    (["vision"], "vision", {"segmenter"}),
    # No type named: a chat step that wants image input keeps the flag's answer.
    (["vision"], None, {"image-chat"}),
    (["vision"], "chat", {"image-chat"}),
    # Any other tag is still checked.
    (["vision", "tool_calling"], "vision", set()),
]


@pytest.mark.parametrize(("tags", "model_type", "expected"), CASES)
def test_step_candidates(
    monkeypatch: pytest.MonkeyPatch, tags: list[str], model_type: str | None, expected: set[str]
) -> None:
    rows = [SimpleNamespace(to_dict=lambda entry=entry: entry) for entry in CATALOG.values()]
    store = SimpleNamespace(list_models=lambda *_args, **_kwargs: rows)
    monkeypatch.setattr(models, "get_model_store", lambda: store)

    found = step_router._registry_models(tags, model_type)

    assert {entry["name"] for entry in found} == expected


@pytest.mark.parametrize(("tags", "model_type", "expected"), CASES)
def test_endpoint_list_filter(
    monkeypatch: pytest.MonkeyPatch, tags: list[str], model_type: str | None, expected: set[str]
) -> None:
    monkeypatch.setattr(endpoints, "_resolve_registered_model_entry", CATALOG.get)

    passed = {
        name
        for name in CATALOG
        if endpoints._endpoint_passes_capability_filter({"model": name}, tags, model_type)
    }

    assert passed == expected
