"""Schema-only tests for the ADR-115 D-12 ``data.tree`` audit family."""

from __future__ import annotations

from typing import Any

import pytest
from umrs.api import audit_events
from umrs.audit.security_events import DATA_FAMILIES, DATA_SCHEMA_VERSION, emit_data


def test_data_tree_schema_redacts_to_bounded_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(
        audit_events,
        "emit_audit",
        lambda event, **kwargs: rows.append({"event": event, **kwargs}),
    )

    details = emit_data(
        "data.tree",
        actor="alice",
        project_id="project-a",
        outcome="success",
        bucket="owned-bucket",
        prefix="folder/",
        delimiter="/",
        object_count=2,
        prefix_count=1,
        has_next=False,
        objects=[{"key": "folder/secret.txt", "content": "object body"}],
        prefixes=["folder/private/"],
        presigned_url="https://example.invalid/secret?signature=fake",
        credential="not-a-real-credential",
        unbounded="x" * 4096,
    )

    assert DATA_FAMILIES["data.tree"] == {
        "bucket": "id",
        "prefix": "key",
        "delimiter": "key",
        "object_count": "int",
        "prefix_count": "int",
        "has_next": "bool",
    }
    expected = {
        "bucket": "owned-bucket",
        "prefix": "folder/",
        "delimiter": "/",
        "object_count": 2,
        "prefix_count": 1,
        "has_next": False,
        "data_schema": DATA_SCHEMA_VERSION,
        "dropped_keys": 5,
    }
    assert details == expected
    assert rows == [
        {
            "event": "data.tree",
            "actor": "alice",
            "project_id": "project-a",
            "details": expected,
            "outcome": "success",
            "scope": "project",
        }
    ]
