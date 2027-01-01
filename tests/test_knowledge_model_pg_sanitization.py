"""Regression: postgres jsonb must never reject content for NUL bytes.

Live crash (2026-08-13): knowledge→understand→persist crashed with
``psycopg2.errors.UntranslatableCharacter`` when user payload carried raw NUL
bytes inside extracted knowledge content. `_sanitize_pg_json` is the
contract-level guard at every jsonb insert path of pg_store.
"""

from __future__ import annotations

from fake_pg_pool import FakePool
from umrs.knowledge_model import KnowledgeObjectStatus, KnowledgeObjectType
from umrs.knowledge_model.pg_store import PgKnowledgeModelStore, _sanitize_pg_json


def test_nul_replaced_recursively():
    dirty = {
        "payload\x00key": "val\x00ue",
        "nested": [{"a\x00": ["b\x00c", 1, None]}, {"ok": "fine"}],
        "num": 5,
        "none": None,
        "bool": True,
    }
    out = _sanitize_pg_json(dirty)
    assert out["payload\ufffdkey"] == "val\ufffdue"
    assert out["nested"][0]["a\ufffd"][0] == "b\ufffdc"
    assert out["num"] == 5
    assert out["none"] is None
    assert out["bool"] is True


def test_clean_passthrough_unchanged():
    clean = {"a": "b", "c": [1, 2]}

    assert _sanitize_pg_json(clean) == clean


def test_scalar_identity():
    assert _sanitize_pg_json(3) == 3
    assert _sanitize_pg_json(None) is None
    assert _sanitize_pg_json("x\x00y") == "x\ufffdy"


def test_search_objects_escapes_like_wildcards():
    pool = FakePool()
    store = PgKnowledgeModelStore(pool)

    assert (
        store.search_objects(
            r"100%_Done\path",
            project_id="proj-1",
            object_type=KnowledgeObjectType.HYPOTHESIS,
            limit=7,
        )
        == []
    )

    sql, params = pool.record[0]
    needle = r"%100\%\_done\\path%"
    assert sql.count("LIKE %s ESCAPE '\\'") == 3
    assert params == [
        KnowledgeObjectStatus.DELETED.value,
        needle,
        needle,
        needle,
        "proj-1",
        "hypothesis",
        7,
    ]
    assert "project_id = %s" in sql
    assert "object_type = %s" in sql
    assert "status != %s" in sql
    assert sql.endswith("ORDER BY created_at DESC LIMIT %s")

    store.search_objects("Plain Text", project_id="proj-1", limit=5)
    _, ordinary_params = pool.record[1]
    assert ordinary_params == ["deleted"] + ["%plain text%"] * 3 + ["proj-1", 5]
