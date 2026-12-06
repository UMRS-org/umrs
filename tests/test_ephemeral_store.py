"""Behavioral pins for the JSON-only ephemeral status store."""

import math
from concurrent.futures import ThreadPoolExecutor

import pytest
from umrs.core.ephemeral_store import EphemeralStore


def test_json_values_are_isolated_and_keys_keep_their_types(tmp_path):
    store = EphemeralStore(size_limit=1024)
    original = {"nested": [1, {"ok": True}]}
    store[7] = original
    original["nested"][1]["ok"] = False
    store["seven"] = {"source": 7}

    first = store[7]
    first["nested"].append("changed")
    assert store[7] == {"nested": [1, {"ok": True}]}
    assert store["seven"] == {"source": 7}
    assert set(store.iterkeys()) == {7, "seven"}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", [{"bad": object()}, {"nan": math.nan}])
def test_non_json_values_are_refused(value):
    store = EphemeralStore(size_limit=1024)
    with pytest.raises((TypeError, ValueError)):
        store["bad"] = value
    assert "bad" not in store


def test_lru_eviction_and_oversized_replacement_preserve_valid_state():
    store = EphemeralStore(size_limit=30)
    store["first"] = {"v": "aaaaa"}
    store["second"] = {"v": "bbbbb"}
    assert store["first"] == {"v": "aaaaa"}

    store["third"] = {"v": "ccccc"}
    assert "second" not in store
    assert set(store) == {"first", "third"}

    with pytest.raises(ValueError, match="size limit"):
        store["third"] = {"v": "x" * 100}
    assert store["third"] == {"v": "ccccc"}


def test_get_pop_clear_and_close_match_the_existing_store_surface():
    store = EphemeralStore(size_limit=1024)
    assert store.get("missing", {"fallback": True}) == {"fallback": True}
    store["key"] = {"value": 1}
    assert store.pop("key") == {"value": 1}
    assert store.pop("missing", None) is None
    with pytest.raises(KeyError):
        store.pop("missing")

    store["key"] = {"value": 2}
    store.clear()
    assert "key" not in store
    store["key"] = {"value": 3}
    store.close()
    assert "key" not in store


def test_concurrent_independent_writes_do_not_lose_entries():
    store = EphemeralStore(size_limit=100_000)

    def write(worker):
        for index in range(50):
            key = f"{worker}-{index}"
            store[key] = {"worker": worker, "index": index}
            assert store[key]["index"] == index

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(8)))
    assert len(set(store)) == 400
