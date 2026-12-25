"""ADR-110 I2b: registered step-image metadata (migration 0174).

The in-memory twin exercises the contract without a database. The SQL store
uses the same owner predicates and transaction lock; database integration
coverage can opt in through the repository's usual Postgres test settings.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from umrs import migrations
from umrs.step_images.store import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGES_PER_USER,
    DEFAULT_MAX_USER_BYTES,
    STEP_IMAGE_COLUMNS,
    InMemoryStepImageStore,
    StepImageCapExceeded,
    StepImageStatusError,
    StepImageStore,
    StepImageTagConflict,
)

MIGRATION = migrations.MIGRATIONS_DIR / "0174_step_images.sql"


def _register(store, owner="alice", name="demo", tag="one", archive="a" * 64, size=10):
    return store.register(
        owner=owner,
        name=name,
        tag=tag,
        image_id="sha256:" + "1" * 64,
        archive_sha256=archive,
        diff_ids=["sha256:" + "2" * 64],
        base_image_id="sha256:" + "3" * 64,
        size_bytes=size,
    )


def test_tags_never_move_and_caps_hold() -> None:
    store = InMemoryStepImageStore(
        max_image_bytes=100,
        max_images_per_user=2,
        max_user_bytes=150,
    )
    first = _register(store)
    assert (first["status"], first["owner"], first["size_bytes"]) == (
        "pending",
        "alice",
        10,
    )

    # A retry is idempotent, including when the caller supplies new metadata.
    again = store.register(
        owner="alice",
        name="demo",
        tag="one",
        image_id="sha256:" + "9" * 64,
        archive_sha256="a" * 64,
        diff_ids=[],
        base_image_id=None,
        size_bytes=999,
    )
    assert again == first
    assert store.get("alice", "demo", "one") == first

    with pytest.raises(StepImageTagConflict, match=r"alice/demo:one"):
        _register(store, archive="b" * 64)
    assert store.get("alice", "demo", "one") == first

    with pytest.raises(StepImageCapExceeded, match="image"):
        _register(store, name="too-large", size=101)

    _register(store, name="two", size=10)
    with pytest.raises(StepImageCapExceeded, match="count"):
        _register(store, name="three", size=10)

    small = InMemoryStepImageStore(max_images_per_user=5, max_user_bytes=15)
    _register(small, name="one", size=10)
    with pytest.raises(StepImageCapExceeded, match="bytes"):
        _register(small, name="two", size=6)

    # The default arguments are the ADR-110 values, in bytes where applicable.
    assert (
        DEFAULT_MAX_IMAGE_BYTES,
        DEFAULT_MAX_IMAGES_PER_USER,
        DEFAULT_MAX_USER_BYTES,
    ) == (20 * 1024**3, 5, 60 * 1024**3)


def test_concurrent_registrations_cannot_both_pass_the_owner_cap() -> None:
    rows = {}
    stores = [
        InMemoryStepImageStore(rows, max_images_per_user=1, max_user_bytes=100) for _ in range(2)
    ]

    def register(item):
        index, name = item
        try:
            return _register(stores[index], name=name, size=10)
        except StepImageCapExceeded:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(register, ((0, "one"), (1, "two"))))
    assert sum(row is not None for row in results) == 1
    assert len(stores[0].list("alice")) == 1


def test_status_changes_keep_reasons_and_are_one_way() -> None:
    store = InMemoryStepImageStore()
    _register(store)
    verified = store.set_status("alice", "demo", "one", "verified", ["archive checked"])
    assert verified["status"] == "verified"
    assert verified["reasons"] == ["archive checked"]
    with pytest.raises(StepImageStatusError):
        store.set_status("alice", "demo", "one", "rejected", ["too late"])
    assert store.get("alice", "demo", "one")["reasons"] == ["archive checked"]

    _register(store, name="rejected")
    rejected = store.set_status("alice", "rejected", "one", "rejected", ["bad layer"])
    assert rejected["status"] == "rejected"
    assert rejected["reasons"] == ["bad layer"]
    with pytest.raises(ValueError, match="status"):
        store.set_status("alice", "rejected", "one", "pending", [])


def test_every_read_and_change_is_owner_scoped() -> None:
    store = InMemoryStepImageStore()
    original = _register(store)
    assert (
        store.get("bob", "demo", "one"),
        store.list("bob"),
        store.set_status("bob", "demo", "one", "verified", ["no"]),
        store.set_pinned("bob", "demo", "one", True),
        store.mark_used("bob", "demo", "one"),
        store.get("alice", "demo", "one"),
    ) == (None, [], None, None, None, original)
    assert store.set_status("bob", "demo", "one", "pending", []) is None

    _register(store, owner="bob", archive="c" * 64)
    assert (
        [row["owner"] for row in store.list("alice")],
        [row["owner"] for row in store.list("bob")],
    ) == (["alice"], ["bob"])


def test_delete_is_owner_scoped_and_removes_only_the_registry_row() -> None:
    store = InMemoryStepImageStore()
    _register(store)
    _register(store, owner="bob", archive="c" * 64)

    assert store.delete("bob", "demo", "missing") is False
    assert store.delete("bob", "demo", "one") is True
    assert store.get("alice", "demo", "one") is not None
    assert store.get("bob", "demo", "one") is None
    assert store.delete("bob", "demo", "one") is False


def test_migration_has_the_registered_image_contract() -> None:
    versions = [version for version, _ in migrations.get_migration_files()]
    text = MIGRATION.read_text()
    assert (
        versions.count("0174"),
        dict(migrations.get_migration_files())["0174"],
        "Down (manual):" in text,
        "DROP TABLE IF EXISTS step_images" in text,
        "PRIMARY KEY (owner, name, tag)" in text,
        "pending" in text,
        "verified" in text,
        "rejected" in text,
        "allowed_step_images" not in text,
    ) == (1, MIGRATION, True, True, True, True, True, True, True)
    assert all(column in text for column in STEP_IMAGE_COLUMNS)
    upgrade = migrations.MIGRATIONS_DIR / "0180_step_image_object_version.sql"
    upgrade_text = upgrade.read_text()
    assert "ADD COLUMN IF NOT EXISTS object_version" in upgrade_text
    assert "SET object_version = archive_sha256" in upgrade_text


def test_postgres_registration_locks_before_checking_caps_and_rolls_back() -> None:
    class _Cursor:
        description = None

        def __init__(self, connection):
            self.connection = connection
            self.answer = None

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def execute(self, sql, params):
            self.connection.seen.append((sql, params))
            if "pg_advisory_xact_lock" in sql:
                self.answer = None
            elif "COUNT(*)" in sql:
                self.answer = (0, 0)
            elif "INSERT INTO step_images" in sql:
                self.answer = tuple(params[:8]) + (
                    "pending",
                    [],
                    params[8],
                    None,
                    "created",
                    "updated",
                    params[9],
                )
            else:
                self.answer = None

        def fetchone(self):
            return self.answer

    class _Connection:
        def __init__(self):
            self.seen = []
            self.commits = 0
            self.rollbacks = 0

        def cursor(self):
            return _Cursor(self)

        def commit(self):
            self.commits += 1

        def rollback(self):
            self.rollbacks += 1

    class _Pool:
        def __init__(self):
            self.connection = _Connection()
            self.returned = 0

        def getconn(self):
            return self.connection

        def putconn(self, connection):
            assert connection is self.connection
            self.returned += 1

    pool = _Pool()
    store = StepImageStore(pool)
    row = _register(store)
    statements = [sql for sql, _ in pool.connection.seen]
    assert row["status"] == "pending"
    assert [
        next(i for i, sql in enumerate(statements) if marker in sql)
        for marker in (
            "pg_advisory_xact_lock",
            "COUNT(*)",
            "INSERT INTO step_images",
        )
    ] == [0, 2, 3]
    assert (pool.connection.commits, pool.connection.rollbacks, pool.returned) == (1, 0, 1)

    pool.connection.seen.clear()
    with pytest.raises(StepImageCapExceeded, match="per-image cap"):
        _register(store, size=DEFAULT_MAX_IMAGE_BYTES + 1)
    assert (pool.connection.commits, pool.connection.rollbacks, pool.returned) == (1, 1, 2)


def test_postgres_delete_uses_owner_predicate_and_commits() -> None:
    class _Cursor:
        description = None

        def __init__(self, connection):
            self.connection = connection
            self.answer = []

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def execute(self, sql, params):
            self.connection.seen.append((sql, params))
            self.description = True
            self.answer = [("alice",)] if self.connection.deletes == 0 else []
            self.connection.deletes += 1

        def fetchall(self):
            return self.answer

    class _Connection:
        def __init__(self):
            self.seen = []
            self.deletes = 0
            self.commits = 0
            self.rollbacks = 0

        def cursor(self):
            return _Cursor(self)

        def commit(self):
            self.commits += 1

        def rollback(self):
            self.rollbacks += 1

    class _Pool:
        def __init__(self):
            self.connection = _Connection()
            self.returned = 0

        def getconn(self):
            return self.connection

        def putconn(self, connection):
            assert connection is self.connection
            self.returned += 1

    pool = _Pool()
    store = StepImageStore(pool)
    assert store.delete("alice", "demo", "one") is True
    assert store.delete("alice", "demo", "one") is False
    assert [params for _, params in pool.connection.seen] == [
        ("alice", "demo", "one"),
        ("alice", "demo", "one"),
    ]
    assert all("DELETE FROM step_images" in sql for sql, _ in pool.connection.seen)
    assert (pool.connection.commits, pool.connection.rollbacks, pool.returned) == (2, 0, 2)
