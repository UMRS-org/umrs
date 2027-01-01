"""Catalog reconciliation uses the requested project's object-store binding."""

from types import SimpleNamespace

from umrs.data_catalog import reconcile
from umrs.data_catalog.pg_store import reconcile_project


class _FakePool:
    def __init__(self) -> None:
        self.closed = False

    def closeall(self) -> None:
        self.closed = True


def test_reconcile_uses_project_bound_store(monkeypatch) -> None:
    pool = _FakePool()
    bound_client = object()
    bound_config = SimpleNamespace(
        bucket="project-bound-bucket", get_client=lambda: bound_client
    )
    calls = {}

    monkeypatch.setattr(
        reconcile.pool,
        "SimpleConnectionPool",
        lambda *_args, **_kwargs: pool,
    )

    def resolve_project(project_id, *, pool=None):
        calls["resolved_project"] = project_id
        calls["resolved_pool"] = pool
        return bound_config

    # ``raising=False`` also lets this regression test run against the old
    # reconciler, which has no resolver attribute and must fail at the default
    # client builder below.
    monkeypatch.setattr(
        reconcile, "project_s3_config", resolve_project, raising=False
    )

    def unexpected_default_client():
        raise AssertionError("the environment-default client must not be built")

    monkeypatch.setattr(reconcile, "_build_s3_client", unexpected_default_client)

    def capture_reconcile(store, s3_client, bucket, project_id, *, dry_run):
        calls["reconcile"] = {
            "store": store,
            "client": s3_client,
            "bucket": bucket,
            "project_id": project_id,
            "dry_run": dry_run,
        }
        return SimpleNamespace(checked=0, deleted=0, missing_keys=[])

    monkeypatch.setattr(reconcile, "reconcile_project", capture_reconcile)

    assert (
        reconcile.main(
            [
                "--db-url",
                "unused",
                "--bucket",
                "independently-supplied-bucket",
                "--project-id",
                "project-1",
                "--dry-run",
            ]
        )
        == 0
    )

    assert (calls["resolved_project"], calls["resolved_pool"]) == ("project-1", pool)
    assert calls["reconcile"]["client"] is bound_client
    assert calls["reconcile"]["bucket"] == "project-bound-bucket"
    assert calls["reconcile"]["project_id"] == "project-1"
    assert calls["reconcile"]["dry_run"] is True
    assert calls["reconcile"]["store"].db_pool is pool
    assert pool.closed is True


def test_reconcile_unbound_project_keeps_default_client_and_bucket(monkeypatch) -> None:
    pool = _FakePool()
    default_client = object()
    calls = {}

    monkeypatch.setattr(
        reconcile.pool,
        "SimpleConnectionPool",
        lambda *_args, **_kwargs: pool,
    )
    monkeypatch.setattr(
        reconcile, "project_s3_config", lambda _project_id, **_kwargs: None, raising=False
    )
    monkeypatch.setattr(
        reconcile, "_build_s3_client", lambda: calls.setdefault("default", default_client)
    )

    def capture_reconcile(store, s3_client, bucket, project_id, *, dry_run):
        calls["reconcile"] = (s3_client, bucket, project_id, dry_run)
        return SimpleNamespace(checked=0, deleted=0, missing_keys=[])

    monkeypatch.setattr(reconcile, "reconcile_project", capture_reconcile)

    assert (
        reconcile.main(
            [
                "--db-url",
                "unused",
                "--bucket",
                "explicit-default-bucket",
                "--project-id",
                "project-1",
            ]
        )
        == 0
    )

    assert calls["default"] is default_client
    assert calls["reconcile"] == (
        default_client,
        "explicit-default-bucket",
        "project-1",
        False,
    )


class _DryRunStore:
    def __init__(self) -> None:
        self.deleted = []

    def list_s3_keys_for_project(self, _project_id):
        return ["project-1/missing-object"]

    def delete(self, project_id, key):
        self.deleted.append((project_id, key))
        return True


class _MissingObjectClient:
    def head_object(self, *, Bucket, Key):  # noqa: ARG002 - S3 API signature
        raise FileNotFoundError(Key)


def test_reconcile_dry_run_does_not_delete_missing_rows() -> None:
    store = _DryRunStore()

    result = reconcile_project(
        store,
        _MissingObjectClient(),
        "bucket",
        "project-1",
        dry_run=True,
    )

    assert result.checked == 1
    assert result.deleted == 0
    assert result.missing_keys == ["project-1/missing-object"]
    assert store.deleted == []
