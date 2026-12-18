"""CHECK reports unreadable buckets and always closes its task."""

from types import SimpleNamespace

import pytest
from umrs.core.TaskCmdStatus import TaskCmd, TaskStatus
from umrs.server import maintenance
from umrs.shared.buckets import BucketsCfg, ServerBucketEntry


def _entry(user):
    return ServerBucketEntry(
        bucket_alias="images",
        s3_username=user,
        sql_username=user,
        data_base=None,
        db_name="db",
        table_name="objects",
        model=SimpleNamespace(model_name="model"),
        store_embeddings_flag=True,
        modality_name="image",
        task="embedding",
        s3_connection=object(),
        metadata={},
        xp_name="xp",
        num_objects=0,
        return_type="embedding",
    )


@pytest.fixture
def buckets_cfg():
    cfg = BucketsCfg()
    cfg.store("alice-bucket", _entry("alice"))
    cfg.store("bob-bucket", _entry("bob"))
    return cfg


@pytest.fixture
def run_check(monkeypatch, buckets_cfg):
    """Run CHECK without a store, database, pool, or status service."""
    listed = []
    checked = []
    stored = {}
    statuses = []
    unreadable = set()

    def _list(_connection, bucket, raise_errors=False):
        listed.append((bucket, raise_errors))
        if bucket in unreadable:
            raise RuntimeError("listing failed")
        return ["object"], 4, ["checksum"]

    monkeypatch.setattr(maintenance, "list_s3_bucket", _list)
    monkeypatch.setattr(
        maintenance,
        "check_S3_object_status_in_db",
        lambda bucket, objects, _checksums, _cfg: checked.append((bucket, objects))
        or [{"status": "match"} for _ in objects],
    )
    monkeypatch.setattr(
        maintenance,
        "filter_outcome",
        lambda _threads, outcome, _cfg, _key, username=None: stored.update(
            outcome, username=username
        ),
    )

    def _run(unreadable_bucket=None):
        if unreadable_bucket is not None:
            unreadable.add(unreadable_bucket)
        maintenance.check_objects(
            SimpleNamespace(is_worker_thread=lambda: False),
            None,
            buckets_cfg,
            TaskCmd.CHECK,
            log_output=False,
            update_status_callback=statuses.append,
        )
        return SimpleNamespace(
            listed=listed,
            checked=checked,
            stored=stored,
            statuses=statuses,
            unreadable=unreadable,
        )

    return _run


def test_an_unreadable_bucket_is_an_error_and_the_other_bucket_is_checked(run_check):
    result = run_check("alice-bucket")

    assert result.statuses == [TaskStatus.RUNNING, TaskStatus.ERROR]
    assert "alice-bucket" in result.stored["error"]
    assert result.stored["error"] in result.stored["summary"]
    assert result.listed == [("alice-bucket", True), ("bob-bucket", True)]
    assert result.checked == [("bob-bucket", ["object"])]
    assert result.stored["data"]["bob-bucket"]["matches"] == 1


def test_an_all_user_failure_does_not_name_another_users_bucket(run_check, buckets_cfg):
    result = run_check("alice-bucket")
    filtered = maintenance._filter_outcome_for_client(
        TaskCmd.CHECK, result.stored, "bob", buckets_cfg
    )

    assert result.statuses == [TaskStatus.RUNNING, TaskStatus.ERROR]
    assert list(filtered["data"]) == ["bob-bucket"]
    assert "error" not in filtered
    assert "alice-bucket" not in filtered["summary"]


def test_an_unexpected_exception_still_ends_in_error(run_check, monkeypatch):
    def _fail(*_args, **_kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(maintenance, "filter_outcome", _fail)
    result = run_check()

    assert result.statuses[-1] == TaskStatus.ERROR
    assert TaskStatus.COMPLETED not in result.statuses


def test_a_successful_check_keeps_its_output_and_ends_completed(run_check, monkeypatch):
    monkeypatch.setattr(
        maintenance,
        "list_s3_bucket",
        lambda _connection, _bucket, raise_errors=False: (  # noqa: ARG005
            ["object"],
            4,
            ["checksum"],
        ),
    )
    result = run_check()

    assert result.statuses == [TaskStatus.RUNNING, TaskStatus.COMPLETED]
    assert "error" not in result.stored
    assert result.stored["requires_update"] is False
    assert "No problem" in result.stored["summary"]
    assert result.stored["data"]["alice-bucket"]["matches"] == 1
    assert result.stored["data"]["bob-bucket"]["matches"] == 1
