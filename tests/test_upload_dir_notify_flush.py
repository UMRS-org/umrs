"""``umrs data dir-upload`` notifies the server in batches and on abort (plan U1 A3).

Port of upstream 73ab20a0 (batched PROCESS_OBJECTS) and d8b0b364 (bug fix:
flush the pending batch when the data queue fails mid-upload). The bytes go
through the real file routes on loopback; the two queues are recorders. The
upload route starts no indexing itself, so these messages are what does.
"""

from __future__ import annotations

import pytest
from tests.data_commands_support import ALIAS, BUCKET, data_site
from umrs.client import upload_batching


@pytest.fixture
def site(monkeypatch, tmp_path):
    with data_site(monkeypatch, tmp_path) as running:
        yield running


@pytest.fixture
def folder(tmp_path):
    data_dir = tmp_path / "data"
    (data_dir / "nested").mkdir(parents=True)
    for i in range(3):
        (data_dir / f"f{i}.txt").write_text(f"file {i}\n")
    for i in range(2):
        (data_dir / "nested" / f"g{i}.txt").write_text(f"nested {i}\n")
    return data_dir


KEYS = ["f0.txt", "f1.txt", "f2.txt", "nested/g0.txt", "nested/g1.txt"]


def test_data_transfer_uses_https_with_valid_s3cfg(site, folder):
    """The stored bytes, the URIs and the reply; no S3 client exists."""
    done = site.umrs("data", "dir-upload", folder, ALIAS)
    stored = site.gateway.store.objects
    assert stored == {(BUCKET, key): (folder / key).read_bytes() for key in KEYS}
    assert site.control.data.sent == [f"s3://{BUCKET}/{key}" for key in KEYS]
    assert (done.code, done.reply) == (
        0,
        {
            "status": "ok",
            "s3_key_list": KEYS,
            "file_list": [str(folder / key) for key in KEYS],
            "bucket": BUCKET,
            "subdir": None,
            "modality": "text_file",
        },
    )
    assert (site.control.data.closed, site.control.closed) == (True, True)


@pytest.mark.parametrize("blocking", [[], ["--blocking"]])
def test_abort_on_full_data_queue_still_notifies_queued_objects(site, folder, blocking):
    site.control.data.room = 3
    done = site.umrs("data", "dir-upload", *blocking, folder, ALIAS)
    assert done.code == 1 and "Timeout while sending" in done.reply["message"]
    # The three URIs already in the data queue must be announced, or the
    # server never reads them and the objects stay unindexed. The abort's
    # flush never blocks, --blocking or not (review U1).
    assert site.control.notified == [(3, False)]


def test_abort_on_a_failed_upload_still_notifies_queued_objects(site, folder):
    site.gateway.store.upload_fileobj = _failing_after(site.gateway.store, 2)
    done = site.umrs("data", "dir-upload", folder, ALIAS)
    assert done.code == 1 and "Failed to upload file" in done.reply["message"]
    assert site.control.data.sent == [f"s3://{BUCKET}/{key}" for key in KEYS[:2]]
    assert site.control.notified == [(2, False)]


def _failing_after(store, good):
    from botocore.exceptions import ClientError

    real, calls = store.upload_fileobj, []

    def upload_fileobj(*args, **kwargs):
        calls.append(args)
        if len(calls) > good:
            raise ClientError({"Error": {"Code": "SlowDown"}}, "PutObject")
        real(*args, **kwargs)

    return upload_fileobj


def test_upload_dir_notifies_in_batches(site, folder, monkeypatch):
    monkeypatch.setattr(upload_batching, "NOTIFY_BATCH_SIZE", 2)
    done = site.umrs("data", "dir-upload", "--blocking", folder, ALIAS)
    assert done.code == 0
    # --blocking applies to every batch, not just the remainder (review U1).
    assert site.control.notified == [(2, True), (2, True), (1, True)]


def test_a_rejected_notification_fails_the_command(site, folder):
    site.control.accepts = False
    done = site.umrs("data", "dir-upload", folder, ALIAS)
    assert done.code == 1
    assert "rejected PROCESS_OBJECTS notification for 5 object(s)" in done.reply["message"]


def test_a_second_upload_sends_only_what_changed_and_announces_all(site, folder):
    assert site.umrs("data", "dir-upload", folder, ALIAS).code == 0
    (folder / "f1.txt").write_text("changed\n")
    site.gateway.requests.clear()
    site.control.notified.clear()
    assert site.umrs("data", "dir-upload", folder, ALIAS).code == 0
    assert site.gateway.count("POST", "/files/upload") == 1
    assert site.gateway.store.objects[(BUCKET, "f1.txt")] == b"changed\n"
    assert site.control.notified == [(5, False)]
