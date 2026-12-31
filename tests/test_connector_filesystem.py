"""Regression tests for filesystem connector checkpoint boundaries."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, SyncCheckpoint
from umrs.connectors.filesystem import _DEFAULT_MAX_FILES, FilesystemConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore, SyncStateRecord


def _config(root) -> ConnectorConfig:
    return ConnectorConfig(
        connector_type=ConnectorType.FILESYSTEM,
        name="filesystem-test",
        settings={"root_path": str(root)},
    )


def _set_mtime(path, timestamp: float) -> None:
    os.utime(path, (timestamp, timestamp))


def _write_files(root, filenames, timestamp: float) -> None:
    for filename in filenames:
        path = root / filename
        path.write_text(filename, encoding="utf-8")
        _set_mtime(path, timestamp)


def _run_syncs(runner, config, ingested, count: int):
    return [
        runner.run(FilesystemConnector(), config, ingest=ingested.append)
        for _ in range(count)
    ]


def _assert_capped_sync_result(reports, ingested) -> None:
    assert [report.status for report in reports] == ["ok"] * 3
    assert [document.source_id for document in ingested] == [
        "a-first.txt",
        "m-middle.txt",
        "z-last.txt",
    ]
    assert len({document.source_id for document in ingested}) == 3


def _assert_completed_state(state) -> None:
    assert state.cursor == "filesystem:z-last.txt"
    assert state.checkpoint_json["filesystem"]["complete"] is True
    assert state.checkpoint_json["filesystem"]["position"] == "z-last.txt"


def _content_hash(source_id: str, content: str) -> str:
    encoded_source_id = source_id.encode()
    return hashlib.sha256(
        len(encoded_source_id).to_bytes(8, "big")
        + encoded_source_id
        + content.encode()
    ).hexdigest()


def test_first_sync_without_checkpoint_yields_supported_files(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("first sync", encoding="utf-8")
    (tmp_path / "ignored.log").write_text("ignored", encoding="utf-8")

    documents = list(FilesystemConnector().fetch(_config(tmp_path)))

    assert [document.source_id for document in documents] == ["notes.txt"]
    assert documents[0].content == "first sync"
    assert documents[0].last_modified == datetime.fromtimestamp(
        path.stat().st_mtime, tz=timezone.utc
    )


@pytest.mark.parametrize(
    ("configured_extension", "filename"),
    [(".TXT", "notes.TXT"), (".TXT", "notes.txt"), (".txt", "notes.TXT")],
)
def test_configured_extensions_are_case_insensitive(
    tmp_path, configured_extension, filename
):
    path = tmp_path / filename
    path.write_text("configured extension", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("ignored", encoding="utf-8")
    config = _config(tmp_path)
    config.settings["extensions"] = [configured_extension]

    documents = list(FilesystemConnector().fetch(config))

    assert [(document.source_id, document.content) for document in documents] == [
        (filename, "configured extension")
    ]


def test_filesystem_normalizes_configured_extensions(tmp_path):
    for filename in ("lower.txt", "UPPER.TXT", "lower.md", "UPPER.MD"):
        (tmp_path / filename).write_text(filename, encoding="utf-8")
    (tmp_path / "default.rst").write_text("excluded default", encoding="utf-8")
    (tmp_path / "unrelated.log").write_text("excluded suffix", encoding="utf-8")
    config = _config(tmp_path)
    config.settings["extensions"] = ["TXT", ".Md"]

    documents = list(FilesystemConnector().fetch(config))

    assert {document.source_id: document.content for document in documents} == {
        "lower.txt": "lower.txt",
        "UPPER.TXT": "UPPER.TXT",
        "lower.md": "lower.md",
        "UPPER.MD": "UPPER.MD",
    }


def test_filesystem_honors_max_files(tmp_path, monkeypatch):
    filenames = {"first.txt", "second.txt", "third.txt"}
    for filename in filenames:
        (tmp_path / filename).write_text(filename, encoding="utf-8")
    config = _config(tmp_path)
    config.settings["max_files"] = 2
    read_filenames = []
    original_open = Path.open

    def tracked_open(path, *args, **kwargs):
        if args and args[0] == "rb":
            read_filenames.append(path.name)
            if len(read_filenames) > 2:
                raise AssertionError("max_files did not prevent the third file read")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)

    documents = list(FilesystemConnector().fetch(config))

    assert len(documents) == 2
    assert len(read_filenames) == 2
    assert {document.source_id for document in documents} == set(read_filenames)
    assert set(read_filenames) < filenames


def test_filesystem_capped_sync_resumes_unprocessed_files(tmp_path, monkeypatch):
    filenames = ["z-last.txt", "a-first.txt", "m-middle.txt"]
    timestamp = 1_700_000_000
    _write_files(tmp_path, filenames, timestamp)

    def nonlexicographic_walk(root):
        return [(str(root), [], filenames)]

    monkeypatch.setattr(os, "walk", nonlexicographic_walk)
    config = _config(tmp_path)
    config.settings["max_files"] = 1
    store = InMemorySyncStateStore()
    runner = ConnectorSyncRunner(store)
    ingested = []

    reports = _run_syncs(runner, config, ingested, 3)

    _assert_capped_sync_result(reports, ingested)
    state = store.get(config.name)
    _assert_completed_state(state)

    # A completed traversal must not hide a later modification.
    modified = tmp_path / "a-first.txt"
    modified.write_text("modified", encoding="utf-8")
    _set_mtime(modified, datetime.now(timezone.utc).timestamp() + 1)
    report = runner.run(FilesystemConnector(), config, ingest=ingested.append)

    assert report.status == "ok"
    assert report.docs_synced == 1
    assert [document.content for document in ingested].count("modified") == 1
    assert len(ingested) == 4


def test_filesystem_default_max_files_bounds_results(tmp_path):
    file_count = _DEFAULT_MAX_FILES + 1
    for index in range(file_count):
        (tmp_path / f"document-{index}.txt").write_text(f"document {index}", encoding="utf-8")
    config = _config(tmp_path)

    documents = list(FilesystemConnector().fetch(config))

    assert len(documents) == _DEFAULT_MAX_FILES

    config.settings["max_files"] = file_count
    assert len(list(FilesystemConnector().fetch(config))) == file_count

    config.settings["max_files"] = 0
    assert list(FilesystemConnector().fetch(config)) == []

    config.settings["max_files"] = None
    assert len(list(FilesystemConnector().fetch(config))) == file_count


def test_filesystem_enforces_cap_when_size_changes_after_stat(tmp_path, monkeypatch):
    oversized = tmp_path / "oversized.txt"
    oversized.write_bytes(b"12345")
    exact = tmp_path / "exact.txt"
    exact.write_bytes(b"1234")
    later = tmp_path / "later.txt"
    later.write_bytes(b"ok")
    config = _config(tmp_path)
    config.settings["max_file_size"] = 4
    original_stat = Path.stat

    def stale_stat(path, *args, **kwargs):
        stat = original_stat(path, *args, **kwargs)
        if path != oversized:
            return stat
        values = list(stat)
        values[6] = 1
        return os.stat_result(values)

    monkeypatch.setattr(Path, "stat", stale_stat)

    documents = list(FilesystemConnector().fetch(config))

    assert {document.source_id: document.content for document in documents} == {
        "exact.txt": "1234",
        "later.txt": "ok",
    }
    assert all(len(document.content.encode()) <= 4 for document in documents)


def test_filesystem_skips_symlink_outside_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    regular = root / "regular.txt"
    regular.write_text("regular", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (root / "internal-link.txt").symlink_to(regular)
    (root / "outside-link.txt").symlink_to(outside)

    documents = list(FilesystemConnector().fetch(_config(root)))

    assert {document.source_id: document.content for document in documents} == {
        "regular.txt": "regular",
        "internal-link.txt": "regular",
    }


@pytest.mark.parametrize("aware", [True, False], ids=["aware", "naive"])
def test_checkpoint_boundary_file_is_not_lost(tmp_path, aware):
    timestamp = 1_700_000_000
    checkpoint_time = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    if not aware:
        checkpoint_time = checkpoint_time.replace(tzinfo=None)

    older = tmp_path / "a-older.txt"
    boundary = tmp_path / "b-boundary.txt"
    newer = tmp_path / "c-newer.txt"
    for path in (older, boundary, newer):
        path.write_text(path.name, encoding="utf-8")
    _set_mtime(older, timestamp - 1)
    _set_mtime(boundary, timestamp)
    _set_mtime(newer, timestamp + 1)

    checkpoint = SyncCheckpoint(
        connector_name="filesystem-test", last_sync=checkpoint_time
    )
    documents = list(
        FilesystemConnector().fetch(_config(tmp_path), checkpoint=checkpoint)
    )

    assert {document.source_id for document in documents} == {
        "b-boundary.txt",
        "c-newer.txt",
    }


def test_boundary_content_is_deduplicated_by_the_existing_runner(tmp_path):
    timestamp = 1_700_000_000
    checkpoint_time = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    changed = tmp_path / "changed.txt"
    unchanged = tmp_path / "unchanged.txt"
    changed.write_text("new content", encoding="utf-8")
    unchanged.write_text("same content", encoding="utf-8")
    _set_mtime(changed, timestamp)
    _set_mtime(unchanged, timestamp)

    config = _config(tmp_path)
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=config.connector_type.value,
            last_sync_at=checkpoint_time.isoformat(),
        )
    )
    store.mark_seen(config.name, _content_hash("changed.txt", "old content"))
    store.mark_seen(config.name, _content_hash("unchanged.txt", "same content"))
    ingested = []

    report = ConnectorSyncRunner(store).run(
        FilesystemConnector(), config, ingest=ingested.append
    )

    assert report.status == "ok"
    assert report.docs_seen == 2
    assert report.docs_synced == 1
    assert report.docs_skipped_dup == 1
    assert [document.source_id for document in ingested] == ["changed.txt"]
    assert ingested[0].content == "new content"
