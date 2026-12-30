"""Isolated recursive source listing expansion (ADR-131 D-78)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from umrs.api import sources
from umrs.sources.worker_client import WorkerRefused, WorkerUnavailable


class _Worker:
    def __init__(self, listings):
        self.listings = listings
        self.asked = []

    def tree(self, _source_id, _user, _project_id, path):
        self.asked.append(path)
        answer = self.listings[path]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _entry(path, is_dir=False, **metadata):
    return {
        "path": path,
        "is_dir": is_dir,
        "name": path.rsplit("/", 1)[-1],
        "size": 12,
        "remote_version": "etag-1",
        "content_type": "text/plain",
        **metadata,
    }


def _expand(worker, paths=("/a",)):
    record = SimpleNamespace(id="src-0123456789abcdef")
    body = SimpleNamespace(paths=list(paths))
    return sources._recursive_files(worker, record, body, "alice", "proj-a")


def test_recursive_expansion_preserves_paths_and_refuses_partial_results():
    worker = _Worker(
        {
            "/a": [
                _entry("a/b", True),
                _entry("/a/empty", True),
                _entry("a/root.txt"),
            ],
            "a/b": [_entry("/a/b/c.txt")],
            "/a/empty": [],
        }
    )

    assert _expand(worker) == [
        ("a/root.txt", "a/root.txt"),
        ("/a/b/c.txt", "a/b/c.txt"),
    ]
    assert worker.asked == ["/a", "/a/empty", "a/b"]

    cyclic = _Worker({"/a": [_entry("/a/b", True), _entry("a/b", True)]})
    with pytest.raises(ValueError, match="cyclic"):
        _expand(cyclic)

    for failure in (
        WorkerRefused("remote_refused", "nested listing failed"),
        WorkerUnavailable("nested worker unavailable"),
    ):
        failed = _Worker(
            {
                "/a": [_entry("/a/first.txt"), _entry("/a/b", True)],
                "/a/b": failure,
            }
        )
        with pytest.raises(type(failure)) as caught:
            _expand(failed)
        assert caught.value is failure
        assert failed.asked == ["/a", "/a/b"]


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {},
        {"path": "/a/file.txt"},
        {"path": "/a/file.txt", "is_dir": 0},
        _entry(""),
        _entry("/a/../escape.txt"),
        _entry("/a/\x00bad.txt"),
        _entry("/outside.txt"),
        _entry("/a/nested/file.txt"),
    ],
)
def test_recursive_expansion_refuses_malformed_entries(entry):
    with pytest.raises((TypeError, ValueError)):
        _expand(_Worker({"/a": [entry]}))


def test_recursive_expansion_bounds_file_and_directory_budgets():
    files = _Worker({"/a": [_entry(f"/a/file-{number}.txt") for number in range(1001)]})
    with pytest.raises(ValueError, match="1000 files"):
        _expand(files)

    directories = _Worker({"/a": [_entry(f"/a/dir-{number}", True) for number in range(1000)]})
    with pytest.raises(ValueError, match="1000 directories"):
        _expand(directories)
    assert directories.asked == ["/a"]
