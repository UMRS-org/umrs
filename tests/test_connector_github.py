"""Tests for GitHub issue synchronization."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pytest
from umrs.connectors import SyncCheckpoint
from umrs.connectors.github import GitHubConnector


def test_incremental_issues_include_closed_and_encode_since(monkeypatch):
    checkpoint_time = datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    issues = [
        {
            "number": 1,
            "title": "Still open",
            "body": "open body",
            "state": "open",
            "updated_at": "2024-01-02T03:05:00Z",
            "labels": [],
        },
        {
            "number": 2,
            "title": "Now closed",
            "body": "final body",
            "state": "closed",
            "updated_at": "2024-01-02T03:06:00+00:00",
            "labels": [{"name": "done"}],
        },
        {
            "number": 3,
            "title": "Pull request",
            "state": "closed",
            "updated_at": "2024-01-02T03:07:00Z",
            "pull_request": {"url": "https://api.github.com/repos/owner/repo/pulls/3"},
        },
    ]
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(json.dumps(issues).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    documents = list(
        GitHubConnector()._fetch_issues(
            "owner/repo",
            "token",
            SyncCheckpoint(connector_name="github", last_sync=checkpoint_time),
        )
    )

    assert len(requests) == 1
    assert requests[0].full_url == (
        "https://api.github.com/repos/owner/repo/issues?state=all&per_page=100"
        "&sort=updated&since=2024-01-02T03%3A04%3A05%2B00%3A00"
    )
    assert [document.metadata["state"] for document in documents] == ["open", "closed"]
    assert [document.last_modified for document in documents] == [
        datetime(2024, 1, 2, 3, 5, tzinfo=timezone.utc),
        datetime(2024, 1, 2, 3, 6, tzinfo=timezone.utc),
    ]
    assert documents[1].content == "# Now closed\n\nfinal body"


def test_issues_without_checkpoint_keep_pagination_and_omit_since(monkeypatch):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(b"[]")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    assert list(GitHubConnector()._fetch_issues("owner/repo", "token")) == []

    assert len(requests) == 1
    assert requests[0].full_url == (
        "https://api.github.com/repos/owner/repo/issues?state=all&per_page=100&sort=updated"
    )


def test_github_tree_failure_is_not_a_successful_empty_sync(monkeypatch):
    connector = GitHubConnector()
    requests = []
    failure = RuntimeError("GitHub tree request failed")

    def request(path, token, params=None):
        requests.append((path, token, params))
        raise failure

    monkeypatch.setattr(connector, "_request", request)

    with pytest.raises(RuntimeError) as caught:
        connector._fetch_tree("owner/repo", "token", "main")

    assert caught.value is failure
    assert requests == [
        ("/repos/owner/repo/git/trees/main", "token", {"recursive": "1"})
    ]
