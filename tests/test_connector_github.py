"""Tests for GitHub issue synchronization."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pytest
from umrs.connectors import SyncCheckpoint
from umrs.connectors.github import GitHubConnector


def _issue(number, *, pull_request=False):
    issue = {
        "number": number,
        "title": f"Issue {number}",
        "body": f"Body {number}",
        "state": "closed" if number % 2 == 0 else "open",
        "updated_at": "2024-01-02T03:05:00Z",
        "labels": [],
    }
    if pull_request:
        issue["pull_request"] = {"url": "pull-request"}
    return issue


def test_incremental_issues_include_closed_and_encode_since(monkeypatch):
    checkpoint_cursor = "2024-01-02T03:04:05+00:00"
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
            SyncCheckpoint(connector_name="github", cursor=checkpoint_cursor),
        )
    )

    assert len(requests) == 1
    assert requests[0].full_url == (
        "https://api.github.com/repos/owner/repo/issues?state=all&per_page=100"
        "&sort=updated&since=2024-01-02T03%3A04%3A05%2B00%3A00&page=1"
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
        "https://api.github.com/repos/owner/repo/issues?state=all&per_page=100&sort=updated&page=1"
    )


def test_incremental_issues_follow_all_pages(monkeypatch):
    connector = GitHubConnector()
    checkpoint = SyncCheckpoint(
        connector_name="github",
        cursor="2024-01-02T03:04:05+00:00",
    )
    pages = {
        1: [_issue(number) for number in range(1, 100)] + [_issue(100, pull_request=True)],
        2: [_issue(101), _issue(102, pull_request=True)],
    }
    requests = []

    def request(path, token, params=None):
        requests.append((path, token, params))
        return pages[int(params["page"])]

    monkeypatch.setattr(connector, "_request", request)

    documents = list(connector._fetch_issues("owner/repo", "token", checkpoint))

    assert [document.metadata["issue_number"] for document in documents] == [
        *range(1, 100),
        101,
    ]
    common_params = {
        "state": "all",
        "per_page": "100",
        "sort": "updated",
        "since": "2024-01-02T03:04:05+00:00",
    }
    assert requests == [
        ("/repos/owner/repo/issues", "token", {**common_params, "page": "1"}),
        ("/repos/owner/repo/issues", "token", {**common_params, "page": "2"}),
    ]


def test_incremental_issue_page_failure_propagates(monkeypatch):
    connector = GitHubConnector()
    failure = RuntimeError("GitHub issue page request failed")
    requests = []

    def request(path, token, params=None):
        requests.append(params)
        if params["page"] == "1":
            return [_issue(number) for number in range(1, 101)]
        raise failure

    monkeypatch.setattr(connector, "_request", request)

    with pytest.raises(RuntimeError) as caught:
        list(connector._fetch_issues("owner/repo", "token"))

    assert caught.value is failure
    assert [params["page"] for params in requests] == ["1", "2"]


def test_github_issue_sync_uses_checkpoint_cursor(monkeypatch):
    connector = GitHubConnector()
    checkpoint = SyncCheckpoint(
        connector_name="github",
        last_sync=datetime(2023, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
        cursor="2024-01-02T03:04:05Z",
    )
    issues = [
        {
            "number": 1,
            "title": "First page issue",
            "body": "first body",
            "state": "open",
            "updated_at": "2024-01-02T03:05:00Z",
            "labels": [],
        },
        {
            "number": 2,
            "title": "Second page issue",
            "body": "second body",
            "state": "closed",
            "updated_at": "2024-01-02T03:06:00Z",
            "labels": [],
        },
    ]
    requests = []

    def request(path, token, params=None):
        requests.append((path, token, params))
        return issues

    monkeypatch.setattr(connector, "_request", request)

    documents = list(connector._fetch_issues("owner/repo", "token", checkpoint))

    assert requests == [
        (
            "/repos/owner/repo/issues",
            "token",
            {
                "state": "all",
                "per_page": "100",
                "sort": "updated",
                "since": "2024-01-02T03:04:05Z",
                "page": "1",
            },
        )
    ]
    assert [connector.document_checkpoint_cursor(document) for document in documents] == [
        "2024-01-02T03:05:00+00:00",
        "2024-01-02T03:06:00+00:00",
    ]


def test_github_issue_checkpoint_without_cursor_keeps_full_sync(monkeypatch):
    connector = GitHubConnector()
    checkpoint = SyncCheckpoint(
        connector_name="github",
        last_sync=datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    )
    requests = []

    def request(path, token, params=None):
        requests.append((path, token, params))
        return []

    monkeypatch.setattr(connector, "_request", request)

    assert list(connector._fetch_issues("owner/repo", "token", checkpoint)) == []
    assert requests == [
        (
            "/repos/owner/repo/issues",
            "token",
            {"state": "all", "per_page": "100", "sort": "updated", "page": "1"},
        )
    ]


def test_github_issue_failure_is_not_a_successful_empty_sync(monkeypatch):
    connector = GitHubConnector()
    failure = RuntimeError("GitHub issue request failed")

    def request(path, token, params=None):
        raise failure

    monkeypatch.setattr(connector, "_request", request)

    with pytest.raises(RuntimeError) as caught:
        list(connector._fetch_issues("owner/repo", "token"))

    assert caught.value is failure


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


def test_file_content_request_percent_encodes_path(monkeypatch):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(b"content")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    connector = GitHubConnector()
    paths = [
        ("docs/a b/#c?d%é.py", "docs/a%20b/%23c%3Fd%25%C3%A9.py"),
        ("README.md", "README.md"),
        ("src/main.py", "src/main.py"),
    ]

    for path, _ in paths:
        assert connector._fetch_file_content("owner/repo", path, "token") == "content"

    assert [request.full_url for request in requests] == [
        f"https://api.github.com/repos/owner/repo/contents/{encoded_path}"
        for _, encoded_path in paths
    ]
