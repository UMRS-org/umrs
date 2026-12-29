"""Tests for GitHub issue synchronization."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from datetime import datetime, timezone

import pytest
from umrs.connectors import ConnectorConfig, ConnectorType, SyncCheckpoint
from umrs.connectors.github import GitHubConnector
from umrs.connectors.sync_runner import ConnectorSyncRunner
from umrs.connectors.sync_state import InMemorySyncStateStore, SyncStateRecord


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


def _tree_config():
    return ConnectorConfig(
        name="github-test",
        connector_type=ConnectorType.GITHUB,
        settings={"repo": "owner/repo", "include_issues": False},
        credentials={"token": "token"},
    )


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


def test_repeated_issue_page_stops_pagination(monkeypatch):
    first_page = [_issue(number) for number in range(1, 101)]
    changed_page = [dict(issue) for issue in first_page]
    changed_page[0]["title"] = "Changed issue 1"
    requested_pages = []

    def request(_path, _token, params):
        page = int(params["page"])
        requested_pages.append(page)
        if page == 1:
            return first_page
        if page == 2:
            return changed_page
        if page == 3:
            return first_page
        raise AssertionError("pagination continued after a repeated issue page")

    connector = GitHubConnector()
    monkeypatch.setattr(connector, "_request", request)

    documents = list(connector._fetch_issues("owner/repo", "token"))

    assert requested_pages == [1, 2, 3]
    assert [document.metadata["issue_number"] for document in documents] == [
        *range(1, 101),
        *range(1, 101),
    ]
    assert documents[0].title == "Issue #1: Issue 1"
    assert documents[100].title == "Issue #1: Changed issue 1"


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


def test_github_issue_pages_respect_max_pages(monkeypatch):
    connector = GitHubConnector()
    monkeypatch.setattr(connector, "_fetch_tree", lambda *_args: [])
    pages = {
        1: [_issue(number) for number in range(1, 101)],
        2: [_issue(number) for number in range(101, 201)],
    }
    requested_pages = []

    def request(_path, _token, params):
        page = int(params["page"])
        requested_pages.append(page)
        return pages[page]

    monkeypatch.setattr(connector, "_request", request)
    config = _tree_config()
    config.settings.update(include_issues=True, max_pages=1)

    documents = list(connector.fetch(config))

    assert requested_pages == [1]
    assert [document.metadata["issue_number"] for document in documents] == list(
        range(1, 101)
    )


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


def test_file_content_request_uses_configured_branch(monkeypatch):
    connector = GitHubConnector()
    monkeypatch.setattr(
        connector,
        "_request",
        lambda _path, _token, _params=None: {
            "tree": [{"type": "blob", "path": "README.md", "size": 7, "sha": "abc123"}]
        },
    )
    contents_requests = []

    def urlopen(request, timeout):
        assert timeout == 30
        contents_requests.append(request)
        return io.BytesIO(b"content")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    config = _tree_config()
    config.settings["branch"] = "feature/docs"

    documents = list(connector.fetch(config))

    assert len(contents_requests) == 1
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(contents_requests[0].full_url).query)
    assert query == {"ref": ["feature/docs"]}
    assert len(documents) == 1
    document = documents[0]
    assert document.source_id == "owner/repo/README.md"
    assert document.title == "README.md"
    assert document.content == "content"
    assert document.metadata == {
        "repo": "owner/repo",
        "path": "README.md",
        "branch": "feature/docs",
        "sha": "abc123",
    }


def test_github_file_content_failure_aborts_sync(monkeypatch):
    previous = "2024-01-02T03:04:05+00:00"
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name="github-test",
            connector_type="github",
            cursor="tree:old",
            last_sync_at=previous,
        )
    )
    connector = GitHubConnector()
    monkeypatch.setattr(
        connector,
        "_request",
        lambda _path, _token, _params=None: {
            "tree": [{"type": "blob", "path": "README.md", "size": 7}]
        },
    )
    failure = urllib.error.HTTPError(
        "https://api.github.com/repos/owner/repo/contents/README.md",
        500,
        "content unavailable",
        hdrs=None,
        fp=None,
    )

    def urlopen(request, timeout):
        raise failure

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    ingested = []

    report = ConnectorSyncRunner(store).run(connector, _tree_config(), ingest=ingested.append)

    assert report.status == "error"
    assert report.error == f"{type(failure).__name__}: {failure}"
    assert report.docs_seen == 0
    assert report.docs_synced == 0
    assert ingested == []
    state = store.get("github-test")
    assert state.cursor == "tree:old"
    assert state.last_sync_at == previous
    assert state.last_status == "error"


def test_github_tree_file_content_preserves_document(monkeypatch):
    connector = GitHubConnector()
    monkeypatch.setattr(
        connector,
        "_request",
        lambda _path, _token, _params=None: {
            "tree": [{"type": "blob", "path": "README.md", "size": 7, "sha": "abc123"}]
        },
    )

    def urlopen(_request, timeout):
        assert timeout == 30
        return io.BytesIO(b"content")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    documents = list(connector.fetch(_tree_config()))

    assert len(documents) == 1
    document = documents[0]
    assert document.source_type == ConnectorType.GITHUB
    assert document.source_id == "owner/repo/README.md"
    assert document.title == "README.md"
    assert document.content == "content"
    assert document.content_type == "text/plain"
    assert document.size_bytes == 7
    assert document.metadata == {
        "repo": "owner/repo",
        "path": "README.md",
        "branch": "main",
        "sha": "abc123",
    }
