"""Tests for GitHub issue synchronization."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from copy import deepcopy
from datetime import datetime, timedelta, timezone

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


def _distinct_issue_pages(page_count):
    return {
        page: [_issue((page - 1) * 100 + number) for number in range(1, 101)]
        for page in range(1, page_count + 1)
    }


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
        "&sort=updated&since=2024-01-02T03%3A04%3A05%2B00%3A00"
        "&direction=asc&page=1"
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
        "direction": "asc",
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


def test_github_default_issue_pagination_is_bounded(monkeypatch):
    connector = GitHubConnector()
    monkeypatch.setattr(connector, "_fetch_tree", lambda *_args: [])
    default_max_pages = 100
    pages = _distinct_issue_pages(default_max_pages + 1)
    final_updated_at = "2024-02-03T04:05:06Z"
    pages[default_max_pages][-1]["updated_at"] = final_updated_at
    requested_pages = []

    def request(_path, _token, params):
        page = int(params["page"])
        requested_pages.append(page)
        return pages[page]

    monkeypatch.setattr(connector, "_request", request)
    config = _tree_config()
    config.settings["include_issues"] = True

    documents = list(connector.fetch(config))

    assert requested_pages == list(range(1, default_max_pages + 1))
    assert len(documents) == default_max_pages * 100
    _assert_default_issue_page(connector, documents, default_max_pages)

    requested_pages.clear()
    config.settings["max_pages"] = default_max_pages + 1
    documents = list(connector.fetch(config))

    assert requested_pages == list(range(1, default_max_pages + 2))
    assert len(documents) == (default_max_pages + 1) * 100
    assert documents[-1].metadata["issue_number"] == 10100

    requested_pages.clear()
    config.settings["max_pages"] = 0

    assert list(connector.fetch(config)) == []
    assert requested_pages == []


@pytest.mark.parametrize("include_issues", [False, True])
def test_zero_max_pages_skips_github_tree_and_issues(monkeypatch, include_issues):
    connector = GitHubConnector()
    config = _tree_config()
    config.settings.update(include_issues=include_issues, max_pages=0)
    checkpoint = SyncCheckpoint(
        connector_name="github",
        last_sync=datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        cursor="2024-01-02T03:04:05+00:00",
        docs_synced=7,
        metadata={"branch": "main"},
    )
    original_checkpoint = deepcopy(checkpoint)

    def request(*_args, **_kwargs):
        raise AssertionError("zero max_pages made a GitHub request")

    monkeypatch.setattr(connector, "_request", request)

    assert list(connector.fetch(config, checkpoint)) == []
    assert checkpoint == original_checkpoint


def _assert_default_issue_page(connector, documents, default_max_pages):
    first_number = (default_max_pages - 1) * 100 + 1
    assert [document.metadata["issue_number"] for document in documents[-100:]] == list(
        range(first_number, first_number + 100)
    )
    assert connector.document_checkpoint_cursor(documents[-1]) == (
        "2024-02-03T04:05:06+00:00"
    )


def _issue_numbers(documents):
    return {int(document.source_id.rsplit("/", 1)[1]) for document in documents}


def _assert_first_capped_run(report, requests, cursor, base):
    assert report.status == "ok"
    assert len(requests) == 1  # A full page does not bypass max_pages=1.
    assert cursor == (base + timedelta(minutes=99)).isoformat()
    assert cursor != (base + timedelta(minutes=349)).isoformat()


def _assert_second_capped_run(
    report, requests, second_numbers, first_cursor, second_cursor, base
):
    assert report.status == "ok"
    assert len(requests) == 2  # The second capped run also makes one request.
    assert requests[1] == (first_cursor, 1, "asc")
    assert report.docs_seen == 100
    assert report.docs_skipped_dup == 1  # Issue 99 is the inclusive duplicate.
    assert 100 in second_numbers  # Descending order skips this older issue.
    assert second_cursor == (base + timedelta(minutes=198)).isoformat()
    assert 349 not in second_numbers


def test_capped_issue_sync_resumes_from_oldest_unsynced_issue(monkeypatch):
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    issues = []
    for number in range(350):
        issue = _issue(number)
        issue["updated_at"] = (
            base + timedelta(minutes=number)
        ).isoformat().replace("+00:00", "Z")
        issues.append(issue)

    requests = []
    repeat_next_page = False

    def request(_path, _token, params=None):
        assert params["state"] == "all"
        assert params["sort"] == "updated"
        since = datetime.fromisoformat(params["since"].replace("Z", "+00:00"))
        eligible = [
            issue
            for issue in issues
            if datetime.fromisoformat(issue["updated_at"].replace("Z", "+00:00")) >= since
        ]
        eligible.sort(
            key=lambda issue: issue["updated_at"],
            reverse=params.get("direction", "desc") == "desc",
        )
        page = int(params["page"])
        requests.append((since.isoformat(), page, params.get("direction")))
        if repeat_next_page and page == 2:
            return eligible[:100]
        start = (page - 1) * 100
        return eligible[start : start + 100]

    connector = GitHubConnector()
    monkeypatch.setattr(connector, "_request", request)
    config = _tree_config()
    config.settings.update(include_issues=True, include_tree=False, max_pages=1)
    monkeypatch.setattr(connector, "_fetch_tree", lambda *_args: [])
    store = InMemorySyncStateStore()
    store.put(
        SyncStateRecord(
            name=config.name,
            connector_type=ConnectorType.GITHUB,
            cursor=base.isoformat(),
        )
    )
    runner = ConnectorSyncRunner(store)

    first_documents = []
    first_report = runner.run(connector, config, ingest=first_documents.append)
    first_cursor = store.get(config.name).cursor

    _assert_first_capped_run(first_report, requests, first_cursor, base)

    second_documents = []
    second_report = runner.run(connector, config, ingest=second_documents.append)
    second_cursor = store.get(config.name).cursor
    _assert_second_capped_run(
        second_report,
        requests,
        _issue_numbers(second_documents),
        first_cursor,
        second_cursor,
        base,
    )

    config.settings["max_pages"] = 3
    repeat_next_page = True
    third_report = runner.run(connector, config, ingest=lambda _document: None)

    assert third_report.status == "ok"
    assert [page for _since, page, _direction in requests[2:]] == [1, 2]
    assert len(requests) == 4  # A repeated next page stops before max_pages=3.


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
                "direction": "asc",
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


def test_truncated_recursive_tree_is_not_silently_accepted(monkeypatch):
    connector = GitHubConnector()
    tree = [{"type": "blob", "path": "README.md", "size": 7, "sha": "abc123"}]
    response = {"tree": tree, "truncated": True}
    monkeypatch.setattr(connector, "_request", lambda *_args, **_kwargs: response)
    file_fetches = []

    def fetch_file_content(_repo, path, _token, _branch):
        file_fetches.append(path)
        return "content"

    monkeypatch.setattr(connector, "_fetch_file_content", fetch_file_content)
    message = "GitHub tree for owner/repo@main is truncated; refusing to sync a partial repository index"

    with pytest.raises(RuntimeError, match=message):
        connector._fetch_tree("owner/repo", "token", "main")

    ingested = []
    report = ConnectorSyncRunner(InMemorySyncStateStore()).run(
        connector, _tree_config(), ingest=ingested.append
    )

    assert report.status == "error"
    assert report.error == f"RuntimeError: {message}"
    assert report.docs_seen == 0
    assert report.docs_synced == 0
    assert ingested == []
    assert file_fetches == []

    response["truncated"] = False
    assert connector._fetch_tree("owner/repo", "token", "main") == tree
    del response["truncated"]
    assert connector._fetch_tree("owner/repo", "token", "main") == tree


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


def test_github_enforces_response_byte_cap(monkeypatch):
    monkeypatch.setattr("umrs.connectors.github._MAX_FILE_SIZE", 4)
    connector = GitHubConnector()
    monkeypatch.setattr(
        connector,
        "_request",
        lambda _path, _token, _params=None: {
            "tree": [
                {"type": "blob", "path": "oversized.txt", "size": 1},
                {"type": "blob", "path": "exact.txt", "size": 4},
                {"type": "blob", "path": "later.txt", "size": 2},
            ]
        },
    )
    reads = []

    class _UndecodableBytes(bytes):
        def decode(self, *_args, **_kwargs):
            raise AssertionError("oversized response was decoded")

    class _OversizedResponse(io.BytesIO):
        def read(self, *args):
            reads.append(args)
            return _UndecodableBytes(super().read(*args))

    bodies = {"exact.txt": b"1234", "later.txt": b"ok"}

    def urlopen(request, timeout):
        path = urllib.parse.unquote(urllib.parse.urlsplit(request.full_url).path)
        filename = path.rsplit("/", 1)[-1]
        if filename == "oversized.txt":
            return _OversizedResponse(b"12345")
        return io.BytesIO(bodies[filename])

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    documents = list(connector.fetch(_tree_config()))

    assert [document.source_id for document in documents] == [
        "owner/repo/exact.txt",
        "owner/repo/later.txt",
    ]
    assert [document.content for document in documents] == ["1234", "ok"]
    assert reads == [(5,)]
