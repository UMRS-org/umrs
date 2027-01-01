"""GitHub connector — indexes repositories via the GitHub REST API.

Fetches repository content (README, source files, issues, PRs) and
yields documents for the UMRS RAG pipeline. Uses GitHub's REST API
with token auth.

No dependency on r4.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Iterator
from datetime import datetime
from typing import Any

from . import (
    _MAX_JSON_RESPONSE_SIZE,
    Connector,
    ConnectorConfig,
    ConnectorType,
    Document,
    SyncCheckpoint,
    _read_json_response,
    register_connector,
)

_GITHUB_API = "https://api.github.com"
_TEXT_EXTENSIONS = {
    ".md",
    ".txt",
    ".rst",
    ".py",
    ".js",
    ".ts",
    ".go",
    ".rs",
    ".java",
    ".c",
    ".cpp",
    ".h",
    ".rb",
    ".sh",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".xml",
    ".html",
    ".css",
    ".sql",
}
_MAX_FILE_SIZE = 1_000_000  # 1 MB
# A default issue sync is bounded to 100 API pages of up to 100 issues each.
_DEFAULT_MAX_ISSUE_PAGES = 100


class GitHubConnector(Connector):
    """Fetch documents from a GitHub repository."""

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.GITHUB

    @property
    def name(self) -> str:
        return "GitHub"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        if not config.settings.get("repo"):
            errors.append("repo is required (format: owner/repo)")
        if not config.credentials.get("token"):
            errors.append("credentials.token is required (GitHub PAT)")
        return errors

    def _request(
        self,
        path: str,
        token: str,
        params: dict[str, str] | None = None,
    ) -> Any:
        url = f"{_GITHUB_API}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "umrs-connector/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return _read_json_response(resp, _MAX_JSON_RESPONSE_SIZE)

    def _fetch_tree(
        self,
        repo: str,
        token: str,
        branch: str = "main",
    ) -> list[dict[str, Any]]:
        """Fetch the full file tree for a repo."""
        data = self._request(
            f"/repos/{repo}/git/trees/{branch}",
            token,
            {"recursive": "1"},
        )
        if data.get("truncated"):
            raise RuntimeError(
                f"GitHub tree for {repo}@{branch} is truncated; "
                "refusing to sync a partial repository index"
            )
        return data.get("tree", [])

    def _fetch_file_content(
        self, repo: str, path: str, token: str, branch: str | None = None
    ) -> str | None:
        """Fetch raw file content."""
        encoded_path = urllib.parse.quote(path, safe="/")
        url = f"{_GITHUB_API}/repos/{repo}/contents/{encoded_path}"
        if branch is not None:
            url += "?" + urllib.parse.urlencode({"ref": branch})
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github.v3.raw",
                "User-Agent": "umrs-connector/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read(_MAX_FILE_SIZE + 1)
            if len(content) > _MAX_FILE_SIZE:
                return None
            return content.decode("utf-8", errors="replace")

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        repo = config.settings["repo"]
        token = config.credentials["token"]
        branch = config.settings.get("branch", "main")
        include_issues = config.settings.get("include_issues", False)

        if config.settings.get("max_pages") == 0:
            return

        # Fetch file tree
        tree = self._fetch_tree(repo, token, branch)
        for item in tree:
            if item.get("type") != "blob":
                continue
            path = item.get("path", "")
            size = item.get("size", 0)

            # Filter by extension and size
            ext = "." + path.rsplit(".", 1)[-1] if "." in path else ""
            if ext.lower() not in _TEXT_EXTENSIONS:
                continue
            if size > _MAX_FILE_SIZE:
                continue

            content = self._fetch_file_content(repo, path, token, branch)
            if content is None:
                continue

            yield Document(
                source_type=ConnectorType.GITHUB,
                source_id=f"{repo}/{path}",
                title=path,
                content=content,
                content_type="text/plain",
                metadata={
                    "repo": repo,
                    "branch": branch,
                    "path": path,
                    "sha": item.get("sha", ""),
                },
                url=f"https://github.com/{repo}/blob/{branch}/{path}",
                size_bytes=size,
            )

        # Optionally fetch issues
        if include_issues:
            yield from self._fetch_issues(
                repo,
                token,
                checkpoint,
                max_pages=config.settings.get("max_pages"),
            )

    @staticmethod
    def _issue_document(repo: str, issue: dict[str, Any]) -> Document:
        body = issue.get("body") or ""
        title = issue.get("title", "")
        number = issue.get("number", 0)
        updated_at = issue.get("updated_at")
        last_modified = (
            datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
            if updated_at
            else None
        )
        return Document(
            source_type=ConnectorType.GITHUB,
            source_id=f"{repo}/issues/{number}",
            title=f"Issue #{number}: {title}",
            content=f"# {title}\n\n{body}",
            content_type="text/markdown",
            metadata={
                "repo": repo,
                "issue_number": number,
                "labels": [l.get("name", "") for l in issue.get("labels", [])],
                "state": issue.get("state", "open"),
            },
            url=issue.get("html_url", ""),
            last_modified=last_modified,
        )

    def _fetch_issues(
        self,
        repo: str,
        token: str,
        checkpoint: SyncCheckpoint | None = None,
        max_pages: int | None = None,
    ) -> Iterator[Document]:
        """Fetch open and closed issues as documents."""
        params: dict[str, str] = {
            "state": "all",
            "per_page": "100",
            "sort": "updated",
        }
        cursor = getattr(checkpoint, "cursor", None)
        if cursor:
            params["since"] = cursor
            params["direction"] = "asc"

        page = 1
        seen_issue_pages: set[str] = set()
        fetched_pages = 0
        page_limit = _DEFAULT_MAX_ISSUE_PAGES if max_pages is None else max_pages
        while fetched_pages < page_limit:
            page_params = {**params, "page": str(page)}
            issues = self._request(f"/repos/{repo}/issues", token, page_params)
            fetched_pages += 1
            issue_page = json.dumps(issues, sort_keys=True)
            if issue_page in seen_issue_pages:
                break
            seen_issue_pages.add(issue_page)

            for issue in issues:
                if issue.get("pull_request"):
                    continue  # Skip PRs in issue list
                yield self._issue_document(repo, issue)

            if len(issues) < 100:
                break
            page += 1

    def document_checkpoint_cursor(self, document: Document) -> str | None:
        """Use GitHub issue update timestamps as incremental cursors."""
        return document.last_modified.isoformat() if document.last_modified else None

    def health_check(self, config: ConnectorConfig) -> bool:
        token = config.credentials.get("token", "")
        if not token:
            return False
        try:
            self._request("/user", token)
            return True
        except Exception:
            return False


register_connector(GitHubConnector())
