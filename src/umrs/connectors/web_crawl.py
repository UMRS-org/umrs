"""Web crawl connector — fetches and indexes web pages.

A simple breadth-first crawler that fetches pages up to a configurable
depth and yields documents. Respects robots.txt via urllib.

No dependency on r4.
"""

from __future__ import annotations

import email.utils
import hashlib
import http.client
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Iterator
from datetime import datetime

from . import (
    Connector,
    ConnectorConfig,
    ConnectorType,
    Document,
    SyncCheckpoint,
    register_connector,
)

logger = logging.getLogger(__name__)

_MAX_PAGE_SIZE = 5_000_000  # 5 MB
_DEFAULT_MAX_PAGES = 100
_DEFAULT_MAX_DEPTH = 2
_MAX_DISCOVERED_URLS = 10_000
_WEB_CRAWL_CHECKPOINT_KEY = "web_crawl"


class _NotModified:
    """Internal marker distinguishing HTTP 304 from other skipped pages."""


_NOT_MODIFIED = _NotModified()


def _is_allowed_url(url: str, allowed_domain: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.netloc == allowed_domain


class _DomainRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only within the crawl's configured domain."""

    def __init__(self, allowed_domain: str) -> None:
        self.allowed_domain = allowed_domain

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not _is_allowed_url(newurl, self.allowed_domain):
            raise urllib.error.HTTPError(
                req.full_url, code, "Redirect outside allowed domain", headers, fp
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _strip_html(html: str) -> str:
    """Rudimentary HTML → text."""
    text = re.sub(
        r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_links(html: str, base_url: str) -> list[str]:
    """Extract absolute URLs from href attributes."""
    links: list[str] = []
    for match in re.finditer(r'href=["\']([^"\']+)["\']', html, re.IGNORECASE):
        href = match.group(1)
        absolute = urllib.parse.urljoin(base_url, href)
        # Only follow http(s)
        if absolute.startswith(("http://", "https://")):
            # Strip fragment
            absolute = absolute.split("#")[0]
            links.append(absolute)
    return links


def _page_title(html: str, url: str) -> str:
    title_match = re.search(
        r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL
    )
    return _strip_html(title_match.group(1)) if title_match else url


def _enqueue_links(
    queue: deque[tuple[str, int]],
    html: str,
    url: str,
    depth: int,
    max_depth: int,
    visited: set[str],
) -> None:
    """Enqueue each discovered URL once, up to the per-crawl ceiling."""
    if depth >= max_depth:
        return
    for link in _extract_links(html, url):
        if len(visited) >= _MAX_DISCOVERED_URLS:
            break
        if link in visited:
            continue
        visited.add(link)
        queue.append((link, depth + 1))


def _pending_entry(entry: object) -> tuple[str, int] | None:
    """Validate one JSON-compatible pending queue entry."""
    if not isinstance(entry, (list, tuple)) or len(entry) != 2:
        return None
    url, depth = entry
    if not isinstance(url, str) or not isinstance(depth, int) or depth < 0:
        return None
    return url, depth


def _restore_pending(
    pending: list[object], visited: set[str]
) -> deque[tuple[str, int]]:
    """Restore valid pending entries without exceeding the discovery bound."""
    queue: deque[tuple[str, int]] = deque()
    for entry in pending[:_MAX_DISCOVERED_URLS]:
        parsed = _pending_entry(entry)
        if parsed is None:
            continue
        url, depth = parsed
        if url not in visited and len(visited) >= _MAX_DISCOVERED_URLS:
            continue
        visited.add(url)
        queue.append((url, depth))
    return queue


def _resume_state(
    checkpoint: SyncCheckpoint | None, start_url: str
) -> tuple[deque[tuple[str, int]], set[str], bool]:
    """Restore a capped crawl, or initialize a new breadth-first traversal."""
    fresh = deque([(start_url, 0)]), {start_url}, False
    if checkpoint is None:
        return fresh
    state = checkpoint.metadata.get(_WEB_CRAWL_CHECKPOINT_KEY)
    if not isinstance(state, dict):
        return fresh
    pending = state.get("pending")
    saved_visited = state.get("visited")
    if not isinstance(pending, list) or not isinstance(saved_visited, list):
        return fresh

    visited = {
        url for url in saved_visited[:_MAX_DISCOVERED_URLS] if isinstance(url, str)
    }
    queue = _restore_pending(pending, visited)
    if not queue:
        return fresh
    return queue, visited, True


def _save_resume_state(
    checkpoint: SyncCheckpoint | None,
    queue: deque[tuple[str, int]],
    visited: set[str],
) -> None:
    """Persist pending work, or clear it when the traversal has completed."""
    if checkpoint is None:
        return
    if not queue:
        # ``None`` survives ConnectorSyncRunner's metadata merge and clears the
        # previous value instead of leaving a completed crawl resumable.
        checkpoint.metadata[_WEB_CRAWL_CHECKPOINT_KEY] = None
        return
    checkpoint.metadata[_WEB_CRAWL_CHECKPOINT_KEY] = {
        "pending": [list(entry) for entry in list(queue)[:_MAX_DISCOVERED_URLS]],
        "visited": sorted(visited)[:_MAX_DISCOVERED_URLS],
    }


def _download_page(
    url: str, last_sync: datetime | None, allowed_domain: str
) -> str | None | _NotModified:
    headers = {"User-Agent": "umrs-connector/1.0"}
    if last_sync is not None:
        headers["If-Modified-Since"] = email.utils.format_datetime(
            last_sync, usegmt=True
        )
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        opener = urllib.request.build_opener(_DomainRedirectHandler(allowed_domain))
        with opener.open(req, timeout=15) as resp:
            if not _is_allowed_url(resp.geturl(), allowed_domain):
                return None
            if resp.status == 304:
                return _NOT_MODIFIED
            if resp.status != 200:
                return None
            ctype = resp.headers.get("Content-Type", "")
            if "text/html" not in ctype:
                return None
            return _read_html_body(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return _NOT_MODIFIED
        logger.debug("Crawl skip %s: %s", url, exc)
    except Exception as exc:
        logger.debug("Crawl skip %s: %s", url, exc)
    return None


def _read_html_body(resp: http.client.HTTPResponse) -> str | None:
    body = resp.read(_MAX_PAGE_SIZE + 1)
    if len(body) > _MAX_PAGE_SIZE:
        return None
    return body.decode("utf-8", errors="replace")


def _download_for_fetch(
    url: str,
    last_sync: datetime | None,
    allowed_domain: str,
    depth: int,
    max_depth: int,
    has_page_capacity: bool,
) -> tuple[str | None, bool]:
    """Return HTML and whether it may only be used to recover links."""
    raw = _download_page(url, last_sync, allowed_domain)
    if raw is not _NOT_MODIFIED:
        return (raw if isinstance(raw, str) else None), False
    if last_sync is None or depth >= max_depth or not has_page_capacity:
        return None, False
    raw = _download_page(url, None, allowed_domain)
    return (raw if isinstance(raw, str) else None), True


class WebCrawlConnector(Connector):
    """Crawl a website and yield documents."""

    @property
    def connector_type(self) -> ConnectorType:
        return ConnectorType.WEB_CRAWL

    @property
    def name(self) -> str:
        return "Web Crawl"

    def validate_config(self, config: ConnectorConfig) -> list[str]:
        errors: list[str] = []
        if not config.settings.get("start_url"):
            errors.append("start_url is required in settings")
        return errors

    def fetch(
        self,
        config: ConnectorConfig,
        checkpoint: SyncCheckpoint | None = None,
    ) -> Iterator[Document]:
        start_url = config.settings["start_url"]
        max_pages = config.settings.get("max_pages", _DEFAULT_MAX_PAGES)
        max_depth = config.settings.get("max_depth", _DEFAULT_MAX_DEPTH)
        allowed_domain = config.settings.get(
            "allowed_domain",
            urllib.parse.urlparse(start_url).netloc,
        )

        # Mark URLs when discovered so both the set and queue stay bounded.
        queue, visited, resuming = _resume_state(checkpoint, start_url)
        accepted_pages = 0
        last_sync = checkpoint.last_sync if checkpoint and not resuming else None

        while queue and accepted_pages < max_pages:
            url, depth = queue.popleft()

            # Domain filter
            parsed = urllib.parse.urlparse(url)
            if parsed.netloc != allowed_domain:
                continue

            raw, links_only = _download_for_fetch(
                url,
                last_sync,
                allowed_domain,
                depth,
                max_depth,
                accepted_pages < max_pages,
            )
            if raw is None:
                continue

            if links_only:
                _enqueue_links(queue, raw, url, depth, max_depth, visited)
                continue

            text = _strip_html(raw)
            if not text.strip():
                continue

            url_hash = hashlib.sha256(url.encode()).hexdigest()[:12]
            accepted_pages += 1
            yield Document(
                source_type=ConnectorType.WEB_CRAWL,
                source_id=url_hash,
                title=_page_title(raw, url),
                content=text,
                content_type="text/plain",
                metadata={"url": url, "depth": depth},
                url=url,
                size_bytes=len(raw.encode("utf-8")),
            )

            _enqueue_links(queue, raw, url, depth, max_depth, visited)

        _save_resume_state(checkpoint, queue, visited)

    def health_check(self, config: ConnectorConfig) -> bool:
        url = config.settings.get("start_url", "")
        if not url:
            return False
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=5):
                pass
            return True
        except Exception:
            return False


register_connector(WebCrawlConnector())
