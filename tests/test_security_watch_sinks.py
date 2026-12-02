"""External Security Watch notification sinks (ADR-088 W1, slice S-D61b).

All HTTP traffic is replaced by an injected opener.  The tests cover the
public, non-admin projection, closed site configuration, lazy environment
lookup, URL policy and best-effort fan-out.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from umrs.security_watch.sinks import (
    PUBLIC_FIELDS,
    build_external_sinks,
    deliver_all,
    public_incident_payload,
)


def _row(**changes: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "incident_id": "inc-123",
        "rule_id": "auth-failure-burst-surface",
        "severity": "high",
        "venue": "rccs",
        "event_count": 7,
        "observation_count": 3,
        "tier": "t0",
    }
    row.update(changes)
    return row


class _Response:
    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _Opener:
    def __init__(self, status: int = 201, error: Exception | None = None) -> None:
        self.status = status
        self.error = error
        self.calls: list[tuple[Any, float]] = []

    def __call__(self, request: Any, timeout: float) -> _Response:
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        return _Response(self.status)

    @property
    def request(self) -> Any:
        return self.calls[-1][0]


def _request_json(opener: _Opener) -> dict[str, Any]:
    return json.loads(opener.request.data.decode("utf-8"))


def _enabled(kind: str, **changes: Any) -> dict[str, Any]:
    block: dict[str, Any] = {"enabled": True}
    block.update(changes)
    return {kind: block}


def _one_sink(kind: str, opener: _Opener, env: dict[str, str]) -> Any:
    extra = {"repository": "owner/repo"} if kind == "github_issue" else {}
    sinks = build_external_sinks(_enabled(kind, **extra), env=env, opener=opener)
    assert len(sinks) == 1
    return sinks[0]


# ── public projection ─────────────────────────────────────────────────────


def test_public_projection_has_only_the_contract_fields() -> None:
    row = _row(
        actor="HOSTILE-ACTOR",
        group="HOSTILE-GROUP",
        evidence_ids=["HOSTILE-EVIDENCE"],
        timestamp="HOSTILE-TIME",
        text="HOSTILE-TEXT",
        error_details="HOSTILE-ERROR",
        prompt="HOSTILE-PROMPT",
        ip="HOSTILE-IP",
        object_key="HOSTILE-OBJECT",
        token="HOSTILE-TOKEN",
    )
    projected = public_incident_payload(row)
    assert PUBLIC_FIELDS == (
        "incident_id",
        "rule_id",
        "severity",
        "venue",
        "event_count",
        "observation_count",
        "tier",
    )
    assert tuple(projected) == PUBLIC_FIELDS
    assert projected == {
        "incident_id": "inc-123",
        "rule_id": "auth-failure-burst-surface",
        "severity": "high",
        "venue": "rccs",
        "event_count": 7,
        "observation_count": 3,
        "tier": "T0",
    }
    assert "HOSTILE" not in json.dumps(projected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, 0), (False, 0), (None, 0), ("bad", 0), (-2, 0), ("9", 9)],
)
def test_public_projection_normalizes_counts(value: Any, expected: int) -> None:
    projected = public_incident_payload(_row(event_count=value, observation_count=value))
    assert projected["event_count"] == expected
    assert projected["observation_count"] == expected
    assert type(projected["event_count"]) is int


# ── closed, default-off site configuration ────────────────────────────────


def test_no_config_and_default_off_blocks_build_no_sinks() -> None:
    assert build_external_sinks(None) == ()
    assert build_external_sinks({}) == ()
    config = {
        "webhook": {},
        "grafana": None,
        "github_issue": {"repository": "owner/repo"},
    }
    assert build_external_sinks(config) == ()


def test_enabled_sinks_are_built_in_a_stable_order() -> None:
    config = {
        "github_issue": {"enabled": True, "repository": "owner/repo"},
        "grafana": {"enabled": True},
        "webhook": {"enabled": True},
    }
    sinks = build_external_sinks(config, env={}, opener=_Opener())
    assert tuple(sink.kind for sink in sinks) == (
        "webhook",
        "grafana",
        "github_issue",
    )


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ([], "config must be a mapping"),
        ({"email": {}}, "unknown sink kind 'email'"),
        ({"webhook": []}, "webhook must be a mapping"),
        ({"webhook": {"other": 1}}, "webhook has unknown keys"),
        ({"webhook": {"enabled": "yes"}}, "webhook.enabled must be a boolean"),
        ({"grafana": {"enabled": 1}}, "grafana.enabled must be a boolean"),
        ({"webhook": {"url_env": ""}}, "webhook.url_env"),
        ({"grafana": {"token_env": "BAD-NAME"}}, "grafana.token_env"),
        ({"github_issue": {"enabled": True}}, "repository is required"),
        (
            {"github_issue": {"repository": "owner/repo", "other": 1}},
            "github_issue has unknown keys",
        ),
    ],
)
def test_malformed_site_config_has_a_stable_error(config: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        build_external_sinks(config)
    assert str(error.value).startswith("security watch sinks: ")


@pytest.mark.parametrize(
    "repository",
    [
        "owner",
        "owner/repo/issues",
        "owner//repo",
        "owner /repo",
        "owner/repo?x=1",
        "/repo",
        "owner/",
        "owner\\repo",
        "owner/repo\n",
    ],
)
def test_github_repository_is_exactly_two_safe_segments(repository: str) -> None:
    config = _enabled("github_issue", repository=repository)
    with pytest.raises(ValueError, match="owner/repo"):
        build_external_sinks(config)


def test_github_repository_allows_identifier_characters() -> None:
    config = _enabled("github_issue", repository="Owner_Name/repo.with-dash")
    sinks = build_external_sinks(config, env={}, opener=_Opener())
    assert len(sinks) == 1


# ── target URL policy and lazy environment values ─────────────────────────


@pytest.mark.parametrize("kind", ["webhook", "grafana"])
def test_missing_target_is_unavailable_without_opening_a_connection(
    kind: str,
) -> None:
    opener = _Opener()
    sink = _one_sink(kind, opener, {})
    assert sink.deliver(public_incident_payload(_row())) is False
    assert opener.calls == []


@pytest.mark.parametrize(
    "url",
    [
        "http://sink.example/hook",
        "ftp://sink.example/hook",
        "https://user@sink.example/hook",
        "https://sink.example/hook?x=1",
        "https://sink.example/hook#fragment",
        "https://sink.example:bad/hook",
        "https://sink.example:0/hook",
        "https://sink.example:/hook",
        "https:///missing-host",
        "not a URL",
    ],
)
def test_bad_or_insecure_target_is_refused(url: str) -> None:
    opener = _Opener()
    env = {"UMRS_SECURITY_WATCH_WEBHOOK_URL": url}
    sink = _one_sink("webhook", opener, env)
    assert sink.deliver(public_incident_payload(_row())) is False
    assert opener.calls == []


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/hook",
        "http://localhost:8080/hook",
        "http://[::1]:8080/hook",
        "https://sink.example/hook",
    ],
)
def test_https_and_loopback_http_targets_are_allowed(url: str) -> None:
    opener = _Opener(status=200)
    env = {"UMRS_SECURITY_WATCH_WEBHOOK_URL": url}
    sink = _one_sink("webhook", opener, env)
    assert sink.deliver(public_incident_payload(_row())) is True
    assert opener.request.full_url == url


@pytest.mark.parametrize(
    "api_url",
    [
        "http://github.example",
        "https://user@github.example",
        "https://github.example/api?x=1",
        "https://github.example/api#fragment",
        "https://github.example:bad/api",
        "not a URL",
    ],
)
def test_github_api_url_is_validated_at_startup(api_url: str) -> None:
    config = _enabled("github_issue", repository="owner/repo", api_url=api_url)
    with pytest.raises(ValueError, match="github_issue.api_url is invalid"):
        build_external_sinks(config)


def test_target_and_token_are_read_from_the_environment_at_call_time() -> None:
    opener = _Opener()
    env: dict[str, str] = {}
    sink = _one_sink("webhook", opener, env)
    assert sink.deliver(public_incident_payload(_row())) is False

    env["UMRS_SECURITY_WATCH_WEBHOOK_URL"] = "https://sink.example/hook"
    env["UMRS_SECURITY_WATCH_WEBHOOK_TOKEN"] = "unit-test-only"
    assert sink.deliver(public_incident_payload(_row())) is True
    request = opener.request
    assert request.get_header("Authorization") == "Bearer unit-test-only"


def test_custom_environment_names_and_optional_token() -> None:
    opener = _Opener()
    config = {
        "grafana": {
            "enabled": True,
            "url_env": "WATCH_TARGET",
            "token_env": "WATCH_AUTH",
        }
    }
    env = {"WATCH_TARGET": "https://grafana.example/alert"}
    sink = build_external_sinks(config, env=env, opener=opener)[0]
    assert sink.deliver(public_incident_payload(_row())) is True
    assert opener.request.get_header("Authorization") is None


# ── HTTP contract ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["webhook", "grafana"])
def test_json_post_forwards_exactly_the_supplied_payload(kind: str) -> None:
    opener = _Opener(status=202)
    target_names = {
        "webhook": "UMRS_SECURITY_WATCH_WEBHOOK_URL",
        "grafana": "UMRS_SECURITY_WATCH_GRAFANA_URL",
    }
    env = {target_names[kind]: "https://sink.example/hook"}
    sink = _one_sink(kind, opener, env)
    payload = {"incident_id": "inc-123", "direct_sink_marker": 4}
    assert sink.deliver(payload) is True

    request, timeout = opener.calls[0]
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("Accept") == "application/json"
    assert timeout == 10
    assert _request_json(opener) == payload


@pytest.mark.parametrize(
    ("status", "expected"),
    [(200, True), (201, True), (204, True), (299, True), (300, False), (400, False), (500, False)],
)
def test_only_http_2xx_is_success(status: int, expected: bool) -> None:
    opener = _Opener(status=status)
    env = {"UMRS_SECURITY_WATCH_WEBHOOK_URL": "https://sink.example/hook"}
    sink = _one_sink("webhook", opener, env)
    assert sink.deliver(public_incident_payload(_row())) is expected


def test_transport_failure_is_best_effort_and_does_not_log_sensitive_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    opener = _Opener(error=OSError("unit-test-only https://user@target.invalid"))
    env = {
        "UMRS_SECURITY_WATCH_WEBHOOK_URL": "https://sink.example/hook",
        "UMRS_SECURITY_WATCH_WEBHOOK_TOKEN": "unit-test-only",
    }
    sink = _one_sink("webhook", opener, env)
    with caplog.at_level("DEBUG"):
        assert sink.deliver(_row(prompt="HOSTILE-PROMPT")) is False
    assert not caplog.records


def test_github_issue_has_exact_url_title_labels_and_sanitized_body() -> None:
    opener = _Opener(status=201)
    env = {"UMRS_SECURITY_WATCH_GITHUB_TOKEN": "unit-test-only"}
    sink = _one_sink("github_issue", opener, env)
    row = _row(
        actor="HOSTILE-ACTOR",
        file="HOSTILE-FILE",
        ip="HOSTILE-IP",
        evidence="HOSTILE-EVIDENCE",
        prompt="HOSTILE-PROMPT",
    )
    assert sink.deliver(row) is True

    request = opener.request
    assert request.full_url == "https://api.github.com/repos/owner/repo/issues"
    assert request.get_header("Authorization") == "Bearer unit-test-only"
    assert _request_json(opener) == {
        "title": "Security Watch inc-123 [high]",
        "body": (
            "UMRS Security Watch\n"
            "incident_id: inc-123\n"
            "rule_id: auth-failure-burst-surface\n"
            "severity: high\n"
            "venue: rccs\n"
            "event_count: 7\n"
            "observation_count: 3\n"
            "tier: T0"
        ),
        "labels": ["security"],
    }
    assert "HOSTILE" not in request.data.decode("utf-8")


def test_github_enterprise_api_path_is_preserved() -> None:
    opener = _Opener()
    config = _enabled(
        "github_issue",
        repository="owner/repo",
        api_url="http://127.0.0.1:8080/api/v3/",
    )
    sink = build_external_sinks(config, env={}, opener=opener)[0]
    assert sink.deliver(_row()) is True
    assert opener.request.full_url == ("http://127.0.0.1:8080/api/v3/repos/owner/repo/issues")


# ── fan-out isolation and mandatory projection ────────────────────────────


class _FanoutSink:
    def __init__(self, kind: str, seen: list[dict[str, Any]], failure: bool = False) -> None:
        self.kind = kind
        self.seen = seen
        self.failure = failure

    def deliver(self, payload: dict[str, Any]) -> bool:
        self.seen.append(dict(payload))
        if self.failure:
            raise RuntimeError("deliberate test failure")
        return True


def test_deliver_all_projects_once_and_isolates_each_sink() -> None:
    seen: list[dict[str, Any]] = []
    sinks = (
        _FanoutSink("webhook", seen),
        _FanoutSink("grafana", seen, failure=True),
        _FanoutSink("github_issue", seen),
    )
    outcomes = deliver_all(sinks, _row(prompt="HOSTILE-PROMPT"))
    assert outcomes == {"webhook": True, "grafana": False, "github_issue": True}
    assert len(seen) == 3
    assert all(tuple(payload) == PUBLIC_FIELDS for payload in seen)
    assert all(payload == public_incident_payload(_row()) for payload in seen)
    assert "HOSTILE" not in json.dumps(seen)


def _start_recording_server(seen: list[dict[str, Any]]) -> tuple[Any, threading.Thread]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            seen.append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "body": self.rfile.read(length),
                }
            )
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture
def redirect_target() -> Any:
    seen: list[tuple[str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def respond(self) -> None:
            seen.append((self.path, self.headers.get("Authorization")))
            redirected = self.path == "/hook"
            self.send_response(302 if redirected else 200)
            if redirected:
                self.send_header("Location", f"http://localhost:{self.server.server_port}/capture")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = respond
        do_GET = respond

        def log_message(self, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, seen
    server.shutdown()
    thread.join(timeout=2)
    server.server_close()


def test_default_opener_refuses_a_redirect_and_never_forwards_credentials(
    redirect_target: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "*")
    _server, seen = redirect_target
    env = {
        "UMRS_SECURITY_WATCH_WEBHOOK_URL": (f"http://127.0.0.1:{_server.server_port}/hook"),
        "UMRS_SECURITY_WATCH_WEBHOOK_TOKEN": "unit-test-only",
    }
    sink = build_external_sinks(_enabled("webhook"), env=env)[0]
    assert sink.deliver(public_incident_payload(_row())) is False
    assert seen == [("/hook", "Bearer unit-test-only")]


def test_loopback_http_ignores_environment_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    direct_seen: list[dict[str, Any]] = []
    proxy_seen: list[dict[str, Any]] = []
    direct, direct_thread = _start_recording_server(direct_seen)
    proxy, proxy_thread = _start_recording_server(proxy_seen)
    proxy_url = f"http://127.0.0.1:{proxy.server_port}/proxy"
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy_url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("REQUEST_METHOD", raising=False)
    try:
        env = {
            "UMRS_SECURITY_WATCH_WEBHOOK_URL": (f"http://127.0.0.1:{direct.server_port}/sink"),
            "UMRS_SECURITY_WATCH_WEBHOOK_TOKEN": "unit-test-only",
        }
        sink = build_external_sinks(_enabled("webhook"), env=env)[0]
        assert sink.deliver(public_incident_payload(_row())) is True

        assert proxy_seen == []
        expected_body = json.dumps(public_incident_payload(_row()), separators=(",", ":")).encode(
            "utf-8"
        )
        assert direct_seen == [
            {
                "path": "/sink",
                "authorization": "Bearer unit-test-only",
                "body": expected_body,
            }
        ]
    finally:
        for server, thread in ((direct, direct_thread), (proxy, proxy_thread)):
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()
