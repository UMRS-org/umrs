"""The assistant service's upstream gate (ADR-062, gap D-63).

The upstream is classed by its host. A public upstream is refused at start
unless ``ASSISTANT_ALLOW_PUBLIC_UPSTREAM=1``; with that opt-in the service is
a plain passthrough that refuses every request naming a project.

Hermetic: every ``httpx.AsyncClient`` the service builds gets an in-process
transport that records what was dialled, so "never sent" is read off the wire.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from umrs.api import assistant_service as svc

SERVICE_NAME = "http://litellm:4000/v1"
DOTTED_INTERNAL = "http://llm.internal.example:4000/v1"
PUBLIC = "https://api.public.example/v1"
SITE_TEXT = "SITE-KNOWLEDGE-0042"
CHAT = "/v1/chat/completions"
ASK = {
    "model": "site-model",
    "messages": [{"role": "user", "content": "what is in the notes?"}],
}


class Wire:
    """Records every request the service sends, and answers it in process."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.requests: list[httpx.Request] = []
        self.client_options: list[dict] = []
        self.redirect_to = ""
        real_client = httpx.AsyncClient

        def build(*args, **options):
            self.client_options.append(options)
            transport = httpx.MockTransport(self._answer)
            return real_client(*args, transport=transport, **options)

        monkeypatch.setattr(svc.httpx, "AsyncClient", build)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/rag/search":
            hit = {"content": SITE_TEXT, "score": 0.99, "metadata": {"source": "n.md"}}
            return httpx.Response(200, json={"results": [hit]})
        if self.redirect_to:
            return httpx.Response(302, headers={"location": self.redirect_to})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": []})
        # An unread body, so the streaming path can read it as a stream.
        return httpx.Response(200, stream=httpx.ByteStream(b'{"id": "cmpl-1", "choices": []}'))

    def hosts(self) -> list[str]:
        return [request.url.host for request in self.requests]

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]

    def sent_upstream(self) -> list[dict]:
        return [
            json.loads(request.content)
            for request in self.requests
            if request.url.path.endswith("/chat/completions")
        ]


@pytest.fixture()
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    for name in (
        "ASSISTANT_UPSTREAM_BASE_URL",
        "ASSISTANT_UPSTREAM_API_KEY",
        "LITELLM_MASTER_KEY",
        "VLLM_API_KEY",
        "ASSISTANT_RAG_URL",
        "UMRS_INSTITUTIONAL_PROVIDER_HOSTS",
        svc.ALLOW_PUBLIC_UPSTREAM_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    return Wire(monkeypatch)


def _upstream(monkeypatch: pytest.MonkeyPatch, url: str, *, allow: str | None = None) -> None:
    monkeypatch.setenv("ASSISTANT_UPSTREAM_BASE_URL", url)
    if allow is not None:
        monkeypatch.setenv(svc.ALLOW_PUBLIC_UPSTREAM_ENV, allow)


def _client() -> TestClient:
    """A client that skips the start check, to reach the per-request gate."""
    return TestClient(svc.app)


def _starts() -> bool:
    try:
        with TestClient(svc.app) as started:
            return started.get("/health").status_code == 200
    except RuntimeError as refused:
        assert "refused to start" in str(refused)
        return False


def _error_code(response: httpx.Response) -> str:
    return response.json()["error"]["code"]


# --- start: which upstreams the service accepts ------------------------------


@pytest.mark.parametrize(
    "url",
    [
        SERVICE_NAME,
        "http://localhost:13951/v1",
        "http://127.0.0.1:8000/v1",
        "http://10.0.0.7:4000/v1",
        "http://[::1]:4000/v1",
    ],
)
def test_a_site_upstream_starts(wire, monkeypatch, url) -> None:
    _upstream(monkeypatch, url)
    assert _starts()


def test_the_default_upstream_starts(wire) -> None:
    assert svc._resolve_config().upstream_base_url == SERVICE_NAME
    assert _starts()


@pytest.mark.parametrize(
    "url",
    [
        PUBLIC,
        DOTTED_INTERNAL,  # a dotted name is public until the site lists it
        "http://8.8.8.8/v1",
        "http://134744072/v1",  # 8.8.8.8 as one number
        "http://litellm.:4000/v1x?x=http://litellm",
        "ftp://litellm/v1",
        "",
    ],
)
def test_a_public_upstream_is_refused_at_start(wire, monkeypatch, url) -> None:
    _upstream(monkeypatch, url)
    assert not _starts()
    assert wire.requests == []


def test_a_dotted_internal_host_starts_once_the_site_lists_it(wire, monkeypatch) -> None:
    _upstream(monkeypatch, DOTTED_INTERNAL)
    assert not _starts()
    monkeypatch.setenv("UMRS_INSTITUTIONAL_PROVIDER_HOSTS", "llm.internal.example")
    assert _starts()
    # Exact host only: a look-alike is still public.
    _upstream(monkeypatch, "http://llm.internal.example.public.example/v1")
    assert not _starts()


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pw-0042@litellm:4000/v1",  # userinfo in front of a site host
        "http://litellm:4000@api.public.example/v1",  # a site host as the user name
        "http://litellm:4000\\@api.public.example/v1",
    ],
)
def test_an_upstream_with_userinfo_is_refused_at_start(wire, monkeypatch, url) -> None:
    _upstream(monkeypatch, url)
    with pytest.raises(RuntimeError) as refused, TestClient(svc.app):
        pass
    assert "refused to start" in str(refused.value)
    assert "pw-0042" not in str(refused.value)
    assert "litellm:4000@" not in str(refused.value)


@pytest.mark.parametrize("value", ["1"])
def test_the_opt_in_lets_a_public_upstream_start(wire, monkeypatch, value) -> None:
    _upstream(monkeypatch, PUBLIC, allow=value)
    assert _starts()


@pytest.mark.parametrize("value", ["", "0", "true", "yes", "on", " 1", "11", "01"])
def test_only_the_value_1_opts_in(wire, monkeypatch, value) -> None:
    _upstream(monkeypatch, PUBLIC, allow=value)
    assert not _starts()


# --- a request that reaches a service whose start check did not run ----------


def test_without_the_opt_in_no_request_reaches_a_public_upstream(wire, monkeypatch) -> None:
    _upstream(monkeypatch, PUBLIC)
    client = _client()
    for body in (ASK, ASK | {"project_id": "p1"}, ASK | {"stream": True}):
        refused = client.post(CHAT, json=body)
        assert refused.status_code == 503
        assert _error_code(refused) == svc.PUBLIC_UPSTREAM_REFUSED
    models = client.get("/v1/models")
    assert (models.status_code, _error_code(models)) == (503, svc.PUBLIC_UPSTREAM_REFUSED)
    assert wire.requests == []


def test_the_refusal_names_the_host_and_no_credential(wire, monkeypatch) -> None:
    _upstream(monkeypatch, "https://user:pw-0042@api.public.example/v1")
    message = _client().post(CHAT, json=ASK).json()["error"]["message"]
    assert "pw-0042" not in message
    _upstream(monkeypatch, PUBLIC)
    assert "api.public.example" in _client().post(CHAT, json=ASK).json()["error"]["message"]


# --- a site upstream keeps the augmented surface ------------------------------


def test_a_site_upstream_serves_a_project_with_its_knowledge(wire, monkeypatch) -> None:
    _upstream(monkeypatch, SERVICE_NAME)
    answer = _client().post(CHAT, json=ASK | {"project_id": "p1"})
    assert answer.status_code == 200
    assert wire.paths() == ["/rag/search", "/v1/chat/completions"]
    (sent,) = wire.sent_upstream()
    assert SITE_TEXT in sent["messages"][0]["content"]
    assert "project_id" not in sent


def test_a_listed_institutional_host_serves_a_project(wire, monkeypatch) -> None:
    _upstream(monkeypatch, DOTTED_INTERNAL)
    monkeypatch.setenv("UMRS_INSTITUTIONAL_PROVIDER_HOSTS", "llm.internal.example")
    assert _client().post(CHAT, json=ASK | {"project_id": "p1"}).status_code == 200
    assert wire.hosts() == ["localhost", "llm.internal.example"]


# --- the opt-in: a plain passthrough that serves no project -------------------


def test_with_the_opt_in_a_project_request_is_refused(wire, monkeypatch) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    refused = _client().post(CHAT, json=ASK | {"project_id": "p1"})
    assert refused.status_code == 403
    assert _error_code(refused) == "assistant.project_needs_site_model"
    assert svc.PROJECT_NEEDS_SITE_MODEL == "assistant.project_needs_site_model"
    assert wire.requests == []  # nothing retrieved, nothing sent


@pytest.mark.parametrize("extra", [{}, {"rag": True}, {"rag": True, "rag_top_k": 9}])
def test_with_the_opt_in_no_site_knowledge_is_retrieved(wire, monkeypatch, extra) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    answer = _client().post(CHAT, json=ASK | extra)
    assert answer.status_code == 200
    assert wire.paths() == ["/v1/chat/completions"]
    assert wire.hosts() == ["api.public.example"]
    assert SITE_TEXT not in json.dumps(wire.sent_upstream())
    assert wire.sent_upstream()[0]["messages"] == ASK["messages"]


def _deep(value: object, depth: int) -> object:
    for level in range(depth):
        value = [value] if level % 2 else {"inner": value}
    return value


SMUGGLED = [
    {"metadata": {"project_id": "p1"}},
    {"extra_body": {"options": {"project_id": "p1"}}},
    {"messages": [{"role": "user", "content": "hi", "project_id": "p1"}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "x", "project_id": 7}]}]},
    {"tools": [[{"project_id": "p1"}]]},
    {"projectId": "p1"},
    {"Project-ID": "p1"},
    {"PROJECT_ID": "p1"},
    {"project_id": ["p1"]},
    {"project_id": 0},
    {"project_id": False},
    {"user": {"x_project_id": "p1"}},
    {"deep": _deep({"project_id": "p1"}, 60)},
]


@pytest.mark.parametrize("extra", SMUGGLED)
def test_a_project_id_smuggled_in_the_body_is_refused(wire, monkeypatch, extra) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    refused = _client().post(CHAT, json=ASK | extra)
    assert (refused.status_code, _error_code(refused)) == (403, svc.PROJECT_NEEDS_SITE_MODEL)
    assert wire.requests == []


@pytest.mark.parametrize(
    ("query", "headers"),
    [
        ("?project_id=p1", {}),
        ("?projectId=p1", {}),
        ("?a=1&project_id=&project_id=p1", {}),
        ("", {"X-Project-Id": "p1"}),
        ("", {"x-project-id": "p1"}),
        ("", {"Project-Id": "p1"}),
    ],
)
def test_a_project_id_beside_the_body_is_refused(wire, monkeypatch, query, headers) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    refused = _client().post(CHAT + query, json=ASK, headers=headers)
    assert (refused.status_code, _error_code(refused)) == (403, svc.PROJECT_NEEDS_SITE_MODEL)
    assert wire.requests == []


TOOL = {"type": "function", "function": {"name": "f", "parameters": {"properties": {}}}}
TOOL["function"]["parameters"]["properties"] = {"project_id": {"type": "string"}}

NOT_A_PROJECT = [
    {"project_id": None},
    {"project_id": ""},
    {"project_id": "  "},
    {"tools": [TOOL]},  # a tool's parameter schema names the key, no project
    {"messages": [{"role": "user", "content": 'why is "project_id": "p1" refused?'}]},
    {"metadata": {"projects": "p1", "project_identity": "p1"}},
]


@pytest.mark.parametrize("extra", NOT_A_PROJECT)
def test_a_request_that_names_no_project_passes(wire, monkeypatch, extra) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    assert _client().post(CHAT, json=ASK | extra).status_code == 200
    assert wire.paths() == ["/v1/chat/completions"]


def test_a_body_that_is_not_an_object_is_a_400(wire, monkeypatch) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    client = _client()
    too_deep = "[" * 200_000 + "]" * 200_000
    for raw in ('[{"project_id": "p1"}]', '"text"', "not json", too_deep):
        refused = client.post(CHAT, content=raw, headers={"content-type": "application/json"})
        assert (refused.status_code, _error_code(refused)) == (400, svc.INVALID_REQUEST)
    assert wire.requests == []


def test_the_manifest_says_what_a_public_upstream_serves(wire, monkeypatch) -> None:
    capabilities = _client().get("/manifest").json()["capabilities"]
    assert (capabilities["rag"], capabilities["project_aware"]) == (True, True)
    _upstream(monkeypatch, PUBLIC, allow="1")
    capabilities = _client().get("/manifest").json()["capabilities"]
    assert (capabilities["rag"], capabilities["project_aware"]) == (False, False)


# --- redirects ----------------------------------------------------------------


def test_no_client_follows_redirects(wire, monkeypatch) -> None:
    _upstream(monkeypatch, SERVICE_NAME)
    client = _client()
    client.get("/v1/models")
    client.post(CHAT, json=ASK | {"rag": False})
    client.post(CHAT, json=ASK | {"rag": False, "stream": True})
    assert len(wire.client_options) == 3
    assert all(options["follow_redirects"] is False for options in wire.client_options)
    assert all(options["trust_env"] is False for options in wire.client_options)


def test_a_redirect_to_a_public_host_is_not_followed(wire, monkeypatch) -> None:
    _upstream(monkeypatch, SERVICE_NAME)
    wire.redirect_to = f"{PUBLIC}/chat/completions"
    answer = _client().post(CHAT, json=ASK | {"project_id": "p1"})
    assert (answer.status_code, _error_code(answer)) == (502, svc.UPSTREAM_REDIRECT)
    assert "api.public.example" not in wire.hosts()
    assert wire.hosts() == ["localhost", "litellm"]


def test_a_redirected_model_list_is_not_followed(wire, monkeypatch) -> None:
    _upstream(monkeypatch, SERVICE_NAME)
    wire.redirect_to = f"{PUBLIC}/models"
    assert _client().get("/v1/models").status_code == 503
    assert wire.hosts() == ["litellm"]


# --- the streaming path --------------------------------------------------------


def test_a_redirected_stream_is_not_followed(wire, monkeypatch) -> None:
    _upstream(monkeypatch, SERVICE_NAME)
    wire.redirect_to = f"{PUBLIC}/chat/completions"
    answer = _client().post(CHAT, json=ASK | {"stream": True, "rag": False})
    event = json.loads(answer.text.removeprefix("data: "))
    assert event["error"]["code"] == svc.UPSTREAM_REDIRECT
    assert wire.hosts() == ["litellm"]


@pytest.mark.parametrize("extra", [{"project_id": "p1"}, {"metadata": {"project_id": "p1"}}])
def test_the_streaming_path_refuses_a_project_too(wire, monkeypatch, extra) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    refused = _client().post(CHAT, json=ASK | {"stream": True} | extra)
    assert (refused.status_code, _error_code(refused)) == (403, svc.PROJECT_NEEDS_SITE_MODEL)
    assert refused.headers["content-type"].startswith("application/json")
    assert wire.requests == []


def test_a_public_stream_carries_no_site_knowledge(wire, monkeypatch) -> None:
    _upstream(monkeypatch, PUBLIC, allow="1")
    answer = _client().post(CHAT, json=ASK | {"stream": True})
    assert answer.status_code == 200
    assert wire.paths() == ["/v1/chat/completions"]
    assert SITE_TEXT not in json.dumps(wire.sent_upstream())


def test_a_site_stream_is_augmented_and_passed_through(wire, monkeypatch) -> None:
    _upstream(monkeypatch, SERVICE_NAME)
    answer = _client().post(CHAT, json=ASK | {"stream": True, "project_id": "p1"})
    assert answer.status_code == 200
    assert "cmpl-1" in answer.text
    assert SITE_TEXT in json.dumps(wire.sent_upstream())
