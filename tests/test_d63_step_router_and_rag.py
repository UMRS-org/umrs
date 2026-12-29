"""Gap D-63: the workflow step router and the RAG answer model use the class gate.

Before this change a sensitive project's workflow step was routed to a public
passthrough row (its own or a shared one) or to a public ``OPENAI_BASE_URL``,
and a sensitive project's RAG question was answered by whatever row or
``VLLM_BASE_URL`` the service had. The refusals below failed on that code; the
admitted cases pin what must keep working.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from test_d63_model_seam_closeout import (  # noqa: F401 - fixtures
    _LISTED,
    _PUBLIC_URL,
    _row,
    classes,
    providers,
)
from umrs.api import rag as rag_proxy
from umrs.api import rag_service
from umrs.orchestrator.endpoint_registry import EndpointRegistry
from umrs.orchestrator.registry_route import RegistryRouteRefused
from umrs.pipeline_sdk.templates.llm_step import LLMStep
from umrs.pipeline_sdk.workflow import StepSpec
from umrs.server import step_router as sr
from umrs.server import workflow_runner

_ENTRY = {"name": "gpt-x", "model_type": "llm", "scope": "system"}
_BACKEND_SETTINGS = (
    "OPENAI_BASE_URL",
    "UMRS_PLATFORM_GATEWAY_URL",
    "R4_GATEWAY_URL",
    "VLLM_BASE_URL",
    "UMRS_STEP_ROUTER_MOCK",
    "UMRS_STEP_DESTINATION_ALLOWLIST",
    "UMRS_RAG_LLM_PROJECT_ID",
    "UMRS_RAG_LLM_MODEL",
)


@pytest.fixture()
def registry(monkeypatch):
    for name in _BACKEND_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-platform")
    reg = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: reg)
    monkeypatch.setattr(sr, "_registry_models", lambda *_a, **_k: [dict(_ENTRY)])
    return reg


def _resolve(project, config=None, **step):
    router = sr.build_registry_backed_router(project_id=project, user_id="alice")
    spec = StepSpec(name="s1", entrypoint="m:C", config=config or {}, **step)
    return router.resolve(spec, project_id=project)


# ── registry rows ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("owner", ["p-sens", "p-other"])
def test_a_step_is_refused_the_public_row_by_name(registry, owner):
    _row(registry, owner, "j-pub", locality="public", access=["system"])
    with pytest.raises(sr.StepRoutingError, match="source_class_refused"):
        _resolve("p-sens", model_type="llm")


def test_a_step_falls_through_to_an_admitted_row(registry):
    _row(registry, "p-sens", "j-pub", locality="public")
    _row(registry, "p-other", "j-shared", access=["system"])
    assert _resolve("p-sens", model_type="llm").endpoint_id == "j-shared"
    _row(registry, "p-sens", "j-self")
    assert _resolve("p-sens", model_type="llm").endpoint_id == "j-self"


def test_a_non_sensitive_projects_step_keeps_the_public_row(registry):
    _row(registry, "p-open", "j-pub", locality="public")
    assert _resolve("p-open", model_type="llm").endpoint_id == "j-pub"


def test_a_step_with_no_row_keeps_its_message(registry):
    with pytest.raises(sr.StepRoutingError, match="no matching active endpoint"):
        _resolve("p-sens", model_type="llm")


def test_a_step_neither_waits_for_nor_leases_a_refused_row(registry):
    registry.register("p-sens", "gpt-x", "j-wait", "h", 4000, metadata={"locality": "public"})
    assert sr._registry_pending("gpt-x", "p-sens", "alice") is None
    assert sr._registry_usable("gpt-x", "p-sens", "alice") == []
    registry.register("p-sens", "gpt-x", "j-local", "h2", 4000, metadata={})
    assert sr._registry_pending("gpt-x", "p-sens", "alice")["job_id"] == "j-local"
    assert sr._registry_usable("gpt-x", "p-sens", "alice") == ["j-local"]


# ── the environment's backend ─────────────────────────────────────────────


@pytest.mark.parametrize("setting", ["OPENAI_BASE_URL", "UMRS_PLATFORM_GATEWAY_URL"])
def test_a_sensitive_step_never_gets_a_public_environment_backend(registry, monkeypatch, setting):
    monkeypatch.setenv(setting, _PUBLIC_URL)
    decision = _resolve("p-sens")
    assert decision.api_base == sr.REFUSED_API_BASE
    assert decision.api_key is None
    assert decision.resolved_via == "source_class_refused"


def test_the_llm_template_cannot_fall_back_to_the_refused_backend(registry, monkeypatch):
    """An empty api_base would make LLMStep read OPENAI_BASE_URL itself."""
    monkeypatch.setenv("OPENAI_BASE_URL", _PUBLIC_URL)
    step = LLMStep()
    step.setup({"prompt_template": "q", "api_base": _resolve("p-sens").api_base})
    with pytest.raises(httpx.UnsupportedProtocol, match="source-class-refused"):
        step._call_llm("q")


def test_the_environment_backend_is_kept_where_the_class_admits_it(registry, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", _PUBLIC_URL)
    kept = _resolve("p-open")
    assert (kept.api_base, kept.api_key) == (_PUBLIC_URL, "sk-platform")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://litellm:4000/v1")
    local = _resolve("p-sens")
    assert (local.api_base, local.resolved_via) == ("http://litellm:4000/v1", "env_fallback")


def test_a_router_failure_does_not_open_the_environment_backend(registry, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", _PUBLIC_URL)

    class _Broken:
        def resolve(self, *_a, **_k):
            raise RuntimeError("router bug")

    decision, error = workflow_runner._resolve_step_decision(
        spec={"name": "s1", "entrypoint": "m:C"},
        config={},
        step_name="s1",
        wave_index=0,
        router=_Broken(),
        project_id="p-sens",
        user_id="alice",
        affinity_state={},
        routing_log={},
        state_lock=threading.Lock(),
    )
    assert error is None and decision.api_base == sr.REFUSED_API_BASE


# ── a destination the workflow pins ───────────────────────────────────────


@pytest.mark.parametrize("key", ["api_base", "whisper_url"])
def test_a_sensitive_projects_public_pin_is_refused(registry, monkeypatch, key):
    monkeypatch.setattr(sr, "destination_refusal", lambda *_a: None)  # no DNS
    with pytest.raises(sr.StepRoutingError, match=f"source_class_refused.*{key}"):
        _resolve("p-sens", {key: _PUBLIC_URL})
    _resolve("p-open", {key: _PUBLIC_URL})


def test_a_pin_on_the_projects_provider_list_is_admitted(registry, providers, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sr, "destination_refusal", lambda *_a: None)  # no DNS
    url = f"https://{_LISTED}/v1"
    assert _resolve("p-sens", {"api_base": url}).api_base == url


# ── the RAG answer model ──────────────────────────────────────────────────


@pytest.fixture()
def rag(registry, monkeypatch):
    """The RAG service over one project store; records each LLM URL called."""
    called: list[str] = []

    def _client(candidate):
        def _invoke(_messages):
            called.append(candidate.base_url)
            return SimpleNamespace(content="an answer")

        return SimpleNamespace(invoke=_invoke)

    monkeypatch.setattr(rag_service, "get_registry", lambda: registry)
    monkeypatch.setattr(rag_service, "_inject_site_env_defaults", lambda: None)
    monkeypatch.setattr(rag_service, "_resolve_llm_api_key", lambda: "k")
    monkeypatch.setattr(rag_service, "_list_remote_models", lambda *_a: [])
    monkeypatch.setattr(rag_service, "_endpoint_supports_openai", lambda _ep: True)
    monkeypatch.setattr(rag_service, "_resolve_registry_base_url", lambda ep: f"http://{ep.host}")
    monkeypatch.setattr(rag_service, "_build_chat_client", _client)
    monkeypatch.setattr(rag_service, "EMBEDDINGS", object())
    monkeypatch.setattr(rag_service, "_build_retriever", lambda *_a: None)
    monkeypatch.setattr(rag_service, "_retrieve_or_404", lambda *_a: [])
    stores = {p: {"xp_name": p, "store_embeddings_flag": True} for p in ("p-sens", "p-open")}
    monkeypatch.setattr(rag_service, "DB_MODEL_STORE", stores)
    return called


def _ask(project):
    return rag_service.rag_query(
        rag_service.GatewayQueryRequest(query="q", project_id=project)
    ).answer


def test_a_sensitive_question_never_reaches_a_public_row(rag, registry):
    _row(registry, "p-other", "j-pub", locality="public")
    assert "source_class_refused" in _ask("p-sens")
    assert rag == []


def test_a_sensitive_question_never_reaches_a_public_vllm_base_url(rag, monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", _PUBLIC_URL)
    assert "VLLM_BASE_URL" in _ask("p-sens")
    assert rag == []


def test_a_direct_qa_request_is_gated_by_its_experience(rag, registry):
    _row(registry, "p-other", "j-pub", locality="public")
    request = rag_service.RAGQARequest(query="q", xp_name="p-sens")
    assert "source_class_refused" in rag_service.rag_qa(request).answer
    assert rag == []


def test_a_sensitive_question_uses_the_admitted_row(rag, registry, monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", _PUBLIC_URL)
    _row(registry, "p-other", "j-pub", locality="public")
    _row(registry, "p-other", "j-self")
    assert _ask("p-sens") == "an answer"
    assert set(rag) == {"http://j-self.host"}


def test_a_non_sensitive_question_keeps_the_public_backend(rag, monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", _PUBLIC_URL)
    assert _ask("p-open") == "an answer"
    assert set(rag) == {_PUBLIC_URL}


def test_the_refusal_is_raised_only_when_nothing_is_left(rag, registry):
    _row(registry, "p-other", "j-pub", locality="public")
    with pytest.raises(RegistryRouteRefused):
        rag_service._build_llm_candidates("p-sens")
    _row(registry, "p-other", "j-self")
    assert [c.job_id for c in rag_service._build_llm_candidates("p-sens")] == ["j-self"]


def test_rag_proxy_applies_project_data_class_gate(registry, monkeypatch):
    monkeypatch.setattr(rag_proxy, "_RAG_DIRECT_URL", "")
    _row(registry, "p-sens", "j-pub", locality="public")
    with pytest.raises(HTTPException) as caught:
        rag_proxy._discover_rag_endpoint(registry, "p-sens")
    assert caught.value.status_code == 503
    assert "source_class_refused" in caught.value.detail

    _row(registry, "p-sens", "j-self")
    assert rag_proxy._discover_rag_endpoint(registry, "p-sens") == (
        f"http://j-self.host:{rag_proxy._RAG_PORT}"
    )

    shared = EndpointRegistry()
    _row(shared, "system", "j-shared-pub", locality="public", access=["system"])
    with pytest.raises(HTTPException) as caught:
        rag_proxy._discover_rag_endpoint(shared, "p-sens")
    assert caught.value.status_code == 503
    assert "source_class_refused" in caught.value.detail

    _row(shared, "system", "j-shared", access=["system"])
    assert rag_proxy._discover_rag_endpoint(shared, "p-sens") == (
        f"http://j-shared.host:{rag_proxy._RAG_PORT}"
    )

    with pytest.raises(HTTPException) as caught:
        rag_proxy._discover_rag_endpoint(EndpointRegistry(), "p-sens")
    assert caught.value.status_code == 503
    assert caught.value.detail == (
        "No active endpoint available. Please provision an endpoint first."
    )


def test_rag_proxy_uses_only_shared_system_fallback(registry, monkeypatch):
    monkeypatch.setattr(rag_proxy, "_RAG_DIRECT_URL", "")
    _row(registry, "system", "j-private")

    with pytest.raises(HTTPException) as caught:
        rag_proxy._discover_rag_endpoint(registry, "p-sens")
    assert caught.value.status_code == 503
    assert caught.value.detail == (
        "No active endpoint available. Please provision an endpoint first."
    )

    _row(registry, "system", "j-shared", access=["system"])
    assert rag_proxy._discover_rag_endpoint(registry, "p-sens") == (
        f"http://j-shared.host:{rag_proxy._RAG_PORT}"
    )
