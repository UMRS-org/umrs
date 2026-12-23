"""Gap D-63 closeout (2026-12-24): the call sites the 2026-11-24 slice left.

Before this change a sensitive project reached a public backend through:
the deprecated ``UMRS_AGENT_LITELLM_URL`` override (returned ungated), OCR
(``KNOWLEDGE_OCR_*`` built its own backend), the batch-inference and
model-eval pickers, the vision pick and ``GET /umrs/endpoints/active``.
Every refusal below failed on that code. The admitted cases pin that a
non-sensitive project, and a sensitive one on a local backend, work as
before.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from umrs.api import endpoints as endpoints_api
from umrs.api import vision as vision_api
from umrs.jobs import batch_infer, model_eval
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge import llm_chat
from umrs.knowledge import ocr as ocr_module
from umrs.knowledge.agent_executor import UmrsAgentIterationExecutor
from umrs.orchestrator import registry_route
from umrs.orchestrator.endpoint_registry import EndpointRegistry, get_registry
from umrs.shared import endpoint_locality
from umrs.shared import project_providers

_PUBLIC_URL = "https://api.public-provider.example/v1"
_PDF = b"%PDF-1.4 scanned"


class _Cursor:
    def __init__(self, classes):
        self._classes, self._row = classes, None

    def execute(self, _sql, params):
        klass = self._classes.get(params[0])
        self._row = (klass,) if klass else None

    def fetchone(self):
        return self._row


class _Pool:
    def __init__(self, classes):
        self.classes = classes

    def getconn(self):
        return SimpleNamespace(cursor=lambda: _Cursor(self.classes))

    def putconn(self, _conn):
        return None


_SETTINGS = (
    "UMRS_AGENT_LITELLM_URL",
    "UMRS_KNOWLEDGE_EXTRACT_MODEL",
    "UMRS_AGENT_MODEL",
    "UMRS_INSTITUTIONAL_PROVIDER_HOSTS",
    "KNOWLEDGE_OCR_ENABLED",
    "KNOWLEDGE_OCR_BASE_URL",
    "KNOWLEDGE_OCR_MODEL",
    "KNOWLEDGE_OCR_API_KEY",
)


@pytest.fixture(autouse=True)
def classes(monkeypatch):
    fake = _Pool({"p-sens": "sensitive", "p-open": "non_sensitive"})
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: fake)
    for name in _SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(registry_route, "_warned_settings", set(), raising=False)
    # No project lists a provider host unless a test says so (``providers``).
    monkeypatch.setattr(
        project_providers, "allowed_provider_hosts", lambda _pool, _project: frozenset()
    )
    return fake


_LISTED = "api.listed-provider.example"


@pytest.fixture()
def providers(monkeypatch):
    """p-sens lists one provider host (ADR-135 D-6, migration 0164); the
    reader records the pool each gate hands it."""
    asked: list[tuple[object, str]] = []

    def _read(pool, project):
        asked.append((pool, project))
        return frozenset({_LISTED}) if project == "p-sens" else frozenset()

    monkeypatch.setattr(project_providers, "allowed_provider_hosts", _read)
    return asked


@pytest.fixture()
def registry(monkeypatch):
    reg = EndpointRegistry()
    monkeypatch.setattr("umrs.orchestrator.endpoint_registry.get_registry", lambda: reg)
    monkeypatch.setattr(batch_infer, "get_registry", lambda: reg)
    monkeypatch.setattr(model_eval, "get_registry", lambda: reg)
    return reg


def _row(reg, project, job, model="gpt-x", **meta):
    reg.register(project, model, job, f"{job}.host", 4000, metadata=dict(meta))
    reg.mark_ready(job)


# ── host classification ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434",
        "http://localhost:4000/v1",
        "http://litellm:4000/v1",
        "http://10.1.2.3:8000",
        "http://192.168.0.7:8000",
        "http://[::1]:4000",
        "http://[fd00::7]:4000",
    ],
)
def test_site_hosts_are_local(url):
    assert endpoint_locality.url_locality(url) == "local"


@pytest.mark.parametrize(
    "url",
    [
        _PUBLIC_URL,
        "http://8.8.8.8:4000",
        "http://134744072/v1",  # 8.8.8.8 as one number
        "http://0x08080808/v1",
        "http://[::ffff:8.8.8.8]:4000",
        "http://user:secret@litellm:4000",
        "ftp://litellm/v1",
        "http://litellm#@api.public-provider.example/v1",
        "http://litellm?@api.public-provider.example/v1",
        "http://api.public-provider.example\\@litellm/v1",
        "http://localhost.public-provider.example/v1",
        "http://127.0.0.1.public-provider.example/v1",
        "http://8.8.2056/v1",
        "",
        "http://llm.site-a.example:4000",
    ],
)
def test_every_other_host_is_public(url):
    assert endpoint_locality.url_locality(url) == "public"


def test_the_institutional_allowlist_makes_a_host_local(monkeypatch):
    monkeypatch.setenv("UMRS_INSTITUTIONAL_PROVIDER_HOSTS", "llm.site-a.example")
    assert endpoint_locality.url_locality("http://llm.site-a.example:4000") == "local"


# ── S-D63-3: the UMRS_AGENT_LITELLM_URL exception ─────────────────────────


def test_agent_url_refused_for_a_sensitive_project_on_a_public_host(monkeypatch):
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", _PUBLIC_URL)
    with pytest.raises(registry_route.RegistryRouteRefused) as caught:
        registry_route.agent_url_exception("p-sens")
    assert caught.value.reason == "source_class_refused"
    assert "UMRS_AGENT_LITELLM_URL" in str(caught.value)
    assert "UMRS_INSTITUTIONAL_PROVIDER_HOSTS" in str(caught.value)


def test_agent_url_admitted_on_a_local_host_and_for_a_non_sensitive_project(monkeypatch):
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", "http://litellm:4000")
    assert registry_route.agent_url_exception("p-sens") == "http://litellm:4000"
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", _PUBLIC_URL)
    assert registry_route.agent_url_exception("p-open") == _PUBLIC_URL


def test_agent_url_unset_is_empty_and_logs_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger=registry_route.__name__):
        assert registry_route.agent_url_exception("p-sens") == ""
    assert caplog.records == []


def test_agent_url_deprecation_is_logged_once(monkeypatch, caplog):
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", "http://litellm:4000")
    with caplog.at_level(logging.WARNING, logger=registry_route.__name__):
        registry_route.agent_url_exception("p-open")
        registry_route.agent_url_exception("p-open")
    assert [r.getMessage().split(" ")[0] for r in caplog.records] == ["UMRS_AGENT_LITELLM_URL"]


def test_extraction_does_not_fall_through_a_refused_agent_url(registry, monkeypatch):
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", _PUBLIC_URL)
    assert ka._extract_chat_endpoint("p-sens") is None
    assert ka._extract_chat_endpoint("p-open") == (_PUBLIC_URL, "gpt-oss")


def test_agent_executor_names_the_refused_agent_url(registry, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(
        llm_chat, "chat_completion", lambda *_a, **kw: sent.append(kw["base_url"]) or "{}"
    )
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", _PUBLIC_URL)
    executor = UmrsAgentIterationExecutor(SimpleNamespace(project_id="p-sens"))
    reply = executor._call_llm("goal", {"nodes": [], "edges": []}, 1)
    assert "source_class_refused" in reply["_error"] and sent == []


# ── batch inference and model eval ────────────────────────────────────────


@pytest.mark.parametrize("module", [batch_infer, model_eval])
def test_job_picker_refuses_a_public_row_for_a_sensitive_project(registry, module):
    _row(registry, "p-sens", "j-pub", locality="public")
    with pytest.raises(registry_route.RegistryRouteRefused) as caught:
        module._resolve_ready_endpoint("p-sens", "gpt-x")
    assert caught.value.reason == "source_class_refused"


@pytest.mark.parametrize("module", [batch_infer, model_eval])
def test_job_picker_admits_the_local_row_and_the_non_sensitive_project(registry, module):
    _row(registry, "p-sens", "j-pub", locality="public")
    _row(registry, "p-sens", "j-self")
    _row(registry, "p-open", "j-open", provider_kind="openai", served_model_name="served-x")
    assert module._resolve_ready_endpoint("p-sens", "gpt-x").job_id == "j-self"
    assert module._resolve_ready_endpoint("p-open", "served-x").job_id == "j-open"


@pytest.mark.parametrize("module", [batch_infer, model_eval])
def test_job_picker_still_names_a_missing_model(registry, module):
    with pytest.raises(ValueError, match="no READY/DEGRADED endpoint for model 'gpt-x'"):
        module._resolve_ready_endpoint("p-sens", "gpt-x")


@pytest.mark.parametrize("meta", [{"locality": " Public"}, {"provider_kind": "OpenAI"}])
def test_a_public_label_is_read_whatever_its_case(registry, meta):
    _row(registry, "p-sens", "j-pub", **meta)
    with pytest.raises(registry_route.RegistryRouteRefused):
        batch_infer._resolve_ready_endpoint("p-sens", "gpt-x")


# ── vision ────────────────────────────────────────────────────────────────


def _vision_row(reg, project, job, **meta):
    _row(reg, project, job, model="sam3", model_type="vision", **meta)


def test_vision_pick_refuses_a_public_row_for_a_sensitive_project(registry):
    _vision_row(registry, "p-sens", "j-pub", locality="public")
    for named in ({}, {"endpoint_id": "j-pub"}, {"model": "sam3"}):
        with pytest.raises(HTTPException) as caught:
            vision_api._resolve_endpoint(registry, "p-sens", **named)
        assert caught.value.status_code == 404
        assert "source_class_refused" in caught.value.detail


def test_vision_pick_admits_the_local_row_and_the_non_sensitive_project(registry):
    _vision_row(registry, "p-sens", "j-pub", locality="public")
    _vision_row(registry, "p-sens", "j-self")
    _vision_row(registry, "p-open", "j-open", locality="public")
    assert vision_api._resolve_endpoint(registry, "p-sens").job_id == "j-self"
    assert vision_api._resolve_endpoint(registry, "p-open").job_id == "j-open"
    named = vision_api._resolve_endpoint(registry, "p-open", endpoint_id="j-open")
    assert named.job_id == "j-open"


def test_vision_pick_keeps_its_not_found_text(registry):
    for named, text in (
        ({"model": "sam3"}, "No ready vision endpoint for sam3"),
        ({"endpoint_id": "j-none"}, "No ready vision endpoint: j-none"),
    ):
        with pytest.raises(HTTPException) as caught:
            vision_api._resolve_endpoint(registry, "p-sens", **named)
        assert caught.value.detail == text


# ── GET /umrs/endpoints/active ────────────────────────────────────────────


def _active(registry, monkeypatch, project, **params):
    async def _all_live(_registry, endpoints):
        return endpoints

    monkeypatch.setattr(endpoints_api, "_filter_live_ready_endpoints", _all_live)
    app = FastAPI()
    app.include_router(endpoints_api.router)
    app.dependency_overrides[get_registry] = lambda: registry
    with TestClient(app) as client:
        response = client.get(
            "/umrs/endpoints/active", params=params, headers={"X-Project-ID": project}
        )
    assert response.status_code == 200
    return sorted(row["job_id"] for row in response.json()["endpoints"])


def test_active_discovery_hides_public_rows_from_a_sensitive_project(registry, monkeypatch):
    _row(registry, "p-sens", "j-pub", locality="public")
    _row(registry, "p-sys", "j-shared", model="gpt-y", locality="public", access=["system"])
    assert _active(registry, monkeypatch, "p-sens") == []
    assert _active(registry, monkeypatch, "p-sens", model="gpt-x") == []
    assert _active(registry, monkeypatch, "p-sens", model="gpt-y") == []


def test_active_discovery_keeps_local_rows_and_the_non_sensitive_project(registry, monkeypatch):
    _row(registry, "p-sens", "j-pub", locality="public")
    _row(registry, "p-sens", "j-self", model="local-x")
    _row(registry, "p-open", "j-open", locality="public")
    assert _active(registry, monkeypatch, "p-sens") == ["j-self"]
    assert _active(registry, monkeypatch, "p-sens", model="local-x") == ["j-self"]
    assert _active(registry, monkeypatch, "p-open") == ["j-open"]
    assert _active(registry, monkeypatch, "p-open", model="gpt-x") == ["j-open"]


def test_active_discovery_falls_back_to_an_admitted_shared_row(registry, monkeypatch):
    _row(registry, "p-sens", "j-pub", locality="public")
    _row(registry, "p-sys", "j-shared", access=["system"])
    assert _active(registry, monkeypatch, "p-sens", model="gpt-x") == ["j-shared"]


# ── S-D63-2: OCR ──────────────────────────────────────────────────────────


@pytest.fixture()
def ocr_calls(monkeypatch):
    """Record where each page image would be posted; no rasterizer, no network."""
    calls: list[tuple[str, str, str | None]] = []

    def _transcribe(self, _image):
        calls.append((self._base_url, self._model, self._api_key))
        return "page text"

    monkeypatch.setattr(ocr_module, "_pdf_to_page_images", lambda _content: [b"png"])
    monkeypatch.setattr(ocr_module.LiteLLMOCRBackend, "_transcribe_image", _transcribe)
    monkeypatch.setenv("KNOWLEDGE_OCR_ENABLED", "1")
    return calls


def _legacy(monkeypatch, url):
    monkeypatch.setenv("KNOWLEDGE_OCR_BASE_URL", url)
    monkeypatch.setenv("KNOWLEDGE_OCR_MODEL", "glm-ocr")
    monkeypatch.setenv("KNOWLEDGE_OCR_API_KEY", "legacy-key")


def test_ocr_with_only_the_legacy_settings_still_resolves(registry, ocr_calls, monkeypatch):
    _legacy(monkeypatch, "http://litellm:11434/v1")
    backend = ocr_module.get_ocr_backend("p-sens")
    assert backend.ocr("scan.pdf", _PDF) == "page text"
    assert ocr_calls == [("http://litellm:11434/v1", "glm-ocr", "legacy-key")]
    assert backend.name == "litellm:glm-ocr"


def test_ocr_legacy_public_url_is_refused_by_name_for_a_sensitive_project(
    registry, ocr_calls, monkeypatch, caplog
):
    _legacy(monkeypatch, _PUBLIC_URL)
    with caplog.at_level(logging.WARNING, logger=ocr_module.__name__):
        assert ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF) == ""
    assert ocr_calls == []
    assert "source_class_refused" in caplog.text and "KNOWLEDGE_OCR_BASE_URL" in caplog.text
    assert ocr_module.get_ocr_backend("p-open").ocr("scan.pdf", _PDF) == "page text"
    assert ocr_calls == [(_PUBLIC_URL, "glm-ocr", "legacy-key")]


def test_ocr_posts_to_the_ready_registry_row(registry, ocr_calls, monkeypatch):
    monkeypatch.setenv("GATEWAY_LITELLM_SERVICE_KEY", "site-key")
    _row(registry, "p-sens", "j-vlm", model="vlm-x", model_type="vlm")
    _row(registry, "p-sens", "j-ocr", model="ocr-x", model_type="ocr", served_model_name="ocr")
    _row(registry, "p-sens", "j-llm", model="gpt-x", model_type="llm")
    backend = ocr_module.get_ocr_backend("p-sens")
    assert backend.ocr("scan.pdf", _PDF) == "page text"
    assert ocr_calls == [("http://j-ocr.host:4000/v1", "ocr", "site-key")]
    assert backend.name == "litellm:ocr"


def test_ocr_model_setting_names_the_registry_row(registry, ocr_calls, monkeypatch):
    _row(registry, "p-sens", "j-ocr", model="ocr-x", model_type="ocr")
    _row(registry, "p-sens", "j-vlm", model="vlm-x", model_type="vlm")
    monkeypatch.setenv("KNOWLEDGE_OCR_MODEL", "vlm-x")
    ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF)
    assert [call[:2] for call in ocr_calls] == [("http://j-vlm.host:4000/v1", "vlm-x")]


def test_ocr_registry_public_row_is_refused_for_a_sensitive_project(
    registry, ocr_calls, caplog
):
    _row(registry, "p-sens", "j-pub", model="ocr-x", model_type="ocr", locality="public")
    _row(registry, "p-open", "j-open", model="ocr-x", model_type="ocr", locality="public")
    with caplog.at_level(logging.WARNING, logger=ocr_module.__name__):
        assert ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF) == ""
    assert ocr_calls == [] and "source_class_refused" in caplog.text
    assert ocr_module.get_ocr_backend("p-open").ocr("scan.pdf", _PDF) == "page text"
    assert [call[0] for call in ocr_calls] == ["http://j-open.host:4000/v1"]


def test_ocr_without_a_backend_says_so_and_keeps_the_bytes(registry, ocr_calls, caplog):
    with caplog.at_level(logging.WARNING, logger=ocr_module.__name__):
        assert ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF) == ""
    assert "no READY ocr or vlm endpoint-registry row" in caplog.text


def test_ocr_stays_off_without_the_switch(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_OCR_ENABLED", raising=False)
    assert ocr_module.get_ocr_backend("p-sens") is None


# ── the project's provider list (ADR-135 D-6) at the gated call sites ─────


def _listed_row(reg, job, model="gpt-x", host=_LISTED, **meta):
    """A public row dialled at ``host`` (the provider list matches the row's
    own host)."""
    reg.register("p-sens", model, job, host, 443, metadata={"locality": "public", **meta})
    reg.mark_ready(job)


@pytest.mark.parametrize("module", [batch_infer, model_eval])
def test_job_picker_admits_a_listed_provider_host_only(registry, providers, classes, module):
    _listed_row(registry, "j-listed")
    assert module._resolve_ready_endpoint("p-sens", "gpt-x").job_id == "j-listed"
    assert providers == [(classes, "p-sens")]
    _listed_row(registry, "j-other", model="gpt-y", host="api.other-provider.example")
    with pytest.raises(registry_route.RegistryRouteRefused):
        module._resolve_ready_endpoint("p-sens", "gpt-y")


def test_vision_pick_admits_a_listed_provider_host_only(registry, providers, classes):
    _listed_row(registry, "j-listed", model="sam3", model_type="vision")
    assert vision_api._resolve_endpoint(registry, "p-sens").job_id == "j-listed"
    assert providers == [(classes, "p-sens")]
    _listed_row(
        registry, "j-other", model="sam4", model_type="vision", host="api.other-provider.example"
    )
    with pytest.raises(HTTPException) as caught:
        vision_api._resolve_endpoint(registry, "p-sens", endpoint_id="j-other")
    assert "source_class_refused" in caught.value.detail


def test_active_discovery_shows_a_listed_provider_host_only(registry, providers, monkeypatch):
    _listed_row(registry, "j-listed")
    _listed_row(registry, "j-other", model="gpt-y", host="api.other-provider.example")
    assert _active(registry, monkeypatch, "p-sens") == ["j-listed"]
    assert _active(registry, monkeypatch, "p-sens", model="gpt-x") == ["j-listed"]
    assert _active(registry, monkeypatch, "p-sens", model="gpt-y") == []
    assert {project for _pool, project in providers} == {"p-sens"}


def test_ocr_registry_row_admits_a_listed_provider_host_only(registry, providers, ocr_calls):
    _listed_row(registry, "j-listed", model="ocr-x", model_type="ocr")
    assert ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF) == "page text"
    assert [call[0] for call in ocr_calls] == [f"http://{_LISTED}:443/v1"]
    registry.remove("j-listed")
    _listed_row(registry, "j-other", model="ocr-x", model_type="ocr", host="api.other.example")
    ocr_calls.clear()
    assert ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF) == ""
    assert ocr_calls == []


def test_a_setting_url_stays_refused_whatever_the_provider_list_says(
    registry, providers, ocr_calls, monkeypatch
):
    """The list is the project's statement about its own sources (ADR-135
    D-6). A site setting is the operator's, shared by every project: its
    public host is not admitted by one project's list."""
    listed = f"https://{_LISTED}/v1"
    monkeypatch.setenv("UMRS_AGENT_LITELLM_URL", listed)
    with pytest.raises(registry_route.RegistryRouteRefused):
        registry_route.agent_url_exception("p-sens")
    assert ka._extract_chat_endpoint("p-sens") is None
    _legacy(monkeypatch, listed)
    assert ocr_module.get_ocr_backend("p-sens").ocr("scan.pdf", _PDF) == ""
    assert ocr_calls == []
