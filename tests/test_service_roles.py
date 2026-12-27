"""Hermetic tests for site-mapped knowledge service roles (D-63/S-W5a)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from test_infer_proxy import _FakePool
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge import ocr as ocr_module
from umrs.knowledge import service_roles
from umrs.shared import endpoint_locality


@pytest.fixture(autouse=True)
def registered_project(monkeypatch):
    """The default project in these route tests is registered and non-sensitive."""
    pool = _FakePool({"p": "non_sensitive"})
    monkeypatch.setattr(endpoint_locality, "_default_pool", lambda: pool)


def _site(monkeypatch: pytest.MonkeyPatch, mapping: dict | None) -> None:
    extra = {} if mapping is None else {"service_roles": mapping}
    monkeypatch.setattr(service_roles, "load_site_config", lambda: SimpleNamespace(extra=extra))


def _row(model: str, url: str, *, model_type: str = "llm", access: str = "private"):
    return SimpleNamespace(
        project_id="p",
        model=model,
        litellm_url=url,
        metadata={
            "model_type": model_type,
            "access": access,
            "locality": "public" if access == "public_passthrough" else "private",
        },
    )


def _registry_rows(monkeypatch: pytest.MonkeyPatch, rows: list) -> None:
    monkeypatch.setattr("umrs.orchestrator.registry_route.registry_rows", lambda *_a, **_k: rows)


def _aliases(monkeypatch: pytest.MonkeyPatch, aliases: dict[str, list[str]]) -> None:
    monkeypatch.setattr(
        "umrs.orchestrator.provision_roster.role_alias_models",
        lambda alias: list(aliases.get(alias, [])),
    )


def test_extraction_uses_mapped_roles_in_declared_order(monkeypatch):
    _site(monkeypatch, {"knowledge_extraction": ["svc-decision", "svc-fast"]})
    _aliases(
        monkeypatch,
        {"svc-decision": ["front-decision"], "svc-fast": ["front-fast"]},
    )
    _registry_rows(
        monkeypatch,
        [_row("front-fast", "http://fast.test"), _row("front-decision", "http://decision.test")],
    )

    rows = service_roles.resolve_service_role_candidates("p", "knowledge_extraction", role="chat")
    assert [row.model for row in rows] == ["front-decision", "front-fast"]
    assert ka._extract_chat_endpoint("p") == ("http://decision.test", "front-decision")


def test_ocr_uses_its_mapped_role(monkeypatch):
    _site(monkeypatch, {"knowledge_ocr": ["svc-vlm", "svc-ocr"]})
    _aliases(monkeypatch, {"svc-vlm": ["front-vlm"], "svc-ocr": ["front-ocr"]})
    _registry_rows(
        monkeypatch,
        [
            _row("front-ocr", "http://ocr.test", model_type="ocr"),
            _row("front-vlm", "http://vlm.test", model_type="vlm"),
        ],
    )

    assert ocr_module.RoutedOCRBackend("p")._target() == (
        "http://vlm.test/v1",
        "front-vlm",
        None,
    )


def test_ocr_model_override_prefers_ocr_row_when_a_map_is_configured(monkeypatch):
    _site(monkeypatch, {"knowledge_ocr": ["svc-vlm", "svc-ocr"]})
    _aliases(monkeypatch, {"svc-ocr": ["front-vlm", "front-ocr"]})
    _registry_rows(
        monkeypatch,
        [
            _row("front-vlm", "http://vlm.test", model_type="vlm"),
            _row("front-ocr", "http://ocr.test", model_type="ocr"),
        ],
    )
    monkeypatch.delenv("KNOWLEDGE_OCR_BASE_URL", raising=False)
    monkeypatch.setenv("KNOWLEDGE_OCR_MODEL", "svc-ocr")

    assert ocr_module.RoutedOCRBackend("p")._target() == (
        "http://ocr.test/v1",
        "front-ocr",
        None,
    )


@pytest.mark.parametrize("stage", ["knowledge_extraction", "knowledge_ocr"])
def test_an_absent_mapped_role_is_a_skip_not_an_unrelated_fallback(monkeypatch, stage, caplog):
    _site(monkeypatch, {stage: ["svc-missing"]})
    _aliases(monkeypatch, {})
    _registry_rows(
        monkeypatch,
        [
            _row(
                "unrelated",
                "http://other.test",
                model_type="ocr" if stage == "knowledge_ocr" else "llm",
            )
        ],
    )

    if stage == "knowledge_extraction":
        assert ka._extract_chat_endpoint("p") is None
    else:
        caplog.set_level("WARNING")
        assert ocr_module.RoutedOCRBackend("p").ocr("scan.pdf", b"%PDF") == ""
        assert "no READY ocr or vlm" in caplog.text


def test_ocr_explicit_backend_override_still_wins_over_the_map(monkeypatch):
    _site(monkeypatch, {"knowledge_ocr": ["svc-ocr"]})
    monkeypatch.setenv("KNOWLEDGE_OCR_BASE_URL", "http://override.test/v1")
    monkeypatch.setenv("KNOWLEDGE_OCR_MODEL", "explicit-ocr")
    monkeypatch.setenv("KNOWLEDGE_OCR_API_KEY", "test-key")
    monkeypatch.setattr(
        "umrs.orchestrator.registry_route.resolve_candidates",
        lambda *_a, **_k: pytest.fail("an explicit OCR backend must not query the registry"),
    )

    assert ocr_module.RoutedOCRBackend("p")._target() == (
        "http://override.test/v1",
        "explicit-ocr",
        "test-key",
    )


def test_a_site_mapping_does_not_enable_ocr(monkeypatch):
    _site(monkeypatch, {"knowledge_ocr": ["svc-ocr"]})
    monkeypatch.delenv("KNOWLEDGE_OCR_ENABLED", raising=False)
    assert ocr_module.get_ocr_backend("p") is None


@pytest.mark.parametrize("stage", ["knowledge_extraction", "knowledge_ocr"])
def test_sensitive_project_cannot_use_a_mapped_public_row(monkeypatch, stage, caplog):
    model_type = "ocr" if stage == "knowledge_ocr" else "llm"
    _site(monkeypatch, {stage: ["public-model"]})
    _registry_rows(
        monkeypatch,
        [
            _row(
                "public-model",
                "http://public.test",
                model_type=model_type,
                access="public_passthrough",
            )
        ],
    )
    monkeypatch.setattr(
        "umrs.shared.endpoint_locality.project_data_class",
        lambda *_a, **_k: "sensitive",
    )
    monkeypatch.setattr(
        "umrs.shared.endpoint_locality.project_allows_host",
        lambda *_a, **_k: False,
    )

    if stage == "knowledge_extraction":
        assert ka._extract_chat_endpoint("p-sens") is None
    else:
        caplog.set_level("WARNING")
        assert ocr_module.RoutedOCRBackend("p-sens").ocr("scan.pdf", b"%PDF") == ""
        assert "source_class_refused" in caplog.text
