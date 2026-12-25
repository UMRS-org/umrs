"""Optional OCR fallback for scanned binary documents (Phase 2).

The knowledge extraction pipeline (:func:`extract.resolve_extraction_content`)
uses ``pypdf`` / ``python-pptx`` to pull embedded text out of PDF/PPTX bytes.
A *scanned* document has no embedded text layer, so that path yields an empty
string and the artifact contributes nothing to the knowledge graph. This module
provides an **opt-in** OCR fallback for exactly that case.

The durable ingest chain does not use this fallback or its switch: it calls
the same routed backend through :mod:`umrs.knowledge.ocr_stage`.

Invariants
----------
* OCR is **disabled by default**. It only activates when
  ``KNOWLEDGE_OCR_ENABLED`` is truthy in the environment.
* When enabled, the backend comes from the one gated model seam (gap D-63,
  slice S-D63-2, 2026-12-24), resolved per document so a row that turns
  READY later is used without a restart:

  - no ``KNOWLEDGE_OCR_BASE_URL``: the project's READY ``ocr`` or ``vlm``
    endpoint-registry row, through ``registry_route.resolve_candidates`` and
    the optional ``extra.service_roles.knowledge_ocr`` role order;
    ``KNOWLEDGE_OCR_MODEL``, when set, names the row's model;
  - ``KNOWLEDGE_OCR_BASE_URL`` and ``KNOWLEDGE_OCR_MODEL`` (the settings
    every deployment used before): still honoured, as a deprecated
    compatibility input whose URL passes the same ADR-062 class gate
    (``registry_route.gated_setting_url``).

  A sensitive project is refused a public backend on either path; the
  refusal is logged by name (``source_class_refused``) with its remedy and
  the document keeps its bytes.
* The fallback is best-effort: any failure (missing rasterizer, network error,
  disabled backend) leaves the original bytes untouched — extraction degrades
  gracefully to "no text" rather than raising.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol, runtime_checkable

from .extract import _is_binary_document_bytes, resolve_extraction_content

logger = logging.getLogger(__name__)

DEFAULT_OCR_PROMPT = (
    "Transcribe all text visible in this document page exactly. "
    "Preserve reading order. Output only the transcribed text."
)


@runtime_checkable
class OCRBackend(Protocol):
    """Renders scanned document bytes to plain text."""

    name: str

    def ocr(self, filename: str, content: bytes) -> str:
        """Return transcribed text for *content*, or ``""`` on failure."""
        ...


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _pdf_to_page_images(content: bytes) -> list[bytes]:
    """The PDF's first pages as PNG bytes (``ocr_stage.render_pages``).

    Returns an empty list when they cannot be rendered — the caller then
    skips OCR gracefully.
    """
    from .ocr_stage import MAX_OCR_PAGES, OcrFailed, OcrSkipped, render_pages

    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "scan.pdf"
        pdf.write_bytes(content)
        try:
            images, total = render_pages(pdf, Path(tmp), MAX_OCR_PAGES)
        except (OcrFailed, OcrSkipped) as exc:
            logger.warning("PDF rasterization failed: %s", exc)
            return []
        if total > len(images):
            logger.warning("OCR reads the first %d of %d pages", len(images), total)
        return [image.read_bytes() for image in images.values()]


class LiteLLMOCRBackend:
    """OCR backend that calls a vision model over a platform-internal LiteLLM.

    The endpoint is OpenAI chat-completions compatible. Only PDF input is
    supported (rasterized to page images); other binary types return ``""``.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        prompt: str = DEFAULT_OCR_PROMPT,
        timeout: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._prompt = prompt
        self._timeout = timeout
        self.model = model
        self.name = f"litellm:{model}"

    def transcribe_page(self, image_png: bytes) -> str:
        """The text of one page image; a failed call raises."""
        return self._transcribe_image(image_png)

    def _transcribe_image(self, image_png: bytes) -> str:
        data_uri = "data:image/png;base64," + base64.b64encode(image_png).decode(
            "ascii"
        )
        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "temperature": 0.0,
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"] or ""

    def ocr(self, filename: str, content: bytes) -> str:
        if not content.startswith(b"%PDF"):
            logger.debug("OCR backend only supports PDF input; skipping %s", filename)
            return ""
        images = _pdf_to_page_images(content)
        if not images:
            return ""
        pages: list[str] = []
        for image in images:
            try:
                pages.append(self._transcribe_image(image))
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
                logger.warning("OCR transcription failed for %s: %s", filename, exc)
                return ""
        return "\n\n".join(p for p in pages if p.strip())


def _legacy_target(project_id: str) -> tuple[str, str, str | None] | None:
    """(base_url, model, api_key) from the deprecated ``KNOWLEDGE_OCR_*``
    settings, gated; None when no base URL is set."""
    from umrs.orchestrator import registry_route

    base_url = os.environ.get("KNOWLEDGE_OCR_BASE_URL", "").strip()
    model = os.environ.get("KNOWLEDGE_OCR_MODEL", "").strip()
    if not base_url:
        return None
    if not model:
        raise LookupError("KNOWLEDGE_OCR_BASE_URL is set but KNOWLEDGE_OCR_MODEL is not")
    url = registry_route.gated_setting_url(project_id, "KNOWLEDGE_OCR_BASE_URL", base_url)
    return url, model, os.environ.get("KNOWLEDGE_OCR_API_KEY") or None


def _registry_target(project_id: str) -> tuple[str, str, str | None]:
    """(base_url, model, api_key) of the project's admitted OCR row."""
    from umrs.knowledge import llm_chat
    from umrs.knowledge.service_roles import (
        configured_roles,
        resolve_service_role_candidates,
    )
    from umrs.orchestrator import registry_route

    wanted = os.environ.get("KNOWLEDGE_OCR_MODEL", "").strip()
    if wanted:
        rows = registry_route.resolve_candidates(project_id, wanted, role="ocr")
    else:
        rows = resolve_service_role_candidates(
            project_id, "knowledge_ocr", role="ocr"
        )
    if not rows:
        raise LookupError(
            "no READY ocr or vlm endpoint-registry row"
            + (f" serving {wanted!r}" if wanted else "")
            + f" for project {project_id!r}"
        )
    # A mapped order is authoritative only without an explicit model override;
    # the legacy override/default path prefers dedicated OCR.
    mapped = not wanted and configured_roles("knowledge_ocr") is not None
    row = (
        rows[0]
        if mapped
        else min(rows, key=lambda r: (r.metadata or {}).get("model_type") != "ocr")
    )
    base_url = f"{str(row.litellm_url).rstrip('/')}/v1"
    return base_url, registry_route.served_name(row), llm_chat.resolve_service_key()


class RoutedOCRBackend:
    """The OCR backend of one project, resolved through the gated model seam
    for each document (see the module docstring)."""

    def __init__(self, project_id: str) -> None:
        self._project_id = project_id
        self.name = "litellm:unresolved"

    def _target(self) -> tuple[str, str, str | None]:
        return _legacy_target(self._project_id) or _registry_target(self._project_id)

    def backend(self) -> LiteLLMOCRBackend:
        """The admitted backend; raises ``LookupError`` when nothing serves
        OCR here, ``RegistryRouteRefused`` when the project's class admits none."""
        base_url, model, api_key = self._target()
        return LiteLLMOCRBackend(base_url=base_url, model=model, api_key=api_key)

    def ocr(self, filename: str, content: bytes) -> str:
        from umrs.orchestrator.registry_route import RegistryRouteRefused

        try:
            backend = self.backend()
        except (LookupError, RegistryRouteRefused) as exc:  # best-effort: never raises
            logger.warning("OCR skipped for %s: %s", filename, exc)
            return ""
        self.name = backend.name
        return backend.ocr(filename, content)


def get_ocr_backend(project_id: str = "") -> OCRBackend | None:
    """The project's OCR backend, or ``None`` when OCR is disabled.

    OCR stays off unless ``KNOWLEDGE_OCR_ENABLED`` is truthy. The backend is
    picked per document, through the gated model seam.
    """
    if not _truthy(os.environ.get("KNOWLEDGE_OCR_ENABLED")):
        return None
    return RoutedOCRBackend(project_id)


def resolve_content_with_ocr(
    filename: str,
    content: bytes,
    backend: OCRBackend | None,
) -> tuple[bytes, str | None]:
    """Resolve document bytes to text, using OCR only when normal extraction fails.

    Returns ``(resolved_bytes, ocr_engine)`` where ``ocr_engine`` is the backend
    name when OCR produced the text, else ``None``. Non-binary content and
    documents with an embedded text layer never trigger OCR.
    """
    resolved = resolve_extraction_content(filename, content)
    if resolved is not content:
        # Embedded text layer was successfully extracted.
        return resolved, None
    if backend is None or not _is_binary_document_bytes(filename, content):
        return content, None
    text = backend.ocr(filename, content)
    if text.strip():
        return text.encode("utf-8"), backend.name
    return content, None
