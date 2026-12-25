"""OCR of one scanned PDF for the durable ingest chain (ADR-106 amendment of
2026-11-24, slice S-W5b).

``require_backend`` finds the project's OCR model through the gated seam
(:mod:`umrs.knowledge.ocr`), ``transcribe`` renders the pages and reads them.
The job side (which PDF, where the text goes) is
:mod:`umrs.jobs.knowledge_ocr_chain`.

Two outcomes that are not a text: :class:`OcrSkipped` (trying again changes
nothing: no model, a refused model, a PDF that cannot be rendered, no text on
the pages) and :class:`OcrFailed` (the job retries: the model did not answer).

Pages are rendered in a child process (``python -m umrs.knowledge.ocr_stage``)
with a memory limit and a timeout: pdfium is native code that is not
thread-safe, and the PDF is untrusted. The child gets no server environment.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STAGE = "knowledge_ocr"
#: Pages of one document that are read; the rest is named in the job result.
MAX_OCR_PAGES = 50
#: Seconds one document may hold its job (the scheduler waits for it, as for
#: an understand job's extraction budget). The first page is always tried.
OCR_BUDGET_S = 300.0

_RENDER_TIMEOUT_S = 120.0
_RENDER_MEMORY_BYTES = 2 << 30
_RENDER_DPI = 150
_RENDER_MAX_SIDE_PX = 2200
_NO_RENDERER_EXIT = 3


class OcrSkipped(Exception):
    """OCR did not run or gave nothing, and a retry would not change that."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


class OcrFailed(RuntimeError):
    """OCR failed for a reason that can pass: the job retries."""


@dataclass(frozen=True)
class OcrText:
    """What was read: ``pages`` are the page numbers that gave text."""

    text: str
    model: str
    pages: tuple[int, ...]
    pages_read: int
    pages_total: int

    @property
    def is_partial(self) -> bool:
        return self.pages_read < self.pages_total


def role_names() -> str:
    """The roles the site maps to this stage, else the stage's own name."""
    from .service_roles import configured_roles

    return ", ".join(configured_roles(STAGE) or (STAGE,))


def require_backend(project_id: str) -> Any:
    """The project's admitted OCR backend, or :class:`OcrSkipped` by name.
    A sensitive project is never given a public one."""
    from umrs.orchestrator.registry_route import RegistryRouteRefused

    from .ocr import RoutedOCRBackend

    try:
        return RoutedOCRBackend(project_id).backend()
    except RegistryRouteRefused as exc:
        logger.warning("OCR refused: %s", exc)
        raise OcrSkipped(
            exc.reason,
            "scanned PDF not read: this project is sensitive and the only OCR "
            "model available is outside the site, so the document was not sent. "
            "Upload a PDF with a text layer, or ask the site for an OCR model "
            f"of its own (role {role_names()}).",
        ) from exc
    except LookupError as exc:
        logger.info("OCR has no model: %s", exc)
        raise OcrSkipped(
            "role_unavailable",
            "scanned PDF not read: no text can be extracted from it, and no OCR model "
            f"serves this project (role {role_names()}). Upload a PDF with a "
            "text layer, or upload this one again once the site serves an OCR "
            "model.",
        ) from exc


def transcribe(pdf: Path, workdir: Path, backend: Any) -> OcrText:
    """The text of ``pdf``, one ``## Page n`` section for each page with text."""
    images, total = render_pages(pdf, workdir, MAX_OCR_PAGES)
    stop = time.monotonic() + OCR_BUDGET_S
    sections: dict[int, str] = {}
    read = 0
    for number, image in enumerate(images, 1):
        if read and time.monotonic() > stop:
            break
        text = _page_text(backend, number, image)
        read = number
        if text:
            sections[number] = f"## Page {number}\n\n{text}"
    if not sections:
        raise OcrSkipped(
            "no_text", f"scanned PDF: OCR read {read} of {total} page(s) and found no text"
        )
    return OcrText("\n\n".join(sections.values()), backend.model, tuple(sections), read, total)


def _page_text(backend: Any, number: int, image: Path) -> str:
    try:
        text = str(backend.transcribe_page(image.read_bytes()))
    except (OSError, http.client.HTTPException, LookupError, TypeError, ValueError) as exc:
        raise OcrFailed(f"OCR of page {number} failed: {exc or type(exc).__name__}") from exc
    # NUL bytes would make the stored text "binary"; a lone surrogate has no UTF-8.
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8").strip()


def render_pages(pdf: Path, workdir: Path, limit: int) -> tuple[list[Path], int]:
    """``(the PNGs of the first limit pages, the PDF's page count)``."""
    command = [sys.executable, "-m", __name__, str(pdf), str(workdir), str(limit)]
    env = {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    env.update({k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ})
    try:
        done = subprocess.run(  # noqa: S603 — this interpreter, our own module
            command, env=env, capture_output=True, timeout=_RENDER_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OcrFailed(f"the PDF's pages were not rendered: {type(exc).__name__}") from exc
    if done.returncode == _NO_RENDERER_EXIT:
        raise OcrFailed("this server cannot render PDF pages (pypdfium2 is not installed)")
    if done.returncode:
        logger.warning("PDF rendering failed: %s", done.stderr[-500:].decode(errors="replace"))
        raise OcrSkipped(
            "not_renderable",
            "PDF not read: it has no text that can be extracted and its pages "
            "cannot be rendered (damaged or password-protected?)",
        )
    total = int(json.loads(done.stdout)["pages"])
    return [_page_file(workdir, n) for n in range(1, min(total, limit) + 1)], total


def _page_file(workdir: Path, number: int) -> Path:
    return workdir / f"page-{number}.png"


def _render_main(pdf: str, workdir: str, limit: str) -> int:
    """The child process: write the PNGs, print the page count."""
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (_RENDER_MEMORY_BYTES, _RENDER_MEMORY_BYTES))
    try:
        import pypdfium2
    except ImportError:
        return _NO_RENDERER_EXIT
    document = pypdfium2.PdfDocument(pdf)
    total = len(document)
    for index in range(min(total, int(limit))):
        page = document[index]
        side = max(*page.get_size(), 1.0)
        scale = min(_RENDER_DPI / 72, _RENDER_MAX_SIDE_PX / side)
        page.render(scale=scale).to_pil().save(_page_file(Path(workdir), index + 1))
        page.close()
    print(json.dumps({"pages": total}))
    return 0


if __name__ == "__main__":
    sys.exit(_render_main(*sys.argv[1:4]))
