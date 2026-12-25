"""OCR of one scanned PDF for the durable ingest chain (ADR-106 amendment of
2026-11-24, slice S-W5b).

``require_backend`` finds the project's OCR model through the gated seam
(:mod:`umrs.knowledge.ocr`), ``transcribe`` renders the pages and reads them.
The job side (which PDF, where the text goes) is
:mod:`umrs.jobs.knowledge_ocr_chain`.

Two outcomes that are not a text: :class:`OcrSkipped` (trying again changes
nothing: no model, a refused model, no PDF renderer, a PDF that cannot be
rendered, no text on the pages) and :class:`OcrFailed` (the job retries: the model did not answer).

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
from importlib.util import find_spec
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

STAGE = "knowledge_ocr"
#: The ingest source the understand job queues for one scanned PDF; a client
#: may not submit it (``session_turns.client_spec_refusal``).
SOURCE_KIND = "scanned_pdf"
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
_SECTION_BREAK = "\n\n"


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
    """What was read. ``pages`` gave text, each from its ``page_starts``
    offset; ``pages_unrendered`` were never seen by the model; ``stopped_by``
    says why ``pages_read`` is short of ``pages_total`` (else empty)."""

    text: str
    model: str
    pages: tuple[int, ...]
    page_starts: tuple[int, ...]
    pages_unrendered: tuple[int, ...]
    pages_read: int
    pages_total: int
    stopped_by: str = ""


def role_names() -> str:
    """The roles the site maps to this stage, else the stage's own name."""
    from .service_roles import configured_roles

    return ", ".join(configured_roles(STAGE) or (STAGE,))


def require_backend(project_id: str) -> Any:
    """The project's admitted OCR backend, or :class:`OcrSkipped` by name.
    A sensitive project is never given a public one; a project whose class
    cannot be read raises :class:`OcrFailed`, so the job tries again."""
    from umrs.orchestrator.registry_route import RegistryRouteRefused
    from umrs.shared.endpoint_locality import SOURCE_CLASS_REFUSED

    from .ocr import RoutedOCRBackend

    try:
        backend = RoutedOCRBackend(project_id).backend()
    except RegistryRouteRefused as exc:
        logger.warning("OCR refused: %s", exc)
        if exc.reason != SOURCE_CLASS_REFUSED:
            raise OcrFailed(f"scanned PDF not read: {exc}") from exc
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
    if not _can_render():
        raise _no_renderer()
    return backend


def _can_render() -> bool:
    return find_spec("pypdfium2") is not None


def _no_renderer() -> OcrSkipped:
    logger.warning("OCR cannot run: pypdfium2 is not installed on this server")
    return OcrSkipped(
        "no_renderer",
        "scanned PDF not read: this server cannot turn PDF pages into images "
        "(the Python package pypdfium2 is not installed). Upload a PDF with a "
        "text layer, or ask the site to install the package.",
    )


def transcribe(pdf: Path, workdir: Path, backend: Any) -> OcrText:
    """The text of ``pdf``, one ``## Page n`` section for each page with text."""
    images, total = render_pages(pdf, workdir, MAX_OCR_PAGES)
    stop = time.monotonic() + OCR_BUDGET_S
    sections: dict[int, str] = {}
    unrendered: list[int] = []
    asked = False
    read, stopped_by = 0, "page_cap" if total > MAX_OCR_PAGES else ""
    for number in range(1, min(total, MAX_OCR_PAGES) + 1):
        if number not in images:
            unrendered.append(number)
        elif asked and time.monotonic() > stop:
            stopped_by = "time_budget"
            break
        else:
            asked = True
            text = _page_text(backend, number, images[number])
            if text:
                sections[number] = f"## Page {number}\n\n{text}"
        read = number
    if not sections:
        raise OcrSkipped("no_text", _no_text_reason(read, total, unrendered))
    text, starts = _joined(list(sections.values()))
    return OcrText(
        text, backend.model, tuple(sections), starts, tuple(unrendered), read, total, stopped_by
    )


def _no_text_reason(read: int, total: int, unrendered: list[int]) -> str:
    reason = f"scanned PDF: OCR read {read} of {total} page(s) and found no text"
    if unrendered:
        reason += f"; {page_list(unrendered)} could not be rendered"
    return reason


def _joined(sections: list[str]) -> tuple[str, tuple[int, ...]]:
    """The whole text and the offset where each section starts."""
    starts, at = [], 0
    for section in sections:
        starts.append(at)
        at += len(section) + len(_SECTION_BREAK)
    return _SECTION_BREAK.join(sections), tuple(starts)


def page_list(numbers: Any) -> str:
    """``page 2`` or ``pages 2, 7``."""
    listed = ", ".join(str(number) for number in numbers)
    return f"page {listed}" if len(numbers) == 1 else f"pages {listed}"


def _page_text(backend: Any, number: int, image: Path) -> str:
    try:
        text = str(backend.transcribe_page(image.read_bytes()))
    except (OSError, http.client.HTTPException, LookupError, TypeError, ValueError) as exc:
        raise OcrFailed(f"OCR of page {number} failed: {exc or type(exc).__name__}") from exc
    # NUL bytes would make the stored text "binary"; a lone surrogate has no UTF-8.
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8").strip()


def render_pages(pdf: Path, workdir: Path, limit: int) -> tuple[dict[int, Path], int]:
    """``({page number: PNG}, the PDF's page count)`` for the first ``limit``
    pages; a page that cannot be rendered is not in the dict."""
    done = _run_renderer(pdf, workdir, limit)
    if done.returncode == _NO_RENDERER_EXIT:
        raise _no_renderer()
    if done.stderr:
        logger.warning("PDF rendering: %s", done.stderr[-500:].decode(errors="replace"))
    told = json.loads(done.stdout) if done.returncode == 0 else {}
    if not told or (told["pages"] and not told["rendered"]):
        raise OcrSkipped(
            "not_renderable",
            "PDF not read: it has no text that can be extracted and its pages "
            "cannot be rendered (damaged or password-protected?)",
        )
    return {n: _page_file(workdir, n) for n in told["rendered"]}, int(told["pages"])


def _run_renderer(pdf: Path, workdir: Path, limit: int) -> subprocess.CompletedProcess[bytes]:
    command = [sys.executable, "-m", __name__, str(pdf), str(workdir), str(limit)]
    env = {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    env.update({k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ})
    try:
        return subprocess.run(
            command, env=env, capture_output=True, timeout=_RENDER_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OcrFailed(f"the PDF's pages were not rendered: {type(exc).__name__}") from exc


def _page_file(workdir: Path, number: int) -> Path:
    return workdir / f"page-{number}.png"


def _render_main(pdf: str, workdir: str, limit: str) -> int:
    """The child process: write the PNGs, print which pages they are."""
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (_RENDER_MEMORY_BYTES, _RENDER_MEMORY_BYTES))
    try:
        import pypdfium2
    except ImportError:
        return _NO_RENDERER_EXIT
    document = pypdfium2.PdfDocument(pdf)
    total = len(document)
    numbers = range(1, min(total, int(limit)) + 1)
    rendered = [n for n in numbers if _render_page(document, n, _page_file(Path(workdir), n))]
    print(json.dumps({"pages": total, "rendered": rendered}))
    return 0


def _render_page(document: Any, number: int, target: Path) -> bool:
    """False for a page that cannot be rendered: the others are still read."""
    try:
        page = document[number - 1]
        side = max(*page.get_size(), 1.0)
        scale = min(_RENDER_DPI / 72, _RENDER_MAX_SIDE_PX / side)
        page.render(scale=scale).to_pil().save(target)
        page.close()
    except Exception as exc:  # noqa: BLE001 — one damaged page of an untrusted PDF
        print(f"page {number} not rendered: {exc}", file=sys.stderr)
        return False
    return True


if __name__ == "__main__":
    sys.exit(_render_main(*sys.argv[1:4]))
