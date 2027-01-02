"""Bounded PDF figure candidates, admitted without decoding image data.

The scanner complements PDF text extraction: it neither renders pages nor
replaces the text/page-tag path in :mod:`umrs.data_catalog.extract`.  Only
pypdf's public page-image metadata and indirect stream dictionary are read.
In particular, pypdf 7.4 resolves image streams without their ``/Length``
entry; those images are skipped as unbounded rather than decoded to measure
them.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MAX_CANDIDATES = 32
DEFAULT_MAX_ENCODED_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 32 * 1024 * 1024

_SUPPORTED_FILTERS = frozenset(
    {
        "/ASCII85Decode",
        "/ASCIIHexDecode",
        "/CCITTFaxDecode",
        "/DCTDecode",
        "/FlateDecode",
        "/JPXDecode",
        "/LZWDecode",
        "/RunLengthDecode",
    }
)


@dataclass(frozen=True)
class PdfFigureCandidate:
    """An image handle whose declared encoded stream fits the bounds."""

    page_number: int
    image_index: int
    name: str
    width: int
    height: int
    declared_bytes: int
    source_sha256: str
    image: Any = field(compare=False, repr=False)


@dataclass(frozen=True)
class PdfFigureSkip:
    """A deterministic, non-fatal rejection at a stable page/image location."""

    page_number: int
    image_index: int
    name: str
    reason: str
    source_sha256: str
    detail: str = ""


@dataclass(frozen=True)
class PdfFigureScanResult:
    """Pre-decode candidates and skips in source page/index order."""

    candidates: tuple[PdfFigureCandidate, ...]
    skips: tuple[PdfFigureSkip, ...]
    source_sha256: str
    truncated: bool


@dataclass
class _ScanState:
    source_sha256: str
    max_candidates: int
    max_encoded_bytes: int
    max_total_bytes: int
    candidates: list[PdfFigureCandidate] = field(default_factory=list)
    skips: list[PdfFigureSkip] = field(default_factory=list)
    seen: int = 0
    total_bytes: int = 0
    truncated: bool = False
    stopped: bool = False


def scan_pdf_figure_candidates(
    pdf_bytes: bytes,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_encoded_bytes: int = DEFAULT_MAX_ENCODED_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> PdfFigureScanResult:
    """Return bounded image handles without accessing decodable image data.

    ``max_candidates`` counts every page image, including rejected ones.  At
    the limit, the next image is named from its page key and the scan stops
    before retrieving its handle.  ``max_encoded_bytes`` and
    ``max_total_bytes`` are checked against declared ``/Length`` values
    before any decode can occur.
    """
    _validate_limit(max_candidates, "max_candidates")
    _validate_limit(max_encoded_bytes, "max_encoded_bytes")
    _validate_limit(max_total_bytes, "max_total_bytes")
    state = _ScanState(
        hashlib.sha256(pdf_bytes).hexdigest(),
        max_candidates,
        max_encoded_bytes,
        max_total_bytes,
    )
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page_number, page in enumerate(reader.pages, start=1):
            if state.stopped:
                break
            _scan_page(page, page_number, state)
    except Exception as exc:  # noqa: BLE001 - malformed PDFs are skippable
        _skip(state, 0, 0, "<pdf>", "malformed_pdf", _stable_detail(exc))
    return PdfFigureScanResult(
        tuple(state.candidates),
        tuple(state.skips),
        state.source_sha256,
        state.truncated,
    )


def _scan_page(page: Any, page_number: int, state: _ScanState) -> None:
    try:
        images = page.images
        keys = list(images.keys())
    except Exception as exc:  # noqa: BLE001 - malformed resources are skippable
        _skip(state, page_number, 0, "<page>", "malformed_page", _stable_detail(exc))
        return
    for image_index, key in enumerate(keys):
        name = _image_key_name(key)
        if state.seen >= state.max_candidates:
            state.truncated = True
            state.stopped = True
            _skip(
                state,
                page_number,
                image_index,
                name,
                "image_count_limit",
                f"limit {state.max_candidates}",
            )
            return
        state.seen += 1
        if _is_inline_image_key(key):
            # Inline images have no indirect stream; pypdf decodes them while
            # constructing their ImageFile, so do not retrieve the handle.
            _skip(
                state,
                page_number,
                image_index,
                name,
                "missing_length",
                "inline image has no indirect stream",
            )
            continue
        try:
            image = images[image_index]
        except Exception as exc:  # noqa: BLE001 - one bad resource is non-fatal
            _skip(
                state,
                page_number,
                image_index,
                name,
                "malformed_image",
                _stable_detail(exc),
            )
            continue
        _scan_image(image, page_number, image_index, name, state)
        if state.stopped:
            return


def _scan_image(
    image: Any,
    page_number: int,
    image_index: int,
    name: str,
    state: _ScanState,
) -> None:
    try:
        reference = image.indirect_reference
        if reference is None:
            _skip(
                state,
                page_number,
                image_index,
                name,
                "missing_length",
                "image has no indirect stream",
            )
            return
        stream = reference.get_object()
        unsupported = _unsupported_filter(stream)
        if unsupported is not None:
            _skip(
                state,
                page_number,
                image_index,
                name,
                "unsupported_encoding",
                unsupported,
            )
            return
        declared_bytes = _declared_length(stream)
        if declared_bytes is None:
            _skip(state, page_number, image_index, name, "missing_length")
            return
        if declared_bytes > state.max_encoded_bytes:
            _skip(
                state,
                page_number,
                image_index,
                name,
                "image_byte_limit",
                f"declared {declared_bytes} bytes; limit {state.max_encoded_bytes}",
            )
            return
        if declared_bytes > state.max_total_bytes - state.total_bytes:
            state.truncated = True
            state.stopped = True
            _skip(
                state,
                page_number,
                image_index,
                name,
                "total_byte_limit",
                f"declared {declared_bytes} bytes; remaining "
                f"{state.max_total_bytes - state.total_bytes}",
            )
            return
        width = _dimension(image.width)
        height = _dimension(image.height)
        if width is None or height is None:
            _skip(
                state,
                page_number,
                image_index,
                name,
                "malformed_image",
                "invalid declared dimensions",
            )
            return
        state.candidates.append(
            PdfFigureCandidate(
                page_number,
                image_index,
                name,
                width,
                height,
                declared_bytes,
                state.source_sha256,
                image,
            )
        )
        state.total_bytes += declared_bytes
    except Exception as exc:  # noqa: BLE001 - malformed metadata is non-fatal
        _skip(
            state,
            page_number,
            image_index,
            name,
            "malformed_image",
            _stable_detail(exc),
        )


def _unsupported_filter(stream: Any) -> str | None:
    raw_filter = _resolve(stream.get("/Filter"))
    if raw_filter is None:
        return None
    values = raw_filter if isinstance(raw_filter, (list, tuple)) else [raw_filter]
    for value in values:
        value = _resolve(value)
        if not isinstance(value, str):
            raise TypeError("invalid declared /Filter")
        if value not in _SUPPORTED_FILTERS:
            return value
    return None


def _declared_length(stream: Any) -> int | None:
    value = _resolve(stream.get("/Length"))
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("invalid declared /Length")
    return int(value)


def _dimension(value: Any) -> int | None:
    value = _resolve(value)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return int(value)


def _resolve(value: Any) -> Any:
    return value.get_object() if hasattr(value, "get_object") else value


def _image_key_name(key: Any) -> str:
    try:
        if isinstance(key, (list, tuple)):
            key = key[-1] if key else "<image>"
        name = _stable_text(str(key)).lstrip("/")
        return name or "<image>"
    except Exception:  # noqa: BLE001 - malformed resource keys are non-fatal
        return "<image>"


def _is_inline_image_key(key: Any) -> bool:
    return (
        isinstance(key, str)
        and len(key) >= 2
        and key.startswith("~")
        and key.endswith("~")
    )


def _validate_limit(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _skip(
    state: _ScanState,
    page_number: int,
    image_index: int,
    name: str,
    reason: str,
    detail: str = "",
) -> None:
    state.skips.append(
        PdfFigureSkip(
            page_number,
            image_index,
            name,
            reason,
            state.source_sha256,
            detail,
        )
    )


def _stable_detail(exc: Exception) -> str:
    return _stable_text(str(exc))


def _stable_text(value: str) -> str:
    """Remove process-specific memory addresses from diagnostics."""
    return re.sub(r"0x[0-9a-fA-F]+", "0x?", value)


__all__ = [
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MAX_ENCODED_BYTES",
    "DEFAULT_MAX_TOTAL_BYTES",
    "PdfFigureCandidate",
    "PdfFigureScanResult",
    "PdfFigureSkip",
    "scan_pdf_figure_candidates",
]
