"""Bounded PDF figure candidates, admitted without decoding image data.

The scanner complements PDF text extraction: it neither renders pages nor
replaces the text/page-tag path in :mod:`umrs.data_catalog.extract`.  Only
pypdf's public page-image metadata and indirect stream dictionary are read.
In particular, pypdf 7.4 resolves image streams without their ``/Length``
entry; the scanner skips those images as unbounded.  The decoder additionally
reads the original PDF bytes to recover and validate that declaration before
decoding an admitted candidate.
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


@dataclass(frozen=True)
class PdfFigure:
    """One encoded image and its stable location in the source PDF."""

    page_number: int
    image_index: int
    data: bytes
    width: int
    height: int
    source_hash: str
    name: str = ""
    format: str = ""

    @property
    def encoded_bytes(self) -> bytes:
        return self.data

    @property
    def page(self) -> int:
        return self.page_number

    @property
    def index(self) -> int:
        return self.image_index

    @property
    def dimensions(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def source_sha256(self) -> str:
        return self.source_hash


@dataclass(frozen=True)
class PdfFigureResult:
    """Decoded figures and non-fatal scanner/decoder skips."""

    figures: tuple[PdfFigure, ...] = ()
    skipped: tuple[PdfFigureSkip, ...] = ()
    source_hash: str = ""
    truncated: bool = False

    @property
    def records(self) -> tuple[PdfFigure, ...]:
        return self.figures

    @property
    def skips(self) -> tuple[PdfFigureSkip, ...]:
        return self.skipped

    @property
    def source_sha256(self) -> str:
        return self.source_hash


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
    metadata_bytes: bytes | None = None


@dataclass
class _DecodeState:
    source_hash: str
    figures: list[PdfFigure] = field(default_factory=list)
    skipped: list[PdfFigureSkip] = field(default_factory=list)
    total_bytes: int = 0
    truncated: bool = False
    stopped: bool = False


def scan_pdf_figure_candidates(
    pdf_bytes: bytes,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_encoded_bytes: int = DEFAULT_MAX_ENCODED_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    _recover_declared_lengths: bool = False,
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
        metadata_bytes=pdf_bytes if _recover_declared_lengths else None,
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


def extract_pdf_figures(
    pdf_bytes: bytes,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_encoded_bytes: int = DEFAULT_MAX_ENCODED_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    min_dimension: int = 16,
) -> PdfFigureResult:
    """Decode only images admitted by :func:`scan_pdf_figure_candidates`.

    The scanner performs the pre-decode checks.  Encoded sizes are checked
    again after pypdf has decoded the image, since a declared length can be
    wrong and pypdf may re-encode non-JPEG image streams.  A missing declared
    length is never treated as safe.
    """
    _validate_limit(min_dimension, "min_dimension")
    scan = scan_pdf_figure_candidates(
        pdf_bytes,
        max_candidates=max_candidates,
        max_encoded_bytes=max_encoded_bytes,
        max_total_bytes=max_total_bytes,
        _recover_declared_lengths=True,
    )
    state = _DecodeState(scan.source_sha256)
    state.skipped.extend(scan.skips)
    state.truncated = scan.truncated
    for candidate in scan.candidates:
        if state.stopped:
            break
        _decode_candidate(
            candidate,
            state,
            max_encoded_bytes=max_encoded_bytes,
            max_total_bytes=max_total_bytes,
            min_dimension=min_dimension,
        )
    return PdfFigureResult(
        tuple(state.figures),
        tuple(state.skipped),
        state.source_hash,
        state.truncated,
    )


def _decode_candidate(
    candidate: PdfFigureCandidate,
    state: _DecodeState,
    *,
    max_encoded_bytes: int,
    max_total_bytes: int,
    min_dimension: int,
) -> None:
    try:
        data = candidate.image.data
        if len(data) > max_encoded_bytes:
            _decode_skip(state, candidate, "image_byte_limit", "decoded encoded bytes exceed limit")
            return
        decoded = candidate.image.image
        if decoded is None:
            _decode_skip(state, candidate, "malformed_image", "no decoded image")
            return
        width, height = decoded.size
        if _is_tiny(decoded.size, min_dimension):
            _decode_skip(state, candidate, "decorative_tiny")
            return
        if len(data) > max_total_bytes - state.total_bytes:
            state.truncated = True
            state.stopped = True
            _decode_skip(state, candidate, "total_byte_limit", "decoded total exceeds limit")
            return
        state.figures.append(
            PdfFigure(
                candidate.page_number,
                candidate.image_index,
                bytes(data),
                int(width),
                int(height),
                state.source_hash,
                candidate.name,
                str(getattr(decoded, "format", "") or ""),
            )
        )
        state.total_bytes += len(data)
    except Exception as exc:  # noqa: BLE001 - a bad image is non-fatal to ingest
        _decode_skip(state, candidate, _decode_failure_reason(exc), _stable_detail(exc))


def _is_tiny(size: Any, minimum: int) -> bool:
    return any(int(value) < minimum for value in size)


def _decode_skip(
    state: _DecodeState,
    candidate: PdfFigureCandidate,
    reason: str,
    detail: str = "",
) -> None:
    state.skipped.append(
        PdfFigureSkip(
            candidate.page_number,
            candidate.image_index,
            candidate.name,
            reason,
            state.source_hash,
            detail,
        )
    )


def _decode_failure_reason(exc: Exception) -> str:
    message = str(exc).lower()
    if isinstance(exc, NotImplementedError) or "unsupported" in message:
        return "unsupported_encoding"
    if "not supported" in message or "unknown filter" in message:
        return "unsupported_encoding"
    return "malformed_image"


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
        declared_bytes = _declared_length(stream, state.metadata_bytes)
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


def _declared_length(stream: Any, pdf_bytes: bytes | None = None) -> int | None:
    value = _resolve(stream.get("/Length"))
    if value is None and pdf_bytes is not None:
        value = _raw_declared_length(stream, pdf_bytes)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("invalid declared /Length")
    return int(value)


def _raw_declared_length(stream: Any, pdf_bytes: bytes) -> int | None:
    """Recover a declaration removed by pypdf from the original PDF bytes."""
    reference = getattr(stream, "indirect_reference", None)
    if reference is None:
        return None
    marker = f"{reference.idnum} {reference.generation} obj".encode("ascii")
    bounds = _raw_object_bounds(pdf_bytes, marker)
    if bounds is None:
        return None
    start, object_end = bounds
    end = pdf_bytes.find(b"stream", start, object_end)
    if end < 0:
        return None
    dictionary = pdf_bytes[start:end]
    indirect = re.search(rb"/Length\s+(\d+)\s+(\d+)\s+R(?=\s|/|>>)", dictionary)
    if indirect is not None:
        length = _raw_indirect_length(pdf_bytes, indirect.group(1), indirect.group(2))
    else:
        match = re.search(rb"/Length\s+(\d+)(?=\s|/|>>)", dictionary)
        length = int(match.group(1)) if match is not None else None
    if length is None:
        return None
    _validate_raw_stream_length(pdf_bytes, end, length)
    return length


def _validate_raw_stream_length(pdf_bytes: bytes, stream_keyword: int, length: int) -> None:
    """Check source bytes without decoding or trusting a false length."""
    data_start = stream_keyword + len(b"stream")
    while data_start < len(pdf_bytes) and pdf_bytes[data_start] == 32:
        data_start += 1
    if pdf_bytes[data_start : data_start + 2] == b"\r\n":
        data_start += 2
    elif pdf_bytes[data_start : data_start + 1] in (b"\n", b"\r"):
        data_start += 1
    else:
        raise ValueError("invalid PDF stream data start")
    trailer = pdf_bytes[data_start + length : data_start + length + 32]
    if not re.match(rb"(?:\r\n|\r|\n|[ \t])*endstream\b", trailer):
        raise ValueError("declared /Length does not match stream data")


def _raw_indirect_length(pdf_bytes: bytes, number: bytes, generation: bytes) -> int | None:
    marker = number + b" " + generation + b" obj"
    bounds = _raw_object_bounds(pdf_bytes, marker)
    if bounds is None:
        return None
    start, end = bounds
    match = re.fullmatch(rb"\s*(\d+)\s*", pdf_bytes[start:end])
    return int(match.group(1)) if match is not None else None


def _raw_object_bounds(pdf_bytes: bytes, marker: bytes) -> tuple[int, int] | None:
    """Find an object without matching a suffix of a larger object number."""
    match = re.search(rb"(?<![0-9])" + re.escape(marker) + rb"(?![0-9])", pdf_bytes)
    if match is None:
        return None
    end = pdf_bytes.find(b"endobj", match.end())
    if end < 0:
        return None
    return match.end(), end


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
    "PdfFigure",
    "PdfFigureCandidate",
    "PdfFigureResult",
    "PdfFigureScanResult",
    "PdfFigureSkip",
    "extract_pdf_figures",
    "scan_pdf_figure_candidates",
]
