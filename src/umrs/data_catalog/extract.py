"""Text and metadata extraction for catalog ingestion (MVP, no GPU)."""

from __future__ import annotations

import csv
import io
import itertools
import json
import math
import numbers
import os
import shutil
import tempfile
import warnings
import wave
import zipfile
from typing import Any, BinaryIO
from xml.etree import ElementTree

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import aifc
    import sunau

from .modality import detect_modality

_IMAGE_EXIF_ITEMS = 20
_IMAGE_EXIF_SEQUENCE_ITEMS = 8
_IMAGE_EXIF_SEQUENCE_DEPTH = 2
_IMAGE_EXIF_VALUE_CHARS = 200
_IMAGE_TEXT_ITEMS = 20
_IMAGE_METADATA_CHARS = 4_000
_AUDIO_METADATA_CHARS = 200
_FLAC_STREAMINFO_LENGTH = 34
_AU_UNKNOWN_SIZE = 0xFFFFFFFF
_AU_SAMPLE_WIDTHS = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 27: 1}


def extract_content(
    filename: str,
    content: bytes,
) -> tuple[str, str, list[str]]:
    """
    Extract searchable text and a short summary from object bytes.

    Returns:
        (summary, extracted_text, tags)
    """
    modality = detect_modality(filename, content)
    if modality == "text":
        text = _decode_text(content)
        return _summarize(text), text, []
    if modality == "structured":
        text, tags = _extract_structured(filename, content)
        return _summarize(text), text, tags
    if modality == "document":
        text, tags = _extract_document_detailed(filename, content)
        return _summarize(text), text, tags
    if modality == "image":
        text = _extract_image_metadata(content)
        summary = text or f"Image file {filename}"
        return summary[:500], text, []
    if modality == "audio":
        return _extract_audio_content(filename, content)
    if modality == "notebook":
        from ..knowledge.parse_notebook import parse_notebook

        result = parse_notebook(filename, content)
        return result.summary, result.extracted_text, result.tags
    if modality == "code":
        from ..knowledge.parse_code import parse_code

        result = parse_code(filename, content)
        return result.summary, result.extracted_text, result.tags
    return f"{modality} file {filename}", "", []


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return ""


def _extract_audio_content(filename: str, content: bytes) -> tuple[str, str, list[str]]:
    text = (
        _extract_wav_metadata(content)
        or _extract_flac_metadata(content)
        or _extract_aiff_metadata(content)
        or _extract_au_metadata(content)
    )
    if text:
        return text, text, []
    return f"audio file {filename}", "", []


def _wav_payload_is_complete(reader: wave.Wave_read, frame_count: int, frame_size: int) -> bool:
    """Read PCM frames in bounded chunks to reject truncated data chunks."""
    remaining = frame_count
    while remaining:
        frames = min(remaining, 4096)
        data = reader.readframes(frames)
        if len(data) != frames * frame_size:
            return False
        remaining -= frames
    return not reader.readframes(1)


def _extract_wav_metadata(content: bytes) -> str:
    """Return bounded PCM WAV facts, or an empty string for other audio."""
    if content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        return ""
    try:
        with wave.open(io.BytesIO(content), "rb") as reader:
            channels = reader.getnchannels()
            sample_rate = reader.getframerate()
            sample_width = reader.getsampwidth()
            frame_count = reader.getnframes()
            if not _wav_payload_is_complete(reader, frame_count, channels * sample_width):
                return ""
        if sample_rate <= 0:
            return ""
        duration = frame_count / sample_rate
        if not math.isfinite(duration):
            return ""
    except Exception:  # noqa: BLE001 — malformed audio keeps the safe fallback
        return ""
    text = (
        f"format=WAV; channels={channels}; sample_rate={sample_rate}; "
        f"sample_width={sample_width}; duration_seconds={duration:.6f}"
    )
    return text[:_AUDIO_METADATA_CHARS]


def _extract_flac_metadata(content: bytes) -> str:
    """Return bounded STREAMINFO facts, or an empty string for other audio."""
    stream = io.BytesIO(content)
    if stream.read(4) != b"fLaC":
        return ""
    header = stream.read(4)
    if len(header) != 4 or (header[0] & 0x7F) != 0:
        return ""
    if int.from_bytes(header[1:4], "big") != _FLAC_STREAMINFO_LENGTH:
        return ""
    payload = stream.read(_FLAC_STREAMINFO_LENGTH)
    if len(payload) != _FLAC_STREAMINFO_LENGTH:
        return ""

    packed = int.from_bytes(payload[10:18], "big")
    sample_rate = packed >> 44
    channels = ((packed >> 41) & 0x07) + 1
    bits_per_sample = ((packed >> 36) & 0x1F) + 1
    total_samples = packed & ((1 << 36) - 1)
    if sample_rate <= 0 or not 4 <= bits_per_sample <= 32:
        return ""
    duration = total_samples / sample_rate
    if not math.isfinite(duration):
        return ""
    text = (
        f"format=FLAC; channels={channels}; sample_rate={sample_rate}; "
        f"bits_per_sample={bits_per_sample}; total_samples={total_samples}; "
        f"duration_seconds={duration:.6f}"
    )
    return text[:_AUDIO_METADATA_CHARS]


def _ssnd_payload_bounds(content: bytes, start: int, chunk_size: int) -> tuple[int, int] | None:
    """Return SSND sound-data bounds without reading its payload."""
    if chunk_size < 8:
        return None
    data_offset = int.from_bytes(content[start : start + 4], "big")
    if data_offset > chunk_size - 8:
        return None
    return start + 8 + data_offset, start + chunk_size


def _aiff_form_end(content: bytes) -> int | None:
    """Return the end of a complete AIFF/AIFF-C FORM container."""
    if len(content) < 12 or content[:4] != b"FORM" or content[8:12] not in (b"AIFF", b"AIFC"):
        return None
    form_end = int.from_bytes(content[4:8], "big") + 8
    if form_end != len(content):
        return None
    return form_end


def _aiff_chunk_end(content: bytes, offset: int, form_end: int) -> int | None:
    """Return the next chunk offset after checking its bounded data and pad."""
    if form_end - offset < 8:
        return None
    chunk_size = int.from_bytes(content[offset + 4 : offset + 8], "big")
    chunk_end = offset + 8 + chunk_size
    padded_end = chunk_end + (chunk_size & 1)
    if padded_end > form_end:
        return None
    if chunk_size & 1 and content[chunk_end] != 0:
        return None
    return padded_end


def _aiff_payload_bounds(content: bytes) -> tuple[int, int] | None:
    """Validate FORM chunk bounds and return the single SSND payload bounds."""
    form_end = _aiff_form_end(content)
    if form_end is None:
        return None

    offset = 12
    payload_bounds = None
    while offset < form_end:
        chunk_size = int.from_bytes(content[offset + 4 : offset + 8], "big")
        chunk_end = _aiff_chunk_end(content, offset, form_end)
        if chunk_end is None:
            return None
        if content[offset : offset + 4] == b"SSND":
            if payload_bounds is not None:
                return None
            payload_bounds = _ssnd_payload_bounds(content, offset + 8, chunk_size)
            if payload_bounds is None:
                return None
        offset = chunk_end
    return payload_bounds


def _aiff_comm_chunk(content: bytes) -> bytes | None:
    """Return the single bounded COMM chunk, excluding its chunk header."""
    form_end = _aiff_form_end(content)
    if form_end is None:
        return None
    offset = 12
    comm = None
    while offset < form_end:
        chunk_end = _aiff_chunk_end(content, offset, form_end)
        if chunk_end is None:
            return None
        if content[offset : offset + 4] == b"COMM":
            if comm is not None:
                return None
            chunk_size = int.from_bytes(content[offset + 4 : offset + 8], "big")
            data_end = offset + 8 + chunk_size
            comm = content[offset + 8 : min(data_end, offset + 26)]
        offset = chunk_end
    return comm


def _aiff_payload_matches_frames(
    content: bytes, bounds: tuple[int, int], expected_length: int
) -> bool:
    """Match raw PCM bounds, allowing the aifc writer's included odd pad."""
    payload_start, payload_end = bounds
    payload_length = payload_end - payload_start
    if payload_length == expected_length:
        return True
    return (
        expected_length & 1 == 1
        and payload_length == expected_length + 1
        and content[payload_end - 1] == 0
    )


def _aiff_facts_are_valid(facts: tuple[int, int, int, int]) -> bool:
    channels, sample_rate, sample_width, frame_count = facts
    return (
        channels > 0
        and sample_rate > 0
        and math.isfinite(sample_rate)
        and 1 <= sample_width <= 4
        and frame_count >= 0
    )


def _aiff_header_facts(content: bytes) -> tuple[tuple[int, int, int, int], bytes] | None:
    """Read and validate AIFF/AIFF-C facts without reading audio frames."""
    comm = _aiff_comm_chunk(content)
    if comm is None or len(comm) < 18:
        return None
    sample_bits = int.from_bytes(comm[6:8], "big")
    rate_exponent = int.from_bytes(comm[8:10], "big") & 0x7FFF
    if not 1 <= sample_bits <= 32 or rate_exponent == 0x7FFF:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with aifc.open(io.BytesIO(content), "rb") as reader:
                facts = (
                    reader.getnchannels(),
                    reader.getframerate(),
                    reader.getsampwidth(),
                    reader.getnframes(),
                )
                compression_type = reader.getcomptype()
        if not _aiff_facts_are_valid(facts):
            return None
    except Exception:  # noqa: BLE001 — malformed audio keeps the safe fallback
        return None
    return facts, compression_type


def _extract_aiff_metadata(content: bytes) -> str:
    """Return bounded AIFF/AIFF-C facts, or an empty string for other audio."""
    payload_bounds = _aiff_payload_bounds(content)
    if payload_bounds is None:
        return ""
    header = _aiff_header_facts(content)
    if header is None:
        return ""
    facts, compression_type = header
    channels, sample_rate, sample_width, frame_count = facts
    if compression_type == b"NONE":
        expected_length = frame_count * channels * sample_width
        if not _aiff_payload_matches_frames(content, payload_bounds, expected_length):
            return ""
    duration = frame_count / sample_rate
    if not math.isfinite(duration):
        return ""
    text = (
        f"format=AIFF; channels={channels}; sample_rate={sample_rate}; "
        f"sample_width={sample_width}; frames={frame_count}; "
        f"duration_seconds={duration:.6f}"
    )
    return text[:_AUDIO_METADATA_CHARS]


def _au_payload_length(content: bytes) -> int | None:
    """Return the remaining AU payload length after checking its header bounds."""
    if len(content) < 24 or content[:4] != b".snd":
        return None
    data_offset = int.from_bytes(content[4:8], "big")
    if data_offset < 24 or data_offset > len(content):
        return None
    data_size = int.from_bytes(content[8:12], "big")
    payload_length = len(content) - data_offset
    if data_size != _AU_UNKNOWN_SIZE and data_size != payload_length:
        return None
    return payload_length


def _extract_au_metadata(content: bytes) -> str:
    """Return bounded AU facts using stored rather than decoded sample widths."""
    payload_length = _au_payload_length(content)
    if payload_length is None:
        return ""
    encoding = int.from_bytes(content[12:16], "big")
    sample_width = _AU_SAMPLE_WIDTHS.get(encoding)
    if sample_width is None:
        return ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with sunau.open(io.BytesIO(content), "rb") as reader:
                channels = reader.getnchannels()
                sample_rate = reader.getframerate()
    except Exception:  # noqa: BLE001 — malformed audio keeps the safe fallback
        return ""
    if channels <= 0 or sample_rate <= 0:
        return ""
    frame_size = channels * sample_width
    if payload_length % frame_size:
        return ""
    frame_count = payload_length // frame_size
    duration = frame_count / sample_rate
    if not math.isfinite(duration):
        return ""
    text = (
        f"format=AU; channels={channels}; sample_rate={sample_rate}; "
        f"sample_width={sample_width}; frames={frame_count}; "
        f"duration_seconds={duration:.6f}"
    )
    return text[:_AUDIO_METADATA_CHARS]


def _extract_structured(filename: str, content: bytes) -> tuple[str, list[str]]:
    text = _decode_text(content)
    tags: list[str] = []
    lower = filename.lower()
    if lower.endswith(".json"):
        try:
            payload = json.loads(text)
            tags.extend(_json_keys(payload, max_keys=12))
            text = json.dumps(payload, indent=2)[:50_000]
        except json.JSONDecodeError:
            pass
    elif lower.endswith((".csv", ".tsv")):
        delimiter = "\t" if lower.endswith(".tsv") else ","
        try:
            reader = csv.reader(io.StringIO(text), delimiter=delimiter)
            rows = list(itertools.islice(reader, 201))
            if rows:
                header = rows[0][:12]
                tags.extend(header)
                for col_idx in range(min(3, len(header))):
                    seen: set[str] = set()
                    for row in rows[1:201]:
                        if col_idx >= len(row):
                            continue
                        value = row[col_idx].strip()
                        if not value or value in seen:
                            continue
                        seen.add(value)
                        tags.append(value)
                        if len(seen) >= 5:
                            break
                text = "\n".join(",".join(row) for row in rows[:200])
        except csv.Error:
            pass
    return text, [t for t in tags if t][:24]


def _json_keys(payload: Any, *, max_keys: int, prefix: str = "") -> list[str]:
    keys: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.append(f"{prefix}{key}" if prefix else str(key))
            if len(keys) >= max_keys:
                break
            keys.extend(
                _json_keys(value, max_keys=max_keys - len(keys), prefix=f"{key}.")
            )
    elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
        keys.extend(_json_keys(payload[0], max_keys=max_keys))
    return keys[:max_keys]


def _extract_document_detailed(filename: str, content: bytes) -> tuple[str, list[str]]:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return _extract_pdf_detailed(content)
    if lower.endswith(".docx"):
        return _extract_docx_detailed(content)
    if lower.endswith(".xlsx"):
        return _extract_xlsx_detailed(content)
    if lower.endswith((".pptx", ".ppt")):
        return _extract_pptx_detailed(content)
    return "", ["extract_unsupported"]


def _extract_pdf_detailed(content: bytes) -> tuple[str, list[str]]:
    return _pdf_text(io.BytesIO(content))


def _pdf_text(stream: BinaryIO) -> tuple[str, list[str]]:
    """A PDF's text from a seekable stream; pypdf reads only the objects
    the pages it extracts use, and they are dropped after each page: its
    object cache kept every image a page draws (a 400 MiB figure-heavy
    PDF read from disk still took +420 MB; cycle-3 memfix #2)."""
    try:
        from pypdf import PdfReader  # type: ignore[import-untyped]
    except ImportError:
        return "", ["extract_dependency_missing"]

    try:
        reader = PdfReader(stream)
        parts = []
        max_pages = _max_document_pages()
        for page in reader.pages[:max_pages]:
            parts.append(page.extract_text() or "")
            _drop_resolved_objects(reader)
        text = "\n".join(parts)[: _max_document_text_chars()]
    except Exception:
        return "", ["extract_failed"]

    if not text.strip():
        return "", ["extract_empty"]
    return text, []


def _drop_resolved_objects(reader: Any) -> None:
    """Empty pypdf's resolved-object cache (re-read on the next use)."""
    cache = getattr(reader, "resolved_objects", None)
    if isinstance(cache, dict):
        cache.clear()


def _extract_pptx_detailed(content: bytes) -> tuple[str, list[str]]:
    return _pptx_text(io.BytesIO(content))


def _extract_docx_detailed(content: bytes) -> tuple[str, list[str]]:
    """Extract WordprocessingML paragraphs without loading the whole XML tree."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as package:
            names = set(package.namelist())
            limit = _max_document_text_chars()
            parts: list[str] = []
            length = 0
            for name in _docx_part_names(names):
                with package.open(name) as document:
                    available = max(0, limit - length - (1 if parts else 0))
                    part_text = _docx_text(document, available)
                if part_text:
                    if parts:
                        parts.append("\n")
                        length += 1
                    parts.append(part_text)
                    length += len(part_text)
            text = "".join(parts)[:limit]
    except Exception:  # noqa: BLE001 — malformed DOCX is an extraction failure
        return "", ["extract_failed"]
    if not text.strip():
        return "", ["extract_empty"]
    return text, []


_DOCX_XML_LIMIT = 8 * 1024 * 1024
_DOCX_READ_CHUNK = 64 * 1024


def _docx_part_names(names: set[str]) -> list[str]:
    """Select document, notes, headers and footers in a stable order."""
    selected = ["word/document.xml"]
    selected.extend(
        name for name in ("word/footnotes.xml", "word/endnotes.xml") if name in names
    )
    for prefix in ("word/header", "word/footer"):
        selected.extend(
            sorted(
                name
                for name in names
                if name.startswith(prefix)
                and name.endswith(".xml")
                and (name[len(prefix) : -4].isdigit() or name[len(prefix) : -4] == "")
            )
        )
    return selected


class _DocxLimitError(ValueError):
    """The DOCX XML part exceeds the bounded extraction budget."""


class _BoundedDocxReader:
    """Limit decompressed XML bytes while retaining streaming ZIP reads."""

    def __init__(self, source: BinaryIO) -> None:
        self._source = source
        self._count = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0 or size > _DOCX_READ_CHUNK:
            size = _DOCX_READ_CHUNK
        data = self._source.read(size)
        self._count += len(data)
        if self._count > _DOCX_XML_LIMIT:
            raise _DocxLimitError("DOCX document XML is too large")
        return data


def _docx_append_text(parts: list[str], value: str, available: int) -> int:
    """Append a non-empty run fragment and return its retained length."""
    if not value or available <= 0:
        return 0
    piece = value[:available]
    parts.append(piece)
    return len(piece)


def _docx_wordprocessing_tags() -> tuple[set[str], set[str], set[str]]:
    namespaces = (
        "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "http://purl.oclc.org/ooxml/wordprocessingml/main",
    )
    paragraph_tags = {f"{{{namespace}}}p" for namespace in namespaces}
    text_tags = {f"{{{namespace}}}t" for namespace in namespaces}
    break_tags = {
        f"{{{namespace}}}{name}"
        for namespace in namespaces
        for name in ("tab", "br", "cr")
    }
    return paragraph_tags, text_tags, break_tags


def _docx_prune(stack: list[Any], element: Any) -> None:
    if stack:
        stack[-1].remove(element)
    element.clear()


def _docx_text(document: BinaryIO, limit: int | None = None) -> str:
    """Stream bounded XML to EOF, retaining at most the document text cap."""
    paragraph_tags, text_tags, break_tags = _docx_wordprocessing_tags()
    if limit is None:
        limit = _max_document_text_chars()
    paragraphs: list[str] = []
    parts: list[str] = []
    length = 0
    stack: list[Any] = []
    context = ElementTree.iterparse(
        _BoundedDocxReader(document), events=("start", "end")
    )
    for event, element in context:
        if event == "start":
            stack.append(element)
            continue
        stack.pop()
        if element.tag in paragraph_tags:
            paragraph = "".join(parts)
            parts = []
            if paragraph:
                paragraphs.append(paragraph)
        elif element.tag in text_tags:
            length += _docx_append_text(parts, element.text or "", limit - length)
        elif element.tag in break_tags:
            length += _docx_append_text(parts, "\n", limit - length)
        _docx_prune(stack, element)
    return "\n".join(paragraphs)[:limit]


def _extract_xlsx_detailed(content: bytes) -> tuple[str, list[str]]:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = archive.namelist()
            shared_strings: list[str] | None = None
            if "xl/sharedStrings.xml" in names:
                with archive.open("xl/sharedStrings.xml") as shared:
                    shared_strings = _xlsx_shared_strings(shared)
            worksheets = sorted(
                name
                for name in names
                if name.startswith("xl/worksheets/") and name.endswith(".xml")
            )
            if not worksheets:
                raise ValueError("XLSX contains no worksheets")
            parts: list[str] = []
            limit = _max_document_text_chars()
            length = 0
            for name in worksheets:
                with archive.open(name) as worksheet:
                    length += _xlsx_worksheet_text(
                        worksheet, shared_strings, parts, limit - length
                    )
    except Exception:  # noqa: BLE001 — malformed XLSX is an extraction failure
        return "", ["extract_failed"]
    text = "".join(parts)[:limit].removesuffix("\n")
    if not text.strip():
        return "", ["extract_empty"]
    return text, []


def _xlsx_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _xlsx_shared_strings(stream: BinaryIO) -> list[str]:
    values: list[str] = []
    parts: list[str] | None = None
    stack: list[Any] = []
    events = ElementTree.iterparse(_BoundedDocxReader(stream), events=("start", "end"))
    for event, element in events:
        name = _xlsx_local_name(element.tag)
        if event == "start":
            stack.append(element)
            if name == "si":
                parts = []
            continue
        stack.pop()
        if name == "t" and parts is not None:
            parts.append(element.text or "")
        elif name == "si" and parts is not None:
            values.append("".join(parts))
            parts = None
        _docx_prune(stack, element)
    return values


_XLSX_CELL_VALUE_FIELDS = {"v": "value", "f": "formula"}


def _xlsx_formula_text(formula: str | None) -> str:
    """Prefix non-empty formulas with '='; keep empty formulas as empty cells."""
    return f"={formula}" if formula else ""


def _xlsx_cell_value(
    cell_type: str | None,
    raw_value: str | None,
    inline_parts: list[str] | None,
    shared_strings: list[str] | None,
    formula: str | None,
) -> str:
    if cell_type == "s" and shared_strings is None:
        raise ValueError("XLSX shared-string table is missing")
    if cell_type == "inlineStr":
        return "".join(inline_parts or [])
    if raw_value is None:
        return _xlsx_formula_text(formula)
    if cell_type != "s":
        return raw_value
    try:
        index = int(raw_value)
    except ValueError as exc:
        raise ValueError("Invalid XLSX shared-string index") from exc
    if not 0 <= index < len(shared_strings):
        raise ValueError("XLSX shared-string index is out of range")
    return shared_strings[index]


def _xlsx_worksheet_end(
    element: Any,
    cell: dict[str, Any],
    shared_strings: list[str] | None,
    parts: list[str],
    available: int,
    row_has_cells: list[bool],
) -> int:
    name = _xlsx_local_name(element.tag)
    if name in _XLSX_CELL_VALUE_FIELDS:
        cell[_XLSX_CELL_VALUE_FIELDS[name]] = element.text or ""
    elif name == "t" and cell["inline"] is not None:
        cell["inline"].append(element.text or "")
    elif name == "c":
        written = 0
        if row_has_cells[0]:
            written = _docx_append_text(parts, "\t", available)
        value = _xlsx_cell_value(
            cell["type"],
            cell["value"],
            cell["inline"],
            shared_strings,
            cell["formula"],
        )
        row_has_cells[0] = True
        if value:
            return written + _docx_append_text(parts, value, available - written)
        return written
    return 0


def _xlsx_row_end(row_has_cells: list[bool], parts: list[str], available: int) -> int:
    if not row_has_cells[0]:
        return 0
    row_has_cells[0] = False
    return _docx_append_text(parts, "\n", available)


def _xlsx_worksheet_text(
    stream: BinaryIO,
    shared_strings: list[str] | None,
    parts: list[str],
    available: int,
) -> int:
    stack: list[Any] = []
    cell: dict[str, Any] | None = None
    row_has_cells = [False]
    length = 0
    events = ElementTree.iterparse(_BoundedDocxReader(stream), events=("start", "end"))
    for event, element in events:
        name = _xlsx_local_name(element.tag)
        if event == "start":
            stack.append(element)
            if name == "c":
                cell = {
                    "type": element.get("t"),
                    "value": None,
                    "inline": None,
                    "formula": None,
                }
            elif name == "is" and cell is not None:
                cell["inline"] = []
            continue
        stack.pop()
        if cell is not None:
            length += _xlsx_worksheet_end(
                element, cell, shared_strings, parts, available - length, row_has_cells
            )
            if name == "c":
                cell = None
        if name == "row":
            length += _xlsx_row_end(row_has_cells, parts, available - length)
        _docx_prune(stack, element)
    return length


def _pptx_text(stream: BinaryIO) -> tuple[str, list[str]]:
    try:
        from pptx import Presentation  # type: ignore[import-untyped]
    except ImportError:
        return "", ["extract_dependency_missing"]

    try:
        presentation = Presentation(stream)
        parts = []
        max_slides = _max_document_pages()
        # Slides support iteration, not slicing (python-pptx 1.0 raises on
        # [:n], which turned every deck into "extract_failed").
        for slide in itertools.islice(presentation.slides, max_slides):
            for shape in slide.shapes:
                text = getattr(shape, "text", None)
                if text:
                    parts.append(text)
            notes_frame = slide.notes_slide.notes_text_frame
            if notes_frame is not None:
                notes_text = notes_frame.text
                if notes_text:
                    parts.append(notes_text)
        text = "\n".join(parts)[: _max_document_text_chars()]
    except Exception:
        return "", ["extract_failed"]

    if not text.strip():
        return "", ["extract_empty"]
    return text, []


def extract_document_file(
    kind: str, spool: BinaryIO, *, spool_dir: str | None = None
) -> tuple[str, list[str]]:
    """``(text, tags)`` of a PDF (``kind`` "pdf") or a PPTX held in a
    seekable file, never read whole into memory (cycle-3 memfix #2: a
    document past READ_CAP is streamed to disk, not refused). pypdf reads
    the objects the extracted pages use; python-pptx loads every part's
    bytes, so a deck is first copied (in ``spool_dir``) without the bytes
    of its non-XML parts — media, embeddings, thumbnails, the bulk of a
    deck. Its text is all in the XML parts, so it is the same text.

    A failed write of that copy raises :class:`SpoolWriteError` (an
    ``OSError``): it is the spool disk, not the deck (fixverify memfix-r3
    round 2: a full disk was "extract_failed", a permanent refusal)."""
    if kind == "pdf":
        return _pdf_text(spool)
    with tempfile.TemporaryFile(dir=spool_dir) as slim:
        try:
            _copy_xml_parts(spool, slim)
        except SpoolWriteError:
            raise
        except (zipfile.BadZipFile, OSError, ValueError):
            return "", ["extract_failed"]
        slim.seek(0)
        return _pptx_text(slim)


class SpoolWriteError(OSError):
    """A write to a spool file failed (a full or read-only spool disk)."""


class _SpoolWriter:
    """A spool file whose failed writes raise :class:`SpoolWriteError`."""

    def __init__(self, target: BinaryIO) -> None:
        self._target = target

    def write(self, data: bytes) -> int:
        try:
            return self._target.write(data)
        except OSError as exc:
            raise SpoolWriteError(exc.errno, exc.strerror or str(exc)) from exc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _copy_xml_parts(source: BinaryIO, target: BinaryIO) -> None:
    """Copy a zip package part by part, streamed; a part that is not XML
    (``.xml`` / ``.rels``) keeps its name with no bytes."""
    from ..knowledge.office_extract import _OfficeXmlBudget

    budget = _OfficeXmlBudget()
    writer: Any = _SpoolWriter(target)
    with (
        zipfile.ZipFile(source) as package,
        zipfile.ZipFile(writer, "w", zipfile.ZIP_DEFLATED) as slim,
    ):
        for info in package.infolist():
            if not info.filename.endswith((".xml", ".rels")):
                slim.writestr(info.filename, b"")
                continue
            with package.open(info) as part, slim.open(info.filename, "w") as out:
                shutil.copyfileobj(budget.reader(part), out, 1 << 20)


def _extract_image_metadata(content: bytes) -> str:
    try:
        from PIL import Image
    except ImportError:
        return ""
    try:
        image = Image.open(io.BytesIO(content))
        parts = [f"format={image.format}", f"size={image.size}"]
        exif = image.getexif()
        if exif:
            for tag_id, value in itertools.islice(exif.items(), _IMAGE_EXIF_ITEMS):
                parts.append(f"exif:{tag_id}={_render_image_exif_value(value)}")
        parts.extend(_render_image_png_text(image))
        return "; ".join(str(p) for p in parts)[:_IMAGE_METADATA_CHARS]
    except Exception:
        return ""


def _render_image_png_text(image: Any) -> list[str]:
    """Render bounded textual PNG fields, excluding binary image metadata."""
    if image.format != "PNG":
        return []
    rendered = []
    for key, value in image.info.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        rendered.append(f"png:{key}={_render_image_exif_value(value)}")
        if len(rendered) >= _IMAGE_TEXT_ITEMS:
            break
    return rendered


def _render_image_exif_value(value: Any, depth: int = 0) -> str:
    """Render one EXIF value without allowing it to grow the document."""
    try:
        if isinstance(value, str):
            rendered = value[:_IMAGE_EXIF_VALUE_CHARS]
        elif isinstance(value, (bytes, bytearray)):
            rendered = repr(bytes(value[:_IMAGE_EXIF_VALUE_CHARS]))
        elif isinstance(value, (list, tuple)):
            rendered = _render_image_exif_sequence(value, depth)
        elif isinstance(value, numbers.Number) or value is None:
            rendered = str(value)
        else:
            return "<unreadable>"
        escaped = rendered.encode("unicode_escape", errors="backslashreplace").decode(
            "ascii"
        )
        return escaped[:_IMAGE_EXIF_VALUE_CHARS]
    except Exception:  # noqa: BLE001 — hostile EXIF values must not abort extraction
        return "<unreadable>"


def _render_image_exif_sequence(value: list[Any] | tuple[Any, ...], depth: int) -> str:
    if depth >= _IMAGE_EXIF_SEQUENCE_DEPTH:
        return "..."
    items = list(itertools.islice(value, _IMAGE_EXIF_SEQUENCE_ITEMS + 1))
    truncated = len(items) > _IMAGE_EXIF_SEQUENCE_ITEMS
    rendered = [
        _render_image_exif_value(item, depth + 1)
        for item in items[:_IMAGE_EXIF_SEQUENCE_ITEMS]
    ]
    if truncated:
        rendered.append("...")
    opening, closing = ("(", ")") if isinstance(value, tuple) else ("[", "]")
    if isinstance(value, tuple) and len(rendered) == 1 and not truncated:
        rendered[0] += ","
    return opening + ", ".join(rendered) + closing


def _summarize(text: str, limit: int = 500) -> str:
    cleaned = " ".join(text.split())
    if not cleaned:
        return ""
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _max_document_pages() -> int:
    raw = os.getenv("UMRS_DATA_CATALOG_MAX_DOCUMENT_PAGES", "200")
    try:
        return max(1, int(raw))
    except ValueError:
        return 200


def _max_document_text_chars() -> int:
    raw = os.getenv("UMRS_DATA_CATALOG_MAX_DOCUMENT_TEXT_CHARS", "500000")
    try:
        return max(1_000, int(raw))
    except ValueError:
        return 500_000
