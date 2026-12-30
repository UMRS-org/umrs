"""File-backed Office extraction for knowledge documents spooled to disk."""

from __future__ import annotations

import zipfile
from typing import BinaryIO

from umrs.data_catalog.extract import (
    _docx_part_names,
    _docx_text,
    _max_document_text_chars,
    _xlsx_shared_strings,
    _xlsx_worksheet_text,
)


def extract_office_file(kind: str, spool: BinaryIO) -> tuple[str, list[str]]:
    """Extract a DOCX or XLSX from a seekable file without reading it whole."""
    try:
        with zipfile.ZipFile(spool) as package:
            if kind == "docx":
                text = _docx_file_text(package)
            elif kind == "xlsx":
                text = _xlsx_file_text(package)
            else:
                return "", ["extract_unsupported"]
    except Exception:  # noqa: BLE001 — malformed Office is an extraction failure
        return "", ["extract_failed"]
    if not text.strip():
        return "", ["extract_empty"]
    return text, []


def _docx_file_text(package: zipfile.ZipFile) -> str:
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
    return "".join(parts)[:limit]


def _xlsx_file_text(package: zipfile.ZipFile) -> str:
    names = package.namelist()
    shared_strings: list[str] | None = None
    if "xl/sharedStrings.xml" in names:
        with package.open("xl/sharedStrings.xml") as shared:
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
        with package.open(name) as worksheet:
            length += _xlsx_worksheet_text(worksheet, shared_strings, parts, limit - length)
    return "".join(parts)[:limit].removesuffix("\n")
