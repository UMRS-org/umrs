"""File-backed Office extraction for knowledge documents spooled to disk.

Setting owner: the D-14 knowledge-extraction maintainer. End date: 2027-06-30,
or earlier when these limits move into the site's documented extraction config.
"""

from __future__ import annotations

import os
import zipfile
from typing import BinaryIO

from umrs.data_catalog.extract import (
    _DOCX_READ_CHUNK,
    _DOCX_XML_LIMIT,
    _docx_part_names,
    _docx_text,
    _max_document_text_chars,
    _xlsx_shared_strings,
    _xlsx_worksheet_text,
)

_OFFICE_XML_MEMBER_MAX_ENV = "UMRS_KNOWLEDGE_OFFICE_XML_MEMBER_MAX_BYTES"
_OFFICE_XML_TOTAL_MAX_ENV = "UMRS_KNOWLEDGE_OFFICE_XML_TOTAL_MAX_BYTES"
_OFFICE_XML_MEMBER_MAX_DEFAULT = _DOCX_XML_LIMIT
_OFFICE_XML_TOTAL_MAX_DEFAULT = 64 * 1024 * 1024


def _env_cap(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def _office_xml_member_max() -> int:
    # The shared parser keeps its original ceiling as a second line of defence.
    return min(
        _env_cap(_OFFICE_XML_MEMBER_MAX_ENV, _OFFICE_XML_MEMBER_MAX_DEFAULT),
        _DOCX_XML_LIMIT,
    )


class _OfficeXmlLimitError(ValueError):
    """An Office XML member or the package's XML total is too large."""


class _OfficeXmlBudget:
    def __init__(self) -> None:
        self.member_max = _office_xml_member_max()
        self.total_max = _env_cap(
            _OFFICE_XML_TOTAL_MAX_ENV, _OFFICE_XML_TOTAL_MAX_DEFAULT
        )
        self.total = 0

    def reader(self, source: BinaryIO) -> _BoundedOfficeXmlReader:
        return _BoundedOfficeXmlReader(source, self)


class _BoundedOfficeXmlReader:
    """Charge decompressed bytes without ever asking ZIP for an unbounded read."""

    def __init__(self, source: BinaryIO, budget: _OfficeXmlBudget) -> None:
        self._source = source
        self._budget = budget
        self._count = 0

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if size is None or size < 0:
            size = _DOCX_READ_CHUNK
        remaining = min(
            self._budget.member_max - self._count,
            self._budget.total_max - self._budget.total,
        )
        size = max(1, min(size, _DOCX_READ_CHUNK, remaining + 1))
        data = self._source.read(size)
        self._count += len(data)
        self._budget.total += len(data)
        if self._count > self._budget.member_max:
            raise _OfficeXmlLimitError("Office XML member exceeds its byte limit")
        if self._budget.total > self._budget.total_max:
            raise _OfficeXmlLimitError("Office XML package exceeds its byte limit")
        return data


def extract_office_file(kind: str, spool: BinaryIO) -> tuple[str, list[str]]:
    """Extract a DOCX or XLSX from a seekable file without reading it whole."""
    try:
        with zipfile.ZipFile(spool) as package:
            budget = _OfficeXmlBudget()
            if kind == "docx":
                text = _docx_file_text(package, budget)
            elif kind == "xlsx":
                text = _xlsx_file_text(package, budget)
            else:
                return "", ["extract_unsupported"]
    except Exception:  # noqa: BLE001 — malformed Office is an extraction failure
        return "", ["extract_failed"]
    if not text.strip():
        return "", ["extract_empty"]
    return text, []


def _docx_file_text(package: zipfile.ZipFile, budget: _OfficeXmlBudget) -> str:
    names = set(package.namelist())
    limit = _max_document_text_chars()
    parts: list[str] = []
    length = 0
    for name in _docx_part_names(names):
        with package.open(name) as document:
            available = max(0, limit - length - (1 if parts else 0))
            part_text = _docx_text(budget.reader(document), available)
        if part_text:
            if parts:
                parts.append("\n")
                length += 1
            parts.append(part_text)
            length += len(part_text)
    return "".join(parts)[:limit]


def _xlsx_file_text(package: zipfile.ZipFile, budget: _OfficeXmlBudget) -> str:
    names = package.namelist()
    shared_strings: list[str] | None = None
    if "xl/sharedStrings.xml" in names:
        with package.open("xl/sharedStrings.xml") as shared:
            shared_strings = _xlsx_shared_strings(budget.reader(shared))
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
            length += _xlsx_worksheet_text(
                budget.reader(worksheet), shared_strings, parts, limit - length
            )
    return "".join(parts)[:limit].removesuffix("\n")
