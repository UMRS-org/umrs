"""Cycle-3 memfix #2 (2026-10-22): a PDF or PPTX between READ_CAP (64 MiB)
and the 512 MiB upload cap is understood and embedded again.

Found by the mem review (``.stab-cycle3/memreview/memreview-v1-1``): after
cycle-3 P1, ``_read_bounded`` read a binary document whole only within
READ_CAP and refused a larger one by name, so an 80 MiB thesis that
processed before (read whole) failed understand, was dropped from the
chained embed and was recorded as a permanent embed failure, while the
upload still answered 200. Now such a document is streamed to a temporary
file in 1 MiB parts and its text is extracted from there: pypdf reads only
the objects the pages use, and a deck is copied without its media first
(python-pptx loads every part's bytes).
"""

from __future__ import annotations

import io
import os
import tracemalloc
import zipfile
import zlib
from typing import Any

import pytest
from tests.test_c3_knowledge_bounded_reads import _S3
from umrs.data_catalog import extract
from umrs.jobs import knowledge_adapters as ka
from umrs.knowledge import canonical_identity
from umrs.knowledge import office_extract as oe

_TEXT = "Thesis chapter one: quantum materials"
_KEY = ("kb", "projects/p/knowledge/artifacts/h")


def _pdf(pad: int, text: str = _TEXT) -> bytes:
    """A valid one-page PDF showing *text*, plus *pad* bytes of an unused
    (incompressible) stream object — a figure the page never draws."""
    shown = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
    filler = os.urandom(pad)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(shown) + shown + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(filler) + filler + b"\nendstream",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.write(b"".join(b"%010d 00000 n \n" % offset for offset in offsets))
    out.write(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    )
    return out.getvalue()


def _pdf_with_figures(pages: int, image_bytes: int) -> bytes:
    """*pages* text pages, each drawing its own raw RGB image."""
    side = int((image_bytes / 3) ** 0.5)
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    kids = []
    for page in range(pages):
        number = 4 + 3 * page
        kids.append(b"%d 0 R" % number)
        objects.update(_figure_page(number, side, f"{_TEXT}, page {page + 1}"))
    objects[2] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), pages)
    return _pdf_file(objects)


def _figure_page(number: int, side: int, text: str) -> dict[int, bytes]:
    shown = f"q {side} 0 0 {side} 0 0 cm /Im0 Do Q BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
    image = os.urandom(side * side * 3)
    return {
        number: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R"
        b" /Resources << /Font << /F1 3 0 R >> /XObject << /Im0 %d 0 R >> >> >>"
        % (number + 1, number + 2),
        number + 1: _stream(b"", shown.encode()),
        number + 2: _stream(
            b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB"
            b" /BitsPerComponent 8 " % (side, side),
            image,
        ),
    }


def _stream(fields: bytes, data: bytes) -> bytes:
    return b"<< %s/Length %d >>\nstream\n" % (fields, len(data)) + data + b"\nendstream"


def _pdf_file(objects: dict[int, bytes]) -> bytes:
    out = io.BytesIO()
    out.write(b"%PDF-1.7\n")
    offsets = {}
    for number in sorted(objects):
        offsets[number] = out.tell()
        out.write(b"%d 0 obj\n" % number + objects[number] + b"\nendobj\n")
    xref, size = out.tell(), max(objects) + 1
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % size)
    out.write(b"".join(b"%010d 00000 n \n" % offsets.get(n, 0) for n in range(1, size)))
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref))
    return out.getvalue()


def _png(side: int) -> bytes:
    """An incompressible RGB PNG of side x side pixels."""
    raw = b"".join(b"\x00" + os.urandom(side * 3) for _ in range(side))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return len(data).to_bytes(4, "big") + body + zlib.crc32(body).to_bytes(4, "big")

    header = side.to_bytes(4, "big") * 2 + b"\x08\x02\x00\x00\x00"
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 0))
        + chunk(b"IEND", b"")
    )


def _pptx(image_side: int) -> bytes:
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Graphene membranes"
    slide.placeholders[1].text = _TEXT
    slide.shapes.add_picture(io.BytesIO(_png(image_side)), Inches(1), Inches(1))
    out = io.BytesIO()
    deck.save(out)
    return out.getvalue()


def _pptx_with_expanded_slide() -> bytes:
    """Keep a valid deck, but make one slide XML part expand past the caps."""
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(_pptx(256))) as source, zipfile.ZipFile(
        output, "w"
    ) as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == "ppt/slides/slide1.xml":
                marker = b"<a:t>Graphene membranes</a:t>"
                assert marker in data
                data = data.replace(
                    marker, b"<a:t>" + b"x" * (32 * 1024) + b"</a:t>", 1
                )
            target.writestr(info, data)
    return output.getvalue()


def _source(name: str) -> dict[str, Any]:
    return {"artifact_id": "art-1", "source_ref": _KEY[1], "metadata": {"source_name": name}}


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(ka, "_UNDERSTAND_PREFIX_BYTES", 1024)
    monkeypatch.setattr(canonical_identity, "READ_CAP", 4096)


def test_understand_extracts_a_pdf_past_read_cap_from_disk(small_cap):
    s3 = _S3({_KEY: _pdf(64 * 1024)})
    result = ka.KnowledgeUnderstandResult()
    content = ka._understand_bytes(s3, "kb", _source("thesis.pdf"), result)
    assert result.failed_items == []
    assert content is not None and _TEXT in content.decode()
    assert max(s3.reads) <= ka._STREAM_PART_BYTES


def test_embed_reads_the_text_of_a_pdf_past_read_cap(small_cap):
    s3 = _S3({_KEY: _pdf(ka._embed_read_bytes() + 64 * 1024)})
    result = ka.KnowledgeEmbedResult()
    text = ka._artifact_text(_source("thesis.pdf"), s3, "kb", result)
    assert result.failed_items == [] and text is not None and _TEXT in text


def test_a_deck_past_read_cap_gives_the_text_of_the_whole_deck(small_cap):
    deck = _pptx(256)
    s3 = _S3({_KEY: deck})
    result = ka.KnowledgeUnderstandResult()
    content = ka._understand_bytes(s3, "kb", _source("talk.pptx"), result)
    assert result.failed_items == [] and content is not None
    whole, _tags = extract._extract_pptx_detailed(deck)
    assert content.decode() == whole and _TEXT in whole


def _large_office(
    parts: dict[str, bytes], *, xml_compression: int = zipfile.ZIP_STORED
) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as package:
        for name, content in parts.items():
            package.writestr(name, content, compress_type=xml_compression)
        package.writestr("padding.bin", b"0" * 4096)
    return output.getvalue()


def test_large_docx_and_xlsx_are_extracted_from_spooled_files(small_cap, monkeypatch):
    monkeypatch.setattr(ka, "_embed_read_bytes", lambda: 1024)
    word = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    sheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    documents = {
        "report.docx": _large_office(
            {
                "word/header1.xml": (
                    f'<w:hdr xmlns:w="{word}"><w:p><w:r><w:t>Header text.</w:t>'
                    "</w:r></w:p></w:hdr>"
                ).encode(),
                "word/document.xml": (
                    f'<w:document xmlns:w="{word}"><w:body><w:p><w:r><w:t>'
                    "Body text.</w:t></w:r></w:p></w:body></w:document>"
                ).encode(),
            }
        ),
        "book.xlsx": _large_office(
            {
                "xl/worksheets/sheet2.xml": (
                    f'<worksheet xmlns="{sheet}"><sheetData><row><c t="inlineStr">'
                    "<is><t>Second sheet.</t></is></c></row></sheetData></worksheet>"
                ).encode(),
                "xl/sharedStrings.xml": (
                    f'<sst xmlns="{sheet}"><si><t>Shared text.</t></si></sst>'
                ).encode(),
                "xl/worksheets/sheet1.xml": (
                    f'<worksheet xmlns="{sheet}"><sheetData><row><c t="s"><v>0</v>'
                    '</c><c t="inlineStr"><is><t>First sheet inline.</t></is></c>'
                    "</row></sheetData></worksheet>"
                ).encode(),
            }
        ),
    }
    expected = {
        "report.docx": "Body text.\nHeader text.",
        "book.xlsx": "Shared text.\tFirst sheet inline.\nSecond sheet.",
    }

    def no_pptx(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("DOCX/XLSX must not use the PPTX extractor")

    def no_whole_fetch(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("DOCX/XLSX must not be fetched whole a second time")

    monkeypatch.setattr(extract, "_pptx_text", no_pptx)
    monkeypatch.setattr(extract, "extract_document_file", no_pptx)
    monkeypatch.setattr(ka, "_fetch_artifact_bytes", no_whole_fetch)
    for name, content in documents.items():
        assert len(content) > 1024
        s3 = _S3({_KEY: content})
        understood = ka.KnowledgeUnderstandResult()
        extracted = ka._understand_bytes(s3, "kb", _source(name), understood)
        assert understood.failed_items == []
        assert extracted is not None and extracted.decode() == expected[name]

        embedded = ka.KnowledgeEmbedResult()
        embedded_content = ka._embed_bytes(_source(name), s3, "kb", embedded)
        assert embedded_content == expected[name].encode()
        assert embedded.failed_items == []
        assert max(s3.reads) <= ka._STREAM_PART_BYTES


def _expanding_office(kind: str) -> tuple[bytes, str]:
    if kind == "docx":
        document = (
            b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            b"<w:body><w:p><w:r><w:t>"
            + b"D" * 512
            + b"</w:t></w:r></w:p></w:body></w:document>"
        )
        header = (
            b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            b"<w:p><w:r><w:t>"
            + b"H" * 512
            + b"</w:t></w:r></w:p></w:hdr>"
        )
        content = _large_office(
            {"word/document.xml": document, "word/header1.xml": header},
            xml_compression=zipfile.ZIP_DEFLATED,
        )
        return content, "D" * 512 + "\n" + "H" * 512
    shared = (
        b'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b"<si><t>" + b"S" * 512 + b"</t></si></sst>"
    )
    worksheet = (
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row><c t="inlineStr"><is><t>'
        + b"W" * 512
        + b"</t></is></c></row></sheetData></worksheet>"
    )
    content = _large_office(
        {"xl/sharedStrings.xml": shared, "xl/worksheets/sheet1.xml": worksheet},
        xml_compression=zipfile.ZIP_DEFLATED,
    )
    return content, "W" * 512


def _assert_permanent_office_refusal(result: ka.KnowledgeEmbedResult) -> None:
    (failed,) = result.failed_items
    assert failed["artifact_id"] == "art-1"
    assert failed["permanent"] is True
    assert "no extractable text" in failed["error"]


def _assert_bounded_office_reads(reads: list[tuple[int, int]], cap: int) -> None:
    assert reads
    assert all(0 <= size <= cap + 1 for size, _length in reads)
    assert sum(length for _size, length in reads) <= cap + 1


def _assert_bounded_pptx_reads(
    reads: list[tuple[str, int, int]], member_cap: int, total_cap: int
) -> None:
    assert reads
    read_cap = min(member_cap, total_cap)
    assert all(0 <= size <= read_cap + 1 for _name, size, _length in reads)
    slide_reads = [
        length for name, _size, length in reads if name == "ppt/slides/slide1.xml"
    ]
    assert sum(slide_reads) <= member_cap + 1
    assert sum(length for _name, _size, length in reads) <= total_cap + 1


@pytest.mark.parametrize("kind", ["docx", "xlsx"])
@pytest.mark.parametrize("budget", ["member", "aggregate"])
def test_office_zip_member_over_uncompressed_cap_is_refused(
    kind, budget, small_cap, monkeypatch
):
    content, expected = _expanding_office(kind)
    assert oe.extract_office_file(kind, io.BytesIO(content)) == (expected, [])

    member_cap, total_cap = {"member": (256, 4096), "aggregate": (2048, 768)}[budget]
    monkeypatch.setenv(oe._OFFICE_XML_MEMBER_MAX_ENV, str(member_cap))
    monkeypatch.setenv(oe._OFFICE_XML_TOTAL_MAX_ENV, str(total_cap))
    reads = []
    real_read = zipfile.ZipExtFile.read

    def record_read(self, size=-1):
        data = real_read(self, size)
        reads.append((size, len(data)))
        return data

    monkeypatch.setattr(zipfile.ZipExtFile, "read", record_read)
    monkeypatch.setattr(ka, "_embed_read_bytes", lambda: 1024)
    name = f"expanding.{kind}"
    result = ka.KnowledgeEmbedResult()
    assert ka._embed_bytes(_source(name), _S3({_KEY: content}), "kb", result) is None

    _assert_permanent_office_refusal(result)
    cap = min(member_cap, total_cap)
    _assert_bounded_office_reads(reads, cap)


@pytest.mark.parametrize(
    ("member_cap", "total_cap"),
    [(16 * 1024, 1024 * 1024), (64 * 1024, 96 * 1024)],
    ids=["member", "aggregate"],
)
def test_pptx_xml_member_over_uncompressed_cap_is_refused(
    small_cap, monkeypatch, member_cap, total_cap
):
    content = _pptx_with_expanded_slide()
    monkeypatch.setenv(oe._OFFICE_XML_MEMBER_MAX_ENV, str(member_cap))
    monkeypatch.setenv(oe._OFFICE_XML_TOTAL_MAX_ENV, str(total_cap))
    reads = []
    real_read = zipfile.ZipExtFile.read

    def record_read(self, size=-1):
        data = real_read(self, size)
        reads.append((self.name, size, len(data)))
        return data

    monkeypatch.setattr(zipfile.ZipExtFile, "read", record_read)
    monkeypatch.setattr(ka, "_embed_read_bytes", lambda: 1024)
    result = ka.KnowledgeEmbedResult()
    assert (
        ka._embed_bytes(
            _source("expanding.pptx"), _S3({_KEY: content}), "kb", result
        )
        is None
    )

    _assert_permanent_office_refusal(result)
    _assert_bounded_pptx_reads(reads, member_cap, total_cap)


def test_a_pdf_with_no_text_past_read_cap_fails_by_name(small_cap):
    s3 = _S3({_KEY: _pdf(ka._embed_read_bytes() + 4096, text="")})
    result = ka.KnowledgeEmbedResult()
    assert ka._embed_bytes(_source("scan.pdf"), s3, "kb", result) is None
    (failed,) = result.failed_items
    assert "no extractable text" in failed["error"] and failed["permanent"]


def test_a_pdf_past_the_spool_cap_fails_by_name(small_cap, monkeypatch):
    monkeypatch.setattr(ka, "_DOCUMENT_SPOOL_MAX", 32 * 1024)
    s3 = _S3({_KEY: _pdf(64 * 1024)})
    result = ka.KnowledgeUnderstandResult()
    assert ka._understand_bytes(s3, "kb", _source("thesis.pdf"), result) is None
    assert "too large to extract" in result.failed_items[0]["error"]
    assert sum(s3.reads) <= 1025  # the ranged head only


def _peak_while(call: Any) -> tuple[Any, int]:
    tracemalloc.start()
    try:
        out = call()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(
    ("name", "make"),
    [
        ("thesis.pdf", lambda: _pdf(24 << 20)),
        ("figures.pdf", lambda: _pdf_with_figures(8, 3 << 20)),
        ("talk.pptx", lambda: _pptx(2900)),
    ],
)
def test_a_large_document_is_extracted_in_bounded_memory(small_cap, name, make):
    """A 24 MiB document: its bytes never enter memory whole."""
    body = make()
    assert len(body) > 20 << 20
    s3 = _S3({_KEY: body})
    result = ka.KnowledgeUnderstandResult()
    content, peak = _peak_while(lambda: ka._understand_bytes(s3, "kb", _source(name), result))
    assert result.failed_items == [] and _TEXT in content.decode()
    assert peak < 8 << 20, peak


# The spool is the disk under UMRS_KNOWLEDGE_SPOOL_DIR (else the temp dir). A
# spool dir that does not exist, is not writable or is full raised out of the
# bounded read (fixverify memfix-r3, 2026-10-22): one document failed the
# whole understand or embed run and every retrieval passage it held. Now that
# document alone is unavailable — a transient failure, retried — and the
# reason is logged with the spool dir.
@pytest.mark.parametrize(
    ("name", "make"), [("thesis.pdf", lambda: _pdf(64 * 1024)), ("talk.pptx", lambda: _pptx(256))]
)
def test_a_spool_dir_that_is_missing_fails_that_document_only(
    small_cap, monkeypatch, tmp_path, caplog, name, make
):
    missing = tmp_path / "no-such-spool"
    monkeypatch.setattr(ka, "_embed_read_bytes", lambda: 1024)
    monkeypatch.setenv(ka._SPOOL_DIR_ENV, str(missing))
    s3 = _S3({_KEY: make()})
    understood = ka.KnowledgeUnderstandResult()
    assert ka._understand_bytes(s3, "kb", _source(name), understood) is None
    embedded = ka.KnowledgeEmbedResult()
    assert ka._embed_bytes(_source(name), s3, "kb", embedded) is None
    for result in (understood, embedded):
        (failed,) = result.failed_items
        assert failed["permanent"] is False, failed
    assert ka.read_chunked_bytes(s3, "kb", _KEY[1], name) is None
    assert str(missing) in caplog.text and ka._SPOOL_DIR_ENV in caplog.text


def test_a_full_spool_disk_fails_that_document_only(small_cap, monkeypatch, caplog):
    class _Full:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _Full:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def write(self, _data: bytes) -> int:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(ka.tempfile, "TemporaryFile", _Full)
    s3 = _S3({_KEY: _pdf(64 * 1024)})
    result = ka.KnowledgeUnderstandResult()
    assert ka._understand_bytes(s3, "kb", _source("thesis.pdf"), result) is None
    (failed,) = result.failed_items
    assert failed["permanent"] is False
    assert "No space left on device" in caplog.text and "spool" in caplog.text


# A deck is first copied, without its media, to a second spool file (the
# slim copy). A full disk there was caught with the deck's bad-zip errors
# and recorded as the PERMANENT refusal "document with no extractable text"
# (fixverify memfix-r3 round 2): a deck with text, never retried. It is the
# spool disk, like the first copy: transient, and logged as the spool.
def test_a_full_disk_under_the_slim_deck_copy_fails_that_deck_transiently(
    small_cap, monkeypatch, caplog
):
    import tempfile as real_tempfile
    from types import SimpleNamespace

    class _FullSlim:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._file = real_tempfile.TemporaryFile(*args, **kwargs)  # noqa: SIM115 — closed in __exit__

        def __enter__(self) -> _FullSlim:
            return self

        def __exit__(self, *exc: object) -> None:
            self._file.close()

        def write(self, _data: bytes) -> int:
            raise OSError(28, "No space left on device")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._file, name)

    monkeypatch.setattr(extract, "tempfile", SimpleNamespace(TemporaryFile=_FullSlim))
    monkeypatch.setattr(ka, "_embed_read_bytes", lambda: 1024)
    s3 = _S3({_KEY: _pptx(256)})
    understood = ka.KnowledgeUnderstandResult()
    assert ka._understand_bytes(s3, "kb", _source("talk.pptx"), understood) is None
    embedded = ka.KnowledgeEmbedResult()
    assert ka._embed_bytes(_source("talk.pptx"), s3, "kb", embedded) is None
    for result in (understood, embedded):
        (failed,) = result.failed_items
        assert failed["error"] == "artifact content unavailable", failed
        assert failed["permanent"] is False, failed
    assert ka.read_chunked_bytes(s3, "kb", _KEY[1], "talk.pptx") is None
    assert "No space left on device" in caplog.text and ka._SPOOL_DIR_ENV in caplog.text


def test_a_deck_that_is_not_a_zip_is_still_refused_by_name(small_cap, monkeypatch):
    monkeypatch.setattr(ka, "_embed_read_bytes", lambda: 1024)
    s3 = _S3({_KEY: b"PK\x03\x04" + b"not a zip" * 2048})
    result = ka.KnowledgeEmbedResult()
    assert ka._embed_bytes(_source("talk.pptx"), s3, "kb", result) is None
    (failed,) = result.failed_items
    assert failed["permanent"] is True and "no extractable text" in failed["error"]
