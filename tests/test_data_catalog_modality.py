"""Tests for modality detection and text extraction."""

import io
import json
import zipfile
from xml.etree import ElementTree

import pytest
import umrs.data_catalog.extract as extraction
from umrs.data_catalog.extract import extract_content
from umrs.data_catalog.modality import detect_modality, filename_signals


def test_detect_modality_text():
    assert detect_modality("notes.txt", b"hello world") == "text"


def test_detect_modality_json():
    assert detect_modality("data.json", b'{"a": 1}') == "structured"


def test_detect_modality_pdf_magic():
    assert detect_modality("doc.pdf", b"%PDF-1.4\n") == "document"


@pytest.mark.parametrize(
    "content",
    [
        b"BM\x00\x00\x00\x00",
        b"II*\x00\x00\x00\x00\x00",
        b"MM\x00*\x00\x00\x00\x00",
    ],
)
def test_bmp_and_tiff_magic_bytes_are_images(content):
    assert detect_modality("image", content) == "image"


def test_riff_wave_magic_is_audio_without_a_filename_suffix():
    assert detect_modality("recording", b"RIFF$\x00\x00\x00WAVEfmt ") == "audio"


@pytest.mark.parametrize(
    "content",
    [
        b"FORM\x00\x00\x00\x04AIFF",
        b"FORM\x00\x00\x00\x04AIFC",
        (
            b".snd\x00\x00\x00\x18\xff\xff\xff\xff"
            b"\x00\x00\x00\x03\x00\x00\xac\x44\x00\x00\x00\x01"
        ),
    ],
)
def test_aiff_and_au_audio_are_detected_from_magic_bytes(content):
    assert detect_modality("payload", content) == "audio"


@pytest.mark.parametrize(
    "content",
    [
        b"FOR",
        b"FORM\x00\x00\x00",
        b"FORM\x00\x00\x00\x04AIF",
        b"FORM\x00\x00\x00\x04ILBM",
        b".sn",
        b".snd",
        b".snd\x00\x00\x00\x18",
    ],
)
def test_aiff_and_au_truncated_or_unrelated_headers_are_not_audio(content):
    assert detect_modality("payload", content) != "audio"


def test_aac_audio_is_detected_from_extension_and_adts_magic():
    assert detect_modality("recording.aac", b"") == "audio"

    adts_header = b"\xff\xf1\x50\x80\x02\x1f\xfc"
    assert detect_modality("recording", adts_header + b"\x00" * 9) == "audio"


def test_image_exif_extraction_is_bounded():
    from PIL import Image

    image = Image.new("RGB", (8, 6), "white")
    exif = Image.Exif()
    exif[270] = "ordinary description"
    for tag_id in range(40000, 40030):
        exif[tag_id] = "x" * 10_000 if tag_id == 40000 else f"value-{tag_id}"
    output = io.BytesIO()
    image.save(output, format="JPEG", exif=exif)

    _summary, text, tags = extract_content("bounded.jpg", output.getvalue())

    assert (len(text) <= 4_000, text.count("exif:"), tags) == (True, 20, [])
    assert all(
        (
            "format=JPEG" in text,
            "size=(8, 6)" in text,
            "exif:270=ordinary description" in text,
            "exif:40000=" in text,
            "x" * 201 not in text,
            "exif:40029=" not in text,
        )
    )

    sequence_image = Image.new("RGB", (8, 6), "white")
    sequence_exif = Image.Exif()
    sequence_exif[40000] = tuple(range(1_000_000))
    sequence_output = io.BytesIO()
    sequence_image.save(sequence_output, format="TIFF", exif=sequence_exif)

    _, sequence_text, _ = extract_content("bounded.tif", sequence_output.getvalue())

    assert len(sequence_text) <= 4_000
    assert "exif:40000=(0, 1, 2, 3, 4, 5, 6, 7, ...)" in sequence_text


def test_riff_magic_preserves_webp_avi_and_unknown_form_fallback():
    assert detect_modality("image", b"RIFF$\x00\x00\x00WEBPVP8 ") == "image"
    assert detect_modality("clip", b"RIFF$\x00\x00\x00AVI LIST") == "video"
    assert detect_modality("unknown", b"RIFF$\x00\x00\x00XXXXdata") == "video"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00", "video"),
        (b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00", "video"),
        (b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00", "audio"),
        (b"\x00\x00\x00\x18ftypM4P \x00\x00\x00\x00", "audio"),
        (b"\x00\x00\x00\x18ftypqt  \x00\x00\x00\x00", "video"),
        (b"RIFF$\x00\x00\x00WAVEfmt ", "audio"),
        (b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio"),
        (b"\xff\xfb\x90\x64\x00\x00\x00\x00", "audio"),
        (b"fLaC\x00\x00\x00\x22", "audio"),
        (b"OggS\x00\x02\x00\x00", "audio"),
        (b"\x00\x00\x00\x18ftyp", "text"),
        (b"\xff\xfb", "binary"),
        (b"\xff\xfb\x9f\x64", "binary"),
        (b"\xff\xfb\x9c\x64", "binary"),
        (b"Ogg", "text"),
    ],
)
def test_mp4_and_audio_magic_bytes_without_suffix(content, expected):
    assert detect_modality("payload", content) == expected


def test_ogg_theora_is_video_without_filename_hint():
    content = (
        b"OggS\x00\x02"
        + b"\x00" * 20
        + b"\x01\x2a"
        + b"\x80theora"
        + b"\x00" * 35
    )
    assert detect_modality("payload", content) == "video"


def test_ogg_vorbis_remains_audio():
    content = (
        b"OggS\x00\x02"
        + b"\x00" * 20
        + b"\x01\x1e"
        + b"\x01vorbis"
        + b"\x00" * 23
    )
    assert detect_modality("payload", content) == "audio"


def test_ogg_vorbis_comment_cannot_impersonate_theora():
    identification_page = (
        b"OggS\x00\x02"
        + b"\x00" * 20
        + b"\x01\x1e"
        + b"\x01vorbis"
        + b"\x00" * 23
    )
    vendor = b"vendor"
    comment = "TITLE=\u0080theora".encode()
    comment_packet = (
        b"\x03vorbis"
        + len(vendor).to_bytes(4, "little")
        + vendor
        + (1).to_bytes(4, "little")
        + len(comment).to_bytes(4, "little")
        + comment
        + b"\x01"
    )
    comment_page = (
        b"OggS\x00\x00"
        + b"\x00" * 20
        + b"\x01"
        + bytes([len(comment_packet)])
        + comment_packet
    )

    assert detect_modality("payload", identification_page + comment_page) == "audio"


@pytest.mark.parametrize(
    "content",
    [
        b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00",
        bytes.fromhex(
            "1a45dfa3a3"
            "42868101"
            "42f78101"
            "42f28104"
            "42f38108"
            "4282886d6174726f736b61"
            "42878104"
            "42858102"
        ),
        bytes.fromhex(
            "1a45dfa39f"
            "42868101"
            "42f78101"
            "42f28104"
            "42f38108"
            "4282847765626d"
            "42878104"
            "42858102"
        ),
    ],
)
def test_magic_bytes_detect_video_containers(content):
    if content.startswith(b"\x1a\x45\xdf\xa3"):
        assert len(content) == 5 + (content[4] & 0x7F)
    assert detect_modality("payload", content) == "video"
    assert detect_modality("payload.bin", content) == "video"


def test_detects_flv_and_mpeg_program_stream_magic():
    assert detect_modality("payload", b"FLV\x01\x05\x00\x00\x00\x09") == "video"
    assert detect_modality("payload", b"\x00\x00\x01\xba" + b"\x00" * 8) == "video"
    assert detect_modality("movie.flv", b"") == "video"
    assert detect_modality("movie.mpg", b"") == "video"
    assert detect_modality("movie.mpeg", b"") == "video"
    assert detect_modality("payload.bin", b"\x00\x01\x02\x03\xff") == "binary"


@pytest.mark.parametrize(
    "content",
    [
        b"\x1a\x45\xdf\xa3",
        bytes.fromhex("1a45dfa38b"),
        bytes.fromhex("1a45dfa38b4282"),
        bytes.fromhex("1a45dfa386428283617669"),
        bytes.fromhex("1a45dfa38c4282886d6174726f736b61"),
        bytes.fromhex("1a45dfa38b4282896d6174726f736b61"),
        bytes.fromhex("1a45dfa3ff4282886d6174726f736b61"),
    ],
)
def test_ebml_magic_requires_a_complete_recognized_doctype(content):
    assert detect_modality("payload", content) == "binary"


@pytest.mark.parametrize(
    "content",
    [
        bytes.fromhex("1a45dfa3884282847765626d00"),
        bytes.fromhex("1a45dfa3884282847765626d42"),
    ],
)
def test_ebml_video_requires_a_valid_complete_header(content):
    assert detect_modality("payload", content) == "binary"


def test_ebml_video_header_beyond_magic_probe():
    content = (
        bytes.fromhex("1a45dfa3500e")
        + bytes.fromhex("428284")
        + b"webm"
        + bytes.fromhex("ec5004")
        + b"\x00" * 4100
    )
    assert len(content) == 4116
    assert detect_modality("payload", content) == "video"


def test_filename_signals():
    signals = filename_signals("proj/run_01_results.csv")
    assert "run_01_results.csv" in signals
    assert "run" in signals or "01" in signals


def test_extract_json_summary():
    payload = {"experiment": "alpha", "value": 42}
    summary, text, tags = extract_content("out.json", json.dumps(payload).encode())
    assert "alpha" in summary or "experiment" in text
    assert "experiment" in tags or summary


def test_csv_extraction_stops_after_retained_rows(monkeypatch):
    content = (
        "name,value\n"
        + "".join(f"row-{index},{index}\n" for index in range(250))
    ).encode()
    real_reader = extraction.csv.reader

    def guarded_reader(*args, **kwargs):
        for index, row in enumerate(real_reader(*args, **kwargs)):
            if index >= 201:
                raise AssertionError("consumed a row beyond the retention prefix")
            yield row

    monkeypatch.setattr(extraction.csv, "reader", guarded_reader)

    _, text, tags = extract_content("catalog.csv", content)

    assert text == "name,value\n" + "\n".join(
        f"row-{index},{index}" for index in range(199)
    )
    assert tags == [
        "name",
        "value",
        "row-0",
        "row-1",
        "row-2",
        "row-3",
        "row-4",
        "0",
        "1",
        "2",
        "3",
        "4",
    ]


def _pptx_bytes(slide_text: str = "", notes_text: str = "") -> bytes:
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    if slide_text:
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(2)).text = slide_text
    if notes_text:
        slide.notes_slide.notes_text_frame.text = notes_text
    output = io.BytesIO()
    deck.save(output)
    return output.getvalue()


def _pptx_without_notes_body(content: bytes) -> bytes:
    """Remove the notes body placeholder while keeping a valid notes slide."""
    namespace = "http://schemas.openxmlformats.org/presentationml/2006/main"
    names = {"p": namespace}
    output = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(content)) as source, zipfile.ZipFile(output, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename.startswith("ppt/notesSlides/notesSlide") and info.filename.endswith(
                ".xml"
            ):
                root = ElementTree.fromstring(data)
                for parent in root.iter():
                    for child in list(parent):
                        placeholder = child.find("./p:nvSpPr/p:nvPr/p:ph", names)
                        if (
                            child.tag == f"{{{namespace}}}sp"
                            and placeholder is not None
                            and placeholder.get("type") == "body"
                        ):
                            parent.remove(child)
                data = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
            target.writestr(info, data)
    return output.getvalue()


def test_pptx_speaker_notes_are_searchable():
    content = _pptx_bytes(
        slide_text="Visible slide text.",
        notes_text="The speaker notes contain the unique catalog term.",
    )

    summary, text, tags = extract_content("talk.pptx", content)

    assert text == "Visible slide text.\nThe speaker notes contain the unique catalog term."
    assert "unique catalog term" in summary
    assert tags == []


def test_pptx_notes_only_deck_has_extractable_text():
    content = _pptx_bytes(notes_text="Notes-only deck content.")

    summary, text, tags = extract_content("notes-only.pptx", content)

    assert text == "Notes-only deck content."
    assert summary == "Notes-only deck content."
    assert tags == []


def test_pptx_speaker_notes_use_the_document_text_cap(monkeypatch):
    monkeypatch.setenv("UMRS_DATA_CATALOG_MAX_DOCUMENT_TEXT_CHARS", "1000")
    slide_text = "v" * 600
    notes_text = "n" * 600
    content = _pptx_bytes(slide_text=slide_text, notes_text=notes_text)

    _summary, text, tags = extract_content("capped.pptx", content)

    assert text == (slide_text + "\n" + notes_text)[:1000]
    assert tags == []


def test_malformed_pptx_is_an_extraction_failure():
    summary, text, tags = extract_content("broken.pptx", b"not a PPTX ZIP")

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def test_pptx_visible_text_survives_notes_without_body_placeholder():
    content = _pptx_without_notes_body(
        _pptx_bytes(slide_text="Visible slide text.", notes_text="Notes to remove.")
    )

    summary, text, tags = extract_content("no-notes-body.pptx", content)

    assert summary == "Visible slide text."
    assert text == "Visible slide text."
    assert tags == []


def _docx_bytes(document_xml: bytes, extra_parts: dict[str, bytes] | None = None) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as package:
        package.writestr("word/document.xml", document_xml)
        for name, xml in (extra_parts or {}).items():
            package.writestr(name, xml)
    return output.getvalue()


def test_docx_text_is_extracted_for_catalog_search():
    content = _docx_bytes(
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body><w:p><w:r><w:t>Catalog searchable DOCX text.</w:t></w:r></w:p>"
        b"</w:body></w:document>"
    )

    assert detect_modality("report.docx", content) == "document"
    summary, text, tags = extract_content("report.docx", content)

    assert text == "Catalog searchable DOCX text."
    assert summary
    assert tags == []


def test_malformed_docx_is_an_extraction_failure():
    summary, text, tags = extract_content("broken.docx", b"not a DOCX ZIP")

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def test_malformed_docx_after_text_cap_is_an_extraction_failure(monkeypatch):
    monkeypatch.setenv("UMRS_DATA_CATALOG_MAX_DOCUMENT_TEXT_CHARS", "1000")
    content = _docx_bytes(
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body><w:p><w:r><w:t>" + b"x" * 1000 + b"</w:t></w:r></w:p>"
    )

    summary, text, tags = extract_content("broken.docx", content)

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def test_strict_docx_text_is_extracted():
    content = _docx_bytes(
        b'<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main">'
        b"<w:body><w:p><w:r><w:t>Strict DOCX text.</w:t></w:r></w:p>"
        b"</w:body></w:document>"
    )

    summary, text, tags = extract_content("strict.docx", content)

    assert text == "Strict DOCX text."
    assert summary
    assert tags == []


def test_docx_notes_and_headers_are_extracted_for_catalog_search():
    namespace = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

    def part(root: str, text: str) -> bytes:
        return (
            f'<w:{root} xmlns:w="{namespace}"><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:{root}>'
        ).encode()

    content = _docx_bytes(
        part("document", "Body catalog text."),
        {
            "word/footnotes.xml": part("footnotes", "Footnote catalog text."),
            "word/endnotes.xml": part("endnotes", "Endnote catalog text."),
            "word/header2.xml": part("hdr", "Second header text."),
            "word/header1.xml": part("hdr", "First header text."),
            "word/footer1.xml": part("ftr", "Footer catalog text."),
            "word/comments.xml": part("comments", "Not document text."),
            "word/header-not-text.xml": part("hdr", "Not a header part."),
            "word/headers/header3.xml": part("hdr", "Not a top-level header part."),
        },
    )

    summary, text, tags = extract_content("notes.docx", content)

    assert text == (
        "Body catalog text.\n"
        "Footnote catalog text.\n"
        "Endnote catalog text.\n"
        "First header text.\n"
        "Second header text.\n"
        "Footer catalog text."
    )
    assert "Body catalog text." in summary
    assert tags == []


def test_malformed_docx_optional_part_is_an_extraction_failure():
    content = _docx_bytes(
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body><w:p><w:r><w:t>Body text.</w:t></w:r></w:p></w:body></w:document>",
        {"word/header1.xml": b"<not-closed>"},
    )

    summary, text, tags = extract_content("broken-header.docx", content)

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def _xlsx_bytes(worksheet_xml: bytes, shared_strings_xml: bytes | None = None) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as package:
        package.writestr("xl/worksheets/sheet1.xml", worksheet_xml)
        if shared_strings_xml is not None:
            package.writestr("xl/sharedStrings.xml", shared_strings_xml)
    return output.getvalue()


def test_xlsx_extracts_shared_inline_and_numeric_cells():
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    content = _xlsx_bytes(
        f'<worksheet xmlns="{namespace}"><sheetData><row r="1">'
        '<c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="inlineStr"><is><t>Inline catalog cell</t></is></c>'
        '<c r="C1"><v>42</v></c>'
        "</row></sheetData></worksheet>".encode(),
        f'<sst xmlns="{namespace}" count="1" uniqueCount="1">'
        "<si><t>Shared catalog cell</t></si></sst>".encode(),
    )

    assert detect_modality("catalog.xlsx", content) == "document"
    summary, text, tags = extract_content("catalog.xlsx", content)

    assert text == "Shared catalog cell\tInline catalog cell\t42"
    assert summary == "Shared catalog cell Inline catalog cell 42"
    assert tags == []


def test_xlsx_formula_without_cached_value_remains_searchable():
    content = _xlsx_bytes(
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row r="1">'
        b'<c r="A1"><f>SUM(A2:A3)</f></c>'
        b'<c r="B1"><f/></c>'
        b'<c r="C1"><f>SUM(A2:A3)</f><v>6</v></c>'
        b"</row></sheetData></worksheet>"
    )

    summary, text, tags = extract_content("formulas.xlsx", content)

    assert text == "=SUM(A2:A3)\t\t6"
    assert summary == "=SUM(A2:A3) 6"
    assert tags == []


def test_xlsx_text_uses_the_document_cap(monkeypatch):
    monkeypatch.setenv("UMRS_DATA_CATALOG_MAX_DOCUMENT_TEXT_CHARS", "1000")
    content = _xlsx_bytes(
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row><c t="inlineStr"><is><t>' + b"x" * 1001 + b"</t></is></c>"
        b"</row></sheetData></worksheet>"
    )

    _summary, text, tags = extract_content("capped.xlsx", content)

    assert text == "x" * 1000
    assert tags == []


@pytest.mark.parametrize("part", ["sharedStrings", "worksheet"])
def test_xlsx_xml_parts_are_bounded(monkeypatch, part):
    monkeypatch.setattr(extraction, "_DOCX_XML_LIMIT", 128)
    worksheet = (
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row><c t="inlineStr"><is><t>cell</t></is></c></row>'
        b"</sheetData></worksheet>"
    )
    shared_strings = (
        b'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b"<si><t>shared</t></si></sst>"
    )
    if part == "worksheet":
        worksheet = worksheet.replace(b"cell", b"x" * 1000)
    else:
        shared_strings = shared_strings.replace(b"shared", b"x" * 1000)

    _, text, tags = extract_content(
        "bounded.xlsx", _xlsx_bytes(worksheet, shared_strings_xml=shared_strings)
    )

    assert text == ""
    assert tags == ["extract_failed"]


def test_malformed_xlsx_after_text_cap_is_an_extraction_failure(monkeypatch):
    monkeypatch.setenv("UMRS_DATA_CATALOG_MAX_DOCUMENT_TEXT_CHARS", "1000")
    content = _xlsx_bytes(
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row><c t="inlineStr"><is><t>' + b"x" * 1000 + b"</t></is></c>"
    )

    summary, text, tags = extract_content("broken.xlsx", content)

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def test_empty_xlsx_is_an_empty_extraction():
    content = _xlsx_bytes(
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b"<sheetData/></worksheet>"
    )

    summary, text, tags = extract_content("empty.xlsx", content)

    assert summary == ""
    assert text == ""
    assert tags == ["extract_empty"]


def test_xlsx_without_worksheet_is_an_extraction_failure():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as package:
        package.writestr("xl/sharedStrings.xml", b"<sst/>")

    summary, text, tags = extract_content("incomplete.xlsx", output.getvalue())

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def test_xlsx_shared_cell_without_shared_strings_is_an_extraction_failure():
    content = _xlsx_bytes(
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row><c t="s"><v>0</v></c></row></sheetData></worksheet>'
    )

    summary, text, tags = extract_content("incomplete.xlsx", content)

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


@pytest.mark.parametrize("reference", ["not-an-index", "-1", "1"])
def test_xlsx_invalid_shared_string_reference_is_an_extraction_failure(reference):
    content = _xlsx_bytes(
        (
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData><row><c t="s"><v>'
            + reference
            + '</v></c><c t="inlineStr"><is><t>valid inline</t></is></c>'
            "</row></sheetData></worksheet>"
        ).encode(),
        b'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b"<si><t>shared</t></si></sst>",
    )

    summary, text, tags = extract_content("invalid-reference.xlsx", content)

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]


def test_malformed_xlsx_is_an_extraction_failure():
    summary, text, tags = extract_content("broken.xlsx", b"not an XLSX ZIP")

    assert summary == ""
    assert text == ""
    assert tags == ["extract_failed"]
