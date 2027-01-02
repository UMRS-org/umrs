"""Decode only bounded PDF figure candidates into deterministic records."""

from __future__ import annotations

import hashlib
import io
import zlib

from PIL import Image
from pypdf import PdfReader
from test_pdf_figures_bounds import _serialize_pdf
from umrs.data_catalog.extract import extract_content
from umrs.knowledge.pdf_figures import extract_pdf_figures


def _jpeg(width: int = 32, height: int = 24, colour=(20, 80, 140)) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(stream, format="JPEG")
    return stream.getvalue()


def _image_pdf(
    data: bytes | None = None,
    image_filter: str = "/DCTDecode",
    width: int = 32,
    height: int = 24,
    images: list[tuple[bytes, str, int, int]] | None = None,
    indirect_length: bool = False,
) -> bytes:
    if images is None:
        images = [] if data is None else [(data, image_filter, width, height)]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    xobjects = []
    content = [b"BT /F1 12 Tf 12 180 Td (figure caption) Tj ET"]
    for index, (encoded, encoding, image_width, image_height) in enumerate(images):
        object_number = 5 + index
        xobjects.append(f"/Im{index} {object_number} 0 R".encode())
        content.append(
            f"q {image_width} 0 0 {image_height} 12 20 cm /Im{index} Do Q".encode()
        )
        length = "7 0 R" if indirect_length and index == 0 else str(len(encoded))
        objects.append(
            (
                f"<< /Type /XObject /Subtype /Image /Width {image_width} "
                f"/Height {image_height} /ColorSpace /DeviceRGB "
                f"/BitsPerComponent 8 /Filter {encoding} /Length {length} "
                ">>\nstream\n"
            ).encode()
            + encoded
            + b"\nendstream"
        )
    content_number = 5 + len(images)
    objects[2] = (
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] "
        b"/Resources << /Font << /F1 4 0 R >> /XObject << "
        + b" ".join(xobjects)
        + b" >> >> /Contents "
        + str(content_number).encode()
        + b" 0 R >>"
    )
    body = b"\n".join(content)
    objects.append(f"<< /Length {len(body)} >>\nstream\n".encode() + body + b"\nendstream")
    if indirect_length:
        objects.append(str(len(images[0][0])).encode())
    return _serialize_pdf(objects)


def _serialize_numbered_pdf(objects: list[tuple[int, bytes]]) -> bytes:
    """Serialize explicit object numbers so suffix collisions are testable."""
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = {}
    for number, body in objects:
        offsets[number] = len(output)
        output.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(output)
    size = max(offsets) + 1
    output.extend(f"xref\n0 {size}\n".encode())
    for number in range(size):
        offset = offsets.get(number)
        if offset is None:
            output.extend(b"0000000000 65535 f \n")
        else:
            output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(output)


def _text(pdf: bytes) -> str:
    return extract_content("figure.pdf", pdf)[1]


def test_extracts_embedded_figure():
    encoded = _jpeg()
    pdf = _image_pdf(encoded)

    result = extract_pdf_figures(pdf)

    figure = result.figures[0]
    assert (figure.data, figure.page_number, figure.image_index) == (encoded, 1, 0)
    assert (figure.width, figure.height) == (32, 24)
    assert figure.source_hash == result.source_hash == hashlib.sha256(pdf).hexdigest()
    assert result.skipped == ()
    assert extract_pdf_figures(pdf) == result
    assert "figure caption" in _text(pdf)


def test_flate_image_returns_deterministic_reencoded_bytes():
    raw = bytes([20, 80, 140]) * (32 * 24)
    pdf = _image_pdf(zlib.compress(raw), "/FlateDecode")

    result = extract_pdf_figures(pdf)

    assert len(result.figures) == 1
    figure = result.figures[0]
    assert figure.data.startswith(b"\x89PNG\r\n\x1a\n")
    assert Image.open(io.BytesIO(figure.data)).size == (32, 24)
    assert figure.source_hash == hashlib.sha256(pdf).hexdigest()
    assert extract_pdf_figures(pdf) == result


def test_indirect_declared_length_is_resolved_before_decode():
    encoded = _jpeg()
    pdf = _image_pdf(encoded, indirect_length=True)

    result = extract_pdf_figures(pdf)

    assert len(result.figures) == 1
    assert result.figures[0].data == encoded


def test_indirect_declared_length_enforces_predecode_budget(monkeypatch):
    encoded = _jpeg()
    pdf = _image_pdf(encoded, indirect_length=True)
    handle = PdfReader(io.BytesIO(pdf)).pages[0].images[0]

    def decode_forbidden(_):
        raise AssertionError("image decoding was accessed")

    monkeypatch.setattr(type(handle), "data", property(decode_forbidden))
    monkeypatch.setattr(type(handle), "image", property(decode_forbidden))

    result = extract_pdf_figures(pdf, max_encoded_bytes=len(encoded) - 1)

    assert result.figures == ()
    assert [skip.reason for skip in result.skipped] == ["image_byte_limit"]


def test_tiny_decorative_image_is_named_skip_and_text_survives():
    pdf = _image_pdf(_jpeg(4, 4), width=4, height=4)

    result = extract_pdf_figures(pdf)

    assert result.figures == ()
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im0", "decorative_tiny")
    ]
    assert "figure caption" in _text(pdf)


def test_malformed_image_is_repeatable_named_skip_and_text_survives():
    pdf = _image_pdf(b"not a JPEG")

    result = extract_pdf_figures(pdf)

    assert result.figures == ()
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im0", "malformed_image")
    ]
    assert extract_pdf_figures(pdf) == result
    assert "figure caption" in _text(pdf)


def test_inconsistent_declared_length_is_a_named_skip():
    encoded = _jpeg()
    declared = f"/Length {len(encoded)}".encode()
    pdf = _image_pdf(encoded).replace(declared, b"/Length 1")

    result = extract_pdf_figures(pdf)

    assert result.figures == ()
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im0", "malformed_image")
    ]


def test_unsupported_encoding_is_named_skip_and_text_survives():
    pdf = _image_pdf(b"unsupported image payload", "/JBIG2Decode")

    result = extract_pdf_figures(pdf)

    assert result.figures == ()
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im0", "unsupported_encoding")
    ]
    assert "figure caption" in _text(pdf)


def test_declared_over_budget_image_is_skipped_before_decode():
    encoded = _jpeg()
    pdf = _image_pdf(encoded)

    result = extract_pdf_figures(pdf, max_encoded_bytes=len(encoded) - 1)

    assert result.figures == ()
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im0", "image_byte_limit")
    ]


def test_raw_length_lookup_does_not_accept_object_number_suffix():
    encoded = _jpeg()
    content = b"q 32 0 0 24 0 0 cm /Im0 Do Q"
    image = (
        f"<< /Type /XObject /Subtype /Image /Width 32 /Height 24 "
        f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
        f"/Length {len(encoded)} >>\nstream\n".encode()
        + encoded
        + b"\nendstream"
    )
    pdf = _serialize_numbered_pdf(
        [
            (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (
                3,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] "
                b"/Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
            ),
            (4, f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"),
            (15, b"<< /Length 3 >>\nstream\nabc\nendstream"),
            (5, image),
        ]
    )

    result = extract_pdf_figures(pdf, max_encoded_bytes=100)

    assert len(encoded) > 100
    assert result.figures == ()
    assert [(skip.reason, skip.detail) for skip in result.skipped] == [
        ("image_byte_limit", f"declared {len(encoded)} bytes; limit 100")
    ]


def test_total_encoded_budget_is_enforced_across_figures():
    encoded = _jpeg()
    pdf = _image_pdf(
        images=[
            (encoded, "/DCTDecode", 32, 24),
            (encoded, "/DCTDecode", 32, 24),
        ]
    )

    result = extract_pdf_figures(pdf, max_total_bytes=len(encoded) + 1)

    assert len(result.figures) == 1
    assert result.figures[0].data == encoded
    assert result.truncated
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im1", "total_byte_limit")
    ]


def test_only_scanner_admitted_images_are_decoded(monkeypatch):
    pdf = _image_pdf(b"unsupported image payload", "/JBIG2Decode")
    handle = PdfReader(io.BytesIO(pdf)).pages[0].images[0]

    def decode_forbidden(_):
        raise AssertionError("scanner-rejected image was decoded")

    monkeypatch.setattr(type(handle), "data", property(decode_forbidden))
    monkeypatch.setattr(type(handle), "image", property(decode_forbidden))

    result = extract_pdf_figures(pdf)

    assert result.figures == ()
    assert [(skip.name, skip.reason) for skip in result.skipped] == [
        ("Im0", "unsupported_encoding")
    ]


def test_pdf_without_figures_is_empty_and_repeatable():
    pdf = _image_pdf()

    first = extract_pdf_figures(pdf)

    assert first.figures == ()
    assert first.skipped == ()
    assert first == extract_pdf_figures(pdf)
    assert "figure caption" in _text(pdf)
