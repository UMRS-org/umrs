"""Pre-decode bounds for PDF figure candidates."""

from __future__ import annotations

import hashlib
import io

import pypdf
from pypdf import PdfReader
from umrs.knowledge.pdf_figures import scan_pdf_figure_candidates


class _Reference:
    def __init__(self, stream):
        self.stream = stream

    def get_object(self):
        return self.stream


class _Image:
    """Public ImageFile metadata with decoding properties wired to fail."""

    def __init__(self, stream, *, width=32, height=24):
        self.width = width
        self.height = height
        self.indirect_reference = _Reference(stream)

    @property
    def data(self):
        raise AssertionError("image.data was accessed")

    @property
    def image(self):
        raise AssertionError("image.image was accessed")


class _Images:
    def __init__(self, *items, keys=None):
        self.items = items
        self.requested = []
        self._keys = keys

    def keys(self):
        if self._keys is not None:
            return self._keys
        return [f"/Im{index}" for index in range(len(self.items))]

    def __getitem__(self, index):
        self.requested.append(index)
        item = self.items[index]
        if isinstance(item, Exception):
            raise item
        return item


class _Page:
    def __init__(self, images):
        self._images = images

    @property
    def images(self):
        if isinstance(self._images, Exception):
            raise self._images
        return self._images


class _Reader:
    def __init__(self, pages):
        self.pages = pages


def _install_reader(monkeypatch, *pages):
    monkeypatch.setattr(pypdf, "PdfReader", lambda _: _Reader(list(pages)))


def _image(*, length=16, image_filter="/DCTDecode", width=32, height=24):
    stream = {"/Filter": image_filter, "/Width": width, "/Height": height}
    if length is not None:
        stream["/Length"] = length
    return _Image(stream, width=width, height=height)


def _pdf(image_data: bytes | None = None) -> bytes:
    has_image = image_data is not None
    xobject = b"/XObject << /Im0 5 0 R >> " if has_image else b""
    content = b"q 32 0 0 24 0 0 cm /Im0 Do Q" if has_image else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 240 240] "
        b"/Resources << " + xobject + b">> /Contents 4 0 R >>",
        f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream",
    ]
    if has_image:
        objects.append(
            b"<< /Type /XObject /Subtype /Image /Width 32 /Height 24 "
            b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
            + f"/Length {len(image_data)} >>\nstream\n".encode()
            + image_data
            + b"\nendstream"
        )
    return _serialize_pdf(objects)


def _serialize_pdf(objects: list[bytes]) -> bytes:
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(output)


def test_oversized_image_is_rejected_before_decode(monkeypatch):
    images = _Images(_image(length=101))
    _install_reader(monkeypatch, _Page(images))
    pdf = b"supplied PDF bytes"

    result = scan_pdf_figure_candidates(pdf, max_encoded_bytes=100)

    assert result.candidates == ()
    assert len(result.skips) == 1
    skip = result.skips[0]
    assert (skip.page_number, skip.image_index, skip.name) == (1, 0, "Im0")
    assert skip.reason == "image_byte_limit"
    assert skip.detail == "declared 101 bytes; limit 100"
    assert skip.source_sha256 == hashlib.sha256(pdf).hexdigest()
    assert images.requested == [0]


def test_missing_declared_length_is_rejected_before_decode(monkeypatch):
    _install_reader(monkeypatch, _Page(_Images(_image(length=None))))

    result = scan_pdf_figure_candidates(b"PDF")

    assert result.candidates == ()
    assert [skip.reason for skip in result.skips] == ["missing_length"]


def test_inline_image_is_rejected_before_handle_retrieval(monkeypatch):
    images = _Images(_image(length=1), keys=["~0~"])
    _install_reader(monkeypatch, _Page(images))

    result = scan_pdf_figure_candidates(b"PDF")

    assert result.candidates == ()
    assert [skip.reason for skip in result.skips] == ["missing_length"]
    assert images.requested == []


def test_candidate_limit_stops_before_retrieving_next_image(monkeypatch):
    first = _image()
    images = _Images(first, _image())
    _install_reader(monkeypatch, _Page(images))

    result = scan_pdf_figure_candidates(b"PDF", max_candidates=1)

    assert len(result.candidates) == 1
    assert result.candidates[0].image is first
    assert images.requested == [0]
    assert result.truncated
    assert [skip.reason for skip in result.skips] == ["image_count_limit"]
    assert (result.skips[0].page_number, result.skips[0].image_index) == (1, 1)


def test_total_declared_bytes_stop_before_later_images(monkeypatch):
    images = _Images(_image(length=2), _image(length=2), _image(length=1))
    _install_reader(monkeypatch, _Page(images))

    result = scan_pdf_figure_candidates(b"PDF", max_total_bytes=3)

    assert len(result.candidates) == 1
    assert images.requested == [0, 1]
    assert result.truncated
    assert [skip.reason for skip in result.skips] == ["total_byte_limit"]
    assert result.skips[0].detail == "declared 2 bytes; remaining 1"


def test_unsupported_and_malformed_resources_do_not_abort_scan(monkeypatch):
    supported = _image()
    pages = [
        _Page(
            _Images(
                _image(image_filter="/JBIG2Decode"),
                ValueError("bad image at 0xABCDEF"),
            )
        ),
        _Page(RuntimeError("bad page resources")),
        _Page(_Images(supported)),
    ]
    _install_reader(monkeypatch, *pages)

    result = scan_pdf_figure_candidates(b"PDF")
    repeated = scan_pdf_figure_candidates(b"PDF")

    assert [skip.reason for skip in result.skips] == [
        "unsupported_encoding",
        "malformed_image",
        "malformed_page",
    ]
    assert [(skip.page_number, skip.image_index) for skip in result.skips] == [
        (1, 0),
        (1, 1),
        (2, 0),
    ]
    assert "0xABCDEF" not in result.skips[1].detail
    assert result.candidates[0].page_number == 3
    assert result.candidates[0].image is supported
    assert repeated.skips == result.skips


def test_candidates_preserve_hash_dimensions_and_page_index_order(monkeypatch):
    first, second, third = _image(length=1), _image(length=2), _image(length=3)
    _install_reader(
        monkeypatch,
        _Page(_Images(first, second)),
        _Page(_Images(third)),
    )
    pdf = b"original PDF bytes"

    result = scan_pdf_figure_candidates(pdf)

    source_sha256 = hashlib.sha256(pdf).hexdigest()
    assert [tuple(item.__dict__.values()) for item in result.candidates] == [
        (1, 0, "Im0", 32, 24, 1, source_sha256, first),
        (1, 1, "Im1", 32, 24, 2, source_sha256, second),
        (2, 0, "Im0", 32, 24, 3, source_sha256, third),
    ]
    assert result.source_sha256 == source_sha256
    assert result.skips == ()
    assert not result.truncated


def test_pypdf_resolved_away_length_fails_closed_before_decode(monkeypatch):
    pdf = _pdf(b"not a JPEG")
    handle = PdfReader(io.BytesIO(pdf)).pages[0].images[0]
    stream = handle.indirect_reference.get_object()
    assert "/Length" not in stream

    def decode_forbidden(_):
        raise AssertionError("decoding was accessed")

    monkeypatch.setattr(type(handle), "data", property(decode_forbidden))
    monkeypatch.setattr(type(handle), "image", property(decode_forbidden))

    result = scan_pdf_figure_candidates(pdf)

    assert result.candidates == ()
    assert [skip.reason for skip in result.skips] == ["missing_length"]


def test_pdf_without_images_returns_empty_result():
    pdf = _pdf()

    result = scan_pdf_figure_candidates(pdf)

    assert result.candidates == ()
    assert result.skips == ()
    assert result.source_sha256 == hashlib.sha256(pdf).hexdigest()
    assert not result.truncated
