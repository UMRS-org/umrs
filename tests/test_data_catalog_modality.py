"""Tests for modality detection and text extraction."""

import json

import pytest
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


def test_filename_signals():
    signals = filename_signals("proj/run_01_results.csv")
    assert "run_01_results.csv" in signals
    assert "run" in signals or "01" in signals


def test_extract_json_summary():
    payload = {"experiment": "alpha", "value": 42}
    summary, text, tags = extract_content("out.json", json.dumps(payload).encode())
    assert "alpha" in summary or "experiment" in text
    assert "experiment" in tags or summary
