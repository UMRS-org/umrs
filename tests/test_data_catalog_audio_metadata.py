"""Tests for searchable WAV and FLAC audio metadata."""

import io
import math
import wave

import pytest
from umrs.data_catalog.extract import extract_content


def _pcm_wav(*, channels: int = 2, sample_rate: int = 16_000) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x00" * (channels * 2 * sample_rate // 2))
    return output.getvalue()


def _flac_streaminfo(
    *,
    channels: int = 2,
    sample_rate: int = 16_000,
    bits_per_sample: int = 16,
    total_samples: int = 8_000,
) -> bytes:
    packed = (
        (sample_rate << 44) | ((channels - 1) << 41) | ((bits_per_sample - 1) << 36) | total_samples
    )
    streaminfo = (
        (4096).to_bytes(2, "big")
        + (4096).to_bytes(2, "big")
        + b"\x00" * 6
        + packed.to_bytes(8, "big")
        + b"\x00" * 16
    )
    return b"fLaC\x80\x00\x00\x22" + streaminfo


def test_wav_audio_metadata_is_searchable(monkeypatch):
    content = _pcm_wav()
    opened_readers = []
    original_open = wave.open

    def record_open(*args, **kwargs):
        reader = original_open(*args, **kwargs)
        opened_readers.append(reader)
        return reader

    monkeypatch.setattr(wave, "open", record_open)

    result = extract_content("recording.wav", content)
    summary, text, tags = result

    expected = (
        "format=WAV; channels=2; sample_rate=16000; sample_width=2; "
        "duration_seconds=0.500000"
    )
    assert (tags, summary, text) == ([], expected, expected)
    assert len(text) <= 200
    assert math.isfinite(float(text.rsplit("=", 1)[1]))
    assert extract_content("recording.wav", content) == result
    assert len(opened_readers) == 2
    assert opened_readers[0]._file is None
    assert opened_readers[1]._file is None


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("malformed.wav", b"RIFF\x04\x00\x00\x00WAVE"),
        ("header-only.wav", _pcm_wav()[:44]),
        ("truncated.wav", _pcm_wav()[:-1]),
        ("compressed.mp3", b"ID3\x04\x00\x00\x00\x00\x00\x00"),
    ],
)
def test_non_wav_and_malformed_audio_keep_fallback(filename, content):
    assert extract_content(filename, content) == (f"audio file {filename}", "", [])


def test_flac_streaminfo_metadata_is_searchable():
    result = extract_content("recording.flac", _flac_streaminfo())
    summary, text, tags = result

    expected = (
        "format=FLAC; channels=2; sample_rate=16000; bits_per_sample=16; "
        "total_samples=8000; duration_seconds=0.500000"
    )
    assert (tags, summary, text) == ([], expected, expected)
    assert len(text) <= 200
    assert math.isfinite(float(text.rsplit("=", 1)[1]))


@pytest.mark.parametrize(
    "content",
    [
        _flac_streaminfo()[:-1],
        b"fLaC\x80\x00\x00\x21" + b"\x00" * 33,
        _flac_streaminfo(sample_rate=0),
        _flac_streaminfo(bits_per_sample=1),
    ],
)
def test_malformed_flac_keeps_audio_fallback(content):
    assert extract_content("malformed.flac", content) == ("audio file malformed.flac", "", [])
