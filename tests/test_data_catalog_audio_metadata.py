"""Tests for searchable WAV audio metadata."""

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
