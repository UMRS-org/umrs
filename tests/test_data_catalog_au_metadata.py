"""Tests for bounded AU metadata with raw payload accounting."""

import math
import warnings

import pytest
from umrs.data_catalog.extract import extract_content

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import sunau


_UNKNOWN_SIZE = 0xFFFFFFFF


def _au(
    *,
    encoding: int = 3,
    channels: int = 2,
    sample_rate: int = 16_000,
    sample_width: int = 2,
    frame_count: int = 8_000,
    data_size: int | None = None,
    data_offset: int = 24,
) -> bytes:
    payload_length = frame_count * channels * sample_width
    payload = (b"TOP-SECRET-AUDIO" * ((payload_length + 15) // 16))[:payload_length]
    if data_size is None:
        data_size = payload_length
    header = (
        b".snd"
        + data_offset.to_bytes(4, "big")
        + data_size.to_bytes(4, "big")
        + encoding.to_bytes(4, "big")
        + sample_rate.to_bytes(4, "big")
        + channels.to_bytes(4, "big")
    )
    return header + bytes(data_offset - 24) + payload


def _data_size(content: bytes, value: int) -> bytes:
    changed = bytearray(content)
    changed[8:12] = value.to_bytes(4, "big")
    return bytes(changed)


def _expected(
    *, channels: int = 2, sample_rate: int = 16_000, sample_width: int = 2, frames: int = 8_000
) -> str:
    return (
        f"format=AU; channels={channels}; sample_rate={sample_rate}; "
        f"sample_width={sample_width}; frames={frames}; "
        f"duration_seconds={frames / sample_rate:.6f}"
    )


def test_pcm_au_metadata_is_searchable():
    result = extract_content("recording.au", _au(data_offset=32))
    summary, text, tags = result

    expected = _expected()
    assert (tags, summary, text) == ([], expected, expected)
    assert len(text) <= 200
    assert math.isfinite(float(text.rsplit("=", 1)[1]))
    assert "TOP-SECRET-AUDIO" not in text
    assert extract_content("recording.au", _au(data_offset=32)) == result


@pytest.mark.parametrize("encoding", [1, 27])
def test_compressed_au_uses_raw_sample_width(encoding):
    content = _au(
        encoding=encoding,
        channels=1,
        sample_rate=8_000,
        sample_width=1,
        frame_count=3,
    )
    expected = _expected(channels=1, sample_rate=8_000, sample_width=1, frames=3)
    assert extract_content("compressed.au", content) == (expected, expected, [])


def test_au_metadata_does_not_decode_audio(monkeypatch):
    def reject_readframes(self, nframes):
        raise AssertionError("AU metadata must not decode audio frames")

    monkeypatch.setattr(sunau.Au_read, "readframes", reject_readframes)
    expected = _expected(channels=1, sample_rate=8_000, sample_width=1, frames=3)
    content = _au(encoding=27, channels=1, sample_rate=8_000, sample_width=1, frame_count=3)
    assert extract_content("recording.au", content) == (expected, expected, [])


def test_unknown_au_data_size_uses_actual_payload():
    content = _au(data_size=_UNKNOWN_SIZE, frame_count=5)
    expected = _expected(frames=5)
    assert extract_content("unknown.au", content) == (expected, expected, [])


@pytest.mark.parametrize(
    "content",
    [
        b".snd" + bytes(20),
        _au()[:-1],
        _data_size(_au(channels=1, frame_count=3)[:-1], 5),
        _au(channels=1, frame_count=3, data_size=_UNKNOWN_SIZE)[:-1],
        _au(encoding=6, channels=1, sample_width=1),
        _au(channels=0),
        _au(sample_rate=0),
        _data_size(_au(), 1),
    ],
)
def test_malformed_or_unsupported_au_keeps_generic_fallback(content):
    assert extract_content("malformed.au", content) == ("audio file malformed.au", "", [])
