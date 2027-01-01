"""Tests for bounded compressed AIFC audio metadata."""

import io
import warnings

import pytest
from umrs.data_catalog.extract import extract_content

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import aifc


class _NonClosingBytesIO(io.BytesIO):
    def close(self):
        self.flush()


def _aifc(compression: bytes = b"ULAW", *, frame_count: int = 3) -> bytes:
    output = _NonClosingBytesIO()
    payload = (b"TOP-SECRET-AUDIO" * ((frame_count * 2 + 15) // 16))[: frame_count * 2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with aifc.open(output, "wb") as writer:
            writer.aifc()
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(8_000)
            writer.setcomptype(compression, compression)
            writer.writeframes(payload)
    return output.getvalue()


def _chunk_offset(content: bytes, chunk_id: bytes) -> int:
    offset = 12
    while offset < len(content):
        if content[offset : offset + 4] == chunk_id:
            return offset
        chunk_size = int.from_bytes(content[offset + 4 : offset + 8], "big")
        offset += 8 + chunk_size + (chunk_size & 1)
    raise AssertionError(f"missing {chunk_id!r} chunk")


def _chunk_size(content: bytes, chunk_id: bytes, value: int) -> bytes:
    changed = bytearray(content)
    start = _chunk_offset(content, chunk_id) + 4
    changed[start : start + 4] = value.to_bytes(4, "big")
    return bytes(changed)


def _separate_ssnd_padding(content: bytes) -> bytes:
    """Move the standard writer's included SSND pad to the AIFF chunk pad."""
    ssnd = _chunk_offset(content, b"SSND")
    chunk_size = int.from_bytes(content[ssnd + 4 : ssnd + 8], "big")
    assert chunk_size & 1 == 0 and content[-1:] == b"\x00"
    return _chunk_size(content, b"SSND", chunk_size - 1)


def _form_length(content: bytes, value: int) -> bytes:
    changed = bytearray(content)
    changed[4:8] = value.to_bytes(4, "big")
    return bytes(changed)


def _unsupported_aifc() -> bytes:
    content = _aifc(b"NONE")
    changed = bytearray(content)
    comm = _chunk_offset(content, b"COMM")
    changed[comm + 26 : comm + 30] = b"XXXX"
    return bytes(changed)


def _expected(frame_count: int) -> str:
    return (
        "format=AIFF; channels=1; sample_rate=8000; sample_width=2; "
        f"frames={frame_count}; duration_seconds={frame_count / 8_000:.6f}"
    )


@pytest.mark.parametrize("compression", [b"ULAW", b"ALAW", b"G722"])
def test_compressed_aifc_audio_metadata_is_searchable(compression):
    content = _aifc(compression, frame_count=4)
    expected = _expected(4)
    summary, text, tags = extract_content("recording.aifc", content)
    assert (tags, summary, text) == ([], expected, expected)
    assert "TOP-SECRET-AUDIO" not in text


def test_aifc_metadata_does_not_decode_audio(monkeypatch):
    def reject_readframes(self, nframes):
        raise AssertionError("AIFC metadata must not decode audio frames")

    monkeypatch.setattr(aifc.Aifc_read, "readframes", reject_readframes)
    expected = _expected(3)
    assert extract_content("recording.aifc", _aifc(b"G722")) == (expected, expected, [])


@pytest.mark.parametrize("separate_padding", [False, True])
@pytest.mark.parametrize("compression", [b"ULAW", b"ALAW", b"G722"])
def test_odd_stored_aifc_frames_and_padding_expose_metadata(compression, separate_padding):
    content = _aifc(compression)
    if separate_padding:
        content = _separate_ssnd_padding(content)
    expected = _expected(3)
    assert extract_content("odd.aifc", content) == (expected, expected, [])


@pytest.mark.parametrize(
    "content",
    [
        b"FORM\x04\x00\x00\x00AIFC",
        _aifc()[:-1],
        _form_length(_aifc(), 1),
        _chunk_size(_aifc(), b"SSND", 32_002),
        _separate_ssnd_padding(_aifc())[:-1] + b"\x01",
        _unsupported_aifc(),
    ],
)
def test_malformed_or_unsupported_aifc_keeps_generic_fallback(content):
    assert extract_content("malformed.aifc", content) == ("audio file malformed.aifc", "", [])
