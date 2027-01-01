"""Tests for bounded, uncompressed AIFF audio metadata."""

import io
import math
import warnings

import pytest
from umrs.data_catalog.extract import extract_content

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import aifc


class _NonClosingBytesIO(io.BytesIO):
    def close(self):
        self.flush()


def _pcm_aiff(
    *,
    channels: int = 2,
    sample_rate: int = 16_000,
    sample_width: int = 2,
    frame_count: int = 8_000,
    form_type: bytes = b"AIFF",
    compression: bytes | None = None,
) -> bytes:
    output = _NonClosingBytesIO()
    payload_length = frame_count * channels * sample_width
    payload = (b"TOP-SECRET-AUDIO" * ((payload_length + 15) // 16))[:payload_length]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with aifc.open(output, "wb") as writer:
            if form_type == b"AIFF":
                writer.aiff()
            else:
                writer.aifc()
            writer.setnchannels(channels)
            writer.setsampwidth(sample_width)
            writer.setframerate(sample_rate)
            if compression is not None:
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


def _chunk_field(content: bytes, chunk_id: bytes, offset: int, value: int, size: int = 4) -> bytes:
    changed = bytearray(content)
    start = _chunk_offset(content, chunk_id) + offset
    changed[start : start + size] = value.to_bytes(size, "big")
    return bytes(changed)


def _form_length(content: bytes, value: int) -> bytes:
    changed = bytearray(content)
    changed[4:8] = value.to_bytes(4, "big")
    return bytes(changed)


def _truncated_ssnd() -> bytes:
    changed = bytearray(_pcm_aiff()[:-1])
    changed[4:8] = (len(changed) - 8).to_bytes(4, "big")
    return bytes(changed)


def _aiff_with_sample_bits(bits: int) -> bytes:
    """Keep FORM/SSND lengths consistent while declaring an unsupported width."""
    changed = bytearray(_pcm_aiff(channels=1, sample_width=4, frame_count=1))
    comm = _chunk_offset(changed, b"COMM")
    changed[comm + 14 : comm + 16] = bits.to_bytes(2, "big")
    ssnd = _chunk_offset(changed, b"SSND")
    chunk_size = int.from_bytes(changed[ssnd + 4 : ssnd + 8], "big")
    changed[ssnd + 4 : ssnd + 8] = (chunk_size + 1).to_bytes(4, "big")
    changed.extend(b"\x00\x00")  # one payload byte and its AIFF pad
    changed[4:8] = (len(changed) - 8).to_bytes(4, "big")
    return bytes(changed)


def _aiff_with_infinite_second_comm() -> bytes:
    content = _pcm_aiff()
    comm_start = _chunk_offset(content, b"COMM")
    ssnd_start = _chunk_offset(content, b"SSND")
    duplicate = bytearray(content[comm_start:ssnd_start])
    duplicate[16:26] = (0x7FFF8000000000000000).to_bytes(10, "big")
    changed = content[:ssnd_start] + bytes(duplicate) + content[ssnd_start:]
    return _form_length(changed, len(changed) - 8)


def test_aiff_audio_metadata_is_searchable():
    result = extract_content("recording.aiff", _pcm_aiff())
    summary, text, tags = result

    expected = (
        "format=AIFF; channels=2; sample_rate=16000; sample_width=2; "
        "frames=8000; duration_seconds=0.500000"
    )
    assert (tags, summary, text) == ([], expected, expected)
    assert len(text) <= 200
    assert math.isfinite(float(text.rsplit("=", 1)[1]))
    assert "TOP-SECRET-AUDIO" not in text
    assert extract_content("recording.aiff", _pcm_aiff()) == result


def test_uncompressed_aifc_audio_metadata_is_searchable():
    expected = (
        "format=AIFF; channels=2; sample_rate=16000; sample_width=2; "
        "frames=8000; duration_seconds=0.500000"
    )
    content = _pcm_aiff(form_type=b"AIFC", compression=b"NONE")
    assert extract_content("recording.aifc", content) == (expected, expected, [])


@pytest.mark.parametrize("separate_padding", [False, True])
def test_odd_sized_pcm_frame_with_chunk_padding_exposes_metadata(separate_padding):
    content = _pcm_aiff(channels=1, sample_rate=8_000, sample_width=1, frame_count=1)
    if separate_padding:
        ssnd_offset = _chunk_offset(content, b"SSND")
        ssnd_size = int.from_bytes(content[ssnd_offset + 4 : ssnd_offset + 8], "big")
        content = _chunk_field(content, b"SSND", 4, ssnd_size - 1)
    assert content[-1:] == b"\x00"
    expected = (
        "format=AIFF; channels=1; sample_rate=8000; sample_width=1; "
        "frames=1; duration_seconds=0.000125"
    )
    assert extract_content("odd.aiff", content) == (expected, expected, [])


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("short.aiff", b"FORM\x04\x00\x00\x00AIFF"),
        ("truncated-form.aiff", _pcm_aiff()[:-1]),
        ("truncated-ssnd.aiff", _truncated_ssnd()),
        ("form-length.aiff", _form_length(_pcm_aiff(), 1)),
        ("ssnd-length.aiff", _chunk_field(_pcm_aiff(), b"SSND", 4, 32_002)),
        ("nonzero-pad.aiff", _pcm_aiff(channels=1, sample_width=1, frame_count=1)[:-1] + b"\x01"),
        ("frame-count.aiff", _chunk_field(_pcm_aiff(), b"COMM", 10, 8_001)),
        ("channels.aiff", _chunk_field(_pcm_aiff(), b"COMM", 8, 0, 2)),
        ("sample-width.aiff", _chunk_field(_pcm_aiff(), b"COMM", 14, 0, 2)),
        ("sample-width-40.aiff", _aiff_with_sample_bits(40)),
        ("sample-rate.aiff", _chunk_field(_pcm_aiff(), b"COMM", 16, 0, 2)),
        (
            "infinite-sample-rate.aiff",
            _chunk_field(_pcm_aiff(), b"COMM", 16, 0x7FFF8000000000000000, 10),
        ),
        ("duplicate-infinite-rate.aiff", _aiff_with_infinite_second_comm()),
        ("ssnd-offset.aiff", _chunk_field(_pcm_aiff(), b"SSND", 8, 32_001)),
        (
            "compressed.aifc",
            # ULAW is supported now; retain a reader-unsupported fallback case.
            _pcm_aiff(form_type=b"AIFC", compression=b"ULAW").replace(b"ULAW", b"fl32", 1),
        ),
    ],
)
def test_malformed_or_unsupported_aiff_keeps_generic_fallback(filename, content):
    assert extract_content(filename, content) == (f"audio file {filename}", "", [])
