"""D-80 (alpha M-2): the playable-copy manifest validator, as pure functions.

A manifest is well formed only with exactly the keys the playable-copy step
writes, each of its type and bounded; a copy is a verified derivative only
when the server's own hash of it equals the manifest's claim and the
manifest's original hash is a verified source's. These names did not exist
before M-2, so every test here failed on the old code (ImportError).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from umrs.data_catalog import derivative_manifest as dm
from umrs.data_catalog.provenance import ObjectProvenance
from umrs.pipeline_sdk.templates.playback_derivative_step import PlaybackDerivativeStep

SRC = hashlib.sha256(b"source").hexdigest()
DER = hashlib.sha256(b"derivative").hexdigest()


def _payload(**over: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "original_key": "videos/clip.mov",
        "original_sha256": SRC,
        "derivative_sha256": DER,
        "codec": "h264",
        "frame_count": 240,
        "duration": 8.008,
        "parameters": {"video_codec": "libx264", "fps_mode": "passthrough"},
    }
    payload.update(over)
    return payload


def _raw(**over: Any) -> bytes:
    return json.dumps(_payload(**over)).encode()


def _provenance() -> dict[str, Any]:
    return {
        "original_bytes": 6,
        "derivative_bytes": 10,
        "width": 1920,
        "height": 1080,
        "pts_policy": "passthrough",
        "transcoder_version": "ffmpeg version 6.1.1-test",
        "args": ["ffmpeg", "-y", "-i", "source.mov", "-c:v", "libx264", "out.mp4"],
        "validation": "passed",
    }


def _reason(raw: bytes) -> str:
    with pytest.raises(dm.ManifestInvalid) as caught:
        dm.parse_manifest(raw)
    return caught.value.reason


# ── well formed ─────────────────────────────────────────────────────────────


def test_the_step_manifest_shape_parses() -> None:
    manifest = dm.parse_manifest(_raw())
    assert (manifest.original_sha256, manifest.derivative_sha256) == (SRC, DER)
    assert manifest.frame_count == 240 and manifest.codec == "h264"


def test_complete_provenance_round_trips() -> None:
    manifest = dm.parse_manifest(_raw(**_provenance()))
    assert manifest.original_bytes == 6
    assert manifest.derivative_bytes == 10
    assert (manifest.width, manifest.height) == (1920, 1080)
    assert manifest.pts_policy == "passthrough"
    assert manifest.transcoder_version == "ffmpeg version 6.1.1-test"
    assert manifest.args == _provenance()["args"]
    assert manifest.validation == "passed"


def test_legacy_rows_remain_readable() -> None:
    legacy = dm.parse_manifest(_raw())
    assert (
        legacy.original_bytes,
        legacy.derivative_bytes,
        legacy.width,
        legacy.height,
        legacy.pts_policy,
        legacy.transcoder_version,
        legacy.args,
        legacy.validation,
    ) == (None, None, None, None, None, None, None, None)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("original_bytes", -1),
        ("original_bytes", 1.5),
        ("original_bytes", True),
        ("derivative_bytes", "10"),
        ("width", 0),
        ("height", -1),
        ("width", 1920.0),
        ("pts_policy", "x" * 33),
        ("pts_policy", "not a policy"),
        ("transcoder_version", ""),
        ("transcoder_version", "x" * 257),
        ("args", "ffmpeg -y"),
        ("args", []),
        ("args", ["ffmpeg", "x" * 4097]),
        ("args", ["ffmpeg", 1]),
        ("validation", "failed"),
        ("validation", "x" * 33),
    ],
)
def test_malformed_provenance_fields_are_rejected(name: str, value: Any) -> None:
    assert _reason(_raw(**{name: value})) == f"manifest_{name}_invalid"


def test_the_playback_step_writes_exactly_the_keys_the_validator_reads() -> None:
    step = PlaybackDerivativeStep()
    step.setup({})
    written = {
        "original_key": "k",
        "original_sha256": SRC,
        "derivative_sha256": DER,
        "original_bytes": 1,
        "derivative_bytes": 2,
        **step._parse_probe(
            {
                "streams": [
                    {
                        "codec_name": "h264",
                        "width": 1920,
                        "height": 1080,
                        "nb_read_frames": "3",
                        "duration": "0.1",
                    }
                ]
            }
        ),
        "pts_policy": "passthrough",
        "transcoder_version": "ffmpeg version 6.1.1",
        "args": ["ffmpeg", "-y"],
        "validation": "passed",
        "parameters": step._parameters(),
    }
    raw = json.dumps(written, indent=2, sort_keys=True).encode()
    assert dm.parse_manifest(raw).parameters == step._parameters()


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"\xff\xfe", "manifest_not_json"),
        (b"{", "manifest_not_json"),
        (b'{"duration": NaN}', "manifest_not_json"),
        (b"[]", "manifest_not_an_object"),
        (b'{"codec": "h264", "codec": "hevc"}', "manifest_duplicate_key"),
        (b" " * (dm.MAX_MANIFEST_BYTES + 1), "manifest_too_large"),
    ],
)
def test_malformed_bytes_are_refused(raw: bytes, reason: str) -> None:
    assert _reason(raw) == reason


def test_an_unknown_key_is_refused() -> None:
    assert _reason(_raw(derivative_of=SRC)) == "manifest_unknown_key"


def test_a_missing_key_is_refused() -> None:
    payload = _payload()
    del payload["original_sha256"]
    assert _reason(json.dumps(payload).encode()) == "manifest_missing_key"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("original_key", ""),
        ("original_key", "a\nb"),
        ("original_key", "k" * 1025),
        ("original_key", 7),
        ("original_sha256", SRC.upper()),
        ("original_sha256", SRC[:-1]),
        ("derivative_sha256", None),
        ("codec", "h264; rm"),
        ("codec", ""),
        ("frame_count", True),
        ("frame_count", -1),
        ("frame_count", 1.5),
        ("frame_count", 10**9 + 1),
        ("duration", "8.0"),
        ("duration", -0.1),
        ("duration", False),
        ("duration", 1e300),
        ("parameters", []),
        ("parameters", {"Video": "x"}),
        ("parameters", {"video_codec": 5}),
        ("parameters", {"pad": "x" * 257}),
        ("parameters", {f"p{i}": "x" for i in range(33)}),
    ],
)
def test_a_field_of_the_wrong_type_or_size_is_refused(field: str, value: Any) -> None:
    assert _reason(_raw(**{field: value})) == f"manifest_{field}_invalid"


# ── the verdict ─────────────────────────────────────────────────────────────


def _validate(
    raw: bytes,
    derivative: str = DER,
    sources: set[str] | dict[str, int | None] | None = None,
    *,
    derivative_size: int | None = None,
):
    return dm.validate_derivative_manifest(
        raw,
        derivative_sha256=derivative,
        verified_sources=lambda _key: {SRC} if sources is None else sources,
        derivative_size=derivative_size,
    )


def test_a_verified_copy_names_its_source_sha() -> None:
    verdict = _validate(_raw())
    assert verdict.verified and verdict.derivative_of == SRC
    assert verdict.reason == dm.VERIFIED


def test_matching_declared_byte_counts_are_verified() -> None:
    verdict = _validate(
        _raw(original_bytes=6, derivative_bytes=10),
        sources={SRC: 6},
        derivative_size=10,
    )
    assert verdict.verified and verdict.derivative_of == SRC


@pytest.mark.parametrize(
    ("raw", "sources", "derivative_size", "reason"),
    [
        (_raw(original_bytes=6), {SRC: None}, 10, "original_bytes_unavailable"),
        (_raw(original_bytes=6), {SRC}, 10, "original_bytes_unavailable"),
        (_raw(derivative_bytes=10), {SRC: 6}, None, "derivative_bytes_unavailable"),
    ],
)
def test_declared_byte_counts_require_server_recorded_sizes(
    raw: bytes,
    sources: set[str] | dict[str, int | None],
    derivative_size: int | None,
    reason: str,
) -> None:
    verdict = _validate(raw, sources=sources, derivative_size=derivative_size)
    assert (verdict.derivative_of, verdict.reason) == (None, reason)


def test_non_h264_codec_is_not_a_browser_playable_derivative() -> None:
    verdict = _validate(_raw(codec="hevc"))
    assert not verdict.verified
    assert (verdict.derivative_of, verdict.reason) == (None, "codec_not_h264")


def test_the_server_hash_of_the_copy_decides_not_the_manifest() -> None:
    other = hashlib.sha256(b"other").hexdigest()
    verdict = _validate(_raw(), derivative=other)
    assert (verdict.derivative_of, verdict.reason) == (None, "derivative_sha256_differs")


def test_a_missing_server_hash_is_never_a_match() -> None:
    assert _validate(_raw(), derivative="").reason == "derivative_sha256_differs"


def test_no_verified_source_records_nothing() -> None:
    verdict = _validate(_raw(), sources=set())
    assert (verdict.derivative_of, verdict.reason) == (None, "source_unverified")


def test_a_verified_source_of_other_bytes_records_nothing() -> None:
    other = hashlib.sha256(b"other").hexdigest()
    verdict = _validate(_raw(), sources={other})
    assert (verdict.derivative_of, verdict.reason) == (None, "original_sha256_differs")


def test_a_malformed_manifest_is_a_verdict_not_an_exception() -> None:
    verdict = _validate(b"{")
    assert (verdict.derivative_of, verdict.reason) == (None, "manifest_not_json")


def test_the_source_lookup_gets_the_manifests_original_key() -> None:
    asked: list[str] = []
    dm.validate_derivative_manifest(
        _raw(original_key="s3://b/videos/x.mov"),
        derivative_sha256=DER,
        verified_sources=lambda key: asked.append(key) or set(),
    )
    assert asked == ["s3://b/videos/x.mov"]


# ── pairing and source refs ─────────────────────────────────────────────────


def test_a_copy_pairs_with_its_sibling_manifest() -> None:
    assert dm.manifest_key_for("runs/r/s/playback/a.mp4") == "runs/r/s/playback/a.manifest.json"
    assert dm.manifest_key_for("runs/r/s/a.manifest.json") is None


def test_the_run_buckets_are_its_own_pair() -> None:
    assert dm.run_buckets("alice.p.a-output") == ("alice.p.a-output", "alice.p.a")
    assert dm.run_buckets("wf-runner") == ("wf-runner",)


def test_a_bare_source_key_is_looked_for_in_the_run_buckets_only() -> None:
    pair = ("a-output", "a")
    assert dm.source_refs("v/x.mov", pair) == [("a-output", "v/x.mov"), ("a", "v/x.mov")]
    assert dm.source_refs("s3://a/v/x.mov", pair) == [("a", "v/x.mov")]
    assert dm.source_refs("s3://mallory/v/x.mov", pair) == []
    assert dm.source_refs("s3://a/", pair) == []


def _row(state: str, sha: str | None = SRC) -> ObjectProvenance:
    return ObjectProvenance(
        bucket="a",
        key="k",
        etag="e",
        size=1,
        sha256=sha,
        sha256_state=state,
        content_type=None,
        source_kind="local_upload",
    )


def test_only_verified_rows_count_as_sources() -> None:
    rows = [_row("verified"), _row("pending", DER), _row("mismatch", DER), _row("verified", None)]
    assert dm.verified_sha256s(rows) == {SRC}
