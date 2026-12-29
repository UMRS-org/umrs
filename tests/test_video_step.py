"""Tests for the built-in video frame extraction step."""

from __future__ import annotations

import hashlib
import io
import json

from umrs.pipeline_sdk.step import StepContext
from umrs.pipeline_sdk.templates.video_step import VideoStep

_SOURCE_KEY = "videos/source.mp4"
_MANIFEST_KEY = "video_frames/videos/source/manifest.json"


class _InMemoryS3:
    def __init__(self, source: bytes) -> None:
        self.objects = {("input", _SOURCE_KEY): source}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, io.BytesIO]:
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: object
    ) -> None:
        self.objects[Bucket, Key] = Body


def test_frame_manifest_records_source_sha256(monkeypatch) -> None:
    monkeypatch.setattr(
        VideoStep,
        "_extract_frames",
        lambda _step, _raw, _source_key: [b"frame"],
    )

    def run(payload: bytes):
        s3 = _InMemoryS3(payload)
        ctx = StepContext(
            s3=s3,
            input_bucket="input",
            input_keys=[_SOURCE_KEY],
            output_bucket="output",
        )
        step = VideoStep()
        step.setup({})
        result = step.run(ctx)
        manifest = json.loads(s3.objects["output", _MANIFEST_KEY])
        return manifest, result

    first_manifest, first_result = run(b"first video bytes")
    second_manifest, second_result = run(b"second video bytes")

    for payload, manifest, result in (
        (b"first video bytes", first_manifest, first_result),
        (b"second video bytes", second_manifest, second_result),
    ):
        expected_digest = hashlib.sha256(payload).hexdigest()
        assert manifest["source"] == _SOURCE_KEY
        assert manifest["source_sha256"] == expected_digest
        assert result.metadata[0]["source_key"] == _SOURCE_KEY
        assert result.metadata[0]["source_sha256"] == expected_digest

    assert first_manifest["source"] == second_manifest["source"] == _SOURCE_KEY
    assert first_manifest["source_sha256"] != second_manifest["source_sha256"]
    assert (
        first_result.metadata[0]["source_sha256"]
        != second_result.metadata[0]["source_sha256"]
    )
