"""Alpha M-5: outputs advertise only verified playable copies of themselves."""

from __future__ import annotations

from types import SimpleNamespace

from umrs.api import workflows
from umrs.data_catalog import provenance
from umrs.data_catalog.provenance import ObjectProvenance

RUN = "wf-playback"
STEP = "transcode"
BUCKET = "alice-output"
SOURCE_SHA = "a" * 64
COPY_SHA = "b" * 64
PENDING_SHA = "c" * 64
OTHER_SHA = "d" * 64
MANIFEST_SHA = "e" * 64
PLAIN_SHA = "f" * 64


def _row(
    key: str,
    sha256: str,
    *,
    state: str = "verified",
    derivative_of: str | None = None,
    content_type: str = "application/octet-stream",
) -> ObjectProvenance:
    return ObjectProvenance(
        bucket=BUCKET,
        key=key,
        etag=f"etag-{key}",
        size=123,
        sha256=sha256,
        sha256_state=state,
        content_type=content_type,
        source_kind="step_output",
        source_ref={"execution_id": RUN, "step": STEP},
        uploader="alice",
        project_id="project",
        execution_id=RUN,
        step=STEP,
        derivative_of=derivative_of,
    )


def test_only_verified_copies_of_an_output_are_candidates(monkeypatch) -> None:
    rows = [
        _row("source.mov", SOURCE_SHA),
        _row("source.mp4", COPY_SHA, derivative_of=SOURCE_SHA),
        _row("pending.mp4", PENDING_SHA, state="pending", derivative_of=SOURCE_SHA),
        _row("other.mp4", COPY_SHA, derivative_of=OTHER_SHA),
        _row("source.manifest.json", MANIFEST_SHA),
        _row("plain.mov", PLAIN_SHA),
    ]
    monkeypatch.setattr(
        provenance,
        "rows_of_execution_best_effort",
        lambda *_args: rows,
    )
    job = SimpleNamespace(spec={"execution_id": RUN, "params": {"bucket": "alice"}})

    outputs = workflows.outputs_from_rows(None, job)
    by_key = {output.key: output.model_dump() for output in outputs}

    assert by_key["source.mov"]["playback_candidates"] == [
        {"bucket": BUCKET, "key": "source.mp4", "kind": "derivative"}
    ]
    assert by_key["pending.mp4"]["playback_candidates"] == []
    assert by_key["other.mp4"]["playback_candidates"] == []
    assert by_key["source.manifest.json"]["playback_candidates"] == []
    assert by_key["source.mp4"]["playback_candidates"] == []
    assert by_key["plain.mov"]["playback_candidates"] == []


def test_outputs_include_verified_original_playback_candidate(monkeypatch):
    rows = [
        _row("source.mov", SOURCE_SHA, content_type="video/quicktime"),
        _row(
            "source.mp4",
            COPY_SHA,
            derivative_of=SOURCE_SHA,
            content_type="video/mp4",
        ),
        _row("pending.mov", PENDING_SHA, state="pending", content_type="video/quicktime"),
        _row("failed.mov", "0" * 64, state="mismatch", content_type="video/quicktime"),
        _row("source.manifest.json", MANIFEST_SHA, content_type="application/json"),
        _row("plain.mov", PLAIN_SHA),
        _row("unrelated.mp4", COPY_SHA, derivative_of=OTHER_SHA, content_type="video/mp4"),
    ]
    monkeypatch.setattr(provenance, "rows_of_execution_best_effort", lambda *_args: rows)
    job = SimpleNamespace(spec={"execution_id": RUN, "params": {"bucket": "alice"}})

    outputs = workflows.outputs_from_rows(None, job)
    by_key = {output.key: output.model_dump() for output in outputs}

    assert by_key["source.mov"]["playback_candidates"] == [
        {"bucket": BUCKET, "key": "source.mov", "kind": "original"},
        {"bucket": BUCKET, "key": "source.mp4", "kind": "derivative"},
    ]
    assert by_key["pending.mov"]["playback_candidates"] == []
    assert by_key["failed.mov"]["playback_candidates"] == []
    assert by_key["source.manifest.json"]["playback_candidates"] == []
    assert by_key["plain.mov"]["playback_candidates"] == []
    assert by_key["source.mp4"]["playback_candidates"] == []
    assert by_key["unrelated.mp4"]["playback_candidates"] == []
