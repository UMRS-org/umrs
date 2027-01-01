from __future__ import annotations

from typing import Any

from umrs.jobs.provenance_diff import FieldDiff, StepDiff, compute_provenance_diff


def _provenance(job_id: str, artifacts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"job_id": job_id, "artifacts": artifacts}


def test_artifact_diff_reports_checksum_gain_and_loss() -> None:
    prov_a = _provenance(
        "job-a",
        [
            {"uri": "s3://artifacts/both-unknown", "sha256": None},
            {"uri": "s3://artifacts/gained", "sha256": None},
            {"uri": "s3://artifacts/lost", "sha256": "old-checksum"},
            {"uri": "s3://artifacts/unchanged", "sha256": "same-checksum"},
        ],
    )
    prov_b = _provenance(
        "job-b",
        [
            {"uri": "s3://artifacts/both-unknown", "sha256": None},
            {"uri": "s3://artifacts/gained", "sha256": "new-checksum"},
            {"uri": "s3://artifacts/lost", "sha256": None},
            {"uri": "s3://artifacts/unchanged", "sha256": "same-checksum"},
        ],
    )

    diff = compute_provenance_diff(prov_a, prov_b)

    assert diff.artifact_diffs == [
        FieldDiff(
            field="s3://artifacts/gained:sha256",
            old=None,
            new="new-checksum",
        ),
        FieldDiff(
            field="s3://artifacts/lost:sha256",
            old="old-checksum",
            new=None,
        ),
    ]
    assert diff.summary["artifact_changes"] == 2


def test_artifact_diff_reports_media_type_and_size_changes() -> None:
    prov_a = _provenance(
        "job-a",
        [
            {
                "uri": "s3://artifacts/result",
                "media_type": "application/octet-stream",
                "size_bytes": 128,
                "sha256": "same-checksum",
            }
        ],
    )
    prov_b = _provenance(
        "job-b",
        [
            {
                "uri": "s3://artifacts/result",
                "media_type": "text/plain",
                "size_bytes": 256,
                "sha256": "same-checksum",
            }
        ],
    )

    diff = compute_provenance_diff(prov_a, prov_b)

    assert diff.artifact_diffs == [
        FieldDiff(
            field="s3://artifacts/result:media_type",
            old="application/octet-stream",
            new="text/plain",
        ),
        FieldDiff(
            field="s3://artifacts/result:size_bytes",
            old=128,
            new=256,
        ),
    ]
    assert diff.summary["artifact_changes"] == 2


def test_artifact_diff_preserves_added_and_removed_behavior() -> None:
    prov_a = _provenance("job-a", [{"uri": "s3://artifacts/removed", "sha256": "old-checksum"}])
    prov_b = _provenance("job-b", [{"uri": "s3://artifacts/added", "sha256": "new-checksum"}])

    diff = compute_provenance_diff(prov_a, prov_b)

    assert diff.artifact_diffs == [
        FieldDiff(field="s3://artifacts/added", old="absent", new="present"),
        FieldDiff(field="s3://artifacts/removed", old="present", new="absent"),
    ]


def test_repeated_artifact_uris_are_compared_by_occurrence() -> None:
    repeated = "s3://artifacts/repeated"
    added = "s3://artifacts/added"
    removed = "s3://artifacts/removed"
    prov_a = _provenance(
        "job-a",
        [
            {"uri": repeated, "sha256": "old-first"},
            {"uri": repeated, "sha256": "same-last"},
            {"uri": added, "sha256": "same-added"},
            {"uri": removed, "sha256": "same-removed"},
            {"uri": removed, "sha256": "removed-duplicate"},
        ],
    )
    prov_b = _provenance(
        "job-b",
        [
            {"uri": repeated, "sha256": "new-first"},
            {"uri": repeated, "sha256": "same-last"},
            {"uri": added, "sha256": "same-added"},
            {"uri": added, "sha256": "added-duplicate"},
            {"uri": removed, "sha256": "same-removed"},
        ],
    )

    diff = compute_provenance_diff(prov_a, prov_b)

    assert diff.artifact_diffs == [
        FieldDiff(field=added, old="absent", new="present"),
        FieldDiff(field=removed, old="present", new="absent"),
        FieldDiff(
            field=f"{repeated}:sha256",
            old="old-first",
            new="new-first",
        ),
    ]
    assert diff.summary["artifact_changes"] == 3


def test_repeated_step_names_are_compared_by_occurrence() -> None:
    traces_a = [
        {"status": "same"},
        {"status": "old-empty"},
        {"step_name": "growing", "status": "same"},
        {"step_name": "growing", "status": "old"},
        {"step_name": "shrinking", "status": "same"},
        {"step_name": "shrinking", "status": "removed"},
    ]
    traces_b = [
        {"status": "same"},
        {"status": "new-empty"},
        {"step_name": "growing", "status": "same"},
        {"step_name": "growing", "status": "new"},
        {"step_name": "growing", "status": "added"},
        {"step_name": "shrinking", "status": "same"},
    ]

    diff = compute_provenance_diff(
        _provenance("job-a", []),
        _provenance("job-b", []),
        traces_a,
        traces_b,
    )

    assert diff.step_diffs == [
        StepDiff(step_name="", status="unchanged"),
        StepDiff(
            step_name="",
            status="changed",
            field_diffs=[FieldDiff(field="status", old="old-empty", new="new-empty")],
        ),
        StepDiff(step_name="growing", status="unchanged"),
        StepDiff(
            step_name="growing",
            status="changed",
            field_diffs=[FieldDiff(field="status", old="old", new="new")],
        ),
        StepDiff(step_name="growing", status="added"),
        StepDiff(step_name="shrinking", status="unchanged"),
        StepDiff(step_name="shrinking", status="removed"),
    ]
    assert diff.summary == {
        "job_field_changes": 0,
        "artifact_changes": 0,
        "steps_changed": 2,
        "steps_added": 1,
        "steps_removed": 1,
        "steps_unchanged": 3,
        "total_steps": 7,
    }
