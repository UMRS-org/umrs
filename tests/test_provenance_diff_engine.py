from __future__ import annotations

from typing import Any

from umrs.jobs.provenance_diff import FieldDiff, compute_provenance_diff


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
