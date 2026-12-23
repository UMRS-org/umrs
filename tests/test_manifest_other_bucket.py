"""Declared outputs in another bucket survive an in-memory output."""

from types import SimpleNamespace

from umrs.api.workflow_run_manifest import RunFacts, build_manifest
from umrs.server import step_staging


def _mixed_run() -> tuple[RunFacts, str, str]:
    execution_id = "run-1"
    memory_key = f"runs/{execution_id}/memory/result.txt"
    other_key = f"runs/{execution_id}/other/result.txt"
    record = SimpleNamespace(
        user_id="alice",
        params={"bucket": ""},
        steps={},
        results={
            "steps": {
                "memory": {"output_keys": [memory_key]},
                "other": {"output_keys": [f"s3://shared-results/{other_key}"]},
            },
            "blobs": {f"wf-runner-output/{memory_key}": b"in memory"},
        },
    )
    run = RunFacts(
        execution_id=execution_id,
        execution={"status": "succeeded", "params": record.params, "user_id": "alice"},
        record=record,
        rows=[],
        workflow={},
    )
    return run, memory_key, other_key


def test_mixed_in_memory_and_other_bucket_outputs_are_listed(monkeypatch) -> None:
    run, memory_key, other_key = _mixed_run()
    monkeypatch.setattr(
        step_staging,
        "bucket_owned_by",
        lambda bucket, owner: bucket == "shared-results" and owner == "alice",
    )

    manifest = build_manifest(run)

    assert [(output.bucket, output.key) for output in manifest.outputs] == [
        ("shared-results", other_key),
        ("wf-runner-output", memory_key),
    ]
    assert manifest.outputs[1].storage == "run_record"
    assert manifest.outputs_total == 2
    assert not any(warning.section == "outputs" for warning in manifest.warnings)


def test_unreadable_other_bucket_output_is_not_listed(monkeypatch) -> None:
    run, memory_key, other_key = _mixed_run()
    monkeypatch.setattr(step_staging, "bucket_owned_by", lambda *_: False)

    manifest = build_manifest(run)

    assert [(output.bucket, output.key) for output in manifest.outputs] == [
        ("wf-runner-output", memory_key)
    ]
    assert other_key not in {output.key for output in manifest.outputs}
    assert any(
        "1 declared output(s) are not known" in warning.reason
        for warning in manifest.warnings
    )
