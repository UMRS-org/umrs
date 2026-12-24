"""The generic playback derivative example stays registrable and stock."""

from __future__ import annotations

import json
from pathlib import Path

from umrs.pipeline_sdk.templates.playback_derivative_step import (
    MAX_INPUT_BYTES,
    PlaybackDerivativeStep,
)
from umrs.pipeline_sdk.workflow import WorkflowDefinition, load_steps
from umrs.server.workflow_selection import check_registration

from umrs_protocol.workflow_package import errors_of, workflow_package_problems

WORKFLOW_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "umrs_cfg_example"
    / "workflows"
    / "playback-derivative"
    / "workflow.json"
)
ENTRYPOINT = (
    "umrs.pipeline_sdk.templates.playback_derivative_step:PlaybackDerivativeStep"
)


def test_playback_derivative_bundle_is_registrable(monkeypatch):
    raw = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))

    assert errors_of(workflow_package_problems(raw)) == []
    check_registration(raw)
    monkeypatch.chdir(WORKFLOW_PATH.parent)
    definition = WorkflowDefinition.from_file(WORKFLOW_PATH)
    [step] = load_steps(definition)

    assert definition.execution_mode.value == "slurm"
    assert type(step) is PlaybackDerivativeStep
    assert raw["steps"][0]["entrypoint"] == ENTRYPOINT
    assert raw["selection"] == {
        "param": "videos",
        "form": "refs",
        "accept": [".mp4", ".mov", ".mkv", ".webm"],
        "max_total_bytes": MAX_INPUT_BYTES,
    }
    assert raw["steps"][0]["stage_inputs"] == {"params": ["videos"]}
    assert definition.steps[0].config == {
        "output_prefix": "playback",
        "audio_codec": "aac",
    }
    assert (step.output_prefix, step.audio_codec) == ("playback", "aac")
