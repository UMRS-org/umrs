"""The ``script`` block of a science model (2026-12-18, plan step B1).

Pure: no database, no object store, nothing is run. The last tests pin facts
of today that the next steps (one-command run, model folder) build on.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from umrs.model_registry import script_contract
from umrs.model_registry.capabilities import ModelCapabilities
from umrs.model_registry.models import MODEL_TYPE_VALUES, ModelEntry, ServingProfile
from umrs.model_registry.runtime_config import RuntimeConfig
from umrs.model_registry.script_contract import (
    MAX_OUTPUT_GLOBS,
    MAX_PARAMETERS_BYTES,
    MAX_PATH_CHARS,
    ModelScript,
)
from umrs.pipeline_sdk.step import StepContext
from umrs.pipeline_sdk.templates.shell_step import ShellStep
from umrs.pipeline_sdk.workflow import StepSpec

from umrs_protocol.workflow_package import workflow_package_problems

ENTRY = json.loads((Path(__file__).parent / "fixtures/science_model/linear-demo.json").read_text())
PARAMETERS = {"type": "object", "properties": {"scale": {"type": "number"}}}


def _block(path: str = "", value: object = None) -> dict:
    """The example block with the value at a dotted *path* replaced."""
    block = copy.deepcopy(ENTRY["script"])
    *parents, last = path.split(".")
    target = block
    for key in parents:
        target = target[key]
    if path:
        target[last] = value
    return block


def test_the_worked_example_round_trips():
    script = ModelScript.from_dict(ENTRY["script"])
    assert script.to_dict() == ENTRY["script"]
    assert ModelScript.from_dict(script.to_dict()) == script


def test_the_short_form_gets_the_defaults():
    script = ModelScript.from_dict(
        {
            "file": "code/run.py",
            "input": {"prefix": "in/"},
            "output": {"globs": ["outputs/*"]},
        }
    )
    assert script.to_dict() == {
        "file": "code/run.py",
        "input": {"prefix": "in/"},
        "output": {"globs": ["outputs/*"]},
        "image": "",
        "resources": {"gpu_count": 0, "timeout_seconds": 3600},
    }


def test_parameters_round_trip():
    script = ModelScript.from_dict(_block("parameters", PARAMETERS))
    assert script.to_dict()["parameters"] == PARAMETERS


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("file", "/etc/run.py", "script.file must be a relative path"),
        ("file", "~/run.py", "script.file must be a relative path"),
        ("file", "../run.py", r"script.file must not hold '\.\.'"),
        ("file", "a//run.py", "script.file must not hold"),
        ("file", "a\\run.py", "backslash"),
        ("file", "run.py\n", "control character"),
        ("file", "\ud800.py", "surrogate"),
        ("file", "*.py", "wildcard"),
        ("file", "run.sh", "must name a Python file"),
        ("file", "", "script needs|non-empty"),
        ("file", 3, "non-empty string"),
        ("file", "a" * MAX_PATH_CHARS + ".py", "longer than"),
        ("input", None, "script needs: input"),
        ("input.prefix", "inputs", "must end with '/': write 'inputs/'"),
        ("input.prefix", "s3://bucket/in/", "must not hold"),
        ("input.prefix", "a/../../b/", "must not hold"),
        ("input.prefix", "in*/", "wildcard"),
        ("input.suffix", ".npy", r"script.input has unknown key\(s\): suffix"),
        ("output.globs", [], "list of 1 to"),
        ("output.globs", "outputs/*", "list of 1 to"),
        ("output.globs", ["outputs/*"] * (MAX_OUTPUT_GLOBS + 1), "list of 1 to"),
        ("output.globs", ["*.npy"], "under 'outputs/'"),
        ("output.globs", ["outputs/../inputs/*"], "must not hold"),
        ("output.globs", ["outputs/\udfff"], "surrogate"),
        ("image", "no spaces allowed", "container image name"),
        ("image", 5, "container image name"),
        ("resources.gpu_count", -1, "whole number from 0"),
        ("resources.gpu_count", True, "whole number"),
        ("resources.gpu_count", "1", "whole number"),
        ("resources.timeout_seconds", 0, "whole number from 1"),
        ("resources.timeout_seconds", 10**9, "whole number from 1"),
        ("resources.memory_gb", 4, r"script.resources has unknown key\(s\): memory_gb"),
        ("parameters", [], '"type": "object"'),
        ("parameters", {"type": "string"}, '"type": "object"'),
        ("parameters", {"type": "object", "required": "x"}, "not a valid JSON Schema"),
        ("parameters", {"type": "object", "default": {1, 2}}, "not plain JSON"),
        (
            "parameters",
            {"type": "object", "title": "x" * MAX_PARAMETERS_BYTES},
            "larger than",
        ),
        ("parameters", {"type": "object", "title": "a\x00"}, "script.parameters must not hold"),
        ("parameters", {"type": "object", "enum": [{"a": ["\ud800"]}]}, "must not hold"),
        ("parameters", {"type": "object", "properties": {"\x00": {}}}, "must not hold"),
        ("model_dir", "/models", r"script has unknown key\(s\): model_dir"),
    ],
)
def test_a_bad_value_is_refused_by_name(path, value, message):
    with pytest.raises(ValueError, match=message):
        ModelScript.from_dict(_block(path, value))


def test_the_size_of_parameters_is_checked_before_the_schema(monkeypatch):
    """The schema check takes longer the larger the schema is."""

    def no_check(*_args, **_kwargs):
        raise AssertionError("a schema over the limit was checked")

    monkeypatch.setattr(script_contract.Draft202012Validator, "check_schema", no_check)
    large = {"type": "object", "allOf": [{}] * 6000}
    assert 16 * 1024 == MAX_PARAMETERS_BYTES < len(json.dumps(large))
    with pytest.raises(ValueError, match="larger than 16384 bytes"):
        ModelScript.from_dict(_block("parameters", large))


def test_parameters_keep_all_other_text():
    """The escape text itself and a character outside the 16-bit range are fine."""
    schema = PARAMETERS | {"title": "\\u0000 \U0001f9ea \n"}
    assert ModelScript.from_dict(_block("parameters", schema)).parameters == schema


@pytest.mark.parametrize("block", ["run.py", [], 1])
def test_a_block_that_is_no_object_is_refused(block):
    with pytest.raises(ValueError, match="script must be an object"):
        ModelScript.from_dict(block)


def test_an_entry_keeps_its_script_in_every_form():
    entry = ModelEntry(model_id="mdl-1", owner_id="alice", **ENTRY)
    assert entry.to_dict()["script"] == ENTRY["script"]
    assert ModelEntry.from_dict(entry.to_dict()) == entry


def test_an_entry_without_a_script_still_reads():
    old = {"model_id": "mdl-1", "name": "m", "scope": "system", "model_type": "llm"}
    assert ModelEntry.from_dict(old).to_dict()["script"] is None


# -- facts of today that the next steps rely on -------------------------------


@pytest.mark.parametrize("block", [ServingProfile, ModelCapabilities, RuntimeConfig])
def test_the_other_json_blocks_drop_an_unknown_key(block):
    """Why the script has a column of its own."""
    assert "x_new" not in block.from_dict({"x_new": 1}).to_dict()


def test_a_step_cannot_ask_for_a_science_endpoint():
    assert "science" in MODEL_TYPE_VALUES
    with pytest.raises(ValueError, match="model_type must be one of"):
        StepSpec(name="s", entrypoint="m:C", model_type="science").validate()


def test_the_example_maps_to_a_valid_one_step_workflow():
    """The target shape of the one-command run; no code builds it yet."""
    script = ModelScript.from_dict(ENTRY["script"])
    workflow = {
        "name": ENTRY["name"],
        "version": "1.0.0",
        "description": ENTRY["description"],
        "source": {"type": "uploaded", "path": "."},
        "execution_mode": "slurm",
        "steps": [
            {
                "name": "run",
                "entrypoint": "umrs.pipeline_sdk.templates.shell_step:ShellStep",
                "depends_on": [],
                "timeout_seconds": script.resources.timeout_seconds,
                "stage_inputs": {"prefixes": [script.input_prefix]},
                "config": {
                    "command": f"python /src/{script.file}",
                    "output_globs": list(script.output_globs),
                },
            }
        ],
    }
    assert workflow_package_problems(workflow) == []


def test_the_shell_step_of_a_one_step_workflow_sees_no_input():
    """The runner fills ``input_keys`` from parent steps only. The step that
    gives a script its staged input changes this test on purpose."""
    uploaded: dict[str, bytes] = {}

    class _Store:
        def put_object(self, *, Key, Body, **_kw):
            uploaded[Key] = Body

    step = ShellStep()
    step.setup(
        {
            "command": 'ls -A "$UMRS_INPUTS_DIR" > "$UMRS_OUTPUTS_DIR/seen.txt"',
            "output_globs": ["outputs/seen.txt"],
        }
    )
    step.run(
        StepContext(
            s3=_Store(),
            input_bucket="in",
            input_keys=[],
            output_bucket="out",
            config={},
            run_id="r1",
        )
    )
    assert uploaded == {"shell/r1/seen.txt": b""}
