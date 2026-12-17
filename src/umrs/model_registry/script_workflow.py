"""The one-step workflow that runs the script of a science model entry.

Pure: entry and state of its folder in, ``workflow.json`` out (2026-12-18, plan
step B2). The step is ``ModelScriptStep``. It gets the entry's bucket folder,
and the input files that one run parameter names.

The version is made from the content, so the same entry and folder give the
same version, and a changed one gives another. Start exactly the version you
were given: such versions have no useful order.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from umrs_protocol.endpoint_policy import ENDPOINT_OVERRIDES_KEY

from .models import ModelEntry, ModelRef, ModelRefType
from .script_contract import ModelScript

#: Only workflows made here have a name with this start; uploads are refused.
WORKFLOW_NAME_PREFIX = "model."
ENTRYPOINT = "umrs.pipeline_sdk.templates.model_script_step:ModelScriptStep"
#: The one run parameter that holds the script's own parameters, so none of
#: them can replace a setting of the step.
PARAMETERS = "parameters"
#: Run parameters with another meaning: an input folder cannot have their name.
RESERVED_PARAMETERS = frozenset(
    {
        "bucket",
        PARAMETERS,
        # filled in by the platform
        "project_id",
        "input_files",
        "mcp_tools",
        ENDPOINT_OVERRIDES_KEY,
    }
)
#: The longest name ``stage_inputs.params`` takes.
MAX_INPUT_NAME_CHARS = 128
#: The step may run this much longer than the script. So a script that takes
#: too long is stopped with its own message, not by the lane.
STEP_MARGIN_SECONDS = 300
#: A workflow name has at most 128 characters.
_MODEL_NAME_RE = re.compile(rf"[A-Za-z0-9._-]{{1,{128 - len(WORKFLOW_NAME_PREFIX)}}}")
#: Makes the script's schema a document of its own, so that a ``#/$defs/...``
#: in it still points into it.
_PARAMETERS_ID = "urn:umrs:model-script-parameters"


@dataclass(frozen=True)
class FolderState:
    """What the folder of a model holds now. The step refuses another state."""

    #: SHA-256 of the script.
    script_sha256: str
    #: ``rows_sha256`` of ``(name, SHA-256)`` of every ``.py`` file.
    python_sha256: str
    #: ``rows_sha256`` of ``(name, size, ETag)`` of every file.
    files_sha256: str


def _workflow_name(entry: ModelEntry) -> str:
    if not _MODEL_NAME_RE.fullmatch(entry.name):
        raise ValueError(
            f"model name {entry.name[:80]!r} cannot be part of a workflow name: it "
            f"needs 1-{128 - len(WORKFLOW_NAME_PREFIX)} characters of [A-Za-z0-9._-]"
        )
    return WORKFLOW_NAME_PREFIX + entry.name


def script_and_folder(entry: ModelEntry) -> tuple[ModelScript, ModelRef]:
    """What a run needs from *entry*. Raises ValueError naming what is missing."""
    if entry.script is None:
        raise ValueError(
            f"model {entry.name!r} has no script; only a model of type 'science' "
            "can be run as a workflow"
        )
    ref = entry.model_ref
    if ref is None or ref.ref_type is not ModelRefType.S3_REF:
        raise ValueError(
            f"model {entry.name!r} is at a path; a run needs its files in a bucket "
            "folder (model_ref)"
        )
    return entry.script, ref


def _input_parameter(script: ModelScript) -> str:
    """The run parameter that names the input files: ``inputs/`` -> ``inputs``."""
    name = script.input_prefix.removesuffix("/")
    if name in RESERVED_PARAMETERS:
        raise ValueError(
            f"script.input.prefix {script.input_prefix!r} cannot be used: the run "
            f"parameter {name!r} has another meaning"
        )
    if len(name) > MAX_INPUT_NAME_CHARS:
        raise ValueError(
            f"script.input.prefix is longer than {MAX_INPUT_NAME_CHARS} characters"
        )
    return name


def _routing_hints(script: ModelScript) -> dict[str, Any]:
    hints: dict[str, Any] = {"gpu": script.resources.gpu_count > 0}
    if script.resources.gpu_count:
        hints["gpu_count"] = script.resources.gpu_count
    if script.image:
        hints["image"] = script.image
    return hints


def _parameter_schema(script: ModelScript, input_name: str) -> dict[str, Any]:
    own = script.parameters or {"type": "object"}
    required = ["bucket", input_name]
    if own.get("required"):
        required.append(PARAMETERS)
    return {
        "type": "object",
        "required": required,
        "properties": {
            "bucket": {"type": "string"},
            input_name: {"type": "array", "items": {"type": "string"}},
            PARAMETERS: {"$id": _PARAMETERS_ID, **own},
        },
    }


def _step(entry: ModelEntry, input_name: str, state: FolderState) -> dict[str, Any]:
    script, ref = script_and_folder(entry)
    timeout = script.resources.timeout_seconds
    return {
        "name": "model",
        "depends_on": [],
        "timeout_seconds": timeout + STEP_MARGIN_SECONDS,
        "entrypoint": ENTRYPOINT,
        "routing_hints": _routing_hints(script),
        "stage_inputs": {
            "params": [input_name],
            "prefixes": [f"s3://{ref.bucket}/{ref.key}"],
        },
        "config": {
            "entry": {"id": entry.model_id, "name": entry.name},
            "script": script.file,
            "script_sha256": state.script_sha256,
            "model_files": {
                "bucket": ref.bucket,
                "prefix": ref.key,
                "python_sha256": state.python_sha256,
                "files_sha256": state.files_sha256,
            },
            "input_prefix": script.input_prefix,
            "output_globs": list(script.output_globs),
            "timeout_seconds": timeout,
        },
    }


def build_script_workflow(entry: ModelEntry, state: FolderState) -> dict[str, Any]:
    """The ``workflow.json`` that runs *entry* once.

    Raises ValueError when the entry cannot be run.
    """
    script, _folder = script_and_folder(entry)
    input_name = _input_parameter(script)
    workflow = {
        "name": _workflow_name(entry),
        "description": (
            f"Generated from model entry {entry.name}. "
            f"Runs {script.file} once in the sandbox."
        ),
        "source": {"type": "uploaded", "path": "."},
        "execution_mode": "slurm",
        "parameter_schema": _parameter_schema(script, input_name),
        "steps": [_step(entry, input_name, state)],
    }
    content = json.dumps(workflow, sort_keys=True).encode()
    return {**workflow, "version": f"1.0.0-e{hashlib.sha256(content).hexdigest()[:12]}"}
