"""Uploaded step code never runs in the UMRS server (ADR-074 D-2, Amendment 1).

Normal users upload their own workflows to run on connected HPCs. The
server must not import that code (an import runs the module's top-level
statements with every platform credential in reach) nor run it in-process:
it goes to the site's HPC lane, or the run is refused by name.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import umrs.pipeline_sdk
from umrs import workflow_plans
from umrs.pipeline_sdk.step import StepResult
from umrs.pipeline_sdk.templates.model_script_step import ModelScriptStep
from umrs.pipeline_sdk.templates.shell_step import ShellStep
from umrs.pipeline_sdk.templates.video_step import VideoStep
from umrs.server import intent_proposal
from umrs.server import workflow_runner as wr
from umrs.server.hpc_user_work import hpc_lane_of
from umrs.server.step_router import RoutingDecision
from umrs.server.step_trust import is_uploaded_step, uploaded_code_lane
from umrs.server.workflow_execution_registry import ExecutionRecord

_CALLER_COMMAND_STEPS = (ShellStep, VideoStep, ModelScriptStep)


def _upload(root: Path, marker: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    (root / "usermod.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('imported in this process')\n"
        "from umrs.pipeline_sdk import Step, StepResult\n\n"
        "class UserStep(Step):\n"
        "    name = 'user'\n"
        "    def setup(self, config): pass\n"
        "    def teardown(self): pass\n"
        "    def run(self, ctx): return StepResult(output_keys=['ran-in-server'])\n",
        encoding="utf-8",
    )
    return str(root)


_WF = {
    "execution_mode": "in_process",
    "steps": [{"name": "s1", "entrypoint": "usermod:UserStep", "config": {}}],
}


class _FakeHpc:
    """Stands in for the Slurm lane; records what it was handed."""

    name = "slurm"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def execute(self, *, entrypoint, config, ctx):
        self.calls.append({"entrypoint": entrypoint, "metadata": dict(ctx.metadata)})
        return StepResult(output_keys=["ran-on-hpc"])


@pytest.fixture(autouse=True)
def _no_leaked_module():
    saved_path = list(sys.path)
    yield
    sys.path[:] = saved_path
    sys.modules.pop("usermod", None)


def test_uploaded_code_is_refused_by_name_without_an_hpc_lane(tmp_path, monkeypatch):
    monkeypatch.setattr("umrs.server.step_trust.hpc_lane_available", lambda: False)
    marker = tmp_path / "marker"
    record = ExecutionRecord(execution_id="e1", workflow_name="w", user_id="u")
    wr.run_workflow_record(record, source_path=_upload(tmp_path / "wf", marker), workflow_json=_WF)
    assert record.status == "failed"
    assert "connected HPC" in (record.error or "")
    assert not marker.exists(), "the uploaded module ran in the server"
    assert "usermod" not in sys.modules


def test_uploaded_code_runs_on_the_hpc_lane_never_in_the_server(tmp_path, monkeypatch):
    monkeypatch.setattr("umrs.server.step_trust.hpc_lane_available", lambda: True)
    # ADR-112: uploaded code on the HPC lane is user work; this test site is
    # undeclared, so only an admin's run is admitted.
    monkeypatch.setattr("umrs.shared.hpc_user_work_access.user_is_admin", lambda _user: True)
    hpc = _FakeHpc()
    names: list = []

    def _build(*, name=None):
        names.append(name)
        return hpc

    monkeypatch.setattr(wr, "build_step_executor", _build)
    marker = tmp_path / "marker"
    source = _upload(tmp_path / "wf", marker)
    record = ExecutionRecord(execution_id="e2", workflow_name="w", user_id="u")
    wr.run_workflow_record(record, source_path=source, workflow_json=_WF)
    assert record.status == "succeeded", record.error
    assert names == ["slurm"]  # the manifest's in_process does not stand
    assert hpc.calls and hpc.calls[0]["entrypoint"] == "usermod:UserStep"
    assert source in hpc.calls[0]["metadata"].values()
    assert not marker.exists(), "the uploaded module ran in the server"
    assert source not in sys.path


def test_classification():
    assert is_uploaded_step("umrs.pipeline_sdk.templates.shell_step:ShellStep", None)
    assert is_uploaded_step("umrs.pipeline_sdk.templates.video_step:VideoStep", None)
    assert not is_uploaded_step("umrs.pipeline_sdk.templates.llm_step:LLMStep", None)
    assert not is_uploaded_step("", "/")  # a gate step is no code


MODEL_SCRIPT = "umrs.pipeline_sdk.templates.model_script_step:ModelScriptStep"


@pytest.mark.parametrize(
    "entrypoint",
    [
        MODEL_SCRIPT,
        # The same file under another import path: from the repository root
        # (``src`` is a plain folder) and from inside the package.
        "src.umrs.pipeline_sdk.templates.model_script_step:ModelScriptStep",
        "src.umrs.pipeline_sdk.templates.video_step:VideoStep",
        "pipeline_sdk.templates.shell_step:ShellStep",
        "site_plugins.models:ModelScriptStep",
    ],
)
def test_a_caller_command_template_is_uploaded_code_by_any_path(entrypoint):
    assert is_uploaded_step(entrypoint, None)
    assert is_uploaded_step(entrypoint, "/")


def test_no_platform_module_offers_such_a_template_under_another_name():
    """An alias or a subclass would pass as an operator's step."""
    found = []
    for info in pkgutil.walk_packages(umrs.pipeline_sdk.__path__, "umrs.pipeline_sdk."):
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if isinstance(value, type) and issubclass(value, _CALLER_COMMAND_STEPS):
                found.append(f"{info.name}:{name}")
    assert MODEL_SCRIPT in found
    assert [entry for entry in found if not is_uploaded_step(entry, None)] == []


def test_an_alias_or_subclass_in_the_uploaded_tree_is_uploaded_code(tmp_path):
    (tmp_path / "mine.py").write_text(
        "from umrs.pipeline_sdk.templates.model_script_step import ModelScriptStep as Plain\n"
        "class Child(Plain): pass\n"
    )
    assert is_uploaded_step("mine:Plain", str(tmp_path))
    assert is_uploaded_step("mine:Child", str(tmp_path))


_MODEL_STEP = {"name": "model", "entrypoint": MODEL_SCRIPT, "config": {}}
_LLM_STEP = {"name": "llm", "entrypoint": "umrs.pipeline_sdk.templates.llm_step:LLMStep"}


def test_every_lane_decision_treats_a_model_script_as_uploaded_code(monkeypatch):
    """Runner, plan and gate: the platform step beside it keeps its own lane."""
    monkeypatch.setattr("umrs.server.step_trust.hpc_lane_available", lambda: True)
    steps = [_MODEL_STEP, _LLM_STEP]
    workflow = {"execution_mode": "in_process", "steps": steps}

    lanes = wr._StepLanes("sandbox", "server", None)
    assert [lanes.pick(step) for step in steps] == ["sandbox", "server"]

    uploaded, template, refusal = workflow_plans._run_lanes(workflow, steps, "")
    assert (uploaded, template, refusal) == ("slurm", "inproc", "")
    planned = [workflow_plans._step_lane(step, "", uploaded, template) for step in steps]
    assert planned == ["slurm", "inproc"]

    assert hpc_lane_of([_MODEL_STEP], None, "inproc") == "slurm"
    request = SimpleNamespace(workflow_json={"steps": [_MODEL_STEP]}, source_path=None)
    intent_proposal.check_lanes(request)
    request.workflow_json = workflow
    with pytest.raises(intent_proposal.IntentInvalid, match="'llm' would not run"):
        intent_proposal.check_lanes(request)


def test_a_model_script_gets_no_routed_credential():
    decision = RoutingDecision(
        api_base="http://model", api_key="sk-platform", headers={"X-Key": "k"}
    )
    config: dict = {}
    wr._apply_step_routing(config, decision, _MODEL_STEP, None)
    assert not {"api_key", "headers", "_routing"} & set(config)


@pytest.mark.parametrize("policy", ["refuse", "legacy_in_process"])
def test_a_model_script_never_runs_on_a_site_without_a_staged_lane(monkeypatch, policy):
    """Refused; with the old switch the template itself refuses."""
    monkeypatch.setattr("umrs.server.step_trust._load_site_env", lambda: None)
    monkeypatch.setattr("umrs.shared.uploaded_code.load_site_env", lambda: None)
    for name in ("UMRS_SLURM_STEP_SUBMIT", "UMRS_STEP_UPLOADED_CODE_LANE", "UMRS_STEP_STAGED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("UMRS_STEP_UPLOADED_CODE", policy)
    monkeypatch.setattr("subprocess.Popen", None)
    config = {
        "script": "run.py",
        "script_sha256": "0" * 64,
        "model_files": {
            "bucket": "alice.proj.data",
            "prefix": "models/m/",
            "python_sha256": "0" * 64,
            "files_sha256": "0" * 64,
        },
        "input_prefix": "inputs/",
        "output_globs": ["outputs/*"],
    }
    record = ExecutionRecord(execution_id="e3", workflow_name="w", user_id="u")
    workflow = {"execution_mode": "in_process", "steps": [_MODEL_STEP | {"config": config}]}
    wr.run_workflow_record(record, source_path=None, workflow_json=workflow)
    assert record.status == "failed"
    wanted = "connected HPC" if policy == "refuse" else "only in the sandbox"
    assert wanted in (record.error or "")


def test_lane_choice(monkeypatch):
    monkeypatch.delenv("UMRS_STEP_EXECUTOR", raising=False)
    monkeypatch.setattr("umrs.server.step_trust.hpc_lane_available", lambda: True)
    assert uploaded_code_lane("inproc") == "slurm"
    assert uploaded_code_lane("slurm-remote") == "slurm-remote"
    monkeypatch.setattr("umrs.server.step_trust.hpc_lane_available", lambda: False)
    assert uploaded_code_lane(None) is None
