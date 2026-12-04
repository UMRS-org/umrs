"""The system demo workflows under ``demos/system`` (2026-12-04).

Each bundle must pass the checks an upload runs, resolve its entrypoints to
``Step`` subclasses, import nothing outside the standard library and
``umrs.pipeline_sdk`` (the stock step image has nothing else), and its
steps must run under what the connected-HPC lane gives a step: the real
``StagedS3Client`` over the declared ``stage_inputs`` prefixes and the
parents' output keys, and the real endpoint client over a Unix socket.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import socketserver
import sys
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from umrs.pipeline_sdk.endpoint import ENDPOINT_SOCKET_ENV, NoRoutedEndpoint
from umrs.pipeline_sdk.staged_s3 import StagedS3Client, split_s3_ref
from umrs.pipeline_sdk.step import Step, StepContext, StepResult
from umrs.pipeline_sdk.workflow import (
    ExecutionMode,
    SourceType,
    StepSpec,
    WorkflowDefinition,
    _import_step_class,
)
from umrs.server.file_handling import _package_check, handle_upload_workflow
from umrs.server.workflow_runner import _assemble_step_config
from umrs.server.workflow_versions import is_semver

DEMOS = Path(__file__).resolve().parents[1] / "demos" / "system"
NAMES = ["demo-custom-model", "demo-hello", "demo-pipeline", "demo-vision-bentoml"]
BUCKET = "alice.proj.demo"
OUT = BUCKET + "-output"
RUN_ID = "wf-demo-test"


def _manifest(name: str) -> dict[str, Any]:
    return json.loads((DEMOS / name / "workflow.json").read_text(encoding="utf-8"))


# ── what an upload checks ───────────────────────────────────────────────────


def test_the_four_system_demos_are_the_bundles_present():
    found = sorted(p.parent.name for p in DEMOS.glob("*/workflow.json"))
    assert found == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_a_bundle_meets_the_upload_contract_without_advice(name):
    raw = (DEMOS / name / "workflow.json").read_bytes()
    warnings, version = _package_check(raw)
    assert warnings == []
    # A changed bundle raises its version (ADR-113): the vision demo dropped
    # its svc-vision2 pin on 2026-12-04.
    expected = "1.1.0" if name == "demo-vision-bentoml" else "1.0.0"
    assert is_semver(version) and version == expected


@pytest.mark.parametrize("name", NAMES)
def test_a_bundle_follows_the_staged_lane_shape(name):
    workflow = WorkflowDefinition.from_file(DEMOS / name / "workflow.json")
    assert workflow.name == name  # the folder name is the workflow name
    assert workflow.execution_mode is ExecutionMode.SLURM
    assert (workflow.source.type, workflow.source.path) == (SourceType.UPLOADED, ".")
    assert all(step.depends_on is not None for step in workflow.steps)
    assert (DEMOS / name / "README.md").read_text(encoding="utf-8").startswith(f"# {name}")


def _zip_bundle(name: str, tmp_path: Path) -> str:
    target = tmp_path / f"{name}.zip"
    with zipfile.ZipFile(target, "w") as zf:
        for path in sorted((DEMOS / name).iterdir()):
            if path.is_file():
                zf.write(path, path.name)
    return str(target)


@pytest.mark.parametrize("name", NAMES)
def test_a_bundle_is_accepted_by_the_upload_handler(name, tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(tmp_path / "state"))
    ok, dest, notice = handle_upload_workflow("admin", _zip_bundle(name, tmp_path), name)
    assert ok, notice
    assert notice is None
    assert Path(dest, "steps.py").is_file()


def _step_class(name: str, step: dict[str, Any]) -> type[Step]:
    """The step class, loaded as the runner loads it; no ``__pycache__`` is
    left in the source tree (it would end up in a zipped bundle)."""
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        return _import_step_class(StepSpec.from_dict(step), DEMOS / name)
    finally:
        sys.dont_write_bytecode = previous


@pytest.mark.parametrize("name", NAMES)
def test_every_entrypoint_resolves_to_a_step_subclass(name):
    for step in _manifest(name)["steps"]:
        cls = _step_class(name, step)
        assert issubclass(cls, Step)
        assert cls.name == step["name"]


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add(node.module or "")
    return roots


@pytest.mark.parametrize("name", NAMES)
def test_steps_import_only_the_standard_library_and_the_sdk(name):
    foreign = {
        module
        for module in _imported_roots(DEMOS / name / "steps.py")
        if module != "umrs.pipeline_sdk" and module.split(".")[0] not in sys.stdlib_module_names
    }
    assert foreign == set()


@pytest.mark.parametrize("name", NAMES)
def test_every_capability_tag_is_one_the_router_can_match(name):
    """An unknown tag (``llm``, say) matches no model: the step would fail
    at routing on every site."""
    from umrs.api.endpoints import _CAPABILITY_TAG_MAP

    for step in _manifest(name)["steps"]:
        assert set(step.get("requires", [])) <= set(_CAPABILITY_TAG_MAP), step["name"]


def test_the_vision_demo_names_an_adapter_the_service_ships():
    [segment] = [s for s in _manifest("demo-vision-bentoml")["steps"] if s["name"] == "segment"]
    adapters = DEMOS.parents[1] / "src" / "umrs" / "vision_service" / "default_adapters"
    assert (adapters / f"{segment['config']['adapter']}_adapter.py").is_file()
    # 2026-12-04: no model pin. A pin no candidate matches narrows nothing,
    # and the router picks the one vision model the caller may use (the
    # site's service, or one the caller serves with 'r4 endpoint up').
    assert (segment["requires"], segment["model_type"]) == (["vision"], "vision")
    assert "model" not in segment


def test_the_custom_model_demo_routes_by_model_type_and_pins_no_model():
    [ask] = [s for s in _manifest("demo-custom-model")["steps"] if s["name"] == "ask"]
    assert ask["model_type"] == "llm"
    assert "model" not in ask and "requires" not in ask
    assert "api_base" not in ask["config"]


# ── the older in-repo workflow manifests ────────────────────────────────────

_REPO = DEMOS.parents[1]
_OLDER_ROOTS = (_REPO / "demos", _REPO / "src" / "umrs_cfg_example" / "workflows")


def _older_manifests() -> list[Path]:
    """Every workflow manifest shipped outside demos/system."""
    found = [path for root in _OLDER_ROOTS for path in root.rglob("workflow*.json")]
    return sorted(path for path in found if DEMOS not in path.parents)


@pytest.mark.parametrize("path", _older_manifests(), ids=lambda p: str(p.relative_to(_REPO)))
def test_an_older_manifest_passes_the_upload_check_and_names_no_service_url(path):
    """Until 2026-12-04 these carried ``"version": "1.0"`` (an upload refuses
    it) and two a hardcoded ``bentoml_url`` no step read."""
    raw = path.read_bytes()
    _warnings, version = _package_check(raw)
    assert is_semver(version)
    assert b"bentoml_url" not in raw


def test_the_older_manifests_are_found():
    assert len(_older_manifests()) >= 9


# ── running the steps as the staged lane would ──────────────────────────────


class Lane:
    """Runs a bundle's steps in order. Each step reads through a fresh
    ``StagedS3Client`` holding the source objects under its declared
    prefixes and its parents' output keys, and nothing else."""

    def __init__(self, name: str, tmp_path: Path, source: dict[str, bytes] | None = None):
        self.name = name
        self.root = tmp_path / "lane"
        self.source = dict(source or {})
        self.outputs: dict[str, bytes] = {}
        self.results: dict[str, StepResult] = {}
        #: The model name a routing decision fills in for a routed step.
        self.routed_model = ""

    def _config(self, step: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """The step config as the runner builds it: trigger params are
        defaults, then the routing decision fills ``model`` if still unset."""
        config = _assemble_step_config(step, params)
        if self.routed_model and step.get("model_type"):
            config.setdefault("model", self.routed_model)
        return config

    def _stage(self, in_dir: Path, staged: dict[str, bytes], prefixes: list[str]) -> None:
        manifest: dict[str, Any] = {"objects": {}, "prefixes": prefixes, "output_bucket": OUT}
        for full, data in staged.items():
            (in_dir / full).parent.mkdir(parents=True, exist_ok=True)
            (in_dir / full).write_bytes(data)
            manifest["objects"][full] = {"path": full, "size": len(data), "etag": '"e"'}
        (in_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def _client(self, step: dict[str, Any], upstream: list[str]) -> tuple[StagedS3Client, Path]:
        in_dir, out_dir = self.root / step["name"] / "in", self.root / step["name"] / "out"
        in_dir.mkdir(parents=True)
        out_dir.mkdir()
        refs = [
            split_s3_ref(prefix, BUCKET, allow_empty_key=True)
            for prefix in step.get("stage_inputs", {}).get("prefixes", [])
        ]
        staged = {f"{OUT}/{key}": self.outputs[key] for key in upstream}
        for bucket, prefix in refs:
            staged.update(
                {f"{bucket}/{k}": v for k, v in self.source.items() if k.startswith(prefix)}
            )
        self._stage(in_dir, staged, [f"{bucket}/{prefix}" for bucket, prefix in refs])
        return StagedS3Client(str(in_dir), str(out_dir)), out_dir / OUT

    def _collect(self, written: Path, result: StepResult) -> None:
        for path in written.rglob("*"):
            if path.is_file():
                self.outputs[path.relative_to(written).as_posix()] = path.read_bytes()
        missing = [key for key in result.output_keys if key not in self.outputs]
        assert missing == [], f"output_keys name objects the step did not write: {missing}"

    def run_step(self, step: dict[str, Any], params: dict[str, Any]) -> StepResult:
        upstream = [key for dep in step["depends_on"] for key in self.results[dep].output_keys]
        s3, written = self._client(step, upstream)
        config = self._config(step, params)
        instance = _step_class(self.name, step)()
        instance.setup(config)
        ctx = StepContext(
            s3=s3,
            input_bucket=BUCKET,
            input_keys=upstream,
            output_bucket=OUT,
            parent_output_bucket=OUT if step["depends_on"] else "",
            config=config,
            run_id=RUN_ID,
        )
        result = instance.run(ctx)
        instance.teardown()
        self._collect(written, result)
        self.results[step["name"]] = result
        return result

    def run(self, **params: Any) -> dict[str, StepResult]:
        for step in _manifest(self.name)["steps"]:  # declared in dependency order
            self.run_step(step, {"bucket": BUCKET, **params})
        return self.results

    def json(self, key: str) -> Any:
        return json.loads(self.outputs[key])


def test_hello_writes_one_json_file(tmp_path):
    lane = Lane("demo-hello", tmp_path)
    results = lane.run()
    body = lane.json("hello.json")
    assert results["hello"].output_keys == ["hello.json"]
    assert (body["run_id"], body["input_bucket"], body["output_bucket"]) == (RUN_ID, BUCKET, OUT)
    assert body["message"] == "hello from a UMRS workflow step"
    assert body["written_at"].endswith("+00:00")


def test_hello_takes_its_message_from_a_trigger_param(tmp_path):
    lane = Lane("demo-hello", tmp_path)
    lane.run(message="good morning")
    assert lane.json("hello.json")["message"] == "good morning"


def test_pipeline_runs_on_an_empty_bucket_with_its_sample_and_says_so(tmp_path):
    lane = Lane("demo-pipeline", tmp_path)
    results = lane.run()
    assert results["preprocess"].extra["used_builtin_sample"] is True
    assert "built-in sample" in results["preprocess"].extra["note"]
    summary = lane.json("summary.json")
    assert summary["used_builtin_sample"] is True
    assert (summary["files"], summary["total_lines"]) == (1, 3)
    report = lane.outputs["report.md"].decode()
    assert "used the built-in sample" in report
    assert "| clean/builtin-sample.txt |" in report


_TEXTS = {
    "inputs/a.txt": b"The  Quick brown fox.\n\nThe lazy dog\n",
    "inputs/sub/b.txt": b"A fox is a fox\n",
    "inputs/notes.md": b"not a text file\n",
    "other/c.txt": b"outside the declared prefix\n",
}


def test_pipeline_cleans_counts_and_joins_the_declared_inputs(tmp_path):
    lane = Lane("demo-pipeline", tmp_path, _TEXTS)
    results = lane.run()
    assert results["preprocess"].output_keys == [
        "clean/a.txt",
        "clean/sub/b.txt",
        "clean/source.json",
    ]
    assert lane.outputs["clean/a.txt"] == b"the quick brown fox.\nthe lazy dog"
    counts = lane.json("word_count.json")
    assert counts["files"] == {"clean/a.txt": 7, "clean/sub/b.txt": 2}
    assert counts["top_words"][0] == ["fox", 3]
    stats = lane.json("text_stats.json")
    assert stats["files"]["clean/a.txt"] == {"lines": 2, "characters": 33, "longest_line": 20}
    assert results["postprocess"].output_keys == ["report.md", "summary.json"]
    assert results["postprocess"].extra == {
        "run_id": RUN_ID,
        "files": 2,
        "total_words": 9,
        "total_lines": 3,
        "total_characters": 47,
        "used_builtin_sample": False,
    }


def test_pipeline_fan_out_steps_both_wait_only_for_preprocess():
    steps = {step["name"]: step["depends_on"] for step in _manifest("demo-pipeline")["steps"]}
    assert steps == {
        "preprocess": [],
        "word_count": ["preprocess"],
        "text_stats": ["preprocess"],
        "postprocess": ["word_count", "text_stats"],
    }


def test_pipeline_param_fills_an_unset_config_key_but_not_a_set_one(tmp_path):
    """min_word_length is not in workflow.json, so the trigger param sets it;
    top_n is, so the manifest's value stays."""
    lane = Lane("demo-pipeline", tmp_path, _TEXTS)
    lane.run(min_word_length="5", top_n="1")
    counts = lane.json("word_count.json")
    assert counts["min_word_length"] == 5
    assert counts["files"] == {"clean/a.txt": 2, "clean/sub/b.txt": 0}
    assert len(counts["top_words"]) == 2  # quick, brown: top_n stayed 10


# ── a routed endpoint over the step's Unix socket ───────────────────────────


class _Endpoint(BaseHTTPRequestHandler):
    """A stand-in for the forwarder's upstream: vLLM and vision task paths."""

    served = ["my-model"]
    seen: list[dict[str, Any]] = []
    vision_result: dict[str, Any] = {}

    def log_message(self, *_args: Any) -> None:
        pass

    def _reply(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        answers = {
            "/v1/models": {"data": [{"id": name} for name in self.served]},
            "/infer/status": {"status": "success"},
            "/infer/get": self.vision_result,
        }
        type(self).seen.append({"path": url.path, "query": parse_qs(url.query)})
        self._reply(200 if url.path in answers else 404, answers.get(url.path, {}))

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "body": body})
        if self.path == "/infer/submit":
            self._reply(200, {"task_id": f"task-{len(self.seen)}"})
        elif body.get("model") not in self.served:
            self._reply(404, {"error": f"model {body.get('model')} not found"})
        else:
            answer = "answer to: " + body["messages"][0]["content"]
            self._reply(200, {"choices": [{"message": {"content": answer}}]})


@pytest.fixture
def endpoint(monkeypatch):
    """A live Unix socket named by UMRS_STEP_ENDPOINT_SOCKET. It sits in a
    short scratch directory: an AF_UNIX path holds about 100 bytes, which a
    pytest ``tmp_path`` can exceed."""
    scratch = tempfile.mkdtemp(prefix="ep-")
    path = os.path.join(scratch, "s")
    _Endpoint.seen = []
    _Endpoint.served = ["my-model"]
    _Endpoint.vision_result = {"num_objects": 2, "scores": [0.9, 0.7], "boxes": [[0, 0, 4, 4]]}
    server = socketserver.ThreadingUnixStreamServer(path, _Endpoint)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(ENDPOINT_SOCKET_ENV, path)
    yield _Endpoint
    server.shutdown()
    server.server_close()
    shutil.rmtree(scratch, ignore_errors=True)


def _posts(endpoint, path: str) -> list[dict[str, Any]]:
    return [call["body"] for call in endpoint.seen if call["path"] == path and "body" in call]


def test_custom_model_asks_the_named_model_and_reports(tmp_path, endpoint):
    lane = Lane("demo-custom-model", tmp_path)
    results = lane.run(model="my-model")
    chats = _posts(endpoint, "/v1/chat/completions")
    assert [chat["model"] for chat in chats] == ["my-model"] * 3
    assert (chats[0]["max_tokens"], chats[0]["temperature"]) == (200, 0.0)
    assert results["ask"].extra == {"model": "my-model", "answered": 3}
    report = lane.outputs["answers.md"].decode()
    assert "model: my-model" in report
    assert "answer to: Reply with the single word: ready" in report


def test_custom_model_without_a_model_param_uses_what_the_endpoint_serves(tmp_path, endpoint):
    lane = Lane("demo-custom-model", tmp_path)
    lane.run(question="What is 2 + 2?")
    assert lane.json("prompts.json") == [{"id": 1, "question": "What is 2 + 2?"}]
    assert lane.json("answers.json")["model"] == "my-model"
    assert lane.json("answers.json")["answers"][0]["answer"] == "answer to: What is 2 + 2?"


def test_custom_model_says_when_the_routed_endpoint_serves_another_model(tmp_path, endpoint):
    endpoint.served = ["svc-chat"]
    lane = Lane("demo-custom-model", tmp_path)
    with pytest.raises(RuntimeError) as refused:
        lane.run(model="my-model")
    message = str(refused.value)
    assert "does not serve 'my-model'" in message and "svc-chat" in message
    assert _posts(endpoint, "/v1/chat/completions") == []


def test_custom_model_uses_the_model_the_platform_routed_when_no_param_names_one(
    tmp_path, endpoint
):
    endpoint.served = ["another-model", "routed-model"]
    lane = Lane("demo-custom-model", tmp_path)
    lane.routed_model = "routed-model"
    lane.run()
    assert lane.json("answers.json")["model"] == "routed-model"


def test_custom_model_checks_only_a_name_the_caller_asked_for():
    """The routed name is the platform's: it is used as it is, also when the
    endpoint lists its models under other names."""
    [ask] = [s for s in _manifest("demo-custom-model")["steps"] if s["name"] == "ask"]
    pick_model = _step_class("demo-custom-model", ask).run.__globals__["pick_model"]
    assert pick_model("", "routed-model", ["alias"]) == "routed-model"
    assert pick_model("mine", "", []) == "mine"
    with pytest.raises(RuntimeError, match="does not serve 'mine'"):
        pick_model("mine", "", ["alias"])
    with pytest.raises(RuntimeError, match="no model name"):
        pick_model("", "", [])


def test_custom_model_ask_step_fails_by_name_without_a_routed_endpoint(tmp_path, monkeypatch):
    monkeypatch.delenv(ENDPOINT_SOCKET_ENV, raising=False)
    with pytest.raises(NoRoutedEndpoint):
        Lane("demo-custom-model", tmp_path).run()


_IMAGES = {"images/a.png": b"\x89PNG-a", "images/b.JPG": b"jpg-b", "images/readme.txt": b"no"}


def test_vision_submits_one_task_per_image_under_the_prefix(tmp_path, endpoint):
    Lane("demo-vision-bentoml", tmp_path, _IMAGES).run(prompt="cell")
    submits = _posts(endpoint, "/infer/submit")
    assert [s["image_url"] for s in submits] == [
        f"s3://{BUCKET}/images/a.png",
        f"s3://{BUCKET}/images/b.JPG",
    ]
    assert submits[0] == {
        "model_type": "sam3",
        "inference_config": {"prompt": "cell", "threshold": 0.5},
        "image_url": f"s3://{BUCKET}/images/a.png",
        "output_bucket": OUT,
    }


def test_vision_records_each_result_and_summarises(tmp_path, endpoint):
    lane = Lane("demo-vision-bentoml", tmp_path, _IMAGES)
    results = lane.run(prompt="cell")
    assert results["segment"].extra == {"images": 2, "failed": 0, "prompt": "cell"}
    assert lane.json("segments.json")["images"][0] == {
        "image": "images/a.png",
        "num_objects": 2,
        "scores": [0.9, 0.7],
        "boxes": [[0, 0, 4, 4]],
    }
    assert lane.json("summary.json") == {"run_id": RUN_ID, "images": 2, "total_objects": 4}
    assert "| images/b.JPG | 2 |  |" in lane.outputs["summary.md"].decode()


def test_vision_task_timeout_comes_from_the_step_config():
    """The first task after the service starts also loads the model, so the
    manifest allows more than the client's default 300 s."""
    [segment] = [s for s in _manifest("demo-vision-bentoml")["steps"] if s["name"] == "segment"]
    step = _step_class("demo-vision-bentoml", segment)()
    step.setup(segment["config"])
    assert step.task_timeout == 600.0
    step.setup({"task_timeout_seconds": 5})
    assert step.task_timeout == 5.0


def test_vision_fails_when_every_task_reports_an_error(tmp_path, endpoint):
    endpoint.vision_result = {"error": "presigned_input_url is required"}
    with pytest.raises(RuntimeError, match="every vision task failed.*presigned_input_url"):
        Lane("demo-vision-bentoml", tmp_path, _IMAGES).run()


def test_vision_asks_for_an_image_when_the_prefix_is_empty(tmp_path, endpoint):
    with pytest.raises(RuntimeError, match="no image under images/"):
        Lane("demo-vision-bentoml", tmp_path).run()
    assert endpoint.seen == []
