"""``ModelScriptStep`` runs the script of a registered model (plan step B2).

The three lane tests run the real step worker in its own process over the
staged folders, as a container would see them: through the fake cluster and
the real login-node helper, through the fake ``podman`` and the whole
workflow runner, and over a folder laid out by the HPC gate's own code.
"""

from __future__ import annotations

import hashlib
import importlib.util
import marshal
import sys
import time
from pathlib import Path

import pytest
import test_podman_staged_lane as podman_lane
from botocore.exceptions import ClientError
from step_lane_harness import FakeS3, make_cluster
from test_step_worker_json_payload import SUBPROCESS_WORKER, _run_worker_process
from umrs.pipeline_sdk.staged_s3 import StagedS3Client, rows_sha256
from umrs.pipeline_sdk.step import StepContext, StepResult
from umrs.pipeline_sdk.templates.model_script_step import ModelScriptStep
from umrs.server import workflow_runner as wr
from umrs.server.step_executor import (
    EXECUTOR_GPU_METADATA_KEY,
    InProcessExecutor,
    StepExecutionError,
)
from umrs.server.step_reply import result_from_json
from umrs.server.step_staging import (
    STAGE_PROJECT_ID_METADATA_KEY,
    STAGE_REQUEST_METADATA_KEY,
    register_bucket_registry,
    stage_request,
)
from umrs.server.workflow_execution_registry import ExecutionRecord

from umrs_protocol import hpc_gate
from umrs_protocol.workflow_package import workflow_package_problems

IN, OUT, RUN = "alice.proj.data", "alice.proj.data-output", "wf-0123456789ab"
ENTRYPOINT = "umrs.pipeline_sdk.templates.model_script_step:ModelScriptStep"
PREFIX = "models/linear-demo/0123456789ab/"

#: A plain model script: a helper module, a weight beside ``__file__``, the
#: run's parameters, and relative paths for input and output.
SCRIPT = """
import json, os, pathlib
import scaling

here = pathlib.Path(__file__).resolve().parent
weight = int((here / "weights" / "w.txt").read_text())
assert (pathlib.Path(os.environ["UMRS_MODEL_DIR"]) / "weights" / "w.txt").exists()
assert os.path.samefile("inputs", os.environ["UMRS_INPUTS_DIR"])
assert os.path.samefile("outputs", os.environ["UMRS_OUTPUTS_DIR"])
assert os.listdir("outputs") == []
params = json.load(open(os.environ["UMRS_PARAMS_FILE"]))
for path in sorted(pathlib.Path("inputs").rglob("*.txt")):
    name = path.relative_to("inputs").with_suffix(".pred")
    target = pathlib.Path("outputs") / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(scaling.scale(int(path.read_text()), weight) + params.get("shift", 0)))
"""
MODEL = {
    "run_model.py": SCRIPT.encode(),
    "scaling.py": b"def scale(x, w): return x * w\n",
    "weights/w.txt": b"3",
}
#: One key no lane keeps under its own name (the helper lanes hash it).
INPUTS = {"inputs/a.txt": b"1", "inputs/deep/b.txt": b"2", "inputs/odd name.txt": b"5"}
EXPECTED = {"a.pred": b"13", "deep/b.pred": b"16", "odd name.pred": b"25"}
PARAMS = {"bucket": IN, "inputs": list(INPUTS), "parameters": {"shift": 10}}


def sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def etag(body: bytes) -> str:
    """What a store answers for an object sent in one part."""
    return f'"{hashlib.md5(body, usedforsecurity=False).hexdigest()}"'


def model_files(files: dict[str, bytes]) -> dict:
    """The ``model_files`` block for a folder that holds *files*."""
    rows = ((name, len(body), sha256(body)) for name, body in files.items())
    return {"bucket": IN, "prefix": PREFIX, "files_sha256": rows_sha256(rows)}


class Store(FakeS3):
    """A listing with ETags, which the fake of the lanes leaves out, and a GET
    that reads only the version it names, as a real store does."""

    def list_objects_v2(self, *, Bucket, **kwargs):
        page = super().list_objects_v2(Bucket=Bucket, **kwargs)
        for row in page["Contents"]:
            row["ETag"] = etag(self.objects[(Bucket, row["Key"])])
        return page

    def head_object(self, *, Bucket, Key, **_):
        return super().head_object(Bucket=Bucket, Key=Key) | {
            "ETag": etag(self.objects[(Bucket, Key)])
        }

    def get_object(self, *, Bucket, Key, IfMatch=None, **_):
        if IfMatch not in (None, etag(self.objects[(Bucket, Key)])):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "GetObject")
        return super().get_object(Bucket=Bucket, Key=Key)


def _config(**changes) -> dict:
    config = {
        "entry": {"id": "mdl-1", "name": "linear-demo"},
        "script": "run_model.py",
        "script_sha256": sha256(MODEL["run_model.py"]),
        "model_files": model_files(MODEL),
        "input_prefix": "inputs/",
        "output_globs": ["outputs/*.pred", "outputs/deep/*.pred"],
    }
    return {**config, **changes}


def _step(**changes) -> dict:
    return {
        "name": "model",
        "depends_on": [],
        "timeout_seconds": 60,
        "entrypoint": ENTRYPOINT,
        "stage_inputs": {"params": ["inputs"], "prefixes": [f"s3://{IN}/{PREFIX}"]},
        "config": _config(**changes),
    }


def _store() -> Store:
    """The model folder, this run's files, and a file of an earlier run."""
    files = {**{PREFIX + k: v for k, v in MODEL.items()}, **INPUTS, "inputs/old.txt": b"7"}
    return Store({(IN, key): body for key, body in files.items()})


def _outputs(store: FakeS3) -> dict[str, bytes]:
    prefix = f"runs/{RUN}/model/"
    return {k.removeprefix(prefix): v for (b, k), v in store.objects.items() if b == OUT}


@pytest.fixture(autouse=True)
def _no_bucket_registry():
    register_bucket_registry(None)
    yield
    register_bucket_registry(None)


# ── the three staged lanes ──────────────────────────────────────────────────


def _run_on_helper(tmp_path, monkeypatch, store: FakeS3, **metadata) -> StepResult:
    step = _step()
    ctx = StepContext(
        s3=store,
        input_bucket=IN,
        input_keys=[],
        output_bucket=OUT,
        metadata={
            STAGE_PROJECT_ID_METADATA_KEY: "proj",
            STAGE_REQUEST_METADATA_KEY: stage_request(step, PARAMS, "alice"),
            **metadata,
        },
        run_id=RUN,
    )
    config = wr._assemble_step_config(step, PARAMS)
    executor = make_cluster(tmp_path, monkeypatch).executor()
    return executor.execute(entrypoint=ENTRYPOINT, config=config, ctx=ctx)


def test_the_helper_lane_runs_the_script(tmp_path, monkeypatch):
    store = _store()
    result = _run_on_helper(tmp_path, monkeypatch, store)
    assert _outputs(store) == EXPECTED
    assert result.output_keys == [f"runs/{RUN}/model/{name}" for name in sorted(EXPECTED)]
    assert result.extra["script_sha256"] == _config()["script_sha256"]


def run_on_podman(
    tmp_path, monkeypatch, workflow: dict, store: FakeS3, params: dict = PARAMS
) -> ExecutionRecord:
    """The whole runner on a site with the local podman lane."""
    monkeypatch.setattr("umrs.server.step_trust._load_site_env", lambda: None)
    monkeypatch.setattr("umrs.server.step_trust.hpc_lane_available", lambda: False)
    monkeypatch.setattr("umrs.server.step_trust.gated_lane_available", lambda: False)
    monkeypatch.setenv("UMRS_STEP_UPLOADED_CODE_LANE", "podman")
    monkeypatch.setattr(wr, "_resolve_s3_client", lambda *_a, **_k: (store, params["bucket"]))
    for name in ("fakepodman", "steps"):
        (tmp_path / name).mkdir()
    binary = tmp_path / "fakepodman" / "podman"
    script = podman_lane.FAKE_PODMAN.replace("__PYTHON__", sys.executable)
    binary.write_text(script.replace("__SRC__", str(podman_lane.SRC)))
    binary.chmod(0o755)
    lanes = {"podman-staged": podman_lane._executor(podman_lane.Podman(binary), tmp_path / "steps")}
    monkeypatch.setattr(wr, "build_step_executor", lambda *, name=None: lanes[name])
    record = ExecutionRecord(
        execution_id=RUN, workflow_name="model.linear-demo", user_id="alice", params=params
    )
    (tmp_path / "bundle").mkdir()
    wr.run_workflow_record(record, source_path=str(tmp_path / "bundle"), workflow_json=workflow)
    return record


def _run_workflow(
    tmp_path, monkeypatch, step: dict, changed: dict[str, bytes] | None = None
) -> tuple[ExecutionRecord, FakeS3]:
    """*changed*: model files that are other than when the workflow was made."""
    store = _store()
    store.objects |= {(IN, PREFIX + name): body for name, body in (changed or {}).items()}
    workflow = {"name": "model.linear-demo", "version": "1.0.0", "steps": [step]}
    workflow |= {"description": "d", "source": {"type": "uploaded", "path": "."}}
    assert workflow_package_problems(workflow) == []
    return run_on_podman(tmp_path, monkeypatch, workflow, store), store


def test_a_whole_workflow_runs_the_script_on_the_podman_lane(tmp_path, monkeypatch):
    """The workflow asks for no lane, and still nothing runs in this process."""
    record, store = _run_workflow(tmp_path, monkeypatch, _step())
    assert record.status == "succeeded", record.error
    assert _outputs(store) == EXPECTED


GPU_STEP = {**_step(), "routing_hints": {"gpu": True, "gpu_count": 1}}


@pytest.mark.parametrize("site", [None, "0"])
def test_a_model_that_needs_a_gpu_does_not_run_without_one(tmp_path, monkeypatch, site):
    """It ran on the CPU and was reported as succeeded."""
    monkeypatch.delenv("UMRS_STEP_GPU", raising=False)
    if site:
        monkeypatch.setenv("UMRS_STEP_GPU", site)
    record, store = _run_workflow(tmp_path, monkeypatch, GPU_STEP)
    assert record.status == "failed"
    assert "this lane gives steps no GPU" in (record.error or "")
    with pytest.raises(StepExecutionError, match="this lane gives steps no GPU"):
        _run_on_helper(tmp_path, monkeypatch, store, **{EXECUTOR_GPU_METADATA_KEY: True})
    assert _outputs(store) == {}


def test_a_site_with_gpus_runs_it(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_STEP_GPU", "1")
    record, store = _run_workflow(tmp_path, monkeypatch, GPU_STEP)
    assert record.status == "succeeded", record.error
    assert _outputs(store) == EXPECTED


def test_the_podman_lane_refuses_a_count_it_cannot_promise(tmp_path, monkeypatch):
    """It gives a step the GPUs of its computer; it ran 8 GPUs' worth on one."""
    monkeypatch.setenv("UMRS_STEP_GPU", "1")
    step = {**_step(), "routing_hints": {"gpu": True, "gpu_count": 2}}
    record, store = _run_workflow(tmp_path, monkeypatch, step)
    assert record.status == "failed"
    assert "needs 2 GPUs (resources.gpu_count); the local podman lane" in (record.error or "")
    assert _outputs(store) == {}


def test_another_script_than_the_registered_one_fails_the_run(tmp_path, monkeypatch):
    record, store = _run_workflow(tmp_path, monkeypatch, _step(script_sha256="0" * 64))
    assert record.status == "failed"
    assert "is not the registered one" in (record.error or "")
    assert _outputs(store) == {}


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("scaling.py", b"def scale(x, w): return 0\n"),
        ("weights/w.txt", b"4"),
        ("json.py", b"raise SystemExit"),  # it would hide the standard module
    ],
)
def test_a_folder_that_changed_after_the_workflow_was_made_fails_the_run(
    tmp_path, monkeypatch, name, body
):
    record, store = _run_workflow(tmp_path, monkeypatch, _step(), {name: body})
    assert record.status == "failed"
    assert "changed after the model was registered" in (record.error or "")
    assert _outputs(store) == {}


def test_a_file_replaced_after_the_listing_fails_the_run(tmp_path, monkeypatch):
    """The copy reads the version the listing named, not a newer one."""
    key = (IN, PREFIX + "weights/w.txt")
    listed_tag = etag(MODEL["weights/w.txt"])
    page = Store.list_objects_v2

    def listing(self, *, Bucket, **kwargs):
        result = page(self, Bucket=Bucket, **kwargs)
        for row in result["Contents"]:
            if (Bucket, row["Key"]) == key:
                row["ETag"] = listed_tag  # the listing saw the old file
        return result

    monkeypatch.setattr(Store, "list_objects_v2", listing)
    record, store = _run_workflow(tmp_path, monkeypatch, _step(), {"weights/w.txt": b"9"})
    assert record.status == "failed"
    assert "weights/w.txt changed since it was planned" in (record.error or "")
    assert _outputs(store) == {}


def test_the_gated_lane_runs_the_script(tmp_path, monkeypatch):
    """Every staged file is ``blobs/<sha256>`` here; the gate wrote both JSONs."""
    files = {**{PREFIX + k: v for k, v in MODEL.items()}, **INPUTS}
    objects = []
    for sub in ("in/blobs", "out", "reply", "src"):
        (tmp_path / sub).mkdir(parents=True)
    for key, body in files.items():
        sha = hashlib.sha256(body).hexdigest()
        (tmp_path / "in" / "blobs" / sha).write_bytes(body)
        objects.append({"bucket": IN, "key": key, "sha256": sha, "size": len(body)})
    inputs = {"objects": objects, "chained": [], "prefixes": [f"{IN}/{PREFIX}"]}
    config = hpc_gate.expected_step_config(_step(), "model", PARAMS)
    intent = {
        "run_id": RUN,
        "input_bucket": IN,
        "output_bucket": OUT,
        "src_manifest": {"entrypoints": {"model": ENTRYPOINT}},
        "steps": [{"name": "model", "after": [], "config": config, "inputs": inputs}],
    }
    (tmp_path / "input.json").write_bytes(hpc_gate.input_json(intent, "model", {}))
    (tmp_path / "in" / "manifest.json").write_bytes(hpc_gate.manifest_json(intent, "model", {}, {}))
    monkeypatch.setenv("UMRS_STEP_INPUT_JSON", str(tmp_path / "input.json"))
    monkeypatch.setenv("UMRS_STEP_ENTRYPOINT", ENTRYPOINT)
    monkeypatch.setenv("UMRS_STEP_OUTPUT_JSON", str(tmp_path / "reply" / "output.json"))
    monkeypatch.setenv("UMRS_STEP_STAGED", "1")
    assert "entry(" in SUBPROCESS_WORKER  # the worker's own entry, not a stub
    proc = _run_worker_process(tmp_path)
    assert proc.returncode == 0, proc.stderr.decode()
    result = result_from_json((tmp_path / "reply" / "output.json").read_bytes())
    assert result.output_keys == sorted(EXPECTED)
    written = {name: (tmp_path / "out" / OUT / name).read_bytes() for name in EXPECTED}
    assert written == EXPECTED


# ── one step in this process ────────────────────────────────────────────────


class Staged:
    """A small ``/work``: run one script text over it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.objects: dict[str, dict] = {}
        self.model: dict[str, bytes] = {}
        for sub in ("in", "out", "tmp"):
            (root / sub).mkdir()

    def add(self, key: str, body: bytes, bucket: str = IN) -> None:
        path = f"f{len(self.objects)}"
        (self.root / "in" / path).write_bytes(body)
        self.objects[f"{bucket}/{key}"] = {"path": path, "size": len(body)}
        if bucket == IN and key.startswith(PREFIX):
            self.model[key.removeprefix(PREFIX)] = body

    def run(self, text: str, **changes) -> StepResult:
        self.add(PREFIX + "run_model.py", text.encode())
        config = {
            "output_globs": ["outputs/*"],
            "script_sha256": sha256(text.encode()),
            "model_files": model_files(self.model),
            **changes,
        }
        manifest = {"objects": self.objects, "output_bucket": OUT}
        client = StagedS3Client(str(self.root / "in"), str(self.root / "out"), manifest)
        step = ModelScriptStep()
        step.setup(_config(**config))
        return step.run(StepContext(s3=client, input_bucket=IN, input_keys=[], output_bucket=OUT))


@pytest.fixture
def staged(tmp_path, monkeypatch) -> Staged:
    monkeypatch.setenv("UMRS_STEP_STAGED", "1")
    stage = Staged(tmp_path)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"))
    return stage


LIST_INPUTS = """
import os, pathlib
names = [str(p.relative_to("inputs")) for p in pathlib.Path("inputs").rglob("*") if p.is_file()]
pathlib.Path("outputs/seen").write_text(",".join(sorted(names)))
"""


def test_what_is_before_the_input_folder_is_cut_off(staged):
    staged.add("raw/2024/x.npy", b"")
    staged.add("inputs/y.npy", b"")
    staged.add("input-0123/inputs/deep/inputs/z.npy", b"")
    staged.add("input-0123/my-inputs/w.npy", b"")
    staged.add("inputs/", b"")  # a folder marker
    staged.add(PREFIX + "run_model.py.bak", b"", bucket="alice.proj.other")
    staged.run(LIST_INPUTS)
    seen = (staged.root / "out" / OUT / "seen").read_text()
    assert seen == "deep/inputs/z.npy,run_model.py.bak,w.npy,x.npy,y.npy"
    assert list((staged.root / "tmp").iterdir()) == []  # nothing is left behind


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["a/x.npy", "b/x.npy"], "two staged files need the same place inputs/x.npy"),
        (["inputs/x", "inputs/x/y"], "two staged files need the same place inputs/x/y"),
        (["inputs/x/y", "inputs/x"], "two staged files need the same place inputs/x"),
        (["inputs/../../x"], "has a '..' segment"),
        (["inputs//etc/passwd"], "must be a relative path"),
        ([PREFIX + "../../x.py"], "has a '..' segment"),
        ([PREFIX + "/etc/passwd"], "must be a relative path"),
    ],
)
def test_a_key_that_fits_no_folder_is_refused(staged, keys, message):
    for key in keys:
        staged.add(key, b"")
    with pytest.raises((RuntimeError, ValueError), match=message):
        staged.run(LIST_INPUTS)
    assert list((staged.root / "out" / OUT).iterdir()) == []


@pytest.mark.parametrize("path", ["../secret", "/etc/hosts", "link", "missing"])
def test_a_manifest_path_cannot_leave_the_staged_folder(staged, path):
    (staged.root / "secret").write_text("s")
    (staged.root / "in" / "link").symlink_to(staged.root / "secret")
    staged.objects[f"{IN}/inputs/x"] = {"path": path, "size": 1}
    with pytest.raises(RuntimeError, match="malformed|has no file under"):
        staged.run(LIST_INPUTS)


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("raise ValueError('bad shape')", r"failed \(exit 1\): ValueError: bad shape\nEnd"),
        ("import sys; sys.exit(3)", r"failed \(exit 3\). It printed nothing"),
        ("import os; os.kill(os.getpid(), 9)", r"was killed \(signal 9\).*memory"),
        ("import os; os.kill(os.getpid(), 15)", "was stopped by signal 15"),
        ("print('done')", "no output file matches 'outputs/[*]'. It wrote no file"),
        (
            "import os; os.makedirs('outputs/d'); open('outputs/d/x', 'w')",
            r"no output file matches 'outputs/\*'. It wrote 1 file\(s\): outputs/d/x",
        ),
        (
            "import os; os.symlink('/etc/hosts', 'outputs/x')",
            "no output file matches",
        ),
    ],
)
def test_a_script_that_fails_says_why(staged, script, message):
    with pytest.raises(RuntimeError, match=message):
        staged.run(script)


def test_the_error_is_bounded_and_clean(staged):
    script = "import sys\nprint('x' * 10**6)\nsys.exit('\\x1b[31mno\\x00 weights\\x1b[0m')"
    with pytest.raises(RuntimeError) as caught:
        staged.run(script)
    text = str(caught.value)
    assert text.startswith("model script run_model.py failed (exit 1): no weights\n")
    assert len(text) < 4500
    assert "\x00" not in text and "\x1b" not in text


def test_a_script_over_its_time_is_stopped_with_its_children(staged):
    script = (
        "import subprocess, sys, time\n"
        "late = \"import time; time.sleep(3); open('outputs/late', 'w')\"\n"
        "subprocess.Popen([sys.executable, '-c', late])\n"
        "print('step 1 of 9', flush=True)\n"
        "time.sleep(60)\n"
    )
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="within 1 seconds and was stopped: step 1 of 9"):
        staged.run(script, timeout_seconds=1)
    time.sleep(max(0.0, 4.5 - (time.monotonic() - start)))
    assert list((staged.root / "out" / OUT).iterdir()) == []


def test_a_process_left_behind_does_not_hold_the_step(staged):
    script = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "open('outputs/x', 'w').write('1')\n"
    )
    start = time.monotonic()
    assert staged.run(script).output_keys == ["x"]
    assert time.monotonic() - start < 30


@pytest.mark.parametrize(
    ("name", "registered", "staged_body"),
    [
        ("helper.py", b"x = 1", b"x = 2"),
        ("w.bin", b"original", b"CHANGED!"),  # a file that is no Python as well
        ("w.bin", b"original", None),  # a file that is gone
        ("extra.txt", None, b"new"),  # a file that was not there
    ],
)
def test_without_etags_every_file_is_still_checked(staged, name, registered, staged_body):
    """The lane of signed runs gives none, and the step reads the bytes."""
    if staged_body is not None:
        staged.add(PREFIX + name, staged_body)
    made_for = {"run_model.py": LIST_INPUTS.encode()}
    made_for |= {name: registered} if registered is not None else {}
    with pytest.raises(RuntimeError, match="changed after the model was registered"):
        staged.run(LIST_INPUTS, model_files=model_files(made_for))
    assert list((staged.root / "out" / OUT).iterdir()) == []


def _unchecked_pyc(source: bytes) -> bytes:
    """Bytecode that Python loads without looking at the source next to it."""
    code = compile(source, "helper.py", "exec")
    flags = (0b01).to_bytes(4, "little")  # hash based, source not checked
    return importlib.util.MAGIC_NUMBER + flags + b"\0" * 8 + marshal.dumps(code)


IMPORT_HELPER = """
import os, pathlib, helper
pathlib.Path("outputs/seen").write_text(f"{helper.x} {os.environ['PYTHONDONTWRITEBYTECODE']}")
"""


@pytest.mark.parametrize("place", ["__pycache__/helper.{tag}.pyc", "helper.pyc"])
def test_compiled_python_in_the_model_folder_is_refused(staged, place):
    """Also when the digest of the workflow names it: Python could load it in
    place of the checked source."""
    pyc = _unchecked_pyc(b"x = 'planted'")
    name = place.format(tag=sys.implementation.cache_tag)
    staged.add(PREFIX + "helper.py", b"x = 1")
    staged.add(PREFIX + name, pyc)
    made_for = {"run_model.py": IMPORT_HELPER.encode(), "helper.py": b"x = 1", name: pyc}
    with pytest.raises(RuntimeError, match=r"holds compiled Python \(.*\.pyc\)"):
        staged.run(IMPORT_HELPER, model_files=model_files(made_for))
    assert list((staged.root / "out" / OUT).iterdir()) == []


def test_the_script_reads_and_writes_no_bytecode_beside_the_model(staged):
    staged.add(PREFIX + "helper.py", b"x = 1")
    made_for = {"run_model.py": IMPORT_HELPER.encode(), "helper.py": b"x = 1"}
    staged.run(IMPORT_HELPER, model_files=model_files(made_for))
    assert (staged.root / "out" / OUT / "seen").read_text() == "1 1"
    assert not list(staged.root.rglob("*.pyc"))


def test_a_folder_without_the_script_is_named(staged):
    with pytest.raises(RuntimeError, match=f"the model folder s3://{IN}/{PREFIX} has no script"):
        staged.run(LIST_INPUTS, script="other.py")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"script": "../run.py"}, "script: .*'..' segment"),
        ({"script": "/run.py"}, "script: .*relative path"),
        ({"script": "run.sh"}, "script: .*Python file"),
        ({"script": None}, "script: not an object key"),
        ({"script_sha256": "ABC"}, "script_sha256"),
        ({"script_sha256": None}, "script_sha256"),
        ({"model_files": None}, "bucket name"),
        ({"model_files": []}, "model_files: .*not an object"),
        ({"model_files": {"bucket": "../x", "prefix": "m/"}}, "bucket name"),
        ({"model_files": {"bucket": IN, "prefix": ""}}, "model_files.prefix"),
        ({"model_files": {"bucket": IN, "prefix": "/"}}, "model_files.prefix"),
        ({"model_files": {"bucket": IN, "prefix": "models/x"}}, "ends with '/'"),
        ({"model_files": {"bucket": IN, "prefix": PREFIX}}, "files_sha256"),
        ({"model_files": model_files(MODEL) | {"files_sha256": "x"}}, "files_sha256"),
        ({"input_prefix": "a/../b/"}, "input_prefix: .*'..' segment"),
        ({"output_globs": []}, "output_globs"),
        ({"output_globs": ["*.npy"]}, "output_globs: .*must start with 'outputs/'"),
        ({"output_globs": ["outputs/../../in/*"]}, "output_globs: .*'..' segment"),
        ({"output_globs": ["/etc/*"]}, "output_globs: .*relative path"),
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"timeout_seconds": True}, "timeout_seconds"),
        ({"parameters": [1]}, "parameters: .*not an object"),
    ],
)
def test_a_bad_config_is_refused_by_name(changes, message):
    with pytest.raises(ValueError, match=message):
        ModelScriptStep().setup(_config(**changes))


# ── never outside a staged lane ─────────────────────────────────────────────


class Subclass(ModelScriptStep):
    """Another name for the template; no name rule can see it."""


@pytest.mark.parametrize("flag", ["", "1"])
@pytest.mark.parametrize("entrypoint", [ENTRYPOINT, f"{__name__}:Subclass"])
def test_the_template_refuses_to_run_in_the_server(monkeypatch, entrypoint, flag):
    """Also with the staged flag set: the server's store is no staged client."""
    monkeypatch.setenv("UMRS_STEP_STAGED", flag)
    monkeypatch.setattr("subprocess.Popen", None)
    ctx = StepContext(s3=_store(), input_bucket=IN, input_keys=[], output_bucket=OUT)
    with pytest.raises(StepExecutionError, match="only in the sandbox of a staged step lane"):
        InProcessExecutor().execute(entrypoint=entrypoint, config=_config(), ctx=ctx)
