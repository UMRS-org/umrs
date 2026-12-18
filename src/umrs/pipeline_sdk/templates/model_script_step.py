"""``ModelScriptStep`` — run the script of a registered model once.

The script and its model files lie in one folder of a bucket. The run's input
files are named by a run parameter. The server copies both into the sandbox
(``stage_inputs``); this step lays them out as plain folders and starts the
script. It reads everything from ``/work/in/manifest.json``, so it works the
same on every staged lane.

What the script gets:

- ``UMRS_MODEL_DIR``: the model folder, with the script in it.
- ``UMRS_INPUTS_DIR``: the input files of this run.
- ``UMRS_OUTPUTS_DIR``: an empty folder. The server keeps what is in it.
- ``UMRS_PARAMS_FILE``: a JSON file with the run parameter ``parameters``
  (``{}`` without one).

It starts in a folder that holds ``model``, ``inputs`` and ``outputs``, so
relative paths work too. A model file or an input file is a link to the
read-only copy; a ``.py`` file of the model is a real copy, so a script finds
its neighbours through ``__file__`` on every lane.

Config (workflow.json ``steps[].config``)::

    {
      "entry": {"id": "mdl-1", "name": "linear-demo"},   # optional, only reported
      "script": "run_model.py",                # path in the model folder
      "script_sha256": "<64 hex digits>",      # another script is refused
      "model_files": {"bucket": "alice.lab.data", "prefix": "models/linear-demo/<digest>/",
                      "files_sha256": "<64 hex digits>"},  # other files are refused
      "input_prefix": "inputs/",               # cut off the input keys, with all before it
      "output_globs": ["outputs/*_pred.npy"],  # each must match a file
      "timeout_seconds": 600,                  # optional; else the step's own limit
      "parameters": {"scale": 2}               # normally from the run parameters
    }

The digests are those of ``umrs.model_registry.models.FolderState``, which the
server records when the model is registered. Before the script starts, the
step hashes every staged model file. A missing, added or changed file fails
the run, on every lane, with or without ETags. Compiled Python (``.pyc``,
``__pycache__``) in the model folder fails it too, and the script runs with
``PYTHONDONTWRITEBYTECODE=1`` and an empty ``PYTHONPYCACHEPREFIX``: Python
neither reads nor writes bytecode next to the model files.

``inputs/a/x.csv`` and ``input-1/inputs/a/x.csv`` are both ``a/x.csv`` for the
script. An input key without the folder ``inputs/`` keeps only its file name.

Trust: this runs a user's script. ``umrs.server.step_trust`` sends it to a
staged lane like uploaded code, and the step refuses to run anywhere else.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable
from typing import Any

from umrs.pipeline_sdk.staged_s3 import (
    StagedS3Client,
    check_bucket_name,
    is_staged,
    normalize_key,
    rows_sha256,
)

# The server's rule (``umrs.server.model_bucket``), which this package cannot import.
_COMPILED = ".pyc"
_PYCACHE = "__pycache__"
from umrs.pipeline_sdk.step import Step, StepContext, StepResult

logger = logging.getLogger(__name__)

_OUTPUTS = "outputs/"
_TAIL_BYTES = 4000
_LISTED_FILES = 10
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
# Terminal colours and control characters; the run record cannot hold a NUL.
_NOISE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|[\x00-\x08\x0b-\x1f\x7f]")


# ── config ──────────────────────────────────────────────────────────────────


def _inner_path(raw: Any, what: str) -> str:
    """*raw* if it is a plain path that stays inside its folder."""
    try:
        plain = normalize_key(raw) == raw
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from exc
    if not plain:
        raise ValueError(
            f"{what}: {raw!r} must be a relative path without '.', '..' or '//'"
        )
    return raw


def _folder(raw: Any, what: str) -> str:
    if not isinstance(raw, str) or not raw.endswith("/"):
        raise ValueError(f"{what}: {raw!r} must be a folder that ends with '/'")
    return _inner_path(raw[:-1], what) + "/"


def _script(raw: Any) -> str:
    if not _inner_path(raw, "script").endswith(".py"):
        raise ValueError(f"script: {raw!r} must name a Python file (.py)")
    return raw


def _sha256(raw: Any, what: str) -> str:
    if not isinstance(raw, str) or not _SHA256_RE.fullmatch(raw):
        raise ValueError(f"{what}: {raw!r} is not 64 lower-case hex digits")
    return raw


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _is_compiled(name: str) -> bool:
    return name.endswith(_COMPILED) or _PYCACHE in name.split("/")


def _output_globs(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("output_globs: at least one pattern is needed")
    for pattern in raw:
        if not _inner_path(pattern, "output_globs").startswith(_OUTPUTS):
            raise ValueError(f"output_globs: {pattern!r} must start with {_OUTPUTS!r}")
    return list(raw)


def _timeout(raw: Any) -> int | None:
    if raw is None:
        return None
    if type(raw) is not int or raw < 1:
        raise ValueError(f"timeout_seconds: {raw!r} is not a whole number from 1")
    return raw


def _object(raw: Any, what: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{what}: {raw!r} is not an object")  # noqa: TRY004 — a config error like the others
    return raw


# ── folders ─────────────────────────────────────────────────────────────────


def _staged_client(ctx: StepContext) -> StagedS3Client:
    if is_staged() and isinstance(ctx.s3, StagedS3Client):
        return ctx.s3
    raise RuntimeError(
        "ModelScriptStep runs a user's script, so it runs only in the sandbox of "
        "a staged step lane; this step was started outside one"
    )


def _place(files: Iterable[tuple[str, str]], folder: str, *, copy_python: bool) -> int:
    """Put each ``(relative path, staged file)`` into *folder*; how many."""
    count = 0
    os.makedirs(folder)
    for relative, source in files:
        target = os.path.join(folder, _inner_path(relative, "staged file"))
        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if copy_python and relative.endswith(".py"):
                with open(source, "rb") as src, open(target, "xb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                os.symlink(source, target)
        except (FileExistsError, NotADirectoryError) as exc:
            raise RuntimeError(
                f"two staged files need the same place "
                f"{os.path.basename(folder)}/{relative}"
            ) from exc
        count += 1
    return count


def _is_output(folder: str, name: str) -> bool:
    path = os.path.join(folder, name)
    return os.path.isfile(path) and not os.path.islink(path)


def _written(folder: str) -> str:
    """What the script did write, for the error of a pattern without a match."""
    names = [
        os.path.relpath(os.path.join(root, name), folder)
        for root, _dirs, files in os.walk(folder)
        for name in files
    ]
    if not names:
        return "It wrote no file."
    more = ", ..." if len(names) > _LISTED_FILES else ""
    listed = ", ".join(_OUTPUTS + name for name in sorted(names)[:_LISTED_FILES])
    return f"It wrote {len(names)} file(s): {listed}{more}"


# ── the script process ──────────────────────────────────────────────────────


class _OutputTail(threading.Thread):
    """Copies the script's output to the job log and keeps its end."""

    def __init__(self, pipe: Any) -> None:
        super().__init__(name="umrs-model-script-output", daemon=True)
        self._pipe = pipe
        self._tail = b""

    def run(self) -> None:
        with contextlib.suppress(ValueError):  # the pipe was closed under us
            while chunk := os.read(self._pipe.fileno(), 65536):
                self._tail = (self._tail + chunk)[-_TAIL_BYTES:]
                self._forward(chunk)

    @staticmethod
    def _forward(chunk: bytes) -> None:
        with contextlib.suppress(OSError, ValueError):
            sys.stderr.write(chunk.decode("utf-8", "replace"))
            sys.stderr.flush()

    def text(self) -> str:
        text = self._tail.decode("utf-8", "replace").replace("\r", "\n")
        return _NOISE_RE.sub("", text).strip()


def _run_once(
    argv: list[str], cwd: str, env: dict[str, str], timeout: int | None
) -> tuple[int | None, str]:
    """``(exit code, end of the output)``; the code is None after a timeout.

    No process of the script's group outlives this call, so nothing writes
    to the outputs while the server copies them.
    """
    with subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as proc:
        tail = _OutputTail(proc.stdout)
        tail.start()
        code = None
        try:
            with contextlib.suppress(subprocess.TimeoutExpired):
                code = proc.wait(timeout=timeout)
        finally:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
        tail.join(timeout=10)
        return code, tail.text()


def _failure(code: int | None, timeout: int | None, tail: str) -> str:
    """Why the script failed, its last line first, then the end of its output."""
    if code is None:
        why = f"did not finish within {timeout} seconds and was stopped"
    elif code == -signal.SIGKILL:
        why = "was killed (signal 9), often because it used too much memory"
    elif code < 0:
        why = f"was stopped by signal {-code}"
    else:
        why = f"failed (exit {code})"
    if not tail:
        return f"{why}. It printed nothing."
    last = tail.splitlines()[-1].strip()[:300]
    return f"{why}: {last}\nEnd of its output:\n{tail}\n"


# ── the step ────────────────────────────────────────────────────────────────


class ModelScriptStep(Step):
    """Run one registered model script over the files of one run."""

    name = "model_script"

    def setup(self, config: dict[str, Any]) -> None:
        model = _object(config.get("model_files"), "model_files")
        self.entry = _object(config.get("entry"), "entry")
        self.script = _script(config.get("script"))
        self.script_sha256 = _sha256(config.get("script_sha256"), "script_sha256")
        self.model_bucket = check_bucket_name(model.get("bucket"))
        self.model_prefix = _folder(model.get("prefix"), "model_files.prefix")
        self.files_sha256 = _sha256(model.get("files_sha256"), "files_sha256")
        self.input_prefix = _folder(config.get("input_prefix"), "input_prefix")
        self.output_globs = _output_globs(config.get("output_globs"))
        self.timeout = _timeout(config.get("timeout_seconds"))
        self.parameters = _object(config.get("parameters"), "parameters")

    def run(self, ctx: StepContext) -> StepResult:
        client = _staged_client(ctx)
        outputs = client.output_dir()
        with tempfile.TemporaryDirectory(
            prefix="umrs-model-", ignore_cleanup_errors=True
        ) as work:
            self._lay_out(client, work, outputs)
            self._run_script(work, outputs)
        names = self._matched(outputs)
        return StepResult(
            output_keys=names,
            metadata=[
                {
                    "file": name,
                    "size_bytes": os.path.getsize(os.path.join(outputs, name)),
                }
                for name in names
            ],
            extra={
                "step": self.name,
                "entry": self.entry,
                "script": self.script,
                "script_sha256": self.script_sha256,
            },
        )

    def _lay_out(self, client: StagedS3Client, work: str, outputs: str) -> None:
        model: list[tuple[str, str]] = []
        inputs: list[tuple[str, str]] = []
        for bucket, key, path in client.staged_files():
            if key.endswith("/"):
                continue  # a folder marker is no file
            if bucket == self.model_bucket and key.startswith(self.model_prefix):
                model.append((key[len(self.model_prefix) :], path))
            else:
                inputs.append((self._input_name(key), path))
        _place(model, os.path.join(work, "model"), copy_python=True)
        count = _place(inputs, os.path.join(work, "inputs"), copy_python=False)
        os.symlink(outputs, os.path.join(work, "outputs"))
        with open(os.path.join(work, "params.json"), "w", encoding="utf-8") as handle:
            json.dump(self.parameters, handle)
        self._check_script(os.path.join(work, "model", self.script))
        self._check_folder(os.path.join(work, "model"), [name for name, _ in model])
        logger.info("model script %s: %d input file(s)", self.script, count)

    def _input_name(self, key: str) -> str:
        _start, folder, name = f"/{key}".partition(f"/{self.input_prefix}")
        return name if folder else key.rsplit("/", 1)[-1]

    def _check_script(self, path: str) -> None:
        """The bytes that run are the ones the workflow names."""
        folder = f"s3://{self.model_bucket}/{self.model_prefix}"
        try:
            found = _file_sha256(path)
        except OSError as exc:
            raise RuntimeError(
                f"the model folder {folder} has no script {self.script!r}"
            ) from exc
        if found != self.script_sha256:
            raise RuntimeError(
                f"script {self.script!r} in {folder} is not the registered one: its "
                f"SHA-256 is {found}, the workflow names {self.script_sha256}"
            )

    def _check_folder(self, folder: str, names: list[str]) -> None:
        """A helper file or a weight file changes the result like the script."""
        place = f"s3://{self.model_bucket}/{self.model_prefix}"
        compiled = sorted(name for name in names if _is_compiled(name))
        if compiled:
            raise RuntimeError(
                f"the model folder {place} holds compiled Python ({compiled[0]}), "
                "which the script could load in place of a checked file"
            )
        rows = [
            (name, os.path.getsize(path), _file_sha256(path))
            for name in names
            for path in [os.path.join(folder, name)]
        ]
        if rows_sha256(rows) != self.files_sha256:
            raise RuntimeError(
                f"the model folder {place} changed after the model was registered. "
                "Register the model again to run the files that are there now"
            )

    def _run_script(self, work: str, outputs: str) -> None:
        env = {
            **os.environ,
            "UMRS_MODEL_DIR": os.path.join(work, "model"),
            "UMRS_INPUTS_DIR": os.path.join(work, "inputs"),
            "UMRS_OUTPUTS_DIR": outputs,
            "UMRS_PARAMS_FILE": os.path.join(work, "params.json"),
            "PYTHONUNBUFFERED": "1",
            # Bytecode only from an empty folder of its own, and none written.
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": os.path.join(work, "bytecode"),
        }
        script = os.path.join(work, "model", self.script)
        code, tail = _run_once([sys.executable, script], work, env, self.timeout)
        if code != 0:
            why = _failure(code, self.timeout, tail)
            raise RuntimeError(f"model script {self.script} {why}")

    def _matched(self, outputs: str) -> list[str]:
        """The output files the patterns name; a pattern without one fails."""
        found: set[str] = set()
        for pattern in self.output_globs:
            names = glob.glob(
                pattern[len(_OUTPUTS) :], root_dir=outputs, recursive=True
            )
            files = [name for name in names if _is_output(outputs, name)]
            if not files:
                raise RuntimeError(
                    f"model script {self.script} finished, but no output file "
                    f"matches {pattern!r}. {_written(outputs)}"
                )
            found.update(files)
        return sorted(found)
