"""Run registered UMRS workflows from Python, over HTTPS.

Experimental: names, arguments and return values may still change.

    import umrs.client

    session = umrs.client.connect()
    result = session.run("count-words", data="./texts", download="./out")
    print(result.run_id, result.files)

``umrs workflow run NAME --data PATH --download DIR`` calls :meth:`Session.run`,
and ``umrs model run`` calls :meth:`Session.run_model`.
Every failure is a :class:`~umrs.client.errors.UMRSError`.
"""

from __future__ import annotations

import os
import re
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from umrs_protocol.workflows import WORKFLOW_TERMINAL_STATUSES

from umrs.client import (
    files_http,
    job_http,
    manifest_download,
    model_folder,
    model_http,
    run_inputs,
    workflow_http,
)
from umrs.client.errors import PASSING_FAILURES, UMRSError, checked, send
from umrs.client.run_inputs import DataArgument, PathLike
from umrs.client.settings import api_prefix_from_environment, resolve_gateway
from umrs.client.transport import GatewayTransport, TransportConfig
from umrs.shared.auth import decode_jwt_claims_unsafe

_REQUEST_TIMEOUT = 120.0
_FIRST_POLL = 1.0
_SLOWEST_POLL = 10.0
_SHORTEST_TIMEOUT = 1.0
# A run may last for hours: about two minutes without an answer do not end
# the wait.
_POLL_ATTEMPTS = 9

# The buckets of the model folders and of the runs of every model. A bucket
# name holds the user and the project too, so its length decides whether it
# can be made. Both have the same length: a model that can be registered with
# the default bucket can also be run with it.
_MODELS = "models"
_MODEL_RUNS = "m-runs"
_LEFT_OUT = "Hidden files and caches are not sent: "

Progress = Callable[[str], None]


@dataclass(frozen=True)
class RunResult:
    """One finished run: its id, its result values and the files copied here."""

    run_id: str
    status: str
    bucket: str | None = None
    results: dict[str, Any] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)
    #: What was started. A script model has ``<workflow>@<version>`` here.
    workflow: str = ""


def connect(
    profile: str | None = None,
    gateway_url: str | None = None,
    token: str | None = None,
) -> Session:
    """Open a session with the UMRS gateway. No request is sent yet.

    What is not given comes from the environment (``UMRS_GATEWAY_URL``,
    ``UMRS_JWT_TOKEN``), then from the current ``umrs`` profile, which
    ``umrs login`` writes. A named *profile* gives its own address, whatever
    the environment says. The address must be https, or this machine.
    """
    try:
        access = resolve_gateway(
            gateway_url=gateway_url,
            token=token,
            profile_name=profile,
            **({"url_env": ()} if profile else {}),
        )
        if access.token_is_for_another_address:
            raise UMRSError(
                f"The saved token is not for {access.url}. Give the token of that address",
                code="token_missing",
            )
        config = TransportConfig(
            access.url,
            (access.token or "").strip() or None,
            timeout=_REQUEST_TIMEOUT,
            api_prefix=api_prefix_from_environment(),
        )
    except (ValueError, OSError) as exc:
        raise UMRSError(str(exc), code="not_configured") from exc
    if not config.api_key:
        raise UMRSError(
            "No UMRS token. Run `umrs login <token>`, or set UMRS_JWT_TOKEN",
            code="token_missing",
        )
    return Session(GatewayTransport(config))


class Session:
    """The calls of one user to one UMRS gateway. Made by :func:`connect`."""

    def __init__(self, transport: GatewayTransport):
        self._transport = transport

    # -- files ---------------------------------------------------------------

    def create_bucket(self, alias: str, project: str | None = None) -> str:
        """Create your bucket *alias*, or find it again; returns its full name.

        *project* is the middle part of the name. Without it, the project of
        your token is used.
        """
        place = project or self._token_project()
        if not place:
            raise UMRSError(
                "Your token names no project. Pass project=..., or use a bucket you have",
                code="project_missing",
            )
        return str(files_http.create_bucket(self._transport, place, alias)["bucket"])

    def _default_bucket(self, alias: str, project: str | None) -> str:
        """The bucket for a call that names none."""
        try:
            return self.create_bucket(alias, project)
        except UMRSError as exc:
            if exc.code == "files.bucket_name_invalid":
                exc.add_hint("Name a bucket you have with --bucket (in Python: bucket)")
            raise

    def upload(
        self, bucket: str, paths: PathLike | Iterable[PathLike], prefix: str = ""
    ) -> list[str]:
        """Send files, or the files of folders, below *prefix*; returns their keys.

        A file the server already holds with the same SHA-256 is not sent again.
        """
        folder = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
        files = _one_key_each(run_inputs.as_paths(paths), folder)
        return self._send(bucket, files, _silent)

    def _send(
        self,
        bucket: str,
        files: dict[str, Path],
        tell: Progress,
        digests: dict[str, str] | None = None,
    ) -> list[str]:
        """*digests*: the SHA-256 of files that were read already, by key."""
        listed = files_http.list_objects(
            self._transport, bucket, os.path.commonprefix(list(files)), provenance=True
        )
        stored = {str(item.get("key")): item for item in listed}
        known = digests or {}
        keys = []
        for key, path in files.items():
            if files_http.is_stored(path, stored.get(key), known.get(key)):
                tell(f"already there: {key}")
                keys.append(key)
                continue
            sent = files_http.upload_file(
                self._transport, bucket, path, key, known.get(key)
            )
            keys.append(sent)
            tell(f"uploaded: {key}")
        return keys

    def _send_apart(
        self,
        bucket: str,
        files: dict[str, Path],
        place: str,
        tell: Progress,
        digests: dict[str, str] | None = None,
    ) -> tuple[str, list[str]]:
        """Send *files* to a folder of their own: *place* and their digest.

        Files with other contents go to another folder, so nothing that is
        sent later replaces them. Returns the folder and the keys. Each file
        is read at most twice: for its digest, and to send it. A file that
        changes in between stops the call. *digests*: ``file_digests`` of
        *files*, if they were read already.
        """
        if digests is None:
            digests = model_folder.file_digests(files)
        folder = f"{place}{model_folder.folder_digest(digests)}/"
        sent = {folder + key: path for key, path in files.items()}
        known = {folder + key: digest for key, digest in digests.items()}
        return folder, self._send(bucket, sent, tell, known)

    def download(self, run_id: str, dest: PathLike) -> list[Path]:
        """Copy the output files of a run into the local folder *dest*."""
        bucket = self._output_bucket(run_id)
        return self._download(bucket, run_id, _local_folder(dest), _silent)

    def _download(
        self, bucket: str, run_id: str, dest: Path, tell: Progress
    ) -> list[Path]:
        files = files_http.download_prefix(
            self._transport,
            bucket,
            f"runs/{run_id}/",
            dest,
            on_file=lambda path: tell(f"downloaded: {path}"),
        )
        if not files:
            raise UMRSError(
                f"The run {run_id} has no output files in {bucket}",
                code="no_output_files",
                run_id=run_id,
            )
        return files

    def _output_bucket(self, run_id: str) -> str:
        params = self.status(run_id).get("params") or {}
        bucket = str(params.get("bucket") or "")
        if not bucket:
            raise UMRSError(
                f"The run {run_id} used no bucket, so it has no output files. "
                "Its result values are in results()",
                code="no_output_files",
                run_id=run_id,
            )
        return f"{bucket}-output"

    # -- runs ----------------------------------------------------------------

    def start(self, name: str, params: dict[str, Any] | None = None) -> str:
        """Start the registered workflow *name*; returns the run id."""
        result = send(lambda: workflow_http.run(self._transport, name, params))
        action = f"Could not start {name!r}"
        if result.status == 0:  # the request may have arrived all the same
            action = f"No answer to the start of {name!r}; look for a new run before a second try"
        return str(checked(result, "execution_id", action)["execution_id"])

    def status(self, run_id: str) -> dict[str, Any]:
        """The state of a run: ``status``, ``progress``, ``error``, ``steps``."""
        return self._status(run_id, attempts=1)

    def _status(
        self, run_id: str, attempts: int, deadline: float | None = None
    ) -> dict[str, Any]:
        result = send(
            lambda: workflow_http.status(self._until(deadline), run_id),
            passing=PASSING_FAILURES,
            attempts=attempts,
            deadline=deadline,
        )
        reply = checked(result, "execution", f"Could not read the run {run_id}")
        return dict(reply["execution"] or {})

    def _until(self, deadline: float | None) -> GatewayTransport:
        """The transport, with a request time-out that ends near *deadline*."""
        if deadline is None:
            return self._transport
        config = self._transport.config
        left = max(deadline - time.monotonic(), _SHORTEST_TIMEOUT)
        short = replace(config, timeout=min(config.timeout, left))  # type: ignore[type-var]
        return GatewayTransport(short, self._transport.actor)

    def wait(self, run_id: str, timeout: float | None = None) -> dict[str, Any]:
        """Follow a run until it ends; returns its last status.

        A run that failed is an answer here, not an exception. After *timeout*
        seconds this stops waiting; the run goes on.
        """
        return self._wait(run_id, timeout, _silent)

    def _wait(
        self, run_id: str, timeout: float | None, tell: Progress
    ) -> dict[str, Any]:
        deadline = None if timeout is None else time.monotonic() + timeout
        pause = _FIRST_POLL
        seen = ""
        while True:
            execution = self._poll(run_id, deadline, timeout)
            state = str(execution.get("status") or "unknown")
            if state != seen:
                tell(f"run {run_id}: {state}")
                seen = state
            if state in WORKFLOW_TERMINAL_STATUSES:
                return execution
            left = pause if deadline is None else deadline - time.monotonic()
            if left <= 0:
                raise UMRSError(
                    f"The run {run_id} is still {state} after {timeout} s. It goes on",
                    code="wait_timeout",
                    run_id=run_id,
                )
            time.sleep(min(pause, left))
            pause = min(pause * 1.5, _SLOWEST_POLL)

    def _poll(
        self, run_id: str, deadline: float | None, timeout: float | None
    ) -> dict[str, Any]:
        try:
            return self._status(run_id, _POLL_ATTEMPTS, deadline)
        except UMRSError as exc:
            late = deadline is not None and time.monotonic() >= deadline
            if not late or exc.http_status not in {*PASSING_FAILURES, 429}:
                raise
            raise UMRSError(
                f"No answer about the run {run_id} within {timeout} s. It goes on. "
                f"Last problem: {exc.message}",
                code="wait_timeout",
                http_status=exc.http_status,
                request_id=exc.request_id,
                run_id=run_id,
            ) from exc

    def cancel(self, run_id: str) -> dict[str, Any]:
        """Ask the server to stop a run; returns its state."""
        result = send(lambda: workflow_http.cancel(self._transport, run_id))
        return dict(
            checked(result, "execution", f"Could not cancel {run_id}")["execution"]
            or {}
        )

    def results(self, run_id: str) -> dict[str, Any]:
        """The result values of a run: ``results`` and ``artifacts``."""
        result = send(
            lambda: workflow_http.results(self._transport, run_id),
            passing=PASSING_FAILURES,
        )
        return checked(result, "results", f"Could not read the results of {run_id}")

    def manifest(
        self,
        run_id: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        all_pages: bool = False,
    ) -> dict[str, Any]:
        """The native result manifest of a run, without downloading its files."""
        result = send(
            lambda: workflow_http.manifest(
                self._transport,
                run_id,
                limit=limit,
                cursor=cursor,
                all_pages=all_pages,
            ),
            passing=PASSING_FAILURES,
        )
        reply = workflow_http.cli_reply("manifest", result)
        if reply["status"] != "ok":
            raise UMRSError(
                f"Could not read the manifest of {run_id}: {reply['message']}",
                code=reply.get("code"),
                http_status=reply.get("http_status"),
                request_id=reply.get("request_id"),
            )
        return dict(reply["manifest"])

    def download_manifest(self, run_id: str, dest: PathLike) -> list[Path]:
        """Download the object-store outputs declared by every manifest page.

        Only declared object keys are fetched; the run prefix is not listed.
        The returned paths are the local files written below *dest*.
        """
        manifest = self.manifest(run_id, all_pages=True)
        return manifest_download.download_manifest_outputs(
            self._transport, manifest, dest
        )

    def job_receipt(self, job_id: str) -> dict[str, Any]:
        """The stored receipt of a job, including its native result manifest."""
        reply = job_http.get_job_receipt(self._transport, job_id)
        if reply["status"] != "ok":
            raise UMRSError(
                f"Could not read the receipt of {job_id}: {reply['message']}",
                code=reply.get("code"),
                http_status=reply.get("http_status"),
                request_id=reply.get("request_id"),
            )
        return dict(reply["receipt"])

    def run(
        self,
        name: str,
        data: DataArgument | None = None,
        download: PathLike | None = None,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        on_progress: Progress | None = None,
    ) -> RunResult:
        """Send the input, start the workflow *name*, wait, and get the results.

        *data* is a file, a folder, or a list of them. It goes where the
        workflow declares its input. When the workflow declares more than one,
        pass ``{"images/": path, "mask": other_path}``.

        *download* is a local folder for the output files. With *data* or
        *download* the run needs a bucket: ``params["bucket"]``, else your
        bucket with the name of the workflow, which is created when missing.

        A run that fails or is cancelled raises :class:`UMRSError` with code
        ``run_failed`` and the ``run_id``.
        """
        values = dict(params or {})
        tell = on_progress or _silent
        return self._run(name, data, download, values, timeout, tell)

    def _run(
        self,
        name: str,
        data: DataArgument | None,
        download: PathLike | None,
        values: dict[str, Any],
        timeout: float | None,
        tell: Progress,
        *,
        model: bool = False,
    ) -> RunResult:
        folder = None if download is None else _local_folder(download)
        if data is not None:
            self._send_inputs(name, data, values, tell, model=model)
        elif folder is not None:
            self._ensure_bucket(name, values, tell)
        run_id = self.start(name, values)
        tell(f"run {run_id}: started")
        try:
            result = self._finish(run_id, values.get("bucket"), folder, timeout, tell)
        except UMRSError as exc:
            exc.run_id = run_id
            raise
        return replace(result, workflow=name)

    def _finish(
        self,
        run_id: str,
        bucket: str | None,
        folder: Path | None,
        timeout: float | None,
        tell: Progress,
    ) -> RunResult:
        execution = self._wait(run_id, timeout, tell)
        state = str(execution["status"])
        if state != "succeeded":
            reason = execution.get("error") or "the server gave no reason"
            raise UMRSError(f"The run {run_id} {state}: {reason}", code="run_failed")
        values = self.results(run_id)
        files = (
            []
            if folder is None
            else self._download(f"{bucket}-output", run_id, folder, tell)
        )
        return RunResult(run_id, state, bucket, dict(values["results"] or {}), files)

    # -- models that are one script -------------------------------------------

    def register_model(
        self,
        name: str,
        folder: PathLike,
        script: dict[str, Any],
        *,
        bucket: str | None = None,
        scope: str = "user",
        project_id: str | None = None,
        description: str | None = None,
        huggingface_id: str | None = None,
        on_progress: Progress | None = None,
    ) -> dict[str, Any]:
        """Send the local *folder* of a model and register it; returns the entry.

        *script* is the script block: which file runs, where its input is and
        what it writes. The files go to ``models/<name>/<digest>/`` of
        *bucket*, else of your bucket ``models``. The digest comes from the
        file names and contents, so a changed model gets a new folder. The
        server reads the folder once and records it: a run uses exactly these
        files, and is refused after a change until you register again. The
        SHA-256 of each file is sent too, so files that a teammate sent
        to the same folder before need not be read again.

        Hidden files are left out, with a warning that names them. A file that
        looks like a secret stops the call before anything is sent.
        """
        tell = on_progress or _silent
        model_http.check_name(name)
        local = model_folder.read_folder(folder, str(script.get("file")))
        _warn_left_out(local.left_out, stacklevel=3)
        place = bucket or self._default_bucket(_MODELS, project_id)
        digests = model_folder.file_digests(local.files)
        prefix, _keys = self._send_apart(
            place, local.files, f"models/{name}/", tell, digests
        )
        entry = {
            "name": name,
            "scope": scope,
            "model_type": "science",
            "model_ref": {"type": "s3_ref", "bucket": place, "key": prefix},
            "script": script,
            "project_id": project_id,
            "description": description,
            "huggingface_id": huggingface_id,
            # The server then takes the SHA-256 it recorded for a file that a
            # teammate sent, when it is the one of the file here.
            "local_sha256": digests,
        }
        return model_http.register(self._transport, entry)

    def run_model(
        self,
        name: str,
        data: DataArgument | None = None,
        download: PathLike | None = None,
        params: dict[str, Any] | None = None,
        *,
        bucket: str | None = None,
        timeout: float | None = None,
        on_progress: Progress | None = None,
    ) -> RunResult:
        """Run the registered script model *name* (or its id) once.

        The server makes the workflow of the model, and exactly that version
        is started. *params* are the parameters of the script.
        *bucket* is your bucket for input and output, else your bucket
        ``m-runs``. All other arguments are those of :meth:`run`.

        The input goes to a folder of its own in the bucket, named by its
        content. So a later run never changes the input of this one. Hidden
        files inside a folder are left out, with a warning that names them.
        """
        if data is None:
            raise UMRSError(
                "A model reads files. Say which: data=... in Python, --data PATH "
                "in the command",
                code="input_missing",
            )
        workflow = model_http.workflow_of(self._transport, name)
        tell = on_progress or _silent
        tell(f"workflow: {workflow}")
        values: dict[str, Any] = {"parameters": dict(params or {})}
        if bucket:
            values["bucket"] = bucket
        return self._run(workflow, data, download, values, timeout, tell, model=True)

    # -- the input of a run --------------------------------------------------

    def _send_inputs(
        self,
        name: str,
        data: DataArgument,
        values: dict[str, Any],
        tell: Progress,
        *,
        model: bool = False,
    ) -> None:
        declared = run_inputs.declared_inputs(self._definition(name))
        if model:  # the model folder is staged as code, never sent to
            declared = replace(declared, s3_prefixes=())
        if isinstance(data, Mapping):
            data = {place: run_inputs.as_paths(paths) for place, paths in data.items()}
        else:
            data = run_inputs.as_paths(data)
        groups = run_inputs.input_groups(data, declared)
        run_inputs.refuse_param_conflicts(groups, values)
        # A wrong path stops here, before a bucket is made.
        files = _local_inputs(groups, model)
        bucket = self._ensure_bucket(_MODEL_RUNS if model else name, values, tell)
        groups = run_inputs.input_groups(data, declared, bucket)
        sent: set[str] = set()
        for group, local in zip(groups, files, strict=True):
            if model:
                _folder, keys = self._send_apart(bucket, local, "input-", tell)
            else:
                keys = self._send(bucket, local, tell)
            sent.update(keys)
            if group.param:
                values[group.param] = run_inputs.param_value(group, keys, declared)
        self._check_prefixes(bucket, _prefixes_in(bucket, declared), sent)

    def _definition(self, name: str) -> dict[str, Any]:
        path = f"/umrs/workflows/{quote(name, safe='')}/package"
        result = send(
            lambda: self._transport.request("GET", path), passing=PASSING_FAILURES
        )
        return checked(result, "steps", f"Could not read the workflow {name!r}")

    def _ensure_bucket(self, name: str, values: dict[str, Any], tell: Progress) -> str:
        given = str(values.get("bucket") or "").strip()
        if not given:
            alias = re.sub(r"[^a-z0-9-]+", "-", name.split("@")[0].lower()).strip("-")
            given = self._default_bucket(alias, values.get("project_id"))
        values["bucket"] = given
        tell(f"bucket: {given}")
        return given

    def _check_prefixes(
        self, bucket: str, prefixes: tuple[str, ...], sent: set[str]
    ) -> None:
        """Every declared folder must hold something. Older files in it are
        read by the run as well, which is easy to miss: warn about them."""
        for prefix in prefixes:
            keys = {
                str(item.get("key"))
                for item in files_http.list_objects(self._transport, bucket, prefix)
            }
            if not keys:
                raise UMRSError(
                    f"The workflow reads {prefix}, and {bucket} holds nothing there. "
                    f"Add data for {prefix!r}",
                    code="input_missing",
                )
            older = {key for key in keys - sent if not key.endswith("/")}
            if older:
                warnings.warn(
                    f"{bucket}/{prefix} also holds {len(older)} file(s) that are not part of "
                    "this call. The run reads them too",
                    stacklevel=5,
                )

    def _token_project(self) -> str | None:
        """The project claim, only to name a bucket. The server checks the token."""
        claims = decode_jwt_claims_unsafe(self._transport.config.api_key or "") or {}
        project = claims.get("project_id")
        return project if isinstance(project, str) and project else None


def _silent(_message: str) -> None:
    return None


def _prefixes_in(bucket: str, declared: run_inputs.Declared) -> tuple[str, ...]:
    """The declared input folders that lie in *bucket*, as keys in it."""
    return tuple(
        prefix.removeprefix(f"s3://{bucket}/")
        for prefix in (*declared.prefixes, *declared.s3_prefixes)
        if not prefix.startswith("s3://") or prefix.startswith(f"s3://{bucket}/")
    )


def _local_inputs(
    groups: list[run_inputs.InputGroup], model: bool
) -> list[dict[str, Path]]:
    """``key -> local file`` of each group. A model run leaves out the hidden
    files inside a folder, and names them as ``register`` does."""
    if not model:
        return [_one_key_each(group.paths, group.prefix) for group in groups]
    left_out: list[str] = []
    files = [_visible_files(group, left_out) for group in groups]
    _warn_left_out(left_out, stacklevel=6)
    return files


def _visible_files(
    group: run_inputs.InputGroup, left_out: list[str]
) -> dict[str, Path]:
    hidden: list[Path] = []
    try:
        files = _one_key_each(
            group.paths, group.prefix, model_folder.leave_out_hidden(hidden)
        )
    except UMRSError as exc:
        if hidden:
            names = ", ".join(_shown(path, group.paths) for path in hidden)
            exc.add_hint(f"{_LEFT_OUT}{names}. To send one, name the file itself")
        raise
    left_out.extend(_shown(path, group.paths) for path in hidden)
    return files


def _shown(path: Path, sources: tuple[PathLike, ...]) -> str:
    """*path* inside the folder the user named, as ``register`` shows it."""
    for source in sources:
        root = Path(source).expanduser()
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    return str(path)


def _warn_left_out(names: Iterable[str], stacklevel: int) -> None:
    """A warning, so that it is seen without ``on_progress``."""
    listed = ", ".join(names)
    if listed:
        warnings.warn(f"{_LEFT_OUT}{listed}", stacklevel=stacklevel)


def _one_key_each(
    paths: tuple[PathLike, ...],
    folder: str,
    skip: Callable[[Path], bool] = files_http.keep_all,
) -> dict[str, Path]:
    """``key -> local file``; two files for one key would lose one of them."""
    files: dict[str, Path] = {}
    for source in paths:
        for path, key in files_http.local_files(source, folder, skip):
            if key in files:
                raise UMRSError(
                    f"{files[key]} and {path} would both be stored as {key}",
                    code="input_conflict",
                )
            files[key] = path
    return files


def _local_folder(dest: PathLike) -> Path:
    """Make the folder now: after a long run is too late to find it cannot be."""
    if not os.fspath(dest).strip():  # Python reads it as the current folder
        raise UMRSError(
            "The path of the output folder is empty", code="output_unwritable"
        )
    folder = Path(dest).expanduser()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UMRSError(
            f"Could not create the folder {folder}: {exc}", code="output_unwritable"
        ) from exc
    if not os.access(folder, os.W_OK):
        raise UMRSError(
            f"The folder {folder} is not writable", code="output_unwritable"
        )
    return folder
