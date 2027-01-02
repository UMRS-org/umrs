"""``upload_file``, ``upload_dir`` and ``download_results`` through the server.

The bytes go over the file routes of the gateway (``files_http``): this side
opens no object store and reads no s3cfg. What stays on ZeroMQ needs no store
access: the upload route does not start the pipeline, so each stored object's
URI goes down the data queue and PROCESS_OBJECTS follows, as before. A
download waits for that work and then reads the output bucket.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from umrs.client import files_http
from umrs.client.download_results import (
    BucketWorkStatus,
    classify_wait_reply,
    format_wait_progress,
    incomplete_error_payload,
    parse_process_objects_readiness,
)
from umrs.client.transport import GatewayTransport
from umrs.client.upload_batching import (
    BatchedNotifier,
    collect_upload_files,
    record_uploaded,
    report_nothing_uploaded,
)
from umrs.client.warnings_cli import emit_cli_warning
from umrs.core.TaskCmdStatus import TaskCmd
from umrs.shared.modality import modality_category
from umrs.shared.storage import s3, s3_upload
from umrs.shared.utils import compute_md5, md5_of_file
from umrs.shared.warnings import (
    UMRSWarning,
    WarningCategory,
    operation_ignored_warning,
    print_warning_structured,
)

#: Prints one reply of the command (``api_json`` in the chosen format).
Say = Callable[..., None]

_MAX_WAIT_SEC = 3600
_MAX_POLL_SEC = 64
#: Files of these modalities go up as they are, without an image check.
_UNCHECKED_IMAGES = ("volume", "movie", "volume_movie")


@dataclass(frozen=True)
class _Place:
    """The bucket of one command, from the user configuration."""

    username: str
    experience: str
    modality: str
    bucket: str
    subdir: str | None

    def fields(self) -> dict[str, Any]:
        """What every reply says about the place."""
        return {
            "bucket": self.bucket,
            "subdir": self.subdir,
            "modality": self.modality,
        }


def run(ctx: Any, transport: GatewayTransport, say: Say) -> int:
    """One of the three commands; every failure is one error reply."""
    try:
        place = _place(ctx)
        if ctx.args.action == "download_results":
            return _download(ctx, transport, place, say)
        _refuse_metadata(ctx.args)
        return _upload(ctx, transport, place, say)
    except Exception as exc:  # noqa: BLE001 — the command line shows one error
        say(status="error", message=str(exc))
        if ctx.args.verbose:
            traceback.print_exc()
        return 1


# -- the bucket ----------------------------------------------------------------


def _place(ctx: Any) -> _Place:
    args = ctx.args
    if ctx.buckets_cfg is None:
        raise ValueError(_no_configuration(ctx.config_state))
    alias, subdir = s3.decompose_bucket_alias_arg(args.bucket_alias)
    output = args.action == "download_results"
    bucket_field = "output_path_to_bucket" if output else "path_to_bucket"
    names = ["username", "xp_name", "modality_name", bucket_field]
    entry = ctx.buckets_cfg.get(alias, filter=names)
    if entry is None:
        raise ValueError(_unknown_alias(alias, list(ctx.buckets_cfg.keys())))
    owner, experience, modality, bucket = entry
    username = getattr(args, "username", None) or owner
    expected = s3.make_path_to_bucket_string(experience, alias, username, output=output)
    if bucket != expected:
        raise ValueError(_no_bucket(alias, modality, username, output))
    if args.verbose:
        print(
            f"{'Retrieving' if output else 'Storing'} data for:\n\tUser: '{username}'"
            f"\n\tXP: '{experience}'\n\tModality: '{modality}'"
        )
    return _Place(username, experience, modality, bucket, subdir)


def _no_configuration(config_state: Any) -> str:
    error = getattr(getattr(config_state, "user", None), "error", None)
    return (
        "The bucket aliases come from your user configuration, and none could be "
        f"read{f' ({error})' if error else ''}. Name its file with -c."
    )


def _unknown_alias(alias: str, available: list[str]) -> str:
    message = f"Bucket alias '{alias}' not found in configuration. "
    add = "umrs experience add <experience.json>\n  umrs reload"
    if available:
        return (
            f"{message}Available aliases: {', '.join(sorted(available))}. "
            f"To register a new bucket, add its experience and reload:\n  {add}"
        )
    return (
        f"{message}No bucket aliases are configured. "
        f"Add an experience and reload to register its bucket:\n  {add}"
    )


def _no_bucket(alias: str, modality: str, username: str, output: bool) -> str:
    if output:
        return (
            f"No output bucket for {alias} for modality {modality} and for user "
            f"{username}. Check that this modality has 'need_output_bucket' set to 'true'"
        )
    return f"No bucket {alias} for modality {modality} and for user {username}"


# -- upload --------------------------------------------------------------------


def _refuse_metadata(args: Any) -> None:
    """The upload route takes no object metadata: dropping it would leave the
    metadata columns of the table empty without a word."""
    if getattr(args, "k", None):
        raise ValueError(
            "The -k metadata cannot be sent: uploads go through the server, and "
            "its upload route takes none yet. Nothing was sent. "
            "Leave out -k to upload without metadata."
        )


def _upload(ctx: Any, transport: GatewayTransport, place: _Place, say: Say) -> int:
    args = ctx.args
    data_mq = ctx.control_mq.get_data_queue(place.username, admin_token=ctx.admin_token)
    try:
        notifier = BatchedNotifier(
            data_mq,
            lambda count, blocking: _notify(ctx, place, count, blocking, say),
            blocking=args.blocking,
        )
        upload = _Upload(transport, place, notifier)
        if args.action == "upload_file":
            return _upload_file(args.file_path, upload, say)
        return _upload_dir(args.path, upload, say)
    finally:
        data_mq.close()


def _notify(ctx: Any, place: _Place, count: int, blocking: bool, say: Say) -> bool:
    """PROCESS_OBJECTS for *count* queued URIs; a rejection is a warning."""
    if ctx.control_mq.notify_server(
        place.username, TaskCmd.PROCESS_OBJECTS, count, blocking=blocking
    ):
        return True
    warning = operation_ignored_warning(
        "notify_server",
        f"server rejected PROCESS_OBJECTS notification for {count} object(s)",
    )
    body = emit_cli_warning(warning, output_format=ctx.args.output)
    if ctx.args.output == "json":
        say(**body)
    return False


def _key(subdir: str | None, name: str) -> str:
    return f"{subdir}/{name}" if subdir else name


class _Upload:
    """Sends files to one bucket and queues the URI of each stored object."""

    def __init__(
        self, transport: GatewayTransport, place: _Place, notifier: BatchedNotifier
    ):
        self.transport = transport
        self.place = place
        self.notifier = notifier
        self.category = modality_category(place.modality)
        self._stored: dict[str, dict[str, Any]] = {}

    def look_up(self, entries: list[tuple[str, str | None]]) -> None:
        """Read what the server holds already, so the same bytes are not sent
        again. Text lines are small and always sent."""
        keys = [_key(subdir, os.path.basename(path)) for path, subdir in entries]
        if (
            not keys
            or self.category == "text"
            or not s3_upload.skip_unchanged_enabled()
        ):
            return
        listed = files_http.list_objects(
            self.transport,
            self.place.bucket,
            os.path.commonprefix(keys),
            provenance=True,
        )
        self._stored = {str(item.get("key")): item for item in listed}

    def send(self, path: str, subdir: str | None) -> str | list[str] | None:
        """The key of the file (of each line, for texts), or None if it was
        not accepted."""
        modality = self.place.modality
        print(
            f"Processing file '{path}' for modality '{modality}' "
            f"(category: {self.category})"
        )
        if self.category == "text":
            return self._send_lines(path, subdir)
        refusal = self._refusal(path)
        if refusal:
            print(f"Error: {refusal}")
            return None
        return self._send_one(Path(path), _key(subdir, os.path.basename(path)))

    def _refusal(self, path: str) -> str:
        """Why *path* is no file of this modality, or ``""``."""
        modality = self.place.modality
        if self.category == "image":
            if modality in _UNCHECKED_IMAGES or s3.is_an_image(path):
                return ""
            return f"'{path}' is not an image. Skipping..."
        if self.category == "text_file":
            if s3.is_a_text_file(path):
                return ""
            return f"'{path}' is not a txt file. Skipping..."
        return (
            f"Unknown modality category '{self.category}' (modality: '{modality}'). "
            "Nothing has been sent to the server"
        )

    def _send_one(self, path: Path, key: str) -> str:
        bucket = self.place.bucket
        if not files_http.is_stored(path, self._stored.get(key)):
            key = files_http.upload_file(self.transport, bucket, path, key)
        self.notifier.notify_s3(f"s3://{bucket}/{key}")
        return key

    def _send_lines(self, path: str, subdir: str | None) -> list[str] | None:
        """Each line that is not empty is an object named by its MD5."""
        keys = []
        try:
            with tempfile.TemporaryDirectory() as folder, open(path) as source:
                for text in filter(None, map(str.strip, source)):
                    line = Path(folder) / f"{compute_md5(text)}.txt"
                    line.write_bytes(text.encode())
                    keys.append(self._send_one(line, _key(subdir, line.name)))
                    line.unlink()
        except UnicodeDecodeError as exc:
            print(
                f"Unicode decoding error: {exc}\n{path} is not a text file. "
                f"Cannot use modality: '{self.place.modality}' for this file."
            )
            return None
        return keys


def _upload_file(path: str, upload: _Upload, say: Say) -> int:
    key = None
    if os.path.isfile(path):
        upload.look_up([(path, upload.place.subdir)])
        with upload.notifier.flushing():
            key = upload.send(path, upload.place.subdir)
    else:
        print(f"Error: file {path} is not a valid.")
    fields = upload.place.fields()
    if not key:
        say(status="error", message=f"Cannot process file: {path}", **fields)
        return 1
    if not upload.notifier.ok:
        return 1
    say(s3_key=key, **fields)
    return 0


def _upload_dir(path: str, upload: _Upload, say: Say) -> int:
    keys: list[str] = []
    files: list[str] = []
    if os.path.isdir(path):
        _send_folder(path, upload, keys, files)
    else:
        print(f"Error: {path} is not a valid directory.")
    fields = upload.place.fields()
    if not keys:
        say(status="error", message=f"Cannot process directory: {path}", **fields)
        return 1
    if not upload.notifier.ok:
        return 1
    say(s3_key_list=keys, file_list=files, **fields)
    return 0


def _send_folder(path: str, upload: _Upload, keys: list[str], files: list[str]) -> None:
    """Send the files below *path*; folder names stay part of the keys. The
    notifier tells the server in batches, and also after an abort."""
    entries, nb_seen, broken_links = collect_upload_files(path, upload.place.subdir)
    upload.look_up(entries)
    with upload.notifier.flushing():
        for file_path, subdir in entries:
            sent = upload.send(file_path, subdir)
            count = len(sent) if isinstance(sent, list) else 1
            record_uploaded(sent, count, file_path, keys, files)
    if upload.notifier.total == 0:
        report_nothing_uploaded(path, upload.place.modality, nb_seen, broken_links)


# -- download ------------------------------------------------------------------


def _download(ctx: Any, transport: GatewayTransport, place: _Place, say: Say) -> int:
    reply = _download_refusal(ctx, place)
    if reply is None:
        reply = _fetch(ctx.args, transport, place)
    if ctx.args.output != "json":
        _print_warnings(reply.get("warnings") or [])
    say(**reply)
    return 1 if reply["status"] == "error" else 0


def _download_refusal(ctx: Any, place: _Place) -> dict[str, Any] | None:
    """Why nothing can be downloaded; waits for the work of the bucket."""
    args = ctx.args
    username = args.username or (
        ctx.user.get("username") if isinstance(ctx.user, dict) else None
    )
    if not username:
        return _error(place, f"Cannot find effective username for {args.username}")
    if not os.path.exists(args.local_path):
        return _error(place, f"Local path {args.local_path} does not exists")
    if not os.path.isdir(args.local_path):
        return _error(
            place,
            f"Local path {args.local_path} is not a directory. Nothing downloaded.",
        )
    return _wait_until_ready(ctx, username, place)


def _error(place: _Place, message: str, **more: Any) -> dict[str, Any]:
    return {"status": "error", "message": message, **place.fields(), **more}


def _readiness(control_mq: Any, username: str, bucket: str) -> BucketWorkStatus:
    raw = control_mq.request_status(username, TaskCmd.PROCESS_OBJECTS)
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    return parse_process_objects_readiness(
        parsed if isinstance(parsed, dict) else None, bucket
    )


def _incomplete(
    args: Any, place: _Place, state: BucketWorkStatus, **timing: Any
) -> dict[str, Any]:
    payload, _warning = incomplete_error_payload(
        state,
        full_bucket_name=place.bucket,
        subdir=place.subdir,
        modality=place.modality,
        output_format=args.output,
        **timing,
    )
    return payload


def _wait_until_ready(ctx: Any, username: str, place: _Place) -> dict[str, Any] | None:
    """None once no work for the bucket is left, else the error reply."""
    args = ctx.args
    state = _readiness(ctx.control_mq, username, place.bucket)
    if state.ready:
        return None
    if not getattr(args, "wait", True):
        return _incomplete(args, place, state)
    asked = getattr(args, "timeout", None)
    limit = _MAX_WAIT_SEC if asked is None else int(asked)
    start, pause = time.time(), 1
    while not state.ready:
        elapsed = int(time.time() - start)
        _progress(format_wait_progress(state, elapsed_sec=elapsed))
        if elapsed >= limit:
            return _incomplete(
                args,
                place,
                state,
                elapsed_sec=elapsed,
                timed_out=True,
                max_wait_sec=limit,
            )
        reply = ctx.control_mq.wait_for_new_data(username, place.bucket, timeout=pause)
        kind = classify_wait_reply(reply)
        if kind not in ("timeout", "update"):
            return _wait_failed(place, kind, reply)
        pause = min(pause * 2, _MAX_POLL_SEC) if kind == "timeout" else 1
        state = _readiness(ctx.control_mq, username, place.bucket)
    if args.verbose:
        print(state.message, flush=True)
    return None


def _progress(text: str) -> None:
    print(text, flush=True, file=sys.stderr)


def _wait_failed(place: _Place, kind: str, reply: str) -> dict[str, Any]:
    message = f"Unexpected reply while waiting for results: '{reply}'."
    if kind == "hard_error":
        message = (
            f"Cannot wait for results for bucket '{place.bucket}': "
            f"server returned '{reply}'."
        )
    return _error(place, message, server_reply=reply)


def _fetch(args: Any, transport: GatewayTransport, place: _Place) -> dict[str, Any]:
    """Copy the objects into the local folder, each under its own last name."""
    listed = files_http.list_objects(transport, place.bucket, place.subdir or "")
    fields = {**place.fields(), "local_path": args.local_path}
    if not listed:
        where = f" (prefix '{place.subdir}')" if place.subdir else ""
        return {
            "status": "warning",
            "message": "Task is complete but no objects found in output bucket "
            f"'{place.bucket}'{where}.",
            **fields,
            "objects_received": "[]",
        }
    received = {
        target
        for item, target in _targets(listed, args.local_path)
        if _copy(transport, place.bucket, item, target, args.force_overwrite)
    }
    return {
        "status": "ok",
        "message": f"Files downloaded with overwrite={args.force_overwrite}",
        **fields,
        "objects_received": f"{sorted(received)}",
    }


def _targets(
    listed: list[dict[str, Any]], local_path: str
) -> list[tuple[dict[str, Any], str]]:
    """Each object with its local file. A name that would leave the folder
    stops the command before the first download."""
    targets = []
    for item in listed:
        name = os.path.basename(str(item["key"]))
        if not name:  # an empty folder marker
            continue
        files_http.local_target(Path(local_path), name, "")
        targets.append((item, os.path.join(local_path, name)))
    return targets


def _copy(
    transport: GatewayTransport,
    bucket: str,
    item: dict[str, Any],
    target: str,
    force: bool,
) -> bool:
    """Whether *target* now holds the object. The same bytes are not fetched
    again, and another file is only replaced when the user asked for it."""
    key = str(item["key"])
    if os.path.exists(target):
        if md5_of_file(target) == item.get("etag"):
            return True
        if not force:
            _progress(f"Kept {target}: {key} differs (--force-overwrite replaces it)")
            return False
    files_http.download_object(transport, bucket, key, Path(target))
    return True


def _print_warnings(warnings: list[dict[str, Any]]) -> None:
    for item in warnings:
        print_warning_structured(
            UMRSWarning(
                category=WarningCategory(item.get("category", "recoverable_error")),
                message=item.get("message", ""),
                details=item.get("details", {}),
                suggestion=item.get("suggestion"),
                retry_after=item.get("retry_after_seconds"),
            )
        )
