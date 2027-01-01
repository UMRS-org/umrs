"""Files in UMRS buckets over HTTPS: create, list, upload, download.

UMRS does every storage call; no store key and no signed address reaches this
side. File bodies are read and written in blocks, so a file may be larger than
the memory of this machine.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import uuid
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import quote

from umrs.client.errors import PASSING_FAILURES, UMRSError, checked, send
from umrs.client.transport import GatewayTransport, HTTPResult

_CHUNK = 1024 * 1024
# The server answers an upload after it stored the whole file. This is also
# the limit of the gateway.
_UPLOAD_TIMEOUT = 7200.0
_DOWNLOAD_TIMEOUT = 600.0


def transfer_policy(transport: GatewayTransport) -> dict[str, Any]:
    """Return the file-transfer modes allowed by the site."""
    result = send(
        lambda: transport.request("GET", "/umrs/files/transfer-policy"),
        passing=PASSING_FAILURES,
    )
    return checked(result, "modes_allowed", "Could not read the file transfer policy")


def create_bucket(
    transport: GatewayTransport, project: str, alias: str
) -> dict[str, Any]:
    """Create your bucket ``<user>.<project>.<alias>`` and its ``-output`` pair.

    A bucket that exists already is confirmed, not changed.
    """
    body = {"project": project, "alias": alias}
    result = send(lambda: transport.request("POST", "/umrs/buckets", json_body=body))
    return checked(result, "bucket", f"Could not create the bucket {alias!r}")


def list_objects(
    transport: GatewayTransport,
    bucket: str,
    prefix: str = "",
    *,
    provenance: bool = False,
) -> list[dict[str, Any]]:
    """Every object whose key starts with *prefix*: ``key``, ``size``, ``etag``.

    With *provenance* each object also has what the server knows about it, such
    as its SHA-256.
    """
    params = {"bucket": bucket, "prefix": prefix}
    if provenance:
        params["fields"] = "provenance"
    objects: list[dict[str, Any]] = []
    while True:
        page = _list_page(transport, params)
        objects.extend(page["objects"] or [])
        token = page.get("next_token")
        if not token or token == params.get("token"):
            return objects
        params["token"] = token


def _list_page(transport: GatewayTransport, params: dict[str, str]) -> dict[str, Any]:
    result = send(
        lambda: transport.request("GET", "/umrs/files/list", params=params),
        passing=PASSING_FAILURES,
    )
    return checked(result, "objects", f"Could not list the bucket {params['bucket']!r}")


# -- upload ------------------------------------------------------------------


def keep_all(_path: Path) -> bool:
    """The ``skip`` of :func:`local_files` that leaves nothing out."""
    return False


def local_files(
    source: str | os.PathLike[str],
    prefix: str = "",
    skip: Callable[[Path], bool] = keep_all,
) -> list[tuple[Path, str]]:
    """``(local file, key)`` for one file, or for every file in a folder.

    The folder's own name is not part of the keys. A link that leaves the
    folder is refused: it could send a file nobody meant to send. So is an
    empty path: Python reads it as the current folder. *skip* names the files
    and folders inside the folder that are left out, with all they hold.
    """
    if not os.fspath(source).strip():
        raise UMRSError("The path of the input is empty", code="input_missing")
    try:
        return _local_files(Path(source).expanduser(), prefix, skip)
    except OSError as exc:
        raise UMRSError(
            f"Could not read {source}: {exc}", code="input_unreadable"
        ) from exc


def _local_files(
    path: Path, prefix: str, skip: Callable[[Path], bool]
) -> list[tuple[Path, str]]:
    if path.is_file():
        return [(path, prefix + path.name)]
    if not path.is_dir():
        raise UMRSError(f"{path} does not exist", code="input_missing")
    files = [
        (item, prefix + item.relative_to(path).as_posix()) for item in _walk(path, skip)
    ]
    if not files:
        raise UMRSError(f"The folder {path} holds no files", code="input_missing")
    return files


def _raise(error: OSError) -> None:
    """``os.walk`` leaves out a folder it cannot read unless this stops it."""
    raise error


def _kept(here: Path, names: list[str], skip: Callable[[Path], bool]) -> list[str]:
    return [name for name in sorted(names) if not skip(here / name)]


def _walk(folder: Path, skip: Callable[[Path], bool]) -> Iterator[Path]:
    root = folder.resolve()
    for current, folders, names in os.walk(folder, onerror=_raise):
        here = Path(current)
        folders[:] = _kept(here, folders, skip)
        links = [name for name in folders if (here / name).is_symlink()]
        for name in sorted([*_kept(here, names, skip), *links]):
            item = here / name
            if item.is_symlink():
                _refuse_outside_link(item, root)
            if item.is_file():
                yield item


def _refuse_outside_link(item: Path, root: Path) -> None:
    if not item.is_file() or not item.resolve().is_relative_to(root):
        raise UMRSError(
            f"{item} is a link to a folder, to nothing, or to a place outside {root}. "
            "Pass the real file or folder instead",
            code="unsafe_path",
        )


class _UploadBody:
    """The multipart body of one file, readable more than once, with its hash."""

    def __init__(self, path: Path, fields: dict[str, str]):
        self.path = path
        self.size = path.stat().st_size
        self.sha256 = ""
        boundary = f"umrs-{uuid.uuid4().hex}"
        self.content_type = f"multipart/form-data; boundary={boundary}"
        self._head = _multipart_head(boundary, fields, path.name)
        self._tail = f"\r\n--{boundary}--\r\n".encode()
        self.length = len(self._head) + self.size + len(self._tail)

    def __iter__(self) -> Iterator[bytes]:
        yield self._head
        yield from self._blocks()
        yield self._tail

    def _blocks(self) -> Iterator[bytes]:
        digest = hashlib.sha256()
        left = self.size
        try:
            with self.path.open("rb") as handle:
                while block := handle.read(_CHUNK):
                    left -= len(block)
                    if left < 0:
                        break
                    digest.update(block)
                    yield block
        except OSError as exc:
            raise UMRSError(
                f"Could not read {self.path}: {exc}", code="input_unreadable"
            ) from exc
        if left:
            raise UMRSError(
                f"{self.path} changed while it was sent", code="input_changed"
            )
        self.sha256 = digest.hexdigest()


def _multipart_head(boundary: str, fields: dict[str, str], filename: str) -> bytes:
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    safe_name = filename.replace('"', "%22").replace("\r", "%0D").replace("\n", "%0A")
    lines = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    ]
    lines.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{safe_name}"\r\nContent-Type: {content_type}\r\n\r\n'
    )
    return "".join(lines).encode("utf-8", errors="surrogateescape")


def upload_file(
    transport: GatewayTransport,
    bucket: str,
    path: Path,
    key: str,
    sha256: str | None = None,
) -> str:
    """Send one file to *key* of *bucket*; returns the key the server used.

    *sha256*: what the file held when it was read before; other bytes stop
    the call.
    """
    try:
        body = _UploadBody(path, {"bucket": bucket, "key": key})
    except OSError as exc:
        raise UMRSError(
            f"Could not read {path}: {exc}", code="input_unreadable"
        ) from exc
    result = send(
        lambda: transport.send_blocks(
            "/umrs/files/upload",
            body,
            length=body.length,
            content_type=body.content_type,
            timeout=_UPLOAD_TIMEOUT,
        )
    )
    stored = checked(result, "key", f"Could not upload {path} to {bucket}/{key}")
    if sha256 not in (None, body.sha256):
        raise UMRSError(
            f"{path} changed while it was sent. Start again", code="input_changed"
        )
    if stored.get("sha256") not in (None, body.sha256):
        raise UMRSError(
            f"The server stored other bytes than {path} holds", code="upload_mismatch"
        )
    return str(stored["key"])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def is_stored(
    path: Path, stored: dict[str, Any] | None, sha256: str | None = None
) -> bool:
    """Whether the server already holds these bytes.

    Only a SHA-256 that the server computed itself counts. Two files of one
    size are often different, so the size alone proves nothing. *sha256* is
    that of the file, if it was read already.
    """
    record = (stored or {}).get("provenance") or {}
    if record.get("sha256_state") != "verified" or not record.get("sha256"):
        return False
    try:
        if (stored or {}).get("size") != path.stat().st_size:
            return False
        return bool(record["sha256"] == (sha256 or file_sha256(path)))
    except OSError:  # the upload that follows names the problem
        return False


# -- download ----------------------------------------------------------------


def local_target(root: Path, key: str, prefix: str) -> Path:
    """The place of *key* below *root*; a key that would leave it is refused."""
    parts = [part for part in key[len(prefix) :].split("/") if part not in ("", ".")]
    target = root.joinpath(*parts)
    if (
        not key.startswith(prefix)
        or not parts
        or any(_leaves_folder(part) for part in parts)
        or not target.resolve().is_relative_to(root.resolve())
    ):
        raise UMRSError(
            f"The object name {key!r} does not stay inside {root}; nothing was written",
            code="unsafe_path",
        )
    return target


def _leaves_folder(part: str) -> bool:
    if part == ".." or "\\" in part or "\x00" in part:
        return True
    return bool(PureWindowsPath(part).drive)


def _planned_targets(
    objects: Iterable[dict[str, Any]], root: Path, prefix: str
) -> dict[Path, str]:
    """Every local file before the first download, so one bad name stops all."""
    targets: dict[Path, str] = {}
    for item in objects:
        key = str(item.get("key") or "")
        if key.endswith("/"):  # an empty folder marker
            continue
        target = local_target(root, key, prefix)
        if target in targets:
            raise UMRSError(
                f"{targets[target]!r} and {key!r} would be the same local file",
                code="unsafe_path",
            )
        targets[target] = key
    return targets


def download_object(
    transport: GatewayTransport,
    bucket: str,
    key: str,
    target: Path,
    *,
    expected_sha256: str | None = None,
) -> None:
    """Copy one object to *target*. A broken copy never gets the final name."""
    partial = target.with_name(f".{uuid.uuid4().hex}.part")

    def fetch() -> HTTPResult:
        with partial.open("wb") as sink:
            return transport.fetch_to(
                f"/umrs/files/download/{quote(key, safe='/')}",
                sink,
                params={"bucket": bucket},
                timeout=_DOWNLOAD_TIMEOUT,
            )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        checked(
            send(fetch, passing=PASSING_FAILURES),
            "size",
            f"Could not download {bucket}/{key}",
        )
        if expected_sha256 is not None and file_sha256(partial) != expected_sha256:
            raise UMRSError(
                f"Downloaded bytes for {bucket}/{key} do not match the declared SHA-256",
                code="download_integrity",
            )
        partial.replace(target)
    except OSError as exc:
        raise UMRSError(
            f"Could not write {target}: {exc}", code="output_unwritable"
        ) from exc
    finally:
        partial.unlink(missing_ok=True)


def download_prefix(
    transport: GatewayTransport,
    bucket: str,
    prefix: str,
    dest: str | os.PathLike[str],
    *,
    on_file: Callable[[Path], None] | None = None,
) -> list[Path]:
    """Copy the folder *prefix* of *bucket* into the local folder *dest*.

    Two names can be one file on this computer (``A.csv`` and ``a.csv`` where
    case is ignored). The second one is not copied over the first: all other
    files are copied, then this raises.
    """
    folder = f"{prefix.strip('/')}/" if prefix.strip("/") else ""
    root = Path(dest).expanduser()
    targets = _planned_targets(list_objects(transport, bucket, folder), root, folder)
    written: dict[tuple[int, int] | None, str] = {}
    clashes: list[str] = []
    for target, key in targets.items():
        earlier = written.get(_file_id(target))
        if earlier is not None:
            clashes.append(f"{key!r} (the same as {earlier!r})")
            continue
        download_object(transport, bucket, key, target)
        written[_file_id(target)] = key
        if on_file is not None:
            on_file(target)
    if clashes:
        raise UMRSError(
            f"Not copied, because {root} cannot hold both names: {', '.join(clashes)}",
            code="unsafe_path",
        )
    return list(targets)


def _file_id(path: Path) -> tuple[int, int] | None:
    """The identity of an existing file, whatever name it is reached by."""
    try:
        state = path.lstat()
    except OSError:
        return None
    return state.st_dev, state.st_ino
