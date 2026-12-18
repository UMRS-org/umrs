"""The local folder of a script model: what is sent, and its digest.

The folder is stored on the server and can be shared with other people, so
nothing is sent or left out without a word:

- Hidden files and folders, ``__pycache__``, ``.pyc`` files and what is no
  real file are left out, and named.
- A file that looks like a secret, or a link to a hidden file, stops the call.
  So does a link that leaves the folder (``files_http``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath

from umrs.client import files_http
from umrs.client.errors import UMRSError
from umrs.client.run_inputs import PathLike
from umrs.shared.secret_scan import MAX_SCAN_BYTES, secret_file_kind, secret_in_text


@dataclass(frozen=True)
class ModelFolder:
    """What :func:`read_folder` found. Paths are relative to the folder."""

    files: dict[str, Path]
    left_out: tuple[str, ...]


def read_folder(folder: PathLike, script: str) -> ModelFolder:
    """The files of *folder*, which must hold the file *script*."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise UMRSError(f"{root} is not a folder", code="input_missing")
    left_out: list[Path] = []
    found = files_http.local_files(folder, skip=leave_out_hidden(left_out))
    files = {key: path for path, key in found}
    if script not in files:
        raise UMRSError(
            f"The script block names the file {script!r}, and {root} does not hold it",
            code="input_missing",
        )
    for path in files.values():
        _refuse_secret(path, root)
    names = tuple(path.relative_to(root).as_posix() for path in left_out)
    return ModelFolder(files, names)


def leave_out_hidden(left_out: list[Path]) -> Callable[[Path], bool]:
    """The ``skip`` of ``local_files`` for hidden files; notes them in *left_out*."""

    def skip(path: Path) -> bool:
        if not _is_left_out(path):
            return False
        left_out.append(path)
        return True

    return skip


def file_digests(files: Mapping[str, Path]) -> dict[str, str]:
    """The SHA-256 of each of *files*, by key: each file is read once."""
    try:
        return {key: files_http.file_sha256(path) for key, path in files.items()}
    except OSError as exc:
        raise UMRSError(
            f"Could not read a file to send: {exc}", code="input_unreadable"
        ) from exc


def folder_digest(digests: Mapping[str, str]) -> str:
    """12 hex digits made from the names and the contents (*file_digests*)."""
    rows = [[key, digest] for key, digest in sorted(digests.items())]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:12]


def _is_hidden(path: PurePath) -> bool:
    return any(part.startswith(".") for part in path.parts)


def _is_left_out(path: Path) -> bool:
    if path.name.startswith(".") or path.name == "__pycache__":
        return True
    if path.suffix == ".pyc":
        return True  # the server refuses compiled Python in a model folder
    return not (path.is_symlink() or path.is_file() or path.is_dir())


def _refuse_secret(path: Path, root: Path) -> None:
    try:
        found = _secret(path, path.resolve().relative_to(root.resolve()))
    except OSError as exc:
        raise UMRSError(
            f"Could not read {path}: {exc}", code="input_unreadable"
        ) from exc
    if found:
        raise UMRSError(
            f"{path} {found}. Nothing was sent. Take it out of the folder",
            code="secret_in_folder",
        )


def _secret(path: Path, real: PurePath) -> str | None:
    """Why *path* must not be sent. *real* is the file behind a link."""
    if _is_hidden(real):
        return f"is a link to the hidden file {real}"
    kind = secret_file_kind(path.name) or secret_file_kind(real.name)
    if kind:
        return f"is a secret by its name ({kind})"
    with path.open("rb") as handle:
        hit = secret_in_text(handle.read(MAX_SCAN_BYTES))
    return (
        f"holds what looks like a secret in line {hit[0]} ({hit[1]})" if hit else None
    )
