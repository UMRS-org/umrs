"""Upload-time secret barrier for workflow bundles (2026-12-04) and for the
folder of a script model (``umrs.client.model_folder``, 2026-12-18).

A workflow bundle is code its owner may share and the server keeps every
version of it, so a credential inside one is wrong in every project. This
module finds the high-confidence cases only: file names that are a
credential by convention, and token shapes with a fixed prefix. It is not
a general secret scanner: a password in a config value or a key in an
unusual format passes.

Pure: it reads members of an open ``zipfile.ZipFile`` and returns a
:class:`Finding`, which never holds the matched text.
"""

from __future__ import annotations

import fnmatch
import posixpath
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

#: Bytes read from one member; the rest of a larger file is not scanned.
MAX_SCAN_BYTES = 1024 * 1024
#: A NUL byte in this many leading bytes marks a binary member (skipped).
_BINARY_SNIFF_BYTES = 8192
#: A JWT is three base64url parts; shorter ones are examples, not tokens.
_MIN_JWT_CHARS = 100
_MAX_SHOWN_NAME = 200

#: Base names that are a credential by convention: (glob, kind).
SECRET_FILE_NAMES: tuple[tuple[str, str], ...] = (
    (".env", "environment file"),
    ("id_rsa", "SSH private key file"),
    ("id_ed25519", "SSH private key file"),
    ("*.pem", "PEM key or certificate file"),
    ("credentials.json", "credentials file"),
)

#: Token shapes: (kind, pattern). Every pattern has a fixed prefix.
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----")),
    (
        "AWS access key id",
        re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    ),
    (
        "GitHub token",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:gh[pos]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})"
        ),
    ),
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{30,}")),
    ("Slack token", re.compile(r"(?<![A-Za-z0-9])xox[baprs]-[A-Za-z0-9-]{10,}")),
    (
        "JSON Web Token",
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        ),
    ),
)


@dataclass(frozen=True)
class Finding:
    """Where a secret was found: the member, the 1-based line (0 for a file
    refused by its name) and the kind. Never the matched text."""

    file: str
    line: int
    kind: str


def secret_file_kind(member: str) -> str | None:
    """The kind of credential file *member* is by its base name, or None."""
    base = posixpath.basename(member.replace("\\", "/"))
    for glob, kind in SECRET_FILE_NAMES:
        if fnmatch.fnmatchcase(base.lower(), glob):
            return kind
    return None


def _kind_in_line(line: str) -> str | None:
    for kind, pattern in SECRET_PATTERNS:
        floor = _MIN_JWT_CHARS if kind == "JSON Web Token" else 0
        if any(len(m.group(0)) >= floor for m in pattern.finditer(line)):
            return kind
    return None


def is_binary(data: bytes) -> bool:
    """A NUL byte near the start: not text (images, archives, weights)."""
    return b"\x00" in data[:_BINARY_SNIFF_BYTES]


def secret_in_text(data: bytes) -> tuple[int, str] | None:
    """``(line, kind)`` of the first secret shape in *data*, or None;
    binary data is not scanned."""
    if is_binary(data):
        return None
    lines = data.decode("utf-8", errors="replace").splitlines()
    for number, line in enumerate(lines, start=1):
        kind = _kind_in_line(line)
        if kind:
            return number, kind
    return None


def _member_finding(zf: Any, info: Any) -> Finding | None:
    name = str(info.filename)
    kind = secret_file_kind(name)
    if kind:
        return Finding(name, 0, kind)
    with zf.open(info) as fh:
        hit = secret_in_text(fh.read(MAX_SCAN_BYTES))
    return Finding(name, hit[0], hit[1]) if hit else None


def _findings(zf: Any) -> Iterator[Finding]:
    for info in zf.infolist():
        if info.is_dir():
            continue
        finding = _member_finding(zf, info)
        if finding:
            yield finding


def first_secret(zf: Any) -> Finding | None:
    """The first secret in the bundle (archive order), or None."""
    return next(_findings(zf), None)


def refusal_message(finding: Finding) -> str:
    """The upload refusal: file, line and kind, never the value."""
    shown = repr(finding.file[:_MAX_SHOWN_NAME])
    where = f"{shown} line {finding.line}" if finding.line else shown
    what = (
        f"holds what looks like a {finding.kind}"
        if finding.line
        else f"is a {finding.kind} by its name"
    )
    return (
        f"Workflow bundle refused: {where} {what}. Nothing was stored. Remove "
        "it from the bundle (the secret is not shown here) and pass secrets "
        "at run time instead of shipping them in workflow code; if this was "
        "a real credential, rotate it."
    )
