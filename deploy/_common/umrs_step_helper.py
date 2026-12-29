#!/usr/bin/env python3
"""Login-node helper for the connected-HPC step lane (ADR-074).

The UMRS server runs this over its SSH path as
``python3 -I umrs_step_helper.py <verb> ...`` (build spec
docs/development/rccs-step-lane-spec-2026-09-26.md §4 in the superproject).
It is the only thing the server executes on the cluster for a step, so the
verb set below is also the future forced-command allow-list.

``survey <root>`` (ADR-141 D-2) is the one verb that is not about a step: it
reads what the site has with a fixed set of read-only commands (``sinfo``,
``module`` in a login shell, ``<tool> --version`` for a fixed tuple of tool
names) and prints names and versions only.

``survey-job <root> <workdir> ...`` (ADR-141 D-2) writes the job script of
the compute-node survey into a workdir ``mkwd`` made. The script is composed
here, from a fixed template and the collector file shipped beside this
helper (``umrs_node_survey.py``); the caller sends checked scalars only
(partition, round, index, limits, CPUs, account, GPU request), each of which
lands in one ``#SBATCH`` line. ``submit`` then runs it as any other job.

With these two the allow-list holds fifteen verbs; neither survey verb takes
command text from its caller.

A step's workdir holds files the step wrote (``out/``, ``reply/``), and the
account running this helper can read far more than the step may (SSH keys,
serving secrets). So every path the helper opens under the workdir root is
opened relative to its parent directory with ``O_NOFOLLOW`` (no symlink is
followed at any level below the root), only regular singly-linked files are
read, and every read is capped. Standard library only; Python >= 3.9.

Exit codes: 0 done, 1 failed, 2 usage, 3 absent, 4 refused. A failure or a
refusal prints one JSON object ``{"error": ..., "detail": ...}`` on stderr.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import re
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import time

EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_ABSENT = 3
EXIT_REFUSED = 4
EXIT_SCHEDULER = 5  # squeue / sacct failed: Slurm is down, not the job

WORKDIR_DIRS = ("in", "out", "reply", "src", "log")
STAGE_TOPS = ("in", "src")
#: Files the server may write into a workdir, with their size caps.
#: ``endpoint.json`` (ADR-109 D-5): the routed endpoint's credential headers,
#: read by the step's forwarder only; the step pod never mounts it.
PUT_CAPS = {
    "input.pkl": 64 * 1024 * 1024,
    "job.sbatch": 1024 * 1024,
    "endpoint.json": 64 * 1024,
}
REPLY_PATH = ("reply", "output.json")
LOG_PATH = ("log", "slurm.err")
MAX_REPLY_CAP = 64 * 1024 * 1024
MAX_TAIL_BYTES = 1024 * 1024
MAX_NAME_BYTES = 255
MAX_PATH_BYTES = 4096
CHUNK = 1024 * 1024
SLURM_TIMEOUT = 120
#: Inside the server's 300 s transfer timeout for ``rmwd``.
REMOVE_TIMEOUT = 280
#: ``sweep`` never removes a workdir active this recently (staging still
#: streaming in, a collect still streaming out).
MIN_SWEEP_AGE = 3600
#: What moves while a workdir is in use: mkwd/put (the workdir) and the job's
#: log. Never ``out/`` or ``reply/``: the step owns their mount roots and can
#: date them into the future, which kept its workdir "active" for ever; while
#: it writes there its job is live in squeue anyway.
_ACTIVITY_PATHS = ((), ("log",), ("log", "slurm.err"))

_TEMP_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789_"
_TEMP_LEN = 8
#: ``<run>-<step>-<attempt>-<inputs tag>-``: two 40-character segments, the
#: attempt and a 12-digit tag fit.
PREFIX_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
WORKDIR_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}[a-z0-9_]{8}")
JOB_ID_RE = re.compile(r"[0-9]{1,20}")
#: A step's job, or a compute-node survey's (``survey-job`` names it).
JOB_NAME_RE = re.compile(r"umrs-(?:step-[A-Za-z0-9_-]{1,100}|checkup-[0-9a-f]{12}-[0-9]{1,3})")
STATE_RE = re.compile(r"[A-Z_]{1,32}")
COMMENT_RE = re.compile(r"[A-Za-z0-9:._-]{1,200}")
NO_COMMENT = "-"
ODD_COMMENT = "?"
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# Survey (ADR-141 D-2): the answer's shape, caps and field charsets.
SURVEY_FORMAT = 1
SURVEY_COLLECTOR = "slurm-login/1"
SURVEY_PARTS = ("scheduler", "partitions", "modules", "tools", "filesystems")
#: partition, availability, time limit, default time, nodes, CPUs per node,
#: memory (MB), generic resources, features. No field names a node.
SINFO_FORMAT = "%R|%a|%l|%L|%D|%c|%m|%G|%f"
#: The module command is a shell function of a login shell. This text is the
#: whole command: nothing a caller sends is added to it. Both module systems
#: print their list on stderr, so stderr joins stdout; the marker lines keep
#: what the login profile prints apart from the two answers.
SURVEY_MARK = "@@umrs-survey:"
MODULES_SCRIPT = (
    "if type module >/dev/null 2>&1; then "
    f'echo "{SURVEY_MARK}version"; module --version 2>&1; '
    f'echo "{SURVEY_MARK}avail"; module -t avail 2>&1; '
    f'echo "{SURVEY_MARK}end"; '
    f'else echo "{SURVEY_MARK}none"; fi'
)
#: The tools the survey looks for on PATH. Each is run as ``<tool> --version``.
SURVEY_TOOLS = (
    ("gcc", "compiler"),
    ("g++", "compiler"),
    ("gfortran", "compiler"),
    ("clang", "compiler"),
    ("icx", "compiler"),
    ("ifx", "compiler"),
    ("icc", "compiler"),
    ("ifort", "compiler"),
    ("nvc", "compiler"),
    ("nvfortran", "compiler"),
    ("fcc", "compiler"),
    ("frt", "compiler"),
    ("mpicc", "mpi"),
    ("mpirun", "mpi"),
    ("mpiexec", "mpi"),
    ("srun", "mpi"),
    ("podman", "runtime"),
    ("apptainer", "runtime"),
    ("singularity", "runtime"),
    ("cmake", "build"),
    ("make", "build"),
    ("ninja", "build"),
    ("python3", "build"),
)
PROC_MOUNTS = "/proc/mounts"
MAX_PARTITIONS = 256
MAX_NODE_GROUPS = 64
MAX_GRES = 32
MAX_FEATURES = 64
MAX_MODULES = 4000
MAX_TOOLS = 64
#: The most one stream of a survey command, or the mount table, may hold.
MAX_SURVEY_OUTPUT = 4 * 1024 * 1024
#: The server refuses an answer of 4 MiB or more; the margin covers the
#: newline and what the transport adds around the line.
MAX_SURVEY_ANSWER = 4 * 1024 * 1024 - 4096
#: The parts whose size follows the site, largest first: what the answer
#: gives up when it is over ``MAX_SURVEY_ANSWER``.
SURVEY_SIZED_PARTS = ("partitions", "modules")
#: First word of ``sinfo --version``: ``slurm`` upstream; ``slurm-wlm`` is the
#: name of the Debian and Ubuntu packages (taken from the packaging, not
#: confirmed on a real system).
SCHEDULER_WORDS = ("slurm", "slurm-wlm")
#: The server waits 180 s for the whole survey: 2 x 30 + 60 + 40 stays inside.
SURVEY_SLURM_TIMEOUT = 30
MODULES_TIMEOUT = 60
TOOL_TIMEOUT = 10
TOOLS_BUDGET = 40
PARTITION_RE = re.compile(r"[A-Za-z0-9_.+-]{1,64}")
PARTITION_STATES = ("up", "down", "drain", "inact")
SLURM_TIME_RE = re.compile(r"[0-9:-]{1,20}")
COUNT_RE = re.compile(r"[0-9]{1,12}")
SITE_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:+-]{1,64}")
MODULE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+_.@/-]{0,119}")
#: Printable ASCII without ``<``, ``>``, a backtick, or ``/`` (a slash may
#: belong to a path, and the answer carries no path).
TOOL_VERSION_RE = re.compile(r"[\x20-\x2e\x30-\x3b\x3d\x3f-\x5f\x61-\x7e]{1,120}")
FS_TYPE_RE = re.compile(r"[a-z0-9_.-]{1,32}")
SCHEDULER_VERSION_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_NO_VALUE = ("(null)", "n/a", "none")

# Survey job (ADR-141 D-2): what ``survey-job`` takes and what it writes.
#: The collector, in the directory this helper is in.
SURVEY_JOB_COLLECTOR = "umrs_node_survey.py"
MAX_COLLECTOR_BYTES = 256 * 1024
#: The line that ends the collector's text in the job script.
SURVEY_JOB_TERMINATOR = "UMRS_NODE_SURVEY_END"
SURVEY_PARTITION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}")
SURVEY_ROUND_RE = re.compile(r"[0-9a-f]{12}")
SURVEY_ACCOUNT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:@+-]{0,127}")
SURVEY_GRES_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
#: The workdir path is written into two ``#SBATCH`` lines.
SURVEY_WORKDIR_RE = re.compile(r"[A-Za-z0-9_./+@-]{1,512}")
WHOLE_NUMBER_RE = re.compile(r"[0-9]{1,6}")
SURVEY_INDEX_RANGE = (0, 255)
SURVEY_TIME_LIMIT_RANGE = (60, 900)
SURVEY_MAX_DEADLINE = 86400
SURVEY_CPUS_RANGE = (1, 1024)
SURVEY_GPUS_RANGE = (1, 64)
#: The job's commands: fixed text, no value of the caller in it. The guard
#: line lets the job write only in a workdir this account owns: Slurm goes on
#: in /tmp when it cannot enter the workdir, where ``reply`` could be another
#: account's link. A node without a usable python3 answers the fixed line.
SURVEY_JOB_BODY = """umask 077
[ -O . ] && [ -d reply ] && [ ! -L reply ] || exit 1
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 6))'; then
  printf '%s\\n' '{"collector":"slurm-node/1","errors":["python"],"format":1}' > reply/output.json
  exit 0
fi
exec python3 -I - <<'UMRS_NODE_SURVEY_END'
"""
#: ``gpu:a100:4(S:0-1)``: the socket binding sinfo appends to a resource.
_GRES_SOCKETS_RE = re.compile(r"\(S:[0-9,-]*\)")
#: ``gcc/12.2.0(default)``, ``gcc/12.2.0 (D)``, ``gcc/12.2.0 <L>``.
_MODULE_SUFFIX_RE = re.compile(r"(?:\s*(?:\([^()]*\)|<[^<>]*>))+$")
_MOUNT_ESCAPE_RE = re.compile(r"\\([0-7]{3})")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


class HelperError(Exception):
    """Ends the verb with ``code`` and a JSON reason on stderr."""

    code = EXIT_FAILED
    kind = "failed"

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class SchedulerUnavailable(HelperError):
    """Slurm did not answer; the caller retries rather than decides."""

    code = EXIT_SCHEDULER
    kind = "scheduler"


class Refused(HelperError):
    code = EXIT_REFUSED
    kind = "refused"


class Absent(HelperError):
    code = EXIT_ABSENT
    kind = "absent"


# ── paths ───────────────────────────────────────────────────────────────────


def check_root(root: str) -> str:
    """*root* as an absolute, normalised path (no ``..``, no NUL)."""
    if not root.startswith("/") or "\x00" in root:
        raise Refused(f"root {root!r} is not an absolute path")
    trimmed = root.rstrip("/") or "/"
    if os.path.normpath(trimmed) != trimmed or trimmed == "/":
        raise Refused(f"root {root!r} is not a normalised directory path")
    return trimmed


def open_root(root: str) -> int:
    """Descriptor of *root*: a real directory (the last component is never
    followed), owned by this account and not writable by anyone else."""
    fd = _open_dir(None, root)
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        os.close(fd)
        raise Refused(f"root {root} is not a private directory of this account")
    return fd


def workdir_name(root: str, workdir: str) -> str:
    """The workdir's name: a direct child of *root* made by ``mkwd``."""
    parent, name = os.path.split(workdir.rstrip("/"))
    if parent != root or not WORKDIR_NAME_RE.fullmatch(name):
        raise Refused(f"{workdir!r} is not a step workdir under {root}")
    return name


@contextlib.contextmanager
def step_owned(what: str):
    """``out/`` and ``reply/`` belong to the step (its uid owns their mount
    roots and everything in them): a permission it withheld there is its
    doing, a refusal the server removes the workdir for, never a helper
    failure the server keeps the workdir (and retries) for."""
    try:
        yield
    except PermissionError as exc:
        raise Refused(f"{what} is not readable: the step hid it ({exc.strerror})") from exc


def _open_dir(parent_fd: int | None, name: str) -> int:
    try:
        if parent_fd is None:
            return os.open(name, _DIR_FLAGS)
        return os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError as exc:
        raise Absent(f"{name} does not exist") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise Refused(f"{name} is not a directory (links are refused)") from exc
        raise


def open_workdir(root: str, workdir: str) -> int:
    root = check_root(root)
    name = workdir_name(root, workdir)
    root_fd = open_root(root)
    try:
        return _open_dir(root_fd, name)
    finally:
        os.close(root_fd)


def open_path(base_fd: int, parts: list[str] | tuple[str, ...]) -> int:
    """Descriptor of the directory *parts* below *base_fd*, no link followed."""
    fd = os.dup(base_fd)
    for part in parts:
        try:
            nxt = _open_dir(fd, part)
        finally:
            os.close(fd)
        fd = nxt
    return fd


def open_plain(dir_fd: int, name: str) -> tuple[int, os.stat_result]:
    """A regular, singly-linked file opened once and checked on that
    descriptor: a symlink, hard link, FIFO, socket or device is refused.
    A step can bind a socket where a file is read (``--network=none``
    leaves AF_UNIX usable), and ``open`` fails on it with ENXIO: that is
    the step's shape, a refusal, never a helper failure the server keeps
    the workdir (and retries) for."""
    try:
        mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
        if not stat.S_ISREG(mode):
            kind = "a symlink" if stat.S_ISLNK(mode) else "not a regular file"
            raise Refused(f"{name} is {kind}")
        fd = os.open(name, _READ_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError as exc:
        raise Absent(f"{name} does not exist") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO):
            raise Refused(f"{name} is a symlink or a socket") from exc
        raise
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise Refused(f"{name} is not a regular, singly-linked file")
    return fd, info


def read_capped(fd: int, cap: int) -> bytes:
    """At most *cap* bytes from *fd*; more than that is refused."""
    chunks, total = [], 0
    while total <= cap:
        chunk = os.read(fd, min(CHUNK, cap + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > cap:
        raise Refused(f"file exceeds {cap} bytes")
    return b"".join(chunks)


def make_unique_dir(root_fd: int, prefix: str) -> str:
    for _ in range(100):
        suffix = "".join(secrets.choice(_TEMP_CHARS) for _ in range(_TEMP_LEN))
        name = prefix + suffix
        try:
            os.mkdir(name, 0o700, dir_fd=root_fd)
        except FileExistsError:
            continue
        return name
    raise HelperError(f"no free workdir name for prefix {prefix!r}")


def free_bytes(fd: int) -> int:
    info = os.fstatvfs(fd)
    return info.f_bavail * info.f_frsize


# ── mkwd / put / read-reply / tail-log / rmwd ────────────────────────────────


def mkwd(root: str, prefix: str) -> str:
    """Create ``<root>/<prefix>XXXXXXXX`` with its five subdirectories."""
    root = check_root(root)
    if not PREFIX_RE.fullmatch(prefix):
        raise Refused(f"workdir prefix {prefix!r} is not [A-Za-z0-9_-]")
    with contextlib.suppress(FileExistsError):
        os.mkdir(root, 0o700)
    root_fd = open_root(root)
    try:
        name = make_unique_dir(root_fd, prefix)
        wd_fd = _open_dir(root_fd, name)
    finally:
        os.close(root_fd)
    try:
        for sub in WORKDIR_DIRS:
            os.mkdir(sub, 0o700, dir_fd=wd_fd)
    finally:
        os.close(wd_fd)
    return os.path.join(root, name)


def put(root: str, workdir: str, name: str, source) -> int:
    """Write *source* to ``<wd>/<name>`` (a new file; nothing is replaced)."""
    cap = PUT_CAPS.get(name)
    if cap is None:
        raise Refused(f"{name!r} is not a file the server writes")
    wd_fd = open_workdir(root, workdir)
    try:
        try:
            fd = os.open(name, _CREATE_FLAGS, 0o600, dir_fd=wd_fd)
        except FileExistsError as exc:
            raise Refused(f"{name} exists already") from exc
        try:
            written = _copy_capped(source, fd, cap)
        except HelperError:
            os.unlink(name, dir_fd=wd_fd)
            raise
        finally:
            os.close(fd)
    finally:
        os.close(wd_fd)
    return written


def _copy_capped(source, fd: int, cap: int) -> int:
    total = 0
    while True:
        chunk = source.read(CHUNK)
        if not chunk:
            return total
        total += len(chunk)
        if total > cap:
            raise Refused(f"input exceeds {cap} bytes")
        _write_all(fd, chunk)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def read_reply(root: str, workdir: str, cap: int) -> bytes:
    if not 0 < cap <= MAX_REPLY_CAP:
        raise Refused(f"reply cap {cap} is outside 1..{MAX_REPLY_CAP}")
    wd_fd = open_workdir(root, workdir)
    try:
        with step_owned("reply/"):
            dir_fd = open_path(wd_fd, REPLY_PATH[:-1])
    finally:
        os.close(wd_fd)
    try:
        with step_owned("reply/output.json"):
            fd, _info = open_plain(dir_fd, REPLY_PATH[-1])
    finally:
        os.close(dir_fd)
    try:
        return read_capped(fd, cap)
    finally:
        os.close(fd)


def tail_log(root: str, workdir: str, nbytes: int) -> bytes:
    if not 0 < nbytes <= MAX_TAIL_BYTES:
        raise Refused(f"tail size {nbytes} is outside 1..{MAX_TAIL_BYTES}")
    wd_fd = open_workdir(root, workdir)
    try:
        dir_fd = open_path(wd_fd, LOG_PATH[:-1])
    finally:
        os.close(wd_fd)
    try:
        fd, info = open_plain(dir_fd, LOG_PATH[-1])
    finally:
        os.close(dir_fd)
    try:
        os.lseek(fd, max(0, info.st_size - nbytes), os.SEEK_SET)
        return read_capped(fd, nbytes)
    finally:
        os.close(fd)


def rmwd(root: str, workdir: str) -> bool:
    """Remove a workdir; False when it was already gone."""
    root = check_root(root)
    name = workdir_name(root, workdir)
    root_fd = open_root(root)
    try:
        try:
            info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(info.st_mode):
            raise Refused(f"{workdir} is not a directory")
        path = os.path.join(root, name)
        try:
            shutil.rmtree(path)
        except Exception:  # noqa: BLE001 — RecursionError too (python3.9 recurses per level)
            # The step shaped this tree: directories it made unreadable, a
            # tree deeper than Python recurses, more subdirectories than this
            # process may hold open. GNU fts has none of these limits and
            # never follows a link (chmod -R skips links it meets).
            _force_remove(path)
    finally:
        os.close(root_fd)
    return True


def _force_remove(path: str) -> None:
    for argv in (
        ["chmod", "-R", "u+rwX", "--", path],
        ["rm", "-rf", "--one-file-system", "--", path],
    ):
        proc = _slurm(argv, timeout=REMOVE_TIMEOUT)
    if os.path.lexists(path):
        raise HelperError(f"{path} could not be removed: {proc.stderr.strip()[-300:]}")


def _dir_entries(fd: int) -> list[str]:
    with os.scandir(fd) as it:
        return sorted(entry.name for entry in it)


# ── stage-in ─────────────────────────────────────────────────────────────────


def _clean_parts(name: str) -> list[str]:
    """Relative path segments of a member or file name; ``..``, absolute
    names, control characters and over-long names are refused."""
    if name.startswith("/") or _CONTROL_RE.search(name):
        raise Refused(f"name {name!r} is absolute or has control characters")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise Refused(f"name {name!r} leaves its directory")
    sizes = [len(part.encode("utf-8", "surrogateescape")) for part in parts]
    if max(sizes, default=0) > MAX_NAME_BYTES or sum(sizes) + len(sizes) > MAX_PATH_BYTES:
        raise Refused(f"name {name[:80]!r} is too long")
    return parts


def stage_member_parts(name: str) -> tuple[str, list[str]]:
    parts = _clean_parts(name)
    if not parts or parts[0] not in STAGE_TOPS:
        raise Refused(f"member {name!r} is outside {' and '.join(STAGE_TOPS)}")
    return parts[0], parts[1:]


def _is_plain_member(member: tarfile.TarInfo) -> bool:
    return member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None


def make_dirs(base_fd: int, parts: list[str]) -> int:
    """Descriptor of *parts* below *base_fd*, creating directories 0700."""
    fd = os.dup(base_fd)
    for part in parts:
        try:
            with contextlib.suppress(FileExistsError):
                os.mkdir(part, 0o700, dir_fd=fd)
            nxt = _open_dir(fd, part)
        finally:
            os.close(fd)
        fd = nxt
    return fd


def _extract_file(dir_fd: int, name: str, source, size: int) -> None:
    try:
        fd = os.open(name, _CREATE_FLAGS, 0o600, dir_fd=dir_fd)
    except FileExistsError as exc:
        raise Refused(f"member {name!r} appears twice or collides") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise Refused(f"member {name!r} collides with a link") from exc
        raise
    try:
        written = _copy_capped(source, fd, size)
    finally:
        os.close(fd)
    if written != size:
        raise Refused(f"member {name!r} is shorter than its header says")


class _StageCounter:
    def __init__(self, max_files: int, max_bytes: int) -> None:
        self.max_files, self.max_bytes = max_files, max_bytes
        self.files = self.bytes = 0

    def add(self, member: tarfile.TarInfo) -> None:
        self.files += 1
        self.bytes += member.size
        if self.files > self.max_files:
            raise Refused(f"stage-in carries more than {self.max_files} files")
        if self.bytes > self.max_bytes:
            raise Refused(f"stage-in carries more than {self.max_bytes} bytes")


def _stage_member(tar, member, tops: dict[str, int], counter: _StageCounter) -> None:
    top, parts = stage_member_parts(member.name)
    if member.isdir():
        os.close(make_dirs(tops[top], parts))
        return
    if not _is_plain_member(member) or not parts:
        raise Refused(f"member {member.name!r} is not a regular file")
    counter.add(member)
    dir_fd = make_dirs(tops[top], parts[:-1])
    try:
        _extract_file(dir_fd, parts[-1], tar.extractfile(member), member.size)
    finally:
        os.close(dir_fd)


def stage_in(root: str, workdir: str, source, max_files: int, max_bytes: int) -> dict:
    """Extract a tar stream into ``<wd>/in`` and ``<wd>/src``."""
    wd_fd = open_workdir(root, workdir)
    tops: dict[str, int] = {}
    try:
        for top in STAGE_TOPS:
            tops[top] = _open_dir(wd_fd, top)
        counter = _StageCounter(max_files, max_bytes)
        try:
            with tarfile.open(fileobj=source, mode="r|") as tar:
                for member in tar:
                    _stage_member(tar, member, tops, counter)
        except (tarfile.TarError, EOFError) as exc:
            raise Refused(f"stage-in stream is not a valid tar: {exc}") from exc
        return {"files": counter.files, "bytes": counter.bytes, "free_bytes": free_bytes(wd_fd)}
    finally:
        for fd in tops.values():
            os.close(fd)
        os.close(wd_fd)


# ── collect-out ──────────────────────────────────────────────────────────────


class _OutScan:
    """What ``out/`` holds, checked before one byte of the stream is sent."""

    def __init__(self, max_files: int, max_bytes: int, max_file_bytes: int) -> None:
        self.caps = (max_files, max_bytes, max_file_bytes)
        self.files: list[tuple[str, int]] = []
        self.dirs = 0
        self.bytes = 0

    def add_dir(self) -> None:
        self.dirs += 1
        if self.dirs > self.caps[0]:
            raise Refused(f"out/ holds more than {self.caps[0]} directories")

    def add_file(self, rel: str, size: int) -> None:
        max_files, max_bytes, max_file_bytes = self.caps
        self.bytes += size
        self.files.append((rel, size))
        if len(self.files) > max_files:
            raise Refused(f"out/ holds more than {max_files} files")
        if size > max_file_bytes:
            raise Refused(f"out/{rel} is {size} bytes (cap {max_file_bytes})")
        if self.bytes > max_bytes:
            raise Refused(f"out/ holds more than {max_bytes} bytes")


def _entry_rel(parts: list[str], name: str) -> str:
    try:
        name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise Refused(f"out/ entry {name!r} is not a UTF-8 name") from exc
    rel = "/".join([*parts, name])
    _clean_parts(rel)
    return rel


def _check_readable(rel: str, info: os.stat_result, need: int) -> None:
    """Refuse before one byte is streamed what the step made unreadable to
    its own uid (*need*: the owner bits the collect needs); under keep-id
    everything the step writes is this account's."""
    if info.st_uid != os.geteuid():
        raise Refused(f"out/{rel} is not this account's (uid {info.st_uid})")
    if info.st_mode & need != need:
        raise Refused(
            f"out/{rel} is not readable: the step hid it (mode {info.st_mode & 0o7777:o})"
        )


def _scan_entry(fd: int, parts: list[str], name: str, scan: _OutScan, stack: list) -> None:
    rel = _entry_rel(parts, name)
    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    if stat.S_ISDIR(info.st_mode):
        _check_readable(rel, info, stat.S_IRUSR | stat.S_IXUSR)
        scan.add_dir()
        stack.append([*parts, name])
    elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        _check_readable(rel, info, stat.S_IRUSR)
        scan.add_file(rel, info.st_size)
    else:
        raise Refused(f"out/{rel} is not a regular, singly-linked file")


def scan_out(out_fd: int, max_files: int, max_bytes: int, max_file_bytes: int) -> _OutScan:
    scan = _OutScan(max_files, max_bytes, max_file_bytes)
    stack: list[list[str]] = [[]]
    while stack:
        parts = stack.pop()
        fd = open_path(out_fd, parts)
        try:
            for name in _dir_entries(fd):
                _scan_entry(fd, parts, name, scan, stack)
        finally:
            os.close(fd)
    scan.files.sort()
    return scan


def _add_out_file(tar: tarfile.TarFile, out_fd: int, rel: str, size: int) -> None:
    parts = rel.split("/")
    dir_fd = open_path(out_fd, parts[:-1])
    try:
        fd, info = open_plain(dir_fd, parts[-1])
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "rb") as handle:
        if info.st_size != size:
            raise Refused(f"out/{rel} changed while it was collected")
        member = tarfile.TarInfo(rel)
        member.size, member.mode, member.mtime = size, 0o600, 0
        tar.addfile(member, handle)


def collect_out(root, workdir, sink, max_files, max_bytes, max_file_bytes) -> dict:
    """Stream ``<wd>/out`` as a tar of its regular files."""
    wd_fd = open_workdir(root, workdir)
    try:
        with step_owned("out/"):
            out_fd = _open_dir(wd_fd, "out")
    finally:
        os.close(wd_fd)
    try:
        with step_owned("out/"):
            scan = scan_out(out_fd, max_files, max_bytes, max_file_bytes)
            with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                for rel, size in scan.files:
                    _add_out_file(tar, out_fd, rel, size)
    finally:
        os.close(out_fd)
    return {"files": len(scan.files), "bytes": scan.bytes}


# ── Slurm ────────────────────────────────────────────────────────────────────


def _slurm(
    argv: list[str],
    cwd: str | None = None,
    timeout: int = SLURM_TIMEOUT,
    script: str | None = None,
) -> subprocess.CompletedProcess:
    """Run a Slurm CLI; ``script`` is its stdin (none: /dev/null)."""
    stdin = {"stdin": subprocess.DEVNULL} if script is None else {"input": script}
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            **stdin,
        )
    except subprocess.TimeoutExpired as exc:  # a hung controller: Slurm down
        return subprocess.CompletedProcess(argv, 124, "", str(exc))
    except (OSError, subprocess.SubprocessError) as exc:  # no such binary
        return subprocess.CompletedProcess(argv, 127, "", str(exc))


def _listing_failure(tool: str, proc: subprocess.CompletedProcess) -> HelperError:
    """Slurm did not answer (the server rides that out) — unless the tool
    itself is missing, which waiting never fixes."""
    detail = f"{tool} failed (rc={proc.returncode}): {proc.stderr.strip()[-300:]}"
    return HelperError(detail) if proc.returncode == 127 else SchedulerUnavailable(detail)


def _check_job_id(job_id: str) -> str:
    if not JOB_ID_RE.fullmatch(job_id):
        raise Refused(f"{job_id!r} is not a Slurm job id")
    return job_id


def _first_state(text: str) -> str:
    lines = (text or "").strip().splitlines()
    token = lines[0].split()[0].upper() if lines and lines[0].split() else ""
    return token if STATE_RE.fullmatch(token) else ""


def submit(root: str, workdir: str) -> str:
    """``sbatch --parsable --chdir=<workdir>``. Slurm keeps an absolute
    ``--chdir`` as given, so the WorkDir ``find-jobs`` reports is the path the
    server named even when the root sits behind a symlink (without it Slurm
    records ``getcwd()``, the physical path)."""
    wd_fd = open_workdir(root, workdir)
    try:
        fd, _info = open_plain(wd_fd, "job.sbatch")
        os.close(fd)
    finally:
        os.close(wd_fd)
    root = check_root(root)
    path = os.path.join(root, workdir_name(root, workdir))
    proc = _slurm(
        ["sbatch", "--parsable", f"--chdir={path}", os.path.join(path, "job.sbatch")],
        cwd=path,
    )
    if proc.returncode != 0:
        raise HelperError(f"sbatch failed (rc={proc.returncode}): {proc.stderr.strip()[-500:]}")
    first = (proc.stdout or "").strip().splitlines()
    job_id = first[0].split(";")[0].strip() if first else ""
    if not JOB_ID_RE.fullmatch(job_id):
        raise HelperError(f"sbatch printed no job id: {(proc.stdout or '').strip()[-200:]}")
    return job_id


def test_only(source) -> str:
    """``sbatch --test-only`` of the job script on stdin (capped as a
    ``job.sbatch`` put): when Slurm would start it, on which partition. It
    submits nothing and runs nothing, so the script needs no workdir; the
    server probes each candidate partition with that partition's own script
    and submits the real one to ONE of them (ADR-109 D-3)."""
    cap = PUT_CAPS["job.sbatch"]
    raw = source.read(cap + 1)
    if len(raw) > cap:
        raise Refused(f"input exceeds {cap} bytes")
    script = raw.decode("utf-8", "replace")
    proc = _slurm(["sbatch", "--test-only"], cwd="/", script=script)
    answer = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()
    if proc.returncode != 0:
        raise HelperError(f"sbatch --test-only failed (rc={proc.returncode}): {answer[-500:]}")
    return answer[-1000:]


def status(job_id: str) -> str:
    """squeue's state while the job is queued or running, else sacct's."""
    _check_job_id(job_id)
    queued = _slurm(["squeue", "-h", "-j", job_id, "-o", "%T"])
    state = _first_state(queued.stdout) if queued.returncode == 0 else ""
    if state:
        return state
    final = _slurm(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "State"])
    if final.returncode != 0:
        raise HelperError(f"sacct failed (rc={final.returncode}): {final.stderr.strip()[-300:]}")
    return _first_state(final.stdout) or "UNKNOWN"


def cancel(job_id: str) -> None:
    proc = _slurm(["scancel", _check_job_id(job_id)])
    if proc.returncode != 0:
        raise HelperError(f"scancel failed (rc={proc.returncode}): {proc.stderr.strip()[-300:]}")


def _comment(raw: str) -> str:
    raw = raw.strip()
    if not raw or raw == "(null)":
        return NO_COMMENT
    return raw if COMMENT_RE.fullmatch(raw) else ODD_COMMENT


def _job_workdir(workdir: str, root: str | None) -> str:
    """*workdir* as ``<root>/<name>`` when its parent resolves to *root*
    (Slurm may record the physical path of a symlinked root)."""
    workdir = workdir.strip()
    if root is None or not workdir.startswith("/"):
        return workdir
    parent, name = os.path.split(workdir.rstrip("/"))
    if name and os.path.realpath(parent) == os.path.realpath(root):
        return os.path.join(root, name)
    return workdir


def _job_rows(text: str, name: str, root: str | None) -> dict[str, tuple[str, str, str]]:
    rows: dict[str, tuple[str, str, str]] = {}
    for line in (text or "").splitlines():
        fields = line.strip().split("|")
        if len(fields) != 5 or not JOB_ID_RE.fullmatch(fields[0]) or fields[2] != name:
            continue
        state = _first_state(fields[1]) or "UNKNOWN"
        rows[fields[0]] = (state, _comment(fields[4]), _job_workdir(fields[3], root))
    return rows


def find_jobs(name: str, root: str | None = None) -> list[str]:
    """``job_id state name comment workdir`` of this account's jobs named
    *name* (``-`` for no comment: sacct keeps none unless Slurm stores job
    comments). With *root*, a workdir under it is reported as
    ``<root>/<name>``."""
    if not JOB_NAME_RE.fullmatch(name):
        raise Refused(f"{name!r} is not a step job name")
    root = check_root(root) if root is not None else None
    queued = _slurm(["squeue", "--me", "-h", f"--name={name}", "-o", "%i|%T|%j|%Z|%k"])
    if queued.returncode != 0:
        raise _listing_failure("squeue", queued)
    finished = _slurm(
        [
            "sacct",
            "-n",
            "-X",
            "-P",
            f"--name={name}",
            "-S",
            "now-7days",
            "-o",
            "JobID,State,JobName,WorkDir,Comment",
        ]
    )
    # A partial list would hide a COMPLETED job whose kept workdir holds the
    # only copy of its outputs: the server would then run the step again.
    if finished.returncode != 0:
        raise _listing_failure("sacct", finished)
    rows = _job_rows(finished.stdout, name, root)
    rows.update(_job_rows(queued.stdout, name, root))
    return [
        f"{job} {state} {name} {comment} {wd}" for job, (state, comment, wd) in sorted(rows.items())
    ]


# ── sweep ────────────────────────────────────────────────────────────────────


def _live_workdirs(root: str) -> set[str]:
    """Workdirs of this account's queued or running jobs (any name)."""
    proc = _slurm(["squeue", "--me", "-h", "-o", "%i|%T|%j|%Z|%k"])
    if proc.returncode != 0:
        raise _listing_failure("squeue", proc)
    live = set()
    for line in proc.stdout.splitlines():
        fields = line.strip().split("|")
        if len(fields) == 5 and JOB_ID_RE.fullmatch(fields[0]):
            live.add(_job_workdir(fields[3], root))
    return live


def _last_active(root_fd: int, name: str) -> float:
    newest = 0.0
    for parts in _ACTIVITY_PATHS:
        try:
            info = os.stat(os.path.join(name, *parts), dir_fd=root_fd, follow_symlinks=False)
        except OSError:
            continue
        newest = max(newest, info.st_mtime)
    return newest


def _is_stale(root_fd: int, root: str, name: str, live: set[str], cutoff: float) -> bool:
    if not WORKDIR_NAME_RE.fullmatch(name) or os.path.join(root, name) in live:
        return False
    try:
        info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and _last_active(root_fd, name) < cutoff


def sweep(root: str, older_than: int) -> dict:
    """Remove the workdirs no queued or running job uses that have been idle
    for *older_than* seconds: a server that died between ``mkwd`` and
    ``submit``, or before it removed a finished job's workdir, leaves them
    on a filesystem without quota."""
    if older_than < MIN_SWEEP_AGE:
        raise Refused(f"sweep age {older_than}s is under {MIN_SWEEP_AGE}s")
    root = check_root(root)
    root_fd = open_root(root)
    try:
        live = _live_workdirs(root)
        cutoff = time.time() - older_than
        stale = [n for n in _dir_entries(root_fd) if _is_stale(root_fd, root, n, live, cutoff)]
    finally:
        os.close(root_fd)
    removed, failed = [], []
    for name in stale:
        try:
            rmwd(root, os.path.join(root, name))
            removed.append(name)
        except (HelperError, OSError):
            failed.append(name)
    return {"removed": removed, "failed": failed, "live": len(live)}


# ── survey ───────────────────────────────────────────────────────────────────


class _SurveyTally:
    """Rows that did not parse and parts that could not be measured."""

    def __init__(self) -> None:
        self.dropped_rows = 0
        self.errors: set[str] = set()


def _survey_text(raw: bytes) -> str:
    """*raw* as capped text. A byte outside ASCII becomes U+FFFD, which no
    field charset admits; a line the cap cuts is left out (the mount table
    is read this way; a command over the cap fails in ``_survey_run``)."""
    if len(raw) > MAX_SURVEY_OUTPUT:
        raw = raw[:MAX_SURVEY_OUTPUT]
        raw = raw[: raw.rfind(b"\n") + 1]
    return raw.decode("ascii", "replace")


def _drain(key: selectors.SelectorKey, selector: selectors.BaseSelector) -> bool:
    """Read what one stream has ready into its buffer, never past one byte
    over the cap; False when the stream then holds more than the cap."""
    buffer = key.data
    data = os.read(key.fd, min(CHUNK, MAX_SURVEY_OUTPUT + 1 - len(buffer)))
    if not data:
        selector.unregister(key.fileobj)
    buffer += data
    return len(buffer) <= MAX_SURVEY_OUTPUT


def _read_capped(proc: subprocess.Popen, deadline: float) -> tuple[bytes, bytes] | None:
    """stdout and stderr of *proc* up to their end; None when a stream holds
    more than ``MAX_SURVEY_OUTPUT`` or the deadline passes first. The helper
    holds at most the cap plus one byte of each stream: a command that
    prints without end fills its pipe and waits there."""
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, out)
        selector.register(proc.stderr, selectors.EVENT_READ, err)
        while selector.get_map():
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            if not all(_drain(key, selector) for key, _events in selector.select(left)):
                return None
    return bytes(out), bytes(err)


def _survey_wait(proc: subprocess.Popen, deadline: float) -> int | None:
    """Return code of *proc*; None when it does not end by the deadline."""
    try:
        return proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return None


def _kill_group(proc: subprocess.Popen) -> None:
    """End the command and every process it started: they share the process
    group the command leads, so none stays behind on the login node."""
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.kill()
    proc.wait()


def _survey_run(argv: list[str], timeout: float) -> tuple[int, str, str]:
    """Return code, stdout and stderr of a fixed read-only command (127: it
    did not start, did not end in time, or printed more than
    ``MAX_SURVEY_OUTPUT`` on one stream). The command leads its own session
    and process group, which is what lets ``_kill_group`` end its children."""
    deadline = time.monotonic() + timeout
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            cwd="/",
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError):
        return 127, "", ""
    with proc:
        streams = _read_capped(proc, deadline)
        code = _survey_wait(proc, deadline) if streams is not None else None
        if streams is None or code is None:
            _kill_group(proc)
            return 127, "", ""
    return code, _survey_text(streams[0]), _survey_text(streams[1])


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _survey_blank(raw: str) -> str:
    """*raw* stripped; Slurm's words for "no value" become the empty text."""
    value = raw.strip()
    return "" if value.lower() in _NO_VALUE else value


def _survey_scheduler(tally: _SurveyTally) -> dict:
    code, out, _err = _survey_run(["sinfo", "--version"], SURVEY_SLURM_TIMEOUT)
    if code != 0:
        raise HelperError(f"sinfo --version failed (rc={code})")
    words = _first_line(out).split()
    version = words[1] if len(words) == 2 and words[0] in SCHEDULER_WORDS else ""
    if not SCHEDULER_VERSION_RE.fullmatch(version):
        tally.dropped_rows += 1
        version = ""
    return {"kind": "slurm", "version": version}


def _survey_time(raw: str) -> str | None:
    value = _survey_blank(raw)
    if value in ("", "infinite") or SLURM_TIME_RE.fullmatch(value):
        return value
    return None


def _survey_count(raw: str) -> int | None:
    """``64`` or ``64+`` (sinfo marks a minimum over unequal nodes)."""
    value = _survey_blank(raw).removesuffix("+")
    return int(value) if COUNT_RE.fullmatch(value) else None


def _survey_tokens(raw: str, cap: int) -> list[str] | None:
    """The comma-separated tokens of a gres or feature field, sorted, at
    most *cap*; None when one of them is outside the charset."""
    text = _GRES_SOCKETS_RE.sub("", _survey_blank(raw))
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    if not all(SITE_TOKEN_RE.fullmatch(token) for token in tokens):
        return None
    return sorted(tokens)[:cap]


def _partition_row(line: str) -> tuple[dict, dict] | None:
    """One sinfo row as (partition fields, node group); None when a field
    does not pass its check."""
    fields = line.strip().split("|")
    if len(fields) != 9:
        return None
    name, state = fields[0].strip(), fields[1].strip()
    max_time, default_time = _survey_time(fields[2]), _survey_time(fields[3])
    nodes, cpus, memory = (_survey_count(value) for value in fields[4:7])
    gres = _survey_tokens(fields[7], MAX_GRES)
    features = _survey_tokens(fields[8], MAX_FEATURES)
    checked = (max_time, default_time, nodes, cpus, memory, gres, features)
    known = PARTITION_RE.fullmatch(name) and state in PARTITION_STATES
    if not known or any(value is None for value in checked):
        return None
    head = {
        "name": name,
        "available": state == "up",
        "max_time": max_time,
        "default_time": default_time,
    }
    group = {
        "nodes": nodes,
        "cpus": cpus,
        "memory_mb": memory,
        "gres": gres,
        "features": features,
    }
    return head, group


def _add_partition_row(partitions: dict[str, dict], row: tuple[dict, dict] | None) -> bool:
    """Add a row's node group to its partition; False when the row is not
    kept (it did not parse, or a cap is reached)."""
    if row is None:
        return False
    head, group = row
    entry = partitions.get(head["name"])
    if entry is None:
        if len(partitions) >= MAX_PARTITIONS:
            return False
        entry = partitions[head["name"]] = {**head, "node_groups": []}
    if len(entry["node_groups"]) >= MAX_NODE_GROUPS:
        return False
    entry["node_groups"].append(group)
    return True


def _row_order(row: tuple[dict, dict]) -> tuple:
    head, group = row
    sizes = (group["cpus"], group["memory_mb"], group["nodes"])
    return head["name"], group["gres"], group["features"], sizes


def _partition_table(text: str, tally: _SurveyTally) -> list[dict]:
    """sinfo prints one row per node configuration: the rows of a partition
    become its node groups, and its availability and time limits are those
    of its first row. The rows are sorted before the caps apply, so the
    table does not depend on the order sinfo prints them in: partitions by
    name, the node groups of one partition by what they hold."""
    rows = [_partition_row(line) for line in text.splitlines() if line.strip()]
    parsed = sorted((row for row in rows if row is not None), key=_row_order)
    partitions: dict[str, dict] = {}
    kept = sum(_add_partition_row(partitions, row) for row in parsed)
    tally.dropped_rows += len(rows) - kept
    return list(partitions.values())


def _survey_partitions(tally: _SurveyTally) -> list[dict]:
    # No "-a": the record is served to every verified caller, so it holds
    # the partitions the surveying account sees, not the hidden ones or
    # those of groups the account is not in.
    code, out, _err = _survey_run(["sinfo", "-h", "-o", SINFO_FORMAT], SURVEY_SLURM_TIMEOUT)
    if code != 0:
        raise HelperError(f"sinfo failed (rc={code})")
    return _partition_table(out, tally)


def _module_sections(text: str) -> dict[str, list[str]]:
    """The non-empty lines after each marker line, by marker name. What the
    login profile prints before the first marker is left out."""
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(SURVEY_MARK):
            current = sections.setdefault(line[len(SURVEY_MARK) :], [])
        elif current is not None and line:
            current.append(line)
    return sections


def _module_system(version_lines: list[str]) -> str:
    """Lmod answers "Modules based on Lua"; Tcl modules answer "Modules
    Release" (4 and later) or "VERSION=" (3.2)."""
    text = "\n".join(version_lines).lower()
    if "lmod" in text or "based on lua" in text:
        return "lmod"
    if "modules release" in text or re.search(r"^version=", text, re.MULTILINE):
        return "tcl"
    return "unknown"


def _module_names(lines: list[str], tally: _SurveyTally) -> list[str]:
    """Module names of a terse listing: a line ending in ``:`` is a directory
    header, and a default mark or tag after a name is not part of it."""
    names = set()
    for line in lines:
        if line.endswith(":"):
            continue
        name = _MODULE_SUFFIX_RE.sub("", line).rstrip("/")
        if MODULE_RE.fullmatch(name):
            names.add(name)
        else:
            tally.dropped_rows += 1
    return sorted(names)


def _survey_modules(tally: _SurveyTally) -> dict:
    code, out, _err = _survey_run(["bash", "-lc", MODULES_SCRIPT], MODULES_TIMEOUT)
    sections = _module_sections(out) if code == 0 else {}
    if "none" in sections:
        return {"system": "none", "names": [], "dropped": 0}
    if "avail" not in sections:
        raise HelperError(f"the module listing did not run (rc={code})")
    names = _module_names(sections["avail"], tally)
    return {
        "system": _module_system(sections.get("version", [])),
        "names": names[:MAX_MODULES],
        "dropped": max(0, len(names) - MAX_MODULES),
    }


def _tool_version(path: str, deadline: float) -> str:
    """First line of ``<tool> --version``; empty when the tool fails, the
    time for all tools is used up, or the line does not pass the check."""
    left = deadline - time.monotonic()
    if left <= 0:
        return ""
    code, out, err = _survey_run([path, "--version"], min(TOOL_TIMEOUT, left))
    if code != 0:
        return ""
    line = _first_line(out) or _first_line(err)
    return line if TOOL_VERSION_RE.fullmatch(line) else ""


def _survey_tools() -> list[dict]:
    """The tools of ``SURVEY_TOOLS`` found on PATH, sorted by name: where a
    tool lives is used to run it and is not reported."""
    deadline = time.monotonic() + TOOLS_BUDGET
    found = []
    for name, kind in sorted(SURVEY_TOOLS)[:MAX_TOOLS]:
        path = shutil.which(name)
        if path:
            found.append({"name": name, "kind": kind, "version": _tool_version(path, deadline)})
    return found


def _is_under(path: str, mount: str) -> bool:
    return path == mount or path.startswith(mount.rstrip("/") + "/")


def _fs_type(path: str) -> str:
    """Filesystem type of the longest mount point holding *path* (the later
    row wins among equals: it is mounted over the earlier one)."""
    try:
        with open(PROC_MOUNTS, "rb") as handle:
            rows = _survey_text(handle.read(MAX_SURVEY_OUTPUT + 1)).splitlines()
    except OSError:
        return "unknown"
    best, kind = "", ""
    for row in rows:
        fields = row.split()
        if len(fields) < 3:
            continue
        mount = _MOUNT_ESCAPE_RE.sub(lambda found: chr(int(found.group(1), 8)), fields[1])
        if _is_under(path, mount) and len(mount) >= len(best):
            best, kind = mount, fields[2]
    return kind if FS_TYPE_RE.fullmatch(kind) else "unknown"


def _survey_filesystems(root: str) -> list[dict]:
    """Size and type of the filesystem the workdir root is on. Before the
    first ``mkwd`` the root does not exist: its nearest existing parent is
    on the filesystem the root will be on."""
    path = root
    while not os.path.exists(path):
        path = os.path.dirname(path)
    info = os.statvfs(path)
    return [
        {
            "role": "workdir_root",
            "type": _fs_type(os.path.realpath(path)),
            "total_bytes": info.f_blocks * info.f_frsize,
            "free_bytes": info.f_bavail * info.f_frsize,
        }
    ]


def _survey_part(name: str, measure, empty, tally: _SurveyTally):
    """The part's answer, or *empty* with the part named in ``errors``."""
    try:
        return measure()
    except (HelperError, OSError, ValueError):
        tally.errors.add(name)
        return empty


def _survey_fit(answer: dict, empty: dict, tally: _SurveyTally) -> None:
    """Keep the answer line under ``MAX_SURVEY_ANSWER`` bytes: while it is
    over, the next sized part is emptied and named in ``errors``. The other
    parts have a fixed small bound, so the line always fits afterwards."""
    for name in SURVEY_SIZED_PARTS:
        if len(json.dumps(answer, sort_keys=True)) <= MAX_SURVEY_ANSWER:
            return
        answer[name] = empty[name]
        tally.errors.add(name)


def survey(root: str) -> dict:
    """What the site has, read with fixed commands (ADR-141 D-2): names and
    versions only, every field checked, every list capped. A part that
    cannot be measured is named in ``errors`` and the others still answer.
    Every list is sorted: two surveys of an unchanged site print the same
    line, apart from the free bytes of the filesystem."""
    root = check_root(root)
    tally = _SurveyTally()
    no_scheduler = {"kind": "slurm", "version": ""}
    no_modules = {"system": "unknown", "names": [], "dropped": 0}
    answer = {
        "format": SURVEY_FORMAT,
        "collector": SURVEY_COLLECTOR,
        "scheduler": _survey_part(
            "scheduler", lambda: _survey_scheduler(tally), no_scheduler, tally
        ),
        "partitions": _survey_part("partitions", lambda: _survey_partitions(tally), [], tally),
        "modules": _survey_part("modules", lambda: _survey_modules(tally), no_modules, tally),
        "tools": _survey_part("tools", _survey_tools, [], tally),
        "filesystems": _survey_part("filesystems", lambda: _survey_filesystems(root), [], tally),
    }
    answer["dropped_rows"] = tally.dropped_rows
    answer["errors"] = []
    _survey_fit(answer, {"partitions": [], "modules": no_modules}, tally)
    answer["errors"] = [part for part in SURVEY_PARTS if part in tally.errors]
    return answer


# ── survey-job ───────────────────────────────────────────────────────────────


def _checked_word(value: str, pattern: re.Pattern, what: str) -> str:
    if not pattern.fullmatch(value):
        raise Refused(f"{what} is outside its character set")
    return value


def _checked_number(value: str, low: int, high: int, what: str) -> int:
    if not WHOLE_NUMBER_RE.fullmatch(value) or not low <= int(value) <= high:
        raise Refused(f"{what} is not a whole number in {low}..{high}")
    return int(value)


def _clock_text(seconds: int) -> str:
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _survey_job_gpu(ns: argparse.Namespace) -> str:
    """The GPU request line; empty when the job asks for none."""
    if ns.gres is not None and ns.gpus is not None:
        raise Refused("--gres and --gpus exclude each other")
    if ns.gres is not None:
        return f"#SBATCH --gres={_checked_word(ns.gres, SURVEY_GRES_RE, '--gres')}"
    if ns.gpus is not None:
        return f"#SBATCH --gpus={_checked_number(ns.gpus, *SURVEY_GPUS_RANGE, '--gpus')}"
    return ""


def _survey_job_account(ns: argparse.Namespace) -> str:
    if ns.account is None:
        return ""
    return f"#SBATCH --account={_checked_word(ns.account, SURVEY_ACCOUNT_RE, '--account')}"


def _survey_job_head(ns: argparse.Namespace, path: str) -> str:
    """The ``#SBATCH`` lines, each value checked before it is written. The
    set is the step lane's: no node count, task count, memory or export
    line (some partitions refuse them)."""
    partition = _checked_word(ns.partition, SURVEY_PARTITION_RE, "--partition")
    round_id = _checked_word(ns.round, SURVEY_ROUND_RE, "--round")
    index = _checked_number(ns.index, *SURVEY_INDEX_RANGE, "--index")
    limit = _checked_number(ns.time_limit, *SURVEY_TIME_LIMIT_RANGE, "--time-limit")
    deadline = _checked_number(ns.deadline, limit, SURVEY_MAX_DEADLINE, "--deadline")
    cpus = _checked_number(ns.cpus, *SURVEY_CPUS_RANGE, "--cpus")
    lines = [
        "#!/bin/sh",
        f"#SBATCH --job-name=umrs-checkup-{round_id}-{index}",
        f"#SBATCH --comment=umrs-checkup:{round_id}",
        "#SBATCH --no-requeue",
        f"#SBATCH --time={_clock_text(limit)}",
        f"#SBATCH --partition={partition}",
        _survey_job_account(ns),
        f"#SBATCH --cpus-per-task={cpus}",
        _survey_job_gpu(ns),
        "#SBATCH --exclusive" if ns.exclusive else "",
        f"#SBATCH --deadline=now+{deadline}",
        f"#SBATCH --output={path}/log/slurm.out",
        f"#SBATCH --error={path}/log/slurm.err",
    ]
    return "".join(f"{line}\n" for line in lines if line)


def _collector_bytes() -> bytes:
    """The collector file beside this helper: a regular, singly-linked file
    (no link is followed) of at most ``MAX_COLLECTOR_BYTES``."""
    here = os.path.dirname(os.path.realpath(__file__))
    dir_fd = _open_dir(None, here)
    try:
        fd, _info = open_plain(dir_fd, SURVEY_JOB_COLLECTOR)
    finally:
        os.close(dir_fd)
    try:
        return read_capped(fd, MAX_COLLECTOR_BYTES)
    finally:
        os.close(fd)


def _collector_text() -> str:
    """The collector's text as it goes into the job script: ASCII, without a
    NUL, and without a line that would end the script's here-document early.
    A collector that is missing or is anything else is a failure of this
    installation, not a refusal of what the caller sent."""
    try:
        text = _collector_bytes().decode("ascii")
    except (Refused, Absent, UnicodeDecodeError) as exc:
        raise HelperError(f"the collector {SURVEY_JOB_COLLECTOR} is not usable: {exc}") from exc
    if not text.strip() or "\x00" in text or SURVEY_JOB_TERMINATOR in text.split("\n"):
        raise HelperError(f"the collector {SURVEY_JOB_COLLECTOR} is not usable as a job body")
    return text if text.endswith("\n") else text + "\n"


def survey_job(ns: argparse.Namespace) -> None:
    """Write ``<workdir>/job.sbatch`` of the compute-node survey: a new
    private file; an existing one is refused."""
    root = check_root(ns.root)
    path = os.path.join(root, workdir_name(root, ns.workdir))
    if not SURVEY_WORKDIR_RE.fullmatch(path):
        raise Refused("the workdir path is outside the character set of a job script line")
    head = _survey_job_head(ns, path)
    wd_fd = open_workdir(root, ns.workdir)
    try:
        script = f"{head}{SURVEY_JOB_BODY}{_collector_text()}{SURVEY_JOB_TERMINATOR}\n"
        try:
            fd = os.open("job.sbatch", _CREATE_FLAGS, 0o600, dir_fd=wd_fd)
        except FileExistsError as exc:
            raise Refused("job.sbatch exists already") from exc
        try:
            _write_all(fd, script.encode("ascii"))
        finally:
            os.close(fd)
    finally:
        os.close(wd_fd)


# ── command line ─────────────────────────────────────────────────────────────


def _verb_options(sub: argparse.ArgumentParser, verb: str) -> None:
    if verb in ("stage-in", "collect-out"):
        sub.add_argument("--max-files", type=int, required=True)
        sub.add_argument("--max-bytes", type=int, required=True)
    if verb == "collect-out":
        sub.add_argument("--max-file-bytes", type=int, required=True)
    if verb == "find-jobs":
        sub.add_argument("--root", default=None)
    if verb == "sweep":
        sub.add_argument("--older-than", type=int, required=True)
    if verb == "survey-job":
        _survey_job_options(sub)


def _survey_job_options(sub: argparse.ArgumentParser) -> None:
    """Every value is taken as text and checked by the verb, so a value
    outside its rule is a refusal and not a usage error."""
    for name in ("partition", "round", "index", "time-limit", "deadline", "cpus"):
        sub.add_argument(f"--{name}", required=True)
    for name in ("account", "gres", "gpus"):
        sub.add_argument(f"--{name}", default=None)
    sub.add_argument("--exclusive", action="store_true")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="umrs_step_helper.py")
    verbs = parser.add_subparsers(dest="verb", required=True)
    for verb, args in (
        ("mkwd", ("root", "prefix")),
        ("stage-in", ("root", "workdir")),
        ("put", ("root", "workdir", "name")),
        ("read-reply", ("root", "workdir", "cap")),
        ("collect-out", ("root", "workdir")),
        ("tail-log", ("root", "workdir", "nbytes")),
        ("rmwd", ("root", "workdir")),
        ("submit", ("root", "workdir")),
        ("test-only", ()),
        ("status", ("job_id",)),
        ("cancel", ("job_id",)),
        ("find-jobs", ("name",)),
        ("sweep", ("root",)),
        ("survey", ("root",)),
        ("survey-job", ("root", "workdir")),
    ):
        sub = verbs.add_parser(verb, allow_abbrev=verb != "survey-job")
        for arg in args:
            sub.add_argument(arg, type=int if arg in ("cap", "nbytes") else str)
        _verb_options(sub, verb)
    return parser


def _emit_bytes(data: bytes) -> None:
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _emit_line(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _run_io_verb(ns: argparse.Namespace) -> int:
    if ns.verb == "stage-in":
        summary = stage_in(ns.root, ns.workdir, sys.stdin.buffer, ns.max_files, ns.max_bytes)
        _emit_line(json.dumps(summary, sort_keys=True))
    elif ns.verb == "collect-out":
        summary = collect_out(
            ns.root,
            ns.workdir,
            sys.stdout.buffer,
            ns.max_files,
            ns.max_bytes,
            ns.max_file_bytes,
        )
        sys.stdout.buffer.flush()
        sys.stderr.write(json.dumps(summary, sort_keys=True) + "\n")
    elif ns.verb == "put":
        put(ns.root, ns.workdir, ns.name, sys.stdin.buffer)
    elif ns.verb == "read-reply":
        _emit_bytes(read_reply(ns.root, ns.workdir, ns.cap))
    else:
        _emit_bytes(tail_log(ns.root, ns.workdir, ns.nbytes))
    return 0


def _run_verb(ns: argparse.Namespace) -> int:
    if ns.verb in ("stage-in", "collect-out", "put", "read-reply", "tail-log"):
        return _run_io_verb(ns)
    if ns.verb == "find-jobs":
        for row in find_jobs(ns.name, ns.root):
            _emit_line(row)
        return 0
    verbs = {
        "mkwd": lambda: _emit_line(mkwd(ns.root, ns.prefix)),
        "rmwd": lambda: rmwd(ns.root, ns.workdir),
        "submit": lambda: _emit_line(submit(ns.root, ns.workdir)),
        "test-only": lambda: _emit_line(test_only(sys.stdin.buffer)),
        "status": lambda: _emit_line(status(ns.job_id)),
        "cancel": lambda: cancel(ns.job_id),
        "sweep": lambda: _emit_line(json.dumps(sweep(ns.root, ns.older_than), sort_keys=True)),
        "survey": lambda: _emit_line(json.dumps(survey(ns.root), sort_keys=True)),
        "survey-job": lambda: survey_job(ns),
    }
    verbs[ns.verb]()
    return 0


def _fail(code: int, kind: str, detail: str) -> int:
    sys.stderr.write(json.dumps({"error": kind, "detail": detail}) + "\n")
    return code


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)
    ns = _parser().parse_args(argv)
    try:
        return _run_verb(ns)
    except HelperError as exc:
        return _fail(exc.code, exc.kind, exc.detail)
    except OSError as exc:
        return _fail(EXIT_FAILED, "failed", str(exc))


if __name__ == "__main__":
    sys.exit(main())
