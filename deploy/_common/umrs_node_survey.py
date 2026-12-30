"""Compute-node survey of the site check-up (ADR-141 D-2).

The login-node helper's ``survey-job`` verb writes this file's text into a
job script; the job runs it on ONE node of a partition as
``python3 -I -`` with the job's workdir as its current directory. It takes
no argument and no input, and writes one file, ``reply/output.json``: one
JSON line that says what the node has.

The answer holds names, versions and counts only. It never holds a host
name, a path, a mount point, an environment value, a serial number, a UUID
or GUID, a MAC or IP address, a PCI bus position, a device or interface
name, or a user name: the files and the command columns that carry them are
not read. Every text field is checked against its own character set, every
list is capped, every command is a fixed argv with a time and an output
limit.

The ``isolation`` part says whether a new user and mount namespace can be
made on the node in which the account's home directory is covered: each of
two tools is run once with a fixed argv and only its exit code is read, so
the part holds two booleans and nothing a tool printed. What is mounted
lives in the namespace of the probe's own process and ends with it: nothing
is written on the node.

A part that cannot be measured is named in ``errors`` and the others still
answer; the exit code is non-zero only when the reply cannot be written.
Standard library only; Python >= 3.6.
"""

import json
import os
import pwd
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time

FORMAT = 1
COLLECTOR = "slurm-node/2"
PARTS = ("cpu", "memory", "gpus", "interconnect", "scratch", "isolation")

# Every location read, so that a test points each at a temporary tree.
PROC_CPUINFO = "/proc/cpuinfo"
PROC_MEMINFO = "/proc/meminfo"
PROC_MOUNTS = "/proc/mounts"
PROC_NVIDIA_VERSION = "/proc/driver/nvidia/version"
PROC_NVIDIA_GPUS = "/proc/driver/nvidia/gpus"
SYS_CPU = "/sys/devices/system/cpu"
SYS_DRM = "/sys/class/drm"
SYS_AMDGPU_VERSION = "/sys/module/amdgpu/version"
SYS_INFINIBAND = "/sys/class/infiniband"
SYS_NET = "/sys/class/net"
SCRATCH_PATH = "/tmp"
REPLY_DIR = "reply"
REPLY_NAME = "output.json"

#: Where a tool is looked for after PATH. Where it lives is never reported.
TOOL_DIRS = ("/usr/bin", "/usr/sbin", "/usr/local/bin", "/usr/local/nvidia/bin")
#: Seconds one command may take, and all commands together.
COMMAND_TIMEOUT = 20.0
COMMANDS_BUDGET = 60.0
#: The most one stream of a command may hold.
MAX_OUTPUT = 256 * 1024
#: The most that is read of one file.
MAX_FILE = 4 * 1024 * 1024
#: The most the reply line may hold, its newline included.
MAX_ANSWER = 60 * 1024
#: What the answer gives up, in this order, while it is over ``MAX_ANSWER``.
SIZED_PARTS = ("gpus", "interconnect")
MAX_ROWS = 16
CHUNK = 64 * 1024

#: The only CPU feature names that are reported. The flags line of the
#: kernel also names the state of its mitigations, which is not reported.
ISA_NAMES = frozenset(
    (
        "sse4_2",
        "avx",
        "avx2",
        "fma",
        "avx512f",
        "avx512dq",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512_bf16",
        "avx512_fp16",
        "avx_vnni",
        "amx_tile",
        "amx_bf16",
        "amx_int8",
        "asimd",
        "sve",
        "sve2",
        "sme",
    )
)
#: Kernel driver of an RDMA device -> the name reported for it. Any other
#: driver reads ``other``; the device's own name is never reported (with
#: persistent naming it encodes the PCI position, as in ``ibp94s0f0``).
RDMA_DRIVERS = {
    "mlx4_core": "mlx4",
    "mlx5_core": "mlx5",
    "hfi1": "hfi1",
    "qib": "qib",
    "bnxt_re": "bnxt_re",
    "irdma": "irdma",
    "i40iw": "i40iw",
    "efa": "efa",
    "rxe": "rxe",
    "siw": "siw",
}
LINK_LAYERS = {"InfiniBand": "infiniband", "Ethernet": "rdma_ethernet"}
#: The link type (ARPHRD_ETHER) of an Ethernet interface in ``/sys/class/net``;
#: IP over InfiniBand reads 32.
ETHERNET_LINK_TYPE = "1"
AMD_VENDOR = "0x1002"
NVIDIA_QUERY = (
    "--query-gpu=name,memory.total,driver_version",
    "--format=csv,noheader,nounits",
)

#: What bubblewrap is asked for, the home directory following ``--tmpfs``
#: and ``PROBE_COMMAND`` ending the argv: a new user namespace (bubblewrap
#: always makes a new mount namespace) that sees the node read-only, with an
#: empty tmpfs over the home directory. No ``--proc`` and no ``--dev``: the
#: command needs neither, and a new ``/proc`` asks for a PID namespace too.
BWRAP_BEFORE_HOME = ("--unshare-user", "--ro-bind", "/", "/", "--tmpfs")
#: The command run inside: it reads nothing, writes nothing and exits 0.
PROBE_COMMAND = "/bin/true"
#: What util-linux ``unshare`` is asked for: a new user namespace in which
#: the account is root, and a new mount namespace.
UNSHARE_ARGS = ("--user", "--map-root-user", "--mount")
#: What ``mount`` is asked for inside it, the home directory ending the
#: argv: an empty tmpfs, without writing ``/etc/mtab`` (``-n``) and without
#: a mount helper (``-i``).
MOUNT_TMPFS_ARGS = ("-n", "-i", "-t", "tmpfs", "tmpfs")
NO_ISOLATION = {"bwrap": False, "unshare": False}

ARCH_RE = re.compile(r"[a-z0-9_]{1,16}")
CPU_MODEL_RE = re.compile(r"[A-Za-z0-9 ()@.,_+-]{0,96}")
GPU_MODEL_RE = re.compile(r"[A-Za-z0-9 ()._+-]{1,64}")
GPU_DRIVER_RE = re.compile(r"[A-Za-z0-9._-]{0,32}")
FS_TYPE_RE = re.compile(r"[a-z0-9_.-]{1,32}")
COUNT_RE = re.compile(r"[0-9]{1,15}")
CPU_DIR_RE = re.compile(r"cpu[0-9]{1,6}")
CARD_DIR_RE = re.compile(r"card[0-9]{1,4}")
TOPOLOGY_ID_RE = re.compile(r"-?[0-9]{1,9}")
PCI_ID_RE = re.compile(r"0x([0-9a-f]{1,8})")
RATE_RE = re.compile(r"\s*([0-9]{1,6})")
NVRM_VERSION_RE = re.compile(r"(?:^|\s)([0-9]{1,6}(?:\.[0-9]{1,6}){1,3})(?:\s|$)")
_MOUNT_ESCAPE_RE = re.compile(r"\\([0-7]{3})")

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


class _Tally:
    """Rows that did not pass their check, parts that could not be measured,
    and the moment after which no further command is started."""

    def __init__(self):
        self.dropped_rows = 0
        self.errors = set()
        self.deadline = time.monotonic() + COMMANDS_BUDGET


# -- bounded reads and commands ------------------------------------------------


def _text(raw, cap):
    """*raw* as text of at most *cap* bytes. A byte outside ASCII becomes
    U+FFFD, which no field character set admits; a line the cap cuts is left
    out."""
    if len(raw) > cap:
        raw = raw[:cap]
        raw = raw[: raw.rfind(b"\n") + 1]
    return raw.decode("ascii", "replace")


def _read(path):
    """The text of a file, capped; None when it cannot be read."""
    try:
        with open(path, "rb") as handle:
            return _text(handle.read(MAX_FILE + 1), MAX_FILE)
    except OSError:
        return None


def _read_word(path):
    """The stripped text of a one-value file; empty when it cannot be read."""
    return (_read(path) or "").strip()


def _names(path):
    """The sorted entry names of a directory; none when it cannot be read."""
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _lines_after(text, key):
    """The stripped values of the ``key : value`` lines of *text*."""
    values = []
    for line in (text or "").splitlines():
        name, colon, value = line.partition(":")
        if colon and name.strip() == key:
            values.append(value.strip())
    return values


def _first_value(text, key):
    """The value of the first ``key : value`` line; None without one."""
    values = _lines_after(text, key)
    return values[0] if values else None


def _drain(key, selector):
    """Read what one stream has ready into its buffer, never past one byte
    over the cap; False when the stream then holds more than the cap."""
    buffer = key.data
    data = os.read(key.fd, min(CHUNK, MAX_OUTPUT + 1 - len(buffer)))
    if not data:
        selector.unregister(key.fileobj)
    buffer += data
    return len(buffer) <= MAX_OUTPUT


def _read_streams(proc, deadline):
    """stdout and stderr of *proc* up to their end; None when a stream holds
    more than ``MAX_OUTPUT`` or the deadline passes first."""
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, out)
        selector.register(proc.stderr, selectors.EVENT_READ, err)
        while selector.get_map():
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            for key, _events in selector.select(left):
                if not _drain(key, selector):
                    return None
    return bytes(out), bytes(err)


def _wait(proc, deadline):
    """Return code of *proc*; None when it does not end by the deadline."""
    try:
        return proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return None


def _kill_group(proc):
    """End the command and every process it started: they share the process
    group the command leads, so none stays behind on the node."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    proc.kill()
    proc.wait()


def _start(argv):
    """The started command, leading its own session and process group (which
    is what lets ``_kill_group`` end its children); None when it does not
    start. ``LC_ALL=C`` keeps the labels of its output in English."""
    try:
        return subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            cwd="/",
            start_new_session=True,
            env=dict(os.environ, LC_ALL="C"),
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _run(argv, tally):
    """Return code and stdout of a fixed read-only command (127: it did not
    start, did not end in time, printed more than ``MAX_OUTPUT`` on one
    stream, or the time for all commands is used up)."""
    left = min(COMMAND_TIMEOUT, tally.deadline - time.monotonic())
    proc = _start(argv) if left > 0 else None
    if proc is None:
        return 127, ""
    deadline = time.monotonic() + left
    with proc:
        streams = _read_streams(proc, deadline)
        code = _wait(proc, deadline) if streams is not None else None
        if code is None:
            _kill_group(proc)
            return 127, ""
    return code, _text(streams[0], MAX_OUTPUT)


def _tool(name):
    """Where a tool lives: PATH first, then ``TOOL_DIRS``. A PATH entry that
    is not absolute is skipped: it would name the job's own workdir."""
    listed = os.environ.get("PATH", "").split(os.pathsep)
    places = [place for place in listed if place.startswith("/")]
    return shutil.which(name, path=os.pathsep.join(places + list(TOOL_DIRS)))


def _tool_output(name, args, tally):
    """stdout of ``<tool> <args>``; empty when the tool is absent or fails."""
    path = _tool(name)
    if path is None:
        return ""
    code, out = _run([path] + list(args), tally)
    return out if code == 0 else ""


def _grouped(rows, keys, count_key, tally):
    """Equal rows as one row with their number under *count_key*, sorted, at
    most ``MAX_ROWS``; the groups over the cap are counted as dropped."""
    counts = {}
    for row in rows:
        group = tuple(row[key] for key in keys)
        counts[group] = counts.get(group, 0) + 1
    groups = sorted(counts)
    tally.dropped_rows += max(0, len(groups) - MAX_ROWS)
    answer = []
    for group in groups[:MAX_ROWS]:
        entry = dict(zip(keys, group))
        entry[count_key] = counts[group]
        answer.append(entry)
    return answer


# -- cpu and memory ------------------------------------------------------------


def _cpu_arch(tally):
    arch = os.uname().machine
    if ARCH_RE.fullmatch(arch):
        return arch
    tally.errors.add("cpu")
    return ""


def _cpu_model(cpuinfo, tally):
    """The first ``model name`` of the kernel's table; an arm kernel prints
    none, so there ``lscpu`` is asked. A name outside the character set is
    left empty and counted."""
    model = _first_value(cpuinfo, "model name")
    if model is None:
        model = _first_value(_tool_output("lscpu", (), tally), "Model name") or ""
    if CPU_MODEL_RE.fullmatch(model):
        return model
    tally.dropped_rows += 1
    return ""


def _cpu_isa(cpuinfo):
    """The listed feature names of the first ``flags`` (x86) or ``Features``
    (arm) line, sorted."""
    line = _first_value(cpuinfo, "flags")
    if line is None:
        line = _first_value(cpuinfo, "Features") or ""
    return sorted(ISA_NAMES.intersection(line.split()))


def _cpu_topology():
    """Hardware threads, sockets and cores as sysfs lists them: a thread is
    a ``cpu<n>`` directory that has ``topology/``, a socket a distinct
    package id, a core a distinct (package id, core id)."""
    threads, sockets, cores = 0, set(), set()
    for name in _names(SYS_CPU):
        topology = os.path.join(SYS_CPU, name, "topology")
        if not CPU_DIR_RE.fullmatch(name) or not os.path.isdir(topology):
            continue
        threads += 1
        package = _read_word(os.path.join(topology, "physical_package_id"))
        core = _read_word(os.path.join(topology, "core_id"))
        if TOPOLOGY_ID_RE.fullmatch(package):
            sockets.add(package)
            if TOPOLOGY_ID_RE.fullmatch(core):
                cores.add((package, core))
    return threads, len(sockets), len(cores)


def _cpu(tally):
    cpuinfo = _read(PROC_CPUINFO)
    threads, sockets, cores = _cpu_topology()
    if not threads:
        tally.errors.add("cpu")
    return {
        "arch": _cpu_arch(tally),
        "model": _cpu_model(cpuinfo, tally),
        "sockets": sockets,
        "cores": cores,
        "threads": threads,
        "isa": _cpu_isa(cpuinfo),
    }


def _memory(_tally):
    words = (_first_value(_read(PROC_MEMINFO), "MemTotal") or "").split()
    if len(words) != 2 or words[1] != "kB" or not COUNT_RE.fullmatch(words[0]):
        raise ValueError("no MemTotal line")
    return {"total_bytes": int(words[0]) * 1024}


# -- gpus ----------------------------------------------------------------------


def _nvidia_row(model, memory_mib, driver, tally):
    """One NVIDIA row. Each value is checked on its own: a memory that is
    not a number reads 0 (a unified-memory node prints ``[N/A]``), a driver
    outside its character set reads empty, and only a model outside its own
    drops the row."""
    if not GPU_MODEL_RE.fullmatch(model):
        tally.dropped_rows += 1
        return None
    return {
        "vendor": "nvidia",
        "model": model,
        "memory_bytes": int(memory_mib) * 1024 * 1024 if COUNT_RE.fullmatch(memory_mib) else 0,
        "driver": driver if GPU_DRIVER_RE.fullmatch(driver) else "",
    }


def _nvidia_smi_rows(tally):
    """The rows ``nvidia-smi`` prints. Only the name, the memory and the
    driver version are asked for: no UUID, serial, bus position or index."""
    rows = []
    for line in _tool_output("nvidia-smi", NVIDIA_QUERY, tally).splitlines():
        fields = [field.strip() for field in line.split(",")]
        if not line.strip():
            continue
        if len(fields) != 3:
            tally.dropped_rows += 1
            continue
        rows.append(_nvidia_row(fields[0], fields[1], fields[2], tally))
    return [row for row in rows if row is not None]


def _nvidia_proc_driver():
    line = _first_value(_read(PROC_NVIDIA_VERSION), "NVRM version") or ""
    found = NVRM_VERSION_RE.search(line)
    return found.group(1) if found else ""


def _nvidia_proc_rows(tally):
    """The rows the driver's own table gives when ``nvidia-smi`` gives none.
    Of each ``information`` file only the ``Model`` line is used (the file
    also holds the UUID and the bus position); it tells no memory size."""
    driver = _nvidia_proc_driver()
    rows = []
    for name in _names(PROC_NVIDIA_GPUS):
        text = _read(os.path.join(PROC_NVIDIA_GPUS, name, "information"))
        rows.append(_nvidia_row(_first_value(text, "Model") or "", "", driver, tally))
    return [row for row in rows if row is not None]


def _amd_row(device, driver, tally):
    """One AMD card of sysfs: its model is the PCI device id, which names
    the product and not the card."""
    found = PCI_ID_RE.fullmatch(_read_word(os.path.join(device, "device")))
    if not found:
        tally.dropped_rows += 1
        return None
    memory = _read_word(os.path.join(device, "mem_info_vram_total"))
    return {
        "vendor": "amd",
        "model": "amd-" + found.group(1),
        "memory_bytes": int(memory) if COUNT_RE.fullmatch(memory) else 0,
        "driver": driver,
    }


def _amd_rows(tally):
    driver = _read_word(SYS_AMDGPU_VERSION)
    if not GPU_DRIVER_RE.fullmatch(driver):
        driver = ""
    rows = []
    for name in _names(SYS_DRM):
        device = os.path.join(SYS_DRM, name, "device")
        if not CARD_DIR_RE.fullmatch(name):
            continue
        if _read_word(os.path.join(device, "vendor")) == AMD_VENDOR:
            rows.append(_amd_row(device, driver, tally))
    return [row for row in rows if row is not None]


def _gpu_devices(_tally):
    """The number of GPUs the NVIDIA driver lists for the node. ``gpus`` is
    what the job sees, which is its allocation where the site binds devices
    to jobs."""
    return len(_names(PROC_NVIDIA_GPUS))


def _gpus(tally):
    rows = _nvidia_smi_rows(tally) or _nvidia_proc_rows(tally)
    if not rows and _gpu_devices(tally):
        tally.errors.add("gpus")
    rows += _amd_rows(tally)
    return _grouped(rows, ("vendor", "model", "memory_bytes", "driver"), "count", tally)


# -- interconnect --------------------------------------------------------------


def _rdma_driver(device):
    """The reported name of the kernel driver the device is bound to."""
    try:
        target = os.readlink(os.path.join(device, "device", "driver"))
    except OSError:
        return "other"
    return RDMA_DRIVERS.get(os.path.basename(target), "other")


def _rdma_port(port, driver, tally):
    """One active port; None for a port that is not active, and for one
    whose link layer or rate does not read (counted). The GUIDs, the GIDs
    and the node description (it holds the host name) are not read."""
    if "ACTIVE" not in _read_word(os.path.join(port, "state")):
        return None
    kind = LINK_LAYERS.get(_read_word(os.path.join(port, "link_layer")))
    rate = RATE_RE.match(_read(os.path.join(port, "rate")) or "")
    if kind is None or rate is None:
        tally.dropped_rows += 1
        return None
    return {"kind": kind, "driver": driver, "rate_gbps": int(rate.group(1))}


def _rdma_rows(tally):
    rows = []
    for name in _names(SYS_INFINIBAND):
        device = os.path.join(SYS_INFINIBAND, name)
        driver = _rdma_driver(device)
        for number in _names(os.path.join(device, "ports")):
            rows.append(_rdma_port(os.path.join(device, "ports", number), driver, tally))
    return [row for row in rows if row is not None]


def _ethernet_speed(entry):
    """The speed in Mb/s of an Ethernet interface that a device backs; 0 for
    any other entry. The link type tells Ethernet from IP over InfiniBand,
    which also has a device and a speed and is counted with the RDMA ports."""
    if _read_word(os.path.join(entry, "type")) != ETHERNET_LINK_TYPE:
        return 0
    if not os.path.lexists(os.path.join(entry, "device")):
        return 0
    speed = _read_word(os.path.join(entry, "speed"))
    return int(speed) if COUNT_RE.fullmatch(speed) else 0


def _ethernet_rows():
    """One row for the fastest speed among the Ethernet interfaces a device
    backs, counted once per interface at that speed. The interface names are
    not reported and the hardware address is not read."""
    speeds = [_ethernet_speed(os.path.join(SYS_NET, name)) for name in _names(SYS_NET)]
    best = max(speeds, default=0)
    row = {"kind": "ethernet", "driver": "", "rate_gbps": best // 1000}
    return [row] * speeds.count(best) if best > 0 else []


def _interconnect(tally):
    rows = _rdma_rows(tally) + _ethernet_rows()
    return _grouped(rows, ("kind", "driver", "rate_gbps"), "ports", tally)


# -- scratch -------------------------------------------------------------------


def _unescaped(mount):
    return _MOUNT_ESCAPE_RE.sub(lambda found: chr(int(found.group(1), 8)), mount)


def _is_under(path, mount):
    return path == mount or path.startswith(mount.rstrip("/") + "/")


def _fs_type(path):
    """Filesystem type of the longest mount point holding *path* (the later
    row wins among equals: it is mounted over the earlier one)."""
    best, kind = "", ""
    for row in (_read(PROC_MOUNTS) or "").splitlines():
        fields = row.split()
        if len(fields) < 3:
            continue
        mount = _unescaped(fields[1])
        if _is_under(path, mount) and len(mount) >= len(best):
            best, kind = mount, fields[2]
    return kind if FS_TYPE_RE.fullmatch(kind) else "unknown"


def _scratch(_tally):
    """Size and type of the node's temporary directory. Its mount point is
    used to find the type and is not reported."""
    info = os.statvfs(SCRATCH_PATH)
    return [
        {
            "role": "tmp",
            "type": _fs_type(os.path.realpath(SCRATCH_PATH)),
            "total_bytes": info.f_blocks * info.f_frsize,
            "free_bytes": info.f_bavail * info.f_frsize,
        }
    ]


# -- isolation -----------------------------------------------------------------


def _home():
    """The home directory of the account the job runs as, by the account
    table (``$HOME`` is whatever the job's environment says), its links
    resolved. ValueError when there is no directory to cover: no absolute
    path, the root, or a path that is no directory; KeyError when the
    account has no entry."""
    listed = pwd.getpwuid(os.getuid()).pw_dir
    home = os.path.realpath(listed) if listed.startswith("/") else ""
    if home in ("", "/") or not os.path.isdir(home):
        raise ValueError("no home directory to cover")
    return home


def _namespace_made(argv, tally):
    """True when the fixed command *argv* ran and exited 0. Nothing it
    printed is kept. A tool that is absent (a None in *argv*), fails or does
    not end in time is a measured False; when the time for all commands is
    used up the command is not tried, the part is named in ``errors`` and
    the False means unknown."""
    if None in argv:
        return False
    if tally.deadline <= time.monotonic():
        tally.errors.add("isolation")
        return False
    return _run(argv, tally)[0] == 0


def _isolation(tally):
    """Whether each tool makes a new user and mount namespace in which a
    tmpfs covers the home directory. bubblewrap mounts it itself and runs
    ``PROBE_COMMAND``; ``unshare`` runs ``mount``, which is the command:
    its exit code says the home directory was covered, and the mount ends
    with the namespace when it exits. The home directory is an argument and
    never part of the answer."""
    home = _home()
    bwrap = [_tool("bwrap")] + list(BWRAP_BEFORE_HOME) + [home, PROBE_COMMAND]
    unshare = [_tool("unshare")] + list(UNSHARE_ARGS)
    unshare += [_tool("mount")] + list(MOUNT_TMPFS_ARGS) + [home]
    return {
        "bwrap": _namespace_made(bwrap, tally),
        "unshare": _namespace_made(unshare, tally),
    }


# -- the answer ----------------------------------------------------------------


def _part(name, measure, empty, tally):
    """The part's answer, or *empty* with the part named in ``errors``."""
    try:
        return measure(tally)
    except (OSError, ValueError, LookupError):
        tally.errors.add(name)
        return empty


def _fit(answer, tally):
    """Keep the reply line within ``MAX_ANSWER`` bytes: while it is over,
    the next sized part is emptied and named in ``errors``. The other parts
    have a fixed small bound."""
    for name in SIZED_PARTS:
        if len(json.dumps(answer, sort_keys=True)) < MAX_ANSWER:
            return
        answer[name] = []
        tally.errors.add(name)


def collect():
    """What this node has. Every list is sorted: two runs on an unchanged
    node give the same line, apart from the free bytes of the scratch. The
    isolation probes run last: a tool that hangs there takes no time from
    the parts before it."""
    tally = _Tally()
    no_cpu = {"arch": "", "model": "", "sockets": 0, "cores": 0, "threads": 0, "isa": []}
    answer = {
        "format": FORMAT,
        "collector": COLLECTOR,
        "cpu": _part("cpu", _cpu, no_cpu, tally),
        "memory": _part("memory", _memory, {"total_bytes": 0}, tally),
        "gpus": _part("gpus", _gpus, [], tally),
        "gpu_devices": _part("gpus", _gpu_devices, 0, tally),
        "interconnect": _part("interconnect", _interconnect, [], tally),
        "scratch": _part("scratch", _scratch, [], tally),
        "isolation": _part("isolation", _isolation, dict(NO_ISOLATION), tally),
    }
    answer["dropped_rows"] = tally.dropped_rows
    answer["errors"] = list(PARTS)
    _fit(answer, tally)
    answer["errors"] = [part for part in PARTS if part in tally.errors]
    return answer


# -- the reply -----------------------------------------------------------------


def open_reply_dir():
    """Descriptor of ``reply/`` in the current directory: a real directory
    (a link is not followed), owned by this account and writable by nobody
    else. Anything else is another account's place, where nothing is
    written."""
    fd = os.open(REPLY_DIR, _DIR_FLAGS)
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        os.close(fd)
        raise OSError("the reply directory is not a private directory of this account")
    return fd


def write_reply(dir_fd, data):
    """Write *data* as a new private file; an existing name is not replaced
    and a link is not followed."""
    fd = os.open(REPLY_NAME, _CREATE_FLAGS, 0o600, dir_fd=dir_fd)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)


def main():
    os.umask(0o077)
    try:
        dir_fd = open_reply_dir()
    except OSError:
        sys.stderr.write("umrs node survey: the reply directory is not usable\n")
        return 1
    try:
        line = json.dumps(collect(), sort_keys=True) + "\n"
        write_reply(dir_fd, line.encode("ascii"))
    except OSError:
        sys.stderr.write("umrs node survey: the reply could not be written\n")
        return 1
    finally:
        os.close(dir_fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
