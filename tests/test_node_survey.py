"""The compute-node collector (``deploy/_common/umrs_node_survey.py``, ADR-141 D-2).

The collector is loaded as a module and its ``/proc`` and ``/sys`` locations
are pointed at a tree under the test's temporary directory; the tools it may
run are fakes in a directory that is the whole PATH. Nothing here reads the
machine the tests run on, apart from its architecture name and the size of
the temporary filesystem.

The file runs under the collector's own floor too (Python 3.6 is not on
offer everywhere; the oldest interpreter at hand is used), so it uses
nothing newer than Python 3.8.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

SURVEY = Path(__file__).resolve().parents[1] / "deploy" / "_common" / "umrs_node_survey.py"
#: A value planted in the environment; not a credential of anything.
PLANTED = "planted-environment-value-of-the-node-survey-test"

#: Module constant -> its place under the fake tree.
LOCATIONS = {
    "PROC_CPUINFO": "proc/cpuinfo",
    "PROC_MEMINFO": "proc/meminfo",
    "PROC_MOUNTS": "proc/mounts",
    "PROC_NVIDIA_VERSION": "proc/driver/nvidia/version",
    "PROC_NVIDIA_GPUS": "proc/driver/nvidia/gpus",
    "SYS_CPU": "sys/devices/system/cpu",
    "SYS_DRM": "sys/class/drm",
    "SYS_AMDGPU_VERSION": "sys/module/amdgpu/version",
    "SYS_INFINIBAND": "sys/class/infiniband",
    "SYS_NET": "sys/class/net",
}
ANSWER_KEYS = [
    "collector",
    "cpu",
    "dropped_rows",
    "errors",
    "format",
    "gpu_devices",
    "gpus",
    "interconnect",
    "isolation",
    "memory",
    "scratch",
]

X86_CPUINFO = """processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) Platinum 8480+
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu vme sse4_2 avx avx2 fma avx512f avx512_vnni ibrs_enhanced md_clear amx_tile
bugs\t\t: spectre_v1 spectre_v2 retbleed mmio_stale_data

processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Some Other Model 1
flags\t\t: fpu sse4_2 avx512_fp16
"""
ARM_CPUINFO = """processor\t: 0
BogoMIPS\t: 50.00
Features\t: fp asimd evtstrm sve sve2 ssbs paca
CPU implementer\t: 0x41
CPU part\t: 0xd0c
"""
LSCPU = "Architecture:        aarch64\nModel name:          Neoverse-N1\nSocket(s):           9\n"
NVRM = (
    "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.129.03  Fri Oct 13 22:27:18 UTC 2023\n"
    "GCC version:  gcc version 11.4.0\n"
)
GPU_INFORMATION = (
    "Model: \t\t NVIDIA A100-SXM4-40GB\n"
    "IRQ:   \t\t 61\n"
    "GPU UUID: \t GPU-planted-uuid-of-the-test\n"
    "Bus Location: \t 0000:3b:00.0\n"
)
A100 = "NVIDIA A100-SXM4-40GB"
MIB = 1024 * 1024

#: A tool that prints nothing and waits on a child that sleeps.
SLEEPER = """#!/bin/sh
/bin/sleep 300 &
echo $! > "{state}/child.pid"
echo $$ > "{state}/parent.pid"
wait
"""
#: A tool that starts a child and then prints without end.
FLOODER = """#!/bin/sh
/bin/sleep 300 &
echo $! > "{state}/child.pid"
exec "{python}" -I "{state}/printer.py" "{state}/parent.pid"
"""
PRINTER = """
import os, sys
with open(sys.argv[1], "w") as handle:
    handle.write(str(os.getpid()))
chunk = b"y" * 65535 + b"\\n"
while True:
    os.write(1, chunk)
"""
#: A namespace tool: it writes down what it was asked for, prints text the
#: answer must never hold on both streams, and makes nothing.
PROBE_TOOL = """#!/bin/sh
printf '%s\\n' "$*" > "{state}/{name}.args"
echo '{hostile}'
echo '{hostile}' >&2
exit {code}
"""
HOSTILE = "planted-yes /home/planted-user $(id) <script> planted-probe-text"


class Accounts:
    """The account table of the fake node: every uid has *home*."""

    def __init__(self, home) -> None:
        self.home = home

    def getpwuid(self, _uid):
        if self.home is None:
            raise KeyError("no such account")
        return type("Entry", (), {"pw_dir": self.home})()


def _load():
    spec = importlib.util.spec_from_file_location("umrs_node_survey_under_test", SURVEY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


survey = _load()


class Node:
    """A fake compute node: its kernel tables, its tools and the workdir of
    the job that surveys it."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.tree = tmp_path / "tree"
        self.bin = tmp_path / "bin"
        self.state = tmp_path / "state"
        self.work = tmp_path / "work"
        self.scratch = tmp_path / "scratch"
        self.home = tmp_path / "account-home"
        places = (self.tree, self.bin, self.state, self.scratch, self.home, self.work / "reply")
        for path in places:
            path.mkdir(parents=True, mode=0o700)
        monkeypatch.setattr(survey, "pwd", Accounts(str(self.home)))
        for name, place in LOCATIONS.items():
            monkeypatch.setattr(survey, name, str(self.tree / place))
        monkeypatch.setattr(survey, "SCRATCH_PATH", str(self.scratch))
        monkeypatch.setattr(survey, "TOOL_DIRS", (str(self.bin),))
        monkeypatch.setenv("PATH", str(self.bin))
        monkeypatch.chdir(self.work)

    def file(self, place: str, text: str) -> Path:
        path = self.tree / place
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def link(self, place: str, target: str) -> None:
        path = self.tree / place
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)

    def cpus(self, ids: list) -> None:
        """One hardware thread per (package id, core id)."""
        for number, (package, core) in enumerate(ids):
            topology = f"sys/devices/system/cpu/cpu{number}/topology"
            self.file(f"{topology}/physical_package_id", f"{package}\n")
            self.file(f"{topology}/core_id", f"{core}\n")

    def script(self, name: str, text: str) -> None:
        (self.bin / name).write_text(text.format(state=self.state, python=sys.executable))
        (self.bin / name).chmod(0o755)

    def tool(self, name: str, out: str, rc: int = 0) -> None:
        """A tool that records its arguments and its ``LC_ALL``."""
        (self.state / f"{name}.out").write_text(out)
        self.script(
            name,
            "#!/bin/sh\n"
            f'printf \'%s\\n\' "$*" "$LC_ALL" > "{{state}}/{name}.args"\n'
            f'/bin/cat "{{state}}/{name}.out"\nexit {rc}\n',
        )

    def probe_tools(self, bwrap=0, unshare=0, mount=0) -> None:
        """The namespace tools, each exiting with its code (None: absent)."""
        for name, code in (("bwrap", bwrap), ("unshare", unshare), ("mount", mount)):
            if code is not None:
                text = PROBE_TOOL.format(state=self.state, name=name, code=code, hostile=HOSTILE)
                (self.bin / name).write_text(text)
                (self.bin / name).chmod(0o755)

    def asked(self, name: str):
        """The arguments the fake tool *name* was run with; None when it
        was not run."""
        path = self.state / f"{name}.args"
        return path.read_text().split() if path.exists() else None

    def nvidia_proc(self, cards: int = 2, information: str = GPU_INFORMATION) -> None:
        self.file("proc/driver/nvidia/version", NVRM)
        for number in range(cards):
            self.file(f"proc/driver/nvidia/gpus/0000:3b:0{number}.0/information", information)

    def amd_card(self, name: str, vendor: str, device: str, vram: str) -> None:
        self.file(f"sys/class/drm/{name}/device/vendor", f"{vendor}\n")
        self.file(f"sys/class/drm/{name}/device/device", f"{device}\n")
        self.file(f"sys/class/drm/{name}/device/mem_info_vram_total", f"{vram}\n")

    def rdma(self, device: str, driver: str, ports: list) -> None:
        """An RDMA device bound to *driver* (none: no driver link); each
        port is (state, link layer, rate)."""
        base = f"sys/class/infiniband/{device}"
        if driver:
            self.link(f"{base}/device/driver", f"../../../bus/pci/drivers/{driver}")
        self.file(f"{base}/node_desc", f"{socket.gethostname()} {device}\n")
        self.file(f"{base}/node_guid", "0c42:a103:planted:guid\n")
        for number, (state, layer, rate) in enumerate(ports, start=1):
            self.file(f"{base}/ports/{number}/state", f"{state}\n")
            self.file(f"{base}/ports/{number}/link_layer", f"{layer}\n")
            self.file(f"{base}/ports/{number}/rate", f"{rate}\n")

    def net(self, name: str, speed: str, device: bool = True, kind: str = "1") -> None:
        """An interface of link type *kind* (1 is Ethernet, 32 is IP over
        InfiniBand; none: no ``type`` file)."""
        self.file(f"sys/class/net/{name}/speed", f"{speed}\n")
        if kind:
            self.file(f"sys/class/net/{name}/type", f"{kind}\n")
        self.file(f"sys/class/net/{name}/address", "0c:42:a1:00:00:01\n")
        if device:
            self.link(f"sys/class/net/{name}/device", "../../../0000:5e:00.0")

    def answer(self) -> dict:
        return survey.collect()

    def reply(self) -> tuple:
        """Exit code of the collector and the text of the reply it wrote
        (None without one)."""
        code = survey.main()
        path = self.work / "reply" / "output.json"
        return code, path.read_text() if path.is_file() else None

    def pid(self, name: str) -> int:
        return int((self.state / f"{name}.pid").read_text())


@pytest.fixture
def node(tmp_path: Path, monkeypatch) -> Node:
    return Node(tmp_path, monkeypatch)


def _is_gone(pid: int, wait: float = 10.0) -> bool:
    """True once no running process has *pid* (a killed process whose parent
    has not collected it yet still has its pid for a moment)."""
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        state = subprocess.run(
            ["/bin/ps", "-o", "stat=", "-p", str(pid)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        ).stdout.strip()
        if not state or state.startswith(b"Z"):
            return True
        time.sleep(0.05)
    return False


def _found(needles: list, text: str) -> list:
    """The needles that occur in *text*."""
    return [needle for needle in needles if needle in text]


def _hostnames() -> list:
    """This machine's host name, when it is long enough to search for."""
    host = socket.gethostname()
    return [host] if len(host) >= 4 else []


def _nvidia_row(model: str, memory: int, driver: str, count: int) -> dict:
    return {
        "vendor": "nvidia",
        "model": model,
        "memory_bytes": memory,
        "driver": driver,
        "count": count,
    }


def _port_row(kind: str, driver: str, rate: int, ports: int) -> dict:
    return {"kind": kind, "driver": driver, "rate_gbps": rate, "ports": ports}


# ── the source ───────────────────────────────────────────────────────────────


def _marked(nodes: list, field: str) -> list:
    """The syntax nodes that carry *field*."""
    return [found for found in nodes if getattr(found, field, None) is not None]


def test_the_source_parses_as_python_3_6_and_has_no_annotation():
    nodes = list(ast.walk(ast.parse(SURVEY.read_text(), feature_version=(3, 6))))
    # An annotation is evaluated when its function is defined: ``list[str]``
    # there fails before Python 3.9.
    assert (_marked(nodes, "annotation"), _marked(nodes, "returns")) == ([], [])


def test_the_source_is_ascii_and_never_ends_its_own_job_script():
    source = SURVEY.read_text()
    assert (source.isascii(), "UMRS_NODE_SURVEY_END" in source, "__future__" in source) == (
        True,
        False,
        False,
    )


def test_only_the_standard_library_is_imported():
    tree = ast.parse(SURVEY.read_text())
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = sorted(alias.name for found in imports for alias in found.names)
    assert names == [
        "json",
        "os",
        "pwd",
        "re",
        "selectors",
        "shutil",
        "signal",
        "subprocess",
        "sys",
        "time",
    ]


# ── cpu and memory ───────────────────────────────────────────────────────────


def test_an_x86_node_with_two_sockets_and_hyperthreads(node):
    node.file("proc/cpuinfo", X86_CPUINFO)
    node.file("proc/meminfo", "MemTotal:       1056260484 kB\nMemFree:  1 kB\n")
    node.cpus([(0, 0), (0, 1), (1, 0), (1, 1), (0, 0), (0, 1), (1, 0), (1, 1)])
    answer = node.answer()
    assert answer["cpu"] == {
        "arch": os.uname().machine,
        "model": "Intel(R) Xeon(R) Platinum 8480+",
        "sockets": 2,
        "cores": 4,
        "threads": 8,
        "isa": ["amx_tile", "avx", "avx2", "avx512_vnni", "avx512f", "fma", "sse4_2"],
    }
    assert answer["memory"] == {"total_bytes": 1056260484 * 1024}
    assert (answer["errors"], answer["dropped_rows"]) == ([], 0)


def test_an_arm_node_reads_its_model_from_lscpu_and_its_counts_from_sysfs(node):
    node.file("proc/cpuinfo", ARM_CPUINFO)
    node.tool("lscpu", LSCPU)
    node.cpus([(0, number) for number in range(4)])
    cpu = node.answer()["cpu"]
    assert (cpu["model"], cpu["isa"]) == ("Neoverse-N1", ["asimd", "sve", "sve2"])
    # The counts are those of sysfs, not the "Socket(s)" lscpu prints.
    assert (cpu["sockets"], cpu["cores"], cpu["threads"]) == (1, 4, 4)
    assert (node.state / "lscpu.args").read_text() == "\nC\n"


def test_one_socket_with_two_core_types_counts_each_core_once(node):
    # Two cores with two threads each, then four cores with one thread.
    node.cpus([(0, 0), (0, 0), (0, 4), (0, 4), (0, 8), (0, 9), (0, 10), (0, 11)])
    cpu = node.answer()["cpu"]
    assert (cpu["sockets"], cpu["cores"], cpu["threads"]) == (1, 6, 8)


def test_only_a_cpu_directory_with_a_topology_is_a_thread(node):
    node.cpus([(0, 0), (0, 1)])
    node.file("sys/devices/system/cpu/cpu7/online", "1\n")
    node.file("sys/devices/system/cpu/cpufreq/topology/core_id", "0\n")
    node.file("sys/devices/system/cpu/cpu9/topology/core_id", "not a number\n")
    cpu = node.answer()["cpu"]
    assert (cpu["sockets"], cpu["cores"], cpu["threads"]) == (1, 2, 3)


def test_a_flag_outside_the_list_never_appears(node):
    node.file("proc/cpuinfo", X86_CPUINFO)
    text = json.dumps(node.answer())
    unlisted = ["fpu", "vme", "ibrs", "md_clear", "spectre", "retbleed", "mmio", "GenuineIntel"]
    assert _found(unlisted, text) == []
    assert "avx512_fp16" not in text  # a later processor's line is not read


@pytest.mark.parametrize("model", ["Xeon <script>", "Xeon /opt/x", "Xeon `id`", "X" * 97, "Xé"])
def test_a_cpu_model_outside_the_charset_is_left_empty_and_counted(node, model):
    node.file("proc/cpuinfo", "").write_bytes(f"model name\t: {model}\n".encode())
    node.cpus([(0, 0)])
    answer = node.answer()
    assert (answer["cpu"]["model"], answer["dropped_rows"], answer["errors"]) == ("", 1, ["memory"])


def test_a_node_without_kernel_tables_still_answers(node):
    answer = node.answer()
    assert sorted(answer) == ANSWER_KEYS
    assert (answer["format"], answer["collector"]) == (1, "slurm-node/2")
    assert answer["cpu"] == {
        "arch": os.uname().machine,
        "model": "",
        "sockets": 0,
        "cores": 0,
        "threads": 0,
        "isa": [],
    }
    assert answer["memory"] == {"total_bytes": 0}
    assert (answer["gpus"], answer["gpu_devices"], answer["interconnect"]) == ([], 0, [])
    assert answer["errors"] == ["cpu", "memory"]


@pytest.mark.parametrize(
    "meminfo", ["MemFree: 12 kB\n", "MemTotal: lots kB\n", "MemTotal: 12 MB\n", "MemTotal: 12\n"]
)
def test_a_memory_line_that_does_not_read_is_an_error_of_the_part(node, meminfo):
    node.file("proc/meminfo", meminfo)
    node.cpus([(0, 0)])
    answer = node.answer()
    assert (answer["memory"], answer["errors"]) == ({"total_bytes": 0}, ["memory"])


# ── gpus ─────────────────────────────────────────────────────────────────────


def test_nvidia_smi_rows_are_checked_column_by_column_and_grouped(node):
    node.tool(
        "nvidia-smi",
        f"{A100}, 40960, 535.129.03\n"
        "NVIDIA GB10, [N/A], 580.95.05\n"
        f"{A100}, 40960, 535.129.03\n"
        "Tesla T4, 15360, not a driver!\n"
        "Bad/Model <x>, 100, 1.0\n"
        "\n"
        "Tesla T4, 15360\n",
    )
    answer = node.answer()
    assert answer["gpus"] == [
        _nvidia_row(A100, 40960 * MIB, "535.129.03", 2),
        _nvidia_row("NVIDIA GB10", 0, "580.95.05", 1),
        _nvidia_row("Tesla T4", 15360 * MIB, "", 1),
    ]
    assert (answer["dropped_rows"], "gpus" in answer["errors"]) == (2, False)
    assert (node.state / "nvidia-smi.args").read_text() == (
        "--query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits\nC\n"
    )


@pytest.mark.parametrize("tool", ["absent", "failing", "silent"])
def test_without_a_usable_nvidia_smi_row_the_driver_table_is_read(node, tool):
    if tool == "failing":
        node.tool("nvidia-smi", "Tesla T4, 15360, 1.0\n", rc=9)
    if tool == "silent":
        node.tool("nvidia-smi", "")
    node.nvidia_proc(cards=2)
    answer = node.answer()
    assert answer["gpus"] == [_nvidia_row(A100, 0, "535.129.03", 2)]
    assert (answer["gpu_devices"], "gpus" in answer["errors"]) == (2, False)
    assert _found(["GPU-planted", "0000:3b", "61"], json.dumps(answer["gpus"])) == []


def test_nvidia_smi_rows_win_over_the_driver_table(node):
    node.tool("nvidia-smi", "Tesla T4, 15360, 550.54.14\n")
    node.nvidia_proc(cards=4)
    answer = node.answer()
    assert answer["gpus"] == [_nvidia_row("Tesla T4", 15360 * MIB, "550.54.14", 1)]
    # The job sees the one card it was given; the driver lists the node's four.
    assert answer["gpu_devices"] == 4


def test_cards_the_driver_lists_but_nothing_describes_are_an_error_of_the_part(node):
    node.nvidia_proc(cards=2, information="Model: \t /dev/planted <model>\n")
    answer = node.answer()
    assert (answer["gpus"], answer["gpu_devices"]) == ([], 2)
    assert ("gpus" in answer["errors"], answer["dropped_rows"]) == (True, 2)


def test_an_amd_card_is_read_from_sysfs(node):
    node.amd_card("card0", "0x1002", "0x74a1", "17163091968")
    node.amd_card("card1", "0x10de", "0x20b0", "1")
    node.amd_card("card2", "0x1002", "0x74a1", "17163091968")
    node.amd_card("card3", "0x1002", "0x73bf", "unknown")
    node.amd_card("card4", "0x1002", "../../planted", "1")
    node.amd_card("card0-DP-1", "0x1002", "0x74a1", "1")
    node.file("sys/module/amdgpu/version", "6.8.5\n")
    answer = node.answer()
    amd = {"vendor": "amd", "driver": "6.8.5"}
    assert answer["gpus"] == [
        {**amd, "model": "amd-73bf", "memory_bytes": 0, "count": 1},
        {**amd, "model": "amd-74a1", "memory_bytes": 17163091968, "count": 2},
    ]
    assert (answer["dropped_rows"], answer["gpu_devices"]) == (1, 0)


def test_an_amd_driver_version_outside_the_charset_is_left_empty(node):
    node.amd_card("card0", "0x1002", "0x74a1", "8")
    node.file("sys/module/amdgpu/version", "6.8 /lib/planted\n")
    assert [row["driver"] for row in node.answer()["gpus"]] == [""]


def test_gpu_groups_over_the_cap_are_cut_and_counted(node):
    node.tool("nvidia-smi", "".join(f"Model {number:02d}, 1, 1.0\n" for number in range(20)))
    answer = node.answer()
    models = [row["model"] for row in answer["gpus"]]
    assert models == [f"Model {number:02d}" for number in range(16)]
    assert answer["dropped_rows"] == 4


# ── interconnect ─────────────────────────────────────────────────────────────

ACTIVE_IB = ("4: ACTIVE", "InfiniBand", "100 Gb/sec (4X EDR)")
ACTIVE_ROCE = ("4: ACTIVE", "Ethernet", "25 Gb/sec (1X EDR)")
DOWN_IB = ("1: DOWN", "InfiniBand", "10 Gb/sec (4X SDR)")


def test_the_active_rdma_ports_are_grouped(node):
    node.rdma("mlx5_0", "mlx5_core", [ACTIVE_IB, DOWN_IB])
    node.rdma("mlx5_1", "mlx5_core", [ACTIVE_IB])
    node.rdma("mlx5_2", "mlx5_core", [ACTIVE_ROCE])
    node.rdma("hfi1_0", "hfi1", [("4: ACTIVE", "InfiniBand", "2.5 Gb/sec (1X SDR)")])
    assert node.answer()["interconnect"] == [
        _port_row("infiniband", "hfi1", 2, 1),
        _port_row("infiniband", "mlx5", 100, 2),
        _port_row("rdma_ethernet", "mlx5", 25, 1),
    ]


def test_the_driver_is_that_of_the_driver_link_and_never_the_device_name(node):
    node.rdma("ibp94s0f0", "mlx5_core", [ACTIVE_IB])
    answer = node.answer()
    assert answer["interconnect"] == [_port_row("infiniband", "mlx5", 100, 1)]
    assert _found(["ibp94s0f0", "94s0", "mlx5_core"], json.dumps(answer)) == []


@pytest.mark.parametrize("driver", ["planted_vendor_drv", "mlx5_core_0000:5e:00.0", ""])
def test_a_driver_outside_the_table_reads_other(node, driver):
    node.rdma("mlx5_0", driver, [ACTIVE_IB])
    answer = node.answer()
    assert answer["interconnect"] == [_port_row("infiniband", "other", 100, 1)]
    assert _found(["planted", "0000"], json.dumps(answer)) == []


@pytest.mark.parametrize(
    "port",
    [("4: ACTIVE", "Planted/Layer", "100 Gb/sec"), ("4: ACTIVE", "InfiniBand", "fast Gb/sec")],
)
def test_an_active_port_that_does_not_read_is_dropped_and_counted(node, port):
    node.rdma("mlx5_0", "mlx5_core", [port])
    answer = node.answer()
    assert (answer["interconnect"], answer["dropped_rows"]) == ([], 1)


def test_the_largest_ethernet_speed_among_device_backed_interfaces(node):
    node.net("eno1", "1000")
    node.net("ens5f0", "25000")
    node.net("ens5f1", "25000")
    node.net("ens6", "-1")
    node.net("bond0", "100000", device=False)
    node.net("lo", "", device=False)
    answer = node.answer()
    assert answer["interconnect"] == [_port_row("ethernet", "", 25, 2)]
    assert _found(["ens5", "eno1", "bond", "0c:42"], json.dumps(answer)) == []


@pytest.mark.parametrize("kind", ["32", "", "planted"])
def test_only_an_interface_of_the_ethernet_link_type_is_ethernet(node, kind):
    node.rdma("mlx5_0", "mlx5_core", [ACTIVE_IB])
    node.net("ib0", "100000", kind=kind)
    node.net("enp94s0f0", "25000")
    assert node.answer()["interconnect"] == [
        _port_row("ethernet", "", 25, 1),
        _port_row("infiniband", "mlx5", 100, 1),
    ]


def test_a_node_whose_only_fast_interface_is_ip_over_infiniband_has_no_ethernet_row(node):
    node.net("ib0", "100000", kind="32")
    assert node.answer()["interconnect"] == []


def test_interconnect_groups_over_the_cap_are_cut_and_counted(node):
    for number in range(18):
        rate = f"{number + 1} Gb/sec"
        node.rdma(f"mlx5_{number}", "mlx5_core", [("4: ACTIVE", "InfiniBand", rate)])
    answer = node.answer()
    assert (len(answer["interconnect"]), answer["dropped_rows"]) == (16, 2)


# ── scratch ──────────────────────────────────────────────────────────────────


def _mounts(node: Node, kind: str) -> str:
    scratch = os.path.realpath(str(node.scratch))
    return (
        "/dev/root / ext4 rw 0 0\n"
        f"/dev/planted {os.path.dirname(scratch)} xfs rw 0 0\n"
        f"scratchfs {scratch} {kind} rw 0 0\n"
        f"other {scratch}-other lustre rw 0 0\n"
    )


@pytest.mark.parametrize(
    ("kind", "reported"),
    [("tmpfs", "tmpfs"), ("fuse.beegfs", "fuse.beegfs"), ("Planted<fs>", "unknown")],
)
def test_the_scratch_type_is_that_of_the_longest_mount_point(node, kind, reported):
    node.file("proc/mounts", _mounts(node, kind))
    scratch = node.answer()["scratch"]
    assert [sorted(row) for row in scratch] == [["free_bytes", "role", "total_bytes", "type"]]
    assert (scratch[0]["role"], scratch[0]["type"]) == ("tmp", reported)
    assert 0 < scratch[0]["free_bytes"] <= scratch[0]["total_bytes"]


def test_without_a_mount_table_the_scratch_type_is_unknown(node):
    answer = node.answer()
    assert [row["type"] for row in answer["scratch"]] == ["unknown"]
    assert "scratch" not in answer["errors"]


def test_a_scratch_that_does_not_exist_is_an_error_of_the_part(node, monkeypatch):
    monkeypatch.setattr(survey, "SCRATCH_PATH", str(node.scratch / "absent"))
    answer = node.answer()
    assert (answer["scratch"], "scratch" in answer["errors"]) == ([], True)


# ── isolation ────────────────────────────────────────────────────────────────

NO_NAMESPACE = {"bwrap": False, "unshare": False}


def _bwrap_argv(home) -> list:
    return ["--unshare-user", "--ro-bind", "/", "/", "--tmpfs", os.path.realpath(str(home))] + [
        "/bin/true"
    ]


def _unshare_argv(node: Node, home) -> list:
    mount = [str(node.bin / "mount"), "-n", "-i", "-t", "tmpfs", "tmpfs"]
    return ["--user", "--map-root-user", "--mount", *mount, os.path.realpath(str(home))]


def test_both_tools_make_a_namespace_that_covers_the_accounts_home(node, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home-of-the-environment"))
    node.probe_tools()
    answer = node.answer()
    assert (answer["isolation"], answer["errors"]) == (
        {"bwrap": True, "unshare": True},
        ["cpu", "memory"],
    )
    assert node.asked("bwrap") == _bwrap_argv(node.home)
    assert node.asked("unshare") == _unshare_argv(node, node.home)
    # ``mount`` is the command ``unshare`` runs: the collector never runs it.
    assert node.asked("mount") is None


@pytest.mark.parametrize(
    ("tools", "made"),
    [
        ({"unshare": None}, (True, False)),
        ({"bwrap": None}, (False, True)),
        ({"bwrap": 1}, (False, True)),
        ({"unshare": 125}, (True, False)),
        ({"mount": None}, (True, False)),
        ({"bwrap": 2, "unshare": 1}, (False, False)),
        ({"bwrap": None, "unshare": None, "mount": None}, (False, False)),
    ],
    ids=["no-unshare", "no-bwrap", "bwrap-fails", "unshare-fails", "no-mount", "both-fail", "none"],
)
def test_a_tool_that_is_absent_or_fails_is_a_measured_no(node, tools, made):
    node.probe_tools(**tools)
    answer = node.answer()
    assert answer["isolation"] == {"bwrap": made[0], "unshare": made[1]}
    assert "isolation" not in answer["errors"]


def test_a_tool_that_hangs_is_a_measured_no_and_leaves_nothing_behind(node, monkeypatch):
    node.probe_tools(bwrap=None)
    node.script("bwrap", SLEEPER)
    monkeypatch.setattr(survey, "COMMAND_TIMEOUT", 4.0)
    answer = node.answer()
    assert (answer["isolation"], "isolation" in answer["errors"]) == (
        {"bwrap": False, "unshare": True},
        False,
    )
    assert _is_gone(node.pid("parent"))
    assert _is_gone(node.pid("child"))


@pytest.mark.parametrize("codes", [(0, 0), (1, 0), (3, 4)], ids=["made", "one", "neither"])
def test_what_a_tool_prints_never_reaches_the_answer(node, codes):
    node.probe_tools(bwrap=codes[0], unshare=codes[1])
    code, text = node.reply()
    answer = json.loads(text)
    private = [*HOSTILE.split(), str(node.home), os.path.realpath(str(node.home)), "account-home"]
    assert (code, answer["isolation"]) == (0, {"bwrap": codes[0] == 0, "unshare": codes[1] == 0})
    assert [type(value) for value in answer["isolation"].values()] == [bool, bool]
    assert _found(private, text) == []


def test_a_tool_that_floods_its_output_is_a_measured_no(node, monkeypatch):
    node.probe_tools()
    monkeypatch.setattr(survey, "MAX_OUTPUT", 16)
    answer = node.answer()
    assert (answer["isolation"], "isolation" in answer["errors"]) == (NO_NAMESPACE, False)


def test_a_probe_that_is_not_tried_for_lack_of_time_is_an_error_of_the_part(node, monkeypatch):
    node.probe_tools()
    monkeypatch.setattr(survey, "COMMANDS_BUDGET", 0.0)
    answer = node.answer()
    assert (answer["isolation"], "isolation" in answer["errors"]) == (NO_NAMESPACE, True)
    assert (node.asked("bwrap"), node.asked("unshare")) == (None, None)


def test_absent_tools_are_a_measured_no_even_when_no_time_is_left(node, monkeypatch):
    monkeypatch.setattr(survey, "COMMANDS_BUDGET", 0.0)
    answer = node.answer()
    assert (answer["isolation"], "isolation" in answer["errors"]) == (NO_NAMESPACE, False)


@pytest.mark.parametrize(
    "home", [None, "", "relative/home", "/", "{tmp}/absent", "{tmp}/a-file"], ids=range(6)
)
def test_without_a_home_directory_to_cover_nothing_is_tried(node, tmp_path, monkeypatch, home):
    (tmp_path / "a-file").write_text("")
    node.probe_tools()
    listed = home if home is None else home.format(tmp=tmp_path)
    monkeypatch.setattr(survey, "pwd", Accounts(listed))
    answer = node.answer()
    assert (answer["isolation"], "isolation" in answer["errors"]) == (NO_NAMESPACE, True)
    assert (node.asked("bwrap"), node.asked("unshare")) == (None, None)


def test_a_home_that_is_a_link_is_covered_where_it_leads(node, tmp_path, monkeypatch):
    (tmp_path / "linked-home").symlink_to(node.home)
    node.probe_tools()
    monkeypatch.setattr(survey, "pwd", Accounts(str(tmp_path / "linked-home")))
    assert node.answer()["isolation"] == {"bwrap": True, "unshare": True}
    assert node.asked("bwrap") == _bwrap_argv(node.home)


def test_the_probe_arguments_are_fixed_and_no_shell_is_named():
    fixed = (survey.BWRAP_BEFORE_HOME, survey.PROBE_COMMAND, survey.UNSHARE_ARGS)
    assert fixed == (
        ("--unshare-user", "--ro-bind", "/", "/", "--tmpfs"),
        "/bin/true",
        ("--user", "--map-root-user", "--mount"),
    )
    assert survey.MOUNT_TMPFS_ARGS == ("-n", "-i", "-t", "tmpfs", "tmpfs")
    source = SURVEY.read_text()
    assert _found(["shell=", "os.system", "/bin/sh", "bash", "popen("], source) == []


# ── the size of the reply ────────────────────────────────────────────────────


def _full_node(node: Node) -> None:
    node.file("proc/cpuinfo", X86_CPUINFO)
    node.file("proc/meminfo", "MemTotal: 1024 kB\n")
    node.cpus([(0, 0)])
    node.tool("nvidia-smi", f"{A100}, 40960, 535.129.03\n")
    node.nvidia_proc(cards=1)
    node.rdma("ibp94s0f0", "mlx5_core", [ACTIVE_IB])
    node.net("ens5f0", "25000")


def _line_size(answer: dict) -> int:
    """Bytes of the reply line, measured as the collector measures it."""
    return len(json.dumps(dict(answer, errors=list(survey.PARTS)), sort_keys=True))


def test_the_reply_cap_is_60_kib_and_a_full_node_is_far_below_it(node):
    _full_node(node)
    answer = node.answer()
    assert survey.MAX_ANSWER == 60 * 1024
    assert _line_size(answer) < 2048
    assert (len(answer["gpus"]), len(answer["interconnect"]), answer["errors"]) == (1, 2, [])


def test_an_answer_over_the_cap_gives_up_its_gpus_first(node, monkeypatch):
    _full_node(node)
    # Twenty bytes under the full line: the free bytes of the scratch may
    # gain or lose a digit between the two runs.
    monkeypatch.setattr(survey, "MAX_ANSWER", _line_size(node.answer()) - 20)
    answer = node.answer()
    assert (answer["gpus"], len(answer["interconnect"]), answer["errors"]) == ([], 2, ["gpus"])
    assert answer["cpu"]["threads"] == 1


def test_an_answer_still_over_the_cap_gives_up_its_interconnect_too(node, monkeypatch):
    _full_node(node)
    monkeypatch.setattr(survey, "MAX_ANSWER", 64)
    answer = node.answer()
    assert (answer["gpus"], answer["interconnect"]) == ([], [])
    assert answer["errors"] == ["gpus", "interconnect"]


# ── a command that does not end ──────────────────────────────────────────────


def test_a_hung_tool_is_stopped_with_its_children(node, monkeypatch):
    node.script("nvidia-smi", SLEEPER)
    node.nvidia_proc(cards=1)
    # Four seconds leave a loaded machine the time to start the shell that
    # writes the two pid files before the limit ends it.
    monkeypatch.setattr(survey, "COMMAND_TIMEOUT", 4.0)
    answer = node.answer()
    assert answer["gpus"] == [_nvidia_row(A100, 0, "535.129.03", 1)]
    assert _is_gone(node.pid("parent"))
    assert _is_gone(node.pid("child"))


def test_a_flooding_tool_is_stopped_at_the_output_cap_with_its_children(node, monkeypatch):
    (node.state / "printer.py").write_text(PRINTER)
    node.script("nvidia-smi", FLOODER)
    monkeypatch.setattr(survey, "MAX_OUTPUT", 1000)
    read = []
    real_read = os.read
    monkeypatch.setattr(
        survey.os, "read", lambda fd, size: read.append(real_read(fd, size)) or read[-1]
    )
    answer = node.answer()
    monkeypatch.setattr(survey.os, "read", real_read)
    # The cap ends the read, long before the tool's time limit: the
    # collector holds one byte over the cap at most.
    assert (answer["gpus"], sum(len(data) for data in read)) == ([], 1001)
    assert _is_gone(node.pid("parent"))
    assert _is_gone(node.pid("child"))


def test_no_command_starts_once_the_time_for_all_commands_is_used_up(node, monkeypatch):
    node.tool("nvidia-smi", f"{A100}, 40960, 535.129.03\n")
    monkeypatch.setattr(survey, "COMMANDS_BUDGET", 0.0)
    answer = node.answer()
    assert (answer["gpus"], (node.state / "nvidia-smi.args").exists()) == ([], False)


def test_a_tool_is_looked_for_on_path_and_then_in_the_fixed_directories(node, monkeypatch):
    node.tool("nvidia-smi", f"{A100}, 40960, 535.129.03\n")
    monkeypatch.setenv("PATH", str(node.state))
    assert survey._tool("nvidia-smi") == str(node.bin / "nvidia-smi")
    monkeypatch.setattr(survey, "TOOL_DIRS", ())
    assert survey._tool("nvidia-smi") is None
    assert _load().TOOL_DIRS == (
        "/usr/bin",
        "/usr/sbin",
        "/usr/local/bin",
        "/usr/local/nvidia/bin",
    )


@pytest.mark.parametrize("path", ["", ".", "reply:.", "relative/bin"])
def test_a_tool_in_the_workdir_is_never_run(node, monkeypatch, path):
    planted = node.work / "nvidia-smi"
    planted.write_text("#!/bin/sh\necho 'Planted Card, 1, 1.0'\n")
    planted.chmod(0o755)
    monkeypatch.setattr(survey, "TOOL_DIRS", ())
    monkeypatch.setenv("PATH", path)
    assert (survey._tool("nvidia-smi"), node.answer()["gpus"]) == (None, [])


# ── the reply ────────────────────────────────────────────────────────────────


def test_the_reply_is_one_private_sorted_json_line(node):
    _full_node(node)
    code, text = node.reply()
    mode = stat.S_IMODE((node.work / "reply" / "output.json").stat().st_mode)
    assert (code, mode, text.count("\n")) == (0, 0o600, 1)
    assert text == json.dumps(json.loads(text), sort_keys=True) + "\n"
    assert sorted(json.loads(text)) == ANSWER_KEYS
    assert sorted(path.name for path in node.work.iterdir()) == ["reply"]


def test_a_group_writable_reply_directory_is_refused(node):
    (node.work / "reply").chmod(0o770)
    assert node.reply() == (1, None)
    assert list((node.work / "reply").iterdir()) == []


def test_a_reply_directory_that_is_a_link_is_refused(node, tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir(mode=0o700)
    (node.work / "reply").rmdir()
    (node.work / "reply").symlink_to(victim)
    code = survey.main()
    assert (code, list(victim.iterdir())) == (1, [])


def test_a_missing_reply_directory_is_refused(node):
    (node.work / "reply").rmdir()
    assert node.reply() == (1, None)


def test_an_existing_reply_is_not_replaced(node):
    (node.work / "reply" / "output.json").write_text("earlier\n")
    assert node.reply() == (1, "earlier\n")


def test_a_reply_that_is_a_link_is_not_written_through(node, tmp_path):
    victim = tmp_path / "victim.json"
    (node.work / "reply" / "output.json").symlink_to(victim)
    code = survey.main()
    assert (code, victim.exists()) == (1, False)


# ── what the reply never carries ─────────────────────────────────────────────


def test_the_reply_carries_no_path_no_hostname_and_no_environment_value(
    node, tmp_path, monkeypatch
):
    home = tmp_path / "home" / "svc-account"
    home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("UMRS_FAKE_VALUE", PLANTED)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "job-tmp"))
    monkeypatch.setenv("SLURMD_NODENAME", "planted-node-name")
    _full_node(node)
    node.file("proc/mounts", _mounts(node, "tmpfs"))
    code, text = node.reply()
    answer = json.loads(text)
    # The sizes of the test machine's disk may hold any run of digits.
    scratch = answer.pop("scratch")
    shown = json.dumps(answer)
    paths = [str(home), str(tmp_path), os.path.realpath(str(tmp_path)), "svc-account"]
    private = [PLANTED, "planted", "job-tmp", "ibp94s0f0", "ens5f0", "0c:42", *paths]
    assert (code, _found(private + _hostnames(), shown + scratch[0]["type"])) == (0, [])
    assert "/" not in shown.replace("slurm-node/2", "")
