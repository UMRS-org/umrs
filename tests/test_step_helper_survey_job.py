"""The ``survey-job`` verb of the login-node helper (ADR-141 D-2).

Each test runs the real helper as the server runs it (``python3 -I helper
survey-job <root> <workdir> ...``) against a workdir ``mkwd`` made. The
script it writes is compared as whole text with the template of the slice's
contract, written out here on its own, and then run with ``/bin/sh`` in the
workdir as a compute node would run it: with the test's interpreter as its
``python3``, with no ``python3``, and with one that is too old.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

COMMON = Path(__file__).resolve().parents[1] / "deploy" / "_common"
HELPER = COMMON / "umrs_step_helper.py"
COLLECTOR = COMMON / "umrs_node_survey.py"
ROUND = "0123456789ab"
PREFIX = f"checkup-{ROUND}-3-"
NO_PYTHON_LINE = '{"collector":"slurm-node/1","errors":["python"],"format":1}\n'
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

#: The contract's template: the lines every job has, in their order.
HEAD = """#!/bin/sh
#SBATCH --job-name=umrs-checkup-0123456789ab-3
#SBATCH --comment=umrs-checkup:0123456789ab
#SBATCH --no-requeue
#SBATCH --time=00:02:00
#SBATCH --partition=gpu.a100+v2
{account}#SBATCH --cpus-per-task=4
{gpu}{exclusive}#SBATCH --deadline=now+1320
#SBATCH --output={workdir}/log/slurm.out
#SBATCH --error={workdir}/log/slurm.err
"""
BODY = r"""umask 077
[ -O . ] && [ -d reply ] && [ ! -L reply ] || exit 1
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 6))'; then
  printf '%s\n' '{"collector":"slurm-node/1","errors":["python"],"format":1}' > reply/output.json
  exit 0
fi
exec python3 -I - <<'UMRS_NODE_SURVEY_END'
"""
TERMINATOR = "UMRS_NODE_SURVEY_END\n"

#: The options the server always sends.
OPTIONS = {
    "partition": "gpu.a100+v2",
    "round": ROUND,
    "index": "3",
    "time-limit": "120",
    "deadline": "1320",
    "cpus": "4",
}

#: A python3 that is too old: it fails the version question and leaves a
#: mark when it is asked to run anything else.
OLD_PYTHON = """#!/bin/sh
if [ "$1" = "-c" ]; then exit 1; fi
echo ran > "{mark}"
"""
FAKE_SLURM = """#!/bin/sh
/bin/cat "{state}/$(basename "$0").out"
"""


def _load_helper():
    spec = importlib.util.spec_from_file_location("umrs_step_helper_survey_job", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()


def run(*args, helper_path: Path = HELPER, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(helper_path), *map(str, args)],
        capture_output=True,
        timeout=60,
        check=False,
        env=env,
    )


def survey_job(root: Path, wd: Path, *extra: str, helper_path: Path = HELPER, **changed):
    """Run the verb with the usual options; *changed* replaces one (None
    leaves it out), *extra* is added as it is."""
    options = {**OPTIONS, **{name.replace("_", "-"): value for name, value in changed.items()}}
    words = [f"--{name}={value}" for name, value in options.items() if value is not None]
    return run("survey-job", root, wd, *words, *extra, helper_path=helper_path)


def expected(wd: Path, account: str = "", gpu: str = "", exclusive: str = "") -> str:
    head = HEAD.format(workdir=wd, account=account, gpu=gpu, exclusive=exclusive)
    return head + BODY + COLLECTOR.read_text() + TERMINATOR


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "steps"


@pytest.fixture
def wd(root: Path) -> Path:
    proc = run("mkwd", root, PREFIX)
    assert proc.returncode == 0, proc.stderr
    return Path(proc.stdout.decode().strip())


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """The helper in a directory of its own, where a test plants the
    collector it wants beside it."""
    place = tmp_path / "installed"
    place.mkdir()
    shutil.copy(HELPER, place / HELPER.name)
    return place / HELPER.name


def _outcome(proc: subprocess.CompletedProcess, wd: Path) -> tuple:
    return proc.returncode, proc.stdout, (wd / "job.sbatch").exists()


# ── the script ───────────────────────────────────────────────────────────────


def test_the_script_is_the_template_and_the_collector(root, wd):
    proc = survey_job(root, wd)
    script = wd / "job.sbatch"
    assert _outcome(proc, wd) == (0, b"", True)
    assert script.read_text() == expected(wd)
    assert stat.S_IMODE(script.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("extra", "lines"),
    [
        (["--gres=gpu:a100:2"], {"gpu": "#SBATCH --gres=gpu:a100:2\n"}),
        (["--gpus=1"], {"gpu": "#SBATCH --gpus=1\n"}),
        (["--exclusive"], {"exclusive": "#SBATCH --exclusive\n"}),
        (["--account=hp.proj-1:a@b+c"], {"account": "#SBATCH --account=hp.proj-1:a@b+c\n"}),
        (
            ["--account", "grp", "--gres", "gpu:1", "--exclusive"],
            {
                "account": "#SBATCH --account=grp\n",
                "gpu": "#SBATCH --gres=gpu:1\n",
                "exclusive": "#SBATCH --exclusive\n",
            },
        ),
    ],
)
def test_each_optional_line_is_written_in_its_place(root, wd, extra, lines):
    proc = survey_job(root, wd, *extra)
    assert proc.returncode == 0, proc.stderr
    assert (wd / "job.sbatch").read_text() == expected(wd, **lines)


def test_the_script_has_no_node_task_memory_or_export_line(root, wd):
    survey_job(root, wd, "--account=grp", "--gres=gpu:1", "--exclusive")
    text = (wd / "job.sbatch").read_text()
    directives = [line.split("=")[0] for line in text.splitlines() if line.startswith("#SBATCH")]
    assert directives == [
        "#SBATCH --job-name",
        "#SBATCH --comment",
        "#SBATCH --no-requeue",
        "#SBATCH --time",
        "#SBATCH --partition",
        "#SBATCH --account",
        "#SBATCH --cpus-per-task",
        "#SBATCH --gres",
        "#SBATCH --exclusive",
        "#SBATCH --deadline",
        "#SBATCH --output",
        "#SBATCH --error",
    ]
    head = text.split("umask 077\n")[0]
    assert [word for word in ("--nodes", "--ntasks", "--mem", "--export") if word in head] == []


@pytest.mark.parametrize(
    ("seconds", "clock"), [("60", "00:01:00"), ("899", "00:14:59"), ("900", "00:15:00")]
)
def test_the_time_limit_is_written_as_a_clock(root, wd, seconds, clock):
    survey_job(root, wd, time_limit=seconds, deadline="900")
    assert f"#SBATCH --time={clock}\n" in (wd / "job.sbatch").read_text()


@pytest.mark.parametrize(
    "changed",
    [
        {"index": "0"},
        {"index": "255"},
        {"deadline": "120"},
        {"deadline": "86400"},
        {"cpus": "1"},
        {"cpus": "1024"},
        {"partition": "a"},
        {"partition": "p" * 64},
        {"account": "a" * 128},
        {"gres": "g" * 128},
        {"gpus": "64"},
    ],
)
def test_the_ends_of_each_range_are_accepted(root, wd, changed):
    assert _outcome(survey_job(root, wd, **changed), wd) == (0, b"", True)


# ── refusals ─────────────────────────────────────────────────────────────────

REFUSED = [
    ("partition", ""),
    ("partition", "-lead"),
    ("partition", ".lead"),
    ("partition", "a b"),
    ("partition", "a\nb"),
    ("partition", "a\n#SBATCH --wrap=id"),
    ("partition", "p" * 65),
    ("partition", "p;q"),
    ("partition", "p/q"),
    ("partition", "p,q"),
    ("round", ""),
    ("round", "0123456789a"),
    ("round", "0123456789abc"),
    ("round", "0123456789AB"),
    ("round", "0123456789ag"),
    ("round", "0123456789a\n"),
    ("round", "-123456789ab"),
    ("index", ""),
    ("index", "-1"),
    ("index", "256"),
    ("index", "1.5"),
    ("index", "one"),
    ("index", "1 "),
    ("index", "1\n"),
    ("index", "１"),
    ("time-limit", "59"),
    ("time-limit", "901"),
    ("time-limit", "-60"),
    ("time-limit", "60 "),
    ("time-limit", "2m"),
    ("deadline", "119"),
    ("deadline", "86401"),
    ("deadline", "1e3"),
    ("deadline", "-1320"),
    ("deadline", "13 20"),
    ("cpus", "0"),
    ("cpus", "1025"),
    ("cpus", "-4"),
    ("cpus", "4\n4"),
    ("cpus", "four"),
    ("account", ""),
    ("account", "-a"),
    ("account", "a b"),
    ("account", "a\nb"),
    ("account", "a" * 129),
    ("account", "a;b"),
    ("account", "a/b"),
    ("gres", ""),
    ("gres", "-g"),
    ("gres", "gpu 1"),
    ("gres", "gpu:1\n#SBATCH --wrap=id"),
    ("gres", "g" * 129),
    ("gres", "gpu=1"),
    ("gres", "gpu,mps"),
    ("gpus", ""),
    ("gpus", "0"),
    ("gpus", "65"),
    ("gpus", "-1"),
    ("gpus", "1 "),
    ("gpus", "1\n"),
    ("gpus", "one"),
]


@pytest.mark.parametrize(("name", "value"), REFUSED)
def test_a_value_outside_its_rule_is_refused_and_nothing_is_written(root, wd, name, value):
    proc = survey_job(root, wd, **{name: value})
    assert _outcome(proc, wd) == (helper.EXIT_REFUSED, b"", False)


@pytest.mark.parametrize("name", ["partition", "round", "account", "gres"])
def test_a_value_with_a_leading_dash_as_its_own_word_is_not_taken(root, wd, name):
    proc = survey_job(root, wd, f"--{name}", "-x", **{name: None})
    # argparse reads the word as an option: a usage error, before any check.
    assert _outcome(proc, wd) == (helper.EXIT_USAGE, b"", False)


@pytest.mark.parametrize("name", sorted(OPTIONS))
def test_each_required_option_is_needed(root, wd, name):
    proc = survey_job(root, wd, **{name: None})
    assert _outcome(proc, wd) == (helper.EXIT_USAGE, b"", False)


@pytest.mark.parametrize(
    "extra", [["id"], ["--command=id"], ["--mem=1G"], ["--", "sh", "-c", "id"], ["--part=x"]]
)
def test_the_verb_takes_no_other_word(root, wd, extra):
    assert _outcome(survey_job(root, wd, *extra), wd) == (helper.EXIT_USAGE, b"", False)


def test_gres_with_gpus_is_refused(root, wd):
    proc = survey_job(root, wd, "--gres=gpu:1", "--gpus=1")
    assert _outcome(proc, wd) == (helper.EXIT_REFUSED, b"", False)


def test_an_existing_script_is_refused_and_kept(root, wd):
    (wd / "job.sbatch").write_text("earlier\n")
    proc = survey_job(root, wd)
    assert (proc.returncode, proc.stdout) == (helper.EXIT_REFUSED, b"")
    assert (wd / "job.sbatch").read_text() == "earlier\n"


def test_a_script_name_that_is_a_link_is_not_written_through(root, wd, tmp_path):
    victim = tmp_path / "victim"
    (wd / "job.sbatch").symlink_to(victim)
    proc = survey_job(root, wd)
    assert (proc.returncode != 0, victim.exists()) == (True, False)


@pytest.mark.parametrize("name", ["my steps", "steps#1", "steps'x", "stéps", "steps$HOME", "s=t"])
def test_a_workdir_path_outside_the_charset_is_refused(tmp_path, name):
    root = tmp_path / name
    made = run("mkwd", root, PREFIX)
    workdir = Path(made.stdout.decode().strip())
    proc = survey_job(root, workdir)
    assert (made.returncode, workdir.is_dir()) == (0, True)
    assert _outcome(proc, workdir) == (helper.EXIT_REFUSED, b"", False)


def test_a_workdir_that_is_not_one_of_the_root_is_refused(root, wd, tmp_path):
    other = tmp_path / "elsewhere" / wd.name
    other.mkdir(parents=True)
    link = root / f"{PREFIX}linkname"
    link.symlink_to(other)
    codes = [survey_job(root, target).returncode for target in (other, root, root / "x", link)]
    assert codes == [helper.EXIT_REFUSED] * 4
    assert list(other.iterdir()) == []


def test_a_workdir_that_does_not_exist_is_absent(root, wd):
    gone = root / f"{PREFIX}abcdefgh"
    assert survey_job(root, gone).returncode == helper.EXIT_ABSENT


# ── the collector file ───────────────────────────────────────────────────────


def _plant_nothing(place: Path) -> None:
    """The directory holds the helper alone."""


def _plant_link(place: Path) -> None:
    (place / COLLECTOR.name).symlink_to(COLLECTOR)


def _plant_hard_link(place: Path) -> None:
    shutil.copy(COLLECTOR, place / "other-name.py")
    os.link(place / "other-name.py", place / COLLECTOR.name)


def _plant_text(text: bytes):
    return lambda place: (place / COLLECTOR.name).write_bytes(text)


UNUSABLE = {
    "missing": _plant_nothing,
    "a link": _plant_link,
    "a second name of a file": _plant_hard_link,
    "a directory": lambda place: (place / COLLECTOR.name).mkdir(),
    "over the size": _plant_text(b"#" * 99 + b"\n" + b"pass\n" * (256 * 1024 // 5)),
    "not ascii": _plant_text("print('caf\u00e9')\n".encode()),
    "with a nul": _plant_text(b"pass\n\x00\n"),
    "empty": _plant_text(b""),
    "ending the script early": _plant_text(b"pass\nUMRS_NODE_SURVEY_END\nid\n"),
    "ending the script at its last line": _plant_text(b"pass\nUMRS_NODE_SURVEY_END"),
}


@pytest.mark.parametrize("case", sorted(UNUSABLE))
def test_a_collector_that_is_not_usable_fails_the_verb(root, wd, copy, case):
    UNUSABLE[case](copy.parent)
    proc = survey_job(root, wd, helper_path=copy)
    assert _outcome(proc, wd) == (helper.EXIT_FAILED, b"", False)


@pytest.mark.parametrize(
    "text",
    [
        "pass\n",
        "pass",
        "name = 'UMRS_NODE_SURVEY_END'\n",
        " UMRS_NODE_SURVEY_END\n",
        "#" * (256 * 1024 - 1) + "\n",
    ],
    # Short ids: pytest exports the id in the environment, and Linux refuses
    # to start a child whose environment holds one string this long.
    ids=["plain", "no-final-newline", "end-word-quoted", "end-word-indented", "largest"],
)
def test_a_usable_collector_is_written_whole(root, wd, copy, text):
    (copy.parent / COLLECTOR.name).write_text(text)
    proc = survey_job(root, wd, helper_path=copy)
    body = text if text.endswith("\n") else text + "\n"
    assert _outcome(proc, wd) == (0, b"", True)
    assert (wd / "job.sbatch").read_text() == HEAD.format(
        workdir=wd, account="", gpu="", exclusive=""
    ) + BODY + body + TERMINATOR


def test_the_collector_is_the_one_beside_the_real_helper(root, wd, copy, tmp_path):
    (copy.parent / COLLECTOR.name).write_text("print('beside the helper')\n")
    link = tmp_path / "linked" / "helper.py"
    link.parent.mkdir()
    link.symlink_to(copy)
    (link.parent / COLLECTOR.name).write_text("print('beside the link')\n")
    proc = survey_job(root, wd, helper_path=link)
    assert proc.returncode == 0, proc.stderr
    assert "beside the helper" in (wd / "job.sbatch").read_text()
    assert "beside the link" not in (wd / "job.sbatch").read_text()


# ── the job on a node ────────────────────────────────────────────────────────


class Job:
    """The written script, run as the node's shell runs it."""

    def __init__(self, root: Path, wd: Path, tmp_path: Path) -> None:
        proc = survey_job(root, wd)
        assert proc.returncode == 0, proc.stderr
        self.script = wd / "job.sbatch"
        self.wd = wd
        self.bin = tmp_path / "node-bin"
        self.bin.mkdir()
        # The collector's isolation probe finds these before any real tool:
        # no namespace is made on this machine.
        for name in ("bwrap", "unshare", "mount"):
            (self.bin / name).write_text("#!/bin/sh\nexit 1\n")
            (self.bin / name).chmod(0o755)
        self.mark = tmp_path / "python-ran"

    def python(self, text: str) -> None:
        (self.bin / "python3").write_text(text.format(mark=self.mark, real=sys.executable))
        (self.bin / "python3").chmod(0o755)

    def run(self, cwd: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["/bin/sh", str(self.script)],
            cwd=str(cwd or self.wd),
            env={"PATH": str(self.bin), "HOME": str(self.bin)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=280,
            check=False,
        )

    def reply(self) -> str:
        return (self.wd / "reply" / "output.json").read_text()


@pytest.fixture
def job(root: Path, wd: Path, tmp_path: Path) -> Job:
    return Job(root, wd, tmp_path)


def test_the_job_writes_a_reply_with_the_contract_keys(job):
    job.python('#!/bin/sh\nexec "{real}" "$@"\n')
    proc = job.run()
    text = job.reply()
    answer = json.loads(text)
    assert proc.returncode == 0, proc.stderr
    assert (sorted(answer), answer["format"], answer["collector"]) == (
        ANSWER_KEYS,
        1,
        "slurm-node/2",
    )
    assert text == json.dumps(answer, sort_keys=True) + "\n"
    shapes = (sorted(answer["cpu"]), [sorted(row) for row in answer["scratch"]])
    assert shapes == (
        ["arch", "cores", "isa", "model", "sockets", "threads"],
        [["free_bytes", "role", "total_bytes", "type"]],
    )
    assert sorted(path.name for path in job.wd.iterdir()) == [
        "in",
        "job.sbatch",
        "log",
        "out",
        "reply",
        "src",
    ]


def test_without_python3_the_job_writes_the_fixed_line(job):
    proc = job.run()
    assert (proc.returncode, job.reply()) == (0, NO_PYTHON_LINE)


def test_with_a_python3_that_is_too_old_the_job_writes_the_same_line(job):
    job.python(OLD_PYTHON)
    proc = job.run()
    assert (proc.returncode, job.reply(), job.mark.exists()) == (0, NO_PYTHON_LINE, False)


@pytest.mark.parametrize("python", ["none", "old", "real"])
def test_outside_a_workdir_of_its_own_the_job_writes_nothing(job, tmp_path, python):
    if python == "old":
        job.python(OLD_PYTHON)
    if python == "real":
        job.python('#!/bin/sh\nexec "{real}" "$@"\n')
    victim = tmp_path / "victim"
    victim.mkdir()
    shared = tmp_path / "shared-tmp"
    shared.mkdir()
    (shared / "reply").symlink_to(victim)
    proc = job.run(cwd=shared)
    assert (proc.returncode, list(victim.iterdir())) == (1, [])
    assert sorted(path.name for path in shared.iterdir()) == ["reply"]
    assert list((job.wd / "reply").iterdir()) == []


def test_in_a_directory_without_a_reply_directory_the_job_writes_nothing(job, tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "reply").write_text("a file, not a directory\n")
    proc = job.run(cwd=bare)
    assert (proc.returncode, (bare / "reply").read_text()) == (1, "a file, not a directory\n")


# ── the other verbs ──────────────────────────────────────────────────────────


@pytest.fixture
def slurm(tmp_path: Path) -> tuple:
    """A PATH with a fake squeue, sacct and sbatch, and their answers."""
    bin_dir = tmp_path / "slurm-bin"
    state = tmp_path / "slurm-state"
    for path in (bin_dir, state):
        path.mkdir()
    for name in ("squeue", "sacct", "sbatch"):
        (bin_dir / name).write_text(FAKE_SLURM.format(state=state))
        (bin_dir / name).chmod(0o755)
        (state / f"{name}.out").write_text("")
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}, state


def test_find_jobs_takes_the_name_of_a_survey_job(slurm):
    env, state = slurm
    name = f"umrs-checkup-{ROUND}-7"
    (state / "squeue.out").write_text(f"41|PENDING|{name}|/r/wd|umrs-checkup:{ROUND}\n")
    (state / "sacct.out").write_text(f"40|COMPLETED|{name}|/r/wd0|\n")
    proc = run("find-jobs", name, env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.decode().splitlines() == [
        f"40 COMPLETED {name} - /r/wd0",
        f"41 PENDING {name} umrs-checkup:{ROUND} /r/wd",
    ]


@pytest.mark.parametrize(
    "name", ["umrs-step-wf-s1", f"umrs-checkup-{ROUND}-0", "umrs-checkup-ffffffffffff-255"]
)
def test_find_jobs_takes_step_and_survey_names(slurm, name):
    assert run("find-jobs", name, env=slurm[0]).returncode == 0


@pytest.mark.parametrize(
    "name",
    [
        "some-other-job",
        "umrs-step-",
        "umrs-checkup",
        f"umrs-checkup-{ROUND}",
        f"umrs-checkup-{ROUND}-",
        f"umrs-checkup-{ROUND}-1234",
        f"umrs-checkup-{ROUND}-1-x",
        f"umrs-checkup-{ROUND}-x",
        "umrs-checkup-0123456789AB-1",
        "umrs-checkup-0123456789a-1",
        "umrs-checkup-0123456789abc-1",
        f"umrs-checkup-{ROUND}-1,umrs-step-x",
        f"x-umrs-checkup-{ROUND}-1",
        f"umrs-checkup-{ROUND}-1\n",
    ],
)
def test_find_jobs_still_refuses_any_other_name(slurm, name):
    assert run("find-jobs", name, env=slurm[0]).returncode == helper.EXIT_REFUSED


def test_submit_takes_the_written_script(root, wd, slurm):
    env, state = slurm
    (state / "sbatch.out").write_text("4242\n")
    assert survey_job(root, wd).returncode == 0
    proc = run("submit", root, wd, env=env)
    assert (proc.returncode, proc.stdout) == (0, b"4242\n")


def test_the_allow_list_holds_fifteen_verbs_and_the_docstring_says_so():
    verbs = helper._parser()._subparsers._group_actions[0].choices
    assert (len(verbs), "survey-job" in verbs) == (15, True)
    assert "fifteen verbs" in helper.__doc__
    assert "fourteen" not in helper.__doc__
