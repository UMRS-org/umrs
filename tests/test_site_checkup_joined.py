"""The check-up end to end (ADR-141 D-2 to D-4), every part joined.

The real routes, store twin, record builder, checkers, round driver and
remote step executor run the real helper and the real collector. Only the
cluster is fake: the SSH hop is a local process, ``sinfo`` and the module
function print planted text, and ``sbatch`` runs the survey job script the
helper composed, on this machine, and reports it through the states a test
asks for.

PATH holds two directories and nothing of this machine: the fake login
node's tools and the fake Slurm. The node's ``bwrap``, ``unshare`` and
``mount`` are fakes there too, found before any real one: the collector's
isolation probe never makes a namespace on this machine. Its ``bash`` stands in for the login shell
(it reads the scratch HOME's profile) and passes every other call to the
real one unchanged; no real login shell is started. The round runs in the
request, with an injected clock and a sleep that does not wait, so no thread
is left behind.
"""

from __future__ import annotations

import json
import shutil
import socket
import sys
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from step_lane_harness import Cluster, make_cluster
from test_site_checkup import _lane, _site
from test_step_helper_survey import SECRET, Site
from umrs.api import site_capabilities as api
from umrs.server import site_capability_store as stores
from umrs.server.site_checkup import build_record, checked_survey, execution_flags
from umrs.server.site_checkup_round import run_round

_ADMIN = {
    "X-User-ID": "root",
    "X-Verified-Project-ID": "proj-a",
    "X-Verified-Is-Admin": "true",
}
_USER = {"X-User-ID": "alice", "X-Verified-Project-ID": "proj-a"}
_GET = "/umrs/sites/me/capabilities"
_POST = "/umrs/sites/me/checkup"
_CODE = "x-platform-error-code"
_START = 1_800_000_000.0
#: Longer than the wait between two rounds.
_LATER = 700.0
#: The first job id of the fake Slurm: odd, so no byte count equals it.
_FIRST_JOB = 7770777

#: The login shell of the fake node for ``-lc``; any other call (the SSH hop,
#: the job script) goes to the real bash as it is.
SHELL = """#!{real}
if [[ "$1" != "-lc" ]]; then
  exec "{real}" "$@"
fi
exec "{real}" --noprofile --norc -c '. "$HOME/.bash_profile"; eval "$1"' bash "$2"
"""
PYTHON3 = '#!/bin/sh\nexec "{real}" "$@"\n'
#: A namespace tool of the fake node: it writes down what it was asked for,
#: prints text the record must never hold, and makes nothing.
PROBE_TOOL = """#!/bin/sh
printf '%s\\n' "$*" > "$FAKE_SITE/{name}.args"
echo 'planted-probe-text /home/planted'
echo 'planted-probe-text $(id)' >&2
exit {code}
"""


class _Clock:
    """The time the route and the round read; ``step`` seconds pass at each
    reading."""

    def __init__(self) -> None:
        self.t = _START
        self.step = 0.0

    def __call__(self) -> float:
        self.t += self.step
        return self.t


@dataclass
class _World:
    client: TestClient
    cluster: Cluster
    site: Site
    executor: Any
    clock: _Clock
    records: dict[str, dict] = field(default_factory=dict)
    rounds: dict[str, dict] = field(default_factory=dict)
    partition: str = "cpu"

    def run(self, executor: Any, store: Any, targets: list, round_id: str) -> None:
        """The round, in the caller's thread, without waiting."""
        run_round(executor, store, targets, round_id, now=self.clock, sleep=lambda _s: None)

    def post(self) -> Any:
        return self.client.post(_POST, headers=_ADMIN)

    def served(self) -> dict:
        return self.client.get(_GET, headers=_USER).json()

    def entry(self, partition: str = "cpu") -> dict:
        return self.served()["record"]["compute"][partition]

    def part(self, partition: str = "cpu") -> dict:
        return self.rounds["s"]["partitions"][partition]


def _login_node(tmp_path, monkeypatch, cluster: Cluster) -> Site:
    """A fake login node whose PATH is its own tools and the fake Slurm."""
    site = Site(tmp_path / "login")
    site.script("bash", SHELL.format(real=shutil.which("bash")))
    site.script("python3", PYTHON3.format(real=sys.executable))
    site.tool("gcc", "gcc (GCC) 12.2.0\n")
    site.script("bwrap", PROBE_TOOL.format(name="bwrap", code=0))
    site.script("unshare", PROBE_TOOL.format(name="unshare", code=1))
    site.script("mount", PROBE_TOOL.format(name="mount", code=0))
    for name, value in site.env().items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PATH", f"{site.bin}:{cluster.tmp / 'fakebin'}")
    return site


def _routes(monkeypatch, world: _World) -> None:
    """The real routes over the real modules, for an admin of venue ``s``."""
    monkeypatch.setenv("UMRS_AUTH_MODE", "mvp")
    monkeypatch.delenv(api.MAX_AGE_ENV, raising=False)
    monkeypatch.delenv("UMRS_VENUE_ADMIN", raising=False)
    monkeypatch.setattr(stores, "_venue", lambda: "s")
    stores.set_site_capability_store_factory(
        lambda venue: stores.InMemorySiteCapabilityStore(venue, world.records, world.rounds)
    )
    monkeypatch.setattr(api, "_load_site", lambda: _site(_lane(partition=world.partition)))
    monkeypatch.setattr(api, "_lane_available", lambda: True)
    monkeypatch.setattr(api, "_executor", lambda: world.executor)
    monkeypatch.setattr(api, "_now", world.clock)
    monkeypatch.setattr(api, "_run_round_thread", world.run)


@pytest.fixture
def world(tmp_path, monkeypatch) -> Any:
    cluster = make_cluster(tmp_path, monkeypatch)
    (cluster.state / "jobs.json").write_text(json.dumps({"next": _FIRST_JOB, "jobs": {}}))
    cluster.behave(real_job=True)
    site = _login_node(tmp_path, monkeypatch, cluster)
    app = FastAPI()
    app.include_router(api.router)
    made = _World(TestClient(app), cluster, site, cluster.executor(), _Clock())
    _routes(monkeypatch, made)
    yield made
    stores.set_site_capability_store_factory(None)


def _leaves(value: Any) -> list:
    """Every key and every scalar of a JSON value."""
    if isinstance(value, dict):
        return [x for pair in value.items() for part in pair for x in _leaves(part)]
    if isinstance(value, list):
        return [x for item in value for x in _leaves(item)]
    return [value]


# ── one measured partition ───────────────────────────────────────────────


def test_a_declared_partition_is_measured_by_a_real_job(world) -> None:
    posted = world.post()
    entry = world.entry()
    facts = entry["facts"]
    counts = (facts["cpu"]["threads"], facts["memory"]["total_bytes"], facts["gpu_devices"])
    assert posted.status_code == 200, posted.text
    assert (entry["state"], entry["reason"], entry["collector"]) == ("measured", "", "slurm-node/2")
    assert (entry["measured_at"], entry["last_attempt"]) == ("2027-01-15T08:00:00Z", None)
    assert set(facts) >= {"cpu", "memory", "scratch", "gpus", "interconnect", "errors"}
    assert [type(count) for count in counts] == [int, int, int]
    assert [row["role"] for row in facts["scratch"]] == ["tmp"] * len(facts["scratch"])


def test_the_job_is_the_helpers_script_and_its_workdir_is_removed(world) -> None:
    world.post()
    job = world.cluster.jobs()[str(_FIRST_JOB)]
    verbs = world.cluster.helper_verbs()
    assert (job["name"], job["partition"]) == (
        f"umrs-checkup-{world.rounds['s']['round']}-0",
        "cpu",
    )
    assert verbs[:4] == ["survey", "mkwd", "survey-job", "submit"]
    assert (verbs[-2:], world.cluster.workdirs()) == (["read-reply", "rmwd"], [])
    assert (world.part()["phase"], world.rounds["s"]["state"]) == ("done", "done")


def test_the_served_body_holds_nothing_private(world) -> None:
    world.post()
    part = world.part()
    text = world.client.get(_GET, headers=_USER).text
    paths = (part["workdir"], str(world.cluster.root), world.rounds["s"]["round"], SECRET)
    exact = {part["job_id"], int(part["job_id"]), socket.gethostname()}
    assert part["job_id"] == str(_FIRST_JOB)
    assert part["workdir"].startswith(f"{world.cluster.root}/checkup-")
    assert [private for private in paths if private in text] == []
    assert exact.intersection(_leaves(json.loads(text))) == set()
    assert str(world.site.home) not in text


def test_the_node_answers_the_isolation_probe_and_the_record_shows_it(world) -> None:
    world.post()
    facts = world.entry()["facts"]
    asked = {
        name: (world.site.state / f"{name}.args").read_text().split()
        for name in ("bwrap", "unshare")
    }
    served = world.client.get(_GET, headers=_USER).text
    assert facts["isolation"] == {"bwrap": True, "unshare": False}
    assert "isolation" not in facts["errors"]
    assert (asked["bwrap"][:5], asked["bwrap"][-1]) == (
        ["--unshare-user", "--ro-bind", "/", "/", "--tmpfs"],
        "/bin/true",
    )
    assert asked["unshare"][:3] == ["--user", "--map-root-user", "--mount"]
    assert asked["unshare"][3:9] == [
        str(world.site.bin / "mount"),
        "-n",
        "-i",
        "-t",
        "tmpfs",
        "tmpfs",
    ]
    # The home directory is the tools' argument and no part of the record.
    assert (asked["bwrap"][5], asked["bwrap"][5] in served) == (asked["unshare"][9], False)
    assert ("planted-probe-text" in served, (world.site.state / "mount.args").exists()) == (
        False,
        False,
    )


def test_the_measured_isolation_changes_no_execution_flag(world) -> None:
    flags = world.post().json()["flags"]
    assert world.entry()["facts"]["isolation"]["bwrap"] is True
    assert (flags, world.served()["record"]["flags"]) == (
        execution_flags(_site(_lane(partition="cpu"))),
        flags,
    )


# ── the request does not wait; one round at a time ───────────────────────


def test_the_post_answers_pending_and_a_second_post_is_refused(world, monkeypatch) -> None:
    held: list[tuple] = []
    monkeypatch.setattr(api, "_run_round_thread", lambda *args: held.append(args))

    posted = world.post()
    second = world.post()
    surveys = world.cluster.helper_verbs().count("survey")
    assert posted.json()["record"]["compute"]["cpu"]["state"] == "pending"
    assert (world.entry()["state"], world.cluster.calls("sbatch")) == ("pending", [])
    assert (second.status_code, second.headers[_CODE]) == (409, "workflows.conflict")
    assert (surveys, len(held)) == (1, 1)

    world.run(*held[0])
    assert world.entry()["state"] == "measured"


def test_a_post_just_after_a_round_is_refused_before_any_survey(world) -> None:
    world.post()
    measured = world.served()
    again = world.post()
    assert (again.status_code, again.headers[_CODE]) == (409, "workflows.conflict")
    assert world.cluster.helper_verbs().count("survey") == 1
    assert world.served() == measured


# ── what a round stores when it cannot measure ───────────────────────────


def test_a_node_without_python3_ends_as_no_python(world) -> None:
    (world.site.bin / "python3").unlink()
    world.post()
    entry = world.entry()
    assert (entry["state"], entry["reason"], entry["facts"]) == ("not_measured", "no_python", None)
    assert entry["last_attempt"] == {"reason": "no_python", "at": "2027-01-15T08:00:00Z"}
    assert (len(world.cluster.jobs()), world.cluster.workdirs()) == (1, [])


def test_a_partition_the_login_survey_does_not_list_is_unavailable(world) -> None:
    world.partition = "wide"
    posted = world.post()
    entry = world.entry("wide")
    assert posted.json()["record"]["compute"]["wide"] == entry
    assert (entry["state"], entry["reason"], entry["facts"]) == (
        "not_measured",
        "unavailable",
        None,
    )
    assert (world.cluster.calls("sbatch"), world.cluster.workdirs()) == ([], [])
    assert (world.cluster.helper_verbs(), world.rounds["s"]["state"]) == (["survey"], "done")


def test_a_job_queued_past_the_deadline_keeps_the_earlier_facts(world) -> None:
    world.post()
    first = world.entry()
    world.clock.t += _LATER
    world.clock.step = 50.0
    world.cluster.behave(real_job=True, states=["PENDING"])

    posted = world.post()
    entry = world.entry()
    kept = ("state", "reason", "measured_at", "collector", "facts", "node_groups")
    assert posted.json()["record"]["compute"]["cpu"] == {**first, "state": "pending"}
    assert [entry[key] for key in kept] == [first[key] for key in kept]
    assert (first["state"], entry["last_attempt"]["reason"]) == ("measured", "queue")
    assert entry["last_attempt"]["at"] > first["measured_at"]
    assert len(world.cluster.calls("scancel")) == 1
    assert (len(world.cluster.jobs()), world.cluster.workdirs()) == (2, [])


# ── the login part ───────────────────────────────────────────────────────


def test_the_login_part_is_measured_stored_and_served(world) -> None:
    assert world.served()["status"] == "never"
    posted = world.post().json()
    body = world.served()
    login = body["record"]["login"]
    measured = (login["partitions"][0]["name"], login["modules"]["names"], login["errors"])
    stored = (body["record"]["format"], body["record"]["collector"])
    assert (body["site"], body["status"], stored) == ("s", "measured", (2, "slurm-login/1"))
    assert (posted["record"]["login"], posted["flags"]) == (login, body["record"]["flags"])
    assert measured == ("cpu", ["gcc/12.2.0", "openmpi/4.1.5"], [])
    assert {"name": "gcc", "kind": "compiler", "version": "gcc (GCC) 12.2.0"} in login["tools"]


def test_the_helpers_answer_passes_the_server_check_unchanged(world) -> None:
    answer, text = world.site.survey()
    assert checked_survey(text) == answer
    record = build_record("front-a", answer, {}, measured_at="2026-12-29T00:00:00Z")
    again = build_record("front-a", checked_survey(text), {}, measured_at="2027-01-01T00:00:00Z")
    assert record["digest"] == again["digest"]


def test_a_survey_without_partitions_keeps_the_earlier_record(world) -> None:
    world.post()
    first = world.served()
    (world.site.bin / "sinfo").unlink()
    world.clock.t += _LATER

    refused = world.post()
    assert (refused.status_code, refused.headers[_CODE]) == (502, "workflows.bad_gateway")
    assert first["record"]["compute"]["cpu"]["state"] == "measured"
    assert world.served() == first
    assert len(world.cluster.jobs()) == 1


def test_a_helper_that_refuses_its_root_stores_nothing(world) -> None:
    world.executor.workdir_root = "relative/root"
    refused = world.post()
    assert refused.status_code == 502
    assert "relative/root" not in refused.text
    assert (world.served()["status"], world.rounds) == ("never", {})
