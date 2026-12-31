"""ADR-141 slice 4: the native build job (gate v6).

The durable job of one signed build message, driven over the gate double
(``gated_gate_double.py`` run as a local command in place of ssh): the verbs
in order, the bytes staged and stored, the build envelope, the four endings
(built, a failed stage, TIMEOUT, no isolated namespace), the fixed error
texts, the usage ledger's lane, the re-attach after a server restart, the
cancel leg, and the rule that only the build commit route makes such a job.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from step_lane_harness import FakeS3
from umrs.hpc_accounts.usage_ledger import LedgerRefused, get_usage_ledger
from umrs.jobs import native_build as nb
from umrs.jobs.models import DEFAULT_BACKOFFS, AttemptStatus, JobType, RestartPolicy
from umrs.jobs.store import DuplicateJobError
from umrs.jobs.tries import never_began
from umrs.server import gated_step_lane as gsl
from umrs.server import native_build_lane as lane
from umrs.server.job_tracking_handler import spec_resource_refusal

from umrs_protocol import hpc_gate

DOUBLE = str(Path(__file__).resolve().parent / "gated_gate_double.py")
RUN = "wf-0123456789ab"
BUCKET = "builds-out"
SRC = {"CMakeLists.txt": b"project(demo C)\n", "src/main.c": b"int main(void){return 0;}\n"}
PREFIX = "native_build_failed: "
HOSTILE = "/lustre/home/zed/secret on node17.cluster.example"


def _body() -> dict[str, Any]:
    now = int(time.time())
    files = [hpc_gate.src_file_entry(path, data) for path, data in sorted(SRC.items())]
    spec = {
        "system": "cmake",
        "source_dir": ".",
        "modules": ["gcc/13.2.0"],
        "compilers": {"c": "gcc", "cxx": "", "fortran": ""},
        "flags": {"c": ["-O2"], "cxx": [], "fortran": [], "ld": []},
        "defines": [],
        "targets": [],
        "install": True,
    }
    return {
        "v": 1, "type": "build", "site": "site-x", "principal": "alice", "login": "alice_hpc",
        "account": "grp-a", "project": "p1", "workflow": "demo", "version": "1.0.0",
        "source_sha256": "a" * 64, "run_id": RUN, "output_bucket": BUCKET,
        "site_profile_sha256": "b" * 64, "record_digest": "c" * 64, "plan_digest": "d" * 64,
        "src_manifest": {"files": files},
        "resources": {"partition": "cpu", "cpus": 4, "mem": "", "time": 600},
        "build": spec, "nonce": secrets.token_hex(16), "issued": now, "expires": now + 3600,
        "max_run_seconds": 7200,
    }  # fmt: skip


def _spec(**over: Any) -> dict[str, str]:
    payload = hpc_gate.canonical_bytes({**_body(), **over})
    return {
        "build_b64": base64.b64encode(payload).decode(),
        "signature": "an armored signature, never checked by the server",
        "plan_id": "plan-0123456789abcdef01234567",
        "project": "p1",
        "principal": "alice",
    }


class _Store:
    """The few calls of the job store a build makes."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.queued: list[str] = []
        self.metrics: dict[str, dict[str, Any]] = {}
        self.owner = "alice"

    def create_job(self, **kwargs: Any) -> str:
        if self.created:
            raise DuplicateJobError("job-1")
        self.created.append(kwargs)
        return "job-1"

    def enqueue_job(self, job_id: str) -> None:
        self.queued.append(job_id)

    def get_job(self, _job_id: str) -> Any:
        return SimpleNamespace(user_id=self.owner)

    def update_attempt_metrics(self, attempt_id: str, metrics: dict[str, Any]) -> None:
        self.metrics.setdefault(attempt_id, {}).update(metrics)


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A gate double, a registered tree, an object store and a job store."""
    state, src = tmp_path / "gate", tmp_path / "src"
    state.mkdir()
    for path, data in SRC.items():
        (src / path).parent.mkdir(parents=True, exist_ok=True)
        (src / path).write_bytes(data)
    gsl.set_transport_factory(
        lambda _venue, _user, _login: gsl.GateTransport(
            lambda verb, args: [sys.executable, DOUBLE, str(state), verb, *args]
        )
    )
    parts = {
        "cpu": {"arch": "x86_64", "max_cpus": 64, "max_time": 3600, "mem": True, "exclusive": False}
    }
    profile = {"build": {"partitions": parts}}
    monkeypatch.setattr(
        "umrs.hpc_accounts.site_profile.published", lambda _s: (profile, b"", "sha")
    )
    monkeypatch.setattr("umrs.server.step_staging._personal_owner", {BUCKET: "alice"}.get)
    made = SimpleNamespace(state=state, s3=FakeS3(), store=_Store(), src=src)
    monkeypatch.setattr(lane, "_venue", lambda: "site-x")
    monkeypatch.setattr(lane, "_s3", lambda _build: made.s3)
    monkeypatch.setattr(lane, "_source_dir", lambda _build: str(src))
    monkeypatch.setattr(lane, "_job_store", lambda: made.store)
    monkeypatch.setattr(lane.BuildLane, "job_store", staticmethod(lambda: made.store))
    monkeypatch.setattr(lane, "_record", lambda: None)
    monkeypatch.setattr(lane, "POLL_SECONDS", 0.0)
    monkeypatch.setattr(lane, "_sleep", lambda _s: None)
    yield made
    gsl.set_transport_factory(None)


def _plan(site: Any, **plan: Any) -> None:
    (site.state / "plan.json").write_text(json.dumps(plan))


def _verbs(site: Any) -> list[str]:
    path = site.state / "calls.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    return [json.loads(line)["line"][0] for line in lines]


def _job(**over: Any) -> Any:
    return SimpleNamespace(
        job_id="job-1",
        user_id="alice",
        project_id="p1",
        job_type=JobType.NATIVE_BUILD,
        spec=_spec(**over),
    )


def _attempt(ref: str = "") -> Any:
    return SimpleNamespace(attempt_id="att-1", metrics={}, backend_ref=ref, started_at=None)


def _place(job: Any, attempt: Any) -> str:
    attempt.backend_ref = asyncio.run(nb.NativeBuildBackend().submit_job(job, attempt))
    return attempt.backend_ref


def _watch(job: Any, attempt: Any) -> Any:
    """Poll as the monitor does until the attempt has ended."""
    checker = nb.NativeBuildStatusChecker()
    for _ in range(400):
        result = asyncio.run(checker.check_status(attempt, job))
        if result.status != "running":
            return result
        time.sleep(0.02)
    raise AssertionError("the build never ended")


def _build(site: Any, **plan: Any) -> tuple[Any, Any]:
    """One build from commit to its end; ``(result, attempt metrics)``."""
    _plan(site, **plan)
    job, attempt = _job(), _attempt()
    _place(job, attempt)
    return _watch(job, attempt), site.store.metrics.get("att-1", {})


def _hashed(key: str, data: bytes) -> dict[str, Any]:
    return {"key": key, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


# ── the four endings ─────────────────────────────────────────────────────────


def test_a_built_build_is_staged_submitted_collected_and_removed(site) -> None:
    result, metrics = _build(site, build="built")
    verbs = _verbs(site)
    assert verbs[:4] == ["lookup", "mkwd", "stage-in", "submit"]
    assert [v for v in verbs[4:] if v != "status"] == [
        "usage", "read-reply", "collect-out", "hello", "rmwd",
    ]  # fmt: skip
    assert (result.status, result.exit_reason) == ("succeeded", "success")
    assert metrics["slurm_state"] == "COMPLETED"


def test_a_built_build_stages_the_source_and_sends_only_the_build_envelope(site) -> None:
    _build(site, build="built")
    gate = json.loads((site.state / "state.json").read_text())
    (wd,) = gate["wds"].values()
    members = sorted(member[0] for member in wd["members"])
    envelope = gate["envelopes"][0]
    assert (members, set(envelope), set(envelope["build"])) == (
        ["src/CMakeLists.txt", "src/src/main.c"],
        {"build"},
        {"payload", "signature"},
    )


def test_the_outputs_land_under_the_runs_build_prefix_and_are_hashed_here(site) -> None:
    _result, metrics = _build(site, build="built")
    log, tar = f"runs/{RUN}/build/build.log", f"runs/{RUN}/build/artefact/artefact.tar"
    assert sorted(site.s3.objects) == [(BUCKET, tar), (BUCKET, log)]
    outputs = metrics["build_receipt"]["recorded_by_umrs"]["outputs"]
    stored = [site.s3.objects[(BUCKET, key)] for key in (tar, log)]
    assert outputs == [_hashed(tar, stored[0]), _hashed(log, stored[1])]
    refs = [a["source_ref"] for a in metrics["artifacts"]]
    assert refs == [f"s3://{BUCKET}/{tar}", f"s3://{BUCKET}/{log}"]


def test_a_built_builds_receipt_has_the_three_classes(site) -> None:
    _result, metrics = _build(site, build="built", hello={"gate_sha256": "f" * 64})
    receipt = metrics["build_receipt"]
    assert (receipt["outcome"], receipt["signed"]["plan_digest"]) == ("built", "d" * 64)
    assert receipt["reported_by_job"]["label"] == "reported by the job; UMRS did not observe it"
    assert receipt["reported_by_job"]["compilers"]["c"] == {"name": "gcc", "version": "13.2.0"}
    gate = receipt["recorded_by_umrs"]["gate_reported"]
    assert (gate["state"], gate["alloc_cpus"], gate["gate_sha256"]) == ("COMPLETED", 4, "f" * 64)


def test_a_failed_stage_fails_the_job_in_fixed_words(site) -> None:
    result, metrics = _build(site, build="failed", stage="configure", exit_status=3)
    assert (result.status, result.exit_reason) == (
        "failed",
        PREFIX + "the build failed at stage configure with exit status 3",
    )
    receipt = metrics["build_receipt"]
    assert (receipt["outcome"], receipt["reported_by_job"]["stage"]) == ("failed", "configure")
    assert [o["key"] for o in receipt["recorded_by_umrs"]["outputs"]] == [
        f"runs/{RUN}/build/build.log"
    ]
    assert "rmwd" in _verbs(site)


def test_a_timed_out_build_leaves_no_report_no_outputs_and_no_log_tail(site) -> None:
    result, metrics = _build(site, build="TIMEOUT", tail=f"cc1: {HOSTILE}")
    assert (
        result.exit_reason
        == PREFIX + "the build job ended TIMEOUT; it left no report and no outputs"
    )
    verbs = _verbs(site)
    assert ("read-reply" in verbs, "collect-out" in verbs, "rmwd" in verbs) == (False, False, True)
    receipt = metrics["build_receipt"]
    assert (receipt["reported_by_job"], receipt["recorded_by_umrs"]["outputs"]) == (None, [])
    assert (metrics["artifacts"], site.s3.objects) == ([], {})
    assert "zed" not in json.dumps(metrics) + result.exit_reason


def test_no_isolated_namespace_is_named_by_its_closed_word_only(site) -> None:
    result, metrics = _build(site, build="no_namespace")
    assert result.exit_reason == (
        PREFIX
        + "the build job ended FAILED (no_isolated_namespace); it left no report and no outputs"
    )
    gate = metrics["build_receipt"]["recorded_by_umrs"]["gate_reported"]
    assert (gate["state"], gate["fatal"]) == ("FAILED", "no_isolated_namespace")
    assert "node 0" not in json.dumps(metrics) + result.exit_reason


def test_a_report_of_hostile_text_never_reaches_the_receipt_or_the_error(site) -> None:
    result, metrics = _build(
        site, build="built", reply={"type": "build-report", "outcome": HOSTILE}
    )
    assert result.exit_reason == PREFIX + "the build failed at stage unknown with exit status 0"
    assert "zed" not in json.dumps(metrics)


# ── refusals: fixed words, nothing of the gate's text ────────────────────────


def _refused(site: Any, **plan: Any) -> str:
    _plan(site, **plan)
    with pytest.raises(nb.NativeBuildError) as caught:
        _place(_job(), _attempt())
    return str(caught.value)


def test_a_gate_refusal_is_named_and_its_detail_is_not_repeated(site) -> None:
    text = _refused(site, refuse={"submit": ["src_mismatch", HOSTILE]})
    assert text == PREFIX + "the gate refused the build (src_mismatch)"
    assert _verbs(site)[-1] == "rmwd"
    rows = get_usage_ledger().tables["rows"]
    assert [r["state"] for r in rows] == ["pending", "not_submitted"]


def test_an_unknown_refusal_name_is_not_repeated_either(site) -> None:
    text = _refused(site, refuse={"mkwd": [HOSTILE, HOSTILE]})
    assert text == PREFIX + "the build could not be handed to the gate"


def test_a_changed_source_file_is_not_staged_as_signed(site) -> None:
    (site.src / "src" / "main.c").write_bytes(b"int main(void){return 1;}\n")
    _plan(site)
    with pytest.raises(nb.NativeBuildError) as caught:
        _place(_job(), _attempt())
    assert "submit" not in _verbs(site)
    assert str(caught.value).startswith(PREFIX)


def test_a_message_for_another_person_or_site_reaches_no_gate(site) -> None:
    job = _job(principal="mallory")
    with pytest.raises(nb.NativeBuildError, match="another site, person or project"):
        _place(job, _attempt())
    assert _verbs(site) == []


def test_a_bucket_that_is_not_the_persons_sends_nothing(site, monkeypatch) -> None:
    monkeypatch.setattr("umrs.server.step_staging._personal_owner", {BUCKET: "zed"}.get)
    text = _refused(site)
    assert text == PREFIX + "the output bucket is not this person's to write"
    assert _verbs(site) == ["lookup"]


# ── the usage ledger ─────────────────────────────────────────────────────────


def test_a_build_is_ledgered_in_its_own_lane(site) -> None:
    _build(site, build="built")
    rows = get_usage_ledger().tables["rows"]
    assert [r["state"] for r in rows] == ["pending", "submitted", "COMPLETED"]
    assert {r["lane"] for r in rows} == {"native_build"}
    last = rows[-1]
    assert (last["person"], last["step"], last["method"], last["source"]) == (
        "alice", "build", "gated_key", "gate_usage",
    )  # fmt: skip
    assert (rows[0]["alloc_cpus"], rows[0]["alloc_gpus"], rows[0]["elapsed_s"]) == (4, 0, 600)


def test_a_ledger_refusal_sends_nothing_and_keeps_its_own_words(site, monkeypatch) -> None:
    def refuse(*_a: Any, **_k: Any) -> None:
        raise LedgerRefused("hpcaccess.ledger_unavailable", "the ledger is down")

    monkeypatch.setattr("umrs.hpc_accounts.usage_ledger.write_pending", refuse)
    _plan(site)
    with pytest.raises(LedgerRefused, match="hpcaccess.ledger_unavailable"):
        _place(_job(), _attempt())
    assert _verbs(site) == ["lookup"]


def test_a_partition_the_profile_does_not_offer_sends_nothing(site) -> None:
    _plan(site)
    job = _job(resources={"partition": "gpu", "cpus": 4, "mem": "", "time": 600})
    with pytest.raises(nb.NativeBuildError, match="offers no such build partition"):
        _place(job, _attempt())
    assert _verbs(site) == ["lookup"]


# ── a server restart, a lost connection, a cancel ────────────────────────────


def test_after_a_restart_the_next_attempt_adopts_the_gates_job(site) -> None:
    _plan(site, nonce={"job_id": "4242", "wd": "wd-kept", "state": "RUNNING"}, build="built")
    job, attempt = _job(), _attempt()
    assert _place(job, attempt) == "native_build|wd=wd-kept|slurm=4242"
    assert _verbs(site) == ["lookup"]
    assert [r["state"] for r in get_usage_ledger().tables["rows"]] == ["submitted"]


def test_a_restart_costs_a_watched_build_no_try() -> None:
    job = SimpleNamespace(job_type=JobType.NATIVE_BUILD)
    watched = SimpleNamespace(
        status=AttemptStatus.RUNNING, status_detail=nb.RUNNING_DETAIL, metrics={}
    )
    ended = SimpleNamespace(status=AttemptStatus.RUNNING, status_detail="failed", metrics={})
    assert (never_began(job, watched, [watched]), never_began(job, ended, [ended])) == (True, False)
    assert DEFAULT_BACKOFFS[JobType.NATIVE_BUILD] == {"delays": [], "max_attempts": 1}


def test_a_watched_build_reports_the_one_detail_the_restart_rule_reads(site) -> None:
    _plan(site, states=["RUNNING"])
    job, attempt = _job(), _attempt()
    _place(job, attempt)
    result = asyncio.run(nb.NativeBuildStatusChecker().check_status(attempt, job))
    assert (result.status, result.status_detail) == ("running", nb.RUNNING_DETAIL)


def test_a_lost_connection_while_collecting_is_read_again(site) -> None:
    result, metrics = _build(site, build="built", fail={"collect-out": 255})
    assert result.status == "succeeded"
    assert _verbs(site).count("collect-out") == 2
    assert len(metrics["build_receipt"]["recorded_by_umrs"]["outputs"]) == 2


def test_a_cancelled_durable_job_is_cancelled_at_the_gate(site) -> None:
    _plan(site, states=["RUNNING"])
    _place(_job(), _attempt())
    lane._on_cancel("job-1")
    lane._on_cancel("job-of-another-kind")
    lane._STOPS.submit(lambda: None).result(timeout=30)
    assert _verbs(site)[-2:] == ["status", "cancel"]


def test_a_build_this_process_does_not_watch_is_cancelled_from_the_stored_reference(
    site, monkeypatch
) -> None:
    """A cancel soon after a restart, or in another worker."""
    _plan(site, states=["RUNNING"])
    job, attempt = _job(), _attempt()
    _place(job, attempt)
    attempt.attempt_no = 1
    lane._WATCHED.clear()
    monkeypatch.setattr(site.store, "get_job", lambda _id: job)
    held = lambda _id: [attempt]  # noqa: E731
    monkeypatch.setattr(site.store, "get_attempts_for_job", held, raising=False)
    lane._on_cancel("job-1")
    lane._STOPS.submit(lambda: None).result(timeout=30)
    assert _verbs(site)[-2:] == ["status", "cancel"]


def test_a_cancelled_job_of_another_kind_or_an_unreadable_one_sends_nothing(
    site, monkeypatch
) -> None:
    _plan(site, states=["RUNNING"])
    _place(_job(), _attempt())
    lane._WATCHED.clear()
    before = len(_verbs(site))
    other = SimpleNamespace(job_type="hpc_script")
    monkeypatch.setattr(site.store, "get_job", lambda _id: other)
    lane._on_cancel("job-2")

    def gone(_id: str) -> Any:
        raise KeyError(_id)

    monkeypatch.setattr(site.store, "get_job", gone)
    lane._on_cancel("job-3")
    lane._STOPS.submit(lambda: None).result(timeout=30)
    assert len(_verbs(site)) == before


def test_an_attempt_without_a_build_reference_fails_in_fixed_words() -> None:
    result = asyncio.run(
        nb.NativeBuildStatusChecker().check_status(_attempt("slurm=1; rm"), _job())
    )
    assert result.exit_reason == PREFIX + "the attempt holds no build reference"
    assert nb.parse_ref("native_build|wd=../x|slurm=1") is None


# ── only the commit route makes one ──────────────────────────────────────────


def test_enqueue_build_is_idempotent_on_the_plan_id(site) -> None:
    spec = _spec()
    assert (nb.enqueue_build(spec), nb.enqueue_build(spec)) == ("job-1", "job-1")
    (made,) = site.store.created
    assert site.store.queued == ["job-1"]
    assert (made["idempotency_key"], made["max_attempts"], made["restart_policy"]) == (
        spec["plan_id"], 1, RestartPolicy.ON_CRASH,
    )  # fmt: skip
    assert (made["job_type"], made["user_id"], made["project_id"]) == (
        JobType.NATIVE_BUILD,
        "alice",
        "p1",
    )
    assert made["spec"] == spec


def test_a_plan_id_of_another_persons_job_is_not_answered(site) -> None:
    nb.enqueue_build(_spec())
    site.store.owner = "zed"
    with pytest.raises(ValueError, match="in use"):
        nb.enqueue_build(_spec())


@pytest.mark.parametrize("change", [{"extra": "x"}, {"signature": ""}, {"plan_id": 7}])
def test_a_spec_holds_exactly_the_five_keys(site, change: dict) -> None:
    with pytest.raises(ValueError, match="native_build spec"):
        nb.enqueue_build({**_spec(), **change})
    assert site.store.created == []


def test_a_generic_job_submit_of_a_native_build_is_refused() -> None:
    for admin in (False, True):
        refusal = spec_resource_refusal(JobType.NATIVE_BUILD, _spec(), "alice", admin)
        assert refusal == "native_build jobs are made by POST /umrs/workflows/{name}/build/commit"


def test_the_job_type_has_a_backend_and_a_checker() -> None:
    from umrs.jobs.adapters import _LAZY_BACKENDS

    backend = _LAZY_BACKENDS[JobType.NATIVE_BUILD]()
    assert (backend.backend_name, nb.NativeBuildStatusChecker().job_type) == (
        "native_build", JobType.NATIVE_BUILD,
    )  # fmt: skip


# ── a cancelled build keeps a cancel record (ADR-139 D-5) ────────────────────


class _CancelStore:
    """The two store calls the cancel recorder makes for a job that is not a
    script job."""

    def __init__(self, attempt: Any) -> None:
        self.attempt, self.kept = attempt, {}

    def get_attempts_for_jobs(self, job_ids: list[str]) -> dict[str, list[Any]]:
        return {job_ids[0]: [self.attempt]}

    def update_attempt_metrics(self, attempt_id: str, metrics: dict[str, Any]) -> None:
        self.kept[attempt_id] = metrics


def test_a_cancelled_build_keeps_a_requested_record_and_is_never_called_cancelled() -> None:
    """The gate's cancel is sent off the caller's thread and not awaited, so
    the record says what is known: the cancel was requested."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from umrs.jobs.cancel_record import Requester
    from umrs.jobs.hpc_script_cancel import stop_and_record

    when = datetime(2026, 12, 31, tzinfo=timezone.utc)
    job = SimpleNamespace(job_id="j1", job_type=JobType.NATIVE_BUILD, last_state_change_at=when)
    attempt = SimpleNamespace(
        attempt_id="a1",
        attempt_no=1,
        backend_ref="native_build|wd=w|slurm=7",
        exit_reason="cancelled: by the user",
        ended_at=when + timedelta(seconds=1),
        metrics={},
    )
    store = _CancelStore(attempt)
    stopped = stop_and_record(store, [job], requester=Requester("person-a", "user"))
    record = store.kept["a1"]["cancel"]
    assert (stopped.note, record["state"], record["requested_by"], record.get("witness")) == (
        "",
        "cancel_requested",
        "person-a",
        None,
    )
