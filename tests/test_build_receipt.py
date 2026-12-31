"""ADR-141 slice 4: the receipt of a native build (contract 1.4).

The receipt keeps what the person signed, what UMRS recorded and what the
job itself reported under three keys. The job's report is rebuilt value by
value: hostile text is dropped and counted, never served. A job that did
not end COMPLETED has no report and no outputs, and the receipt says so.
``GET /umrs/jobs/{id}/receipt`` serves it as ``build``, only for a native
build job and under the route's own access rule.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gated_gate_double import build_report
from umrs.api import jobs as jobs_api
from umrs.api.jobs import CallerIdentity
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType
from umrs.jobs.store import JobNotFoundError
from umrs.server import build_receipt as br

BUILD_ID = "e" * 64
JOB_ID = "job-build0000001"
HOSTILE = (
    "node17.cluster.example",
    "/home/zed/.ssh/id",
    "$(hostname)",
    "bwrap; rm -rf /",
    "SECRET_TOKEN=abc",
)


def _body() -> dict[str, Any]:
    files = [{"path": "CMakeLists.txt", "sha256": "1" * 64, "size": 10}]
    return {
        "site": "site-x",
        "account": "grp-a",
        "run_id": "wf-0123456789ab",
        "plan_digest": "d" * 64,
        "source_sha256": "a" * 64,
        "record_digest": "c" * 64,
        "site_profile_sha256": "b" * 64,
        "src_manifest": {"files": files},
        "resources": {"partition": "cpu", "cpus": 4, "mem": "", "time": 600},
        "build": {"system": "cmake", "modules": ["gcc/13.2.0", "openmpi/4.1.5"]},
    }


def _record(digest: str = "c" * 64) -> dict[str, Any]:
    facts = {"isolation": {"bwrap": True, "unshare": False, "note": "/usr/bin/bwrap"}}
    entry = {"state": "measured", "measured_at": "2026-12-29T01:02:03Z", "facts": facts}
    return {
        "digest": digest,
        "measured_at": "2026-12-28T00:00:00Z",
        "login": {"modules": {"names": ["gcc/13.2.0", "cmake/3.27.4"]}},
        "compute": {"cpu": entry},
    }


def _hostile_report() -> dict[str, Any]:
    report = build_report()
    report.update(
        isolation=HOSTILE[3],
        node=-1,
        stage=HOSTILE[1],
        exit_status=4096,
        hostname=HOSTILE[0],
        module_init_sha256="zz",
        dropped="many",
    )
    report["seconds"]["build"] = True
    report["modules_loaded"] = ["gcc/13.2.0", HOSTILE[0], "evil/1.0", 7]
    report["compilers"]["c"] = {"name": "gcc -B/tmp", "version": "13 " + HOSTILE[2]}
    report["tools"] = {"cmake": HOSTILE[4], "make": "4.3"}
    report["cpu"] = {"arch": "x86_64", "model": "cpu\n" + HOSTILE[1], "cores": "8"}
    return report


def test_a_wellformed_report_is_rebuilt_whole() -> None:
    checked = br.checked_build_report(json.dumps(build_report()).encode())
    assert checked == {**build_report(), "rejected": 0}
    assert br.report_built(checked) is True


def test_hostile_report_values_are_dropped_and_counted() -> None:
    checked = br.checked_build_report(_hostile_report(), ["gcc/13.2.0"])
    served = json.dumps(checked)
    assert [text in served for text in HOSTILE] == [False] * len(HOSTILE)
    assert checked["rejected"] == 15
    assert checked["modules_loaded"] == ["gcc/13.2.0"]
    kept = (checked["isolation"], checked["stage"], checked["node"], checked["exit_status"])
    assert kept == ("", "", 0, 0)
    assert (checked["tools"], checked["cpu"]["arch"]) == ({"cmake": "", "make": "4.3"}, "x86_64")
    assert br.report_built(checked) is False


@pytest.mark.parametrize("raw", [b"not json", b"[1]", b'{"type": "intent"}', b"x" * 70000])
def test_what_is_not_a_build_report_is_refused_in_fixed_words(raw: bytes) -> None:
    with pytest.raises(br.BuildReportInvalid) as caught:
        br.checked_build_report(raw)
    assert str(caught.value).startswith("the job's report is ")
    assert raw[:8].decode() not in str(caught.value)


def test_a_module_outside_the_signed_and_recorded_names_is_not_served() -> None:
    report = {**build_report(), "modules_loaded": ["gcc/13.2.0", "openmpi/4.1.5"]}
    assert br.checked_build_report(report)["modules_loaded"] == report["modules_loaded"]
    checked = br.checked_build_report(report, ["openmpi/4.1.5"])
    assert (checked["modules_loaded"], checked["rejected"]) == (["openmpi/4.1.5"], 1)


def _built_receipt() -> dict[str, Any]:
    return br.compose_receipt(
        _body(),
        BUILD_ID,
        job_id=JOB_ID,
        slurm_job_id="4001",
        state="COMPLETED",
        report=br.checked_build_report(build_report()),
        outputs=[{"key": "runs/r/build/build.log", "sha256": "9" * 64, "size": 3, "name": "x"}],
        usage={"elapsed": "00:02:00", "alloc_cpus": "4", "node_list": HOSTILE[0]},
        gate_sha256="f" * 64,
        record=_record(),
    )


def test_the_receipt_has_three_labelled_classes() -> None:
    receipt = _built_receipt()
    assert set(receipt) == {
        "v", "outcome", "note", "artefact_note", "signed", "recorded_by_umrs", "reported_by_job",
    }  # fmt: skip
    assert (receipt["outcome"], receipt["note"]) == ("built", "")
    assert receipt["reported_by_job"]["label"] == "reported by the job; UMRS did not observe it"
    gate = receipt["recorded_by_umrs"]["gate_reported"]
    assert gate == {
        "label": "answered by your gate, not checked by UMRS",
        "slurm_job_id": "4001",
        "state": "COMPLETED",
        "elapsed": "00:02:00",
        "alloc_cpus": 4,
        "gate_sha256": "f" * 64,
        "fatal": "",
    }
    assert receipt["artefact_note"] == (
        "this file came out of the job; UMRS did not check that it was built from the source above"
    )


def test_the_signed_class_is_the_message_and_the_digest_of_its_source_list() -> None:
    import hashlib

    signed = _built_receipt()["signed"]
    listed = ("1" * 64 + "  ./CMakeLists.txt\n").encode()
    assert signed["src_manifest_sha256"] == hashlib.sha256(listed).hexdigest()
    body = _body()
    keys = (
        "plan_digest",
        "source_sha256",
        "record_digest",
        "site",
        "account",
        "resources",
        "build",
    )
    assert [signed[k] for k in keys] == [body[k] for k in keys]
    assert (signed["build_id"], signed["site_profile_sha256"]) == (BUILD_ID, "b" * 64)


def test_what_umrs_recorded_names_the_outputs_and_the_record() -> None:
    recorded = _built_receipt()["recorded_by_umrs"]
    assert recorded["outputs"] == [{"key": "runs/r/build/build.log", "sha256": "9" * 64, "size": 3}]
    assert (recorded["job_id"], recorded["run_id"]) == (JOB_ID, "wf-0123456789ab")
    assert recorded["record"] == {
        "measured_at": "2026-12-28T00:00:00Z",
        "current": True,
        "modules": [
            {"name": "gcc/13.2.0", "listed": True},
            {"name": "openmpi/4.1.5", "listed": False},
        ],
        "isolation": {"measured_at": "2026-12-29T01:02:03Z", "bwrap": True, "unshare": False},
    }
    assert br.record_part(_record("0" * 64), _body())["current"] is False
    assert br.record_part(None, _body()) is None


@pytest.mark.parametrize("state", ["TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "FAILED"])
def test_a_job_that_did_not_complete_has_no_report_and_no_outputs(state: str) -> None:
    receipt = br.compose_receipt(
        _body(),
        BUILD_ID,
        job_id=JOB_ID,
        slurm_job_id="4001",
        state=state,
        outputs=[{"key": "k", "sha256": "9" * 64, "size": 1}],
        fatal="no_isolated_namespace" if state == "FAILED" else HOSTILE[0],
    )
    assert (receipt["reported_by_job"], receipt["recorded_by_umrs"]["outputs"]) == (None, [])
    assert receipt["outcome"] == "no_report"
    assert receipt["note"].startswith(f"the job ended {state}")
    assert "it left no report and no outputs" in receipt["note"]
    assert HOSTILE[0] not in json.dumps(receipt)


def test_only_the_closed_word_of_a_fatal_line_leaves_the_log_tail() -> None:
    tail = f"noise {HOSTILE[1]}\n[umrs-step] FATAL: no isolated build namespace could be made on node 3; x"
    assert br.fatal_word(tail) == "no_isolated_namespace"
    assert (br.fatal_word("make: *** Error 2"), br.fatal_word(None)) == ("", "")


# ── the route ────────────────────────────────────────────────────────────────

ALICE = CallerIdentity(user_id="alice", project_id="pa")
BOB = CallerIdentity(user_id="bob", project_id="pb")


def _job(job_type: JobType = JobType.NATIVE_BUILD) -> Job:
    return Job(
        job_id=JOB_ID,
        project_id="pa",
        user_id="alice",
        job_type=job_type,
        spec={},
        idempotency_key="k",
        status=JobStatus.FAILED,
    )


class _Store:
    db_pool = None

    def __init__(self, job_type: JobType = JobType.NATIVE_BUILD, stored: Any = None) -> None:
        self.job_type = job_type
        self.stored = _built_receipt() if stored is None else stored

    def get_job(self, job_id: str) -> Job:
        if job_id != JOB_ID:
            raise JobNotFoundError(job_id)
        return _job(self.job_type)

    def get_attempts_for_job(self, _job_id: str) -> list[JobAttempt]:
        log = {"name": "build.log", "source_ref": "s3://b/runs/r/build/build.log", "size_bytes": 3}
        metrics = {"build_receipt": self.stored, "artifacts": [log]}
        return [
            JobAttempt("att-1", JOB_ID, 1, "native_build", metrics={}),
            JobAttempt(
                "att-2", JOB_ID, 2, "native_build", status=AttemptStatus.FAILED, metrics=metrics
            ),
        ]


def _get(store: Any, caller: CallerIdentity) -> Any:
    app = FastAPI()
    app.include_router(jobs_api.router)
    app.dependency_overrides[jobs_api.get_job_store] = lambda: store
    app.dependency_overrides[jobs_api.get_caller_identity] = lambda: caller
    return TestClient(app).get(f"/umrs/jobs/{JOB_ID}/receipt")


def test_the_route_serves_the_build_of_a_native_build_that_failed() -> None:
    body = _get(_Store(), ALICE).json()
    assert body["build"] == _built_receipt()
    assert (body["commit_attempt"], body["job_type"]) == (None, "native_build")
    assert [o["name"] for o in body["outputs"]] == ["build.log"]


def test_the_route_serves_no_build_for_another_job_type_or_a_malformed_receipt() -> None:
    other = _get(_Store(JobType.WORKFLOW_RUN), ALICE).json()
    broken = _get(_Store(stored={"outcome": "built"}), ALICE).json()
    assert (other["build"], broken["build"]) == (None, None)


def test_another_persons_build_answers_like_an_unknown_job() -> None:
    assert (_get(_Store(), BOB).status_code, _get(_Store(), ALICE).status_code) == (404, 200)
