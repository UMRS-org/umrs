"""Shared pieces of the toolchain sweep tests (ADR-141 slice 5): the build
route tests' site with an in-memory sweep store, a job store double for the
table, and the request helpers. Every name and value is invented."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any

import pytest
from build_route_fixtures import BUILD, MODULE, PARTITION
from fastapi import FastAPI
from fastapi.testclient import TestClient
from gated_gate_double import build_report
from test_gated_trigger import SIGNATURE
from test_workflow_plans import _h
from umrs.api import workflow_build_sweeps as sweeps
from umrs.api.jobs import get_job_store
from umrs.jobs.store import JobNotFoundError
from umrs.server import build_receipt as br
from umrs.server import build_sweep_store as stores

URL = "/umrs/workflows/relax/build/"
READ = "/umrs/builds/sweeps"
OTHER_MODULE = "other/3"
VARIANTS: list[dict[str, Any]] = [
    {"label": "plain"},
    {"label": "more-opt", "flags": {"c": ["-O3"]}},
    {"label": "two.modules", "modules": [MODULE, OTHER_MODULE]},
]
LABELS = [variant["label"] for variant in VARIANTS]
REQUEST: dict[str, Any] = {
    "build": BUILD,
    "resources": {"partition": PARTITION, "cpus": 4, "time": 600},
    "variants": VARIANTS,
}
ARTEFACT_SHA = "7" * 64


class JobStoreDouble:
    """The two reads the sweep table makes of the job store."""

    def __init__(self) -> None:
        self.jobs: dict[str, Any] = {}
        self.attempts: dict[str, list[Any]] = {}

    def get_job(self, job_id: str) -> Any:
        if job_id not in self.jobs:
            raise JobNotFoundError(job_id)
        return self.jobs[job_id]

    def get_attempts_for_job(self, job_id: str) -> list[Any]:
        return self.attempts.get(job_id, [])

    def add(self, job_id: str, spec: dict[str, Any], *, user: str = "alice") -> None:
        self.jobs[job_id] = SimpleNamespace(
            job_id=job_id,
            project_id="proj-a",
            user_id=user,
            job_type="native_build",
            status="running",
            spec=spec,
        )

    def end(self, job_id: str, receipt: dict[str, Any], status: str = "succeeded") -> None:
        self.jobs[job_id].status = status
        attempt = SimpleNamespace(job_id=job_id, attempt_no=1, metrics={"build_receipt": receipt})
        self.attempts[job_id] = [attempt]


@pytest.fixture
def sweep(request, monkeypatch):
    """``SimpleNamespace(client, reader, enqueued, records, jobs, site)``:
    the build route tests' site, an in-memory sweep store over ``records``
    and a second client that serves the read routes over ``jobs``."""
    site = request.getfixturevalue("site")
    client, _store, _records, enqueued, _gate = site
    records: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(stores, "_store_factory", lambda: stores.InMemoryBuildSweepStore(records))
    jobs = JobStoreDouble()
    app = FastAPI()
    app.include_router(sweeps.router)
    app.dependency_overrides[get_job_store] = lambda: jobs
    return SimpleNamespace(
        client=client,
        reader=TestClient(app),
        enqueued=enqueued,
        records=records,
        jobs=jobs,
        site=site,
    )


def post(client: Any, route: str, body: dict[str, Any], **headers: str) -> Any:
    return client.post(URL + route, json=body, headers=_h(**headers))


def plan(client: Any, **over: Any) -> dict[str, Any]:
    response = post(client, "sweep/plan", {**REQUEST, **over})
    assert response.status_code == 200, response.text
    return response.json()


def proposal(client: Any, member: dict[str, Any]) -> dict[str, Any]:
    """``build/proposal`` on a sweep member, exactly as a build plan."""
    envelope = {"signed": member["signed"], "digest": member["digest"]}
    response = post(client, "proposal", envelope)
    assert response.status_code == 200, response.text
    return response.json()


def signed_member(client: Any, member: dict[str, Any]) -> dict[str, Any]:
    """The member as the sweep commit takes it."""
    return {
        "signed": member["signed"],
        "digest": member["digest"],
        "build": proposal(client, member)["build_b64"],
        "signature": SIGNATURE,
    }


def commit_body(client: Any, planned: dict[str, Any]) -> dict[str, Any]:
    return {
        "sweep_signed": planned["sweep_signed"],
        "sweep_digest": planned["sweep_digest"],
        "members": [signed_member(client, member) for member in planned["members"]],
    }


def get(reader: Any, path: str = "", **headers: str) -> Any:
    return reader.get(READ + path, headers=_h(**headers))


def message(member: dict[str, Any]) -> dict[str, Any]:
    """The build message of a commit member, decoded."""
    return json.loads(base64.b64decode(member["build"]))


def receipt(member: dict[str, Any], job_id: str, *, built: bool = True) -> dict[str, Any]:
    """The stored receipt of a member's job, composed as the build lane does."""
    body = message(member)
    prefix = f"runs/{body['run_id']}/build/"
    outputs = [
        {"key": prefix + "artefact/artefact.tar", "sha256": ARTEFACT_SHA, "size": 4096},
        {"key": prefix + "build.log", "sha256": "8" * 64, "size": 17},
    ]
    return br.compose_receipt(
        body,
        "b" * 64,
        job_id=job_id,
        slurm_job_id="4001",
        state="COMPLETED" if built else "TIMEOUT",
        report=br.checked_build_report(build_report()) if built else None,
        outputs=outputs,
    )
