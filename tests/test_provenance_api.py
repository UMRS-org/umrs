"""API regressions for filtered, paginated provenance reads (D-18)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api import provenance as provenance_api
from umrs.api.jobs import CallerIdentity
from umrs.jobs.models import Job, JobStatus, JobType

_NOW = datetime(2026, 12, 1)


def _job(job_id: str, user_id: str = "alice", *, minutes: int = 0) -> Job:
    return Job(
        job_id=job_id,
        project_id="project-a",
        user_id=user_id,
        job_type=JobType.KNOWLEDGE_EMBED,
        status=JobStatus.COMPLETED,
        spec={},
        idempotency_key=f"key-{job_id}",
        created_at=_NOW + timedelta(minutes=minutes),
        updated_at=_NOW + timedelta(minutes=minutes),
    )


class _Store:
    """In-memory store whose list and count operations share their filters."""

    def __init__(self, jobs: list[Job], *, total: int | None = None) -> None:
        self.jobs = jobs
        self.total = total
        self.list_calls: list[dict] = []
        self.count_calls: list[dict] = []

    @staticmethod
    def _matches(job: Job, filters: dict) -> bool:
        return (
            (filters["project_id"] is None or job.project_id == filters["project_id"])
            and (filters["user_id"] is None or job.user_id == filters["user_id"])
            and (filters["status"] is None or job.status == filters["status"])
            and (filters["job_type"] is None or job.job_type == filters["job_type"])
        )

    def list_jobs(
        self,
        project_id=None,
        status=None,
        job_type=None,
        limit=20,
        offset=0,
        user_id=None,
    ) -> list[Job]:
        filters = {
            "project_id": project_id,
            "status": status,
            "job_type": job_type,
            "user_id": user_id,
        }
        self.list_calls.append({**filters, "limit": limit, "offset": offset})
        rows = [job for job in self.jobs if self._matches(job, filters)]
        rows.sort(key=lambda job: job.created_at, reverse=True)
        return rows[offset : offset + limit]

    def count_jobs(self, project_id=None, status=None, job_type=None, user_id=None) -> int:
        filters = {
            "project_id": project_id,
            "status": status,
            "job_type": job_type,
            "user_id": user_id,
        }
        self.count_calls.append(filters)
        if self.total is not None:
            return self.total
        return sum(self._matches(job, filters) for job in self.jobs)

    def get_attempts_for_job(self, _job_id: str) -> list:
        return []


def _client(store: _Store, *, is_admin: bool = False) -> TestClient:
    app = FastAPI()
    app.include_router(provenance_api.router)
    app.dependency_overrides[provenance_api.get_job_store] = lambda: store
    app.dependency_overrides[provenance_api.get_caller_identity] = lambda: CallerIdentity(
        user_id="root" if is_admin else "alice",
        project_id="project-a",
        is_admin=is_admin,
    )
    return TestClient(app)


def test_list_provenance_total_counts_all_matching_jobs() -> None:
    store = _Store([_job(f"job-{index}", minutes=index) for index in range(3)])

    response = _client(store).get("/umrs/provenance", params={"limit": 1})

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["records"]) == 1
    assert body["total"] == 3
    assert body["limit"] == 1
    assert body["offset"] == 0


def test_list_provenance_filters_owner_before_pagination() -> None:
    store = _Store(
        [
            _job("alice-job", minutes=0),
            _job("bob-job-1", user_id="bob", minutes=1),
            _job("bob-job-2", user_id="bob", minutes=2),
        ]
    )

    response = _client(store).get("/umrs/provenance", params={"limit": 1})

    assert response.status_code == 200, response.text
    assert [record["job_id"] for record in response.json()["records"]] == ["alice-job"]
    assert response.json()["total"] == 1
    assert store.list_calls[0]["user_id"] == "alice"
    assert store.count_calls[0]["user_id"] == "alice"


@pytest.mark.parametrize("is_admin", [False, True])
def test_list_provenance_count_uses_the_page_filters(is_admin: bool) -> None:
    store = _Store([], total=4)
    params = {
        "status": "failed",
        "job_type": JobType.KNOWLEDGE_EMBED.value,
        "limit": 7,
        "offset": 2,
    }
    if not is_admin:
        params["project_id"] = "project-a"

    response = _client(store, is_admin=is_admin).get("/umrs/provenance", params=params)

    assert response.status_code == 200, response.text
    expected_owner = None if is_admin else "alice"
    expected_filters = {
        "project_id": "project-a",
        "status": JobStatus.FAILED,
        "job_type": JobType.KNOWLEDGE_EMBED,
        "user_id": expected_owner,
    }
    assert store.list_calls == [{**expected_filters, "limit": 7, "offset": 2}]
    assert store.count_calls == [expected_filters]
    assert response.json()["total"] == 4


def test_list_provenance_total_falls_back_without_count_jobs() -> None:
    store = _Store([_job("job-1")])
    store.count_jobs = None

    response = _client(store).get("/umrs/provenance")

    assert response.status_code == 200, response.text
    assert response.json()["total"] == 1


def test_list_provenance_total_fallback_counts_beyond_returned_page() -> None:
    jobs = [_job(f"alice-job-{index}", minutes=index) for index in range(205)]
    jobs.extend(_job(f"bob-job-{index}", user_id="bob", minutes=index) for index in range(5))
    store = _Store(jobs)
    store.count_jobs = None

    response = _client(store).get("/umrs/provenance", params={"limit": 7, "offset": 2})

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["records"]) == 7
    assert body["total"] == 205
    assert store.list_calls == [
        {
            "project_id": "project-a",
            "status": None,
            "job_type": None,
            "user_id": "alice",
            "limit": 7,
            "offset": 2,
        },
        *[
            {
                "project_id": "project-a",
                "status": None,
                "job_type": None,
                "user_id": "alice",
                "limit": 100,
                "offset": offset,
            }
            for offset in (0, 100, 200)
        ],
    ]


def test_list_provenance_total_rejects_repeated_full_page() -> None:
    full_page = [_job(f"job-{index}", minutes=index) for index in range(100)]
    store = _Store(full_page)
    store.count_jobs = None
    fallback_offsets = []
    list_jobs = store.list_jobs

    def repeating_list_jobs(**kwargs):
        if kwargs["limit"] != 100:
            return list_jobs(**kwargs)
        if len(fallback_offsets) == 2:
            raise AssertionError("a third fallback page must not be requested")
        fallback_offsets.append(kwargs["offset"])
        return full_page

    store.list_jobs = repeating_list_jobs

    with pytest.raises(RuntimeError, match="same full page"):
        _client(store).get("/umrs/provenance")

    assert fallback_offsets == [0, 100]
