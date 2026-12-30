"""SESSION_GC job type pins (fail-without-change).

Backend is archive-only; it uses the store's own archive cascade (never a
straight DELETE), per-attempt report lives on the shared backend instance,
and the status checker maps reports to succeeded with the counters.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
from umrs.jobs.models import AttemptStatus, Job, JobAttempt, JobStatus, JobType, RestartPolicy
from umrs.jobs.session_gc import SessionGcBackend, SessionGcStatusChecker
from umrs.research_sessions.store import ResearchSession, SessionStore


def _job(spec: dict, job_id: str = "job-g1") -> Job:
    return Job(
        job_id=job_id,
        job_type=JobType.SESSION_GC,
        project_id="proj-9",
        user_id="u-9",
        spec=spec,
        idempotency_key="",
        status=JobStatus.QUEUED,
        restart_policy=RestartPolicy.ON_CRASH,
        desired_max_attempts=1,
    )


def _attempt(attempt_id: str = "att-g1", job_id: str = "job-g1") -> JobAttempt:
    return JobAttempt(
        attempt_id=attempt_id,
        job_id=job_id,
        attempt_no=1,
        backend="session_gc",
        status=AttemptStatus.RUNNING,
    )


class TestSpecChain:
    def test_max_days_required(self):
        backend = SessionGcBackend(session_store=MagicMock())
        with pytest.raises(ValueError, match="max_days"):
            asyncio.run(backend.submit_job(_job({}), _attempt()))

    def test_max_days_must_be_positive_int(self):
        backend = SessionGcBackend(session_store=MagicMock())
        with pytest.raises(ValueError, match="> 0"):
            asyncio.run(backend.submit_job(_job({"max_days": 0}), _attempt()))
        with pytest.raises(ValueError, match="integer"):
            asyncio.run(backend.submit_job(_job({"max_days": "not-a-number"}), _attempt()))

    def test_missing_store_fails_honestly(self):
        backend = SessionGcBackend(session_store=None)
        with pytest.raises(RuntimeError, match="session store"):
            asyncio.run(backend.submit_job(_job({"max_days": 30}), _attempt()))

    @pytest.mark.parametrize("max_sessions", [0, -1, None, True, 1.5, "2"])
    def test_max_sessions_must_be_positive_int(self, max_sessions):
        store = MagicMock()
        backend = SessionGcBackend(session_store=store)

        with pytest.raises(ValueError, match="max_sessions"):
            asyncio.run(
                backend.submit_job(_job({"max_days": 30, "max_sessions": max_sessions}), _attempt())
            )

        store.archive_aged_sessions.assert_not_called()


class TestSessionGcBackend:
    def test_archive_only_calls_into_cascade(self):
        store = MagicMock()
        store.archive_aged_sessions = MagicMock(return_value=["s-1", "s-2"])
        backend = SessionGcBackend(session_store=store)
        asyncio.run(backend.submit_job(_job({"max_days": 45}), _attempt()))
        args, kwargs = store.archive_aged_sessions.call_args
        # U3 S3d: the trust revoke rides the store's archive participants;
        # the core sweep no longer knows the trust store.
        assert kwargs == {"max_days": 45, "max_sessions": 1000}
        # Handle stays durable per attempt_id (readable per-attempt).
        report = backend.report_for("att-g1")
        assert report["archived"] == 2
        assert report["max_days"] == 45
        assert report["max_sessions"] == 1000
        assert report["lane"].startswith("archive-only")
        assert (
            store.delete_over_sessions.call_count == 0
            if hasattr(store, "delete_over_sessions")
            else True
        )

    @pytest.mark.parametrize("sqlite", [True, False])
    def test_aged_row_limit_is_in_the_query_for_each_dialect(self, sqlite, monkeypatch):
        store = SessionStore()
        store._sqlite = sqlite
        calls = []
        monkeypatch.setattr(
            store, "_fetchall", lambda sql, params: calls.append((sql, params)) or []
        )

        store._aged_session_rows(30, 7)

        ((sql, params),) = calls
        placeholder = "?" if sqlite else "%s"
        cutoff = "-30 days" if sqlite else 30
        assert f"LIMIT {placeholder}" in sql
        assert params == (cutoff, 7)
        assert "updated_at <" in sql

    def test_submit_caps_archive_work_and_reports_limit(self, monkeypatch):
        monkeypatch.setattr("umrs.research_sessions.store._registered_participants", lambda: [])
        store = SessionStore()
        store.create(
            ResearchSession(
                session_id="aged-pinned",
                project_id="p1",
                metadata={"pinned": True},
            )
        )
        store.create(ResearchSession(session_id="aged-a", project_id="p1"))
        store.create(ResearchSession(session_id="aged-b", project_id="p1"))
        store.create(ResearchSession(session_id="aged-c", project_id="p1"))
        store._conn.execute(
            "UPDATE research_sessions SET updated_at = "
            "CASE WHEN session_id = 'aged-pinned' "
            "THEN '1999-01-01 00:00:00' ELSE '2000-01-01 00:00:00' END"
        )
        store._conn.commit()
        backend = SessionGcBackend(session_store=store)
        job = _job({"max_days": 30, "max_sessions": 2})

        asyncio.run(backend.submit_job(job, _attempt("att-cap-1")))

        first_report = backend.report_for("att-cap-1")
        assert (
            first_report["archived"],
            first_report["max_sessions"],
            len(first_report["archived_ids_sample"]),
        ) == (2, 2, 2)
        assert store.get("aged-pinned").status == "active"

        asyncio.run(backend.submit_job(job, _attempt("att-cap-2")))

        assert (
            backend.report_for("att-cap-2")["archived"],
            backend.report_for("att-cap-2")["max_sessions"],
            backend.report_for("att-cap-1")["archived"],
        ) == (1, 2, 2)
        assert [store.get(session_id).status for session_id in ("aged-a", "aged-b", "aged-c")] == [
            "archived"
        ] * 3
        assert store.get("aged-pinned").status == "active"

        asyncio.run(backend.submit_job(job, _attempt("att-cap-3")))

        assert backend.report_for("att-cap-3")["archived"] == 0
        assert backend.report_for("att-cap-2")["archived"] == 1

    def test_report_is_scoped_to_attempt_and_forget_releases_it(self):
        store = MagicMock()
        store.archive_aged_sessions = MagicMock(side_effect=[["a"], ["b", "c"]])
        backend = SessionGcBackend(session_store=store)
        job = _job({"max_days": 7}, job_id="job-g2")
        asyncio.run(backend.submit_job(job, _attempt("att-g2-a", job_id="job-g2")))
        asyncio.run(backend.submit_job(job, _attempt("att-g2-b", job_id="job-g2")))

        assert backend.report_for("att-g2-a")["archived"] == 1
        assert backend.report_for("att-g2-b")["archived"] == 2
        assert backend.report_for("job-g2") == {}

        backend.forget("att-g2-a")
        assert backend.report_for("att-g2-a") == {}
        assert backend.report_for("att-g2-b")["archived"] == 2

    @pytest.mark.parametrize("pinned", [2, "yes", [1], {"x": 1}, float("nan")])
    def test_truthy_pins_do_not_consume_the_cap(self, pinned, monkeypatch):
        monkeypatch.setattr("umrs.research_sessions.store._registered_participants", lambda: [])
        store = SessionStore()
        store.create(
            ResearchSession(session_id="pinned", project_id="p1", metadata={"pinned": pinned})
        )
        store.create(ResearchSession(session_id="eligible", project_id="p1"))
        store._conn.execute(
            "UPDATE research_sessions SET updated_at = CASE WHEN session_id = 'pinned' "
            "THEN '1999-01-01 00:00:00' ELSE '2000-01-01 00:00:00' END"
        )
        store._conn.commit()

        assert store.archive_aged_sessions(max_days=30, max_sessions=1) == ["eligible"]
        assert store.get("pinned").status == "active"


class TestStatusChecker:
    def test_succeeded_carries_report_metrics(self):
        backend = SessionGcBackend(session_store=MagicMock())
        checker = SessionGcStatusChecker(backend=backend)
        backend._reports["att-g1"] = {"archived": 4, "max_days": 30}
        result = asyncio.run(checker.check_status(_attempt(), _job({})))
        assert result.status == "succeeded"
        assert result.metrics["archived"] == 4

    def test_storeless_backend_reports_empty(self):
        checker = SessionGcStatusChecker(backend=None)
        result = asyncio.run(checker.check_status(_attempt(), _job({})))
        assert result.status == "succeeded"
        assert result.metrics == {}
