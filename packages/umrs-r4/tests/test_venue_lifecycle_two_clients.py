"""One remote session driven from two clients of the same owner (SH-V2).

A laptop starts a frontend-venue session and a desktop attaches to it: both
read one runtime row and one journal, either may queue, pause, resume or
stop. Disabling the account revokes the lease in one standing sweep, and the
session ends at the next status check, also while it is paused.

Hermetic: the routes, service, durable backend, broker and cascade are the
product's; podman, the job store and the snapshot table are the fakes of the
sibling suites.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_account_cascade import _rec, _sweep
from test_companion_venue_routes import (  # noqa: F401 — ``harness`` is used by name
    FakePodman,
    _Cursor,
    _run_lane,
    _status,
    harness,
)
from umrs.admin import account_cascade as ac

from umrs_r4.api.companion_sessions import router as sessions_router
from umrs_r4.jobs.frontend_session_backend import (
    FrontendSessionBackend,
    FrontendSessionStatusChecker,
)
from umrs_r4.venues.frontend_podman import FrontendPodmanProvisioner

SID = "sess-1"
CODE = "x-platform-error-code"
REVISION = "x-companion-session-revision"


class _JournalCursor(_Cursor):
    """The shared fake plus the two shapes a second client needs."""

    def _insert(self, params):
        """The CAS upsert has one more parameter, the base; the route compared
        it under the row lock already, so the marker no longer decides."""
        cas = len(params) == 8
        existing = self._table.get(tuple(params[:2]))
        if cas and existing:
            existing["marker"] = ""
        super()._insert(params[:7])

    def _payload(self, params):
        """The turn index names the session first, the queue the owner."""
        swapped = tuple(reversed(params))
        super()._payload(swapped if swapped in self._table else params)


class _TokenPodman(FakePodman):
    """Keeps the token of each session's newest sandbox, as its worker would."""

    def __init__(self):
        super().__init__()
        self.tokens: dict[str, str] = {}

    def __call__(self, *args, input_text=None, **kw):
        if args[:2] == ("secret", "create"):
            self.tokens[args[2]] = input_text
        return super().__call__(*args, input_text=input_text, **kw)

    def token(self, sid: str) -> str:
        return next(token for name, token in self.tokens.items() if f"{sid}-token" in name)

    def subnets(self) -> list[str]:
        return [c[c.index("--subnet") + 1] for c in self.calls if "--subnet" in c]

    def torn(self, sid: str = SID) -> int:
        return self.calls.count(("rm", "-f", f"worker-{sid}"))


class _Client:
    """One of the owner's machines."""

    def __init__(self, app, name: str, owner: str = "alice"):
        self.name = name
        self.http = TestClient(app, headers={"x-user-id": owner})

    def venue(self, verb: str = "", sid: str = SID):
        path = f"/umrs/companion/sessions/{sid}/venue"
        if not verb:
            return self.http.get(path)
        body = {"source_refs": ["openai-main"], "web_policy": "public"}
        return self.http.post(f"{path}/{verb}", json=body if verb == "start" else None)

    def state(self, sid: str = SID) -> str:
        return self.venue(sid=sid).json()["state"]

    def queue(self, content: str):
        body = {"action": "append", "content": content, "client_id": self.name}
        return self.http.post(f"/umrs/companion/sessions/{SID}/queue", json=body)

    def journal(self) -> dict:
        return self.http.get(f"/umrs/companion/sessions/{SID}").json()

    def turns(self) -> list[tuple[str, int]]:
        entries = self.http.get(f"/umrs/companion/sessions/{SID}/turns").json()["entries"]
        return [(entry["turn_id"], entry["index"]) for entry in entries]

    def save(self, turns: list[str], base: int):
        return self.http.post(f"/umrs/companion/sessions/{SID}/snapshot", json=_body(turns, base))


class _Worker:
    """The sandbox side: it holds a session token and nothing else."""

    def __init__(self, app, token: str, sid: str = SID):
        self.http = TestClient(app, headers={"authorization": f"Bearer {token}"})
        self.base = f"/umrs/companion/sessions/{sid}/rail"

    def beat(self, phase: str = "idle"):
        return self.http.post(f"{self.base}/heartbeat", json={"phase": phase, "turn_seq": 1})

    def claim(self):
        return self.http.post(f"{self.base}/queue/claim")

    def ack(self, front: dict):
        body = {"queue_id": front["id"], "claim_id": front["claim_id"]}
        return self.http.post(f"{self.base}/queue/ack", json=body)

    def save(self, turns: list[str], base: int):
        return self.http.post(f"{self.base}/snapshot", json=_body(turns, base))


def _body(turns: list[str], base: int) -> dict:
    messages = [{"role": "user", "content": turn, "metadata": {"turn_id": turn}} for turn in turns]
    payload = json.dumps({"id": SID, "messages": messages, "metadata": {}})
    return {
        "name": "S",
        "payload": payload,
        "updated_at": "2026-12-24T00:00:00+00:00",
        "base_revision": base,
    }


def _queued(client: _Client) -> list[str]:
    queue = json.loads(client.journal()["payload"])["metadata"]["chat_queue"]
    return [entry["content"] for entry in queue]


@pytest.fixture
def site(harness, tmp_path, monkeypatch):  # noqa: F811
    """A running session: started on the laptop, seen by the desktop."""
    monkeypatch.setattr(ac, "load_record", lambda _name: None)
    app = harness.client.app
    app.include_router(sessions_router)
    conn = harness.pool.getconn()
    conn.cursor = lambda: _JournalCursor(conn._table, conn._recorded, conn.projects)
    podman = _TokenPodman()
    harness.service.provisioner = FrontendPodmanProvisioner(
        harness.broker, podman=podman, session_root=tmp_path / "two-clients"
    )
    env = SimpleNamespace(
        app=app,
        h=harness,
        podman=podman,
        laptop=_Client(app, "laptop"),
        desktop=_Client(app, "desktop"),
    )
    assert _start(env, env.laptop) == 200
    env.worker = _Worker(app, podman.token(SID))
    return env


def _submit(env, client: _Client, sid: str = SID, owner: str = "alice") -> int:
    """A start whose job is still queued: no sandbox and no lease yet."""
    if (owner, sid) not in env.h.pool.table:
        env.h.pool.seed(owner, sid)
    return client.venue("start", sid).status_code


def _start(env, client: _Client, sid: str = SID, owner: str = "alice") -> int:
    status = _submit(env, client, sid, owner)
    _run_lane(env.h)
    return status


def _backend(env) -> FrontendSessionBackend:
    service = env.h.service
    return FrontendSessionBackend(
        config=service.config,
        provisioner=service.provisioner,
        store=service.store,
        broker=env.h.broker,
        pool=env.h.pool,
    )


def _check(env, job_id: str = "job-1"):
    """One monitor cycle of the session's durable job."""
    (attempt,) = env.h.jobs.attempts[job_id]
    checker = FrontendSessionStatusChecker(_backend(env))
    return asyncio.run(checker.check_status(attempt, env.h.jobs.jobs[job_id]))


def _disable_alice(env):
    """The standing sweep after an admin disabled the account."""
    sweep, _conn = _sweep(env.h.broker, {"alice": _rec(disabled=True)})
    return sweep.run_once()


class TestAttachPauseResume:
    def test_both_clients_read_one_runtime(self, site):
        site.worker.beat("running")
        first, second = site.laptop.venue().json(), site.desktop.venue().json()
        assert first == second
        assert (second["state"], second["runtime"]["phase"]) == ("running", "running")

    def test_another_user_cannot_attach_or_drive_it(self, site):
        mallory = _Client(site.app, "other", owner="mallory")
        answers = [mallory.venue(verb) for verb in ("", "pause", "resume", "stop")]
        assert {answer.status_code for answer in answers} == {404}
        assert site.laptop.state() == "running"

    def test_one_client_pauses_and_the_other_resumes(self, site):
        assert site.laptop.venue("pause").status_code == 200
        assert site.desktop.state() == "paused"
        held = site.worker.beat("paused").json()
        assert (held["paused"], held["stop_requested"], held["renewed"]) == (True, False, True)
        assert _check(site).status == "running"

        assert site.desktop.venue("resume").status_code == 200
        assert site.laptop.state() == "running"
        assert site.worker.beat().json()["paused"] is False
        assert site.podman.torn() == 0

    def test_the_second_resume_is_refused(self, site):
        site.laptop.venue("pause")
        codes = [c.venue("resume").status_code for c in (site.desktop, site.laptop)]
        assert codes == [200, 409]
        assert site.laptop.state() == "running"

    def test_a_start_from_the_other_client_leaves_a_paused_sandbox_alone(self, site):
        site.laptop.venue("pause")
        refused = site.desktop.venue("start")
        assert refused.status_code == 409
        assert refused.headers[CODE] == "companionvenue.already_running"
        assert len(site.h.jobs.created) == 1
        assert site.laptop.state() == "paused"

    def test_a_paused_session_keeps_its_subnet(self, site):
        site.laptop.venue("pause")
        assert _start(site, site.desktop, "sess-2") == 200
        assert len(set(site.podman.subnets())) == 2

    def test_a_durable_cancel_ends_a_paused_session(self, site):
        site.laptop.venue("pause")
        _backend(site).on_cancel("job-1")
        assert site.podman.torn() == 1
        assert site.desktop.state() == "stopped"
        assert site.worker.beat().status_code == 401


class TestPauseWhileQueued:
    """A queued session has no sandbox to pause yet: the pause is refused."""

    @pytest.fixture
    def queued(self, site):
        assert _submit(site, site.laptop, "sess-2") == 200
        site.pause = site.desktop.venue("pause", "sess-2")
        return site

    def test_the_pause_is_refused_and_changes_nothing(self, queued):
        assert queued.pause.status_code == 409
        assert queued.pause.headers[CODE] == "companionvenue.conflict"
        assert queued.laptop.state("sess-2") == "provisioning"

    def test_it_comes_up_on_its_reserved_subnet(self, queued):
        reserved = queued.laptop.venue(sid="sess-2").json()["subnet"]
        _run_lane(queued.h)
        assert queued.podman.subnets()[1:] == [reserved]
        assert queued.desktop.venue("pause", "sess-2").status_code == 200

    def test_it_can_be_restarted_after_its_job_died(self, queued):
        queued.h.jobs.jobs["job-2"].status = _status("failed")
        assert queued.laptop.state("sess-2") == "failed"
        assert _start(queued, queued.desktop, "sess-2") == 200
        assert queued.laptop.state("sess-2") == "running"


class TestSharedJournal:
    def test_turns_queued_on_both_clients_run_once_in_order(self, site):
        site.laptop.venue("pause")
        site.laptop.queue("from laptop")
        site.desktop.queue("from desktop")
        assert _queued(site.laptop) == _queued(site.desktop) == ["from laptop", "from desktop"]
        site.desktop.venue("resume")

        ran = []
        for _ in range(2):
            front = site.worker.claim().json()["front"]
            ran.append((front["content"], front["client_id"]))
            assert site.worker.ack(front).json()["outcome"] == "acked"
        assert ran == [("from laptop", "laptop"), ("from desktop", "desktop")]
        assert site.worker.claim().json()["front"] is None

    def test_both_clients_read_the_same_turns_after_each_worker_save(self, site):
        base = site.laptop.journal().get("revision", 0)
        seen = []
        for turns in (["t1"], ["t1", "t2"]):
            base = site.worker.save(turns, base).json()["revision"]
            assert site.laptop.turns() == site.desktop.turns()
            seen.append(site.desktop.journal()["revision"])
        assert site.desktop.turns() == [("t1", 0), ("t2", 1)]
        assert seen == [1, 2]

    def test_a_stale_client_save_is_refused_and_changes_nothing(self, site):
        site.worker.save(["t1"], 0)
        stale = site.desktop.save(["lost"], 0)
        assert (stale.status_code, stale.headers[REVISION]) == (409, "1")
        assert stale.headers[CODE] == "companionsessions.revision_conflict"
        assert site.laptop.turns() == [("t1", 0)]

    def test_a_refused_worker_save_leaves_its_turn_queued(self, site):
        """The journal keeps no copy of the refused reply (the worker's copy
        lives in its sandbox); the unacked turn is what makes it run again."""
        site.laptop.queue("question")
        first = site.worker.claim().json()["front"]
        assert site.desktop.save(["edit"], 0).status_code == 200
        refused = site.worker.save(["question"], 0)
        assert (refused.status_code, refused.headers[REVISION]) == (409, "1")
        assert site.laptop.turns() == [("edit", 0)]
        again = site.worker.claim().json()["front"]
        assert (again["id"], again["attempts"]) == (first["id"], 2)


class TestStopAndRestore:
    def test_a_stop_reaches_the_other_client_and_the_worker(self, site):
        assert site.desktop.venue("stop").json()["state"] == "stopped"
        assert site.laptop.state() == "stopped"
        assert site.worker.beat().status_code == 401
        assert site.podman.torn() == 1

    def test_the_other_client_restores_the_journal_in_a_new_sandbox(self, site):
        site.worker.save(["t1"], 0)
        site.laptop.queue("unfinished")
        site.worker.claim()
        site.laptop.venue("stop")

        assert _start(site, site.desktop) == 200
        restored = _Worker(site.app, site.podman.token(SID))
        assert site.laptop.state() == "running"
        assert site.laptop.turns() == [("t1", 0)]
        front = restored.claim().json()["front"]
        assert (front["content"], front["attempts"]) == ("unfinished", 2)
        assert site.worker.claim().status_code == 401  # the first sandbox's token


@pytest.mark.parametrize("before", ["running", "paused"])
class TestRevocation:
    @pytest.fixture
    def revoked(self, site, before):
        """The account was disabled and swept; no status check has run yet."""
        site.laptop.queue("not yet run")
        if before == "paused":
            site.laptop.venue("pause")
        (result,) = _disable_alice(site)
        assert (result.leases_revoked, result.sessions_ended) == (1, 1)
        return site

    def test_the_sweep_revokes_the_lease_at_once(self, revoked, before):
        for client in (revoked.laptop, revoked.desktop):
            view = client.venue().json()
            assert (view["state"], view["lease"]["is_valid"]) == (before, False)
        for answer in (revoked.worker.beat(), revoked.worker.claim()):
            assert (answer.status_code, answer.json()["detail"]) == (401, "lease_revoked")
        assert _queued(revoked.desktop) == ["not yet run"]

    def test_the_next_status_check_ends_the_session(self, revoked, before):
        del before
        ended = _check(revoked)
        assert (ended.status, ended.metrics["end"]) == ("succeeded", "lease_ended")
        assert (revoked.laptop.state(), revoked.desktop.state()) == ("stopped", "stopped")
        assert revoked.desktop.journal()["state"] == "stopped"
        assert revoked.podman.torn() == 1
        assert _queued(revoked.desktop) == ["not yet run"]

    def test_no_client_brings_it_back(self, revoked, before, monkeypatch):
        del before
        _check(revoked)
        codes = [revoked.desktop.venue(verb).status_code for verb in ("pause", "resume")]
        assert codes == [409, 409]
        monkeypatch.setattr(ac, "load_record", lambda _name: _rec(disabled=True))
        _start(revoked, revoked.desktop)
        view = revoked.laptop.venue().json()
        assert view["state"] == "failed" and "account_disabled" in view["reason"]
        assert len(revoked.podman.subnets()) == 1


def test_revocation_leaves_another_owners_session_running(site):
    rows = site.h.service._sealed.rows
    rows[("bob", "openai-main")] = rows[("alice", "openai-main")]
    bob = _Client(site.app, "bob", owner="bob")
    assert _start(site, bob, "sess-bob", owner="bob") == 200
    _disable_alice(site)
    _check(site)
    assert (_check(site, "job-2").status, bob.state("sess-bob")) == ("running", "running")
    worker = _Worker(site.app, site.podman.token("sess-bob"), "sess-bob")
    assert worker.beat().status_code == 200
