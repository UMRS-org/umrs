"""Three gaps of the agent host routes, closed (ADR-098 D-3, after SH-H3c).

1. A claim answer that was lost can be asked for again: the host that holds
   a ``claimed`` assignment is handed that one, with a new token for the same
   lease, and never a second assignment.
2. A ``running`` assignment whose host heartbeats but no longer reports on it
   ends ``report_timeout``; a claim answer lists what the host holds.
3. A lease can be given a new token (``SecretBroker.rekey_lease``).

On the old code: a second claim answered ``assignment: null``, a silent
running assignment stayed ``running`` for ever, and no answer had ``live``.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from tests.test_hosts_api import HOST, VENUE, code
from tests.test_hosts_work import (  # noqa: F401 — fixtures are used by name
    OTHER,
    WORKER,
    WorkSite,
    _age,
    _janitor,
    audits,
    pg_pool,
    sandbox,
)
from umrs.hosts.identity import lease_host_refusal
from umrs.hosts.work import REPORT_BEATS, HostWork
from umrs.jobs.secret_broker import SecretBroker

pytest.importorskip("cryptography")

FLAG = "UMRS_HOST_AGENT_API_ENABLED"


@pytest.fixture(autouse=True)
def _enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")


@pytest.fixture()
def site() -> WorkSite:
    return WorkSite()


def _without_token(given: dict[str, Any]) -> dict[str, Any]:
    """The assignment as handed out, its lease id and times included."""
    lease = {**given["lease"], "token": ""}
    return {**given, "lease": lease}


def _lease_of(site: WorkSite, given: dict[str, Any]) -> Any:
    return site.broker.lease_by_plaintext_token(given["lease"]["token"])


# ── 1. the lost claim answer ────────────────────────────────────────────────


def test_a_claim_repeated_before_the_start_gets_the_same_assignment(site):
    key = site.up()
    first = site.claimed(key)
    again = site.claim(key).json()["assignment"]
    assert _without_token(again) == _without_token(first)
    # The token cannot be read back: it is replaced, and the lost one is dead.
    assert again["lease"]["token"] != first["lease"]["token"]
    assert _lease_of(site, first) is None
    lease = _lease_of(site, again)
    assert (lease.is_valid, lease.host_id, lease.session_id) == (True, HOST, "sess-1")
    assert site.work.get(first["assignment_id"]).state == "claimed"
    assert len(site.broker.list_leases()) == 1


def test_never_a_second_assignment_while_one_waits_for_its_start(site):
    key = site.up()
    first = site.claimed(key, "sess-1")
    waiting = site.work.offer(HOST, sandbox("sess-2"), WORKER)
    for _ in range(3):
        handed = site.claim(key).json()["assignment"]
        assert handed["assignment_id"] == first["assignment_id"]
    assert site.work.get(waiting.assignment_id).state == "offered"
    site.report(key, first["assignment_id"], "started")
    after = site.claim(key).json()["assignment"]
    assert after["assignment_id"] == waiting.assignment_id


def test_the_repeat_keeps_the_time_the_start_is_given(site):
    key = site.up()
    first = site.claimed(key)
    claimed_at = site.work.get(first["assignment_id"]).claimed_at
    site.claim(key)
    assert site.work.get(first["assignment_id"]).claimed_at == claimed_at


def test_a_claimed_assignment_whose_lease_ended_is_not_handed_out_again(site):
    key = site.up()
    first = site.claimed(key, "sess-1")
    site.broker.revoke_lease(first["lease"]["lease_id"], actor="test")
    waiting = site.work.offer(HOST, sandbox("sess-2"), WORKER)
    handed = site.claim(key).json()["assignment"]
    assert handed["assignment_id"] == waiting.assignment_id
    ended = site.work.get(first["assignment_id"])
    assert (ended.state, ended.end_reason) == ("ended", "lease_lost")


def test_another_host_is_never_handed_it(site):
    key, other = site.up(), site.up(OTHER)
    first = site.claimed(key)
    answer = site.claim(other, OTHER).json()
    assert (answer["assignment"], answer["live"]) == (None, [])
    assert _lease_of(site, first).is_valid  # and its token was not replaced


def test_the_repeat_is_audited_without_a_token(site, audits):  # noqa: F811
    key = site.up()
    site.claimed(key)
    again = site.claim(key).json()["assignment"]
    assert [a["event"] for a in audits][-2:] == ["lease.issue", "lease.rekey"]
    assert again["lease"]["token"] not in repr(audits)


def test_a_draining_host_is_not_handed_it_again(site):
    key = site.up()
    site.claimed(key)
    site.registry.drain(HOST, "maintenance")
    assert code(site.claim(key)) == (409, "hosts.host_draining")


# ── 3. a new token for a lease ──────────────────────────────────────────────


def _issued(broker: SecretBroker) -> tuple[Any, str]:
    return broker.issue_lease(
        "session-sess-1", "inference-token", "inference", session_id="sess-1", host_id=HOST
    )


def test_rekey_replaces_the_token_and_nothing_else():
    broker = SecretBroker(venue=VENUE)
    lease, old = _issued(broker)
    rekeyed, new = broker.rekey_lease(lease.lease_id, actor="test")
    assert new != old and broker.lease_by_plaintext_token(old) is None
    found = broker.lease_by_plaintext_token(new)
    assert (found.lease_id, found.host_id, found.expires_at) == (
        lease.lease_id,
        HOST,
        lease.expires_at,
    )
    assert lease_host_refusal(rekeyed, "") == "host_token_required"
    assert sorted(e.operation for e in broker.get_audit_trail(lease.lease_id)) == ["issue", "rekey"]
    assert new not in repr(broker.get_audit_trail(lease.lease_id))


def test_a_revoked_or_unknown_lease_gets_no_new_token():
    broker = SecretBroker(venue=VENUE)
    lease, _old = _issued(broker)
    broker.revoke_lease(lease.lease_id)
    assert broker.rekey_lease(lease.lease_id) is None
    assert broker.rekey_lease("lease-000000000000") is None


# ── 2. what the host holds, and the one that fell silent ────────────────────


def test_a_claim_answer_lists_what_the_host_holds(site):
    key, other = site.up(), site.up(OTHER)
    running = site.claimed(key, "sess-1")["assignment_id"]
    site.report(key, running, "started")
    stopping = site.claimed(key, "sess-2")["assignment_id"]
    site.report(key, stopping, "started")
    site.work.request_stop("sess-2", "owner")
    ended = site.claimed(key, "sess-3")["assignment_id"]
    site.report(key, ended, "ended")
    claimed = site.claimed(key, "sess-4")["assignment_id"]
    offered = site.work.offer(HOST, sandbox("sess-5"), WORKER).assignment_id
    elsewhere = site.work.offer(OTHER, sandbox("sess-6"), WORKER).assignment_id

    live = site.claim(key).json()["live"]
    assert sorted(live) == sorted([running, stopping, claimed])
    assert not {ended, offered, elsewhere} & set(live)
    assert site.claim(other, OTHER).json()["live"] == [elsewhere]  # it just claimed it


def _quiet(site: WorkSite, assignment_id: str, seconds: float) -> None:
    row = site.work._backend._rows[assignment_id]
    row.reported_at -= timedelta(seconds=seconds)


def test_a_running_assignment_nobody_reports_on_ends_by_name(site):
    key = site.up()
    silent = site.claimed(key, "sess-1")
    site.report(key, silent["assignment_id"], "started")
    reporting = site.claimed(key, "sess-2")
    site.report(key, reporting["assignment_id"], "started")
    janitor = _janitor(site)
    assert janitor.sweep().assignments_expired == []

    _quiet(site, silent["assignment_id"], site.work.report_s + 1)
    _quiet(site, reporting["assignment_id"], site.work.report_s - 5)
    assert site.beat(key).json()["state"] == "active"  # the host itself is alive
    report = janitor.sweep()
    assert (report.down, report.assignments_expired) == ([], [silent["assignment_id"]])
    ended = site.work.get(silent["assignment_id"])
    assert (ended.state, ended.end_reason) == ("ended", "report_timeout")
    assert not _lease_of(site, silent).is_valid
    assert _lease_of(site, reporting).is_valid
    assert site.work.get(reporting["assignment_id"]).state == "running"
    assert janitor.sweep().assignments_expired == []


def test_a_host_that_reports_late_is_told_to_tear_down(site):
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    site.report(key, aid, "started")
    _quiet(site, aid, site.work.report_s + 1)
    site.work.expire()
    late = site.report(key, aid, "heartbeat").json()
    assert (late["state"], late["stop_requested"], late["end_reason"]) == (
        "ended",
        True,
        "report_timeout",
    )
    assert site.claim(key).json()["live"] == []


def test_a_report_resets_the_silence(site):
    key = site.up()
    aid = site.claimed(key)["assignment_id"]
    site.report(key, aid, "started")
    _quiet(site, aid, site.work.report_s + 1)
    site.report(key, aid, "heartbeat")
    assert site.work.expire() == []


def test_the_silence_allowed_is_bounded_and_longer_than_a_lost_host(monkeypatch):
    site = WorkSite()
    assert site.work.report_s == REPORT_BEATS * 30.0 == 180.0
    assert site.work.report_s >= 2 * site.work.offer_s  # offer_s: a host is down
    monkeypatch.setenv("UMRS_HOST_DOWN_AFTER_SEC", "600")
    slow = HostWork(None, registry=site.registry, broker=site.broker)
    assert slow.report_s == 1200.0


# ── Postgres ────────────────────────────────────────────────────────────────


def test_pg_a_repeated_claim_rekeys_the_one_lease(pg_pool):  # noqa: F811
    site = WorkSite(pg_pool)
    key = site.up()
    first = site.claimed(key)
    again = site.claim(key).json()["assignment"]
    broker = SecretBroker(db_pool=pg_pool, venue=VENUE)
    assert again["assignment_id"] == first["assignment_id"]
    assert again["lease"]["lease_id"] == first["lease"]["lease_id"]
    assert broker.lease_by_plaintext_token(first["lease"]["token"]) is None
    lease = broker.lease_by_plaintext_token(again["lease"]["token"])
    assert (lease.is_valid, lease.host_id) == (True, HOST)
    conn = pg_pool.getconn()
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM secret_leases")
        assert cur.fetchone()[0] == 1
    pg_pool.putconn(conn)
    assert site.claim(key).json()["live"] == [first["assignment_id"]]


def test_pg_a_revoked_lease_is_not_rekeyed(pg_pool):  # noqa: F811
    broker = SecretBroker(db_pool=pg_pool, venue=VENUE)
    lease, old = broker.issue_lease(
        "session-sess-1", "inference-token", "inference", session_id="sess-1", host_id=HOST
    )
    assert broker.rekey_lease(lease.lease_id) is not None
    assert broker.lease_by_plaintext_token(old) is None
    broker.revoke_lease(lease.lease_id)
    assert broker.rekey_lease(lease.lease_id) is None


def test_pg_report_timeout_reads_the_database_clock(pg_pool):  # noqa: F811
    site = WorkSite(pg_pool)
    key = site.up()
    given = site.claimed(key)
    site.report(key, given["assignment_id"], "started")
    assert site.work.expire() == []
    _age(pg_pool, "host_assignments", "reported_at", int(site.work.report_s) + 1)
    assert [a.end_reason for a in site.work.expire()] == ["report_timeout"]
    broker = SecretBroker(db_pool=pg_pool, venue=VENUE)
    assert not broker.lease_by_plaintext_token(given["lease"]["token"]).is_valid
    assert site.report(key, given["assignment_id"], "heartbeat").json()["state"] == "ended"
