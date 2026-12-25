"""Sessions on agent hosts, on Postgres (SH-H3c).

What only a real database decides: the session row's host column and its
compare-and-set, one assignment for two offers at once, two sites in one
database, and the hosts janitor ending a session whose host went down.

Env-gated like the other ``*_pg`` suites; a scratch schema, dropped afterwards.
"""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from test_hosts_janitor_pg import (
    _BASE,
    _JOBS,
    _MIGRATIONS,
    _db_url,
    _exec,
    _SchemaPool,
)
from umrs.hosts.janitor import HostJanitor
from umrs.hosts.registry import HostRegistry
from umrs.hosts.work import HostWork, WorkRefused
from umrs.jobs.secret_broker import SecretBroker

from umrs_r4.venues.agent_sessions import AgentSessions
from umrs_r4.venues.frontend_podman import ProvisionConfig
from umrs_r4.venues.host_sessions import VenueHostSessions
from umrs_r4.venues.venue_sessions import DRAIN_STATES, VenueSessionStore

pytestmark = pytest.mark.skipif(_db_url() is None, reason="no CI-shape Postgres")

SRC = "11111111-1111-4111-8111-111111111111"
HOST = "hostd-1"
_LATER = (
    "0125_session_policy.sql",
    "*_hosts.sql",
    "*_host_identity.sql",
    "*_host_token_marker.sql",
    "*_host_assignments.sql",
)


@pytest.fixture()
def pool():
    import psycopg2

    url = _db_url()
    schema = f"shh3c_{uuid.uuid4().hex[:12]}"
    admin = psycopg2.connect(url)
    with admin.cursor() as cur:
        cur.execute(f"CREATE SCHEMA {schema}")
        cur.execute(f"SET search_path TO {schema}")
        for name in _BASE:
            cur.execute((_MIGRATIONS / name).read_text())
        for pattern in _LATER:
            cur.execute(next(_MIGRATIONS.glob(pattern)).read_text())
        cur.execute(_JOBS)
    admin.commit()
    yield _SchemaPool(url, schema)
    with admin.cursor() as cur:
        cur.execute(f"DROP SCHEMA {schema} CASCADE")
    admin.commit()
    admin.close()


class _Site:
    """One site's registry, broker, assignments and session rows."""

    def __init__(self, pool: Any, venue: str = "site-a") -> None:
        self.pool, self.venue = pool, venue
        self.registry = HostRegistry(pool, venue=venue)
        self.registry.register("local")
        self.registry.register(HOST, launch_mode="agent")
        self.broker = SecretBroker(db_pool=pool, venue=venue)
        self.work = HostWork(pool, registry=self.registry, broker=self.broker)
        self.store = VenueSessionStore(pool)
        self.agent = AgentSessions(self.work, self.store, pool)

    def reserve(self, sid: str, host: str = HOST) -> Any:
        job_id = f"job-{sid}"
        _exec(
            self.pool,
            "INSERT INTO jobs VALUES (%s, %s, 'proj-1')",
            (job_id, self.venue),
        )
        return self.store.upsert_provisioning(
            session_id=sid,
            user_id="alice",
            subnet="172.30.0.0/24",
            source_names=("own-model",),
            source_ids=(SRC,),
            default_source_id=SRC,
            default_source_name="own-model",
            web_policy="public",
            job_id=job_id,
            host_id=host,
        )

    def offer(self, sid: str) -> Any:
        return self.agent.offer(HOST, _config(sid), f"job-{sid}")

    def started(self, sid: str) -> Any:
        """Reserved, offered, claimed and reported started; the claim."""
        self.reserve(sid)
        self.offer(sid)
        given = self.work.claim(HOST)
        self.work.report(HOST, given.assignment.assignment_id, "started")
        return given


def _config(sid: str) -> ProvisionConfig:
    return ProvisionConfig(
        session_id=sid,
        owner="alice",
        source_ids=(SRC,),
        default_source_id=SRC,
        subnet="172.30.0.0/24",
        infer_host="infer.internal",
        project="proj-1",
        worker_image="registry.example/worker@sha256:" + "a" * 64,
    )


def test_the_row_records_its_host(pool):
    site = _Site(pool)
    row = site.reserve("s1")
    assert (row.host_id, row.on_agent_host, row.state) == (HOST, True, "provisioning")
    again = site.store.upsert_provisioning(
        session_id="s1",
        user_id="alice",
        subnet="172.30.1.0/24",
        source_names=("own-model",),
        source_ids=(SRC,),
        default_source_id=SRC,
        default_source_name="own-model",
        web_policy="public",
    )
    assert (again.host_id, again.on_agent_host, again.job_id) == ("local", False, "job-s1")


def test_a_change_applies_only_from_the_named_states(pool):
    site = _Site(pool)
    site.reserve("s1")
    started = site.store.change_if("s1", ("provisioning",), state="running", lease_id="lease-1")
    assert (started.state, started.lease_id, started.stopped_at) == (
        "running",
        "lease-1",
        None,
    )
    assert site.store.change_if("s1", ("provisioning",), state="failed") is None
    noted = site.store.change_if("s1", DRAIN_STATES, reason="stopping: x")
    assert (noted.state, noted.reason) == ("running", "stopping: x")
    ended = site.store.change_if("s1", DRAIN_STATES, state="stopped", reason="done")
    assert ended.state == "stopped" and ended.stopped_at is not None
    assert site.store.change_if("s1", DRAIN_STATES, state="failed") is None
    assert site.store.get("s1").reason == "done"


def test_offer_start_stop_and_the_hosts_confirmation(pool):
    site = _Site(pool)
    given = site.started("s1")
    row = site.agent.settle(site.store.get("s1"))
    assert (row.state, row.lease_id) == ("running", given.lease.lease_id)

    asked = site.agent.request_stop(row, cause="owner", detail="stopped by user")
    assert (asked.state, asked.reason) == ("running", "stopping: stopped by user")
    assert not site.broker.get_lease(given.lease.lease_id).is_valid
    assert site.agent.settle(asked).state == "running"

    site.work.ack_stop(HOST, given.assignment.assignment_id)
    ended = site.agent.settle(site.store.get("s1"))
    assert (ended.state, ended.reason) == ("stopped", "stopped by user")
    assert site.work.latest_for_session("s1").end_reason == "stopped: owner"


def test_two_offers_at_once_make_one_assignment(pool):
    site = _Site(pool)
    site.reserve("s1")

    def offer(_n: int) -> str:
        try:
            return site.offer("s1").assignment_id
        except WorkRefused as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=4) as runner:
        answers = list(runner.map(offer, range(4)))
    assert sorted(a[:4] for a in answers) == ["asg-", "sess", "sess", "sess"]
    assert len(site.work.live_on_host(HOST)) == 1


def test_a_host_of_one_site_never_receives_a_session_of_another(pool):
    """Both sites enrolled a host of the same name, in one database."""
    here, there = _Site(pool), _Site(pool, venue="site-b")
    there.reserve("s-b")
    item = there.offer("s-b")
    assert here.work.claim(HOST).assignment is None
    assert here.work.latest_for_session("s-b") is None
    assert here.work.report(HOST, item.assignment_id, "started").refusal
    assert here.work.request_stop("s-b", "owner") is None
    assert there.work.claim(HOST).assignment.assignment_id == item.assignment_id


def test_the_janitor_ends_a_session_whose_host_went_down(pool):
    """Before the row named its host, the janitor found no session on it."""
    site = _Site(pool)
    given = site.started("s1")
    site.agent.settle(site.store.get("s1"))
    _exec(
        pool,
        "UPDATE hosts SET last_heartbeat_at = now() - interval '91 s' WHERE host_id = %s",
        (HOST,),
    )
    janitor = HostJanitor(
        site.registry,
        broker=site.broker,
        sessions=[VenueHostSessions(pool)],
        down_after_s=90,
        work=site.work,
    )
    report = janitor.sweep()
    row = site.store.get("s1")
    assert report.lost == ["s1"]
    assert row.state == "host_lost" and HOST in row.reason
    assert site.work.latest_for_session("s1").end_reason.startswith("host_lost")
    assert not site.broker.get_lease(given.lease.lease_id).is_valid
    assert site.agent.settle(row).state == "host_lost"
