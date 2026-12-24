"""Which waiting import is handed to the transfer worker, and what a check of
its destination without an answer does (ADR-131 D-4, wave S-5)."""

from __future__ import annotations

import itertools
import sys
import types
from collections import Counter

import psycopg2
import pytest
import source_import_site
from fastapi import HTTPException
from source_import_site import KEY
from umrs.admin import account_cascade as cascade
from umrs.admin.user_authority import UserStoreUnavailable
from umrs.admin.user_store import UserStore
from umrs.jobs import _import_turns as turns
from umrs.jobs import source_import as lane

site = source_import_site.site


class _Client:
    """A transfer worker that never finishes a file by itself."""

    def __init__(self, free: int) -> None:
        self.known: dict[str, dict] = {}
        self.free, self.started = free, []

    def attempts(self):
        return dict(self.known), self.free

    def start(self, _job_id: str, attempt_id: str) -> None:
        self.started.append(attempt_id)
        self.known[attempt_id] = {"state": "running"}
        self.free -= 1


class _Lane:
    """The job lane under many attempts: *client* is the worker, *check* the
    rule for destinations; ``now`` is its clock."""

    def __init__(self, monkeypatch, client, check) -> None:
        self.now, self.checks, self.rule = 1000.0, [], check
        self.step = 0.0  # seconds one question takes
        clock = types.SimpleNamespace(monotonic=lambda: self.now)
        monkeypatch.setattr(lane, "time", clock)
        monkeypatch.setattr(turns, "time", clock)
        monkeypatch.setattr(lane, "_view", lane._WorkerView())
        monkeypatch.setattr(lane, "configured_client", lambda: client)
        monkeypatch.setattr(lane, "_destination_check", self._check if check else None)

    def _check(self, _bucket, _key, user, _project) -> str | None:
        self.checks.append(user)
        return self.rule(user)

    def poll(self, attempts: dict[str, list[str]]) -> dict[str, str]:
        """One monitor cycle, *attempts* (per owner) in that order."""
        self.now += lane.FRESH_SECONDS
        found = {}
        for user, ids in attempts.items():
            spec = {"source_id": "s", "path": "p", "bucket": "b", "key": "k"}
            job = types.SimpleNamespace(job_id="job-1", user_id=user, project_id="p", spec=spec)
            for attempt_id in list(ids):
                self.now += self.step
                answer = lane._view.state(attempt_id, job)
                found[attempt_id] = answer["state"] if answer else "unknown"
        return found


def _files(user: str, count: int) -> dict[str, list[str]]:
    return {user: [f"{user}-{n}" for n in range(count)]}


def _owners(attempt_ids) -> dict[str, int]:
    return dict(Counter(attempt_id.split("-")[0] for attempt_id in attempt_ids))


def _no_answer(_user: str) -> str:
    raise RuntimeError("too many clients")


@pytest.mark.parametrize("rule", [None, _no_answer])
def test_a_check_without_an_answer_fails_no_file(monkeypatch, rule):
    """No rule yet (the first poll of a start), or a database that does not
    answer: every waiting file lost a try in one poll."""
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, rule)
    files = _files("alice", 30)
    assert set(site_lane.poll(files).values()) == {"running"}
    assert len(site_lane.checks) == (0 if rule is None else 1)
    monkeypatch.setattr(lane, "_destination_check", lambda *_a: None)
    site_lane.poll(files)
    assert client.started == []  # not asked again at once
    site_lane.now += lane.UNSURE_SECONDS
    site_lane.poll(files)
    assert len(client.started) == 8


def test_an_owner_whose_check_never_answers_does_not_stop_the_others(monkeypatch):
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, lambda u: _no_answer(u) if u == "bob" else None)
    files = {**_files("bob", 3), **_files("alice", 2)}
    for _ in range(4):
        states = site_lane.poll(files)
        site_lane.now += lane.UNSURE_SECONDS
    assert sorted(client.started) == ["alice-0", "alice-1"]
    assert {states[f"bob-{n}"] for n in range(3)} == {"running"}


def test_only_the_refused_files_fail(monkeypatch):
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, lambda u: "files.bucket_denied" if u == "bob" else None)
    files = {**_files("bob", 3), **_files("alice", 2)}
    site_lane.poll(files)
    states = site_lane.poll(files)
    assert {k for k, v in states.items() if v == "failed"} == {"bob-0", "bob-1", "bob-2"}
    assert sorted(client.started) == ["alice-0", "alice-1"]


def _finish_one(client, files: dict[str, list[str]], owner: str) -> None:
    done = next(k for k, v in client.known.items() if k.startswith(owner) and v)
    del client.known[done]
    files[owner].remove(done)
    client.free += 1


def test_one_large_import_does_not_hold_back_the_others(monkeypatch):
    """Bob's one file waited until all of Alice's had ended."""
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, lambda _u: None)
    files = _files("alice", 50)
    site_lane.poll(files)
    assert _owners(client.known) == {"alice": 8}  # nobody else waits
    files.update(_files("bob", 20))
    site_lane.poll(files)  # Bob's files are known to wait from here on
    for _ in range(4):
        _finish_one(client, files, "alice")
        site_lane.poll(files)
    assert _owners(client.known) == {"alice": 4, "bob": 4}
    files.update(_files("carol", 1))
    site_lane.poll(files)
    _finish_one(client, files, "alice")
    site_lane.poll(files)
    assert _owners(client.known) == {"alice": 3, "bob": 4, "carol": 1}
    for owner in ("carol", "bob", "bob", "alice"):
        _finish_one(client, files, owner)
        site_lane.poll(files)
    assert _owners(client.known) == {"alice": 4, "bob": 4}


def test_an_attempt_nobody_asks_about_waits_no_more(monkeypatch):
    """Cancelled while it waited: it takes no slot and no other's share."""
    client = _Client(free=0)
    site_lane = _Lane(monkeypatch, client, lambda _u: None)
    site_lane.poll({**_files("bob", 1), **_files("alice", 9)})
    site_lane.now += turns.STALE_SECONDS + 1
    for _ in range(turns.STALE_ROUNDS):
        site_lane.poll(_files("alice", 9))
    client.free = 8
    site_lane.poll(_files("alice", 9))
    assert _owners(client.started) == {"alice": 8}


def _seconds_for(monkeypatch, unanswered: list[str], count: int) -> float:
    """How long *count* files of Alice take when each cycle ends one file and
    the checks of the *unanswered* owners never have an answer."""
    client = _Client(free=2)
    site_lane = _Lane(monkeypatch, client, lambda u: _no_answer(u) if u in unanswered else None)
    files = {**{user: [f"{user}-0"] for user in unanswered}, **_files("alice", count)}
    begin = site_lane.now
    while files["alice"]:
        assert site_lane.now - begin < 3600
        site_lane.poll(files)
        if client.known:
            _finish_one(client, files, "alice")
    assert _owners(client.started) == {"alice": count}
    return site_lane.now - begin


@pytest.mark.parametrize("unanswered", [["bob"], ["bob", "carol"], ["bob", "carol", "dave"]])
def test_checks_that_never_answer_do_not_slow_the_others(monkeypatch, unanswered):
    """Bob's one file stopped all hand-overs for 15 s, again and again. Two
    new faults in a row may stop them, but only once per owner."""
    alone = _seconds_for(monkeypatch, [], 60)
    pauses = (len(unanswered) - 1) * (lane.UNSURE_SECONDS + lane.FRESH_SECONDS)
    slowed = _seconds_for(monkeypatch, unanswered, 60)
    assert slowed <= alone + pauses + 2 * lane.FRESH_SECONDS


def test_an_owner_without_an_answer_takes_no_share_of_the_slots(monkeypatch):
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, lambda u: _no_answer(u) if u == "bob" else None)
    site_lane.poll({**_files("bob", 3), **_files("alice", 20)})
    assert _owners(client.known) == {"alice": 8}


def test_the_pause_of_an_owner_without_an_answer_grows(monkeypatch):
    """Up to a limit, and an answer ends it."""
    down = [True]
    client = _Client(free=1)
    site_lane = _Lane(monkeypatch, client, lambda u: _no_answer(u) if down[0] else None)
    asked = []
    for _ in range(700):
        before = len(site_lane.checks)
        site_lane.poll(_files("bob", 2))
        if len(site_lane.checks) > before:
            asked.append(site_lane.now)
    gaps = [late - early for early, late in itertools.pairwise(asked)]
    longest = turns.LONGEST_PAUSES * lane.UNSURE_SECONDS
    assert gaps == sorted(gaps)
    assert gaps[0] <= lane.UNSURE_SECONDS + lane.FRESH_SECONDS
    assert longest <= gaps[-1] <= longest + lane.FRESH_SECONDS
    down[0] = False
    site_lane.now += longest
    site_lane.poll(_files("bob", 2))
    assert len(client.started) == 1


def test_a_shared_fault_is_not_asked_about_for_every_owner(monkeypatch):
    """The database is away: the owners' checks do not follow each other, as
    each may take long, and the files go on once it is back."""
    down = [True]
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, lambda u: _no_answer(u) if down[0] else None)
    files = {f"user{n}": [f"user{n}-0"] for n in range(12)}
    begin = site_lane.now
    while site_lane.now < begin + 300:
        site_lane.poll(files)
    assert len(site_lane.checks) <= 2 + 300 / lane.UNSURE_SECONDS
    down[0] = False
    site_lane.now += lane.UNSURE_SECONDS
    site_lane.poll(files)
    assert len(client.started) == 8


def test_refused_files_fail_when_a_cycle_takes_long(monkeypatch):
    """A refusal was dropped by age before its attempt was asked about."""
    client = _Client(free=0)
    site_lane = _Lane(monkeypatch, client, lambda _u: "files.bucket_denied")
    site_lane.step = 3.0
    files = _files("alice", 40)["alice"]
    assert site_lane.step * len(files) > turns.STALE_SECONDS
    site_lane.poll({"alice": files})
    site_lane.poll({"alice": files[:30]})
    client.free = 1  # a slot becomes free late in the cycle
    states = site_lane.poll({"alice": files[30:]})
    for _ in range(3):
        waiting = [name for name in files if states.get(name) != "failed"]
        states |= site_lane.poll({"alice": waiting})
    assert set(states.values()) == {"failed"}
    assert len(site_lane.checks) == len(files)


def test_a_refusal_waits_out_many_cycles_of_the_others(monkeypatch):
    client = _Client(free=0)
    site_lane = _Lane(monkeypatch, client, lambda u: "files.bucket_denied" if u == "bob" else None)
    site_lane.poll(_files("bob", 1))
    client.free = 1
    site_lane.poll(_files("carol", 1))  # this question refuses Bob's file
    client.free = 0
    for _ in range(int(2 * turns.STALE_SECONDS / lane.FRESH_SECONDS)):
        site_lane.poll(_files("carol", 2))
    client.free = 1
    site_lane.poll(_files("carol", 1))
    assert site_lane.poll(_files("bob", 1)) == {"bob-0": "failed"}
    assert site_lane.checks.count("bob") == 1


def test_an_owner_asked_about_long_ago_in_the_cycle_keeps_the_turn(monkeypatch):
    client = _Client(free=8)
    site_lane = _Lane(monkeypatch, client, lambda _u: None)
    files = _files("alice", 60)
    site_lane.poll(files)
    site_lane.step = 3.0
    early, late = files["alice"][:40], files["alice"][40:]
    site_lane.poll({**_files("bob", 1), "alice": early})
    _finish_one(client, files, "alice")
    site_lane.poll({"alice": late})  # the same cycle, over a minute later
    assert client.started[-1] == "bob-0"


# -- the ownership of a destination -----------------------------------------------------


class _Lookups:
    """``UserBucketStore`` whose lookups answer, or fail."""

    def __init__(self, owner: str | None = None, *, down: bool = False) -> None:
        self.owner, self.down = owner, down

    def _asked(self) -> None:
        if self.down:
            raise psycopg2.OperationalError("too many clients")

    def get(self, _bucket: str):
        self._asked()
        return self.owner and types.SimpleNamespace(owner_id=self.owner)

    def owner_of(self, bucket: str):
        found = self.get(bucket)
        return found.owner_id if found else None

    def can_access(self, _bucket: str, user: str) -> bool:
        self._asked()
        return user == self.owner


@pytest.fixture
def ownership(site, monkeypatch):
    """The destination rule over real ownership code and chosen lookups."""
    import umrs.api.sources as mod
    from umrs.shared.storage import user_buckets

    monkeypatch.setattr(mod.files_api, "get_s3_config", lambda: site.worker.default_store)

    def ask(lookups: _Lookups, bucket: str = "team-data") -> str | None:
        user_buckets.set_user_bucket_store(lookups)
        return mod._destination_refusal(bucket, KEY, "alice", "proj-a")

    yield ask
    user_buckets.set_user_bucket_store(None)


def test_a_denial_needs_an_answer(ownership):
    """A lookup that fails reads as "not yours" elsewhere; here it raises."""
    assert ownership(_Lookups("alice")) is None
    assert ownership(_Lookups("bob")) == "files.bucket_denied"
    with pytest.raises(psycopg2.OperationalError):
        ownership(_Lookups("alice", down=True))


def test_a_denial_that_a_second_look_takes_back_is_no_denial(ownership, monkeypatch):
    import umrs.server.step_staging as staging

    monkeypatch.setattr(staging, "bucket_owned_by", lambda _b, _u: False)
    with pytest.raises(staging.BucketOwnershipUnknown):
        ownership(_Lookups("alice"))


def test_a_provisioned_name_without_a_registry_is_not_denied(ownership, monkeypatch):
    import umrs.server.step_staging as staging

    monkeypatch.setattr(staging, "_bucket_registry", None)
    with pytest.raises(staging.BucketOwnershipUnknown):
        ownership(_Lookups(), "alice.p.data")
    monkeypatch.setattr(staging, "_bucket_registry", _registry())
    assert ownership(_Lookups(), "alice.p.data") == "files.bucket_denied"


def _registry():
    """An empty ``BucketsCfg`` as the rule reads it."""
    return types.SimpleNamespace(
        get=lambda _bucket: None, find_by_output_path=lambda _bucket: (None, None)
    )


def test_an_unreadable_project_store_is_no_refusal(ownership):
    from umrs.shared.storage import project_storage

    class Unreadable:
        def __getattr__(self, _name):
            def fail(*_a, **_kw):
                raise project_storage.ProjectStorageUnavailable("no answer")

            return fail

    project_storage.set_project_storage_resolver(Unreadable())
    with pytest.raises(HTTPException) as caught:
        ownership(_Lookups("alice"))
    assert caught.value.status_code == 503


@pytest.fixture
def accounts(tmp_path, monkeypatch):
    """Alice's account, in proj-a, under enforced memberships."""
    monkeypatch.setenv("UMRS_USER_FILES_DIR", str(tmp_path))
    monkeypatch.setenv("UMRS_PROJECT_MEMBERSHIP", "enforce")
    monkeypatch.setattr(cascade, "_member_of", lambda _pool, record, _id: set(record.projects))
    users = UserStore(tmp_path)
    users.create("alice", projects=["proj-a"])
    return users


def test_an_owner_without_standing_writes_nothing(ownership, accounts):
    """The source is the project's and the bucket Alice's own: nothing else
    asks whether she is still in the project."""
    own = _Lookups("alice")
    assert ownership(own) is None
    accounts.update("alice", projects=[])
    assert ownership(own) == "project_membership_revoked"
    accounts.set_disabled("alice", True)
    assert ownership(own) == "account_disabled"


def test_a_standing_nobody_can_read_is_no_refusal(ownership, monkeypatch):
    def away(_name):
        raise UserStoreUnavailable("no answer")

    monkeypatch.setattr(cascade, "read_record", away)
    with pytest.raises(UserStoreUnavailable):
        ownership(_Lookups("alice"))


# -- the server's start -------------------------------------------------------------------


class _Started(Exception):
    """The start reached the job runtime."""


def _nothing(*_a, **_kw) -> None:
    return None


def test_the_server_installs_the_rule_before_the_job_runtime(monkeypatch):
    """The runtime polls at once, and only the HTTP app, which starts later,
    loaded the rule: the first batch of waiting files failed in between."""
    import server_umrs
    import umrs.api
    import umrs.api.sources as loaded
    import umrs.server.step_staging as staging
    import umrs.workflow_plans as plans
    from umrs.orchestrator import registry_backend

    seen: list[object] = []

    def start() -> None:
        seen.append(lane._destination_check)
        raise _Started

    configured = types.SimpleNamespace(buckets_cfg=types.SimpleNamespace())
    stubs = {
        "configure_server_logging": _nothing,
        "check_umrs_config_directory": lambda: "/nonexistent",
        "create_umrs_server_db_user": _nothing,
        "create_server_db_pool": _nothing,
        "ThreadPoolManager": lambda: types.SimpleNamespace(
            metrics=lambda: types.SimpleNamespace(max_workers=1)
        ),
        "TaskManager": lambda *_a, **_kw: types.SimpleNamespace(active_threads=None),
        "perform_initial_config": lambda *_a, **_kw: (
            types.SimpleNamespace(),
            configured,
            None,
            None,
        ),
        "reconcile_status_on_startup": _nothing,
        "start_durable_job_runtime_from_env": start,
    }
    for name, value in stubs.items():
        monkeypatch.setattr(server_umrs, name, value)
    monkeypatch.setattr(registry_backend, "drop_read_only_flag_in_owner", _nothing)
    monkeypatch.setattr(plans, "enforce_plan_key_at_startup", _nothing)
    monkeypatch.setattr(staging, "_bucket_registry", None)
    monkeypatch.setattr(sys, "argv", ["server_umrs"])
    # As in a fresh process: nothing has loaded the routes yet.
    monkeypatch.setattr(umrs.api, "sources", loaded)
    monkeypatch.delitem(sys.modules, "umrs.api.sources")
    monkeypatch.setattr(lane, "_destination_check", None)
    with pytest.raises(_Started):
        server_umrs.main()
    assert callable(seen[0])
