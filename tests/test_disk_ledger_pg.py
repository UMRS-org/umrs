"""The disk quota under concurrent uploads, on real PostgreSQL.

A charge (file and knowledge uploads) and a reservation (intake uploads) of
one user take the same lock, so together they never pass the limit. Also the
janitor's two queries for reservations left behind. Needs ``UMRS_TEST_DB_URL`` with the migrations applied; skipped without it.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from umrs.api._intake_janitor import run_pass
from umrs.api.disk_ledger import DiskLedger
from umrs.data_catalog.intake_uploads import IntakeUploadManifest, PgIntakeUploadStore

DB_URL = os.environ.get("UMRS_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="needs UMRS_TEST_DB_URL")

LIMIT = 100
TABLES = ("user_disk_usage", "user_disk_objects", "user_disk_reservations")


@pytest.fixture
def pool(monkeypatch):
    from psycopg2.pool import ThreadedConnectionPool

    monkeypatch.setenv("UMRS_USER_DISK_BYTES_MAX", str(LIMIT))
    made = ThreadedConnectionPool(1, 12, DB_URL)
    yield made
    made.closeall()


@pytest.fixture
def user(pool):
    name = f"disk-{uuid.uuid4().hex[:12]}"
    yield name
    conn = pool.getconn()
    for table in TABLES:
        conn.cursor().execute(f"DELETE FROM {table} WHERE user_id = %s", (name,))
    conn.cursor().execute("DELETE FROM intake_upload_manifests WHERE owner = %s", (name,))
    conn.commit()
    pool.putconn(conn)


def _in_thread(pool, work) -> tuple[threading.Thread, list]:
    """Run ``work(ledger)`` on its own connection; its answer or status code."""
    said: list = []

    def run() -> None:
        conn = pool.getconn()
        try:
            said.append(work(DiskLedger(conn)))
        except HTTPException as exc:
            said.append(exc.status_code)
        finally:
            pool.putconn(conn)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, said


def _held(pool, user: str) -> tuple[int, int]:
    conn = pool.getconn()
    try:
        ledger = DiskLedger(conn)
        return ledger.usage(user), ledger.reserved(user)
    finally:
        pool.putconn(conn)


def _lock_is_free(pool, user: str) -> bool:
    conn = pool.getconn()
    try:
        cur = conn.cursor()
        cur.execute("SELECT pg_try_advisory_xact_lock(hashtext(%s))", (f"disk:{user}",))
        return cur.fetchone()[0]
    finally:
        pool.putconn(conn)  # rolls back: the probe's lock goes


def test_a_charge_waits_for_a_reservation_in_progress(pool, user):
    """The race: the charge read the ledger before the reservation committed."""
    conn = pool.getconn()
    commit = threading.Event()
    held = SimpleNamespace(
        cursor=conn.cursor, rollback=conn.rollback, commit=lambda: commit.wait(20)
    )
    reserving = threading.Thread(
        target=DiskLedger(held).reserve,
        args=(user,),
        kwargs={"reservation_id": f"{user}-1", "byte_size": 80},
        daemon=True,
    )
    reserving.start()
    deadline = time.monotonic() + 10
    while _lock_is_free(pool, user) and time.monotonic() < deadline:
        time.sleep(0.01)
    charging, said = _in_thread(
        pool, lambda ledger: ledger.charge(user, content_hash="h", byte_size=30)
    )
    charging.join(0.5)
    early = list(said)
    commit.set()
    reserving.join(10)
    conn.commit()
    pool.putconn(conn)
    charging.join(10)
    assert (early, said) == ([], [503])
    assert _held(pool, user) == (0, 80)


def test_parallel_lanes_never_pass_the_limit(pool, user):
    start = threading.Barrier(8)

    def lane(index: int):
        def work(ledger: DiskLedger) -> str:
            start.wait(10)
            if index % 2:
                ledger.reserve(user, reservation_id=f"{user}-{index}", byte_size=30)
            else:
                ledger.charge(user, content_hash=f"h{index}", byte_size=30)
            return "ok"

        return work

    runs = [_in_thread(pool, lane(index)) for index in range(8)]
    for thread, _said in runs:
        thread.join(20)
    outcomes = [said[0] for _thread, said in runs]
    assert (outcomes.count("ok"), outcomes.count(503)) == (3, 5)
    assert sum(_held(pool, user)) == 90


def test_the_same_bytes_uploaded_at_once_are_charged_once(pool, user):
    start = threading.Barrier(6)

    def work(ledger: DiskLedger) -> int:
        start.wait(10)
        return ledger.charge(user, content_hash="same", byte_size=30)["charged"]

    runs = [_in_thread(pool, work) for _ in range(6)]
    for thread, _said in runs:
        thread.join(20)
    assert sorted(said[0] for _thread, said in runs) == [0, 0, 0, 0, 0, 30]
    assert _held(pool, user) == (30, 0)


def test_a_settle_cannot_slip_between_the_two_reads_of_a_check(pool, user):
    """Usage read before the settle and reservations after it would count the
    settled bytes nowhere."""
    conn = pool.getconn()
    DiskLedger(conn).reserve(user, reservation_id=f"{user}-1", byte_size=80)
    settling: list = []

    class _SettleAfterUsage(DiskLedger):
        def usage(self, user_id: str) -> int:
            read = super().usage(user_id)
            thread, said = _in_thread(
                pool,
                lambda ledger: ledger.settle(
                    user, reservation_id=f"{user}-1", content_hash="s", byte_size=80
                )["charged"],
            )
            thread.join(0.5)
            settling.append((thread, said))
            return read

    with pytest.raises(HTTPException):
        _SettleAfterUsage(conn).charge(user, content_hash="h", byte_size=30)
    pool.putconn(conn)
    thread, said = settling[0]
    thread.join(10)
    assert said == [80]
    assert _held(pool, user) == (80, 0)


def test_a_refused_upload_frees_the_lock_before_it_deletes_the_bytes(pool, user):
    from umrs.api.files import _charge_upload_quota

    free: list[bool] = []
    s3 = SimpleNamespace(delete_object=lambda **_kw: free.append(_lock_is_free(pool, user)))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(umrs_db_pool=pool)))
    with pytest.raises(HTTPException) as refused:
        _charge_upload_quota(request, s3, "b", "k", ("h", LIMIT + 1), user)
    assert refused.value.status_code == 503
    assert free == [True]


def test_the_gauge_reads_both_numbers_at_one_moment(pool, user):
    """A settle after the gauge's first statement left the bytes in neither."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from umrs.api.quota_status import router

    conn = pool.getconn()
    DiskLedger(conn).reserve(user, reservation_id=f"{user}-1", byte_size=80)

    class _Cursor:
        def __init__(self) -> None:
            self._real = conn.cursor()
            self.fetchone = self._real.fetchone

        def execute(self, sql, params=()) -> None:
            self._real.execute(sql, params)
            thread, _said = _in_thread(
                pool,
                lambda ledger: ledger.settle(
                    user, reservation_id=f"{user}-1", content_hash="s", byte_size=80
                ),
            )
            thread.join(10)

    class _Pool:
        """The gauge's connection settles the upload after each statement."""

        def getconn(self):
            return SimpleNamespace(cursor=_Cursor)

        def putconn(self, _conn) -> None:
            return None

    app = FastAPI()
    app.include_router(router)
    app.state.umrs_db_pool = _Pool()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("umrs.api.quota_status.count_active_agent_units", lambda *_a, **_k: 0)
        patch.setattr("umrs.api.quota_status._remote_session_poles", lambda *_a: (None, None))
        headers = {"X-User-ID": user, "X-Verified-Project-ID": "proj-a"}
        body = TestClient(app).get("/umrs/quota/units", headers=headers).json()
    pool.putconn(conn)
    assert body["disk_bytes"]["current"] + body["disk_reserved_bytes"] == 80
    assert _held(pool, user) == (80, 0)


def _record(user: str, name: str, **fields) -> IntakeUploadManifest:
    return IntakeUploadManifest(
        manifest_id=f"{user}-{name}",
        project_id="proj-a",
        owner=user,
        target_key=name,
        expected_parts=1,
        **fields,
    )


def _reserve_at(pool, user: str, name: str, age: str) -> None:
    conn = pool.getconn()
    DiskLedger(conn).reserve(user, reservation_id=f"{user}-{name}", byte_size=10)
    conn.cursor().execute(
        "UPDATE user_disk_reservations SET created_at = now() - %s::interval "
        "WHERE reservation_id = %s",
        (age, f"{user}-{name}"),
    )
    conn.commit()
    pool.putconn(conn)


def test_a_pass_drops_only_old_reservations_without_a_record(pool, user):
    """A crash between the two writes held the bytes for ever."""
    for name, age in (("lost", "2 hours"), ("open", "2 hours"), ("new", "5 minutes")):
        _reserve_at(pool, user, name, age)
    store = PgIntakeUploadStore(pool)
    store.create(_record(user, "open", reserved_bytes=10))
    run_pass(store, pool, None)
    conn = pool.getconn()
    cur = conn.cursor()
    cur.execute("SELECT reservation_id FROM user_disk_reservations WHERE user_id = %s", (user,))
    left = sorted(row[0] for row in cur.fetchall())
    pool.putconn(conn)
    assert left == [f"{user}-new", f"{user}-open"]


def test_a_pass_finds_an_old_leftover_behind_newer_expired_records(pool, user):
    store = PgIntakeUploadStore(pool)
    _reserve_at(pool, user, "old", "1 minute")
    old = {"created_at": 1.0, "updated_at": 1.0}
    store.create(_record(user, "old", status="expired", reserved_bytes=10, **old))
    for index in range(101):
        store.create(_record(user, str(index), status="expired"))
    run_pass(store, pool, None)
    assert _held(pool, user) == (0, 0)
    assert store.get(f"{user}-old").reserved_bytes == 0
