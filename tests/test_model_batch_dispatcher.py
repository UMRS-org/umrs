"""ModelBatchDispatcher: per-model merge, per-kind limits, order, errors.

A fake ``submit`` records each job and returns a Future the test completes
by hand, hence no pool, S3, Slurm or model is involved.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from umrs.core.model_batch_dispatcher import (
    DEFAULT_MAX_LOCAL,
    DEFAULT_MAX_RIVAULT,
    LOCAL,
    MAX_LOCAL_ENV,
    MAX_RIVAULT_ENV,
    RIVAULT,
    ModelBatchDispatcher,
    group_kind,
    max_local_from_env,
    max_rivault_from_env,
)
from umrs.core.TaskCmdStatus import TaskStatus

TIMEOUT = 2.0
LOCAL_MODEL = SimpleNamespace(type="loaded", model_name="resnet")
RIVAULT_MODEL = SimpleNamespace(type="rivault", model_name="hmae")


class FakeSubmit:
    """Records submitted jobs; each returns a Future completed by finish()."""

    def __init__(self, fail_models=()):
        self.jobs: list[dict] = []
        self.fail_models = set(fail_models)
        self._cond = threading.Condition()

    def __call__(self, name, items, callbacks, users, context):
        if name in self.fail_models:
            raise RuntimeError(f"submit failed for {name}")
        future: Future = Future()
        with self._cond:
            self.jobs.append(
                {"model": name, "items": items, "callbacks": callbacks,
                 "users": users, "context": context, "future": future}
            )
            self._cond.notify_all()
        return future

    def wait_jobs(self, n):
        deadline = time.monotonic() + TIMEOUT
        with self._cond:
            while len(self.jobs) < n:
                left = deadline - time.monotonic()
                assert left > 0, f"expected {n} job(s), got {len(self.jobs)}"
                self._cond.wait(left)
        return self.jobs

    def finish(self, index):
        self.jobs[index]["future"].set_result(None)

    def buckets(self, index):
        return [i["bucket"] for i in self.jobs[index]["items"]]


def group(name, client="c", model=LOCAL_MODEL):
    """One bucket item *name* for *client*: (items, callbacks, users)."""
    return [{"bucket": name, "model": model}], {client: (lambda _status: None)}, [f"user-{name}"]


def settle():
    """Let the dispatcher thread act on what was just deposited or finished."""
    time.sleep(0.1)


@pytest.fixture
def make():
    made = []

    def _make(submit, max_local=1, max_rivault=1):
        d = ModelBatchDispatcher(submit, max_local=max_local, max_rivault=max_rivault)
        made.append(d)
        return d

    yield _make
    for d in made:
        d.close()


def test_group_kind():
    assert group_kind([{"model": RIVAULT_MODEL}]) == RIVAULT
    assert group_kind([{"model": LOCAL_MODEL}]) == LOCAL
    assert group_kind([{"model": "a string"}]) == LOCAL


def test_groups_of_one_model_waiting_for_a_slot_are_merged(make):
    submit = FakeSubmit()
    d = make(submit)
    d.deposit("resnet", *group("b1", "u1"), context="ctx1")
    submit.wait_jobs(1)  # alone: the slot was free
    d.deposit("resnet", *group("b2", "u2"), context="ctx2")
    d.deposit("resnet", *group("b3", "u3"), context="ctx3")
    settle()
    assert len(submit.jobs) == 1  # slot busy: b2, b3 wait
    submit.finish(0)
    job = submit.wait_jobs(2)[1]
    assert submit.buckets(1) == ["b2", "b3"]
    assert job["users"] == ["user-b2", "user-b3"]
    assert sorted(job["callbacks"]) == ["u2", "u3"]
    assert job["context"] == "ctx2"  # the oldest merged group's


def test_groups_are_merged_per_model_only(make):
    submit = FakeSubmit()
    d = make(submit)
    d.deposit("resnet", *group("r1"))
    submit.wait_jobs(1)
    d.deposit("clip", *group("c1"))
    d.deposit("resnet", *group("r2"))
    d.deposit("clip", *group("c2"))
    submit.finish(0)
    submit.wait_jobs(2)
    submit.finish(1)
    jobs = submit.wait_jobs(3)
    by_model = {j["model"]: [i["bucket"] for i in j["items"]] for j in jobs[1:]}
    assert by_model == {"clip": ["c1", "c2"], "resnet": ["r2"]}


def test_model_with_oldest_waiting_group_goes_first(make):
    submit = FakeSubmit()
    d = make(submit)
    d.deposit("resnet", *group("r1"))
    submit.wait_jobs(1)
    d.deposit("clip", *group("c1"))  # oldest waiting group
    d.deposit("resnet", *group("r2"))
    submit.finish(0)
    assert submit.wait_jobs(2)[1]["model"] == "clip"


def test_local_limit_is_shared_by_all_local_models(make):
    submit = FakeSubmit()
    d = make(submit, max_local=2)
    for model in ("m1", "m2", "m3"):
        d.deposit(model, *group(model))
    submit.wait_jobs(2)
    settle()
    assert len(submit.jobs) == 2
    assert d.snapshot()["running_local"] == 2
    submit.finish(0)
    assert submit.wait_jobs(3)[2]["model"] == "m3"


def test_rivault_limit_is_per_model(make):
    submit = FakeSubmit()
    d = make(submit, max_rivault=2)
    for i in range(3):
        d.deposit("hmae", *group(f"h{i}", model=RIVAULT_MODEL))
        submit.wait_jobs(min(i + 1, 2))
    d.deposit("sam3", *group("s0", model=RIVAULT_MODEL))
    submit.wait_jobs(3)
    settle()
    # hmae: 2 running (its limit), h2 waits; sam3 has its own limit
    assert [j["model"] for j in submit.jobs] == ["hmae", "hmae", "sam3"]
    assert d.snapshot()["waiting"] == {"hmae": 1}
    submit.finish(0)
    assert submit.wait_jobs(4)[3]["model"] == "hmae"
    assert submit.buckets(3) == ["h2"]


def test_kinds_do_not_wait_for_each_other(make):
    submit = FakeSubmit()
    d = make(submit, max_local=1, max_rivault=1)
    d.deposit("resnet", *group("r1"))
    d.deposit("hmae", *group("h1", model=RIVAULT_MODEL))
    jobs = submit.wait_jobs(2)  # both start: the local slot does not block RiVault
    assert {j["model"] for j in jobs} == {"resnet", "hmae"}
    rivault_index = next(i for i, j in enumerate(jobs) if j["model"] == "hmae")
    d.deposit("resnet", *group("r2"))
    d.deposit("hmae", *group("h2", model=RIVAULT_MODEL))
    settle()
    assert len(submit.jobs) == 2
    submit.finish(rivault_index)  # the RiVault job ends: only RiVault may start
    assert submit.wait_jobs(3)[2]["model"] == "hmae"
    settle()
    assert len(submit.jobs) == 3


def test_same_client_in_two_merged_groups_gets_both_callbacks(make):
    submit = FakeSubmit()
    d = make(submit)
    d.deposit("resnet", *group("b0", "other"))
    submit.wait_jobs(1)
    seen = []
    d.deposit("resnet", [{"bucket": "b1", "model": LOCAL_MODEL}],
              {"u": lambda s: seen.append(("group1", s))}, ["x"])
    d.deposit("resnet", [{"bucket": "b2", "model": LOCAL_MODEL}],
              {"u": lambda s: seen.append(("group2", s))}, ["y"])
    submit.finish(0)
    job = submit.wait_jobs(2)[1]
    job["callbacks"]["u"](TaskStatus.RUNNING)
    assert seen == [("group1", TaskStatus.RUNNING), ("group2", TaskStatus.RUNNING)]


def test_failed_submission_sets_error_and_frees_the_slot(make):
    submit = FakeSubmit(fail_models={"broken"})
    d = make(submit)
    statuses = []
    d.deposit("broken", [{"bucket": "x", "model": LOCAL_MODEL}], {"u": statuses.append}, ["x"])
    d.deposit("resnet", *group("ok"))
    job = submit.wait_jobs(1)[0]
    assert job["model"] == "resnet"  # the slot was given back
    assert statuses == [TaskStatus.ERROR]


def test_close_fails_queued_groups(make):
    submit = FakeSubmit()
    d = make(submit)
    running_statuses = []
    queued_statuses = []
    d.deposit("resnet", [{"bucket": "running", "model": LOCAL_MODEL}],
              {"running": running_statuses.append}, ["running"])
    running_job = submit.wait_jobs(1)[0]
    d.deposit("resnet", [{"bucket": "queued-1", "model": LOCAL_MODEL}],
              {"queued-1": lambda s: queued_statuses.append(("queued-1", s))}, ["q1"])
    d.deposit("resnet", [{"bucket": "queued-2", "model": LOCAL_MODEL}],
              {"queued-2": lambda s: queued_statuses.append(("queued-2", s))}, ["q2"])
    settle()
    assert d.snapshot()["waiting"] == {"resnet": 2}

    d.close()

    assert queued_statuses == [
        ("queued-1", TaskStatus.ERROR),
        ("queued-2", TaskStatus.ERROR),
    ]
    assert running_statuses == []
    assert d.wait_idle(TIMEOUT)
    with pytest.raises(RuntimeError, match="ModelBatchDispatcher is closed"):
        d.deposit("late", *group("late"))
    assert (len(submit.jobs), d.snapshot()["waiting"]) == (1, {})

    d.close()
    assert queued_statuses == [
        ("queued-1", TaskStatus.ERROR),
        ("queued-2", TaskStatus.ERROR),
    ]

    running_job["callbacks"]["running"](TaskStatus.COMPLETED)
    submit.finish(0)
    assert running_statuses == [TaskStatus.COMPLETED]
    assert d.wait_idle(TIMEOUT)


def test_deposit_returns_without_waiting_for_a_slot(make):
    submit = FakeSubmit()
    d = make(submit)
    d.deposit("resnet", *group("b1"))
    first = submit.wait_jobs(1)[0]

    def deposit_all():
        for i in range(50):
            d.deposit("resnet", *group(f"b{i + 2}"))

    # The only slot stays taken: a deposit that waited for it would never end.
    depositor = threading.Thread(target=deposit_all, daemon=True)
    depositor.start()
    depositor.join(10 * TIMEOUT)
    assert not depositor.is_alive()
    assert not first["future"].done()
    assert d.snapshot()["waiting"] == {"resnet": 50}
    assert d.has_waiting()


def test_limits_from_env(monkeypatch):
    monkeypatch.delenv(MAX_LOCAL_ENV, raising=False)
    monkeypatch.delenv(MAX_RIVAULT_ENV, raising=False)
    assert max_local_from_env() == DEFAULT_MAX_LOCAL == 1
    assert max_rivault_from_env() == DEFAULT_MAX_RIVAULT == 16
    monkeypatch.setenv(MAX_LOCAL_ENV, "3")
    monkeypatch.setenv(MAX_RIVAULT_ENV, "4")
    assert max_local_from_env() == 3
    assert max_rivault_from_env() == 4
    monkeypatch.setenv(MAX_LOCAL_ENV, "0")
    monkeypatch.setenv(MAX_RIVAULT_ENV, "many")
    assert max_local_from_env() == DEFAULT_MAX_LOCAL
    assert max_rivault_from_env() == DEFAULT_MAX_RIVAULT


def test_dispatch_key_follows_the_rivault_job_cache_key():
    from umrs.core.UMRSThreads import _dispatch_key

    local = SimpleNamespace(type="loaded", model_name="Resnet 50", model=object())
    assert _dispatch_key(local) == "Resnet 50"
    hmae = SimpleNamespace(
        type="rivault", model_name="hmae",
        model={"model_type": "bentoml://hmae", "vision_model_config": {"task": "embed"}},
    )
    sam3 = SimpleNamespace(
        type="rivault", model_name="hmae",
        model={"model_type": "bentoml://hmae", "vision_model_config": {"task": "segment"}},
    )
    plain = SimpleNamespace(type="rivault", model_name="txt", model={"model_type": "openai://e5"})
    assert _dispatch_key(hmae) == "hmae:bentoml://hmae:embed"
    assert _dispatch_key(hmae) != _dispatch_key(sam3)  # two endpoints, never merged
    assert _dispatch_key(plain) == "txt:openai://e5"


def test_idle_queue_is_forgotten(make):
    """Queue keys hold object ids that change at every hot reload: a queue
    with nothing waiting or running must not stay."""
    submit = FakeSubmit()
    d = make(submit)
    d.deposit("resnet", *group("b1"))
    submit.wait_jobs(1)
    d.deposit("resnet", *group("b2"))
    assert len(d._queues) == 1
    submit.finish(0)
    submit.wait_jobs(2)
    assert len(d._queues) == 1  # b2 runs: the queue stays
    submit.finish(1)
    assert d.wait_idle(TIMEOUT)
    assert d._queues == {}
    d.deposit("resnet", *group("b3"))  # and comes back on demand
    assert submit.wait_jobs(3)[2]["model"] == "resnet"
