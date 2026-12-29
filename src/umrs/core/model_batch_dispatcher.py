"""Per-model dynamic batching of PROCESS_OBJECTS work before inference.

Why
---
Each PROCESS_OBJECTS batch thread used to submit its own inference job to
the worker pool. When requests arrive spread out (the ZMQ control loop no
longer blocks, or low-priority clients), almost every request becomes its
own small batch: up to ``max_workers`` (16) model forward passes then run at
the same time on a machine with fewer cores, each one many times slower
(about 96 s instead of 7 s for 64 ResNet-50 images on an 8-core M1), the
batch threads waiting for a worker hit the 60 s start timeout, and once the
pool queue is full new batches are rejected ("Server overloaded").

Before the fix of the control loop, its blocking made requests pile up in
the ZMQ socket, which produced a few large batches by accident. This module
does the same on purpose.

How
---
Batch threads no longer submit: once their S3 objects are collected and
grouped by model (``prepare_model_groups``), they ``deposit`` each model
group here, in the queue of its model, and end. One dispatcher thread
submits the jobs. When a model may start a job, the dispatcher merges *all*
the groups waiting for that model into one group and submits it as a single
``process_model_group`` job. While jobs run, new groups accumulate, hence
the busier the server, the larger the batches.

Groups are only merged within one queue (one model): a merged group is
processed by one ``process_model_group`` call, which uses a single model for
all its items.

Two kinds of models, two limits
-------------------------------
* local models (inference in this process: ResNet, CLIP, ...) share the
  cores of the server: at most ``max_local`` jobs run at once, all local
  models together (``UMRS_MAX_CONCURRENT_INFERENCE_LOCAL``, default 1).
* RiVault models (``type == "rivault"``: inference on a Slurm node, one
  endpoint per model): at most ``max_rivault`` jobs run at once *per model*
  (``UMRS_MAX_CONCURRENT_INFERENCE_RIVAULT``, default 16, the pool size,
  i.e. the behaviour before this module). Different RiVault models do not
  limit each other, nor local models.

A job of one kind never waits for a slot of the other kind. When several
models may start a job, the one whose oldest group has waited longest goes
first.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from umrs.core.TaskCmdStatus import TaskStatus
from umrs.shared.env_knobs import env_int

logger = logging.getLogger(__name__)

LOCAL = "local"
RIVAULT = "rivault"

# Local jobs running at the same time. On CPU one job is compute-bound and
# already uses every core: its S3 loads overlap its own forward passes
# (_pipelined_embed). Measured on an 8-core M1, one job of 4064 images:
# wall 460 s, compute 460 s, 8.8 img/s, the ResNet-50 ceiling of the
# machine; a second job would only share the cores. On GPU the forward pass
# is fast and a job becomes bound by S3 loads: raise it there (2-3).
DEFAULT_MAX_LOCAL = 1
MAX_LOCAL_ENV = "UMRS_MAX_CONCURRENT_INFERENCE_LOCAL"

# Jobs running at the same time for one RiVault model. They all send their
# requests to the same Slurm job (the launcher caches one job per model):
# this bounds the parallel request streams to one endpoint, not the number
# of Slurm jobs. 16 = the worker pool size, the limit before this module.
DEFAULT_MAX_RIVAULT = 16
MAX_RIVAULT_ENV = "UMRS_MAX_CONCURRENT_INFERENCE_RIVAULT"

# submit(name, items, callbacks, users, context) -> Future of the job
SubmitFn = Callable[[str, list, dict, list, Any], Future]


def max_local_from_env() -> int:
    """``UMRS_MAX_CONCURRENT_INFERENCE_LOCAL`` (>= 1), else 1."""
    return env_int(MAX_LOCAL_ENV, DEFAULT_MAX_LOCAL, lo=1)


def max_rivault_from_env() -> int:
    """``UMRS_MAX_CONCURRENT_INFERENCE_RIVAULT`` (>= 1), else 16."""
    return env_int(MAX_RIVAULT_ENV, DEFAULT_MAX_RIVAULT, lo=1)


def group_kind(items: list) -> str:
    """``rivault`` or ``local``, with the test ``process_model_group`` uses
    to decide whether to launch a Slurm job (processing.py). Every item of
    a model group carries the same model."""
    model = items[0].get("model") if items else None
    return RIVAULT if getattr(model, "type", None) == "rivault" else LOCAL


@dataclass
class _PendingGroup:
    """One model group deposited by one batch thread."""

    items: list
    callbacks: dict
    users: list
    context: Any = None
    deposited_at: float = field(default_factory=time.monotonic)


@dataclass
class _Queue:
    """Groups waiting for one model, and its jobs running."""

    name: str
    kind: str
    groups: list[_PendingGroup] = field(default_factory=list)
    running: int = 0


def _combine_callbacks(first: Callable, second: Callable) -> Callable:
    """One callback firing both: a client present in two merged groups
    (two umrs_client.py run in parallel with the same client_id)."""

    def both(status, _cbs=(first, second)):
        for cb in _cbs:
            cb(status)

    return both


def merge_groups(groups: list[_PendingGroup]) -> tuple[list, dict, list]:
    """Groups of one model → one ``(items, callbacks, users)`` group.

    ``items`` and ``users`` are concatenated in deposit order. The same
    bucket may appear in two groups; its lock is reentrant, hence the
    worker can take it twice.
    """
    items: list = []
    callbacks: dict = {}
    users: list = []
    for group in groups:
        items.extend(group.items)
        users.extend(group.users)
        for cid, cb in group.callbacks.items():
            callbacks[cid] = _combine_callbacks(callbacks[cid], cb) if cid in callbacks else cb
    return items, callbacks, users


class ModelBatchDispatcher:
    """Per-model queues, merge on dispatch, per-kind concurrency limits."""

    def __init__(
        self,
        submit: SubmitFn,
        max_local: int | None = None,
        max_rivault: int | None = None,
    ):
        self._submit = submit
        self.max_local = max(1, max_local or max_local_from_env())
        self.max_rivault = max(1, max_rivault or max_rivault_from_env())
        self._cond = threading.Condition()
        self._queues: dict[Hashable, _Queue] = {}
        self._running_local = 0
        self._closed = False
        self._thread: threading.Thread | None = None

    # -- producer side (batch threads) --------------------------------------
    def deposit(
        self,
        queue_key: Hashable,
        items: list,
        callbacks: dict,
        users: list,
        context: Any = None,
        name: str | None = None,
    ) -> None:
        """Queue one model group; returns at once (never waits for a worker).

        ``queue_key`` identifies the model: groups with the same key are
        merged. ``context`` is handed to ``submit`` unchanged (the one of
        the oldest merged group). ``name`` is for logs (default: the key).
        """
        if not items:
            return
        with self._cond:
            if self._closed:
                raise RuntimeError("ModelBatchDispatcher is closed")
            queue = self._queues.get(queue_key)
            if queue is None:
                queue = self._queues[queue_key] = _Queue(
                    name=name or str(queue_key), kind=group_kind(items)
                )
            queue.groups.append(_PendingGroup(items, dict(callbacks), list(users), context))
            self._start_locked()
            self._cond.notify_all()

    def close(self) -> None:
        """Stop dispatching and fail queued groups; running groups finish."""
        with self._cond:
            self._closed = True
            queued = [
                group
                for queue in self._queues.values()
                for group in queue.groups
            ]
            for queue in self._queues.values():
                queue.groups.clear()
            self._cond.notify_all()
        for group in queued:
            for cb in group.callbacks.values():
                try:
                    cb(TaskStatus.ERROR)
                except Exception:
                    logger.exception("[DISPATCH] Error callback failed")

    def has_waiting(self) -> bool:
        """True while a group waits for a slot."""
        with self._cond:
            return any(q.groups for q in self._queues.values())

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Wait until no group waits and no job runs (or the dispatcher is
        closed). Returns False on timeout."""
        with self._cond:
            return self._cond.wait_for(
                lambda: self._closed
                or not any(q.groups or q.running for q in self._queues.values()),
                timeout,
            )

    def snapshot(self) -> dict:
        """State for logs and tests: jobs running, groups waiting per model."""
        with self._cond:
            return {
                "running_local": self._running_local,
                "max_local": self.max_local,
                "max_rivault": self.max_rivault,
                "running": {q.name: q.running for q in self._queues.values() if q.running},
                "waiting": {q.name: len(q.groups) for q in self._queues.values() if q.groups},
            }

    # -- dispatcher thread ---------------------------------------------------
    def _start_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._run, name="model-batch-dispatcher", daemon=True
            )
            self._thread.start()

    def _may_start_locked(self, queue: _Queue) -> bool:
        if queue.kind == RIVAULT:
            return queue.running < self.max_rivault
        return self._running_local < self.max_local

    def _next_locked(self) -> tuple[_Queue, list[_PendingGroup]] | None:
        """Wait until a model with waiting groups may start a job; take all
        its groups (the model whose oldest group waited longest first).
        None once closed."""
        while True:
            if self._closed:
                return None
            ready = [q for q in self._queues.values() if q.groups and self._may_start_locked(q)]
            if ready:
                break
            self._cond.wait()
        queue = min(ready, key=lambda q: q.groups[0].deposited_at)
        groups, queue.groups = queue.groups, []
        queue.running += 1
        if queue.kind == LOCAL:
            self._running_local += 1
        return queue, groups

    def _release(self, queue: _Queue) -> None:
        with self._cond:
            queue.running -= 1
            if queue.kind == LOCAL:
                self._running_local -= 1
            if not queue.groups and not queue.running:
                # Forget an idle queue: its key holds object ids (buckets
                # config, backend) that change at every hot reload, so idle
                # queues would otherwise pile up. deposit() makes a new one.
                self._queues = {k: q for k, q in self._queues.items() if q is not queue}
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                taken = self._next_locked()
            if taken is None:
                return
            queue, groups = taken
            try:
                self._dispatch(queue, groups)
            except Exception:  # the dispatcher thread must never die
                logger.exception("[DISPATCH] unexpected error for model=%s", queue.name)

    def _dispatch(self, queue: _Queue, groups: list[_PendingGroup]) -> None:
        items, callbacks, users = merge_groups(groups)
        waited = time.monotonic() - groups[0].deposited_at
        with self._cond:
            running = queue.running if queue.kind == RIVAULT else self._running_local
        limit = self.max_rivault if queue.kind == RIVAULT else self.max_local
        logger.info(
            "[DISPATCH] model=%s (%s): %d group(s) merged, %d bucket item(s), "
            "%d client(s), oldest waited %.1f s; %s jobs running %d/%d",
            queue.name,
            queue.kind,
            len(groups),
            len(items),
            len(callbacks),
            waited,
            queue.kind,
            running,
            limit,
        )
        try:
            future = self._submit(queue.name, items, callbacks, users, groups[0].context)
        except Exception:
            logger.exception(
                "[DISPATCH] submission failed for model=%s; %d client(s) set to Error",
                queue.name,
                len(callbacks),
            )
            self._release(queue)
            for cb in callbacks.values():
                try:
                    cb(TaskStatus.ERROR)
                except Exception:
                    logger.exception("[DISPATCH] Error callback failed")
            return
        future.add_done_callback(lambda _f: self._release(queue))
