# Manages server background tasks submitted to a ThreadPoolExecutor

import itertools
import logging
import sys
import threading
import time
from concurrent.futures import Future
from datetime import datetime
from types import MappingProxyType

from umrs.core.ephemeral_store import EphemeralStore
from umrs.core.model_batch_dispatcher import RIVAULT, ModelBatchDispatcher, group_kind
from umrs.core.TaskCmdStatus import TaskStatus
from umrs.core.thread_pool import ThreadPoolManager
from umrs.shared.env_knobs import env_flag
from umrs.shared.pretty_print import pretty_print_thread_status

logger = logging.getLogger(__name__)

# PROCESS_OBJECTS model groups go through the ModelBatchDispatcher (merge per
# model, per-kind concurrency limits); 0/false/off submits each group to the
# pool directly, as before the dispatcher.
MODEL_DISPATCHER_ENV = "UMRS_MODEL_DISPATCHER"


def _dispatch_key(model) -> str:
    """Which groups may be merged: one key per model. A RiVault model also
    keys on its type and its vision task or prompt, like the launcher's
    Slurm job cache (rivault_launcher.launch_rivault_model), so one merged
    job never mixes two endpoints."""
    name = getattr(model, "model_name", str(model))
    if getattr(model, "type", None) != RIVAULT:
        return name
    cfg = getattr(model, "model", None)
    cfg = cfg if isinstance(cfg, dict) else {}
    vmc = cfg.get("vision_model_config") or {}
    variant = vmc.get("task") or vmc.get("prompt")
    key = f"{name}:{cfg.get('model_type', '')}"
    return f"{key}:{variant}" if variant else key


# Status-payload keys copied verbatim into a status entry. ``s3cfg_content``
# is deliberately absent (DEC-016): STATUS replies never carry credentials.
_STATUS_PASSTHROUGH_FIELDS = ("last_updated_at", "requires_update", "error")


# Held from the moment a status view is computed until it is stored. Without it
# a writer that computed an older view could store it last, and a finished
# bucket stayed "Running" until the user's next job. Never taken with
# ``UMRSThreads.lock`` held: the view takes that lock itself.
_STATUS_WRITE_LOCK = threading.RLock()


def _sanitize_status_data(data):
    if isinstance(data, dict):
        return {k: _sanitize_status_data(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_sanitize_status_data(item) for item in data]
    if hasattr(data, "model_name"):
        return data.model_name
    if isinstance(data, (str, int, float, bool)) or data is None:
        return data
    return str(data)


class ThreadStatus:
    RUNNING = "Running"
    DONE = "Done"
    # Per-work (per-bucket) statuses of a PROCESS_OBJECTS job: one job serves
    # many clients, hence its own status says nothing about one bucket.
    # Queued (waiting in the ModelBatchDispatcher), Pending (job started),
    # Running (first forward pass), then Done or Error.
    QUEUED = "Queued"
    PENDING = "Pending"
    ERROR = "Error"


def _user_status(works) -> tuple:
    """(status, updated_at) of one client from its works in a job entry,
    when they carry their own status (per-bucket job); (None, None) when they
    do not (the entry's status is then the client's)."""
    statuses = [w["status"] for w in works if "status" in w]
    if not statuses:
        return None, None
    for status in (ThreadStatus.RUNNING, ThreadStatus.PENDING, ThreadStatus.QUEUED,
                   ThreadStatus.ERROR, ThreadStatus.DONE):
        if status in statuses:
            break
    else:
        status = statuses[0]  # e.g. Idle (startup snapshot of empty buckets)
    updated_at = max((w.get("updated_at") or "" for w in works), default="") or None
    return status, updated_at


# Item key holding the thread_dict key of a group's Queued entry.
_QUEUED_KEY = "_queued_key"


def _annotate_works(works, field_name, per_bucket) -> list[str]:
    """Set ``work[field_name]`` on works for the given buckets; their users."""
    users = set()
    for work in works:
        bucket = work.get("bucket")
        if bucket in per_bucket:
            work[field_name] = per_bucket[bucket]
            users.add(work.get("user"))
    return sorted(user for user in users if user)


def _nb_objects(s3_keys):
    """A work's object count: the count itself, len of the keys, or N/A."""
    if isinstance(s3_keys, int):
        return s3_keys
    return len(s3_keys) if s3_keys is not None else "N/A"


#: No table given: each work records the one of its bucket's live settings.
_LIVE_TABLES = MappingProxyType({})


def _work_entry(bucket_fields, path_to_bucket, s3_keys, key, table=None) -> dict:
    """One STATUS work for a bucket, its user the bucket owner. *table* is the
    one the job writes to, when it is known: the bucket's settings may have
    changed since the job took its own."""
    owner, table_name, modality_name, db_name = bucket_fields
    return {
        "user": owner,
        "data_base": db_name,
        "table_name": table or table_name,
        "modality_name": modality_name,
        "bucket": path_to_bucket,
        "work_type": key,
        "nb_objects": _nb_objects(s3_keys),
    }


class UMRSThreads:
    """
    Manages background tasks submitted by the server command handlers.

    All tasks are submitted to a bounded ThreadPoolExecutor via _submit_to_pool();
    thread_list holds the resulting Future objects (no raw threading.Thread).

    Responsibilities:
    1. Task submission: _submit_to_pool() submits a callable to the pool, attaches
       a thread_ident to the Future for identity tracking, and appends it to thread_list.

    2. Lifecycle tracking: thread_dict (EphemeralStore) stores per-task metadata
       (command, status, user, timestamps). Entries survive the task lifetime for
       client STATUS queries.

    3. Status store: status_store (EphemeralStore) is written here and read by
       the ZeroMQ layer to answer STATUS commands without hitting the pool.

    4. Cleanup: clean_finished_threads() is called each iteration of the server
       event loop; it removes done Futures from thread_list and logs any exceptions.

    5. Per-user views: filter_thread_status_for_user() scopes status data to a
       single client_id for multi-tenant isolation.

    Key attributes:
    - thread_list  : list[Future] — active (not yet done) submitted tasks.
    - thread_dict  : EphemeralStore — per-task metadata keyed by thread_ident.
    - status_store : EphemeralStore — per-user summaries shared with ZeroMQ.
    - lock         : threading.Lock — guards thread_list and thread_dict updates.
    - pool         : ThreadPoolManager — bounded executor (max_workers configurable).
    """

    def __init__(self, status_store, thread_dict, pool=None):

        if not isinstance(status_store, EphemeralStore) or not isinstance(
            thread_dict, EphemeralStore
        ):
            sys.exit(
                "Passed variables of UMRSThreads constructor must be EphemeralStore objects"
            )

        self.thread_id = 0

        # for now restart from sctatch enev in case of crash
        # this could be changed later by updatring self.thread_id accordingly
        status_store.clear()
        thread_dict.clear()

        self.thread_list = []
        self.lock = threading.Lock()
        self.thread_dict = thread_dict
        self.status_store = (
            status_store  # shared with ZeroMQ. Here we write. ZerMQ reads it
        )

        # Thread pool for bounded concurrency (falls back to unbounded threads if None)
        if pool is None:
            self.pool = ThreadPoolManager()
        else:
            self.pool = pool

        # PROCESS_OBJECTS model groups wait here and are merged per model
        # before their pool job is submitted (model_batch_dispatcher).
        self.model_dispatcher = ModelBatchDispatcher(self._submit_model_group)
        self._queued_seq = itertools.count(1)

    def _now_iso(self):
        return datetime.utcnow().isoformat() + "Z"

    def _wait_for_key_in_dict(self, cache, key, check_interval=0.05, timeout=60):
        start = time.time()
        while True:
            with self.lock:
                if key in cache:
                    break
            if time.time() - start > timeout:
                raise RuntimeError(f"Timeout ({timeout}s) waiting for thread key {key}")
            time.sleep(check_interval)  # wait for 50ms before checking again
        # key is now valid in dictionary

    def _submit_to_pool(self, target, args, key, update_status_callback=None):
        """Submit *target* to the thread pool and do standard bookkeeping.

        Returns the ``thread_ident`` of the worker thread (available after
        the task starts executing inside the pool).

        Raises ``ServerOverloadedError`` if the pool is saturated.
        """
        if update_status_callback is not None:
            update_status_callback(TaskStatus.LAUNCHED)

        # We need the worker thread's ident for the existing bookkeeping.
        # Wrap *target* so the first thing the worker does is publish its
        # ident into a threading.Event we can wait on.
        ident_holder: dict = {}
        ident_ready = threading.Event()

        def _wrapper(*a, **kw):
            ident_holder["ident"] = threading.current_thread().ident
            ident_ready.set()
            return target(*a, **kw)

        future = self.pool.submit(_wrapper, *args)

        # Wait for the worker to start so we know its ident.
        if not ident_ready.wait(timeout=60):
            raise RuntimeError(f"Pool worker did not start within 60 s for '{key}'")

        thread_ident = ident_holder["ident"]
        future.ident = (
            thread_ident  # mirror Thread.ident on the Future so thread_list items
        )
        # and ident-based lookups share the same key

        # Keep a reference so waitall / clean_finished_threads still works.
        with self.lock:
            self.thread_list.append(future)

        return thread_ident, future

    def _submit_to_pool_nowait(self, target, args) -> Future:
        """Submit *target* to the pool without waiting for a worker.

        Same bookkeeping as ``_submit_to_pool`` (Future in ``thread_list``,
        ``future.ident`` = the worker thread's ident, set when it starts),
        but returns at once: the dispatcher thread must never block.
        """
        holder: dict = {}
        assigned = threading.Event()

        def _wrapper(*a, **kw):
            assigned.wait()
            holder["future"].ident = threading.current_thread().ident
            return target(*a, **kw)

        future = self.pool.submit(_wrapper, *args)
        future.ident = None  # not started yet
        holder["future"] = future
        assigned.set()
        with self.lock:
            self.thread_list.append(future)
        return future

    def _submit_model_group(self, name, items, callbacks, users, context):
        """Dispatcher ``submit``: one ``process_model_group`` pool job."""
        from umrs.server.processing import process_model_group

        buckets_cfg, embedding_backend, key = context
        logger.info(
            "[PROCESS] Submitting pool thread — model='%s' buckets=%d clients=%s",
            name,
            len(items),
            sorted(callbacks.keys()),
        )
        try:
            return self._submit_to_pool_nowait(
                process_model_group,
                (self, items, callbacks, buckets_cfg, embedding_backend, key, users),
            )
        except Exception:
            # No job will run: STATUS shows it, as the dispatcher sets the
            # clients of these groups to Error.
            self.record_status_for_users_by_key(self.fail_queued_works(items), key)
            raise

    def register_queued_work(self, buckets_cfg, items, key) -> None:
        """STATUS entry (Queued) for a model group handed to the dispatcher.

        A group may wait there for as long as the jobs before it run, and
        its Running entry only appears when its own job starts. Without this
        entry STATUS showed no work for its buckets meanwhile, which
        ``download_results`` reads as "nothing in progress". The entry's key
        travels on the group's first item; ``drop_queued_works`` removes it.
        """
        from umrs.server.processing import _submitted_counts, _tables_written

        queued_key = f"queued-{next(self._queued_seq)}"
        self.update_thread_dict(
            buckets_cfg,
            _submitted_counts(items),
            key,
            thread_ident=queued_key,
            work_status=ThreadStatus.QUEUED,
            tables=_tables_written(items),
        )
        items[0][_QUEUED_KEY] = queued_key

    def drop_queued_works(self, items) -> list[str]:
        """Remove the Queued entries of *items* (their job starts, or will
        never run); returns the users of the removed works. STATUS is not
        re-recorded here: the caller does it, with what replaces the entries."""
        users = set()
        with self.lock:
            for queued_key in [item.pop(_QUEUED_KEY, None) for item in items]:
                entry = self.thread_dict.pop(queued_key, None) if queued_key else None
                users.update(w.get("user") for w in (entry or {}).get("work", []))
        return sorted(user for user in users if user)

    def fail_queued_works(self, items) -> list[str]:
        """Close the Queued entries of *items* in Error: their job never ran.
        Only removing them left STATUS with the bucket's work before this one,
        a Done. Returns their users; the caller re-records STATUS."""
        users = set()
        now = self._now_iso()
        with self.lock:
            for queued_key in [item.pop(_QUEUED_KEY, None) for item in items]:
                entry = self.thread_dict.get(queued_key) if queued_key else None
                if entry is None:
                    continue
                entry.update(status=ThreadStatus.DONE, updated_at=now)
                for work in entry["work"]:
                    work.update(status=ThreadStatus.ERROR, updated_at=now)
                    users.add(work.get("user"))
                self.thread_dict[queued_key] = entry
        return sorted(user for user in users if user)

    def _deposit_model_groups(self, groups, buckets_cfg, embedding_backend, key) -> None:
        """Hand each model group to the dispatcher, visible in STATUS as Queued."""
        for items, group_callbacks, group_users in groups:
            name = _dispatch_key(items[0].get("model"))
            logger.info(
                "[PROCESS] Depositing model group — model='%s' (%s) buckets=%d clients=%s",
                name,
                group_kind(items),
                len(items),
                sorted(group_callbacks.keys()),
            )
            self.register_queued_work(buckets_cfg, items, key)
            self.model_dispatcher.deposit(
                (key, name, id(buckets_cfg), id(embedding_backend)),
                items,
                group_callbacks,
                group_users,
                context=(buckets_cfg, embedding_backend, key),
                name=name,
            )

    def launch_s3_threads(
        self,
        s3_objects,
        buckets_cfg,
        device,
        embedding_backend,
        key,
        update_status_callback=None,
        client_id=None,
    ):
        return self.launch_s3_threads_batch(
            [(client_id, s3_objects)],
            buckets_cfg,
            device,
            embedding_backend,
            key,
            client_callbacks={client_id: update_status_callback}
            if update_status_callback
            else {},
        )

    def launch_s3_threads_batch(
        self,
        client_entries,
        buckets_cfg,
        device,
        embedding_backend,
        key,
        client_callbacks=None,
        skipped_indexed=None,
    ):
        """Hand each model group of these client entries to the dispatcher.

        ``prepare_model_groups`` resolves bucket configs and groups items by
        model synchronously, in the calling (batch) thread. Each group is
        then deposited in ``model_dispatcher``, which merges the groups
        waiting for the same model and submits one ``process_model_group``
        pool job per merged group, within its concurrency limits (local
        models: shared limit; RiVault models: per-model limit). Returns at
        once. With ``UMRS_MODEL_DISPATCHER=0`` each group is submitted
        directly, one pool thread per group, as before.

        ``skipped_indexed`` (``{bucket: n}``) is what the indexed pre-filter
        removed; each thread adds it back to its STATUS ``nb_objects``.
        """
        from umrs.server.processing import (
            prepare_model_groups,
            process_model_group,
            stamp_skipped_indexed,
        )

        if client_callbacks:
            for cb in client_callbacks.values():
                cb(TaskStatus.LAUNCHED)

        groups = prepare_model_groups(
            self,
            client_entries,
            buckets_cfg,
            device,
            key,
            client_callbacks,
        )
        stamp_skipped_indexed(groups, skipped_indexed)

        logger.info(
            "[PROCESS] %d model group(s) to process for key='%s'",
            len(groups),
            key,
        )

        if env_flag(MODEL_DISPATCHER_ENV, True):
            self._deposit_model_groups(groups, buckets_cfg, embedding_backend, key)
            return

        for items, group_callbacks, group_users in groups:
            model_name = getattr(
                items[0].get("model"), "model_name", str(items[0].get("model"))
            )
            logger.info(
                "[PROCESS] Submitting pool thread — model='%s' buckets=%d clients=%s",
                model_name,
                len(items),
                sorted(group_callbacks.keys()),
            )
            thread_ident, _ = self._submit_to_pool(
                process_model_group,
                (
                    self,
                    items,
                    group_callbacks,
                    buckets_cfg,
                    embedding_backend,
                    key,
                    group_users,
                ),
                key,
                update_status_callback=None,
            )
            try:
                self._wait_for_key_in_dict(self.thread_dict, thread_ident)
            except RuntimeError as exc:
                logger.info(
                    "WARNING: Thread %s did not register in time for '%s': %s",
                    thread_ident,
                    key,
                    exc,
                )

    def launch_export_embeddings(
        self,
        user,
        export_args,
        buckets_cfg,
        control_mq,
        zmq_sender_id,
        key,
        update_status_callback=None,
    ):
        from umrs.server.sql import export_embeddings

        thread_ident, future = self._submit_to_pool(
            export_embeddings,
            (
                self,
                user,
                export_args,
                buckets_cfg,
                control_mq,
                zmq_sender_id,
                key,
                update_status_callback,
            ),
            key,
            update_status_callback=update_status_callback,
        )

        # `export_args`` is ``"path_to_bucket;format"
        path_to_bucket = export_args.split(";", 1)[0]
        keys_per_bucket = {}
        keys_per_bucket[path_to_bucket] = None

        self.update_thread_dict(
            buckets_cfg, keys_per_bucket, key, thread_ident=thread_ident
        )
        return thread_ident

    def launch_knn(
        self,
        user,
        request,
        entry,
        buckets_cfg,
        control_mq,
        zmq_sender_id,
        key,
        update_status_callback=None,
    ):
        """Run one KNN search (``knn_worker.KnnRequest``) on the pool; *entry*
        is the bucket's server entry, already checked against *user*.

        The worker registers its own STATUS entry before searching: doing it
        here, after submission, raced a fast search and left a phantom
        Running entry (review U1).
        """
        from umrs.server.knn_worker import knn_search_worker

        thread_ident, _future = self._submit_to_pool(
            knn_search_worker,
            (
                self,
                user,
                request,
                entry,
                control_mq,
                zmq_sender_id,
                key,
                update_status_callback,
                buckets_cfg,
            ),
            key,
            update_status_callback=update_status_callback,
        )
        return thread_ident

    def launch_wait_table_modification_on_db(
        self,
        path_to_bucket,
        buckets_cfg,
        user,
        data_base,
        table_name,
        timeout,
        control_mq,
        zmq_sender_id,
        key,
        update_status_callback=None,
    ):
        from umrs.server.sql import wait_table_modification_on_db

        thread_ident, future = self._submit_to_pool(
            wait_table_modification_on_db,
            (
                self,
                user,
                key,
                data_base,
                table_name,
                timeout,
                control_mq,
                zmq_sender_id,
                update_status_callback,
            ),
            key,
            update_status_callback=update_status_callback,
        )

        keys_per_bucket = {}
        keys_per_bucket[path_to_bucket] = None

        self.update_thread_dict(
            buckets_cfg, keys_per_bucket, key, thread_ident=thread_ident
        )

        return thread_ident

    def _launch_maintenance(
        self, target, args, client_id, buckets_cfg, key, update_status_callback
    ):
        """Run a maintenance command on the pool; its worker's ident.

        The worker registers its own STATUS entry before it starts. Registered
        from here, after the submission, the entry of a quick command came
        last: it replaced the stored outcome and stayed Running."""
        keys_per_bucket = {
            path_to_bucket: entry.num_objects
            for path_to_bucket, entry in buckets_cfg.items()
            if client_id is None or entry.s3_username == client_id
        }

        def _registered(*a):
            self.update_thread_dict(buckets_cfg, keys_per_bucket, key)
            return target(*a)

        thread_ident, _future = self._submit_to_pool(
            _registered, args, key, update_status_callback=update_status_callback
        )
        return thread_ident

    def launch_check_objects(
        self,
        client_id,
        buckets_cfg,
        key,
        verbose,
        log_output,
        update_status_callback=None,
    ):
        from umrs.server.maintenance import check_objects

        return self._launch_maintenance(
            check_objects,
            (
                self,
                client_id,
                buckets_cfg,
                key,
                verbose,
                log_output,
                update_status_callback,
            ),
            client_id,
            buckets_cfg,
            key,
            update_status_callback,
        )

    def launch_update_objects(
        self,
        client_id,
        buckets_cfg,
        device,
        embedding_backend,
        key,
        verbose,
        log_output,
        update_status_callback=None,
    ):
        from umrs.server.maintenance import update_objects

        return self._launch_maintenance(
            update_objects,
            (
                self,
                client_id,
                buckets_cfg,
                device,
                embedding_backend,
                key,
                verbose,
                log_output,
                update_status_callback,
            ),
            client_id,
            buckets_cfg,
            key,
            update_status_callback,
        )

    def launch_recompute_all_objects(
        self,
        client_id,
        buckets_cfg,
        device,
        embedding_backend,
        key,
        log_output,
        update_status_callback=None,
    ):
        from umrs.server.maintenance import recompute_all_objects

        return self._launch_maintenance(
            recompute_all_objects,
            (
                self,
                client_id,
                buckets_cfg,
                device,
                embedding_backend,
                key,
                log_output,
                update_status_callback,
            ),
            client_id,
            buckets_cfg,
            key,
            update_status_callback,
        )

    def update_thread_dict(
        self,
        buckets_cfg,
        keys_per_bucket,
        key,
        thread_ident="self",
        *,
        user=None,
        work_status=None,
        tables=_LIVE_TABLES,
    ):
        """Register the thread's works (one per bucket) as Running.

        A work's user is the bucket owner, unless *user* names who runs it
        (KNN by an ADR-080 shared-bucket member: their STATUS, not the owner's).
        With *work_status*, each work also gets its own status (then moved by
        ``set_work_status``): a client's STATUS reads its works, not the entry.
        *tables* gives the table each bucket's objects go to, else the one of
        its live settings is recorded.
        """
        array_of_works = []
        for path_to_bucket in keys_per_bucket:
            selected_fields = ["s3_username", "table_name", "modality_name", "db_name"]
            result = buckets_cfg.get(path_to_bucket, fields=selected_fields)
            if result is None:
                logger.info(
                    f"WARNING: No bucket config for '{path_to_bucket}', skipping"
                )
                continue
            work = _work_entry(
                result,
                path_to_bucket,
                keys_per_bucket[path_to_bucket],
                key,
                table=tables.get(path_to_bucket),
            )
            if user:
                work["user"] = user
            if work_status:
                work["status"] = work_status
                work["updated_at"] = self._now_iso()
            array_of_works.append(work)
        with self.lock:
            thread_id = self.thread_id
            self.thread_id += 1
        if (
            thread_ident == "self"
        ):  # we are inside a thread thread, we need to get its ident
            current_thread = threading.current_thread()
            thread_ident = current_thread.ident
        with self.lock:
            self.thread_dict[thread_ident] = {
                "thread_id": thread_id,
                "work": array_of_works,
                "status": ThreadStatus.RUNNING,
                "updated_at": self._now_iso(),
            }

        # print(f"{thread_ident=}\n\t{thread_id=}\n\t{ThreadStatus.RUNNING}" )
        users = sorted({work["user"] for work in array_of_works if work.get("user")})
        if users:
            self.record_status_for_users_by_key(users, key)

    def set_work_status(self, path_to_bucket, status, key) -> None:
        """Set the status of the calling thread's work for one bucket, and
        re-record the STATUS of that bucket's users (only them)."""
        ident = threading.current_thread().ident
        with self.lock:
            entry = self.thread_dict.get(ident)
            if entry is None:
                return
            users = set()
            now = self._now_iso()
            for work in entry.get("work", []):
                if work.get("bucket") == path_to_bucket:
                    work["status"] = status
                    work["updated_at"] = now
                    users.add(work.get("user"))
            self.thread_dict[ident] = entry  # the JSON store keeps values isolated
        self.record_status_for_users_by_key(sorted(u for u in users if u), key)

    def annotate_works(self, field_name, per_bucket, key) -> list[str]:
        """Add ``field_name`` to the calling thread's works, re-record status.

        Used for ``nb_skipped_indexed`` (plan U1 A5): STATUS then shows the
        submitted count in ``nb_objects`` and how many of those the indexed
        pre-filter skipped. Returns the users whose status was re-recorded.
        """
        ident = threading.current_thread().ident
        with self.lock:
            entry = self.thread_dict.get(ident)
            if entry is None or not per_bucket:
                return []
            users = _annotate_works(entry.get("work", []), field_name, per_bucket)
            self.thread_dict[ident] = entry  # the JSON store keeps values isolated
        self.record_status_for_users_by_key(users, key)
        return users

    def record_skipped_work(
        self, buckets_cfg, skipped_per_bucket, key, *, tables
    ) -> None:
        """A finished STATUS entry for buckets whose every object was skipped
        as already indexed (no pool thread runs for them). *tables* gives the
        table each bucket's objects were found in.

        The entry is closed whatever fails after it was registered (review
        U1): the collector thread exits, so nothing else would mark it Done.
        """
        if not skipped_per_bucket:
            return
        try:
            self.update_thread_dict(
                buckets_cfg, dict(skipped_per_bucket), key, tables=tables
            )
            self.annotate_works("nb_skipped_indexed", skipped_per_bucket, key)
        finally:
            self._finish_own_entry(key)

    def _finish_own_entry(self, key) -> None:
        """Mark the calling thread's entry Done and re-record its users' STATUS."""
        done_key = self.update_status_to_done()
        entry = self.thread_dict.get(done_key) if done_key else None
        users = sorted(
            {w["user"] for w in (entry or {}).get("work", []) if w.get("user")}
        )
        if users:
            self.record_status_for_users_by_key(users, key)

    def is_worker_thread(self):
        current_thread = threading.current_thread()
        thread_ident = current_thread.ident
        return thread_ident in self.thread_dict

    def remove_from_running_list(self):
        # No-op: pool-managed futures are cleaned up by clean_finished_threads.
        pass

    def update_status_to_done(self):
        current_thread = threading.current_thread()
        new_key = None
        with self.lock:
            thread_ident = current_thread.ident
            if thread_ident in self.thread_dict:
                entry = self.thread_dict.pop(thread_ident)  # remove  get the full dict
                entry["status"] = ThreadStatus.DONE  # modify it
                entry["updated_at"] = self._now_iso()
                # A work the job left unfinished did not complete.
                for work in entry.get("work", []):
                    if work.get("status") in (ThreadStatus.PENDING, ThreadStatus.RUNNING):
                        work["status"] = ThreadStatus.ERROR
                        work["updated_at"] = entry["updated_at"]
                new_key = f"{thread_ident}-{entry['thread_id']}"  # done thread keys are prepended with their ID
                self.thread_dict[new_key] = entry  # reassign back to cache
            else:
                logger.info(
                    f"Error: cannot find '{thread_ident}' entry for {self.thread_dict=}"
                )
        return new_key

    def clean_finished_threads(self):
        from umrs.server.config import ENABLE_PRETTY_PRINT

        with self.lock:
            running = []
            finished_idents = []
            for item in self.thread_list:
                if item.done():
                    exc = item.exception()
                    if exc is not None:
                        logger.error("Pool task raised: %s", exc, exc_info=exc)
                    finished_idents.append(id(item))
                else:
                    running.append(item)
            pretty_print_thread_status(
                self.thread_dict, running_only=True, print_output=ENABLE_PRETTY_PRINT
            )
            self.thread_list = running
            return finished_idents

    def waitall(self):
        # Model groups still in the dispatcher have no Future yet: wait for
        # the dispatcher to submit them and for their jobs to finish.
        self.model_dispatcher.wait_idle()
        finished_idents = []
        with self.lock:
            items = list(self.thread_list)
            self.thread_list.clear()
        for item in items:
            try:
                item.result()  # blocks until done
            except Exception as e:
                logger.error("Pool task raised during waitall: %s", e)
            finished_idents.append(id(item))
        return finished_idents

    def filter_thread_status_for_user(self, client_id, key):
        """Build a filtered view of global_thread_status containing only works for a given client_id."""
        filtered = {}
        with self.lock:
            for thread_ident in self.thread_dict:
                info = self.thread_dict[thread_ident]
                works = info.get("work", [])
                user_works = [
                    w
                    for w in works
                    if w.get("user") == client_id and w.get("work_type") == key
                ]
                if user_works:
                    # Shallow copy with filtered works. In a per-bucket job the
                    # client's status is that of its own works.
                    status, updated_at = _user_status(user_works)
                    filtered[thread_ident] = {
                        "thread_id": info.get("thread_id"),
                        "status": status or info.get("status"),
                        "updated_at": updated_at or info.get("updated_at"),
                        "work": user_works,
                    }
        return filtered

    def get_status_store(self):
        return self.status_store

    def record_status(self, client_id, key, payload):
        # record entry about the status of the thread for a given used in a status_stire (shared with ZeoMQ)
        if self.status_store is None:
            return

        owner = client_id or "system"
        entry = {
            "summary": payload.get("summary", ""),
            "generated_at": self._now_iso(),
        }
        # DEC-016 (2026-11-24): a payload's ``s3cfg_content`` is never stored,
        # so STATUS replies cannot carry storage credentials to a client.
        for field in _STATUS_PASSTHROUGH_FIELDS:
            if field in payload:
                entry[field] = payload[field]
        if "data" in payload:
            entry["data"] = _sanitize_status_data(payload["data"])

        # print(f"[{owner}]: {key} -> {entry}")

        # get owner dict or empty dict
        with _STATUS_WRITE_LOCK:
            owner_dict = self.status_store.get(owner, {})
            owner_dict[key] = entry
            self.status_store[owner] = owner_dict

    def _json_safe_thread_status(self, ts_dict):
        """Convert thread-keyed dict into a JSON-serializable list of thread info dicts, avoiding key collisions."""
        safe = []
        for _, info in ts_dict.items():
            safe.append(
                {
                    "thread_id": info.get("thread_id"),
                    "status": info.get("status"),
                    "updated_at": info.get("updated_at"),
                    "work": info.get("work", []),
                }
            )
        return safe

    def _derive_last_updated_at(self, data):
        timestamps = [
            entry.get("updated_at") for entry in data if entry.get("updated_at")
        ]
        return max(timestamps) if timestamps else None

    def record_status_for_users_by_key(self, users, key):
        """Record 'threads' status summaries for the provided user list into the global status store."""
        if self.status_store is None:
            return
        for user in users:
            with _STATUS_WRITE_LOCK:
                self._record_current_view(user, key)

    def _record_current_view(self, user, key):
        filtered = self.filter_thread_status_for_user(user, key)
        # Include both Running and Done threads, preserving status column
        summary = pretty_print_thread_status(
            filtered, running_only=False, print_output=False
        )
        json_safe = self._json_safe_thread_status(filtered)
        payload = {"summary": summary, "data": json_safe}
        last_updated_at = self._derive_last_updated_at(json_safe)
        if last_updated_at:
            payload["last_updated_at"] = last_updated_at
        self.record_status(user, key, payload)

    def close(self):
        # Stop the dispatcher thread first: nothing is submitted to a pool
        # that is shutting down.
        self.model_dispatcher.close()
        try:
            self.pool.shutdown(wait=True)
        except Exception as e:
            logger.info(f"Warning: pool shutdown error: {e}")
        try:
            self.thread_dict.close()
            self.status_store.close()
            self.thread_dict.clear()
            self.status_store.clear()
            logger.info("thread_dict and status store dictionnary deleted")
        except Exception as e:
            logger.info(
                f"Cannot close thread_dict/status_store dictionary properly: {e}"
            )
