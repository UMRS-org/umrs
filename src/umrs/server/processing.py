"""S3 object processing pipeline: embedding computation and storage."""

import contextlib
import logging
import os
import threading
from collections import Counter, defaultdict

from umrs.core.TaskCmdStatus import TaskStatus
from umrs.core.UMRSThreads import ThreadStatus
from umrs.shared.pretty_print import pretty_print_thread_status

logger = logging.getLogger(__name__)

# Module-level lock for rivault model launches (not re-entrant)
rivault_lock = threading.Lock()

_SELECTED_FIELDS = [
    "s3_username", "data_base", "table_name", "model",
    "store_embeddings_flag", "modality_name", "task",
    "s3_connection", "output_path_to_bucket", "reentrant_lock",
    "keep_endpoint",
]


def _client_may_use(bucket: str, client_id: str) -> bool:
    """The rule the files API and the HPC lane share (``bucket_owned_by``):
    the client's own personal or provisioned bucket, or one whose ADR-080
    access list admits it. An S3 event naming any other bucket would run
    that bucket's model — user_script / user_workflow included — on keys
    the sender picked (review 2026-10-04)."""
    from umrs.server.step_staging import bucket_owned_by

    return bucket_owned_by(bucket, client_id)


def _split_s3_object(s3_object: str) -> tuple[str, str]:
    """``s3://bucket/key`` → (bucket, key)."""
    path_to_bucket, s3_key = s3_object.replace("s3://", "").split("/", 1)
    return path_to_bucket, s3_key


def _event_buckets(s3_objects) -> set[str] | None:
    """The distinct buckets the events name; None when one is malformed."""
    try:
        return {_split_s3_object(s3_object)[0] for s3_object in s3_objects}
    except ValueError:
        return None


def _refused_clients(client_entries) -> set[str]:
    """Clients refused whole — an event naming a bucket they may not use, or
    a malformed event — so none of their keys (own buckets included) are
    processed and the rest of the batch still runs. Each distinct bucket is
    checked once per client: the ownership lookup can hit the database, and
    a batch holds thousands of events for a handful of buckets."""
    refused: set[str] = set()
    for client_id, s3_objects in client_entries:
        buckets = _event_buckets(s3_objects)
        if buckets is None:
            logger.warning("PROCESS_OBJECTS: malformed event from %s; refused", client_id)
            refused.add(client_id)
            continue
        denied = sorted(b for b in buckets if not _client_may_use(b, client_id))
        if denied:
            logger.warning(
                "PROCESS_OBJECTS: %s may not use bucket(s) %s; refused", client_id, denied
            )
            refused.add(client_id)
    return refused


def _build_bucket_membership(client_entries):
    """Per-bucket key lists + client membership from raw client entries,
    and the clients refused for naming a bucket they may not use."""
    refused = _refused_clients(client_entries)
    keys_per_bucket: dict[str, list] = {}
    bucket_to_clients: dict[str, set] = defaultdict(set)
    for client_id, s3_objects in client_entries:
        if client_id in refused:
            continue
        for s3_object in s3_objects:
            logger.debug("\t\t-->%s", s3_object)
            path_to_bucket, s3_key = _split_s3_object(s3_object)
            bucket_keys = keys_per_bucket.setdefault(path_to_bucket, [])
            if s3_key not in bucket_keys:
                bucket_keys.append(s3_key)
            bucket_to_clients[path_to_bucket].add(client_id)
    return keys_per_bucket, bucket_to_clients, refused


def _resolve_model_groups(keys_per_bucket, bucket_to_clients, buckets_cfg,
                          device, force_recompute):
    """Bucket-config resolution → (model_groups, bucket_errors).

    Buckets with no config, or without an embeddings-warranting model, are
    skipped (num_objects refreshed) instead of entering a group.
    """
    model_groups: dict[str, list] = {}
    bucket_errors: set[str] = set()
    for path_to_bucket, s3_keys in keys_per_bucket.items():
        result = buckets_cfg.get(path_to_bucket, filter=_SELECTED_FIELDS)
        if result is None:
            logger.warning("No bucket config for '%s', skipping", path_to_bucket)
            bucket_errors.add(path_to_bucket)
            continue
        slot = _pack_model_group_slot(
            result, path_to_bucket, s3_keys, device, buckets_cfg, force_recompute,
            bucket_to_clients[path_to_bucket],
        )
        if slot is None:
            continue
        model_name = getattr(slot["model"], "model_name", str(slot["model"]))
        model_groups.setdefault(model_name, []).append(slot)
    return model_groups, bucket_errors


def objects_are_processed(store_embeddings_flag, model) -> bool:
    """Whether the pipeline does anything with a bucket's objects: it stores
    their embeddings, or the model writes files or is a user script/workflow."""
    return bool(
        store_embeddings_flag
        or (model is not None and getattr(model, "return_type", None) == "file")
        or (model is not None and getattr(model, "type", None) in ("user_script", "user_workflow"))
    )


def _pack_model_group_slot(result, path_to_bucket, s3_keys, device, buckets_cfg,
                           force_recompute, clients):
    """One bucket's resolved config → its model-group slot, or None to skip."""
    (user, data_base, table_name, model, store_embeddings_flag,
     modality_name, task, s3_connection, output_bucket, reentrant_lock,
     keep_endpoint) = result
    if not objects_are_processed(store_embeddings_flag, model):
        logger.info("No embeddings configured for bucket '%s', skipping", path_to_bucket)
        buckets_cfg.update_num_objects(path_to_bucket)
        return None
    return {
        "path_to_bucket": path_to_bucket,
        "s3_keys": s3_keys,
        "data_base": data_base,
        "table_name": table_name,
        "model": model,
        "device": device,
        "modality_name": modality_name,
        "task": task,
        "s3_connection": s3_connection,
        "output_bucket": output_bucket,
        "reentrant_lock": reentrant_lock,
        "skip_existing": not force_recompute,
        "_clients": clients,
        "_user": user,
        "keep_endpoint": bool(keep_endpoint),
    }


def _fire_bucket_error_callbacks(bucket_errors, bucket_to_clients, client_callbacks):
    """ERROR callbacks for every client attached to an unresolvable bucket."""
    errored_clients: set[str] = set()
    for bucket in bucket_errors:
        for cid in bucket_to_clients.get(bucket, set()):
            errored_clients.add(cid)
            cb = client_callbacks.get(cid)
            if cb:
                cb(TaskStatus.ERROR)
    return errored_clients


def _complete_clients_without_work(result_groups, client_callbacks, errored_clients):
    """Completed for a client none of whose buckets is processed: no job runs
    for it, so nothing else would end its task."""
    busy = set().union(*(callbacks for _items, callbacks, _users in result_groups))
    for cid in client_callbacks.keys() - busy - errored_clients:
        client_callbacks[cid](TaskStatus.RUNNING)
        client_callbacks[cid](TaskStatus.COMPLETED)


def _assemble_result_groups(model_groups, client_callbacks, errored_clients):
    """Per-model (items, group_callbacks, group_users) excluding errored clients."""
    result_groups = []
    for items in model_groups.values():
        group_client_ids: set[str] = set()
        group_users: list[str] = []
        for item in items:
            group_client_ids.update(item["_clients"])
            group_users.append(item["_user"])
        group_callbacks = {
            cid: client_callbacks[cid]
            for cid in group_client_ids
            if cid in client_callbacks and cid not in errored_clients
        }
        result_groups.append((items, group_callbacks, group_users))
    return result_groups


def prepare_model_groups(
    active_threads,
    client_entries,
    buckets_cfg,
    device,
    key,
    client_callbacks=None,
    force_recompute=False,
):
    """Resolve bucket configs and group items by model.

    Runs synchronously before pool submission.  Each returned group is an
    independent unit of work that can be submitted to a pool thread via
    ``process_model_group``.

    Returns a list of ``(items, group_callbacks, group_users)`` tuples, one
    per distinct model encountered across all client entries.  Clients whose
    bucket config cannot be resolved receive an ERROR callback here; they are
    excluded from all returned groups.

    ``items`` is a list of per-bucket dicts (one per bucket in the group).
    Each dict carries ``reentrant_lock`` and ``_clients`` — they are consumed
    and popped by ``process_model_group``.
    """
    if client_callbacks is None:
        client_callbacks = {}

    keys_per_bucket, bucket_to_clients, refused = _build_bucket_membership(
        client_entries
    )
    model_groups, bucket_errors = _resolve_model_groups(
        keys_per_bucket, bucket_to_clients, buckets_cfg, device, force_recompute
    )
    errored_clients = _fire_bucket_error_callbacks(
        bucket_errors, bucket_to_clients, client_callbacks
    )
    for client_id in refused - errored_clients:
        callback = client_callbacks.get(client_id)
        if callback:
            callback(TaskStatus.ERROR)
    errored_clients |= refused
    groups = _assemble_result_groups(model_groups, client_callbacks, errored_clients)
    _complete_clients_without_work(groups, client_callbacks, errored_clients)
    return groups


def _launch_group_rivault_model(model, items, group_callbacks):
    """RiVault launch for the group; None on failure (clients already ERRORed)."""
    from umrs.server.rivault_launcher import launch_rivault_model

    for cb in group_callbacks.values():
        cb(TaskStatus.INITIALIZING)
    try:
        with rivault_lock:
            model = launch_rivault_model(model.model.copy())
    except Exception as e:  # noqa: BLE001 — launcher failure shape varies; clients get ERROR either way
        import traceback
        logger.error("Error launching RiVault model for group: %s", e)
        traceback.print_exc()
        for cb in group_callbacks.values():
            cb(TaskStatus.ERROR)
        return None
    for item in items:
        item["model"] = model
    return model


def _pop_locks_and_clients(items):
    """Pop reentrant_lock/_clients/_user from each item; returns (locks, client_sets)."""
    reentrant_locks = [item.pop("reentrant_lock") for item in items]
    client_sets = [item.pop("_clients") for item in items]
    # _user/_skipped_indexed already used; pop to keep items clean for backend
    for item in items:
        item.pop("_user", None)
        item.pop("_skipped_indexed", None)
    return reentrant_locks, client_sets


def stamp_skipped_indexed(groups, skipped_per_bucket) -> None:
    """Record on each group item how many of its bucket's objects the
    indexed pre-filter skipped (plan U1 A5), for the thread's STATUS."""
    if not skipped_per_bucket:
        return
    for items, _callbacks, _users in groups:
        for item in items:
            item["_skipped_indexed"] = skipped_per_bucket.get(item["path_to_bucket"], 0)


def _sum_per_bucket(pairs) -> dict[str, int]:
    """``(bucket, n)`` pairs → totals per bucket. A group merged by the
    ModelBatchDispatcher may hold several items for one bucket (one per
    PROCESS_OBJECTS request): their counts add up, the last one must not
    replace the others."""
    totals: dict[str, int] = {}
    for bucket, count in pairs:
        totals[bucket] = totals.get(bucket, 0) + count
    return totals


def _submitted_counts(items) -> dict[str, int]:
    """STATUS ``nb_objects`` per bucket: what was submitted, skipped included."""
    return _sum_per_bucket(
        (item["path_to_bucket"], len(item["s3_keys"]) + item.get("_skipped_indexed", 0))
        for item in items
    )


def _tables_written(items) -> dict[str, str]:
    """The table each bucket's objects go to, for STATUS. Each item took it
    from the settings of its time, which may have changed while it waited. Of
    several items of one bucket the last one counts: it is the newest."""
    return {
        item["path_to_bucket"]: item["table_name"]
        for item in items
        if item.get("table_name")
    }


def _skipped_counts(items) -> dict[str, int]:
    return _sum_per_bucket(
        (item["path_to_bucket"], item["_skipped_indexed"])
        for item in items if item.get("_skipped_indexed")
    )


def _compute_group_batch(embedding_backend, items, reentrant_locks, status):
    """Acquire every bucket lock, run one batch compute, always release."""
    # Take the locks sorted by bucket name, not in item order: two jobs that
    # share buckets then always lock them in the same order and cannot
    # deadlock (each holding one bucket and waiting for the other's). The
    # sort key is the name only: locks themselves are not comparable.
    for _, lock in sorted(zip([i["path_to_bucket"] for i in items], reentrant_locks), key=lambda p: p[0]):
        lock.acquire()
    try:
        return embedding_backend.compute_and_store_batch(
            items, on_bucket_start=status.bucket_started, on_bucket_done=status.bucket_done,
        )
    finally:
        for lock in reentrant_locks:
            lock.release()


class _GroupStatus:
    """Turns the backend's per-bucket reports into per-client task statuses.

    The backend (embeddings.py) only knows buckets: it reports a bucket when
    its first objects enter a forward pass (``bucket_started``) and once all
    its objects are stored (``bucket_done``). A client can own several
    buckets of the job, hence:
      - the client goes Running when the first of its buckets starts;
      - it goes Completed (Error if one of its buckets failed) when the last
        of its buckets is done.
    Until then it stays Launched (Initializing during a RiVault launch).
    Each bucket's own STATUS line follows too (``set_work_status``): Pending,
    Running at its first forward pass, Done (Error) once stored. A merged job
    may hold a bucket several times (one item per request): its line ends with
    the last of them, in Error if one failed.
    Called from the pool thread only.
    """

    def __init__(self, items, client_sets, group_callbacks, buckets_cfg,
                 set_work_status=None):
        self.paths = [item["path_to_bucket"] for item in items]
        self._set_work_status = set_work_status  # (path_to_bucket, status)
        self._client_sets = client_sets  # bucket index -> its clients
        self._callbacks = group_callbacks  # client -> status callback
        self._buckets_cfg = buckets_cfg
        self._buckets_left: dict = {}  # client -> number of its buckets not done
        for clients in client_sets:
            for cid in clients:
                self._buckets_left[cid] = self._buckets_left.get(cid, 0) + 1
        self._buckets_done: set = set()
        self._path_items_left = Counter(self.paths)
        self._failed_paths: set = set()
        self._running: set = set()
        self._failed: set = set()
        self._finished: set = set()

    def bucket_started(self, bucket) -> None:
        self._work_status(bucket, ThreadStatus.RUNNING)
        for cid in self._client_sets[bucket]:
            self._set_running(cid)

    def bucket_done(self, bucket, ok) -> None:
        self._buckets_done.add(bucket)
        # KeyError: the bucket was purged meanwhile. The job goes on, it may
        # hold buckets of other users.
        with contextlib.suppress(KeyError):
            self._buckets_cfg.update_num_objects(self.paths[bucket])
        self._close_work(bucket, ok)
        for cid in self._client_sets[bucket]:
            if not ok:
                self._failed.add(cid)
            self._buckets_left[cid] -= 1
            if self._buckets_left[cid] == 0:  # its last bucket: the client is done
                self._finish(cid)

    def finish(self, results) -> None:
        """After the batch, close what no report closed: buckets without
        objects, and clients of the group that own no bucket here."""
        for bucket, ok in enumerate(results):
            if bucket not in self._buckets_done:
                self.bucket_done(bucket, ok)
        for cid in self._callbacks:
            if cid not in self._finished:
                self._finish(cid)

    def fail(self) -> None:
        """The job raised: every bucket and client it left open ends in Error.
        One step that fails here (the database is down) does not stop the
        others."""
        open_buckets = [b for b in range(len(self.paths)) if b not in self._buckets_done]
        self._buckets_done.update(open_buckets)
        for bucket in open_buckets:
            self._try(self._close_work, bucket, False)
            self._try(self._buckets_cfg.update_num_objects, self.paths[bucket])
        for cid in self._callbacks.keys() - self._finished:
            self._failed.add(cid)
            self._try(self._finish, cid)

    @staticmethod
    def _try(step, *args) -> None:
        try:
            step(*args)
        except Exception:
            logger.exception("[THREAD] could not close a part of a failed job")

    def _close_work(self, bucket, ok) -> None:
        """Done or Error on the bucket's STATUS line, with its last item."""
        path = self.paths[bucket]
        self._path_items_left[path] -= 1
        if not ok:
            self._failed_paths.add(path)
        if not self._path_items_left[path]:
            failed = path in self._failed_paths
            self._work_status(bucket, ThreadStatus.ERROR if failed else ThreadStatus.DONE)

    def _set_running(self, cid) -> None:
        if cid not in self._running:
            self._running.add(cid)
            self._send(cid, TaskStatus.RUNNING)

    def _finish(self, cid) -> None:
        self._set_running(cid)  # always Launched -> Running -> Completed/Error
        self._finished.add(cid)
        self._send(cid, TaskStatus.ERROR if cid in self._failed else TaskStatus.COMPLETED)

    def _send(self, cid, status) -> None:
        cb = self._callbacks.get(cid)
        if cb:
            cb(status)

    def _work_status(self, bucket, status) -> None:
        if self._set_work_status:
            self._set_work_status(self.paths[bucket], status)


def _release_phase_for_group(active_threads, items) -> None:
    """Auto-release backend jobs on idle, unless keep_endpoint was requested.

    keep_endpoint=true leaves the mini-rivault endpoint warm; the idle
    janitor reaps it once genuinely idle (ai4s-platform port, pre-batch era).
    """
    keep_endpoint_requested = any(item.get("keep_endpoint") for item in items)
    if keep_endpoint_requested:
        logger.info(
            "[lifecycle] keep_endpoint requested — leaving backend endpoint(s) warm"
        )
        return
    if os.environ.get("UMRS_SERVICE_LIFECYCLE", "auto_release") != "auto_release":
        return
    with active_threads.lock:
        current_ident = threading.current_thread().ident
        still_running = sum(
            1 for future in active_threads.thread_list
            if not future.done() and future.ident != current_ident
        )
    if still_running == 0:
        from umrs.server.rivault_launcher import release_all_backend_jobs
        release_all_backend_jobs()


def _report_group_pretty_status(active_threads, all_users) -> None:
    """Final pretty thread-status block for the finished group."""
    logger.info("Model group done. Users: %s", all_users)
    from umrs.server.config import ENABLE_PRETTY_PRINT
    with active_threads.lock:
        pretty_print_thread_status(
            active_threads.thread_dict,
            running_only=False,
            print_output=ENABLE_PRETTY_PRINT,
        )


def _annotate_skipped(active_threads, items, key) -> None:
    """``nb_skipped_indexed`` on this thread's STATUS works; a STATUS write
    failure only logs, so the group still runs and its callbacks still fire
    (review U1)."""
    try:
        active_threads.annotate_works("nb_skipped_indexed", _skipped_counts(items), key)
    except Exception:
        logger.warning("[THREAD] could not annotate skipped counts in STATUS", exc_info=True)


def process_model_group(
    active_threads,
    items,
    group_callbacks,
    buckets_cfg,
    embedding_backend,
    key,
    all_users,
    update_when_done=True,
):
    """Process one model group in a pool thread.

    Whatever happens, the group's works and tasks reach a final status: a
    failed RiVault launch or an exception of the backend (re-raised) leaves
    them in Error, never in Pending or Running.

    Handles Rivault model launch (when needed), acquires per-bucket
    reentrant locks, runs a single ``compute_and_store_batch`` call, fires
    per-client status callbacks as each client's objects are computed and
    stored, and optionally updates the thread-dict status when done.

    ``items`` is the list of per-bucket dicts produced by
    ``prepare_model_groups``; this function pops ``reentrant_lock``,
    ``_clients``, and ``_user`` from each item before forwarding to the
    embedding backend.
    """
    # Register this thread in thread_dict so update_status_to_done() can locate it.
    # Must happen before any items are popped (s3_keys and path_to_bucket are still present).
    # The Queued entries these items had while they waited in the dispatcher
    # go first: the Running entry registered next records STATUS without them.
    active_threads.drop_queued_works(items)
    # Each bucket gets its own status (Pending until its first forward pass):
    # this job serves many clients, its own status says nothing about one.
    active_threads.update_thread_dict(
        buckets_cfg,
        _submitted_counts(items),
        key,
        work_status=ThreadStatus.PENDING,
        tables=_tables_written(items),
    )
    _annotate_skipped(active_threads, items, key)

    model_name = getattr(items[0].get("model"), "model_name", str(items[0].get("model")))
    logger.info(
        "[THREAD] Starting model='%s' buckets=%s clients=%s",
        model_name,
        [item["path_to_bucket"] for item in items],
        sorted(group_callbacks.keys()),
    )

    try:
        ran = _run_group(
            active_threads, items, group_callbacks, buckets_cfg, embedding_backend, key
        )
    finally:
        # --- Thread-dict lifecycle --- (a work still open goes to Error)
        if update_when_done:
            active_threads.update_status_to_done()
            active_threads.record_status_for_users_by_key(all_users, key)
            active_threads.remove_from_running_list()
    if not ran:
        return

    _release_phase_for_group(active_threads, items)
    _report_group_pretty_status(active_threads, all_users)


def _run_group(
    active_threads, items, group_callbacks, buckets_cfg, embedding_backend, key
) -> bool:
    """Launch the model if needed and compute the group; False when the
    launch failed (its clients are then in Error)."""
    # No RUNNING here: each client goes to Running when its objects enter a
    # forward pass, and to Completed when they are stored (_GroupStatus).
    model = items[0]["model"]

    # --- Optional Rivault model launch ---
    if getattr(model, "type", None) == "rivault":
        model = _launch_group_rivault_model(model, items, group_callbacks)
        if model is None:
            return False

    # --- Extract and acquire per-bucket locks ---
    reentrant_locks, client_sets = _pop_locks_and_clients(items)
    status = _GroupStatus(
        items, client_sets, group_callbacks, buckets_cfg,
        set_work_status=lambda path, st: active_threads.set_work_status(path, st, key),
    )
    try:
        results = _compute_group_batch(embedding_backend, items, reentrant_locks, status)
        status.finish(results)
    except Exception:
        # Logged here: the pool only keeps the exception in the job's Future.
        logger.exception("[THREAD] job failed for buckets %s", status.paths)
        status.fail()
        raise
    return True


def process_s3_objects_batch(
    active_threads,
    client_entries,
    buckets_cfg,
    device,
    embedding_backend,
    key,
    client_callbacks=None,
    force_recompute=False,
    update_when_done=True,
):
    """Sequential wrapper used by maintenance paths.

    Prepares model groups synchronously then runs each group in-thread
    (no pool submission).  For parallel execution from the ZMQ event loop
    use ``launch_s3_threads_batch`` in ``UMRSThreads``, which submits one
    pool thread per model group.
    """
    groups = prepare_model_groups(
        active_threads, client_entries, buckets_cfg, device, key,
        client_callbacks, force_recompute,
    )
    for items, group_callbacks, group_users in groups:
        process_model_group(
            active_threads, items, group_callbacks, buckets_cfg,
            embedding_backend, key, group_users, update_when_done,
        )
