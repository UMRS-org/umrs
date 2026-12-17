"""Skip objects that are already indexed before PROCESS_OBJECTS_BATCH runs.

Port of upstream 85a1cf06 / 8f9fe001 / b0c2d345 (plan U1 A5). An object is
skipped only when its bucket's own table already holds it
(``s3_object = "<bucket>/<key>"``) with the object's current S3 ETag as the
checksum and, where the table records one, the bucket's current model on
every row. Scope rules:

* only clients the ownership rule admits for every bucket they name are
  filtered (``processing._refused_clients``); a refused client passes
  through untouched so ``prepare_model_groups`` still refuses it, and
  another tenant's index never answers for it;
* only plain embedding buckets (store_embeddings on, the model gets
  pre-loaded objects): user scripts, workflows, file-producing and
  direct-compute models always run, since a re-upload may be a re-trigger;
* any S3 or DB error for a bucket means nothing is skipped there;
* only keys the table already holds are HEADed (a fresh upload costs none),
  and the HEAD phase gives up on the bucket (skipping nothing) after
  :data:`HEAD_MAX_FAILURES` failed HEADs or ``UMRS_PREFILTER_HEAD_BUDGET_S``
  seconds: it runs on the batch collector thread, before any work starts.

``UMRS_PREFILTER_INDEXED=0`` turns the filter off.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from psycopg2 import sql as pgsql

from umrs.shared.env_knobs import env_flag, env_int

logger = logging.getLogger(__name__)

_HEAD_WORKERS = 10
HEAD_MAX_FAILURES = 20  # failed HEADs before a bucket's phase gives up
DEFAULT_HEAD_BUDGET_S = 30
_OWN_IO_MODEL_TYPES = frozenset({"user_script", "user_workflow", "bentoml"})


def prefilter_enabled() -> bool:
    """``UMRS_PREFILTER_INDEXED`` (default on; ``0/false/no/off`` turn it off)."""
    return env_flag("UMRS_PREFILTER_INDEXED", default=True)


def head_budget_s() -> int:
    """``UMRS_PREFILTER_HEAD_BUDGET_S``: wall-clock bound of one bucket's HEADs."""
    return env_int("UMRS_PREFILTER_HEAD_BUDGET_S", DEFAULT_HEAD_BUDGET_S, lo=1, hi=3600)


class HeadPhaseAborted(Exception):
    """The HEAD phase hit its deadline or its failure limit."""


@dataclass
class PrefilterResult:
    """What is left to process, and what the filter took out (per bucket)."""

    entries: list
    submitted: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    done_clients: list[str] = field(default_factory=list)
    skipped_by_client: list[tuple[str, int]] = field(default_factory=list)
    #: The table each bucket was looked up in: its settings may change meanwhile.
    tables: dict[str, str] = field(default_factory=dict)

    def fully_skipped(self) -> dict[str, int]:
        """Buckets whose every submitted object was already indexed."""
        return {
            bucket: count for bucket, count in self.skipped.items()
            if count and count == self.submitted.get(bucket)
        }


def filter_already_indexed(buckets_cfg, client_entries) -> PrefilterResult:
    """``client_entries`` (``[(client_id, [s3_uri, ...])]``) minus indexed objects."""
    from umrs.server.processing import _refused_clients

    refused = _refused_clients(client_entries)
    candidates = _candidate_keys(client_entries, refused)
    skip: set[tuple[str, str]] = set()
    tables: dict[str, str] = {}
    for bucket, keys in candidates.items():
        entry = buckets_cfg.get(bucket)
        indexed = _indexed_keys(entry, bucket, sorted(keys))
        if indexed:
            tables[bucket] = entry.table_name
        skip.update((bucket, key) for key in indexed)
    result = _split_entries(client_entries, refused, skip)
    result.tables = tables
    result.submitted = {bucket: len(keys) for bucket, keys in candidates.items()}
    if skip:
        logger.info("[PROCESS] skipping %d already-indexed object(s): %s per client: %s",
                    len(skip), result.skipped, result.skipped_by_client)
    return result


def _candidate_keys(client_entries, refused) -> dict[str, set[str]]:
    """Unique keys per bucket from the admitted clients."""
    from umrs.server.processing import _split_s3_object

    candidates: dict[str, set[str]] = {}
    for client_id, objects in client_entries:
        if client_id in refused:
            continue
        for s3_uri in objects:
            bucket, key = _split_s3_object(s3_uri)
            candidates.setdefault(bucket, set()).add(key)
    return candidates


def _split_entries(client_entries, refused, skip) -> PrefilterResult:
    from umrs.server.processing import _split_s3_object

    result = PrefilterResult(entries=[])
    for client_id, objects in client_entries:
        if client_id in refused:
            result.entries.append((client_id, objects))
            continue
        kept = [obj for obj in objects if _split_s3_object(obj) not in skip]
        if len(kept) < len(objects):  # parse_server_log.py reads this per client
            result.skipped_by_client.append((client_id, len(objects) - len(kept)))
        if kept:
            result.entries.append((client_id, kept))
        else:
            result.done_clients.append(client_id)
    for bucket, _key in skip:
        result.skipped[bucket] = result.skipped.get(bucket, 0) + 1
    return result


def plain_embedding_bucket(entry) -> bool:
    """Plain embedding bucket whose objects are pre-loaded for the model."""
    if entry is None or not getattr(entry, "store_embeddings_flag", False):
        return False
    model = getattr(entry, "model", None)
    if model is None or getattr(model, "return_type", None) == "file":
        return False
    if getattr(model, "type", None) in _OWN_IO_MODEL_TYPES:
        return False
    from umrs.inference.embeddings import is_direct_compute

    return not is_direct_compute(model, entry.modality_name, entry.task)


def _indexed_keys(entry, bucket, keys) -> set[str]:
    """Keys whose stored rows match the current ETag (and model)."""
    if not keys or not plain_embedding_bucket(entry):
        return set()
    try:
        stored, etags = _stored_and_etags(entry, bucket, keys)
    except HeadPhaseAborted as exc:  # fail open, without a traceback per batch
        logger.warning("[PROCESS] indexed pre-filter gave up on bucket %s (%s); "
                       "indexing every object", bucket, exc)
        return set()
    except Exception:  # fail open: nothing skipped, all indexed
        logger.warning("[PROCESS] indexed pre-filter failed for bucket %s; "
                       "indexing every object", bucket, exc_info=True)
        return set()
    model_name = getattr(entry.model, "model_name", None)
    return {
        key for key in etags
        if _matches(etags.get(key), stored.get(f"{bucket}/{key}"), model_name)
    }


def _stored_and_etags(entry, bucket, keys):
    """``(stored rows, {key: ETag})``; only keys that have rows are HEADed,
    so a fresh upload costs no HEAD (review U1)."""
    stored = _stored_rows(entry.data_base, entry.table_name, bucket, keys)
    keys = [key for key in keys if f"{bucket}/{key}" in stored]
    return stored, (_head_etags(entry.s3_connection, bucket, keys) if keys else {})


def _matches(etag, rows, model_name) -> bool:
    """Every stored row carries this ETag (and, when recorded, this model)."""
    if not etag or not rows:
        return False
    return all(
        row[0] == etag and (len(row) == 1 or row[1] == model_name) for row in rows
    )


class _Breaker:
    """Counts failed HEADs; once tripped, the remaining HEADs are not sent."""

    def __init__(self, limit: int):
        self.limit = limit
        self.failures = 0
        self._lock = threading.Lock()

    @property
    def tripped(self) -> bool:
        return self.failures >= self.limit

    def fail(self) -> None:
        with self._lock:
            self.failures += 1


_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


def _is_missing(exc) -> bool:
    """A 404: the object is gone, the store is fine (no breaker count)."""
    response = getattr(exc, "response", None) or {}
    return str(response.get("Error", {}).get("Code")) in _MISSING_CODES


def _head(s3, bucket, key, breaker: _Breaker):
    if breaker.tripped:
        return key, None
    try:
        return key, s3.head_object(Bucket=bucket, Key=key)
    except Exception as exc:  # noqa: BLE001 — a missing/unreadable object is just not skipped
        if not _is_missing(exc):
            breaker.fail()
        return key, None


def _head_etags(s3, bucket, keys) -> dict[str, str | None]:
    """ETag per key, None when the object is missing or could not be read."""
    heads = head_objects(s3, bucket, keys, max_failures=HEAD_MAX_FAILURES)
    return {
        key: ((head or {}).get("ETag") or "").strip('"') or None
        for key, head in heads.items()
    }


def head_objects(s3, bucket, keys, *, max_failures) -> dict[str, dict | None]:
    """``head_object`` answer per key (None: no such object), at most
    ``_HEAD_WORKERS`` at a time. :class:`HeadPhaseAborted` past the deadline or
    after *max_failures* failed HEADs (review U1: a dead store was asked about
    every key); below that limit a failed HEAD also reads None."""
    breaker = _Breaker(max_failures)
    budget_s = head_budget_s()
    pool = ThreadPoolExecutor(max_workers=min(_HEAD_WORKERS, len(keys)))
    try:
        futures = [pool.submit(_head, s3, bucket, key, breaker) for key in keys]
        done, pending = wait(futures, timeout=budget_s)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    if pending:
        raise HeadPhaseAborted(f"HEADs exceeded {budget_s}s")
    if breaker.tripped:
        raise HeadPhaseAborted(f"{breaker.failures} HEAD(s) failed")
    return dict(future.result() for future in done)


def _stored_rows(data_base, table_name, bucket, keys) -> dict[str, set[tuple]]:
    """``"<bucket>/<key>"`` -> set of (checksum[, model]) rows in the table."""
    columns = ["s3_object", "checksum"]
    if data_base.has_column(table_name, "model"):
        columns.append("model")
    query = pgsql.SQL("SELECT {} FROM {} WHERE s3_object = ANY(%s)").format(
        pgsql.SQL(", ").join(pgsql.Identifier(c) for c in columns),
        pgsql.Identifier(table_name),
    )
    db_keys = [f"{bucket}/{key}" for key in keys]
    conn = data_base.get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(query, (db_keys,))
            rows = cur.fetchall()
    finally:
        # b0c2d345: back to the pool on every path (the pool also rolls
        # back a failed transaction on put).
        data_base.put_conn(conn)
    stored: dict[str, set[tuple]] = {}
    for row in rows:
        stored.setdefault(row[0], set()).add(tuple(row[1:]))
    return stored
