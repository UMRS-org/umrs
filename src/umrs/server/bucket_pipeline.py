"""Pipeline settings of buckets made through the API (parent ADR-128, step A3).

A user config file gives the object pipeline its buckets
(``provisioning.configure_user``). A personal bucket (ADR-079) has no such
file: its owner picks a modality and one of the :data:`PRESETS`, kept in the
``user_buckets`` row. This module checks the choice, builds the same
``ServerBucketEntry`` as a config file does, and puts it in the live
configuration: at once (:func:`apply_settings`), again at start and at every
reload (:func:`add_stored_buckets`), and when somebody asks for a bucket whose
settings could not be used then (:func:`restore_bucket`). A config file entry
for the same bucket always wins, also one that could not be set up.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from umrs.inference.loading import load_model
from umrs.model_registry.models import ModelEntry, ModelScope, ModelStatus, ModelType
from umrs.model_registry.store import ModelNotFoundError
from umrs.server.sql import configure_table, create_db, create_db_user
from umrs.shared.buckets import BucketsCfg, ServerBucketEntry
from umrs.shared.config_identity import ConfigRefused
from umrs.shared.modality import DEFAULT_TASK
from umrs.shared.model_ids import is_model_id
from umrs.shared.sql_helpers import API_BUCKETS_XP
from umrs.shared.storage.s3_config import get_s3_config
from umrs.shared.storage.user_buckets import UserBucketStore, get_user_bucket_store

logger = logging.getLogger(__name__)

#: Held by whoever replaces or extends the live ``BucketsCfg``: a reload for
#: its whole duration, so settings saved meanwhile are never lost.
CONFIGURATION_LOCK = threading.RLock()
#: One API request at a time loads a model. Always taken before
#: ``CONFIGURATION_LOCK``, which a slow model download must not hold.
_LOAD_LOCK = threading.Lock()
#: How long an API request waits for a reload, or for another request.
LOCK_WAIT_S = 60.0
#: How long a purge waits for a reload: it runs on the ZeroMQ control loop.
PURGE_WAIT_S = 1.0
#: After stored settings failed to load, requests for the bucket do not try
#: again for this long: a status is polled, and a model may take minutes.
RETRY_AFTER_S = 60.0
_retry_at: dict[str, float] = {}
#: Purged buckets whose API entry may still be live, or be made live by a
#: reload that read their settings before. Whoever holds ``CONFIGURATION_LOCK``
#: withdraws them (:func:`configuration_held`).
_purged: set[str] = set()


class SettingsError(ValueError):
    """The requested settings are not on the server's list."""


class _RegisteredModelUnusable(SettingsError):
    """The current registry entry cannot restore a stored bucket."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class ConfigFileWins(RuntimeError):
    """A user config file already configures the bucket."""


class PipelineSetupError(RuntimeError):
    """The server could not set up the bucket now; nothing was changed."""


class StoredSettingsUnusable(RuntimeError):
    """The bucket has saved settings, but this server does not use them yet.

    ``reason`` is set only for a registered model that is gone or no longer
    usable. Transient failures keep the existing retry response instead.
    """

    def __init__(self, bucket: str, reason: str | None = None) -> None:
        self.reason = reason
        super().__init__(bucket)


@dataclass(frozen=True)
class Preset:
    """A model the API may name, as the ``model`` part of a user config file."""

    modalities: tuple[str, ...]
    model_name: str
    model_type: str
    vector_size: int
    spacy_model: str | None = None
    task: str = DEFAULT_TASK

    def model_cfg(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "vector_size": self.vector_size,
            "return_type": None,
        }
        if self.spacy_model:
            cfg["spacy_model"] = self.spacy_model
        return cfg


_TEXT = ("text", "text_file")

#: The models a bucket may use. The first one that fits a modality is its
#: default. Never a ``user_script://`` or ``user_workflow://`` model, a path or
#: a URL: a user picks a name of this list and nothing else.
PRESETS: MappingProxyType[str, Preset] = MappingProxyType(
    {
        "e5-base-v2": Preset(
            _TEXT, "intfloat/e5-base-v2", "TransformerEncoder", 768, "en_core_web_sm"
        ),
        "all-mpnet-base-v2": Preset(
            _TEXT, "all-mpnet-base-v2", "SentenceTransformer", 768, "en_core_web_sm"
        ),
        "clip-vit-b-32": Preset(
            ("image",), "clip-ViT-B-32", "SentenceTransformer", 512
        ),
    }
)


def presets_for(modality: str) -> list[str]:
    return [name for name, preset in PRESETS.items() if modality in preset.modalities]


def checked_settings(
    modality: str,
    model: str | None = None,
    task: str | None = None,
    registered_model: dict[str, object] | None = None,
) -> dict[str, object]:
    """Checked preset or resolved registered-model settings, as stored."""
    if registered_model is not None:
        if model is not None:
            raise SettingsError(
                "Choose either a preset model or a registered model, not both"
            )
        return _checked_registered_settings(modality, registered_model, task)
    allowed = presets_for(modality)
    if not allowed:
        known = sorted(
            {name for preset in PRESETS.values() for name in preset.modalities}
        )
        raise SettingsError(
            f"Modality {modality!r} is not available. Allowed: {', '.join(known)}"
        )
    name = model or allowed[0]
    if name not in allowed:
        raise SettingsError(
            f"Model {name!r} is not available for modality {modality!r}."
            f" Allowed: {', '.join(allowed)}"
        )
    preset = PRESETS[name]
    if task not in (None, preset.task):
        raise SettingsError(
            f"Task {task!r} is not available for model {name!r}. Allowed: {preset.task}"
        )
    return {"modality": modality, "task": preset.task, "model": name}


def _checked_registered_settings(
    modality: Any, registered_model: Any, task: str | None
) -> dict[str, object]:
    """A resolved registry entry: no lookup and no other model form here."""
    if modality not in _TEXT or task not in (None, DEFAULT_TASK):
        raise SettingsError(
            "A registered model is available only for text and text_file embedding"
        )
    if not isinstance(registered_model, dict) or set(registered_model) != {
        "id",
        "name",
        "storage_ref",
        "vector_size",
    }:
        raise SettingsError(
            "A registered model needs exactly id, name, storage_ref and vector_size"
        )
    return {
        "modality": modality,
        "task": DEFAULT_TASK,
        "registered_model": _checked_registered_model(registered_model),
    }


def _checked_registered_model(registered_model: dict[str, Any]) -> dict[str, object]:
    model_id = registered_model["id"]
    name = registered_model["name"]
    storage_ref = registered_model["storage_ref"]
    if not isinstance(model_id, str) or not is_model_id(model_id):
        raise SettingsError("A registered model id must have the form mdl-xxxxxxxxxxxx")
    if not isinstance(name, str) or not name.strip():
        raise SettingsError("A registered model name must be a non-empty string")
    if not isinstance(storage_ref, str) or not os.path.isabs(storage_ref):
        raise SettingsError(
            "A registered model storage_ref must be an absolute local folder"
        )
    vector_size = _checked_registered_vector_size(registered_model["vector_size"])
    return {
        "id": model_id,
        "name": name,
        "storage_ref": storage_ref,
        "vector_size": vector_size,
    }


def _checked_registered_vector_size(vector_size: Any) -> int:
    if (
        isinstance(vector_size, bool)
        or not isinstance(vector_size, int)
        or vector_size <= 0
    ):
        raise SettingsError("A registered model vector_size must be a positive integer")
    return vector_size


def _registered_label(registered: dict[str, object]) -> str:
    return f"Registered model {registered['name']!r} ({registered['id']})"


def _registry_entry(registered: dict[str, object]) -> ModelEntry:
    """The current entry, without user ACLs: only a system model qualifies."""
    from umrs.api.models import get_optional_model_store

    store = get_optional_model_store()
    if store is None:
        raise PipelineSetupError("the model registry is not set yet")
    try:
        return store.get_model(str(registered["id"]))
    except ModelNotFoundError as exc:
        raise _RegisteredModelUnusable(
            f"{_registered_label(registered)} is no longer registered"
        ) from exc


def _registered_unusable_because(entry: ModelEntry) -> str | None:
    """The same registry checks as the pipeline PUT route."""
    if entry.scope != ModelScope.SYSTEM:
        return "it is not a system model"
    if entry.model_type != ModelType.EMBEDDING or entry.script is not None:
        return "it is not an embedding model"
    if entry.status != ModelStatus.AVAILABLE:
        return f"its status is {entry.status.value}"
    if entry.model_ref is not None or not os.path.isabs(entry.storage_ref):
        return "it is not stored in a folder of this server"
    return None


def _current_vector_size(entry: ModelEntry, label: str) -> Any:
    try:
        text = Path(entry.storage_ref, "config.json").read_text(encoding="utf-8")
        return json.loads(text)["hidden_size"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _RegisteredModelUnusable(
            f"{label} cannot be used: its config.json gives no hidden_size"
        ) from exc


def _resolve_registered_row(stored: dict[str, object]) -> dict[str, object]:
    """Resolve a stored registered model again; never trust its old snapshot."""
    settings = _checked_registered_settings(
        stored.get("modality"), stored["registered_model"], stored.get("task")
    )
    registered = settings["registered_model"]
    entry = _registry_entry(registered)
    label = _registered_label(registered)
    reason = _registered_unusable_because(entry)
    if reason is not None:
        raise _RegisteredModelUnusable(f"{label} cannot be used: {reason}")
    current = {
        "id": entry.model_id,
        "name": entry.name,
        "storage_ref": entry.storage_ref,
        "vector_size": _current_vector_size(entry, label),
    }
    try:
        return checked_settings(
            settings["modality"], task=settings["task"], registered_model=current
        )
    except SettingsError as exc:
        raise _RegisteredModelUnusable(f"{label} cannot be used: {exc}") from exc


# -- entry ---------------------------------------------------------------------


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def owner_role(owner: str) -> str:
    """SQL role of an owner's API buckets. A digest: the owner's name may hold
    any character, and two names must never share a role or a database. No
    config file may name it (``sql_helpers.reserved_for_api_buckets``)."""
    return f"ub_{_digest(owner)[:24]}"


def table_name(bucket: str, settings: dict[str, object]) -> str:
    """One table per bucket and settings. Other settings get another table, so
    the rows indexed before are kept and vectors of two models never mix. Short
    enough for the index names built on it (63 characters in PostgreSQL)."""
    registered = settings.get("registered_model")
    if registered is not None:
        digest = _digest(
            bucket, settings["modality"], settings["task"], registered["id"]
        )
    else:
        preset = PRESETS[settings["model"]]
        digest = _digest(
            bucket,
            settings["modality"],
            settings["task"],
            preset.model_name,
            str(preset.vector_size),
        )
    alias = bucket.rsplit(".", 1)[-1].replace("-", "_")
    return f"b_{alias[:16]}_{digest[:12]}"


def _load_preset(settings: dict[str, str]) -> Any:
    cfg = PRESETS[settings["model"]].model_cfg()
    return load_model(cfg, settings["modality"], task=settings["task"])


def _load_registered(settings: dict[str, object]) -> Any:
    registered = settings["registered_model"]
    cfg = {
        "model_name": registered["storage_ref"],
        "model_type": "TransformerEncoder",
        "vector_size": registered["vector_size"],
        "return_type": None,
    }
    return load_model(cfg, settings["modality"], task=settings["task"])


def _load_settings(settings: dict[str, object]) -> Any:
    if "registered_model" in settings:
        return _load_registered(settings)
    return _load_preset(settings)


_ready_roles: set[str] = set()


def _owner_database(owner: str) -> tuple[Any, str]:
    """The owner's database: one for all their API buckets, because each open
    database costs the server a PostgreSQL connection."""
    role = owner_role(owner)
    if role not in _ready_roles:
        create_db_user(role)
        _ready_roles.add(role)
    return create_db(role, API_BUCKETS_XP)


def build_entry(
    bucket: str, owner: str, settings: dict[str, object], s3: Any
) -> ServerBucketEntry:
    """The pipeline entry of a personal bucket, as ``configure_user`` builds
    the one of a config file. *s3* is the client of the bucket's store."""
    _owner, project, alias = bucket.split(".")
    model = _load_settings(settings)
    role = owner_role(owner)
    data_base, db_name = _owner_database(owner)
    sql_cfg = {
        "table_name": table_name(bucket, settings),
        "store_embeddings": "yes",
        "meta_data": [],
    }
    try:
        table, store_embeddings, metadata = configure_table(
            data_base, sql_cfg, settings["modality"], model
        )
    except ConfigRefused as exc:  # its answer to a table that does not fit
        raise PipelineSetupError(str(exc)) from exc
    return ServerBucketEntry(
        bucket_alias=alias,
        s3_username=owner,
        sql_username=role,
        data_base=data_base,
        db_name=db_name,
        table_name=table,
        model=model,
        store_embeddings_flag=store_embeddings,
        modality_name=settings["modality"],
        task=settings["task"],
        s3_connection=s3,
        metadata=metadata,
        xp_name=project,
        num_objects=data_base.count_s3_objects(table),
        return_type=model.return_type,
        api_settings=dict(settings),
    )


# -- at once -------------------------------------------------------------------


@dataclass(frozen=True)
class Applied:
    entry: ServerBucketEntry
    changed: bool
    #: This server used the settings already. With ``changed``: other ones were
    #: saved, by another server on the same database.
    already_used: bool = False
    #: Objects indexed with the settings before these ones; their rows are kept.
    objects_set_aside: int = 0


@contextlib.contextmanager
def _held(lock: Any, wait_s: float | None = None) -> Iterator[None]:
    if not lock.acquire(timeout=LOCK_WAIT_S if wait_s is None else wait_s):
        raise PipelineSetupError("The server is busy with its configuration")
    try:
        yield
    finally:
        lock.release()


@contextlib.contextmanager
def configuration_held(
    buckets_cfg: BucketsCfg, wait_s: float | None = None
) -> Iterator[None]:
    """``CONFIGURATION_LOCK``, for every change of *buckets_cfg*. Buckets purged
    before or meanwhile are withdrawn, so a purge need not wait for the end.
    *wait_s*: -1 waits without a limit."""
    with _held(CONFIGURATION_LOCK, wait_s):
        _withdraw_purged(buckets_cfg)
        try:
            yield
        finally:
            _withdraw_purged(buckets_cfg)


def _withdraw_purged(buckets_cfg: BucketsCfg) -> None:
    gone = set(_purged)
    if gone:
        buckets_cfg.withdraw(_api_entries(buckets_cfg).keys() & gone)
        _purged.difference_update(gone)


def _try_to_withdraw_purged(buckets_cfg: BucketsCfg, wait_s: float) -> None:
    """When the lock is not free, its holder does it."""
    with (
        contextlib.suppress(PipelineSetupError),
        _held(CONFIGURATION_LOCK, wait_s),
    ):
        _withdraw_purged(buckets_cfg)


def _live_api_entry(buckets_cfg: BucketsCfg, bucket: str) -> Any:
    """The live entry that came from the API, None without an entry."""
    if _in_config_file(buckets_cfg, bucket):
        raise ConfigFileWins(bucket)
    return buckets_cfg.get(bucket)


def _in_config_file(buckets_cfg: BucketsCfg, bucket: str) -> bool:
    entry = buckets_cfg.get(bucket)
    return bucket in buckets_cfg.config_file_buckets or (
        entry is not None and entry.api_settings is None
    )


def _save_settings(
    store: UserBucketStore, bucket: str, settings: dict[str, object]
) -> bool:
    """``set_pipeline``, undone when a purge cleared the row just before."""
    changed = store.set_pipeline(bucket, settings)
    if bucket in _purged:
        store.clear_pipelines([bucket])
    return changed


def apply_settings(
    buckets_cfg: BucketsCfg,
    store: UserBucketStore,
    bucket: str,
    owner: str,
    settings: dict[str, object],
    s3: Any,
) -> Applied:
    """Save *settings* (from :func:`checked_settings`) and use them from now
    on. The entry is built first: settings that do not work are not saved."""
    _live_api_entry(buckets_cfg, bucket)
    with _held(_LOAD_LOCK):
        _load_settings(settings)
        with configuration_held(buckets_cfg):
            live = _live_api_entry(buckets_cfg, bucket)
            if live is not None and live.api_settings == settings:
                changed = _save_settings(store, bucket, settings)
                return Applied(live, changed=changed, already_used=True)
            entry = build_entry(bucket, owner, settings, s3)
            _save_settings(store, bucket, settings)
            buckets_cfg.publish(bucket, entry)
            _retry_at.pop(bucket, None)
    return Applied(
        entry, changed=True, objects_set_aside=live.num_objects if live else 0
    )


# -- start and reload ----------------------------------------------------------


def add_stored_buckets(
    target: BucketsCfg, live: BucketsCfg | None = None
) -> list[dict[str, Any]]:
    """Add the buckets configured through the API to *target*, which holds the
    ones of the config files. *live* is the configuration being replaced: its
    entries are used again when their settings did not change. One bucket that
    fails never stops a start or a reload, and the answer lists it in the form
    of ``configure_user``'s modality errors. A transient failure keeps its live
    entry; a registered model that no longer qualifies does not. The caller
    holds ``CONFIGURATION_LOCK`` when other threads run."""
    kept = _api_entries(live) if live is not None else {}
    rows, s3 = _stored_rows(kept)
    failures = []
    for bucket, owner, settings in rows:
        failure = _add_stored_bucket(target, kept, bucket, owner, settings, s3)
        if failure is not None:
            failures.append(failure)
    return failures


def _add_stored_bucket(
    target: BucketsCfg,
    kept: dict[str, ServerBucketEntry],
    bucket: str,
    owner: str,
    stored: Any,
    s3: Any,
) -> dict[str, Any] | None:
    entry = kept.get(bucket)
    if _in_config_file(target, bucket):
        logger.info("Bucket %s: the config file wins over its API settings", bucket)
        return None
    try:
        entry = _restored_entry(bucket, owner, stored, s3, entry)
    except Exception as exc:
        if isinstance(exc, _RegisteredModelUnusable):
            entry = None
        logger.warning(
            "Bucket %s: its pipeline settings do not work", bucket, exc_info=True
        )
        failure = _failure(bucket, owner, exc)
    else:
        failure = None
    if entry is not None:
        target.store(bucket, entry)
    return failure


def _failure(bucket: str, owner: str, exc: Exception) -> dict[str, Any]:
    return {
        "username": owner,
        "xp_name": bucket,
        "modality": "settings made through the API",
        "error": str(exc),
    }


def _api_entries(buckets_cfg: BucketsCfg) -> dict[str, ServerBucketEntry]:
    return {
        bucket: entry
        for bucket, entry in buckets_cfg.items()
        if entry.api_settings is not None
    }


def _stored_rows(kept: dict[str, ServerBucketEntry]) -> tuple[list[tuple], Any]:
    """The stored rows and a client of the server's store. When the rows cannot
    be read, the ones of *kept*: the buckets in use must not disappear."""
    try:
        rows = get_user_bucket_store().list_pipelines()
        return rows, get_s3_config().get_client() if rows else None
    except Exception:
        logger.warning("pipeline settings of API buckets not read", exc_info=True)
        return [(b, e.s3_username, e.api_settings) for b, e in kept.items()], None


def _checked_row(stored: Any) -> dict[str, object]:
    if not isinstance(stored, dict):
        raise SettingsError("The stored settings are incomplete")
    if "registered_model" in stored:
        if set(stored) != {"modality", "task", "registered_model"}:
            raise SettingsError("The stored settings are incomplete")
        return _checked_registered_settings(
            stored.get("modality"), stored["registered_model"], stored.get("task")
        )
    if not {"modality", "model", "task"} <= set(stored):
        raise SettingsError("The stored settings are incomplete")
    return checked_settings(stored["modality"], stored["model"], stored["task"])


def _resolve_stored_row(settings: dict[str, object]) -> dict[str, object]:
    if "registered_model" not in settings:
        return settings
    try:
        return _resolve_registered_row(settings)
    except _RegisteredModelUnusable:
        raise
    except SettingsError as exc:
        raise _RegisteredModelUnusable(str(exc)) from exc


def _restored_entry(
    bucket: str, owner: str, stored: Any, s3: Any, kept: ServerBucketEntry | None
) -> ServerBucketEntry:
    """The entry of one stored row: *kept* when it has the same settings."""
    settings = _resolve_stored_row(_checked_row(stored))
    if kept is not None and kept.api_settings == settings:
        return kept
    return build_entry(bucket, owner, settings, s3)


# -- later ---------------------------------------------------------------------


def live_entry(buckets_cfg: BucketsCfg, bucket: str) -> ServerBucketEntry | None:
    """The entry of *bucket* in the live configuration, None for a purged one:
    it is withdrawn here, or by whoever holds the lock now."""
    entry = buckets_cfg.get(bucket)
    if entry is None or entry.api_settings is None or bucket not in _purged:
        return entry
    _try_to_withdraw_purged(buckets_cfg, 0.0)
    return None


def restore_bucket(
    buckets_cfg: BucketsCfg, store: UserBucketStore, bucket: str
) -> ServerBucketEntry | None:
    """The entry of a bucket that is not in the live configuration but has
    saved settings: the model hub or the database was down at the start, or
    another server saved them. None without saved settings, and for a bucket of
    a config file. :class:`StoredSettingsUnusable` when they do not load now;
    it answers at once while another request loads a model."""
    if _in_config_file(buckets_cfg, bucket):
        return None
    try:
        stored = store.pipeline_of(bucket)
        if stored is None:
            return None
        settings = _resolve_stored_row(_checked_row(stored[1]))
        if time.monotonic() < _retry_at.get(bucket, 0.0):
            raise PipelineSetupError("they failed to load a short time ago")
        with _held(_LOAD_LOCK, 0.0):
            _retry_at[bucket] = time.monotonic() + RETRY_AFTER_S
            _load_settings(settings)
            entry = _publish_stored(buckets_cfg, store, bucket)
            _retry_at.pop(bucket, None)
            return entry
    except Exception as exc:
        logger.warning("Bucket %s: saved settings not in use: %s", bucket, exc)
        reason = exc.reason if isinstance(exc, _RegisteredModelUnusable) else None
        raise StoredSettingsUnusable(bucket, reason) from exc


def _publish_stored(
    buckets_cfg: BucketsCfg, store: UserBucketStore, bucket: str
) -> ServerBucketEntry | None:
    """The end of :func:`restore_bucket`. The row is read again: it may have
    changed or gone while the model was loaded."""
    with configuration_held(buckets_cfg):
        entry, stored = buckets_cfg.get(bucket), store.pipeline_of(bucket)
        if entry is None and stored is not None:
            s3 = get_s3_config().get_client()
            entry = _restored_entry(bucket, *stored, s3, None)
            buckets_cfg.publish(bucket, entry)
    return entry


def forget_buckets(buckets_cfg: BucketsCfg | None, buckets: list[str]) -> None:
    """Drop the API settings of deleted *buckets*, so that no start or reload
    brings them back. Their rows in the database stay. A live entry goes at
    once, or at the end of a reload that takes longer than ``PURGE_WAIT_S``."""
    get_user_bucket_store().clear_pipelines(buckets)
    if buckets_cfg is None:
        return
    _purged.update(buckets)
    if _api_entries(buckets_cfg).keys() & set(buckets):
        _try_to_withdraw_purged(buckets_cfg, PURGE_WAIT_S)


__all__ = [
    "CONFIGURATION_LOCK",
    "PRESETS",
    "Applied",
    "ConfigFileWins",
    "PipelineSetupError",
    "Preset",
    "SettingsError",
    "StoredSettingsUnusable",
    "add_stored_buckets",
    "apply_settings",
    "build_entry",
    "checked_settings",
    "configuration_held",
    "forget_buckets",
    "live_entry",
    "owner_role",
    "presets_for",
    "restore_bucket",
]
