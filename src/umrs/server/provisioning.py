"""Canonical server provisioning and configuration helpers."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

from umrs.core.TaskCmdStatus import TaskCmd
from umrs.inference.loading import load_model
from umrs.server.sql import configure_table, create_db, create_db_user
from umrs.shared.buckets import BucketsCfg, ServerBucketEntry
from umrs.shared.cache_paths import find_model_cache
from umrs.shared.config_identity import (
    ConfigRefused,
    database_names,
    long_names_in_use,
    stored_name,
    too_long,
)
from umrs.shared.modality import resolve_modality_task
from umrs.shared.pretty_print import pretty_print_thread_status
from umrs.shared.sql_helpers import API_BUCKETS_XP, create_db_name
from umrs.shared.storage.s3 import (
    configure_bucket,
    connect_to_s3,
    make_path_to_bucket_string,
    s3_create_users_and_buckets,
)


@dataclass
class ServerCfg:
    """All information related to server configuration."""

    user_config_map: dict = field(default_factory=dict)
    buckets_cfg: BucketsCfg = field(default_factory=BucketsCfg)


def _normalize_rivault_endpoint(raw_endpoint: str) -> str:
    endpoint = raw_endpoint.rstrip("/")
    if not endpoint.startswith("http://") and not endpoint.startswith("https://"):
        raise RuntimeError(
            f"RIVAULT endpoint must include http/https scheme (got '{raw_endpoint}')"
        )
    return endpoint


@lru_cache(maxsize=32)
def _get_rivault_endpoint() -> str | None:
    raw = os.getenv("RIVAULT_ENDPOINT")
    if not raw:
        return None
    return _normalize_rivault_endpoint(raw)


def _make_safe_model_name(model_name: str) -> str:
    return model_name.replace("/", "__")


def _tar_model_cache(model_name: str, tmp_root: str) -> str | None:
    """Create a tarball containing cached model files for RiVault uploads."""

    import tarfile

    cache_entry = find_model_cache(model_name)
    if not cache_entry:
        return None

    safe_name = _make_safe_model_name(model_name)
    out_dir = os.path.join(tmp_root, "umrs_models", safe_name)
    os.makedirs(out_dir, exist_ok=True)
    tar_path = os.path.join(out_dir, "weights.tar")

    relative_posix = Path(cache_entry.relative_path).as_posix().lstrip("./")
    arcname = (
        f"{cache_entry.kind}/{relative_posix}" if relative_posix else cache_entry.kind
    )

    try:
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(cache_entry.path, arcname=arcname)
        return tar_path
    except Exception as e:
        logger.info(f"Warning: failed to create weights tar for '{model_name}': {e}")
        return None


def _upload_weights_to_rivault(model_name: str, tmp_root: str) -> None:
    endpoint = _get_rivault_endpoint()
    if not endpoint or not model_name:
        return

    safe_name = quote(model_name, safe="")
    weights_url = f"{endpoint}/api/models/{safe_name}/weights"

    try:
        head_resp = requests.head(weights_url, timeout=5)
        if head_resp.status_code == 200:
            return
    except Exception as e:
        logger.info(
            f"Warning: failed to check weights endpoint for '{model_name}': {e}"
        )
        return

    tar_path = _tar_model_cache(model_name, tmp_root)
    if not tar_path or not os.path.exists(tar_path):
        return

    try:
        with open(tar_path, "rb") as handle:
            files = {"file": ("weights.tar", handle, "application/octet-stream")}
            resp = requests.put(weights_url, files=files, timeout=600)
            resp.raise_for_status()
    except Exception as e:
        logger.info(f"Warning: failed to upload weights for '{model_name}': {e}")
        return


def _resolve_s3cfg_path(user_cfg):
    """Resolve the s3cfg path, falling back to a durable shared path if needed.

    When a remote client (e.g. Mac) has an s3cfg path like ``/Users/...`` that
    doesn't exist on the Linux server, resolve to the durable, shared
    ``~/.config/umrs/s3cfg_<username>`` location instead of the configured
    client path.

    Why this matters: a per-user MinIO secret must be created **once** and stay
    identical across reloads, container restarts, and — on umrs-front — across
    both cluster servers (rccs + ai4s) that share a single MinIO. The shared
    location is the path the retired connect-info emission (removed by DEC-016,
    2026-11-24) treated as authoritative
    (priority 1) and is backed by the shared ``umrs_config`` volume in the
    umrs-front compose stack.

    The previous behaviour created the *client's* path (e.g. ``/Users/...``)
    on the server when its parent could be made. That path is container-local
    and ephemeral, so every reload/restart re-entered the "first run" branch in
    :func:`minio_s3_create_user`, generated a fresh random secret, and reset the
    shared MinIO user's password — silently invalidating credentials already
    distributed to clients (``SignatureDoesNotMatch``).
    """
    username = user_cfg["username"]
    raw_path = user_cfg["s3_configuration_file"]
    expanded = os.path.expanduser(raw_path)

    # Fast path: the configured path already exists on this server. This covers
    # single-node deployments (e.g. rccs-cloud) where the server *is* the client
    # and the configured path is a real, durable local file.
    if os.path.isfile(expanded):
        return expanded

    # Durable, shared authoritative location: the retired connect-info reader's
    # priority-1 and the umrs-front shared `umrs_config` volume, so the secret
    # is stable across reloads, restarts and both cluster servers.
    shared = os.path.expanduser(f"~/.config/umrs/s3cfg_{username}")
    if os.path.isfile(shared):
        return shared

    # Legacy server-local fallback next to the user config file. Kept only so
    # that deployments that already provisioned a credential there keep using
    # the same (stable) file instead of regenerating it.
    config_file_path = user_cfg.get("config_file_path", "")
    if config_file_path:
        server_dir = os.path.dirname(os.path.expanduser(config_file_path))
        legacy_fallback = os.path.join(server_dir, f"s3cfg_{username}")
        if os.path.isfile(legacy_fallback):
            logger.info(
                f"Note: using server-local s3cfg '{legacy_fallback}' "
                f"(client path '{raw_path}' not found on this server)"
            )
            return legacy_fallback

    # Nothing exists yet. If the configured path's parent already exists on this
    # server, the server is acting as its own client — create the file there.
    # Otherwise (remote client path unreachable) create the durable shared path.
    # Never create the remote client's path on the server: it would be
    # container-ephemeral and trigger secret regeneration on the next reload.
    s3cfg_parent = os.path.dirname(expanded) or "."
    if os.path.isdir(s3cfg_parent):
        return expanded

    try:
        os.makedirs(os.path.dirname(shared), exist_ok=True)
    except OSError:
        pass
    logger.info(
        f"Note: client s3cfg path '{raw_path}' not present on this server; "
        f"using durable shared s3cfg '{shared}'"
    )
    return shared


def refused_experience(username: str, xp_name: str, problem: object) -> dict:
    """An entry of the modality errors for an experience of a config file that
    the server does not use. It never stops the start (``server_umrs``)."""
    logger.warning(
        "Experience %r of user %r is not used: %s", xp_name, username, problem
    )
    return {
        "username": username,
        "xp_name": xp_name,
        "modality": "experience",
        "error": f"NOT USED: {problem}",
        "refused": True,
    }


def _note(errors: list | None, entry: dict) -> None:
    if errors is not None:
        errors.append(entry)


def _create_roles(user_cfg, errors: list | None) -> None:
    """The SQL role of each experience. One whose role is refused leaves
    *user_cfg*; the others stay."""
    kept = []
    for xp in user_cfg["experiences"]:
        try:
            create_db_user(xp["sql_username"])
        except ConfigRefused as exc:
            _note(errors, refused_experience(user_cfg["username"], xp["xp_name"], exc))
            continue
        kept.append(xp)
    user_cfg["experiences"] = kept


def create_s3_sql_users(user_cfg, admin_s3_configuration_file, errors=None):
    fullname = user_cfg["fullname"]
    username = user_cfg["username"]
    logger.info(
        f"###################### Creating {fullname} ({username}) ######################"
    )

    _create_roles(user_cfg, errors)
    bucket_list = []
    for xp in user_cfg["experiences"]:
        xp_name = xp["xp_name"]
        for modality in xp["modalities"]:
            raw_modality_name = modality.get("modality_name") or modality.get(
                "modality"
            )
            raw_task = modality.get("task")
            resolve_modality_task(raw_modality_name, raw_task)
            bucket_alias = modality["s3"]["bucket_alias"]
            path_to_bucket = make_path_to_bucket_string(xp_name, bucket_alias, username)
            bucket_list.append(path_to_bucket)
            need_output_bucket = modality["s3"].get("need_output_bucket", False)
            if need_output_bucket:
                assert modality["model"]["return_type"] is not None, (
                    f"return_type must be set in 'model' for modality '{modality}' "
                    f"of {fullname} ({username})"
                )
                output_path_to_bucket = make_path_to_bucket_string(
                    xp_name, bucket_alias, username, output=True
                )
                bucket_list.append(output_path_to_bucket)

    user_s3_configuration_file = _resolve_s3cfg_path(user_cfg)

    s3_connection, _ = connect_to_s3(admin_s3_configuration_file)
    s3cfg_content = s3_create_users_and_buckets(
        username,
        s3_connection,
        user_s3_configuration_file,
        admin_s3_configuration_file,
        bucket_list,
    )
    s3_connection.close()
    return s3cfg_content


def is_client_configured(client_id, server_cfg):
    return any(
        entry.s3_username == client_id for entry in server_cfg.buckets_cfg.values()
    )


def _record_config_errors(active_threads, buckets_cfg) -> None:
    from umrs.server.maintenance import filter_outcome

    errors = getattr(buckets_cfg, "config_errors", ())  # a plain mapping has none
    for username in {error["username"] for error in errors}:
        filter_outcome(
            active_threads, {}, buckets_cfg, TaskCmd.RELOAD, username=username
        )


def reconcile_status_on_startup(active_threads, buckets_cfg):
    """Write initial PROCESS_OBJECTS status entries based on pgvector counts.

    They go under the key the processing threads use, which replace them
    with the live status once a user's first job starts. The users whose config
    file has a problem find it under RELOAD, as after a reload."""
    _record_config_errors(active_threads, buckets_cfg)

    user_entries: dict[str, list[tuple[str, ServerBucketEntry]]] = {}
    for path_to_bucket, entry in buckets_cfg.items():
        user_entries.setdefault(entry.s3_username, []).append((path_to_bucket, entry))

    for username, entries in user_entries.items():
        synthetic_thread_status = {}
        works = []
        snapshot_time = datetime.utcnow().isoformat() + "Z"
        for path_to_bucket, entry in entries:
            works.append(
                {
                    "user": entry.s3_username,
                    "data_base": entry.db_name,
                    "table_name": entry.table_name,
                    "modality_name": entry.modality_name,
                    "bucket": path_to_bucket,
                    "work_type": TaskCmd.PROCESS_OBJECTS,
                    "nb_objects": entry.num_objects,
                    # Per bucket: Done when it holds indexed objects, Idle
                    # when nothing was ever processed into it.
                    "status": "Done" if entry.num_objects > 0 else "Idle",
                    "updated_at": snapshot_time,
                }
            )
        if not works:
            continue
        synthetic_thread_status["startup"] = {
            "thread_id": "snapshot",
            "status": "Done"
            if any(work["nb_objects"] > 0 for work in works)
            else "Idle",
            "updated_at": snapshot_time,
            "work": works,
        }
        summary = pretty_print_thread_status(
            synthetic_thread_status,
            running_only=False,
            print_output=False,
        )
        json_safe = active_threads._json_safe_thread_status(synthetic_thread_status)
        active_threads.record_status(
            username,
            TaskCmd.PROCESS_OBJECTS,
            {"summary": summary, "data": json_safe, "last_updated_at": snapshot_time},
        )
    logger.info("Status store reconciled with pgvector counts.")


def _configure_modality_bucket(
    user_cfg,
    username,
    xp_name,
    sql_username,
    modality,
    s3_connection,
    bucket_location,
    data_base,
):
    raw_modality_name = modality.get("modality_name") or modality.get("modality")
    raw_task = modality.get("task")
    modality_name, task = resolve_modality_task(raw_modality_name, raw_task)
    logger.info(f"\t\tModality: {modality_name} (task: {task})")

    bucket_alias = modality["s3"]["bucket_alias"]
    need_output_bucket = modality["s3"].get("need_output_bucket", False)
    path_to_bucket = configure_bucket(
        s3_connection, bucket_alias, xp_name, username, bucket_location
    )

    model_cfg = modality["model"]
    # Per-modality Slurm placement overrides (partition / reservation /
    # nodelist / extra_sbatch) ride on the model config so they reach
    # rivault_launcher without any server-side configuration change.
    slurm_overrides = modality.get("slurm") or {}
    if slurm_overrides:
        model_cfg["slurm"] = dict(slurm_overrides)
    model = load_model(model_cfg, modality_name, task=task)
    try:
        _upload_weights_to_rivault(
            model_cfg.get("model_name"),
            os.path.dirname(user_cfg["config_file_path"]),
        )
    except Exception as e:
        logger.info(
            f"Warning: failed to upload weights to RiVault for model '{model_cfg.get('model_name', '?')}': {e}"
        )

    if model.return_type == "file":
        assert need_output_bucket
        output_path_to_bucket = configure_bucket(
            s3_connection,
            bucket_alias,
            xp_name,
            username,
            bucket_location,
            output=True,
        )
    else:
        output_path_to_bucket = None

    sql_cfg = modality["sql"]
    keep_endpoint = bool(modality.get("keep_endpoint", False))
    table_name, store_embeddings_flag, metadata = configure_table(
        data_base, sql_cfg, modality_name, model
    )
    num_objects = data_base.count_s3_objects(table_name)
    bucket_entry = ServerBucketEntry(
        bucket_alias,
        username,
        sql_username,
        data_base,
        data_base.db_name,
        table_name,
        model,
        store_embeddings_flag,
        modality_name,
        task,
        s3_connection,
        metadata,
        xp_name,
        num_objects,
        model.return_type,
        output_path_to_bucket,
        threading.RLock(),
        keep_endpoint,
    )
    return bucket_alias, path_to_bucket, num_objects, bucket_entry


def _configure_modality(
    user_cfg, xp, modality, s3_connection, bucket_location, data_base, buckets_cfg
) -> None:
    xp_name, username = xp["xp_name"], user_cfg["username"]
    buckets_cfg.add_config_file_bucket(
        make_path_to_bucket_string(xp_name, modality["s3"]["bucket_alias"], username)
    )
    bucket_alias, path_to_bucket, num_objects, bucket_entry = (
        _configure_modality_bucket(
            user_cfg,
            username,
            xp_name,
            xp["sql_username"],
            modality,
            s3_connection,
            bucket_location,
            data_base,
        )
    )
    buckets_cfg.store(path_to_bucket, bucket_entry)
    logger.info(f"\t\t\t==>Bucket alias: {bucket_alias} ({num_objects} objects)")


def _modality_error(username, xp_name, modality, exc) -> dict:
    """The entry of the modality errors for *exc*, which is being handled."""
    import traceback

    mod_name = modality.get("modality_name") or modality.get("modality", "?")
    logger.info(
        f"\t\t\tWARNING: Failed to configure modality '{mod_name}' "
        f"in experience '{xp_name}': {exc}"
    )
    traceback.print_exc()
    return {
        "username": username,
        "xp_name": xp_name,
        "modality": mod_name,
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "refused": isinstance(exc, ConfigRefused),
    }


def configure_user(
    user_cfg, server_cfg: ServerCfg, modality_errors: list | None = None
):
    fullname = user_cfg["fullname"]
    username = user_cfg["username"]

    server_cfg.user_config_map[username] = user_cfg["config_file_path"]
    buckets_cfg = server_cfg.buckets_cfg

    logger.info(
        f"###################### Configuring {fullname} ({username})######################"
    )

    user_s3_configuration_file = _resolve_s3cfg_path(user_cfg)
    s3_connection, bucket_location = connect_to_s3(user_s3_configuration_file)

    for xp in user_cfg["experiences"]:
        xp_name = xp["xp_name"]
        logger.info(f"\t==> Experience: {xp_name}")
        try:
            data_base, _db_name = create_db(xp["sql_username"], xp_name, username)
        except ConfigRefused as exc:
            _note(modality_errors, refused_experience(username, xp_name, exc))
            continue
        for modality in xp["modalities"]:
            try:
                _configure_modality(
                    user_cfg, xp, modality, s3_connection, bucket_location, data_base, buckets_cfg
                )
            except Exception as e:
                _note(modality_errors, _modality_error(username, xp_name, modality, e))


def _provisioned_buckets(user_cfg) -> list[str]:
    """Every input and output bucket the user's config file names."""
    buckets = []
    for xp in user_cfg.get("experiences", []):
        for modality in xp.get("modalities", []):
            names = (xp["xp_name"], modality["s3"]["bucket_alias"], user_cfg["username"])
            buckets.append(make_path_to_bucket_string(*names))
            if modality["s3"].get("need_output_bucket", False):
                buckets.append(make_path_to_bucket_string(*names, output=True))
    return buckets


def _remove_each(what, remove, names) -> list[str]:
    """``remove(name)`` for each of *names*; one that fails is logged and does
    not stop the others. What was not removed, one line each."""
    left = []
    for name in names:
        try:
            remove(name)
        except Exception as e:
            left.append(f"{what} '{name}': {e}")
            logger.info(f"  Warning: failed to remove {left[-1]}")
    return left


def _drop_databases(db_names, sql_usernames) -> list[str]:
    """Drop the databases, then the roles that owned them; what is left."""
    from umrs.server.sql import drop_db, drop_db_user

    left = _remove_each("database", drop_db, db_names)
    return left + _remove_each("DB user", drop_db_user, sql_usernames)


def _experience_databases(user_cfg, other_users) -> tuple[list[str], list[str]]:
    """The databases of the experiences of *user_cfg* by the names PostgreSQL
    keeps, and one line for each that is not certainly the user's: a long name
    that another config file of *other_users* names too once it is cut."""
    in_use = long_names_in_use([user_cfg, *other_users])
    names, left = [], []
    for name in sorted(database_names(user_cfg)):
        if too_long(name) and name not in in_use:
            left.append(f"database '{stored_name(name)}': another config file names it")
        else:
            names.append(stored_name(name))
    return names, left


def _experience_roles(user_cfg, other_users) -> set[str]:
    """The roles of the experiences of *user_cfg* that no other user's
    experience uses."""
    roles = {xp["sql_username"] for xp in user_cfg.get("experiences", [])}
    for other in other_users:
        roles -= {xp.get("sql_username") for xp in other.get("experiences", [])}
    return roles


def _forget_api_buckets(username: str) -> list[str]:
    """Remove what ``bucket_pipeline`` keeps for the user's API buckets: the
    settings first, or a server that starts now would make the rest again."""
    from umrs.server.bucket_pipeline import owner_role
    from umrs.shared.storage.user_buckets import get_user_bucket_store

    left = _remove_each(
        "API bucket settings of",
        lambda owner: get_user_bucket_store().clear_pipelines(owner=owner),
        [username],
    )
    role = owner_role(username)
    return left + _drop_databases([create_db_name(role, API_BUCKETS_XP)], [role])


def _remove_from_object_store(username, bucket_names, admin_s3_configuration_file):
    """Remove S3 buckets and the object-store identity through the configured
    backend adapter (ADR-055: MinIO via mc, SeaweedFS via its IAM API)."""
    from umrs.shared.storage.backends import get_backend

    admin_cfg_path = os.path.expanduser(admin_s3_configuration_file)
    if not os.path.isfile(admin_cfg_path):
        logger.info(
            f"  Warning: admin S3 config not found at '{admin_cfg_path}', skipping S3 cleanup."
        )
        return
    backend = get_backend()
    _remove_each("bucket", lambda b: backend.remove_bucket(b, admin_cfg_path), bucket_names)
    _remove_each(
        "object-store user", lambda u: backend.delete_user(u, admin_cfg_path), [username]
    )


def deprovision_user(user_cfg, admin_s3_configuration_file, other_users=()) -> list[str]:
    """Full teardown of a user's provisioned resources.

    Removes:
    - All S3 buckets (input + output) and their contents
    - PostgreSQL databases per experience
    - PostgreSQL roles per experience
    - The database, role and pipeline settings of their API buckets (not the
      buckets themselves)
    - Object-store identity and attached policies (backend adapter, ADR-055)
    - User S3 config file (~/.s3cfg_<username>)

    *other_users*: the config files of the other users. A role one of them uses
    stays. What is left of the databases and roles, one line each.
    """
    from umrs.shared.config import default_s3cfg_path

    username = user_cfg["username"]
    logger.info(
        f"######################\nDeprovisioning {username}\n######################"
    )

    databases, left = _experience_databases(user_cfg, other_users)
    left += _drop_databases(databases, _experience_roles(user_cfg, other_users))
    left += _forget_api_buckets(username)
    _remove_from_object_store(
        username, _provisioned_buckets(user_cfg), admin_s3_configuration_file
    )

    # Remove user S3 config file.
    user_s3_cfg = os.path.expanduser(
        user_cfg.get("s3_configuration_file", default_s3cfg_path(username))
    )
    if os.path.isfile(user_s3_cfg):
        os.remove(user_s3_cfg)
        logger.info(f"==> Removed S3 config file: {user_s3_cfg}")

    logger.info(f"==> Deprovisioning of '{username}' complete.")
    return left


__all__ = [
    "ServerCfg",
    "configure_user",
    "create_s3_sql_users",
    "deprovision_user",
    "is_client_configured",
    "reconcile_status_on_startup",
    "refused_experience",
]
