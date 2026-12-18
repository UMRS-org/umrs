"""Server maintenance operations: recompute, update, check, reload dispatch."""

import logging
import time
from typing import Any

from umrs.core.TaskCmdStatus import TaskCmd, TaskStatus
from umrs.server.bucket_pipeline import (
    add_stored_buckets,
    configuration_held,
    forget_buckets,
)
from umrs.server.config import database_service_roles
from umrs.server.old_databases import old_database_notices, present_databases
from umrs.server.provisioning import ServerCfg, configure_user, refused_experience
from umrs.server.sql import check_S3_object_status_in_db
from umrs.shared.config_identity import (
    database_names,
    experience_problems,
    stored_name,
)
from umrs.shared.pretty_print import (
    pretty_print_cfg,
    pretty_print_check,
    pretty_print_recompute,
)
from umrs.shared.sql_helpers import create_db_name
from umrs.shared.storage.s3 import list_s3_bucket, make_path_to_bucket_string

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Maintenance commands
# ---------------------------------------------------------------------------


def _index_objects(
    active_threads, entry, s3_objects, buckets_cfg, device, embedding_backend, key,
    force_recompute=False,
):
    """Index objects of one bucket in this thread: ``(ok, seconds)``. ``ok`` is
    False when one of them was not indexed."""
    from umrs.server.processing import process_s3_objects_batch

    if not s3_objects:
        return True, 0.0
    statuses: list[str] = []  # an unreadable object is reported, it does not raise
    start_time = time.perf_counter()
    process_s3_objects_batch(
        active_threads,
        [(entry.s3_username, s3_objects)],
        buckets_cfg,
        device,
        embedding_backend,
        key,
        client_callbacks={entry.s3_username: statuses.append},
        update_when_done=False,
        force_recompute=force_recompute,
    )
    return TaskStatus.ERROR not in statuses, round(time.perf_counter() - start_time, 3)


def _index_each_bucket(username, buckets_cfg, index_bucket):
    """Run ``index_bucket(path, entry) -> (ok, seconds, nb_objects, bytes)`` on
    every bucket of *username* (None: all users); the rows of the summary. A
    bucket that raises has failed, and the next ones are still indexed."""
    rows = {}
    for path_to_bucket, entry in buckets_cfg.items():
        if username is not None and username != entry.s3_username:
            continue
        with entry.reentrant_lock:
            try:
                ok, duration, nb_objects, size = index_bucket(path_to_bucket, entry)
            except Exception:
                logger.exception("bucket %s was not indexed", path_to_bucket)
                ok, duration, nb_objects, size = False, 0.0, "unknown", 0
        rows[path_to_bucket] = {
            "bucket_alias": entry.bucket_alias,
            "duration": duration,
            "nb_objects": nb_objects,
            "modality_name": entry.modality_name,
            "s3_username": entry.s3_username,
            "total_size_MB": round(size / (1024**2), 3),
            "model": entry.model,
            "status": "Done" if ok else "Error",
        }
    return rows


def _indexing_outcome(rows, update):
    """The stored status of RECOMPUTE and UPDATE: the table, and the buckets
    with objects that were not indexed."""
    outcome = {
        "summary": pretty_print_recompute(rows, update=update, print_output=False),
        "data": rows,
    }
    failed = sorted(path for path, row in rows.items() if row["status"] == "Error")
    if failed:
        outcome["error"] = (
            f"Objects were not indexed in {len(failed)} bucket(s): {', '.join(failed)}."
            " The server log gives the cause."
        )
        outcome["summary"] += f"\nError: {outcome['error']}\n"
    return outcome


def _finish_indexing(
    active_threads, username, buckets_cfg, key, rows, update, log_output,
    update_status_callback,
):
    """Store the outcome for the users concerned and end the task, in Error
    when one bucket failed."""
    outcome = _indexing_outcome(rows, update)
    if log_output:
        logger.info(outcome["summary"])

    if active_threads.is_worker_thread():
        active_threads.update_status_to_done()
        active_threads.record_status_for_users_by_key(
            _concerned_users(username, buckets_cfg), key
        )
        active_threads.remove_from_running_list()

    filter_outcome(active_threads, outcome, buckets_cfg, key, username=username)
    if update_status_callback:
        update_status_callback(
            TaskStatus.ERROR if "error" in outcome else TaskStatus.COMPLETED
        )


def recompute_all_objects(
    active_threads,
    username,
    buckets_cfg,
    device,
    embedding_backend,
    key,
    log_output=True,
    update_status_callback=None,
):
    if log_output:
        logger.info(
            "\n######################\n"
            "Recomputing all objects in all buckets\n"
            "######################\n"
        )

    if update_status_callback:
        update_status_callback(TaskStatus.RUNNING)

    def _recompute(path_to_bucket, entry):
        s3_objects, total_size, _ = list_s3_bucket(
            entry.s3_connection, path_to_bucket, raise_errors=True
        )
        ok, duration = _index_objects(
            active_threads, entry, s3_objects, buckets_cfg, device, embedding_backend,
            key, force_recompute=True,
        )
        return ok, duration, len(s3_objects), total_size

    rows = _index_each_bucket(username, buckets_cfg, _recompute)
    _finish_indexing(
        active_threads, username, buckets_cfg, key, rows, False, log_output,
        update_status_callback,
    )


def _objects_to_update(path_to_bucket, s3_objects, checksums, buckets_cfg, verbose):
    """The objects whose database row is missing or of another content."""
    status = check_S3_object_status_in_db(
        path_to_bucket, s3_objects, checksums, buckets_cfg
    )
    if verbose:
        for s3_object, row in zip(s3_objects, status, strict=True):
            logger.info(f"{s3_object}: {row['status']}")
    return [
        s3_object
        for s3_object, row in zip(s3_objects, status, strict=True)
        if row["status"] != "match"
    ]


def update_objects(
    active_threads,
    username,
    buckets_cfg,
    device,
    embedding_backend,
    key,
    verbose=False,
    log_output=True,
    update_status_callback=None,
):
    if log_output:
        logger.info(
            "\n######################\n"
            "Updating missing/mismatched objects in all buckets\n"
            "######################\n"
        )

    if update_status_callback:
        update_status_callback(TaskStatus.RUNNING)

    def _update(path_to_bucket, entry):
        s3_objects, total_size, checksums = list_s3_bucket(
            entry.s3_connection, path_to_bucket, raise_errors=True
        )
        outdated = _objects_to_update(
            path_to_bucket, s3_objects, checksums, buckets_cfg, verbose
        )
        ok, duration = _index_objects(
            active_threads, entry, outdated, buckets_cfg, device, embedding_backend, key
        )
        synced = f"{len(s3_objects) - len(outdated)}/{len(s3_objects)}"
        return ok, duration, synced, total_size

    rows = _index_each_bucket(username, buckets_cfg, _update)
    _finish_indexing(
        active_threads, username, buckets_cfg, key, rows, True, log_output,
        update_status_callback,
    )


def check_objects(
    active_threads,
    username,
    buckets_cfg,
    key,
    verbose=False,
    log_output=True,
    update_status_callback=None,
):
    if log_output:
        logger.info(
            "\n######################\n"
            "Checking all objects in all buckets\n"
            "######################\n"
        )

    if update_status_callback:
        update_status_callback(TaskStatus.RUNNING)

    def _check_bucket(path_to_bucket, entry):
        nb_not_found, nb_match, nb_mismatch, nb_error = 0, 0, 0, 0
        s3_objects, total_size, checksums = list_s3_bucket(
            entry.s3_connection, path_to_bucket, raise_errors=True
        )
        status = check_S3_object_status_in_db(
            path_to_bucket, s3_objects, checksums, buckets_cfg
        )
        for i, s3_object in enumerate(s3_objects):
            s = status[i]["status"]
            if verbose:
                logger.info(f"{s3_object}: {s}")
            if s == "match":
                nb_match += 1
            elif s == "mismatch":
                nb_mismatch += 1
            elif s == "not_found":
                nb_not_found += 1
            else:
                logger.info(f"Error: {status[i]['message']}")
                nb_error += 1
        return {
            "bucket_alias": entry.bucket_alias,
            "nb_objects": len(s3_objects),
            "modality_name": entry.modality_name,
            "s3_username": entry.s3_username,
            "total_size_MB": round(total_size / (1024**2), 3),
            "model": entry.model,
            "matches": nb_match,
            "Mismatches": nb_mismatch,
            "Not_found": nb_not_found,
            "Errors": nb_error,
        }

    def _outcome(check_dict, perform_update, failed):
        summary = pretty_print_check(check_dict, print_output=False)
        if log_output:
            logger.info(summary)
        if perform_update:
            note = (
                "\n⚠️ Warning: The database is not fully consistent with the "
                "objects stored in S3.\n→ To recompute and update the missing or "
                "mismatched entries, restart the server with the `--force-update` option."
            )
        else:
            note = (
                "\n ✅ No problem: The database is fully consistent with the "
                "objects stored in S3."
            )
        if log_output:
            logger.info(note)
        outcome = {
            "summary": summary + note,
            "data": check_dict,
            "requires_update": perform_update,
        }
        if failed:
            outcome["error"] = (
                f"Could not check {len(failed)} bucket(s): {', '.join(failed)}."
                " The server log gives the cause."
            )
            outcome["summary"] += f"\nError: {outcome['error']}\n"
        return outcome

    worker_closed = False

    def _close_worker():
        nonlocal worker_closed
        if worker_closed or not active_threads.is_worker_thread():
            return
        active_threads.update_status_to_done()
        active_threads.record_status_for_users_by_key(
            _concerned_users(username, buckets_cfg), key
        )
        active_threads.remove_from_running_list()
        worker_closed = True

    def _run():
        perform_update = False
        check_dict = {}
        failed = []
        failed_by_user = {}
        for path_to_bucket, entry in buckets_cfg.items():
            # skip none matching username
            if username is not None and username != entry.s3_username:
                continue
            try:
                row = _check_bucket(path_to_bucket, entry)
            except Exception:
                logger.exception("bucket %s was not checked", path_to_bucket)
                failed.append(path_to_bucket)
                failed_by_user.setdefault(entry.s3_username, []).append(path_to_bucket)
                check_dict[path_to_bucket] = {
                    "bucket_alias": entry.bucket_alias,
                    "nb_objects": 0,
                    "modality_name": entry.modality_name,
                    "s3_username": entry.s3_username,
                    "total_size_MB": 0,
                    "model": entry.model,
                    "matches": 0,
                    "Mismatches": 0,
                    "Not_found": 0,
                    "Errors": 1,
                    "status": TaskStatus.ERROR,
                }
                perform_update = True
                continue
            perform_update = perform_update or row["nb_objects"] != row["matches"]
            check_dict[path_to_bucket] = row

        _close_worker()
        outcome = _outcome(check_dict, perform_update, sorted(failed))
        if failed_by_user:
            def _record_status(user, status_key, filtered_outcome):
                user_failed = sorted(failed_by_user.get(user, ()))
                if user_failed:
                    filtered_outcome = dict(filtered_outcome)
                    filtered_outcome["error"] = (
                        f"Could not check {len(user_failed)} bucket(s): "
                        f"{', '.join(user_failed)}. The server log gives the cause."
                    )
                    filtered_outcome["summary"] += (
                        f"\nError: {filtered_outcome['error']}\n"
                    )
                active_threads.record_status(user, status_key, filtered_outcome)

            class _OutcomeRecorder:
                record_status = staticmethod(_record_status)

            status_recorder = _OutcomeRecorder()
        else:
            status_recorder = active_threads
        filter_outcome(status_recorder, outcome, buckets_cfg, key, username=username)
        return TaskStatus.ERROR if failed else TaskStatus.COMPLETED

    try:
        final_status = _run()
    except Exception:
        logger.exception("CHECK failed")
        final_status = TaskStatus.ERROR
    finally:
        _close_worker()
    if update_status_callback:
        update_status_callback(final_status)


# ---------------------------------------------------------------------------
# Outcome filtering (per-user scoping for STATUS replies)
# ---------------------------------------------------------------------------


def _concerned_users(username, buckets_cfg):
    """*username*, or for None every user with a bucket or an error in the
    config file."""
    if username is not None:
        return {username}
    users = {entry.s3_username for entry in buckets_cfg.values()}
    return users | {error["username"] for error in buckets_cfg.config_errors}


def filter_outcome(active_threads, outcome, buckets_cfg, key, username=None):
    """Store outcome in the status store, scoped to the requesting user.

    username=None (admin/bootstrap): store for every user in buckets_cfg.
    username set (regular user): store only for that user.
    """
    for user in _concerned_users(username, buckets_cfg):
        filtered_outcome = _filter_outcome_for_client(key, outcome, user, buckets_cfg)
        active_threads.record_status(user, key, filtered_outcome)


def _filter_dict_by_user(data_dict, client_id):
    """Return a shallow copy of *data_dict* entries belonging to *client_id*."""
    if not isinstance(data_dict, dict):
        return {}
    return {
        k: v
        for k, v in data_dict.items()
        if isinstance(v, dict) and v.get("s3_username") == client_id
    }


def _needs_update(entry) -> bool:
    """Whether one bucket of a CHECK has anything to index again."""
    mism, not_found, errs, matches, nb_objects = (
        int(entry.get(key, 0))
        for key in ("Mismatches", "Not_found", "Errors", "matches", "nb_objects")
    )
    return mism > 0 or not_found > 0 or errs > 0 or matches != nb_objects


def _check_outcome(outcome, client_id):
    full = outcome.get("data", {}) if isinstance(outcome, dict) else {}
    filtered = _filter_dict_by_user(full, client_id)
    return {
        "summary": pretty_print_check(filtered, print_output=False),
        "data": filtered,
        # scoped to this client's subset
        "requires_update": any(_needs_update(entry) for entry in filtered.values()),
    }


def _reload_outcome(client_id, buckets_cfg):
    """The live configuration of one user: their buckets, and what the server
    does not use of their config file."""
    store = buckets_cfg.build_dict_for_user(client_id)
    summary = pretty_print_cfg({"buckets_cfg": store}, print_output=False)
    return configuration_outcome(summary, buckets_cfg.errors_of(client_id))


def _filter_outcome_for_client(cmd, outcome, client_id, buckets_cfg):
    """Filter an operation outcome so it only contains information for *client_id*.

    For recompute/update/check: filter the 'data' dict by s3_username then
    rebuild the summary.
    For reload: build a per-user configuration summary from the current
    buckets_cfg.
    """
    try:
        if cmd in (TaskCmd.RECOMPUTE, TaskCmd.UPDATE):
            full = outcome.get("data", {}) if isinstance(outcome, dict) else {}
            filtered = _filter_dict_by_user(full, client_id)
            return _indexing_outcome(filtered, update=(cmd == TaskCmd.UPDATE))

        if cmd == TaskCmd.CHECK:
            return _check_outcome(outcome, client_id)

        if cmd == TaskCmd.RELOAD:
            return _reload_outcome(client_id, buckets_cfg)
    except Exception as e:
        # If filtering fails for any reason, fall back to original outcome
        logger.info(f"Warning: failed to filter outcome for client '{client_id}': {e}")
    return outcome


# ---------------------------------------------------------------------------
# Configuration reload and validation
# ---------------------------------------------------------------------------


def _buckets_named_by(xp, username) -> set[str]:
    """The input buckets of an experience of a user config file."""
    return {
        make_path_to_bucket_string(xp["xp_name"], m["s3"]["bucket_alias"], username)
        for m in xp.get("modalities", [])
    }


def _long_names_in_use(users) -> set[str]:
    """Database names over 63 bytes that no second user shares. PostgreSQL cuts
    them, the username first. They worked before ``experience_problems``
    refused them, so a config file on disk keeps one that is its own after the
    cut; ``create_db`` makes no new one."""
    names = [(name, user["username"]) for user in users for name in database_names(user)]
    owners: dict[str, set[str]] = {}
    for name, username in names:
        owners.setdefault(stored_name(name), set()).add(username)
    return {name for name, _ in names if len(owners[stored_name(name)]) == 1}


def drop_refused_experiences(users) -> list[dict[str, Any]]:
    """Take the experiences the server must not use (``experience_problems``)
    out of *users*; one error entry for each."""
    roles = database_service_roles()
    in_use = _long_names_in_use(users)
    errors = []
    for user in users:
        username, kept = user["username"], []
        for xp in user["experiences"]:
            problems = experience_problems(xp, username, roles, in_use)
            if problems:
                found = refused_experience(username, xp["xp_name"], "; ".join(problems))
                errors.append(found)
            else:
                kept.append(xp)
        user["experiences"] = kept
    return errors


def check_duplicated_database(
    users, errors: list[dict[str, Any]] | None = None
) -> frozenset[str]:
    """Quarantine experiences whose database name collides with another's.

    Each experience resolves to a Postgres database named
    ``create_db_name(sql_username, xp_name, username)``. Since the platform
    ``username`` is part of the name, two *different* users can safely reuse the
    same ``(xp_name, sql_username)`` pair — they get isolated databases. The only
    way two experiences now collide is when a *single* user lists the same
    ``(xp_name, sql_username)`` twice (a genuine config error).

    Historically any duplicate aborted startup via ``sys.exit`` — a single bad
    entry crash-looped the whole server and took the front offline for every
    user. Instead, keep the first claimant of each database name and skip
    (quarantine) any later colliding experience, logging a loud warning so the
    conflict is visible. The server stays up for everyone else.

    The ``users`` list is mutated in place: colliding experiences are dropped
    from the affected users' ``experiences`` lists so downstream provisioning
    never double-provisions a database.

    An experience with a name the server must not use is dropped first
    (``drop_refused_experiences``), with an entry in *errors*.

    Returns the buckets of the duplicates. A config file names them, so
    settings made through the API must not replace it
    (``BucketsCfg.config_file_buckets``). Those of a refused experience are
    left out: such a file must not turn off anybody's API bucket.
    """
    refused = drop_refused_experiences(users)
    if errors is not None:
        errors += refused
    database_owner: dict[str, str] = {}
    named: set[str] = set()
    for user in users:
        username = user["username"]
        kept_experiences = []
        for xp in user["experiences"]:
            sql_username = xp["sql_username"]
            xp_name = xp["xp_name"]
            db_name = stored_name(create_db_name(sql_username, xp_name, username))
            prior_owner = database_owner.get(db_name)
            if prior_owner is not None:
                logger.warning(
                    "Skipping experience '%s' for user '%s': database name '%s' "
                    "is already claimed by user '%s'. Experiences must map to "
                    "distinct databases — change xp_name or sql_username. "
                    "Booting without this experience.",
                    xp_name,
                    username,
                    db_name,
                    prior_owner,
                )
                named |= _buckets_named_by(xp, username)
                continue
            database_owner[db_name] = username
            kept_experiences.append(xp)
        user["experiences"] = kept_experiences
    return frozenset(named)


def _close_buckets_connections(buckets_cfg):
    """Close all active S3 connections in the current bucket config."""
    for entry in buckets_cfg.values():
        try:
            conn = entry.s3_connection
            if conn:
                conn.close()
        except Exception as e:
            logger.info(f"Warning: failed to close S3 connection during reload: {e}")


def _provision_all_users(
    new_users, new_admin_s3_cfg
) -> tuple[ServerCfg, list[dict[str, Any]]]:
    """Provision every user and return the new server config plus errors."""
    from umrs.server.provisioning import create_s3_sql_users

    new_server_cfg = ServerCfg()
    modality_errors: list[dict[str, Any]] = []
    for u in new_users:
        create_s3_sql_users(u, new_admin_s3_cfg, modality_errors)
        configure_user(u, new_server_cfg, modality_errors=modality_errors)
    return new_server_cfg, modality_errors


def format_modality_errors(modality_errors: list[dict[str, Any]]) -> str:
    """Format per-modality provisioning errors for display."""
    return "\n".join(
        f"- {e['username']}/{e['xp_name']}/{e['modality']}: {e['error']}"
        for e in modality_errors
    )


def configuration_outcome(
    summary: str, config_errors: list[dict[str, Any]]
) -> dict[str, Any]:
    """The outcome of a start or a reload. Only a failure makes it an error: a
    notice (an old database nobody owns) is in the summary alone."""
    failed = [e for e in config_errors if not e.get("notice")]
    notices = [e for e in config_errors if e.get("notice")]
    outcome: dict[str, Any] = {"summary": summary}
    if notices:
        outcome["summary"] += f"\n\n⚠️ Please note:\n{format_modality_errors(notices)}"
    if failed:
        error_lines = format_modality_errors(failed)
        outcome["summary"] += (
            f"\n\n❌ {len(failed)} modality(s) failed to provision:\n{error_lines}"
        )
        outcome |= {"error": error_lines, "modality_errors": failed}
    return outcome


def reload_configuration(configure_file, buckets_cfg, user_config_map, log_output=True):
    """Hot-reload server configuration from disk. Buckets configured through
    the API come back from their stored settings."""
    with configuration_held(buckets_cfg, -1):
        return _reload_configuration(
            configure_file, buckets_cfg, user_config_map, log_output
        )


def _reload_configuration(configure_file, buckets_cfg, user_config_map, log_output):
    from umrs.server.json_config import load_server_cfg_file

    if log_output:
        logger.info(
            "\n######################\n"
            "Reloading configuration...\n"
            "######################\n"
        )
    try:
        new_admin_s3_cfg, new_users, _ = load_server_cfg_file(configure_file)
        errors: list[dict[str, Any]] = []
        present = present_databases(new_users)
        duplicates = check_duplicated_database(new_users, errors)
        _close_buckets_connections(buckets_cfg)

        new_server_cfg, modality_errors = _provision_all_users(
            new_users, new_admin_s3_cfg
        )
        new_server_cfg.buckets_cfg.config_file_buckets |= duplicates
        errors += modality_errors
        errors += add_stored_buckets(new_server_cfg.buckets_cfg, live=buckets_cfg)
        errors += old_database_notices(new_users, present)
        new_server_cfg.buckets_cfg.config_errors = errors

        buckets_cfg.replace_cfg(new_server_cfg.buckets_cfg)
        user_config_map.clear()
        user_config_map.update(new_server_cfg.user_config_map)
        outcome = configuration_outcome(
            pretty_print_cfg(new_server_cfg, print_output=False),
            buckets_cfg.config_errors,
        )
        if log_output:
            logger.info(outcome["summary"])
            if "error" not in outcome:
                logger.info("\n✅ Reload complete.")
        return outcome
    except Exception as e:
        error_msg = f"\n❌ Reload failed: {e}"
        if log_output:
            logger.info(error_msg)
        return {"summary": error_msg, "error": str(e)}


# ---------------------------------------------------------------------------
# Maintenance command dispatcher
# ---------------------------------------------------------------------------


def handle_maintenance_command(
    active_threads,
    cmd,
    client_id,
    buckets_cfg,
    device,
    embedding_backend,
    configure_file,
    user_config_map,
    key,
    update_status_callback=None,
):
    """Dispatch a maintenance command (RECOMPUTE / UPDATE / CHECK / RELOAD).

    Returns the thread ident for async commands, ``None`` for sync, or
    ``False`` when RELOAD encounters an error.
    """
    from umrs.server.config import ENABLE_PRETTY_PRINT

    if cmd == TaskCmd.RECOMPUTE:
        return active_threads.launch_recompute_all_objects(
            client_id,
            buckets_cfg,
            device,
            embedding_backend,
            key,
            log_output=ENABLE_PRETTY_PRINT,
            update_status_callback=update_status_callback,
        )

    elif cmd == TaskCmd.UPDATE:
        return active_threads.launch_update_objects(
            client_id,
            buckets_cfg,
            device,
            embedding_backend,
            key,
            verbose=False,
            log_output=ENABLE_PRETTY_PRINT,
            update_status_callback=update_status_callback,
        )
    elif cmd == TaskCmd.CHECK:
        return active_threads.launch_check_objects(
            client_id,
            buckets_cfg,
            key,
            verbose=False,
            log_output=ENABLE_PRETTY_PRINT,
            update_status_callback=update_status_callback,
        )
    elif cmd == TaskCmd.RELOAD:
        outcome = reload_configuration(
            configure_file,
            buckets_cfg,
            user_config_map,
            log_output=ENABLE_PRETTY_PRINT,
        )
        filter_outcome(active_threads, outcome, buckets_cfg, key)
        if "error" in outcome:
            return False  # Signal error to caller
        return None
    else:
        logger.info(
            f"====> Error: unknown command '{cmd}' returned by maintenance handler"
        )
        return None


# ---------------------------------------------------------------------------
# Bucket purge (server-side, uses admin S3 credentials)
# ---------------------------------------------------------------------------


def _purge_error(message: str) -> str:
    import json

    return json.dumps({"status": "error", "message": message})


def _purge_request(payload_str: str, client_id: str) -> list[str]:
    """The buckets a purge names; ``ValueError`` when one may not be purged."""
    import json

    from umrs.server.step_staging import bucket_purgeable_by

    try:
        payload = json.loads(payload_str) if payload_str else {}
    except Exception as exc:
        raise ValueError(f"Invalid payload: {exc}") from exc
    requested_buckets: list[str] = payload.get("buckets", [])
    if not requested_buckets:
        raise ValueError("No buckets specified")
    # Validate every requested bucket belongs to this user
    for bname in requested_buckets:
        if not bucket_purgeable_by(bname, client_id):
            logger.warning(
                "PURGE_BUCKETS denied: user=%s tried to delete bucket=%s (not theirs)",
                client_id,
                bname,
            )
            raise ValueError(
                f"Bucket '{bname}' does not belong to user '{client_id}'"
            )
    return requested_buckets


def _admin_s3_config_path(configure_file: str) -> str:
    """The admin S3 config (the mc alias); ``ValueError`` without one."""
    import os

    from umrs.shared.json_config import load_server_cfg_file

    try:
        admin_s3_cfg_file, _users, _cfg = load_server_cfg_file(configure_file)
    except Exception as exc:
        raise ValueError(f"Server config load failed: {exc}") from exc
    admin_cfg_path = os.path.expanduser(admin_s3_cfg_file)
    if not os.path.isfile(admin_cfg_path):
        raise ValueError("Admin S3 config not found on server")
    return admin_cfg_path


def _remove_buckets(buckets: list[str], admin_cfg_path: str):
    """``(deleted buckets, errors)``."""
    from umrs.shared.storage.backends import get_backend

    backend = get_backend()
    deleted = []
    errors = []
    for bname in buckets:
        try:
            backend.remove_bucket(bname, admin_cfg_path)
            deleted.append(bname)
        except Exception as exc:
            errors.append({"bucket": bname, "error": str(exc)})
    return deleted, errors


def _forget_purged(
    deleted: list[str], client_id: str, configure_file: str, buckets_cfg
) -> tuple[list[str], list[dict[str, str]]]:
    """Take the purged buckets out of the user config file and the stored API
    settings, so reload does not recreate them. ``(removed experiences,
    errors)``."""
    if not deleted:
        return [], []
    removed_experiences = []
    try:
        removed_experiences = _remove_purged_experiences_from_user_config(
            deleted,
            client_id,
            client_id.lower().replace("_", "-") + ".",
            configure_file,
        )
    except Exception as exc:
        logger.warning("Could not update user config after purge: %s", exc)
    try:
        forget_buckets(buckets_cfg, deleted)
    except Exception as exc:
        logger.warning("Pipeline settings kept after purge", exc_info=True)
        error = f"deleted, but its pipeline settings were kept; purge again: {exc}"
        return removed_experiences, [{"bucket": b, "error": error} for b in deleted]
    return removed_experiences, []


def handle_purge_buckets(
    cmd: str,
    client_id: str,
    payload_str: str,
    configure_file: str = "",
    buckets_cfg=None,
) -> str:
    """Delete user-owned extra S3 buckets via admin credentials.

       Security invariants:
         - Only the caller's own buckets can be deleted: the exact provisioned
           shape ``<username>.<xp>.<alias>[-output]`` with no other owner on
           record (``step_staging.bucket_purgeable_by``; a bare prefix let user
           ``first`` purge ``first.last``'s buckets — review 2026-10-04).
         - The client chooses which of its buckets are "extra"; the server
           does not exclude configured ones.
         - Admin credentials are used server-side; the user never sees them.

       A purged bucket also loses the pipeline settings made through the API,
       in the database and in *buckets_cfg*, the live configuration.

       Payload JSON:
           {"buckets": ["bucket-name-1", "bucket-name-2"]}

       Returns JSON: {"status": "ok"|"partial"|"error", "deleted": [...], "errors":
    [...]}
    """
    import json

    try:
        requested_buckets = _purge_request(payload_str, client_id)
        admin_cfg_path = _admin_s3_config_path(configure_file)
    except ValueError as exc:
        return _purge_error(str(exc))

    deleted, errors = _remove_buckets(requested_buckets, admin_cfg_path)
    removed_experiences, kept = _forget_purged(
        deleted, client_id, configure_file, buckets_cfg
    )
    errors += kept

    status = "ok" if not errors else ("partial" if deleted else "error")
    result = {"status": status, "deleted": deleted, "errors": errors}
    if removed_experiences:
        result["removed_experiences"] = removed_experiences
    return json.dumps(result)


def _remove_purged_experiences_from_user_config(
    deleted_buckets: list[str],
    client_id: str,
    username_prefix: str,
    configure_file: str,
) -> list[str]:
    """Remove experiences whose buckets were all purged from the user config.

    Returns the list of experience names that were removed.
    """
    import json as _json
    import os

    # Extract normalised xp_names from deleted bucket names.
    # Bucket format: <username_norm>.<xp_name_norm>.<alias>[-output]
    purged_xp_names: set[str] = set()
    for bname in deleted_buckets:
        rest = bname[len(username_prefix) :]  # already validated prefix
        parts = rest.split(".", 1)
        if len(parts) >= 2:
            purged_xp_names.add(parts[0])

    if not purged_xp_names:
        return []

    # Find the user's config file via server config
    from umrs.shared.json_config import load_server_cfg_file

    _admin_s3, users, _server_cfg = load_server_cfg_file(configure_file)
    user_cfg = None
    user_cfg_path = None
    for u in users:
        if u.get("username") == client_id:
            user_cfg = u
            user_cfg_path = u.get("config_file_path")
            break

    if not user_cfg or not user_cfg_path:
        return []

    experiences = user_cfg.get("experiences", [])
    kept = []
    removed_names = []
    for xp in experiences:
        xp_name = xp.get("xp_name", "")
        # Normalise the same way as bucket names
        xp_norm = xp_name.strip().lower().replace(" ", "-").replace("_", "-")
        if xp_norm in purged_xp_names:
            removed_names.append(xp_name)
        else:
            kept.append(xp)

    if not removed_names:
        return []

    # Re-read the raw file to preserve structure, then update experiences
    cfg_path = os.path.expanduser(user_cfg_path)
    with open(cfg_path, encoding="utf-8") as f:
        raw_cfg = _json.load(f)

    raw_cfg["experiences"] = [
        xp
        for xp in raw_cfg.get("experiences", [])
        if xp.get("xp_name", "").strip().lower().replace(" ", "-").replace("_", "-")
        not in purged_xp_names
    ]

    with open(cfg_path, "w", encoding="utf-8") as f:
        _json.dump(raw_cfg, f, indent=4, ensure_ascii=False)
        f.write("\n")

    logger.info(
        "Removed %d experience(s) from %s after purge: %s",
        len(removed_names),
        cfg_path,
        ", ".join(removed_names),
    )
    return removed_names
