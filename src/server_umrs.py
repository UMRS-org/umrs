#!/usr/bin/env python3

import argparse
import json
import logging
import os
import socket
import sys

from umrs.core.ephemeral_store import EphemeralStore

# Add the parent directory of this script (src) to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


import contextlib
import time
import traceback

import umrs.server.config as _server_config
from umrs.admin.daemon_signal import (
    consume_reload_request,
    install_reload_signal_handler,
    remove_pid_file,
    write_pid_file,
)
from umrs.config.venues import venue_map
from umrs.core.MessageQueue import DATA_PORT_RANGE, MessageQueue
from umrs.core.TaskCmdStatus import TaskCmd, TaskStatus
from umrs.core.TaskManager import TaskManager
from umrs.core.thread_pool import PoolConfig, ThreadPoolManager
from umrs.core.zmq_security import ZMQSecurityConfig
from umrs.inference.embedding_backend import LocalEmbeddingBackend
from umrs.orchestrator.site_config import resolve_site_config_path, this_site_name
from umrs.server.bucket_pipeline import add_stored_buckets
from umrs.server.commands import HandlerContext, build_registry
from umrs.server.commands.base import make_status_callback
from umrs.server.config import ENABLE_PRETTY_PRINT
from umrs.server.durable_job_runtime import (
    run_venue_lane_from_env,
    start_durable_job_runtime_from_env,
)
from umrs.server.file_handling import persist_uploaded_user_config
from umrs.server.job_tracking_handler import build_durable_job_backend_from_env
from umrs.server.json_config import load_server_cfg_file
from umrs.server.maintenance import (
    check_duplicated_database,
    check_objects,
    filter_outcome,
    format_modality_errors,
    recompute_all_objects,
    reload_configuration,
    update_objects,
)
from umrs.server.model_path_validator import enforce_model_paths
from umrs.server.model_registry_handler import (
    build_durable_model_backend_from_env,
)
from umrs.server.old_databases import log_old_databases, present_databases
from umrs.server.provisioning import (
    ServerCfg,
    configure_user,
    create_s3_sql_users,
    is_client_configured,
    reconcile_status_on_startup,
)
from umrs.server.sql import create_server_db_pool, create_umrs_server_db_user
from umrs.server.supervised_lane_runtime import SupervisedLaneRuntime
from umrs.server.venue_lane_supervisor import VenueLaneSupervisor
from umrs.shared.config import (
    get_default_json_server_file,
    get_default_tmp_subdir,
    get_default_umrs_cfg_dir,
    get_umrs_cfg_env_var_name,
)
from umrs.shared.pretty_print import pretty_print_cfg

_status_store_global = None
logger = logging.getLogger(__name__)


def configure_server_logging():
    """Route Python logger output into the server log stream."""
    level_name = os.getenv("UMRS_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    from umrs.server.structured_logging import TEXT_LOG_FORMAT

    logging.basicConfig(level=level, format=TEXT_LOG_FORMAT)


# --------------------------- Boot and hot-reload ----------------------------


def _init_session_curve_provider():
    """Create and register the shared session CURVE provider when enabled.

    No-op unless ``UMRS_ZMQ_AUTH_TYPE=session``. When session mode is active
    this installs a single process-wide :class:`SessionCredentialsProvider`
    (started, so its TTL sweep thread runs) that is shared by the ZMQ ZAP
    authenticators and the HTTP ``/umrs/zmq/session`` API. Idempotent.
    """
    try:
        from umrs.core.zmq_security import ZMQSecurityConfig

        if not ZMQSecurityConfig.from_env().is_session_mode:
            return

        from umrs.core.session_curve_provider import (
            SessionCredentialsProvider,
            get_shared_session_provider,
            set_shared_session_provider,
        )

        if get_shared_session_provider() is not None:
            return

        provider = SessionCredentialsProvider()
        provider.start()
        set_shared_session_provider(provider)
        # D-03: the UMRS account records are the key authority — sync the
        # long-lived account keys into the ZAP registry at boot (disabled
        # or revoked accounts never register; best-effort: a missing user
        # files dir leaves the registry session-only, never an error).
        try:
            from umrs.admin.user_store import UserStore

            store = UserStore()
            # D-03 live hook: the sweep re-reads the records every tick, so
            # CLI revocations/re-keys land without a reboot. ``store.list``
            # reads the account authority: the JSON files by default, the
            # venue's users rows under UMRS_USER_STORE_AUTHORITY=pg (U-2).
            # Attached before the first read, so an authority that does not
            # answer at boot is asked again at every tick.
            provider.attach_account_records_source(store.list)
            count = provider.sync_account_keys(store.list())
            logger.info(
                "D-03 account keystore sync: %d long-lived key(s) registered "
                "(live re-sync every sweep tick)",
                count,
            )
        except Exception as exc:  # noqa: BLE001 — boot must not die on keystore sync
            logger.warning("D-03 account keystore sync skipped: %s", exc)
        logger.info("Session CURVE provider initialized (UMRS_ZMQ_AUTH_TYPE=session)")
    except Exception:
        logger.exception("Failed to initialize session CURVE provider")
        raise


def _log_zmq_bind(control_mq):
    """Log where the control socket listens and which auth TYPE guards it.

    Only the auth type is logged; CURVE keys and session secrets never are.
    The bind host mirrors ``MessageQueue._initialize_control_queue``.
    """
    bind_host = "127.0.0.1" if control_mq.tunnel_mode else "*"
    auth_type = ZMQSecurityConfig.from_env().auth_type or "none"
    logger.info(
        "Subscribed to zeroMQ message queue on %s %s:%s (data ports %s, auth=%s)",
        socket.gethostname(),
        bind_host,
        control_mq.port,
        DATA_PORT_RANGE.label,
        auth_type,
    )


def _log_site_config_path():
    """Log which site.yaml this server resolves at startup (if any)."""
    path = resolve_site_config_path()
    logger.info(
        "Site config file: %s",
        path or "none found (environment variables only)",
    )


def _nonnegative_int(raw: str) -> int:
    """argparse type: an integer >= 0."""
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"{raw!r} is not an integer >= 0")
    return value


def _add_batch_size_argument(parser) -> None:
    """``--batch-size``: the default lives beside the knob it falls back for."""
    from umrs.inference.embeddings import BATCH_SIZE_ENV, DEFAULT_INFERENCE_BATCH_SIZE

    parser.add_argument(
        "--batch-size",
        type=_nonnegative_int,
        default=DEFAULT_INFERENCE_BATCH_SIZE,
        help=(
            "Max objects per local embedding forward pass; 0 = no limit. "
            f"{BATCH_SIZE_ENV}, when set to a valid value, takes precedence."
        ),
    )


def _apply_inference_batch_size(cli_value: int) -> int:
    """Resolve the batch size once (environment, then CLI), publish and log it.

    The resolved value is written back to the environment, the one place
    the embedding path reads it from, so every later reader agrees with
    this log line and an invalid value warns once, here.
    """
    from umrs.inference.embeddings import BATCH_SIZE_ENV, inference_batch_size

    batch_size = inference_batch_size(cli_value)
    os.environ[BATCH_SIZE_ENV] = str(batch_size)
    logger.info("Inference batch_size=%d (0 = no limit)", batch_size)
    return batch_size


def _configure_users_or_exit(users, server_cfg, control_mq, allow_modality_errors):
    """Configure every user; stop at the first one with a broken modality.

    ``configure_user`` records modality errors and carries on, which hot
    reload needs. At startup this would leave a server that looks ready but
    lacks modalities, so exit unless ``--allow-modality-errors`` is set. A
    refused name, role or table in a config file (``ConfigRefused``) never stops
    it: that costs only the experience. Returns all errors.
    """
    all_errors = []
    for user in users:
        found = []
        configure_user(user, server_cfg, modality_errors=found)
        all_errors += found
        errors = [e for e in found if not e.get("refused")]
        if not errors or allow_modality_errors:
            continue
        details = "\n".join(
            f"  - experience '{e['xp_name']}', modality '{e['modality']}': {e['error']}"
            for e in errors
        )
        control_mq.close()
        sys.exit(
            f"\nERROR: server not started, {len(errors)} modality error(s) "
            f"for user '{user['username']}':\n{details}\n"
            "Fix the error(s) above, or use --allow-modality-errors to start "
            "without these modalities."
        )
    return all_errors


def _print_config_errors(config_errors) -> None:
    """What the server does not use of the config files, where nobody misses it."""
    if config_errors:
        bar = "!" * 70
        print(f"\n{bar}\nCONFIGURATION: {len(config_errors)} problem(s)")
        print(f"{format_modality_errors(config_errors)}\n{bar}", flush=True)


def _print_task_table(task_manager) -> None:
    """Log the task table, only with ``--pretty-print``.

    The table costs two SQL queries and is asked for on the ZMQ control loop
    at every command: with a slow PostgreSQL this blocked the loop for
    seconds.
    """
    if ENABLE_PRETTY_PRINT:
        task_manager.tasks_status.pretty_print_tasks(limit=20)


def perform_initial_config(
    configure_file,
    status_store,
    skip_create_users=False,
    allow_modality_errors=False,
):
    if not os.path.exists(configure_file):
        sys.exit(f"Configuration file '{configure_file}' not found.")

    # U-2: UMRS_USER_STORE_AUTHORITY=pg exits here, before any socket is
    # bound, when the users rows cannot be read or differ from the user
    # files; unset or json does nothing.
    from umrs.admin.user_drift import enforce_user_store_authority_at_startup

    enforce_user_store_authority_at_startup()

    admin_s3_configuration_file, users, server_cfg = load_server_cfg_file(
        configure_file
    )
    config_errors = []
    present = present_databases(users)
    duplicates = check_duplicated_database(users, config_errors)
    print("Configuration loaded successfully.")

    # Task 10: model path boot check — fail fast if paths are inaccessible
    try:
        enforce_model_paths(require_at_least_one=False)
    except Exception:  # noqa: BLE001 — server loop must survive per-command failures
        logger.warning("Model path validation failed (non-fatal without config)")

    # Get the directory containing configure_file
    umrs_dir = os.path.dirname(configure_file)

    # Define the temp directory path inside that directory
    tmp_dir = os.path.join(umrs_dir, get_default_tmp_subdir())

    # Create the tmp_dir if it does not exist
    os.makedirs(tmp_dir, exist_ok=True)

    # Session-CURVE: when UMRS_ZMQ_AUTH_TYPE=session, create the process-wide
    # SessionCredentialsProvider BEFORE binding ZMQ sockets so both the ZAP
    # authenticator (control/data sockets) and the HTTP session API share one
    # in-memory registry. No-op in any other auth mode.
    _init_session_curve_provider()

    control_mq = MessageQueue(
        role="server",
        queue_type="control",
        timeout_ms=1000,
        tmp_dir=tmp_dir,
        status_store=status_store,
    )
    # Align MessageQueue debug with server pretty-print setting (off by default)
    try:
        control_mq.set_debug(ENABLE_PRETTY_PRINT)
    except Exception as e:  # noqa: BLE001 — server loop must survive per-command failures
        # Debug flag is optional; log but do not raise
        print(f"Warning: failed to set debug mode on control queue: {e}")
    _log_zmq_bind(control_mq)

    if not skip_create_users:
        for user in users:
            create_s3_sql_users(user, admin_s3_configuration_file, config_errors)

    server_cfg = ServerCfg()
    config_errors += _configure_users_or_exit(
        users, server_cfg, control_mq, allow_modality_errors
    )
    server_cfg.buckets_cfg.config_file_buckets |= duplicates
    config_errors += add_stored_buckets(server_cfg.buckets_cfg)
    log_old_databases(users, present)
    server_cfg.buckets_cfg.config_errors = config_errors
    _print_config_errors(config_errors)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"-->  Models will be run on device: {device}")

    embedding_backend = LocalEmbeddingBackend()
    print(
        "\n######################\nServer configuration done!\n######################\n"
    )

    return control_mq, server_cfg, device, embedding_backend


#########################        Main server loop        #########################
##################################################################################


def _reply_command_error(control_mq, payload, cmd, exc):
    """Best-effort JSON error reply after a per-command dispatch failure.

    Request/reply commands carry the ZMQ sender id as the last element of a
    3+ element payload tuple. Sending an error reply lets the client fail fast
    instead of blocking until its receive timeout. No-op (and never raises)
    for fire-and-forget commands that carry no sender id.
    """
    sender_id = (
        payload[-1] if isinstance(payload, tuple) and len(payload) >= 3 else None
    )
    if sender_id is None:
        return
    body = json.dumps(
        {
            "status": "error",
            "code": "SERVER_ERROR",
            "message": f"Server error handling '{cmd}': {exc}",
        }
    )
    with contextlib.suppress(Exception):
        control_mq.send_string(body, sender_id)


def _handle_maintenance_command(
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
    """Recovery-path maintenance dispatch (2026-09-23 repair: the definition
    was dropped in the SQLite→PostgreSQL task migration while its call site
    survived — RECOMPUTE/UPDATE/CHECK recovery NameError'd).

    Returns the launched thread ident; RELOAD is not a recovery command
    (the call site never passes it) and unknown commands refuse by name.
    """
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
    if cmd == TaskCmd.UPDATE:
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
    if cmd == TaskCmd.CHECK:
        return active_threads.launch_check_objects(
            client_id,
            buckets_cfg,
            key,
            verbose=False,
            log_output=ENABLE_PRETTY_PRINT,
            update_status_callback=update_status_callback,
        )
    raise ValueError(f"unknown maintenance command in recovery: {cmd!r}")


def server_event_loop(
    task_manager,
    control_mq,
    server_cfg,
    device,
    embedding_backend,
    configure_file,
    job_command_backend=None,
    model_command_backend=None,
    workflow_scheduler_active=False,
):
    buckets_cfg = server_cfg.buckets_cfg
    user_config_map = server_cfg.user_config_map
    status_store = control_mq.get_status_store()
    assert status_store is not None
    assert status_store == task_manager.active_threads.get_status_store()

    ctx = HandlerContext(
        task_manager=task_manager,
        control_mq=control_mq,
        server_cfg=server_cfg,
        device=device,
        embedding_backend=embedding_backend,
        configure_file=configure_file,
        job_command_backend=job_command_backend,
        model_command_backend=model_command_backend,
        workflow_scheduler_active=workflow_scheduler_active,
    )
    registry = build_registry()

    try:
        while True:
            print(
                "####### Waiting for new objects in the S3 bucket (Press CTRL+C to exit)... #######",
                flush=True,
            )
            _print_task_table(task_manager)

            # Honor SIGHUP-triggered hot reload from the offline admin CLI.
            if consume_reload_request():
                try:
                    outcome = reload_configuration(
                        configure_file,
                        buckets_cfg,
                        user_config_map,
                        log_output=ENABLE_PRETTY_PRINT,
                    )
                    filter_outcome(
                        task_manager.active_threads, outcome, buckets_cfg, TaskCmd.RELOAD
                    )
                    if "error" in outcome:
                        print(
                            f"Warning: SIGHUP reload reported errors: {outcome['error']}"
                        )
                    else:
                        print("SIGHUP reload complete.")
                except Exception as exc:  # noqa: BLE001 - best-effort reload
                    print(f"ERROR: SIGHUP reload raised: {exc}", flush=True)

            # Log pool metrics once per iteration
            try:
                metrics = task_manager.active_threads.pool.metrics()
                logger.debug(
                    "Pool: active=%d pending=%d (max %d/%d)",
                    metrics.active_count,
                    metrics.pending_count,
                    metrics.max_workers,
                    metrics.max_pending,
                )
            except Exception:  # noqa: BLE001, S110 — server loop must survive per-command failures
                pass

            try:
                result = control_mq.server_control_queue_loop()
            except Exception as e:  # noqa: BLE001 — server loop must survive per-command failures
                print(f"ERROR in control queue loop: {e}", flush=True)
                traceback.print_exc()
                continue
            if not result:
                continue
            cmd, payload = result

            # A single failing command (e.g. a database error while recording
            # the task) must NEVER crash the whole event loop — doing so would
            # drop every other user's session and force a full server restart.
            # Isolate create_task + dispatch: on failure, log it, reply to the
            # caller so it fails fast instead of blocking until its receive
            # timeout, and continue serving.
            try:
                registry.dispatch(cmd, payload, ctx)
            except Exception as cmd_exc:  # noqa: BLE001 - loop must survive
                print(f"ERROR handling command {cmd}: {cmd_exc}", flush=True)
                traceback.print_exc()
                _reply_command_error(control_mq, payload, cmd, cmd_exc)
                continue

            finished_threads_ident_list = (
                task_manager.active_threads.clean_finished_threads()
            )
            logger.debug("finished_threads=%s", finished_threads_ident_list)
            task_manager.update_status_by_threads_ident_list(
                finished_threads_ident_list, TaskStatus.COMPLETED
            )

            # The PROCESS_OBJECTS status of each user is written by the
            # processing threads themselves, not here: this loop used to
            # rewrite a second PROCESS_OBJECTS entry for every user after
            # every event, always empty ("Server is idle"), next to the real one.

    except KeyboardInterrupt:
        print("\nInterrupted by user. Waiting for running tasks to finish...")
        finished_threads_ident_list = task_manager.active_threads.waitall()
        task_manager.update_status_by_threads_ident_list(
            finished_threads_ident_list, TaskStatus.COMPLETED
        )
        task_manager.active_threads.close()
        task_manager.tasks_status.close()
        print("All tasks finished. Exiting now.")
        control_mq.close()
        sys.exit(0)
    except Exception as e:  # noqa: BLE001 — server loop must survive per-command failures
        print(f"\nFATAL: Unhandled exception in server event loop: {e}", flush=True)
        traceback.print_exc()
        try:
            task_manager.active_threads.close()
            task_manager.tasks_status.close()
            control_mq.close()
        except Exception as e:  # noqa: BLE001 — server loop must survive per-command failures
            print(f"Warning: error during shutdown cleanup: {e}")
        sys.exit(1)


def handle_maintenance_flags(
    task_manager,
    args,
    buckets_cfg,
    device,
    embedding_backend,
    configure_file,
    server_cfg,
):
    # do in this order
    if args.force_recompute:
        recompute_all_objects(
            task_manager.active_threads,
            None,
            buckets_cfg,
            device,
            embedding_backend,
            TaskCmd.RECOMPUTE,
            log_output=ENABLE_PRETTY_PRINT,
        )
    if args.force_update:
        update_objects(
            task_manager.active_threads,
            None,
            buckets_cfg,
            device,
            embedding_backend,
            TaskCmd.UPDATE,
            verbose=False,
            log_output=ENABLE_PRETTY_PRINT,
        )
    if args.check_objects:
        check_objects(
            task_manager.active_threads,
            None,
            buckets_cfg,
            TaskCmd.CHECK,
            verbose=False,
            log_output=ENABLE_PRETTY_PRINT,
        )
    if args.check_incomplete_command:
        _recover_incomplete_commands(
            task_manager, buckets_cfg, device, embedding_backend, configure_file, server_cfg
        )


# Interrupted commands that recovery resumes by running them again for the client.
_RECOVERED_BY_MAINTENANCE = (TaskCmd.RECOMPUTE, TaskCmd.UPDATE, TaskCmd.CHECK)


def _recovery_command(cmd):
    """The command that resumes an interrupted *cmd*. A PROCESS_OBJECTS
    payload holds only a count of objects (they are in S3): an UPDATE of its
    client indexes what is missing."""
    return TaskCmd.UPDATE if cmd == TaskCmd.PROCESS_OBJECTS else cmd


def _recover_incomplete_commands(
    task_manager, buckets_cfg, device, embedding_backend, configure_file, server_cfg
):
    """``--check-incomplete-command``: resume the tasks a stop of the server
    left uncompleted.

    RECOMPUTE, UPDATE and CHECK act on all the buckets of a client, whatever
    their payload: the interrupted tasks of one client that resume as the
    same command share one run of it (an upload cut in ten PROCESS_OBJECTS
    tasks is one UPDATE of the client, not ten scans of its buckets).
    """
    incomplete_commands = task_manager.tasks_status.list_incomplete_tasks(mark_override=True)
    maintenance: dict[tuple, list[int]] = {}  # (client, command) -> the tasks it resumes
    for (client_id, cmd, payload), info in incomplete_commands.items():
        task_id = int(info["id"])
        print(f"==> Recovering {cmd} for {client_id} with status: {info['status']}")
        update_status_func = make_status_callback(task_manager, task_id)

        if not is_client_configured(client_id, server_cfg):
            print(f"Client {client_id} is not configured. Skipping recovery.")
            update_status_func(TaskStatus.ERROR)
            continue

        cmd = _recovery_command(cmd)
        if cmd in _RECOVERED_BY_MAINTENANCE:
            maintenance.setdefault((client_id, cmd), []).append(task_id)
        elif cmd == TaskCmd.FILE:
            _recover_uploaded_files(
                json.loads(payload), client_id, configure_file, server_cfg.user_config_map
            )
            update_status_func(TaskStatus.COMPLETED)
        else:
            print(f"\tNothing to do for command of type {cmd}")

    for (client_id, cmd), task_ids in maintenance.items():
        _recover_maintenance(
            task_manager, cmd, client_id, task_ids, buckets_cfg, device,
            embedding_backend, configure_file, server_cfg.user_config_map,
        )


def _recover_maintenance(
    task_manager, cmd, client_id, task_ids, buckets_cfg, device, embedding_backend,
    configure_file, user_config_map,
):
    """One run of *cmd* for the client; every task of *task_ids* follows it."""

    def update_status_func(status):
        for task_id in task_ids:
            task_manager.tasks_status.update_status(task_id, status)

    thread_ident = _handle_maintenance_command(
        task_manager.active_threads,
        cmd,
        client_id,
        buckets_cfg,
        device,
        embedding_backend,
        configure_file,
        user_config_map,
        cmd,
        update_status_callback=update_status_func,
    )
    if thread_ident is None:
        update_status_func(TaskStatus.COMPLETED)
    else:
        # The thread table holds one task per thread; the others get their
        # statuses from the callback, as this one does.
        task_manager.associate_thread_with_task(thread_ident, task_ids[0])


def _recover_uploaded_files(files, client_id, configure_file, user_config_map):
    """Recovery of a FILE task: persist again the uploaded files still there,
    with the checks of the upload."""
    for file in files:
        if not os.path.exists(file):
            print(f"Trying to recover file: {file}, but it no longer exists. Skipping.")
            continue
        print(f"Recovering file: {file}")

        ok, uname, dest = persist_uploaded_user_config(
            file,
            configure_file,
            user_config_map,
            expected_username=client_id,
        )
        if ok:
            print(f"User config persisted for '{uname}' -> {dest}")
        else:
            print(
                f"Note: file '{file}' was not recognized as a valid user config or there was an identity mismatch; left in place."
            )


def check_umrs_config_directory():
    umrs_config_dir = os.getenv(get_umrs_cfg_env_var_name())

    if umrs_config_dir:
        if os.path.isdir(umrs_config_dir):
            return umrs_config_dir
        else:
            return None
    else:
        default_dir = get_default_umrs_cfg_dir()
        if os.path.isdir(default_dir):
            return default_dir
        else:
            return None


# ---------------------------------- CLI ------------------------------------


def _install_import_rule() -> None:
    """Load the rule for the destination of an import (``umrs.api.sources``
    installs it) before the job runtime starts: the HTTP sidecar loads it only
    later, or never. Without it the imports wait."""
    try:
        import umrs.api.sources  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - the server runs without imports
        print(f"Warning: source imports wait, their rule did not load: {exc}")


def _refuse_unknown_step_executor() -> None:
    """Exit with code 78 when the site names a step executor that does not exist.

    Called before the durable runtime starts: its scheduler dispatches queued
    workflow runs at once, and each would end as failed for good on the name.
    """
    from umrs.server.step_executor import StepExecutorNameError, step_executor_setting

    try:
        step_executor_setting()
    except StepExecutorNameError as exc:
        logger.critical("UMRS server refuses to start: %s", exc)
        raise SystemExit(os.EX_CONFIG) from exc


def _start_step_lane_reaper(booted_at: float, durable_job_runtime) -> None:
    """ADR-074 step lane: end the step jobs and workdirs that runs from before
    this boot left on the cluster, then sweep idle unused workdirs hourly.
    Started after the durable runtime, whose boot reconciler has settled
    which runs' durable jobs will run again."""
    try:
        from umrs.server.step_reaper import start_step_lane_reaper

        start_step_lane_reaper(
            booted_at=booted_at,
            durable_status=(
                durable_job_runtime.job_status if durable_job_runtime else None
            ),
        )
    except Exception as exc:  # noqa: BLE001 — boot must survive the reaper
        print(f"Warning: step lane reaper not started: {exc}")


def _resume_site_checkup() -> None:
    """ADR-141 site check-up: a round left running by a server that stopped is
    followed to its end (``umrs.api.site_capabilities.resume_round_at_boot``).
    A hook that does not load or that raises is logged: the boot goes on."""
    try:
        from umrs.api.site_capabilities import resume_round_at_boot

        resume_round_at_boot()
    except Exception:  # boot must survive the check-up round
        logger.warning("site check-up round not resumed", exc_info=True)


def _start_durable_runtime_or_supervised_lanes():
    """Select the existing runtime for one venue or supervised lanes for many."""
    venues = venue_map(this_site_name())
    if len(venues) <= 1:
        return start_durable_job_runtime_from_env()

    command_backend = build_durable_job_backend_from_env()
    if command_backend is None:
        # Returning None would let the sidecar lifespan create a parent
        # scheduler.  Multi-venue boot therefore fails before that lifespan.
        raise RuntimeError(
            "multi-venue boot requires a durable no-scheduler command backend"
        )
    try:
        supervisor = VenueLaneSupervisor(venues, run_venue_lane_from_env)
        runtime = SupervisedLaneRuntime(
            command_backend=command_backend,
            supervisor=supervisor,
        )
    except Exception:
        command_backend.close()
        raise
    runtime.start()
    return runtime


def _publish_pipeline_to_http(
    task_manager, server_cfg, device, embedding_backend, configure_file
) -> None:
    """Give the HTTPS bucket routes the live pipeline. Without this call they
    answer 503. ``control_mq`` stays None: HTTP threads must never touch a
    ZeroMQ socket."""
    try:
        from umrs.api.buckets import set_pipeline_context

        set_pipeline_context(
            HandlerContext(
                task_manager=task_manager,
                control_mq=None,
                server_cfg=server_cfg,
                device=device,
                embedding_backend=embedding_backend,
                configure_file=configure_file,
            )
        )
    except Exception as exc:  # noqa: BLE001 — the ZeroMQ server runs without its HTTPS routes
        print(f"Warning: could not publish the pipeline to HTTPS: {exc}")


def main():
    # Offline admin CLI: route `umrs-server admin ...` before any daemon
    # bootstrap so it works without a configured UMRS_CONFIG directory.
    if len(sys.argv) > 1 and sys.argv[1] == "admin":
        from umrs.cli.admin import main as admin_main

        return admin_main(sys.argv[2:])

    configure_server_logging()

    # The server owns its endpoint registry: UMRS_REGISTRY_READ_ONLY (umrs-rag
    # only) leaking in through the shared .env is dropped with an error.
    from umrs.orchestrator.registry_backend import drop_read_only_flag_in_owner

    drop_read_only_flag_in_owner()

    # D66-KEY: WEB_CONCURRENCY > 1 (the sidecar runs one worker) or
    # UMRS_REQUIRE_PLAN_KEY=1 without UMRS_SECRET_KEY exits; one worker warns.
    from umrs.workflow_plans import enforce_plan_key_at_startup

    enforce_plan_key_at_startup()
    _refuse_unknown_step_executor()

    # check if we have a correct configuration directory
    umrs_cfg_dir = check_umrs_config_directory()
    if umrs_cfg_dir:
        default_json_server_path = f"{umrs_cfg_dir}/{get_default_json_server_file()}"
    else:
        sys.exit(
            f"No valid UMRS configuration directory. The default directory is {get_default_umrs_cfg_dir()} or the value of the environment variable {get_umrs_cfg_env_var_name()}. Check it exists."
        )

    parser = argparse.ArgumentParser(
        description="UMRS server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--conf",
        required=(default_json_server_path is None),
        default=default_json_server_path,
        help=f"Config file path. The default directory is {get_default_umrs_cfg_dir()} or the value of the environment variable {get_umrs_cfg_env_var_name()}.",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Recompute all embeddings by scanning all S3 directories. Existing entries will be fully overwritten.",
    )
    parser.add_argument(
        "--force-update",
        action="store_true",
        help="Recompute embeddings only for missing or mismatched entries. Only those entries will be updated in the database.",
    )
    parser.add_argument(
        "--check-objects",
        action="store_true",
        help="Check all the buckets to see if the corresponding objects are stored in the database",
    )
    parser.add_argument(
        "--pretty-print",
        action="store_true",
        help="Enable server-side pretty-printed tables and summaries (default: off)",
    )
    parser.add_argument(
        "--check-incomplete-command",
        action="store_true",
        help="Force checking for incomplete commands after a crash (default: off)",
    )
    parser.add_argument(
        "--pool-max-workers",
        type=int,
        default=None,
        help="Max worker threads in the pool (default: UMRS_POOL_MAX_WORKERS or 16)",
    )
    parser.add_argument(
        "--pool-max-pending",
        type=int,
        default=None,
        help="Max pending tasks before rejecting requests (default: UMRS_POOL_MAX_PENDING or 64)",
    )
    parser.add_argument(
        "--skip-create-users",
        action="store_true",
        help="Disable S3 bucket/user provisioning checks to speed up server startup",
    )
    _add_batch_size_argument(parser)
    parser.add_argument(
        "--allow-modality-errors",
        action="store_true",
        help="Start even if some modalities cannot be configured (they are skipped). "
        "By default the server stops at the first user with such an error",
    )
    args = parser.parse_args()
    configure_file = args.conf

    global ENABLE_PRETTY_PRINT
    ENABLE_PRETTY_PRINT = args.pretty_print
    _server_config.ENABLE_PRETTY_PRINT = args.pretty_print

    print(f"Starting UMRS server with configuration file: {configure_file}")
    _log_site_config_path()
    _apply_inference_batch_size(args.batch_size)
    status_store = EphemeralStore(size_limit=500 * 1024 * 1024)

    print("Initialized status store")
    thread_dict = EphemeralStore(size_limit=500 * 1024 * 1024)

    print("Initialized thread dictionary")

    # Build thread pool with optional CLI overrides
    pool_kwargs = {}
    if args.pool_max_workers is not None:
        pool_kwargs["max_workers"] = args.pool_max_workers
    if args.pool_max_pending is not None:
        pool_kwargs["max_pending"] = args.pool_max_pending
    thread_pool = (
        ThreadPoolManager(PoolConfig(**pool_kwargs))
        if pool_kwargs
        else ThreadPoolManager()
    )

    create_umrs_server_db_user()
    # Task DB pool sized from the public pool metric (ejeannot pool-exhaustion
    # fix): workers + headroom for STATUS/control calls outside the pool.
    db_pool_size = thread_pool.metrics().max_workers + 15
    task_db_pool = create_server_db_pool(pool_size=db_pool_size)
    task_manager = TaskManager(
        status_store, thread_dict, task_db_pool, thread_pool=thread_pool, reset=False
    )

    print("Performing initial configuration...")
    control_mq, server_cfg, device, embedding_backend = perform_initial_config(
        configure_file,
        status_store,
        skip_create_users=args.skip_create_users,
        allow_modality_errors=args.allow_modality_errors,
    )
    # The control queue reads the tasks through the task manager: STATUS and
    # STATUS_ALL send each client's uncompleted tasks, and the data-queue
    # reaper keeps the queue of a client with tasks in progress. Without this
    # link they sent no task and the reaper checked none. The reads come from
    # UMRSTask's in-memory view: no SQL on the control loop.
    control_mq.task_manager = task_manager

    print("Initial configuration done.")
    reconcile_status_on_startup(task_manager.active_threads, server_cfg.buckets_cfg)

    # Staged step inputs are owner-checked against the provisioned buckets,
    # not the bucket name alone (ADR-074 D-5); before any run re-dispatches.
    from umrs.server.step_staging import register_bucket_registry

    register_bucket_registry(server_cfg.buckets_cfg)

    _install_import_rule()
    booted_at = time.time()
    durable_job_runtime = _start_durable_runtime_or_supervised_lanes()
    _start_step_lane_reaper(booted_at, durable_job_runtime)
    _resume_site_checkup()
    if durable_job_runtime is not None:
        job_command_backend = durable_job_runtime.command_backend
        print("Job commands using durable PostgreSQL backend with active scheduler.")
    else:
        job_command_backend = build_durable_job_backend_from_env()

    if job_command_backend is None:
        print("Job commands unavailable: durable PostgreSQL backend could not start.")
    elif durable_job_runtime is None:
        print("Job commands using durable PostgreSQL backend.")

    model_command_backend = build_durable_model_backend_from_env()
    if model_command_backend is None:
        print("Model commands using legacy JSON catalog fallback.")
    else:
        print("Model commands using durable PostgreSQL backend.")

    # Wire server state into the HTTP reload endpoint so that
    # ``POST /gw/ops/reload`` can re-read the config and re-provision
    # users.  Without this call the endpoint returns 503.
    try:
        from umrs.api.ops import set_reload_context

        set_reload_context(
            configure_file,
            server_cfg.buckets_cfg,
            getattr(server_cfg, "user_config_map", None),
        )
    except Exception as _ctx_exc:  # noqa: BLE001 — server loop must survive per-command failures
        print(f"Warning: could not set reload context: {_ctx_exc}")

    _publish_pipeline_to_http(
        task_manager, server_cfg, device, embedding_backend, configure_file
    )

    # Start HTTP sidecar so the Platform Gateway can proxy REST requests
    # back to this UMRS instance (port 8082 by default). The sidecar runs
    # in a daemon thread and respects UMRS_HTTP_SIDECAR_ENABLED env var.
    try:
        from umrs.server.http_sidecar import start_http_sidecar

        _sidecar_thread = start_http_sidecar()
        if _sidecar_thread is not None:
            print(f"HTTP sidecar started (thread={_sidecar_thread.name}).")
        else:
            print("HTTP sidecar disabled by configuration.")
    except Exception as _sc_exc:  # noqa: BLE001 — server loop must survive per-command failures
        print(f"Warning: HTTP sidecar failed to start: {_sc_exc}")

    handle_maintenance_flags(
        task_manager,
        args,
        server_cfg.buckets_cfg,
        device,
        embedding_backend,
        configure_file,
        server_cfg,
    )

    print("Entering main server event loop.")
    cfg_summary = pretty_print_cfg(server_cfg, print_output=ENABLE_PRETTY_PRINT)

    print(f"Server configuration summary:\n{cfg_summary}")
    task_manager.active_threads.record_status(
        "system", "config", {"summary": cfg_summary}
    )

    print("Server is ready to process tasks.")
    # Install SIGHUP handler and write a PID file so the offline admin CLI
    # can signal this process to hot-reload user records after mutations.
    try:
        install_reload_signal_handler()
    except (ValueError, OSError) as exc:
        # ValueError is raised if we are not on the main thread; OSError
        # covers platforms without SIGHUP. Admin-driven hot reload will be
        # unavailable in that case, which is acceptable.
        print(f"Warning: could not install SIGHUP handler: {exc}")
    pid_file_path = None
    try:
        pid_file_path = write_pid_file()
        print(f"PID file written: {pid_file_path}")
    except OSError as exc:
        print(f"Warning: could not write PID file: {exc}")
    try:
        server_event_loop(
            task_manager,
            control_mq,
            server_cfg,
            device,
            embedding_backend,
            configure_file,
            job_command_backend=job_command_backend,
            model_command_backend=model_command_backend,
            workflow_scheduler_active=durable_job_runtime is not None,
        )
    finally:
        if pid_file_path is not None:
            with contextlib.suppress(OSError):
                remove_pid_file(pid_file_path)
        if durable_job_runtime is not None:
            try:
                durable_job_runtime.shutdown()
            except Exception:
                logger.exception("Failed to shut down durable job runtime")
        elif job_command_backend is not None:
            try:
                job_command_backend.close()
            except Exception:
                logger.exception("Failed to close durable job command backend")
        if model_command_backend is not None:
            try:
                model_command_backend.close()
            except Exception:
                logger.exception("Failed to close durable model command backend")


if __name__ == "__main__":
    main()
