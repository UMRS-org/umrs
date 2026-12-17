from __future__ import annotations

import argparse
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import client_umrs
from client_umrs import _fmt_cell, _resolve_status_target, action_list_buckets, format_status_text
from umrs.client.control_commands import configure_status_parser
from umrs.server.provisioning import reconcile_status_on_startup
from umrs.shared.pretty_print import pretty_print_thread_status


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_pretty_print_thread_status_shows_snapshot_and_last_update():
    message = pretty_print_thread_status(
        {
            "startup": {
                "thread_id": "snapshot",
                "status": "Done",
                "updated_at": "2026-04-19T02:11:24Z",
                "work": [
                    {
                        "work_type": "PROCESS_OBJECTS",
                        "user": "alice",
                        "nb_objects": 2,
                        "modality_name": "text",
                        "bucket": "user1-textfiles",
                        "data_base": "pgvector_alice",
                        "table_name": "text_embeddings",
                    }
                ],
            }
        },
        running_only=False,
        print_output=False,
    )

    assert "snapshot" in message
    assert "Last Update" in message
    assert "2026-04-19" in message  # date part only, time converted to local


def test_format_status_text_shows_generated_and_last_update_timestamps():
    rendered = format_status_text(
        {
            "status": "ok",
            "client": "alice",
            "summary": {
                "generated_at": "2026-04-19T02:12:00Z",
                "last_updated_at": "2026-04-19T02:11:24Z",
                "summary": "Server status:\nall good",
            },
        },
        "PROCESS_OBJECTS",
    )

    assert "2026-04-19" in rendered  # timestamps present


def test_format_status_text_explains_missing_reload_status():
    rendered = format_status_text(
        {
            "status": "error",
            "message": "No status for 'RELOAD'",
        },
        "RELOAD",
    )

    assert "Reload is synchronous" in rendered
    assert "status all" in rendered
    assert "bucket list" in rendered


def test_fmt_cell_pads_before_applying_style(monkeypatch):
    monkeypatch.setattr(client_umrs, "_use_color", lambda: True)

    rendered = _fmt_cell("Alias", 20, style=client_umrs._bold)

    assert _strip_ansi(rendered) == f"{'Alias':20s}"


def test_action_list_buckets_keeps_header_columns_aligned_with_color(monkeypatch):
    monkeypatch.setattr(client_umrs, "_use_color", lambda: True)
    bucket_cfg = {
        "test1-text": SimpleNamespace(
            username="test1",
            xp_name="default",
            modality_name="text",
            task="embedding",
            path_to_bucket="test1.default.test1-text",
        )
    }

    rendered = action_list_buckets(bucket_cfg, "test1", "text")
    lines = [_strip_ansi(line) for line in rendered.splitlines()]

    assert lines[1] == "  " + "  ".join(
        [
            f"{'Experience':10s}",
            f"{'Alias':10s}",
            f"{'Modality':8s}",
            f"{'Task':9s}",
            "Path",
        ]
    )
    assert lines[3] == "  " + "  ".join(
        [
            f"{'default':10s}",
            f"{'test1-text':10s}",
            f"{'text':8s}",
            f"{'embedding':9s}",
            "test1.default.test1-text",
        ]
    )


def test_resolve_status_target_supports_all_flag_alias():
    parser = argparse.ArgumentParser()
    configure_status_parser(parser)

    args = parser.parse_args(["--all"])

    assert _resolve_status_target(args) == "all"


def test_resolve_status_target_rejects_all_flag_with_specific_key():
    parser = argparse.ArgumentParser()
    configure_status_parser(parser)

    args = parser.parse_args(["--all", "check"])

    try:
        _resolve_status_target(args)
    except ValueError as exc:
        assert "either '--all' or a specific status key" in str(exc)
    else:
        raise AssertionError("Expected ValueError for conflicting status selectors")


def test_reconcile_status_on_startup_records_snapshot_status():
    active_threads = MagicMock()
    active_threads._json_safe_thread_status.side_effect = lambda data: [
        {
            "thread_id": data["startup"]["thread_id"],
            "status": data["startup"]["status"],
            "updated_at": data["startup"]["updated_at"],
            "work": data["startup"]["work"],
        }
    ]
    buckets_cfg = {
        "user1-textfiles": SimpleNamespace(
            s3_username="alice",
            db_name="pgvector_alice",
            table_name="text_embeddings",
            modality_name="text",
            num_objects=3,
        )
    }

    reconcile_status_on_startup(active_threads, buckets_cfg)

    # One entry, under the key the processing threads use (no uppercase twin).
    assert active_threads.record_status.call_count == 1
    first_call = active_threads.record_status.call_args_list[0]
    assert first_call.args[0] == "alice"
    assert first_call.args[1] == "PROCESS_OBJECTS"
    assert first_call.args[2]["data"][0]["work"][0]["work_type"] == "PROCESS_OBJECTS"
    assert first_call.args[2]["data"][0]["work"][0]["status"] == "Done"  # 3 objects
    payload = first_call.args[2]
    assert payload["data"][0]["thread_id"] == "snapshot"
    assert payload["last_updated_at"] == payload["data"][0]["updated_at"]


def test_reconcile_status_on_startup_marks_empty_buckets_idle():
    active_threads = MagicMock()
    active_threads._json_safe_thread_status.side_effect = lambda data: [data["startup"]]
    entry = {"db_name": "db", "table_name": "t", "modality_name": "text"}
    buckets_cfg = {
        "full": SimpleNamespace(s3_username="alice", num_objects=3, **entry),
        "empty": SimpleNamespace(s3_username="alice", num_objects=0, **entry),
    }
    reconcile_status_on_startup(active_threads, buckets_cfg)
    works = active_threads.record_status.call_args.args[2]["data"][0]["work"]
    assert {w["bucket"]: w["status"] for w in works} == {"full": "Done", "empty": "Idle"}


def test_format_status_text_lists_the_tasks_next_to_the_threads():
    payload = {
        "status": "ok",
        "client": "alice",
        "summaries": {"PROCESS_OBJECTS": {"summary": "Server is idle"}},
        "tasks": [
            {"id": 8333, "client_id": "alice", "cmd": "PROCESS_OBJECTS",
             "status": "Running", "submitted_at": "2026-12-12 16:12:21.727588+01:00",
             "updated_at": "2026-12-12 16:12:21.958313+01:00"},
        ],
    }
    rendered = format_status_text(payload, "all")
    assert "[Tasks]" in rendered
    row = next(line for line in rendered.splitlines() if "8333" in line)
    assert "PROCESS_OBJECTS" in row and "Running" in row
    assert "2026-12-12 16:12:21" in row and ".727588" not in row


def test_format_status_text_says_when_the_task_list_is_a_part():
    task = {"id": 8333, "cmd": "PROCESS_OBJECTS", "status": "Running"}
    base = {"status": "ok", "client": "alice", "summaries": {}, "tasks": [task]}
    part = format_status_text({**base, "tasks_total": 4310}, "all")
    assert "[Tasks (1 of 4310: the newest, and those in progress)]" in part
    assert "[Tasks]" in format_status_text({**base, "tasks_total": 1}, "all")
    assert "[Tasks]" in format_status_text(base, "all")  # a server that sends no total


def test_format_status_text_task_list_empty_or_absent():
    base = {"status": "ok", "client": "alice", "summaries": {}}
    assert "No task" in format_status_text({**base, "tasks": []}, "all")
    assert "[Tasks]" not in format_status_text(base, "all")


def test_format_status_all_text_shows_the_task_counters_of_this_run():
    from client_umrs import format_status_all_text

    parsed = {
        "status": "ok",
        "clients": {
            "alice": {"summaries": {}, "task_counts": {"PROCESS_OBJECTS": {"Completed": 99}},
                      "run_task_counts": {
                          "PROCESS_OBJECTS": {"Completed": 2, "Running": 1, "Launched": 3}}},
            "bob": {"summaries": {}, "run_task_counts": {
                "PROCESS_OBJECTS": {"Completed": 1}, "KNN": {"Error": 1}}},
        },
    }
    lines = format_status_all_text(parsed).splitlines()
    # All clients first (this run only, not the history), lifecycle order.
    assert lines[1] == (
        "Tasks since server start: KNN Error 1 | "
        "PROCESS_OBJECTS Launched 3, Running 1, Completed 3"
    )
    assert "  Tasks since server start: PROCESS_OBJECTS Launched 3, Running 1, Completed 2" in lines
    assert "  Tasks since server start: KNN Error 1 | PROCESS_OBJECTS Completed 1" in lines
    assert not any("99" in line for line in lines)


def test_format_status_all_text_names_a_client_without_thread_table():
    from client_umrs import format_status_all_text

    text = format_status_all_text({"status": "ok", "clients": {
        "user4": {"summaries": {}, "run_task_counts": {}}}})
    lines = text.splitlines()
    i = next(n for n, line in enumerate(lines) if "user4" in line)
    assert lines[i + 1] == "  Tasks since server start: none"


def test_format_status_all_text_without_counters_has_no_task_line():
    from client_umrs import format_status_all_text

    text = format_status_all_text({"status": "ok", "clients": {"alice": {"summaries": {}}}})
    assert "Tasks" not in text
