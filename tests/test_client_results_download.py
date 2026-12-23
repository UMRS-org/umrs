"""``umrs workflow results ID --download DIR``, through ``main()``."""

from __future__ import annotations

import json
from types import SimpleNamespace

import client_umrs
import pytest
from tests.client_gateway_support import BUCKET, RUN, TOKEN, running_gateway
from umrs.client import errors, session


@pytest.fixture
def gateway(monkeypatch):
    clock = SimpleNamespace(sleep=lambda _seconds: None, monotonic=lambda: 0.0)
    monkeypatch.setattr(errors, "time", clock)
    monkeypatch.setattr(session, "time", clock)
    monkeypatch.setattr(session.Session, "_token_project", lambda _self: "demo")
    with running_gateway(monkeypatch) as running:
        yield running


@pytest.fixture
def umrs(gateway, monkeypatch, tmp_path, capsys):
    """Run one command line; opening a ZeroMQ queue fails the test."""
    monkeypatch.setenv("UMRS_JWT_TOKEN", TOKEN)
    for name in ("UMRS_SERVER_HOST", "UMRS_CONTROL_PORT"):
        monkeypatch.delenv(name, raising=False)
    connection = SimpleNamespace(
        gateway_url=gateway.url, profile_name="site", profile_path=str(tmp_path / "site.json")
    )
    config = SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kw: connection)
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kw: config)
    for name in ("MessageQueue", "_bootstrap_curve_session_or_exit"):
        monkeypatch.setattr(client_umrs, name, lambda *_a, **_kw: pytest.fail("ZeroMQ was opened"))

    def command(*argv):
        monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *argv])
        with pytest.raises(SystemExit) as stopped:
            client_umrs.main()
        shown = capsys.readouterr()
        return stopped.value.code, shown.out, shown.err

    return SimpleNamespace(command=command)


def _finished_run(gateway):
    session.connect(gateway_url=gateway.url, token=TOKEN).create_bucket("count-words")
    gateway.start({"bucket": BUCKET})
    gateway.states = ["succeeded"]


def test_results_download_uses_the_run_download_path(umrs, gateway, tmp_path):
    _finished_run(gateway)
    out_folder = tmp_path / "out"

    code, out, _err = umrs.command(
        "workflow", "results", RUN, "--download", str(out_folder)
    )

    assert code == 0
    assert (out_folder / "counts.csv").read_bytes() == b"a,1\n"
    assert (out_folder / "plots" / "hist.txt").read_bytes() == b"###"
    assert "2 downloaded" in out
    assert gateway.started == [{"bucket": BUCKET}]
    assert gateway.count("POST", "/trigger") == 0


def test_results_download_keeps_the_existing_overwrite_behavior(umrs, gateway, tmp_path):
    _finished_run(gateway)
    out_folder = tmp_path / "out"
    out_folder.mkdir()
    (out_folder / "counts.csv").write_bytes(b"old")

    code, _out, _err = umrs.command(
        "workflow", "results", RUN, "--download", str(out_folder)
    )

    assert code == 0
    assert (out_folder / "counts.csv").read_bytes() == b"a,1\n"


@pytest.mark.parametrize("state", ["running", "failed"])
def test_unfinished_or_failed_runs_write_nothing(umrs, gateway, tmp_path, state):
    _finished_run(gateway)
    gateway.states = [state]
    gateway.error = "step failed" if state == "failed" else None
    out_folder = tmp_path / "out"

    code, out, _err = umrs.command(
        "workflow", "results", RUN, "--download", str(out_folder)
    )

    assert code == 1
    assert state in out
    assert not out_folder.exists()
    assert gateway.count("GET", "/files/list") == 0


def test_a_missing_run_is_an_error_and_writes_nothing(umrs, gateway, tmp_path):
    gateway.refusals = [("GET", f"/executions/{RUN}", 404)]
    out_folder = tmp_path / "out"

    code, out, _err = umrs.command(
        "workflow", "results", RUN, "--download", str(out_folder)
    )

    assert code == 1
    assert "Rate limit exceeded" in out
    assert not out_folder.exists()
    assert gateway.count("GET", "/files/list") == 0


def test_without_download_the_results_command_is_unchanged(umrs, gateway):
    _finished_run(gateway)
    gateway.requests.clear()

    code, out, _err = umrs.command("workflow", "results", RUN)

    assert code == 0
    assert "Status: succeeded" in out
    assert "Results:" in out
    assert "Files:" not in out
    assert gateway.requests == [("GET", f"/gw/workflows/executions/{RUN}/results")]


def test_json_download_reports_the_downloaded_files(umrs, gateway, tmp_path):
    _finished_run(gateway)
    out_folder = tmp_path / "out"

    code, out, _err = umrs.command(
        "--output", "json", "workflow", "results", RUN, "--download", str(out_folder)
    )

    reply = json.loads(out)
    assert code == 0
    assert reply["execution_id"] == RUN
    assert reply["bucket"] is None
    assert len(reply["files"]) == 2
