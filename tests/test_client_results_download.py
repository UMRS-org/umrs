"""Workflow result and manifest downloads, through ``main()``."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import client_umrs
import pytest
from tests.client_gateway_support import BUCKET, RUN, TOKEN, running_gateway
from umrs.client import errors, session
from umrs.client.manifest_download import download_manifest_outputs
from umrs.client.transport import GatewayTransport, TransportConfig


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


def _manifest_output(key, *, storage="object_store"):
    return {
        "bucket": f"{BUCKET}-output",
        "key": key,
        "storage": storage,
        "role": "final",
        "step": "count",
        "partial": False,
    }


def _manifest_page(outputs, *, next_cursor=None, status="succeeded", partial=False):
    return {
        "schema_version": 1,
        "kind": "workflow_run",
        "execution_id": RUN,
        "status": status,
        "partial": partial,
        "outputs": outputs,
        "outputs_total": len(outputs),
        "next_cursor": next_cursor,
    }


def _manifest_pages(gateway, pages):
    """Serve native manifest pages through the same authenticated gateway."""
    seen = []

    @gateway.app.get("/umrs/workflows/executions/{execution_id}/manifest")
    def read_manifest(execution_id: str, limit: int = 100, cursor: str | None = None):
        assert execution_id == RUN
        seen.append((limit, cursor))
        return pages[cursor]

    return seen


def test_workflow_manifest_download_saves_declared_outputs(umrs, gateway, tmp_path):
    _finished_run(gateway)
    pages = _manifest_pages(
        gateway,
        {
            None: _manifest_page(
                [_manifest_output("runs/wf-1/counts.csv")], next_cursor="page 2"
            ),
            "page 2": _manifest_page([_manifest_output("runs/wf-1/plots/hist.txt")]),
        },
    )
    gateway.requests.clear()
    destination = tmp_path / "manifest-out"

    code, out, _err = umrs.command(
        "workflow", "manifest", RUN, "--download", str(destination), "--limit", "1"
    )

    assert code == 0
    assert pages == [(1, None), (1, "page 2")]
    assert (destination / "runs/wf-1/counts.csv").read_bytes() == b"a,1\n"
    assert (destination / "runs/wf-1/plots/hist.txt").read_bytes() == b"###"
    assert "Downloaded 2 manifest output(s)" in out
    assert gateway.count("GET", "/manifest") == 2
    assert gateway.count("GET", "/files/download/") == 2
    assert gateway.count("GET", "/files/list") == 0


def test_workflow_manifest_download_verifies_declared_sha256(umrs, gateway, tmp_path):
    body = b"bytes covered by the manifest digest\n"
    output = _manifest_output("report.txt")
    output["checksum"] = {
        "algorithm": "sha256",
        "value": hashlib.sha256(body).hexdigest(),
        "state": "verified",
    }
    _finished_run(gateway)
    gateway.store.objects[(f"{BUCKET}-output", "report.txt")] = body
    _manifest_pages(gateway, {None: _manifest_page([output])})
    gateway.requests.clear()
    destination = tmp_path / "verified"

    code, out, _err = umrs.command(
        "--output", "json", "workflow", "manifest", RUN, "--download", str(destination)
    )

    assert code == 0, out
    assert json.loads(out)["files"] == [str(destination / "report.txt")]
    assert (destination / "report.txt").read_bytes() == body
    assert gateway.count("GET", "/manifest") == 1
    assert gateway.count("GET", "/files/download/") == 1


def test_workflow_manifest_download_rejects_corrupt_declared_sha256(gateway, tmp_path):
    output = _manifest_output("report.txt")
    output["checksum"] = {
        "algorithm": "sha256",
        "value": hashlib.sha256(b"the declared bytes").hexdigest(),
        "state": "verified",
    }
    _finished_run(gateway)
    gateway.store.objects[(f"{BUCKET}-output", "report.txt")] = b"corrupt bytes\n"
    manifest = _manifest_page([output])
    transport = GatewayTransport(TransportConfig(gateway.url, TOKEN))
    destination = tmp_path / "corrupt"

    with pytest.raises(errors.UMRSError) as raised:
        download_manifest_outputs(transport, manifest, destination)

    assert raised.value.code == "download_integrity"
    assert "SHA-256" in raised.value.message
    assert not (destination / "report.txt").exists()
    assert list(destination.rglob("*.part")) == []
    assert gateway.count("GET", "/files/download/") == 1


def test_workflow_manifest_download_json_lists_saved_paths(umrs, gateway, tmp_path):
    _finished_run(gateway)
    _manifest_pages(
        gateway,
        {None: _manifest_page([_manifest_output("runs/wf-1/counts.csv")])},
    )
    destination = tmp_path / "json-manifest"

    code, out, _err = umrs.command(
        "--output", "json", "workflow", "manifest", RUN, "--download", str(destination)
    )

    reply = json.loads(out)
    assert code == 0, out
    saved = destination / "runs" / "wf-1" / "counts.csv"
    assert reply["files"] == [str(saved)]
    assert saved.read_bytes() == b"a,1\n"


def test_workflow_manifest_download_refusal_has_no_zeromq_fallback(umrs, gateway, tmp_path):
    _finished_run(gateway)
    gateway.refusals.append(("GET", f"/executions/{RUN}/manifest", 403))
    destination = tmp_path / "refused"

    code, out, _err = umrs.command(
        "workflow", "manifest", RUN, "--download", str(destination)
    )

    assert code == 1
    assert "403" in out
    assert gateway.count("GET", "/manifest") == 1
    assert gateway.count("GET", "/files/download/") == 0
    assert not destination.exists()


def _rejected_manifest(case):
    if case == "unfinished":
        return _manifest_page(
            [_manifest_output("runs/wf-1/counts.csv")], status="running", partial=True
        )
    if case == "unsupported":
        return _manifest_page(
            [
                _manifest_output("runs/wf-1/counts.csv"),
                _manifest_output("runs/wf-1/record.txt", storage="run_record"),
            ]
        )
    if case == "unsafe":
        return _manifest_page(
            [_manifest_output("runs/wf-1/counts.csv"), _manifest_output("../escape.txt")]
        )
    return _manifest_page([_manifest_output("same.txt"), _manifest_output("./same.txt")])


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [
        ("unfinished", "manifest_unfinished"),
        ("unsupported", "unsupported_storage"),
        ("unsafe", "unsafe_path"),
        ("collision", "unsafe_path"),
    ],
)
def test_workflow_manifest_download_rejects_before_writing(
    umrs, gateway, tmp_path, case, expected_code
):
    _finished_run(gateway)
    _manifest_pages(gateway, {None: _rejected_manifest(case)})
    gateway.requests.clear()
    destination = tmp_path / "rejected"

    code, out, _err = umrs.command(
        "--output", "json", "workflow", "manifest", RUN, "--download", str(destination)
    )

    reply = json.loads(out)
    assert code == 1
    assert reply["status"] == "error"
    assert reply["code"] == expected_code
    assert gateway.count("GET", "/files/download/") == 0
    assert not destination.exists()
    assert not (tmp_path / "escape.txt").exists()
