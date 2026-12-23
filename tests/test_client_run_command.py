"""``umrs workflow run NAME --data PATH --download DIR``, through ``main()``."""

from __future__ import annotations

import json
from types import SimpleNamespace

import client_umrs
import pytest
from tests.client_gateway_support import BUCKET, RUN, TOKEN, running_gateway
from umrs.client import errors, run_command, session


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

    return SimpleNamespace(command=command, connection=connection)


@pytest.fixture
def texts(tmp_path):
    folder = tmp_path / "texts"
    folder.mkdir()
    (folder / "a.txt").write_text("one two", encoding="utf-8")
    return folder


def test_one_command_sends_runs_and_downloads(umrs, gateway, texts, tmp_path):
    out_folder = tmp_path / "out"

    code, out, err = umrs.command(
        "workflow", "run", "count-words",
        "--data", str(texts), "--download", str(out_folder), "--params", '{"top": 5}',
    )  # fmt: skip

    assert code == 0
    assert gateway.started == [{"top": 5, "bucket": BUCKET}]
    assert gateway.store.keys(BUCKET) == ["texts/a.txt"]
    assert (out_folder / "counts.csv").read_bytes() == b"a,1\n"
    for part in (RUN, "succeeded", BUCKET, "2 downloaded"):
        assert part in out
    assert f"run {RUN}: started" in err


def test_json_output_is_one_object(umrs, texts, tmp_path):
    code, out, _err = umrs.command(
        "--output", "json", "workflow", "run", "count-words",
        "--data", f"texts/={texts}", "--download", str(tmp_path / "out"),
    )  # fmt: skip

    reply = json.loads(out)
    assert code == 0
    assert (reply["status"], reply["execution_id"], reply["bucket"]) == ("ok", RUN, BUCKET)
    assert reply["execution"]["status"] == "succeeded"
    assert len(reply["files"]) == 2


def test_a_failed_run_ends_with_code_1_and_names_the_run(umrs, gateway, texts):
    gateway.states = ["failed"]
    gateway.error = "no memory"

    code, out, _err = umrs.command(
        "--output", "json", "workflow", "run", "count-words", "--data", str(texts)
    )

    reply = json.loads(out)
    assert code == 1
    assert (reply["code"], reply["execution_id"]) == ("run_failed", RUN)
    assert "no memory" in reply["message"]


def test_older_files_are_a_plain_warning_line(umrs, gateway, texts):
    umrs.command("workflow", "run", "count-words", "--data", str(texts))
    (texts / "a.txt").rename(texts / "b.txt")
    gateway.states = ["succeeded"]

    code, _out, err = umrs.command("workflow", "run", "count-words", "--data", str(texts))

    assert code == 0
    assert f"warning: {BUCKET}/texts/ also holds 1 file(s)" in err
    assert "UserWarning" not in err


@pytest.mark.parametrize("url", [None, "http://site.example"])
def test_without_an_https_address_the_flags_are_refused(umrs, gateway, texts, url):
    umrs.connection.gateway_url = url

    code, out, _err = umrs.command("workflow", "run", "count-words", "--data", str(texts))

    assert code == 1
    assert "HTTPS" in out
    assert gateway.requests == []


@pytest.mark.parametrize(
    ("options", "environment"),
    [
        (["--server-ip", "127.0.0.2"], {}),
        (["--control-port", "6666"], {}),
        ([], {"UMRS_SERVER_HOST": "127.0.0.2"}),
        ([], {"UMRS_CONTROL_PORT": "6666"}),
    ],
)
def test_a_named_zeromq_server_is_refused_and_not_ignored(
    umrs, gateway, texts, monkeypatch, options, environment
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    code, out, _err = umrs.command(
        "--output", "json", *options, "workflow", "run", "count-words", "--data", str(texts)
    )

    reply = json.loads(out)
    assert (code, reply["code"]) == (1, "server_not_used")
    assert "--server-ip" in reply["message"]
    assert gateway.requests == []


def test_without_the_flags_the_command_only_starts_the_run(umrs, gateway):
    code, _out, _err = umrs.command("workflow", "run", "count-words")

    assert code == 0
    assert gateway.requests == [("POST", "/gw/workflows/count-words/trigger")]


@pytest.mark.parametrize("item", ["texts/=", ""])
def test_an_unset_shell_variable_does_not_send_the_current_folder(
    umrs, gateway, texts, monkeypatch, item
):
    monkeypatch.chdir(texts)

    code, out, _err = umrs.command("workflow", "run", "count-words", "--data", item)

    assert code == 1
    assert "is empty" in out
    assert gateway.store.objects == {}


def test_data_items(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a=b").write_text("x", encoding="utf-8")

    assert run_command.data_argument([]) is None
    assert run_command.data_argument(["x", "a=b", "in/=p", "in/=q=r"]) == {
        "": ["x", "a=b"],
        "in/": ["p", "q=r"],
    }
