"""Startup logging (plan U1 A7; port of upstream 0033b525 and 68077fec).

* ``resolve_site_config_path`` returns the site.yaml ``load_site_config``
  would read, in the same order: explicit path, ``UMRS_SITE_CONFIG``,
  ``./site.yaml``, then the resolved UMRS config dir.
* The server logs the ZMQ bind host, port, data-port range and auth type at
  startup, and the site config path it resolved, never key material.
* ``--batch-size`` (UMRS-org/umrs#168): default 64, 0 = no limit, a valid
  ``UMRS_INFERENCE_BATCH_SIZE`` wins, and the value in use is logged.
"""

from __future__ import annotations

import argparse
import logging
import os
import types

import pytest
from umrs.orchestrator.site_config import (
    load_site_config,
    reset_site_config,
    resolve_site_config_path,
)

MINIMAL_YAML = "name: {name}\n"


@pytest.fixture(autouse=True)
def _isolated_search_paths(tmp_path, monkeypatch):
    """No env path, an empty cwd and an empty config dir by default."""
    monkeypatch.delenv("UMRS_SITE_CONFIG", raising=False)
    monkeypatch.delenv("UMRS_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    reset_site_config()
    yield
    reset_site_config()


def _site(path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MINIMAL_YAML.format(name=name))
    return path


class TestResolveSiteConfigPath:
    def test_none_when_nothing_found(self):
        assert resolve_site_config_path() is None

    def test_missing_explicit_path_is_none(self, tmp_path):
        _site(tmp_path / "cwd" / "site.yaml", "cwd-site")
        assert resolve_site_config_path(str(tmp_path / "nope.yaml")) is None

    def test_explicit_path_wins(self, tmp_path, monkeypatch):
        explicit = _site(tmp_path / "explicit.yaml", "explicit")
        env = _site(tmp_path / "env.yaml", "env")
        monkeypatch.setenv("UMRS_SITE_CONFIG", str(env))
        assert resolve_site_config_path(str(explicit)) == str(explicit)
        assert load_site_config(str(explicit)).name == "explicit"

    def test_env_before_cwd(self, tmp_path, monkeypatch):
        env = _site(tmp_path / "env.yaml", "env")
        _site(tmp_path / "cwd" / "site.yaml", "cwd-site")
        monkeypatch.setenv("UMRS_SITE_CONFIG", str(env))
        assert resolve_site_config_path() == str(env)
        assert load_site_config().name == "env"

    def test_cwd_before_config_dir(self, tmp_path):
        cwd_site = _site(tmp_path / "cwd" / "site.yaml", "cwd-site")
        _site(tmp_path / "xdg" / "umrs" / "site.yaml", "dir-site")
        assert resolve_site_config_path() == str(cwd_site)
        assert load_site_config().name == "cwd-site"

    def test_config_dir_last(self, tmp_path):
        dir_site = _site(tmp_path / "xdg" / "umrs" / "site.yaml", "dir-site")
        assert resolve_site_config_path() == str(dir_site.resolve())
        assert load_site_config().name == "dir-site"

    def test_env_pointing_at_missing_file_falls_through(self, tmp_path, monkeypatch):
        monkeypatch.setenv("UMRS_SITE_CONFIG", str(tmp_path / "gone.yaml"))
        cwd_site = _site(tmp_path / "cwd" / "site.yaml", "cwd-site")
        assert resolve_site_config_path() == str(cwd_site)

    def test_load_raises_when_none_found(self):
        with pytest.raises(FileNotFoundError):
            load_site_config()


SECRET = "S3CR3T-curve-key-material-must-not-leak"


@pytest.fixture
def server_umrs():
    return pytest.importorskip("server_umrs")


@pytest.fixture
def curve_env(monkeypatch):
    monkeypatch.setenv("UMRS_ZMQ_AUTH_TYPE", "Curve")
    for name in (
        "UMRS_ZMQ_CURVE_SERVER_PUBLIC_KEY",
        "UMRS_ZMQ_CURVE_SERVER_SECRET_KEY",
        "UMRS_ZMQ_CURVE_CLIENT_SECRET_KEY",
    ):
        monkeypatch.setenv(name, SECRET)


class TestStartupLogLines:
    @pytest.mark.usefixtures("curve_env")
    def test_bind_line_has_host_port_range_and_auth_type(self, server_umrs, caplog):
        mq = types.SimpleNamespace(tunnel_mode=False, port=5555)
        with caplog.at_level(logging.INFO, logger="server_umrs"):
            server_umrs._log_zmq_bind(mq)
        text = caplog.text
        assert "*:5555" in text
        assert f"data ports {server_umrs.DATA_PORT_RANGE.label}" in text
        assert "auth=curve" in text
        assert SECRET not in text

    def test_bind_line_tunnel_mode_is_loopback_and_default_auth(
        self, server_umrs, monkeypatch, caplog
    ):
        monkeypatch.delenv("UMRS_ZMQ_AUTH_TYPE", raising=False)
        mq = types.SimpleNamespace(tunnel_mode=True, port=6000)
        with caplog.at_level(logging.INFO, logger="server_umrs"):
            server_umrs._log_zmq_bind(mq)
        assert "127.0.0.1:6000" in caplog.text
        assert "auth=none" in caplog.text

    def test_site_config_line_names_resolved_file(
        self, server_umrs, tmp_path, monkeypatch, caplog
    ):
        site = _site(tmp_path / "env.yaml", "env")
        monkeypatch.setenv("UMRS_SITE_CONFIG", str(site))
        with caplog.at_level(logging.INFO, logger="server_umrs"):
            server_umrs._log_site_config_path()
        assert f"Site config file: {site}" in caplog.text

    def test_site_config_line_when_none_found(self, server_umrs, caplog):
        with caplog.at_level(logging.INFO, logger="server_umrs"):
            server_umrs._log_site_config_path()
        assert "none found (environment variables only)" in caplog.text


BATCH_ENV = "UMRS_INFERENCE_BATCH_SIZE"


def _batch_parser(server_umrs):
    parser = argparse.ArgumentParser(prog="umrs-server")
    server_umrs._add_batch_size_argument(parser)
    return parser


class TestBatchSizeOption:
    def test_default_is_64(self, server_umrs):
        assert _batch_parser(server_umrs).parse_args([]).batch_size == 64

    @pytest.mark.parametrize(("raw", "expected"), [("32", 32), ("0", 0)])
    def test_accepts_non_negative_integers(self, server_umrs, raw, expected):
        args = _batch_parser(server_umrs).parse_args(["--batch-size", raw])
        assert args.batch_size == expected

    @pytest.mark.parametrize("raw", ["-1", "2.5", "many"])
    def test_rejects_other_values(self, server_umrs, raw, capsys):
        with pytest.raises(SystemExit) as exit_info:
            _batch_parser(server_umrs).parse_args([f"--batch-size={raw}"])
        assert exit_info.value.code == 2
        assert "is not an integer >= 0" in capsys.readouterr().err

    def test_completion_parser_knows_the_option(self):
        from umrs.server.main import _build_completion_parser

        args = _build_completion_parser().parse_args(["--batch-size", "8"])
        assert args.batch_size == "8"


class TestBatchSizeResolution:
    """Environment, then ``--batch-size``; the result is published and logged."""

    @pytest.mark.parametrize(
        ("env", "cli", "expected"),
        [
            (None, 64, 64),
            (None, 32, 32),
            (None, 0, 0),
            ("7", 32, 7),
            ("0", 32, 0),
            ("", 32, 32),
            ("   ", 32, 32),
            ("abc", 32, 32),
            ("-3", 32, 32),
        ],
    )
    def test_precedence(self, server_umrs, monkeypatch, caplog, env, cli, expected):
        from umrs.inference.embeddings import inference_batch_size

        monkeypatch.delenv(BATCH_ENV, raising=False)
        if env is not None:
            monkeypatch.setenv(BATCH_ENV, env)
        with caplog.at_level(logging.INFO, logger="server_umrs"):
            assert server_umrs._apply_inference_batch_size(cli) == expected
        # Later readers (the embedding path) see the same value.
        assert os.environ[BATCH_ENV] == str(expected)
        assert inference_batch_size() == expected
        assert f"Inference batch_size={expected} (0 = no limit)" in caplog.text

    @pytest.mark.usefixtures("curve_env")
    def test_startup_line_has_no_key_material(self, server_umrs, monkeypatch, caplog):
        monkeypatch.setenv(BATCH_ENV, "16")
        with caplog.at_level(logging.INFO):
            server_umrs._apply_inference_batch_size(64)
        assert "Inference batch_size=16" in caplog.text
        assert SECRET not in caplog.text
