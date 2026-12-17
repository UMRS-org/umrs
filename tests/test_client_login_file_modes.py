from __future__ import annotations

import builtins
import io
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import client_umrs
import pytest
from umrs.shared.connection_profiles import get_profile_path


class _WriteObserver:
    def __init__(self, stream, path, modes, fail=False):
        self.stream = stream
        self.path = path
        self.modes = modes
        self.fail = fail

    def write(self, data):
        self.modes[self.path].append(stat.S_IMODE(os.fstat(self.stream.fileno()).st_mode))
        if self.fail:
            self.stream.write(data[:1])
            raise OSError("injected write failure")
        return self.stream.write(data)

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        return self.stream.__exit__(_exc_type, _exc_value, _traceback)


@contextmanager
def _umask(mode):
    previous = os.umask(mode)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.fixture
def login_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path / "umrs"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    profile_path = get_profile_path("test-profile")
    return profile_path, profile_path.with_suffix(".token")


def _login_args() -> SimpleNamespace:
    return SimpleNamespace(host="test-host", port=5555, mode="direct", profile_name="test-profile")


def _path_for_open(file) -> Path | None:
    if isinstance(file, (str, os.PathLike)):
        return Path(file).resolve()
    return None


def _observe_writes(monkeypatch, profile_path: Path, token_path: Path, fail_token=False):
    modes = {profile_path: [], token_path: []}
    descriptors = {}
    real_open = builtins.open
    real_io_open = io.open
    real_os_open = os.open
    real_fdopen = os.fdopen

    def wrap(stream, path):
        if path not in modes:
            return stream
        return _WriteObserver(stream, path, modes, fail_token and path == token_path)

    def open_observer(file, *args, **kwargs):
        stream = real_open(file, *args, **kwargs)
        return wrap(stream, _path_for_open(file))

    def io_open_observer(file, *args, **kwargs):
        stream = real_io_open(file, *args, **kwargs)
        return wrap(stream, _path_for_open(file))

    def os_open_observer(path, flags, mode=0o777, **kwargs):
        fd = real_os_open(path, flags, mode, **kwargs)
        resolved = _path_for_open(path)
        if resolved in modes:
            descriptors[fd] = resolved
        return fd

    def fdopen_observer(fd, *args, **kwargs):
        stream = real_fdopen(fd, *args, **kwargs)
        return wrap(stream, descriptors.get(fd))

    monkeypatch.setattr(builtins, "open", open_observer)
    monkeypatch.setattr(io, "open", io_open_observer)
    monkeypatch.setattr(os, "open", os_open_observer)
    monkeypatch.setattr(os, "fdopen", fdopen_observer)
    return modes


def _write_login_profile() -> None:
    client_umrs._write_login_profile(_login_args(), "synthetic-token", None, "test-user")


def _seed_existing_files(profile_path: Path, token_path: Path, existing: bool) -> None:
    if not existing:
        return
    profile_path.parent.mkdir(parents=True)
    profile_path.write_text("old profile", encoding="utf-8")
    token_path.write_text("old token", encoding="utf-8")
    profile_path.chmod(0o644)
    token_path.chmod(0o644)


@pytest.mark.parametrize("existing", [False, True])
def test_login_files_are_private_at_write_time(login_paths, monkeypatch, existing):
    profile_path, token_path = login_paths
    _seed_existing_files(profile_path, token_path, existing)

    with _umask(0):
        modes = _observe_writes(monkeypatch, profile_path, token_path)
        _write_login_profile()

    assert modes[profile_path]
    assert modes[token_path]
    assert all(mode == 0o600 for writes in modes.values() for mode in writes)
    assert stat.S_IMODE(profile_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert token_path.read_text(encoding="utf-8") == "synthetic-token\n"


def test_failed_token_write_leaves_no_readable_partial(login_paths, monkeypatch):
    profile_path, token_path = login_paths
    with _umask(0):
        modes = _observe_writes(monkeypatch, profile_path, token_path, fail_token=True)
        with pytest.raises(OSError, match="injected write failure"):
            _write_login_profile()

    assert modes[token_path]
    assert all(mode == 0o600 for mode in modes[token_path])
    assert not token_path.exists() or stat.S_IMODE(token_path.stat().st_mode) == 0o600
