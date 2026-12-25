"""A stored s3cfg holds the user's storage keys: only its owner reads it."""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

import pytest

from umrs.shared.storage import user_s3cfg


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_a_file_of_an_earlier_release_is_closed_when_it_is_written(tmp_path: Path) -> None:
    path = tmp_path / "s3cfg_alice"
    path.write_text("old")
    path.chmod(0o644)
    user_s3cfg.write_user_s3cfg(str(path), "new")
    assert (path.read_text(), _mode(path)) == ("new", 0o600)


def test_the_mirror_copy_is_closed_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "user_files" / "s3cfg_alice"
    path.parent.mkdir()
    path.write_text("old")
    path.chmod(0o644)
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path))
    user_s3cfg.mirror_to_user_files("alice", "new")
    assert (path.read_text(), _mode(path)) == ("new", 0o600)


def test_a_file_of_another_user_is_still_written_and_named_in_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(_fd: int, _mode: int) -> None:
        raise PermissionError

    monkeypatch.setattr(os, "fchmod", refuse)
    path = tmp_path / "s3cfg_alice"
    with caplog.at_level(logging.WARNING):
        user_s3cfg.write_user_s3cfg(str(path), "new")
    assert path.read_text() == "new"
    assert str(path) in caplog.text
