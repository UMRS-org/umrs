"""The remote detection reads the config files of the path and runs none of it."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from umrs.api import models as models_api


class _LocalShell:
    """Runs the remote command in a local shell."""

    async def run_remote(self, command: str, *, timeout: int) -> SimpleNamespace:
        done = subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, timeout=timeout
        )
        return SimpleNamespace(
            ok=done.returncode == 0, stdout=done.stdout, stderr=done.stderr
        )


@pytest.mark.parametrize("name", ["plain", "with space", "$(touch ran)", '"; touch ran; "'])
async def test_the_path_is_data_for_the_remote_shell(tmp_path, monkeypatch, name):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "llama"}')
    monkeypatch.chdir(tmp_path)

    async def _manager():
        return _LocalShell()

    monkeypatch.setattr(models_api, "_get_ssh_control_manager", _manager)
    model = SimpleNamespace(name="demo", storage_ref=str(folder))

    detected = await models_api._detect_via_ssh(model)

    assert not (tmp_path / "ran").exists()
    assert detected is not None and detected.model_family == "llama"
