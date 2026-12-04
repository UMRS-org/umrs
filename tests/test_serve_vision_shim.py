"""deploy/templates/serve-vision.slurm: the generic BentoML vision shim.

It carries no site value, refuses to launch when a vision input is missing,
and hands a complete job to the canonical mini-RiVault launcher. Every run
here uses a stub launcher, a stub podman and a PATH built from symlinks, so
nothing touches a real container runtime.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

UMRS = Path(__file__).resolve().parents[1]
SHIM = UMRS / "deploy" / "templates" / "serve-vision.slurm"
TOOLS = ("bash", "hostname", "sed", "grep", "readlink", "dirname", "getent", "cut", "id", "awk")
REQUIRED = {
    "BENTOML_VISION_IMAGE": "localhost/umrs-vision:test",
    "VISION_TARBALL": "/archive/umrs-vision.tar",
}
# Venue labels, logins, hosts and site storage roots (fixtures name none).
FLEET = re.compile(
    r"rccs|ai4s|bdrt|octopus|rikyu|hpbd|atom|nimbus|riken|r-ccs|mnagaso|rku\d|rkp\d"
    r"|/data1|/lvs0|/work/|/home/|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
    re.IGNORECASE,
)


def _tool_path(tmp_path: Path, *, podman: bool = True, python: bool = False) -> str:
    """A PATH holding only the tools the shim needs (plus the stubs asked for)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in TOOLS:
        found = shutil.which(tool)
        assert found, tool
        (bin_dir / tool).symlink_to(found)
    stubs = {"podman": "#!/bin/sh\nexit 0\n"} if podman else {}
    if python:
        stubs["python3"] = f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'
    for name, body in stubs.items():
        (bin_dir / name).write_text(body, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    return str(bin_dir)


def _layout(tmp_path: Path, site_yaml: str = "name: test\n") -> dict[str, str]:
    """An ops site dir with the shim, and a pinned code tree with a stub launcher."""
    ops = tmp_path / "ops" / "sites" / "test"
    ops.mkdir(parents=True)
    (ops / "site.yaml").write_text(site_yaml, encoding="utf-8")
    shutil.copyfile(SHIM, ops / SHIM.name)
    launcher = tmp_path / "code" / "src" / "umrs" / "mini-rivault-llm" / "serve-model.slurm"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(
        "#!/bin/bash\n"
        "printf 'launched profiles=%s\\n' \"${RIVAULT_PROFILES}\"\n"
        'printf \'launched image=%s sam3=%s\\n\' "${BENTOML_VISION_IMAGE}" "${SAM3_MODEL_PATH}"\n'
        "printf 'launched site=%s\\n' \"${UMRS_SITE_CONFIG}\"\n",
        encoding="utf-8",
    )
    weights = tmp_path / "weights" / "sam3"
    weights.mkdir(parents=True)
    return {
        "shim": str(ops / SHIM.name),
        "RIVAULT_WRAPPER_DIR": str(ops),
        "RIVAULT_DIR": str(launcher.parent),
        "SAM3_MODEL_PATH": str(weights),
        "HOME": str(tmp_path),
    }


def _run(path: str, layout: dict[str, str], env: dict[str, str]) -> subprocess.CompletedProcess:
    base = {k: v for k, v in layout.items() if k != "shim"}
    return subprocess.run(
        ["bash", layout["shim"]],
        env={"PATH": path, **base, **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_shim_text_names_no_site():
    text = SHIM.read_text(encoding="utf-8")
    assert FLEET.findall(text) == []


def test_shim_syntax():
    done = subprocess.run(["bash", "-n", str(SHIM)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_shim_shellcheck_clean():
    done = subprocess.run(["shellcheck", "-s", "bash", str(SHIM)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_shim_contract_header_and_exec():
    text = SHIM.read_text(encoding="utf-8")
    assert 'echo "Fully qualified name: $(hostname -f)"' in text  # launcher parses this
    assert "#SBATCH --signal=B:TERM@120" in text
    assert text.rstrip().endswith('exec bash --norc --noprofile ./serve-model.slurm "$@"')


def test_complete_job_reaches_the_launcher_vision_only(tmp_path):
    layout = _layout(tmp_path)
    done = _run(_tool_path(tmp_path), layout, REQUIRED)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "launched profiles=harness vision-bentoml\n" in done.stdout
    assert f"launched site={layout['RIVAULT_WRAPPER_DIR']}/site.yaml" in done.stdout


def test_hex_transported_values_are_decoded(tmp_path):
    layout = _layout(tmp_path)
    image = "localhost/umrs-vision:a b"
    env = {**REQUIRED, "BENTOML_VISION_IMAGE_HEX": image.encode().hex()}
    del env["BENTOML_VISION_IMAGE"]
    done = _run(_tool_path(tmp_path), layout, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"launched image={image} " in done.stdout


def test_explicit_profiles_win(tmp_path):
    layout = _layout(tmp_path)
    done = _run(_tool_path(tmp_path), layout, {**REQUIRED, "RIVAULT_PROFILES": "harness"})
    assert done.returncode == 0, done.stdout + done.stderr
    assert "launched profiles=harness\n" in done.stdout


def test_archive_dir_alone_is_an_image_source(tmp_path):
    layout = _layout(tmp_path)
    env = {**REQUIRED, "RIVAULT_IMAGE_ARCHIVE_DIR": "/archive"}
    del env["VISION_TARBALL"]
    done = _run(_tool_path(tmp_path), layout, env)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(
    "missing",
    ["BENTOML_VISION_IMAGE", "VISION_TARBALL", "SAM3_MODEL_PATH", "RIVAULT_DIR"],
)
def test_missing_input_fails_closed(tmp_path, missing):
    layout = _layout(tmp_path)
    env = dict(REQUIRED)
    env.pop(missing, None)
    layout.pop(missing, None)
    done = _run(_tool_path(tmp_path), layout, env)
    assert done.returncode == 1
    assert "launched" not in done.stdout
    assert "FATAL" in done.stderr and missing in done.stderr


def test_absent_weights_dir_fails_closed(tmp_path):
    layout = _layout(tmp_path)
    layout["SAM3_MODEL_PATH"] = str(tmp_path / "not-staged")
    done = _run(_tool_path(tmp_path), layout, REQUIRED)
    assert done.returncode == 1
    assert "launched" not in done.stdout
    assert "not a directory" in done.stderr


def test_missing_podman_fails_closed(tmp_path):
    layout = _layout(tmp_path)
    done = _run(_tool_path(tmp_path, podman=False), layout, REQUIRED)
    assert done.returncode == 1
    assert "launched" not in done.stdout
    assert "podman" in done.stderr


def test_missing_site_config_fails_closed(tmp_path):
    layout = _layout(tmp_path)
    os.remove(Path(layout["RIVAULT_WRAPPER_DIR"]) / "site.yaml")
    done = _run(_tool_path(tmp_path), layout, REQUIRED)
    assert done.returncode == 1
    assert "launched" not in done.stdout
    assert "no site config" in done.stderr


def test_site_config_fills_what_the_job_did_not_set(tmp_path):
    weights = tmp_path / "site-weights"
    weights.mkdir()
    site = (
        "name: test\n"
        "runtime:\n"
        "  vision_image: localhost/umrs-vision:site\n"
        "storage:\n"
        f"  sam3_model_path: {weights}\n"
        "  vision_tarball: /archive/umrs-vision.tar\n"
    )
    layout = _layout(tmp_path, site)
    del layout["SAM3_MODEL_PATH"]
    done = _run(_tool_path(tmp_path, python=True), layout, {})
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"launched image=localhost/umrs-vision:site sam3={weights}\n" in done.stdout
