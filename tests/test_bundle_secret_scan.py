"""Upload-time secret barrier for workflow bundles (2026-12-04).

A bundle that carries a credential is refused before anything is stored,
in every project. The refusal names the file, the line and the kind and
never echoes the value. Only high-confidence shapes are refused: file
names that are a credential by convention and tokens with a fixed prefix.

Every token below is assembled at run time from a prefix and filler, so
this file holds no token-shaped literal itself.
"""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from umrs.api.workflows import router
from umrs.server import bundle_secret_scan as scan
from umrs.server.file_handling import upload_workflow_bundle

CODE = "x-platform-error-code"
HMAC_SECRET = "test-secret"

_PEM = "-----BEGIN " + "OPENSSH PRIVATE KEY" + "-----"
_JWT = ".".join(("eyJ" + "a" * 40, "eyJ" + "b" * 60, "c" * 43))
TOKENS = {
    "private key": _PEM,
    "AWS access key id": "AKIA" + "Q" * 16,
    "GitHub token": "ghp_" + "a1" * 18,
    "Hugging Face token": "hf_" + "Zz9" * 11,
    "Slack token": "xoxb-" + "1234567890-" + "abcdefghij",
    "JSON Web Token": _JWT,
}
OTHER_TOKENS = [
    ("private key", "-----BEGIN " + "RSA PRIVATE KEY" + "-----"),
    ("private key", "-----BEGIN " + "PRIVATE KEY" + "-----"),
    ("GitHub token", "gho_" + "b2" * 18),
    ("GitHub token", "ghs_" + "c3" * 18),
    ("GitHub token", "github_pat_" + "d4_" * 10),
    ("Slack token", "xoxp-" + "9" * 12),
]
ALL_TOKENS = [*TOKENS.items(), *OTHER_TOKENS]


def _workflow() -> dict:
    return {
        "name": "scan",
        "version": "1.0.0",
        "description": "Segments an image.",
        "source": {"type": "local_path", "path": "."},
        "steps": [{"name": "segment", "entrypoint": "steps:Segment", "depends_on": []}],
    }


def _zip_bytes(files: dict) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("workflow.json", json.dumps(_workflow()))
        zf.writestr("steps.py", "class Segment: pass\n")
        for name, content in files.items():
            zf.writestr(name, content)
    return buffer.getvalue()


def _bundle(files: dict) -> zipfile.ZipFile:
    return zipfile.ZipFile(BytesIO(_zip_bytes(files)))


def _zip_file(tmp_path: Path, files: dict) -> str:
    path = tmp_path / "upload.zip"
    path.write_bytes(_zip_bytes(files))
    return str(path)


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", HMAC_SECRET)


# ── the scan (pure) ───────────────────────────────────────────────────────


@pytest.mark.parametrize(("kind", "token"), ALL_TOKENS)
def test_each_token_shape_is_found_with_file_line_and_kind(kind, token):
    text = f"import os\n\nTOKEN = '{token}'\n"
    finding = scan.first_secret(_bundle({"steps/config.py": text}))
    assert finding == scan.Finding("steps/config.py", 3, kind)


@pytest.mark.parametrize(("kind", "token"), ALL_TOKENS)
def test_the_refusal_never_echoes_the_value(kind, token):
    finding = scan.first_secret(_bundle({"a.txt": f"x = {token}"}))
    message = scan.refusal_message(finding)
    assert token not in message and token[-12:] not in message
    assert "'a.txt' line 1" in message and kind in message


@pytest.mark.parametrize(
    ("member", "kind"),
    [
        (".env", "environment file"),
        ("conf/.env", "environment file"),
        ("keys/id_rsa", "SSH private key file"),
        ("id_ed25519", "SSH private key file"),
        ("tls/server.pem", "PEM key or certificate file"),
        ("tls/SERVER.PEM", "PEM key or certificate file"),
        ("conf/credentials.json", "credentials file"),
    ],
)
def test_credential_file_names_are_refused_by_name(member, kind):
    finding = scan.first_secret(_bundle({member: "harmless\n"}))
    assert finding == scan.Finding(member, 0, kind)
    assert f"is a {kind} by its name" in scan.refusal_message(finding)


@pytest.mark.parametrize(
    "member",
    ["environment.yml", ".env.example", "id_rsa.pub", "pem_notes.md", "my_credentials.json"],
)
def test_ordinary_file_names_pass(member):
    assert scan.first_secret(_bundle({member: "harmless\n"})) is None


def test_a_clean_bundle_passes():
    text = "# set HF_TOKEN in the environment; see https://example.org/eyJ\nAKIA = 1\n"
    files = {"README.md": text, "steps/a.py": "x = 'hf_short'\n"}
    assert scan.first_secret(_bundle(files)) is None


def test_a_binary_member_is_skipped():
    blob = b"\x89PNG\x00\x00" + TOKENS["AWS access key id"].encode() + b"\x00"
    assert scan.first_secret(_bundle({"weights.bin": blob})) is None
    assert scan.secret_in_text(blob) is None


def test_a_short_jwt_shaped_example_passes():
    short = ".".join(("eyJ" + "a" * 10, "eyJ" + "b" * 10, "c" * 10))
    assert len(short) < 100
    assert scan.secret_in_text(short.encode()) is None
    assert scan.secret_in_text(_JWT.encode()) == (1, "JSON Web Token")
    both = f"example {short} real {_JWT}"
    assert scan.secret_in_text(both.encode()) == (1, "JSON Web Token")


def test_only_the_first_megabyte_of_a_member_is_scanned():
    head = "x\n" * (scan.MAX_SCAN_BYTES // 2)
    late = head + TOKENS["GitHub token"] + "\n"
    assert scan.first_secret(_bundle({"big.txt": late})) is None
    early = TOKENS["GitHub token"] + "\n" + head
    assert scan.first_secret(_bundle({"big.txt": early})).line == 1


def test_a_long_member_name_is_cut_in_the_message():
    name = "d/" + "n" * 400 + ".pem"
    message = scan.refusal_message(scan.first_secret(_bundle({name: "x"})))
    assert "n" * 199 not in message


# ── the upload path ───────────────────────────────────────────────────────


def _stored_files(tmp_path: Path) -> list[Path]:
    return [p for p in (tmp_path / "state").rglob("*") if p.is_file()]


def test_an_upload_with_a_secret_is_refused_and_nothing_is_stored(tmp_path):
    token = TOKENS["Hugging Face token"]
    zip_path = _zip_file(tmp_path, {"steps/hub.py": f"# hub\nTOKEN = '{token}'\n"})
    outcome = upload_workflow_bundle("alice", zip_path, "scan")
    assert (outcome.ok, outcome.code) == (False, "workflows.secret_in_bundle")
    assert "'steps/hub.py' line 2 holds what looks like a Hugging Face token" in outcome.message
    assert token not in outcome.message
    assert _stored_files(tmp_path) == []
    assert not Path(zip_path).exists()


def test_a_clean_upload_is_stored(tmp_path):
    zip_path = _zip_file(tmp_path, {"README.md": "hi\n"})
    outcome = upload_workflow_bundle("alice", zip_path, "scan")
    assert outcome.ok, outcome.message
    assert Path(outcome.dest, "README.md").is_file()


@pytest.mark.parametrize("project", ["default", "proj-a"])
def test_http_upload_answers_a_typed_400_in_every_project(tmp_path, monkeypatch, project):
    from umrs_protocol.handshake_hmac import sign_claims

    monkeypatch.setattr(
        "umrs.server.workflow_registry_handler._catalog_path",
        lambda: str(tmp_path / "catalog.json"),
    )
    app = FastAPI()
    app.include_router(router)
    token = TOKENS["private key"]
    payload = Path(_zip_file(tmp_path, {"deploy_key": token})).read_bytes()
    response = TestClient(app).post(
        "/umrs/workflows/upload",
        headers={
            "X-User-ID": "alice",
            "X-Verified-Project-ID": project,
            "X-Verified-Is-Admin": "false",
            "X-Verified-HMAC": sign_claims(HMAC_SECRET, "alice", project, False),
        },
        data={"workflow_name": "scan"},
        files={"file": ("scan.zip", payload)},
    )
    assert response.status_code == 400, response.text
    assert response.headers[CODE] == "workflows.secret_in_bundle"
    assert "'deploy_key' line 1" in response.text and "private key" in response.text
    assert token not in response.text
