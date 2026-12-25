"""H-3b slice 1: the known venues come from one versioned file (UMRS_VENUES_FILE)."""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from umrs.api import request_venue as venue_module
from umrs.config import venues
from umrs.issuer import config as issuer_config
from umrs.server import http_sidecar

from umrs_protocol.handshake_hmac import sign_claims

SECRET = "venues-file-test-secret"
SRC = Path(__file__).resolve().parents[1] / "src" / "umrs"
TWO = """
version: 1
venues:
  site-a: {site_file: site-a.yaml, label: Site A, path: /site-a}
  site-b: {site_file: site-b.yaml}
"""


def _site(folder: Path, name: str) -> Path:
    path = folder / f"{name}.yaml"
    path.write_text(f"name: {name}\n")
    return path


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """This server is site-a and nothing in its environment names a venue."""
    for key in list(os.environ):
        if venue_module._is_venue_env_key(key) or key.endswith("_PUBLIC_GATEWAY_URL"):
            monkeypatch.delenv(key)
    for key in ("UMRS_KNOWN_VENUES", "UMRS_FRONT_CLUSTERS", venues.VENUES_FILE_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("UMRS_SITE_CONFIG", str(_site(tmp_path, "site-a")))
    _site(tmp_path, "site-b")
    return tmp_path


@pytest.fixture
def configure(folder, monkeypatch):
    def write(text: str) -> Path:
        path = folder / "venues.yaml"
        path.write_text(text)
        monkeypatch.setenv(venues.VENUES_FILE_ENV, str(path))
        return path

    venues.read_venues.cache_clear()
    yield write
    venues.read_venues.cache_clear()


def _ask(venue: str | None):
    app = FastAPI()
    app.add_middleware(venue_module.RequestVenueMiddleware)

    @app.get("/probe")
    def probe(request: Request) -> str:
        return venue_module.request_venue(request)

    headers = {
        "X-User-ID": "alice",
        "X-Verified-Project-ID": "project-a",
        "X-Verified-HMAC": sign_claims(SECRET, "alice", "project-a", False),
    }
    if venue is not None:
        headers["X-UMRS-Venue"] = venue
    answer = TestClient(app).get("/probe", headers=headers)
    return answer.json() if answer.status_code == 200 else answer.status_code


def test_without_a_file_the_map_is_this_server_alone(folder):
    own = venues.Venue("site-a", str(folder / "site-a.yaml"), "site-a")

    assert venues.venue_map("site-a") == {"site-a": own}
    assert venues.check_venues() == "site-a"
    assert venue_module.known_venues() == {"site-a"}
    assert [_ask(v) for v in (None, "site-a", "site-b")] == ["site-a", "site-a", 400]


def test_without_a_site_name_the_map_is_empty(folder, monkeypatch):
    monkeypatch.setattr(venue_module, "server_venue", lambda: "")

    assert venues.venue_map("") == {}
    assert venue_module.known_venues() == set()
    assert [_ask(v) for v in (None, "site-a")] == ["", 400]


def test_without_a_file_the_environment_still_declares_venues(folder, monkeypatch):
    monkeypatch.setenv("UMRS_KNOWN_VENUES", "site-b")
    monkeypatch.setenv("UMRS_SITE_C_PUBLIC_GATEWAY_URL", "https://gateway.example/site-c")

    assert venue_module.known_venues() == {"site-a", "site-b", "site-c"}
    asked = ("site-b", "site-c", "site.c", "site-d")
    assert [_ask(v) for v in asked] == ["site-b", "site-c", "site.c", 400]


def test_two_venues_resolve_and_the_file_alone_decides(configure, folder, monkeypatch):
    configure(TWO)
    monkeypatch.setenv("UMRS_KNOWN_VENUES", "site-c")
    monkeypatch.setenv("UMRS_SITE_D_PUBLIC_GATEWAY_URL", "https://gateway.example/site-d")

    assert venues.check_venues() == "site-a, site-b"
    assert venues.venue_map("site-a") == {
        "site-a": venues.Venue(
            "site-a", str(folder / "site-a.yaml"), "Site A", "/site-a"
        ),
        "site-b": venues.Venue("site-b", str(folder / "site-b.yaml"), "site-b"),
    }
    assert venue_module.known_venues() == {"site-a", "site-b"}
    assert [_ask(v) for v in (None, "site-a", "site-b")] == ["site-a", "site-a", "site-b"]
    assert [_ask(v) for v in ("site-c", "site-d", "Site-A")] == [400, 400, 400]


ENTRY = "{site_file: site-a.yaml}"
WRONG = {
    "no version": (f"venues: {{site-a: {ENTRY}}}", "must hold version"),
    "newer version": (f"version: 2\nvenues: {{site-a: {ENTRY}}}", "version 2 is unknown"),
    "version as text": (f"version: '1'\nvenues: {{site-a: {ENTRY}}}", "is unknown"),
    "version as truth": (f"version: true\nvenues: {{site-a: {ENTRY}}}", "is unknown"),
    "other top setting": (f"version: 1\nsites: {{}}\nvenues: {{a: {ENTRY}}}", "nothing else"),
    "no venue": ("version: 1\nvenues: {}", "at least one"),
    "empty file": ("", "must hold version"),
    "not YAML": ("version: [", "not usable YAML"),
    "impossible date": (
        "version: 1\nvenues: {site-a: {site_file: site-a.yaml, label: 2026-02-30}}",
        "not usable YAML: day is out of range",
    ),
    "not a truth value": ("version: !!bool x\nvenues: {}", "not usable YAML"),
    "text as mapping": ("version: 1\nvenues: !!map x", "not usable YAML"),
    "endless number": (f"version: 0x{'f' * 9000}\nvenues: {{}}", "not usable YAML"),
    "same name": (
        f"version: 1\nvenues:\n  site-a: {ENTRY}\n  site-a: {ENTRY}",
        "named twice: site-a",
    ),
    "name with a slash": (f"version: 1\nvenues: {{site/a: {ENTRY}}}", "not a venue name"),
    "name too long": (f"version: 1\nvenues: {{{'a' * 33}: {ENTRY}}}", "not a venue name"),
    "name as number": (f"version: 1\nvenues: {{7: {ENTRY}}}", "not a venue name"),
    "another path": (
        "version: 1\nvenues: {site-a: {site_file: site-a.yaml, path: /a}}",
        "no front sends this name",
    ),
    "a key file": (
        "version: 1\nvenues: {site-a: {site_file: site-a.yaml, key_file: k}}",
        "may hold only",
    ),
    "no site file": ("version: 1\nvenues: {site-a: {label: A}}", "site_file must be"),
    "missing site file": (
        "version: 1\nvenues: {site-a: {site_file: gone.yaml}}",
        "site_file is not usable",
    ),
    "another site's file": (
        "version: 1\nvenues: {site-a: {site_file: site-b.yaml}}",
        "belongs to the site 'site-b'",
    ),
    "own site missing": (
        "version: 1\nvenues: {site-b: {site_file: site-b.yaml}}",
        "own site 'site-a' is not in the file",
    ),
}


@pytest.mark.parametrize("case", WRONG)
def test_a_wrong_file_is_refused(configure, case):
    text, message = WRONG[case]
    path = configure(text)

    with pytest.raises(venues.VenuesFileError, match=message) as refused:
        venues.check_venues()
    assert str(refused.value).startswith(str(path))


def test_names_that_share_their_settings_are_one_name(configure, folder):
    _site(folder, "Site.A")
    configure(
        "version: 1\nvenues:\n  site-a: {site_file: site-a.yaml}\n"
        "  Site.A: {site_file: Site.A.yaml}\n"
    )

    with pytest.raises(venues.VenuesFileError, match="are the same name"):
        venues.check_venues()


def test_a_missing_file_is_refused(folder, monkeypatch):
    monkeypatch.setenv(venues.VENUES_FILE_ENV, str(folder / "gone.yaml"))

    with pytest.raises(venues.VenuesFileError, match="unreadable"):
        venues.check_venues()


@pytest.mark.parametrize("case", ["newer version", "impossible date", "not a truth value"])
def test_the_server_does_not_start_on_a_wrong_file(configure, monkeypatch, case):
    class Exited(Exception):
        pass

    def leave(code: int) -> None:
        raise Exited(code)

    configure(WRONG[case][0])
    monkeypatch.setattr(http_sidecar, "_build_db_pool", lambda _app: None)
    monkeypatch.setattr(http_sidecar.logging, "shutdown", lambda: None)
    monkeypatch.setattr(http_sidecar.os, "_exit", leave)

    with pytest.raises(Exited, match=str(http_sidecar.REFUSE_TO_START_EXIT_CODE)):
        http_sidecar._create_app_or_refuse()


def test_the_entries_follow_the_login_issuers_sites():
    """One schema: the same name rule, and the issuer's names for label and path."""
    assert venues._NAME.pattern == issuer_config._SITE_NAME.pattern
    shared = set(venues.Venue.__dataclass_fields__) & set(
        issuer_config.Site.__dataclass_fields__
    )
    assert shared == {"name", "label", "path"}
    assert issuer_config._SITE_PATH.fullmatch("/site-a")


# ── inventory: no venue name in code ─────────────────────────────────────────

#: Words that stand beside a venue in a comparison and name no site.
KINDS = {"", "frontend", "local"}


def _is_venue(node: ast.AST) -> bool:
    name = getattr(node, "id", None) or getattr(node, "attr", "")
    return name.lower().endswith(("venue", "site_name"))


def _texts(node: ast.AST) -> list[str]:
    parts = getattr(node, "elts", [node])
    return [
        part.value
        for part in parts
        if isinstance(part, ast.Constant) and isinstance(part.value, str)
    ]


def _venue_literals(source: str) -> set[str]:
    """The texts that *source* compares directly with a venue."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(map(_is_venue, sides)):
                found.update(text for side in sides for text in _texts(side))
    return found - KINDS


def test_the_inventory_finds_a_hard_coded_venue():
    source = "a = venue == 'site-a'\nb = job.venue in ('site-b', 'local')\n"
    assert _venue_literals(source) == {"site-a", "site-b"}


def test_no_code_compares_a_venue_with_a_fixed_name():
    found = {
        str(path.relative_to(SRC)): names
        for path in SRC.rglob("*.py")
        if (names := _venue_literals(path.read_text(encoding="utf-8")))
    }
    assert found == {}
