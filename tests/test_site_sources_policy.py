"""The site's ``sources`` setting (ADR-131 D-5): kinds and exact hosts.

Without the block the server lane is off. A block lists, per kind, the exact
hosts the site's server may reach: no wildcard, no network, nothing tidied.
A block that is not exactly that refuses to load.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from umrs.orchestrator.site_config import load_site_config
from umrs.orchestrator.site_sources import SourcesPolicy, host_port_key, parse_sources

SCHEMA = (
    Path(__file__).resolve().parents[1] / "src/umrs/orchestrator/site-config.schema.json"
)


def _load(tmp_path: Path, block: str = ""):
    path = tmp_path / "site.yaml"
    path.write_text("name: site-a\n" + block)
    return load_site_config(str(path))


def _block(*hosts: str) -> str:
    lines = "".join(f"        - '{host}'\n" for host in hosts)
    return "sources:\n  kinds:\n    webdav:\n      hosts:\n" + lines


def test_without_the_block_the_server_lane_is_off(tmp_path: Path) -> None:
    assert _load(tmp_path).sources is None


def test_a_block_lists_exact_hosts_per_kind(tmp_path: Path) -> None:
    policy = _load(tmp_path, _block("files.site-a.example", "files.site-b.example:8443")).sources
    assert policy == SourcesPolicy(
        {"webdav": ("files.site-a.example:443", "files.site-b.example:8443")}
    )
    assert policy.allows_kind("webdav")
    assert policy.allows("webdav", "files.site-a.example:443")
    assert policy.allows("webdav", "files.site-b.example:8443")


@pytest.mark.parametrize(
    "host_key",
    [
        "files.site-a.example:8443",  # another port of a listed host
        "files.site-b.example:443",  # the default port of a host listed with one
        "sub.files.site-a.example:443",  # a subdomain
        "site-a.example:443",  # the parent
        "files.site-a.example.evil.example:443",  # a look-alike suffix
        "",
    ],
)
def test_nothing_but_the_listed_host_and_port_matches(tmp_path: Path, host_key: str) -> None:
    policy = _load(tmp_path, _block("files.site-a.example", "files.site-b.example:8443")).sources
    assert not policy.allows("webdav", host_key)
    assert not policy.allows("s3", "files.site-a.example:443")


def test_an_address_entry_is_one_address(tmp_path: Path) -> None:
    policy = _load(tmp_path, _block("10.20.0.5/32", "[fd00::5]:8443", "fd00::6")).sources
    assert policy.kinds["webdav"] == ("10.20.0.5:443", "[fd00::5]:8443", "[fd00::6]:443")
    assert not policy.allows("webdav", "10.20.0.6:443")


@pytest.mark.parametrize(
    "entry",
    [
        "*.site-a.example",
        "*",
        "10.20.0.0/24",
        "10.20.0.5/31",
        "https://files.site-a.example",
        "files.site-a.example/dav",
        "user@files.site-a.example",
        "Files.Site-A.example",
        "files.site-a.example.",
        "files.site-a.example:0",
        "files.site-a.example:99999",
        "files.site-a.example:dav",
        "127.1",
        "0x7f.0.0.1",
        "files site-a.example",
        " files.site-a.example",
        "",
    ],
)
def test_an_entry_that_is_not_one_exact_host_refuses_to_load(tmp_path: Path, entry: str) -> None:
    with pytest.raises(ValueError, match=r"^site\.yaml sources"):
        _load(tmp_path, _block(entry))


@pytest.mark.parametrize(
    "block",
    [
        "sources: {}\n",
        "sources: []\n",
        "sources:\n  kinds: {}\n",
        "sources:\n  kinds:\n    webdav: {}\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: []\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: files.site-a.example\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: [a.example, a.example]\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: [a.example, 'a.example:443']\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: [a.example]\n      any_host: true\n",
        "sources:\n  kinds:\n    ftp:\n      hosts: [a.example]\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: [a.example]\n  allow_all: true\n",
        "sources:\n  kinds:\n    webdav:\n      hosts: [42]\n",
    ],
)
def test_a_block_of_another_shape_refuses_to_load(tmp_path: Path, block: str) -> None:
    with pytest.raises(ValueError, match=r"^site\.yaml sources"):
        _load(tmp_path, block)


def test_parse_sources_none_is_none() -> None:
    assert parse_sources(None) is None


@pytest.mark.parametrize(
    ("host", "port", "key"),
    [
        ("files.site-a.example", None, "files.site-a.example:443"),
        ("files.site-a.example", 8443, "files.site-a.example:8443"),
        ("10.20.0.5", None, "10.20.0.5:443"),
        ("fd00::5", 443, "[fd00::5]:443"),
        ("Files.site-a.example", None, None),
        ("files.site-a.example.", None, None),
        ("010.20.0.5", None, None),
        ("2130706433", None, None),
        ("", None, None),
        ("files.site-a.example", 0, None),
    ],
)
def test_host_port_key(host: str, port: int | None, key: str | None) -> None:
    assert host_port_key(host, port) == key


def test_the_schema_describes_the_block() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text())
    good = {"name": "site-a", "sources": {"kinds": {"webdav": {"hosts": ["a.example"]}}}}
    jsonschema.validate(good, schema)
    for bad in (
        {"kinds": {}},
        {"kinds": {"ftp": {"hosts": ["a.example"]}}},
        {"kinds": {"webdav": {"hosts": []}}},
        {"kinds": {"webdav": {"hosts": ["*.a.example"]}}},
        {"kinds": {"webdav": {"hosts": ["a.example"]}}, "allow_all": True},
    ):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({"name": "site-a", "sources": bad}, schema)
