"""The venues this server knows: one versioned file named by ``UMRS_VENUES_FILE``.

::

    version: 1
    venues:
      site-a:
        site_file: site-a.yaml   # relative to this file; its ``name`` is site-a
        label: Site A
        path: /site-a            # the gateway path

``label`` and ``path`` are the fields of the login issuer's ``sites`` entries
(``umrs.issuer.config``). The issuer's own file also names its private signing
keys, so it is not this file. ``doc/admin_guide.md`` describes the settings.

Without the file the map holds this server's own site and nothing else. The
file is read once per process: a change needs a restart.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

VENUES_FILE_ENV = "UMRS_VENUES_FILE"
VERSION = 1

# The issuer's rule for a site name: users.venue is VARCHAR(32).
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
_FIELDS = frozenset({"site_file", "label", "path"})


class VenuesFileError(ValueError):
    """The venues file is wrong. The server refuses to start on it."""


@dataclass(frozen=True)
class Venue:
    name: str
    #: This venue's site.yaml; "" for a server that runs without one.
    site_file: str
    label: str
    #: The gateway path; "" when it is not declared.
    path: str = ""


class _Loader(yaml.SafeLoader):
    """YAML keeps the last of two equal keys; here a second one is an error."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        names = [str(key.value) for key, _ in node.value]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise VenuesFileError(f"named twice: {', '.join(twice)}")
        return super().construct_mapping(node, deep)


def venues_file() -> str:
    """The configured venues file, or ``""``."""
    return os.environ.get(VENUES_FILE_ENV, "").strip()


def venue_map(own: str) -> Mapping[str, Venue]:
    """The venues of the file, or only *own*, this server's site name."""
    path = venues_file()
    if path:
        return read_venues(path)
    if not own:
        return {}
    from umrs.orchestrator.site_config import resolve_site_config_path

    return {own: Venue(own, resolve_site_config_path() or "", own)}


def check_venues() -> str:
    """Read the file at the start and return the venue names for the log."""
    from umrs.orchestrator.site_config import this_site_name

    own = this_site_name()
    venues = venue_map(own)
    if venues_file() and own not in venues:
        raise VenuesFileError(
            f"{venues_file()}: this server's own site {own!r} is not in the file"
        )
    return ", ".join(venues) or "none"


@lru_cache(maxsize=4)
def read_venues(path: str) -> Mapping[str, Venue]:
    """Read and check a venues file."""
    try:
        return _parse(_load(Path(path)), Path(path).parent)
    except VenuesFileError as exc:
        raise VenuesFileError(f"{path}: {exc}") from exc
    except Exception as exc:  # PyYAML also raises plain errors for a bad value
        raise VenuesFileError(f"{path}: not usable YAML: {exc}") from exc


def _load(path: Path) -> Any:
    try:
        return yaml.load(path.read_bytes(), Loader=_Loader)  # a SafeLoader
    except OSError as exc:
        raise VenuesFileError(f"unreadable: {exc.strerror}") from exc


def _parse(document: Any, base: Path) -> dict[str, Venue]:
    if not isinstance(document, dict) or set(document) != {"version", "venues"}:
        raise VenuesFileError("the file must hold version and venues, nothing else")
    version = document["version"]
    if type(version) is not int or version != VERSION:
        raise VenuesFileError(f"version {version!r} is unknown; it must be {VERSION}")
    entries = document["venues"]
    if not isinstance(entries, dict) or not entries:
        raise VenuesFileError("venues must name at least one venue")
    found = {name: _venue(name, entry, base) for name, entry in entries.items()}
    _refuse_same_setting_name(found)
    return found


def _refuse_same_setting_name(names: Mapping[str, Venue]) -> None:
    """``site-a`` and ``Site.A`` would share every ``UMRS_<VENUE>_...`` setting."""
    taken: dict[str, str] = {}
    for name in names:
        other = taken.setdefault(re.sub(r"[^A-Z0-9]", "_", name.upper()), name)
        if other != name:
            raise VenuesFileError(f"venues {other} and {name} are the same name")


def _venue(name: Any, entry: Any, base: Path) -> Venue:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise VenuesFileError(f"{name!r} is not a venue name")
    if not isinstance(entry, dict) or not set(entry) <= _FIELDS:
        raise VenuesFileError(f"{name} may hold only {', '.join(sorted(_FIELDS))}")
    path = _text(name, entry, "path", "")
    # The front sends the first segment of the request path as the venue.
    if path not in ("", f"/{name}"):
        raise VenuesFileError(f"{name}.path must be /{name}: no front sends this name")
    site_file = base / _text(name, entry, "site_file")
    _check_site_name(name, str(site_file))
    return Venue(name, str(site_file), _text(name, entry, "label", name), path)


def _text(name: str, entry: dict, field: str, default: str | None = None) -> str:
    value = entry.get(field, default)
    if value == "" and default == "":
        return ""
    if not isinstance(value, str) or not value or value != value.strip():
        raise VenuesFileError(f"{name}.{field} must be a non-empty text")
    return value


def _check_site_name(name: str, site_file: str) -> None:
    """Jobs and user records carry the site file's ``name``, so it is the venue."""
    from umrs.orchestrator.site_config import load_site_config

    try:
        found = load_site_config(site_file).name
    except Exception as exc:  # any broken site file stops the start
        raise VenuesFileError(f"{name}.site_file is not usable: {exc}") from exc
    if found != name:
        raise VenuesFileError(f"{name}.site_file belongs to the site {found!r}")


__all__ = [
    "VENUES_FILE_ENV",
    "Venue",
    "VenuesFileError",
    "check_venues",
    "read_venues",
    "venue_map",
    "venues_file",
]
