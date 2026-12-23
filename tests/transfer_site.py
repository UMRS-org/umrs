"""A site with a chosen ``data_transfer`` policy, for route tests.

The presign routes and the download capability answer only where the site
allows ``direct`` transfer (ADR-128 D-2). A test of their other rules names
the modes here; the policy's own tests write a ``site.yaml`` instead.
"""

from __future__ import annotations

import pytest
from umrs.orchestrator import site_config


def site_allows(monkeypatch: pytest.MonkeyPatch, *modes: str) -> None:
    """Make the cached site config allow exactly *modes* (first is default)."""
    config = site_config.SiteConfig(name="site-a")
    config.data_transfer = site_config.DataTransferConfig(
        modes_allowed=list(modes), default_mode=modes[0]
    )
    monkeypatch.setattr(site_config, "_site_config", config)
