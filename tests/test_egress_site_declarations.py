"""Egress proxy-image declarations per site (WP-01 round 3, ADR-040 D4).

The HPC leg's venue (rccs) now carries the declared proxy image its
provisioning guard requires. These pins keep the declaration from drifting:
rccs declares; rccs-front (the unused front profile) still refuses — the
declared-vs-refused distinction is exactly the signal the D4 check keys on.
"""

from __future__ import annotations

from site_fixtures import DEPLOY
from umrs.orchestrator.site_config import load_site_config


class TestRccsDeclares:
    def test_rccs_site_declares_proxy_image(self):
        cfg = load_site_config(str(DEPLOY / "rccs" / "site.yaml"))
        assert cfg.network.egress_proxy_image == "registry.example.test/mcp:1"

    def test_umrs_front_rccs_site_declares_proxy_image(self):
        # The file the umrs-front rccs server container binds as
        # /etc/umrs/site.yaml (compose volume ../rccs-front/site.yaml).
        cfg = load_site_config(str(DEPLOY / "rccs-front" / "site.yaml"))
        assert cfg.network.egress_proxy_image == "registry.example.test/mcp:1"

    def test_declared_image_uses_the_fixture_proxy_entrypoint(self):
        cfg = load_site_config(str(DEPLOY / "rccs" / "site.yaml"))
        assert cfg.network.egress_proxy_image.startswith("registry.example.test/")
        assert "ghcr.io" not in cfg.network.egress_proxy_image

    def test_sites_declare_the_commands_core_no_longer_names(self):
        # ADR-117 D10 (U3 S6f): core has no default image or command; the
        # sites that declare the r4-mcp image name its entrypoints explicitly.
        for site in ("rccs", "rccs-front"):
            cfg = load_site_config(str(DEPLOY / site / "site.yaml"))
            assert cfg.network.egress_proxy_command == "python -m fixture_mcp.egress"
            assert cfg.runtime.mcp_custom_image == "registry.example.test/mcp:1"
            assert cfg.runtime.mcp_custom_command == "python -m fixture_mcp.custom"


class TestOtherVenuesStillRefuseByDefault:
    def test_ai4s_declares_no_image(self):
        # Non-rccs venues keep the default-deny baseline.
        cfg = load_site_config(str(DEPLOY / "ai4s" / "site.yaml"))
        assert (cfg.network.egress_proxy_image or "") == ""
        assert (cfg.network.egress_proxy_command or "") == ""


class TestGateEnvironmentShape:
    def test_site_declared_resolves_through_loader(self):
        cfg = load_site_config(str(DEPLOY / "rccs" / "site.yaml"))
        assert cfg.network.egress_proxy_image is not None
        assert isinstance(cfg.network.egress_proxy_image, str)
        assert cfg.network.egress_proxy_image.startswith("registry.example.test/")
