"""Locations of the small, synthetic deployment fixtures used by unit tests.

Nothing below ``fixtures/deploy`` is an operator input.  The directory names
mirror venue labels only so site-scoping tests stay readable; accounts, hosts,
paths, models and controller names are deliberately fictional.
"""

from pathlib import Path

DEPLOY = Path(__file__).resolve().parent / "fixtures" / "deploy"
FRONT_COMPOSE = Path(__file__).resolve().parent / "fixtures" / "compose" / "umrs-front.yaml"
FRONTS = ("rccs-front", "ai4s-front", "bdrt-front", "octopus-front")
SERVICE_DEFAULT_FRONTS = ("rccs-front", "bdrt-front", "octopus-front")
USER_ONLY_FRONT = "ai4s-front"
DENIED_NETWORK = "11.22.33.0/24"
GATE_DOMAIN = "hpc.example.test"


def site_file(site: str) -> Path:
    return DEPLOY / site / "site.yaml"


def user_only_site_file(site: str) -> Path:
    """The front with user work under the person's own account only."""
    return DEPLOY / site / "site.user-only.yaml"


def roster_file(site: str, name: str) -> Path:
    return DEPLOY / site / name
