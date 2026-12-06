"""R4 venue start resolves its built-in site source without pushed credentials."""

from types import SimpleNamespace

from umrs.shared.site_source import SITE_SOURCE_ID, SITE_SOURCE_NAME

from umrs_r4.venues.frontend_service import FrontendVenueService


def test_the_venue_start_resolves_site_without_a_pushed_credential():
    service = FrontendVenueService.__new__(FrontendVenueService)
    service._sealed = SimpleNamespace(get_meta=lambda _o, _n: None)
    names, ids, missing = service._resolve_sources("alice", [SITE_SOURCE_NAME, "gone"])
    assert (names, ids, missing) == ((SITE_SOURCE_NAME,), (SITE_SOURCE_ID,), ["gone"])
