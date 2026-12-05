"""R4 venue modules re-export the policy helpers owned by UMRS core."""

from umrs.api.session_policy_errors import policy_typed
from umrs.session_policy.model import normalize_allow_domain
from umrs.session_policy.web_check import web_choice

from umrs_r4.api import companion_venue
from umrs_r4.venues import frontend_podman, frontend_service


def test_reexports_are_the_core_objects():
    assert frontend_podman.normalize_allow_domain is normalize_allow_domain
    assert companion_venue.policy_typed is policy_typed
    assert frontend_service._web_choice is web_choice
