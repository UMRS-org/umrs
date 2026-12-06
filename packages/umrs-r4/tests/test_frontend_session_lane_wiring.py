"""R4's optional frontend-session lane is absent without a venue or pool."""

from unittest.mock import MagicMock

from umrs_r4.jobs.frontend_session_backend import build_frontend_session_lane
from umrs_r4.venues.frontend_config import FrontendVenueConfig


def test_build_lane_is_none_without_venue_or_pool():
    assert build_frontend_session_lane(MagicMock(), FrontendVenueConfig.from_env({})) is None
    assert build_frontend_session_lane(None) is None
