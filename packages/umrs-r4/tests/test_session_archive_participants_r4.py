"""R4 trust participation in core's session-archive transaction."""

from __future__ import annotations

import pytest
from test_session_archive_participants import _store_with_session
from umrs.extensions import load_extensions, reset_extension_context


@pytest.fixture(autouse=True)
def _fresh_context():
    reset_extension_context()
    yield
    reset_extension_context()


def test_r4_registers_the_trust_participant():
    from umrs_r4.trust.archive_participant import revoke_trust_on_archive

    assert load_extensions(("r4",)).session_archive_participants == [revoke_trust_on_archive]
    assert load_extensions(()).session_archive_participants == []


def test_enabled_but_unwired_trust_participant_rolls_the_archive_back(monkeypatch):
    import umrs_r4.trust.access as trust_access
    from umrs_r4.trust.archive_participant import revoke_trust_on_archive

    monkeypatch.setattr(trust_access, "_trust_store", None)
    store = _store_with_session()
    with pytest.raises(RuntimeError, match="trust store is not initialized"):
        store.archive_with_cascade("rs-1", participants=[revoke_trust_on_archive])
    assert store.get("rs-1").status == "active"
