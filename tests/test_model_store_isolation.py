"""No test inherits another test's models API store (2026-12-04).

``umrs.api.models._model_store`` is module-global. A store left behind by a
test that booted the real app made ADR-122's caller-aware model lookup in a
later test fail closed with a 403 (test_provision_failure_cap, r4-ext suite).
tests/conftest.py clears it after every test.

The check drives the autouse fixture's own teardown inside one test, so it
holds under pytest-xdist (CI runs ``-n 4``): two tests relying on their run
order could land on different workers and pass on the old code.
"""

from __future__ import annotations

import pytest
from umrs.api import models

FIXTURE = "_reset_model_store_between_tests"


def test_every_test_gets_the_model_store_reset(request: pytest.FixtureRequest) -> None:
    assert FIXTURE in request.fixturenames, "conftest must reset the model store (autouse)"


def test_the_reset_clears_a_store_a_test_left_behind(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    (fixturedef,) = request.session._fixturemanager.getfixturedefs(FIXTURE, request.node)
    monkeypatch.setattr(models, "_model_store", None)
    teardown = fixturedef.func()
    next(teardown)
    models._model_store = object()  # type: ignore[assignment]
    assert models.get_optional_model_store() is not None
    next(teardown, None)
    assert models.get_optional_model_store() is None
