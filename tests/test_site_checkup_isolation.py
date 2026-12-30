"""The ``isolation`` part of a compute node's answer (ADR-141, amendment of
2026-12-30) in ``umrs.server.site_checkup``.

A ``slurm-node/2`` collector says whether bubblewrap and ``unshare`` each
made a new user and mount namespace with the home directory covered. The
answer comes from the cluster: the server keeps the part only when it is
exactly two booleans, a ``slurm-node/1`` answer has none, and the record
keeps and clears it with the other facts. It grants nothing.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from test_site_checkup import _site
from test_site_checkup_compute import (
    _AT,
    _BLANK,
    _FACTS,
    _LATER,
    _not_measured,
    _record,
    _reply,
)
from umrs.server import site_checkup as sc
from umrs.server.site_checkup import (
    checked_compute_survey,
    execution_flags,
    record_digest,
    with_measured,
    with_not_measured,
)

_YES_NO = {"bwrap": True, "unshare": False}


def _reply_2(isolation: Any = _YES_NO, **changed: Any) -> dict[str, Any]:
    """A ``slurm-node/2`` reply with *isolation* as its part (default: one
    yes, one no)."""
    part = copy.deepcopy(isolation)
    return {**_reply(), "collector": "slurm-node/2", "isolation": part, **changed}


def _measured(reply: dict[str, Any], record: dict[str, Any] | None = None) -> dict[str, Any]:
    """*record* (default: one pending entry) after *reply* was measured."""
    record = _record(gpu=dict(_BLANK)) if record is None else record
    return with_measured(record, "gpu", checked_compute_survey(reply), measured_at=_AT)


def _facts(record: dict[str, Any]) -> Any:
    return record["compute"]["gpu"]["facts"]


# ── checked_compute_survey ────────────────────────────────────────────────


@pytest.mark.parametrize("bwrap", [True, False])
@pytest.mark.parametrize("unshare", [True, False])
@pytest.mark.parametrize("encode", [lambda r: r, json.dumps], ids=["dict", "text"])
def test_two_booleans_are_kept_as_they_are(bwrap: bool, unshare: bool, encode: Any) -> None:
    part = {"unshare": unshare, "bwrap": bwrap}
    answer = checked_compute_survey(encode(_reply_2(part)))
    assert answer == _reply_2({"bwrap": bwrap, "unshare": unshare})
    assert [type(value) for value in answer["isolation"].values()] == [bool, bool]


def test_a_slurm_node_1_answer_has_no_isolation_key() -> None:
    answer = checked_compute_survey(_reply())
    assert ("isolation" in answer, answer["collector"], answer["errors"]) == (
        False,
        "slurm-node/1",
        [],
    )
    assert answer["dropped_rows"] == 0


_MALFORMED = {
    "null": None,
    "text": "true",
    "number": 1,
    "list": [True, False],
    "empty": {},
    "one-name": {"bwrap": True},
    "extra-name": {"bwrap": True, "unshare": True, "podman": True},
    "other-name": {"bwrap": True, "nsenter": True},
    "text-values": {"bwrap": "true", "unshare": "false"},
    "number-values": {"bwrap": 1, "unshare": 0},
    "null-value": {"bwrap": True, "unshare": None},
    "list-value": {"bwrap": [True], "unshare": True},
    "nested": {"bwrap": {"made": True}, "unshare": True},
    "hostile": {"bwrap": "/home/alice $(id)", "unshare": "x" * 200},
}


@pytest.mark.parametrize("name", sorted(_MALFORMED))
def test_anything_but_two_booleans_is_dropped_counted_and_named(name: str) -> None:
    answer = checked_compute_survey(_reply_2(_MALFORMED[name]))
    assert ("isolation" in answer, answer["errors"], answer["dropped_rows"]) == (
        False,
        ["isolation"],
        1,
    )
    assert {
        key: value for key, value in answer.items() if key not in ("errors", "dropped_rows")
    } == {
        key: value
        for key, value in _reply_2().items()
        if key not in ("errors", "dropped_rows", "isolation")
    }


def test_a_dropped_part_is_named_once_and_in_the_order_of_the_parts() -> None:
    reply = _reply_2("yes", errors=["isolation", "cpu"])
    assert checked_compute_survey(reply)["errors"] == ["cpu", "isolation"]
    assert sc.COMPUTE_PARTS[-1] == "isolation"
    assert sc.ISOLATION_TOOLS == ("bwrap", "unshare")


def test_a_part_the_node_could_not_try_keeps_its_error_name() -> None:
    reply = _reply_2({"bwrap": False, "unshare": False}, errors=["isolation"])
    answer = checked_compute_survey(reply)
    assert (answer["isolation"], answer["errors"], answer["dropped_rows"]) == (
        {"bwrap": False, "unshare": False},
        ["isolation"],
        0,
    )


def test_an_error_name_without_the_part_adds_no_part() -> None:
    answer = checked_compute_survey({**_reply(), "errors": ["isolation"]})
    assert ("isolation" in answer, answer["errors"]) == (False, ["isolation"])


# ── the record ────────────────────────────────────────────────────────────


def test_the_measured_part_is_a_fact_of_the_entry_and_the_format_stays_2() -> None:
    record = _measured(_reply_2())
    assert _facts(record) == {**_FACTS, "isolation": _YES_NO}
    assert (record["format"], sc.RECORD_FORMAT, sc.COMPUTE_FORMAT) == (2, 2, 1)
    assert record["compute"]["gpu"]["collector"] == "slurm-node/2"


@pytest.mark.parametrize(
    "later",
    [_reply(), _reply_2("yes"), _reply_2({"bwrap": False, "unshare": False})],
    ids=["node-1", "malformed", "both-no"],
)
def test_a_new_measurement_replaces_the_earlier_isolation(later: dict[str, Any]) -> None:
    again = _measured(later, _measured(_reply_2()))
    assert _facts(again).get("isolation") == checked_compute_survey(later).get("isolation")
    assert again["digest"] != _measured(_reply_2())["digest"]


@pytest.mark.parametrize("reason", sc.SOFT_REASONS)
def test_a_soft_failure_keeps_the_earlier_isolation(reason: str) -> None:
    record = _measured(_reply_2())
    before = copy.deepcopy(record)
    after = with_not_measured(record, "gpu", reason, at=_LATER)
    entry = after["compute"]["gpu"]
    assert (entry["state"], entry["facts"], entry["measured_at"]) == (
        "measured",
        {**_FACTS, "isolation": _YES_NO},
        _AT,
    )
    assert (entry["last_attempt"], after["digest"]) == (
        {"reason": reason, "at": _LATER},
        record["digest"],
    )
    assert record == before


@pytest.mark.parametrize("reason", sc.HARD_REASONS)
def test_a_hard_failure_clears_the_earlier_isolation(reason: str) -> None:
    after = with_not_measured(_measured(_reply_2()), "gpu", reason, at=_LATER)
    assert after["compute"] == {"gpu": _not_measured(reason)}
    assert "isolation" not in json.dumps(after)


def test_the_digest_tells_yes_from_no_and_from_not_measured() -> None:
    records = [
        _measured(_reply()),
        _measured(_reply_2({"bwrap": False, "unshare": False})),
        _measured(_reply_2({"bwrap": True, "unshare": False})),
        _measured(_reply_2({"bwrap": False, "unshare": True})),
    ]
    digests = [record["digest"] for record in records]
    assert len(set(digests)) == 4
    assert digests == [record_digest(record) for record in records]


def test_the_digest_does_not_depend_on_the_order_of_the_two_names() -> None:
    first = _measured(_reply_2({"bwrap": True, "unshare": False}))
    second = _measured(_reply_2({"unshare": False, "bwrap": True}))
    assert first["digest"] == second["digest"]


def test_a_measured_yes_changes_no_execution_flag() -> None:
    site = _site()
    before = execution_flags(site)
    made = _measured(_reply_2({"bwrap": True, "unshare": True}))
    assert execution_flags(site) == before
    assert made["flags"] == _measured(_reply())["flags"]
    assert set(before) == set(sc.FLAG_KEYS)
