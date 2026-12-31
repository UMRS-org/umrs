"""The read routes of a toolchain sweep (ADR-141 D-6, slice 5): the caller's
sweeps and one sweep's table of results.

A sweep is committed through the real routes (``test_build_sweep_routes.py``
covers them); its member jobs are then given states and receipts in a job
store double. A receipt is composed by the build lane's own composer, so the
table is read from what a build really stores.
"""

from __future__ import annotations

from typing import Any

from build_route_fixtures import MODULE
from build_sweep_fixtures import (
    ARTEFACT_SHA,
    LABELS,
    OTHER_MODULE,
    READ,
    commit_body,
    get,
    plan,
    post,
    receipt,
    sweep,  # noqa: F401 — fixture
)
from gated_gate_double import build_report
from test_build_routes import site  # noqa: F401 — fixture
from test_gated_trigger import gated as _trigger_app  # noqa: F401 — fixture
from test_workflow_plans import CODE, _h, _level, wf  # noqa: F401 — fixture
from umrs.server import build_receipt as br
from umrs.server import build_sweep as bs
from umrs.server import build_sweep_store as stores

NOT_FOUND = (404, "workflows.not_found", {"detail": "build sweep not found"})


def _committed(s: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(the commit's request, its answer)`` of a sweep whose three member
    jobs exist in the job store double, each with its signed message."""
    body = commit_body(s.client, plan(s.client))
    answer = post(s.client, "sweep/commit", body).json()
    for spec in s.enqueued:
        s.jobs.add(f"job-{s.enqueued.index(spec) + 1}", spec)
    return body, answer


def _answer(response: Any) -> tuple[int, str, Any]:
    return response.status_code, response.headers.get(CODE, ""), response.json()


def _labelled(rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(row["label"], row["job_id"]) for row in rows]


def test_the_record_names_the_sweep_its_bound_and_one_row_per_member(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    response = get(sweep.reader, "/" + answer["sweep_id"])
    assert response.status_code == 200, response.text
    table = response.json()
    assert set(table) == {
        "sweep_id", "workflow_name", "version", "project_id", "user_id", "created_at", "bound",
        "labels", "note", "rows",
    }  # fmt: skip
    named = {key: table[key] for key in ("sweep_id", "workflow_name", "version", "labels")}
    assert named == {
        "sweep_id": answer["sweep_id"],
        "workflow_name": "relax",
        "version": "1.0",
        "labels": LABELS,
    }
    assert (table["project_id"], table["user_id"]) == ("proj-a", "alice")
    assert table["bound"] == {
        "builds": 3,
        "cpus": 4,
        "seconds_each": 600,
        "cpu_seconds_total": 7200,
    }
    assert (table["note"], bool(table["created_at"])) == (bs.TABLE_NOTE, True)
    assert _labelled(table["rows"]) == list(zip(LABELS, ["job-1", "job-2", "job-3"], strict=True))


def test_a_row_shows_the_three_classes_of_the_jobs_receipt_apart(sweep):  # noqa: F811
    body, answer = _committed(sweep)
    sweep.jobs.end("job-2", receipt(body["members"][1], "job-2"))
    row = get(sweep.reader, "/" + answer["sweep_id"]).json()["rows"][1]
    assert set(row) == {
        "label", "job_id", "status", "outcome", "signed", "recorded_by_umrs", "reported_by_job",
    }  # fmt: skip
    assert (row["label"], row["status"], row["outcome"]) == ("more-opt", "succeeded", "built")
    assert set(row["signed"]) == {"modules", "compilers", "flags", "defines"}
    assert (row["signed"]["modules"], row["signed"]["flags"]["c"]) == ([MODULE], ["-O3"])
    assert row["recorded_by_umrs"] == {"artefact_sha256": ARTEFACT_SHA, "artefact_size": 4096}
    assert row["reported_by_job"] == {
        "label": br.JOB_LABEL,
        "compilers": build_report()["compilers"],
        "seconds": build_report()["seconds"],
    }


def test_a_job_without_a_receipt_shows_null_and_what_was_signed(sweep):  # noqa: F811
    body, answer = _committed(sweep)
    sweep.jobs.end("job-2", receipt(body["members"][1], "job-2"))
    rows = get(sweep.reader, "/" + answer["sweep_id"]).json()["rows"]
    waiting = rows[2]
    assert (waiting["status"], waiting["outcome"]) == ("running", None)
    assert (waiting["recorded_by_umrs"], waiting["reported_by_job"]) == (None, None)
    assert waiting["signed"]["modules"] == [MODULE, OTHER_MODULE]
    assert [row["outcome"] for row in rows] == [None, "built", None]


def test_a_build_that_left_no_report_has_no_job_part_and_no_artefact(sweep):  # noqa: F811
    body, answer = _committed(sweep)
    sweep.jobs.end("job-1", receipt(body["members"][0], "job-1", built=False), status="failed")
    row = get(sweep.reader, "/" + answer["sweep_id"]).json()["rows"][0]
    assert (row["status"], row["outcome"], row["reported_by_job"]) == ("failed", "no_report", None)
    assert row["recorded_by_umrs"] == {"artefact_sha256": None, "artefact_size": None}
    assert row["signed"]["flags"]["c"] == ["-O2"]


def test_a_member_without_a_job_or_with_an_unreadable_one_is_an_empty_row(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    del sweep.jobs.jobs["job-1"]
    sweep.jobs.jobs["job-2"].user_id = "bob"
    sweep.jobs.jobs["job-3"].spec = {"build_b64": "not a message", "signature": "x"}
    rows = get(sweep.reader, "/" + answer["sweep_id"]).json()["rows"]
    empty = {
        "status": None,
        "outcome": None,
        "signed": None,
        "recorded_by_umrs": None,
        "reported_by_job": None,
    }
    assert rows[:2] == [
        {"label": LABELS[0], "job_id": "job-1", **empty},
        {"label": LABELS[1], "job_id": "job-2", **empty},
    ]
    assert rows[2] == {"label": LABELS[2], "job_id": "job-3", **empty, "status": "running"}


def test_the_record_keeps_no_state_of_a_job(sweep):  # noqa: F811
    body, answer = _committed(sweep)
    before = dict(sweep.records[answer["sweep_id"]])
    sweep.jobs.end("job-1", receipt(body["members"][0], "job-1"))
    get(sweep.reader, "/" + answer["sweep_id"])
    held = sweep.records[answer["sweep_id"]]
    assert held == before
    assert [tuple(member) for member in held["members"]] == [stores.MEMBER_KEYS] * 3


def test_another_users_sweep_reads_as_an_unknown_one(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    path = "/" + answer["sweep_id"]
    unknown = _answer(get(sweep.reader, "/bsw-000000000000000000000000"))
    other_project = _answer(get(sweep.reader, path, project="proj-b"))
    sweep.records[answer["sweep_id"]]["user_id"] = "bob"
    other_user = _answer(get(sweep.reader, path))
    assert [unknown, other_project, other_user] == [NOT_FOUND] * 3
    unseen = get(sweep.reader, path, user="bob")
    assert (unseen.status_code, unseen.headers[CODE]) == (404, "workflows.not_found")


def test_a_sweep_read_under_another_workflows_name_is_unknown(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    sweep.records[answer["sweep_id"]]["workflow_name"] = "other-flow"
    assert _answer(get(sweep.reader, "/" + answer["sweep_id"])) == NOT_FOUND
    assert get(sweep.reader).json() == {"sweeps": []}
    absent = sweep.reader.get(
        "/umrs/workflows/other-flow/build/sweeps/" + answer["sweep_id"], headers=_h()
    )
    assert (absent.status_code, absent.headers[CODE]) == (404, "workflows.not_found")


def test_the_list_is_the_callers_own_sweeps_of_the_workflow_without_rows(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    own = get(sweep.reader).json()
    assert [entry["sweep_id"] for entry in own["sweeps"]] == [answer["sweep_id"]]
    assert set(own["sweeps"][0]) == {
        "sweep_id", "workflow_name", "version", "project_id", "user_id", "created_at", "bound",
        "labels",
    }  # fmt: skip
    assert get(sweep.reader, project="proj-b").json() == {"sweeps": []}
    ignored = get(sweep.reader, "?project_id=proj-b").json()  # no such parameter
    assert [entry["sweep_id"] for entry in ignored["sweeps"]] == [answer["sweep_id"]]
    sweep.records[answer["sweep_id"]]["user_id"] = "bob"
    assert get(sweep.reader).json() == {"sweeps": []}


def test_a_work_level_needs_the_workflows_grant_to_read_a_sweep(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    path = "/" + answer["sweep_id"]
    narrow, wide = _level("workflow:other"), _level("workflow:relax")
    refused = [get(sweep.reader, path, **narrow), get(sweep.reader, **narrow)]
    assert [(r.status_code, r.headers[CODE]) for r in refused] == [
        (403, "scopes.grant_missing")
    ] * 2
    assert get(sweep.reader, path, **wide).json()["sweep_id"] == answer["sweep_id"]


def _matched(method: str, path: str) -> list[str]:
    """The names of the workflow routes that fully match *method* *path*."""
    from starlette.routing import Match
    from umrs.api.workflows import router

    scope = {"type": "http", "method": method, "path": "/umrs/workflows/" + path}
    return [route.name for route in router.routes if route.matches(scope)[0] is Match.FULL]


def test_the_sweep_paths_and_the_build_paths_match_one_route_each():
    matched = {
        path: _matched(method, path)
        for method, path in (
            ("GET", "relax/build/sweeps"),
            ("GET", "relax/build/sweeps/bsw-1"),
            ("GET", "relax/build/sweeps/plan"),
            ("POST", "relax/build/sweep/plan"),
            ("POST", "relax/build/sweep/commit"),
            ("POST", "relax/build/plan"),
            ("POST", "relax/build/proposal"),
            ("POST", "relax/build/commit"),
        )
    }
    assert matched == {
        "relax/build/sweeps": ["workflow_build_sweep_list"],
        "relax/build/sweeps/bsw-1": ["workflow_build_sweep_get"],
        "relax/build/sweeps/plan": ["workflow_build_sweep_get"],
        "relax/build/sweep/plan": ["workflow_build_sweep_plan"],
        "relax/build/sweep/commit": ["workflow_build_sweep_commit"],
        "relax/build/plan": ["workflow_build_plan"],
        "relax/build/proposal": ["workflow_build_proposal"],
        "relax/build/commit": ["workflow_build_commit"],
    }
    wrong_method = [
        _matched("POST", "relax/build/sweeps"),
        _matched("GET", "relax/build/sweep/plan"),
    ]
    assert wrong_method == [[], []]


def _admin(project: str = "proj-z") -> dict[str, str]:
    from test_workflow_plans import SECRET

    from umrs_protocol.handshake_hmac import sign_claims

    return {
        "X-User-ID": "carol",
        "X-Verified-Project-ID": project,
        "X-Verified-Is-Admin": "true",
        "X-Verified-HMAC": sign_claims(SECRET, "carol", project, True),
    }


def test_an_admin_reads_a_sweep_and_lists_every_persons_in_their_project(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    one = sweep.reader.get(READ + "/" + answer["sweep_id"], headers=_admin())
    elsewhere = sweep.reader.get(READ, headers=_admin())
    here = sweep.reader.get(READ, headers=_admin("proj-a"))
    assert (one.status_code, one.json()["user_id"]) == (200, "alice")
    assert elsewhere.json() == {"sweeps": []}
    assert [entry["sweep_id"] for entry in here.json()["sweeps"]] == [answer["sweep_id"]]


def test_the_read_routes_need_the_verified_identity(sweep):  # noqa: F811
    _body, answer = _committed(sweep)
    forged = {"X-User-ID": "alice", "X-Verified-Project-ID": "proj-a", "X-Verified-HMAC": "0" * 64}
    answers = [
        sweep.reader.get(READ, headers=forged),
        sweep.reader.get(READ + "/" + answer["sweep_id"], headers=forged),
        sweep.reader.get(READ),
    ]
    assert [response.status_code for response in answers] == [401, 401, 401]


def test_an_unreadable_sweep_store_is_a_typed_refusal_in_fixed_words(sweep, monkeypatch):  # noqa: F811
    def down() -> None:
        raise RuntimeError("connection to db-host:5432 refused")

    monkeypatch.setattr(stores, "_store_factory", down)
    answers = [_answer(get(sweep.reader)), _answer(get(sweep.reader, "/bsw-1"))]
    words = {"detail": "the build sweep store cannot be read now; try again later"}
    assert answers == [(503, "jobs.unavailable", words)] * 2


def test_a_table_without_a_job_store_is_a_typed_refusal(sweep, monkeypatch):  # noqa: F811
    from umrs.api import workflow_build_sweeps as sweeps
    from umrs.api import workflows

    _body, answer = _committed(sweep)
    from unittest.mock import patch

    monkeypatch.setattr(sweeps, "_table_jobs", sweep.real_table_jobs)
    words = {"detail": "the job store cannot be read now; try again later"}
    # A nested patch: the ``wf`` fixture patches this name too, and a
    # monkeypatch would be undone after it and leave its double installed.
    with patch.object(workflows, "get_optional_job_store", return_value=None):
        served = _answer(get(sweep.reader, "/" + answer["sweep_id"]))
    assert served == (503, "jobs.unavailable", words)
