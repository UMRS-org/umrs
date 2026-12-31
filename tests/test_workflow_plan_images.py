"""ADR-139 D-3: a workflow plan signs the container image of each step.

``signed["step_images"]`` names, by step, the image reference the run would
resolve (the step's ``routing_hints.image``, else the site's platform step
image) and what the site's digest list records for it; ``digest`` is null
when the site records nothing, and a step that runs in no image is not
named. A commit resolves both again: another reference or another recorded
digest makes the plan stale.

Nothing here reaches a registry or a cluster: the digests are a local file.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from test_hpc_user_work_workflows import (  # noqa: F401 — fixtures
    _LANE_ENV,
    LISTED,
    _site,
    hpc,
)
from test_workflow_plans import CODE, _commit, _h, _plan, wf  # noqa: F401 — fixture
from umrs import workflow_plans
from umrs.server import step_trust
from umrs.server import workflow_runner as runner
from umrs.shared import hpc_user_work_access as access

IMAGE = _LANE_ENV["UMRS_STEP_IMAGE"]
RECORDED = {"x86_64": {"image_id": "a" * 64, "archive_sha256": "b" * 64}}
STALE = (409, "workflows.plan_stale", "the plan no longer matches (step_images changed)")


def _record(monkeypatch, tmp_path: Any, digests: Any) -> None:
    """The site publishes *digests* as its step image digest list."""
    path = tmp_path / "image-digests.json"
    path.write_text(json.dumps(digests))
    site = _site()
    site.step_executor = SimpleNamespace(image_digests=str(path))
    monkeypatch.setattr(access, "current_site", lambda: site)


def _outcome(response: Any) -> tuple[int, str | None, str]:
    detail = str(response.json().get("detail") or "")
    return response.status_code, response.headers.get(CODE), detail[: len(STALE[2])]


# ── what is signed ─────────────────────────────────────────────────────────


def test_a_step_with_no_known_digest_signs_its_reference_and_a_null_digest(hpc):  # noqa: F811
    client, _store, _ = hpc
    plan = _plan(client, project=LISTED)
    unknown = {"ref": IMAGE, "digest": None}
    assert plan["signed"]["step_images"] == {"s1": unknown, "s2": unknown}
    assert [step["image"] for step in plan["steps"]] == [unknown, unknown]


def test_a_digest_the_site_records_is_signed_with_the_reference(hpc, monkeypatch):  # noqa: F811
    client, _store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED, "other:1": {"x86_64": {}}})
    plan = _plan(client, project=LISTED)
    known = {"ref": IMAGE, "digest": RECORDED}
    assert plan["signed"]["step_images"] == {"s1": known, "s2": known}


def test_a_run_in_the_servers_own_process_names_no_image(wf):  # noqa: F811
    client, _store, _ = wf
    plan = _plan(client)
    rows = ["image" in step for step in plan["steps"]]
    assert (plan["signed"]["step_images"], rows) == (None, [False, False])


@pytest.mark.parametrize("digests", ["not json", "[1, 2]", json.dumps({IMAGE: "x"})])
def test_an_unreadable_digest_list_is_no_known_digest(hpc, monkeypatch, digests):  # noqa: F811
    client, _store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {})
    (tmp_path / "image-digests.json").write_text(digests)
    plan = _plan(client, project=LISTED)
    assert plan["signed"]["step_images"]["s1"] == {"ref": IMAGE, "digest": None}


def test_a_step_that_names_its_own_image_signs_that_reference(monkeypatch):
    monkeypatch.setenv("UMRS_STEP_IMAGE", IMAGE)
    own = {"name": "s", "routing_hints": {"image": "site/tool:2"}}
    found = (
        workflow_plans._step_image(own, "slurm", {"site/tool:2": RECORDED}),
        workflow_plans._step_image({"name": "s"}, "slurm-remote", {}),
        workflow_plans._step_image(own, "inproc", {}),
    )
    assert found == (
        {"ref": "site/tool:2", "digest": RECORDED},
        {"ref": IMAGE, "digest": None},
        None,
    )


# ── the commit ─────────────────────────────────────────────────────────────


def test_another_image_reference_at_commit_makes_the_plan_stale(hpc, monkeypatch):  # noqa: F811
    client, store, _ = hpc
    plan = _plan(client, project=LISTED)
    monkeypatch.setenv("UMRS_STEP_IMAGE", "localhost/umrs-step:ffffffffffff")
    r = _commit(client, plan, project=LISTED)
    assert (_outcome(r), store.jobs) == (STALE, {})


@pytest.mark.parametrize(
    "later",
    [
        {IMAGE: {"x86_64": {"image_id": "c" * 64, "archive_sha256": "b" * 64}}},
        {},
    ],
)
def test_another_recorded_digest_at_commit_makes_the_plan_stale(hpc, monkeypatch, later):  # noqa: F811
    """The same tag now names other content, or the site no longer records
    what the plan signed."""
    client, store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    plan = _plan(client, project=LISTED)
    _record(monkeypatch, tmp_path, later)
    r = _commit(client, plan, project=LISTED)
    assert (_outcome(r), store.jobs) == (STALE, {})


def test_an_unchanged_image_commits(hpc, monkeypatch):  # noqa: F811
    client, store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    r = _commit(client, _plan(client, project=LISTED), project=LISTED)
    assert (r.status_code, len(store.jobs)) == (200, 1), r.text


# ── plans signed before the field ──────────────────────────────────────────


def test_a_plan_signed_before_the_field_commits_as_before(hpc, monkeypatch):  # noqa: F811
    """It carries no ``step_images`` key, so there is nothing to compare,
    whatever the site records now. Such a plan is at most 15 minutes old."""
    client, store, tmp_path = hpc
    plan = _plan(client, project=LISTED)
    signed = {k: v for k, v in plan["signed"].items() if k != "step_images"}
    earlier = {"signed": signed, "digest": workflow_plans.plan_digest(signed)}
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    r = _commit(client, earlier, project=LISTED)
    assert (r.status_code, len(store.jobs)) == (200, 1), r.text


@pytest.mark.parametrize(
    ("signed", "fresh", "stale"),
    [
        ({}, {"step_images": {"s": {"ref": "a", "digest": None}}}, []),
        ({"step_images": None}, {"step_images": {"s": {"ref": "a"}}}, ["step_images"]),
        ({"step_images": {"s": {"ref": "a"}}}, {"step_images": None}, ["step_images"]),
        ({"step_images": None}, {"step_images": None}, []),
    ],
)
def test_only_signed_step_images_are_compared(signed, fresh, stale):
    assert workflow_plans.stale_fields(signed, fresh) == stale


def test_only_the_digests_of_the_site_file_are_signed():
    """The site's file is the server's own; a plan goes back to its caller."""
    from umrs.workflow_plans import _recorded_digest

    entry = {
        "x86_64": {"image_id": "sha256:aa", "archive_sha256": "bb", "path": "/srv/x"},
        "aarch64": {"note": "none"},
        "bad": "text",
    }
    assert (
        _recorded_digest(entry),
        _recorded_digest({}),
        _recorded_digest("text"),
    ) == ({"x86_64": {"image_id": "sha256:aa", "archive_sha256": "bb"}}, None, None)


def test_an_empty_value_in_the_site_file_is_not_a_digest():
    from umrs.workflow_plans import _recorded_digest

    blank = {"x86_64": {"image_id": "", "archive_sha256": "  "}}
    half = {"x86_64": {"image_id": "aa", "archive_sha256": ""}}
    found = (_recorded_digest(blank), _recorded_digest(half))
    assert found == (None, {"x86_64": {"image_id": "aa"}})


# ── a second commit of a plan that already started its run ─────────────────


def test_a_repeated_commit_answers_its_run_after_the_image_was_rolled(hpc, monkeypatch):  # noqa: F811
    """The site's digest file is rewritten after the run started: the run
    is what it was, and the plan id still answers it (ADR-105 D-4)."""
    client, store, tmp_path = hpc
    _record(monkeypatch, tmp_path, {IMAGE: RECORDED})
    plan = _plan(client, project=LISTED)
    first = _commit(client, plan, project=LISTED)
    _record(monkeypatch, tmp_path, {IMAGE: {"x86_64": {"image_id": "c" * 64}}})
    again = _commit(client, plan, project=LISTED)
    assert (first.status_code, again.status_code, len(store.jobs)) == (200, 200, 1), again.text
    assert again.json()["execution_id"] == first.json()["execution_id"]


# ── the image a step names ─────────────────────────────────────────────────

OWN = "site/tool:2"


def _hint(tmp_path: Any, image: Any) -> None:
    """Step s1 of the registered workflow names *image* itself."""
    path = tmp_path / "relax" / "workflow.json"
    document = json.loads(path.read_text())
    document["steps"][0]["routing_hints"]["image"] = image
    path.write_text(json.dumps(document))


def _post_plan(client: Any) -> Any:
    body = {"parameters": {"steps": 3}}
    return client.post("/umrs/workflows/relax/plan", json=body, headers=_h(project=LISTED))


def test_an_allowed_image_a_step_names_is_signed_and_commits(hpc, monkeypatch):  # noqa: F811
    client, store, tmp_path = hpc
    monkeypatch.setenv("UMRS_STEP_ALLOWED_IMAGES", OWN)
    _record(monkeypatch, tmp_path, {OWN: RECORDED})
    _hint(tmp_path, OWN)
    plan = _plan(client, project=LISTED)
    r = _commit(client, plan, project=LISTED)
    assert plan["signed"]["step_images"] == {
        "s1": {"ref": OWN, "digest": RECORDED},
        "s2": {"ref": IMAGE, "digest": None},
    }
    assert (r.status_code, len(store.jobs)) == (200, 1), r.text


@pytest.mark.parametrize("image", ["evil/img:1", "", "  ", 5, False, {"a": 1}])
def test_an_image_the_run_would_refuse_is_refused_when_planned(hpc, monkeypatch, image):  # noqa: F811
    """With the run's own words and audit reason, before anybody approves."""
    from test_gated_trigger import _audit_sink

    client, store, tmp_path = hpc
    _hint(tmp_path, image)
    sink = _audit_sink(monkeypatch)
    r = _post_plan(client)
    (event,) = sink.events()
    found = (r.status_code, r.headers.get(CODE), r.json()["detail"], store.jobs)
    said = step_trust.step_image_refusal(image, "slurm")
    assert found == (409, "workflows.lane_unavailable", said, {})
    assert (event["details"]["reason"], event["details"]["stage"]) == ("image_not_allowed", "plan")


def test_the_plan_signs_the_reference_the_runner_resolves(hpc, monkeypatch):  # noqa: F811
    """The runner's own function over the same specs and environment."""
    client, _store, tmp_path = hpc
    monkeypatch.setenv("UMRS_STEP_ALLOWED_IMAGES", OWN)
    _hint(tmp_path, OWN)
    signed = _plan(client, project=LISTED)["signed"]["step_images"]
    document = json.loads((tmp_path / "relax" / "workflow.json").read_text())
    routed: dict[str, Any] = {}
    for spec in document["steps"]:
        decision: dict[str, Any] = {}
        runner._apply_routing_overrides(spec, decision)
        routed[spec["name"]] = decision["image"]
    assert {name: image["ref"] for name, image in signed.items()} == routed
    assert routed == {"s1": OWN, "s2": IMAGE}


# ── steps the server resolves no image for ─────────────────────────────────

WIDE = {"node_count": 2, "gpus_per_node": 4}
TEMPLATE = {"name": "t1", "entrypoint": "umrs.pipeline_sdk.none:Publish"}


def _mixed(tmp_path: Any) -> None:
    """s1 untyped and s2 of two nodes are uploaded code on the HPC lane; t1
    is platform code in the server's process; g1 is a manual gate."""
    path = tmp_path / "relax" / "workflow.json"
    document = json.loads(path.read_text())
    document["steps"][1]["resources"] = WIDE
    document["steps"] += [TEMPLATE, {"name": "g1", "gate": True}]
    path.write_text(json.dumps(document))


def test_only_the_steps_that_run_in_an_image_are_named(hpc):  # noqa: F811
    client, _store, tmp_path = hpc
    _mixed(tmp_path)
    plan = _plan(client, project=LISTED)
    lanes = {step["name"]: step["lane"] for step in plan["steps"]}
    named = {step["name"] for step in plan["steps"] if "image" in step}
    signed = plan["signed"]
    assert (lanes["s2"], lanes["t1"], named) == ("slurm", "inproc", {"s1", "s2"})
    assert (set(signed["step_images"]), set(signed["step_topology"])) == ({"s1", "s2"}, {"s2"})


@pytest.mark.parametrize("lane", ["remote", "router", "inproc", "subprocess"])
def test_a_lane_the_server_resolves_no_image_for_names_none(monkeypatch, lane):
    """Pool workers run the image they were started with."""
    monkeypatch.setenv("UMRS_STEP_IMAGE", IMAGE)
    assert workflow_plans._step_image({"name": "s"}, lane, {IMAGE: RECORDED}) is None


def test_a_site_without_a_platform_image_signs_no_empty_reference(monkeypatch):
    monkeypatch.delenv("UMRS_STEP_IMAGE", raising=False)
    own = {"name": "s", "routing_hints": {"image": OWN}}
    found = (
        workflow_plans._step_image({"name": "s"}, "slurm", {}),
        workflow_plans._step_image({"name": "s"}, "podman", {}),
        workflow_plans._step_image(own, "pool", {}),
    )
    assert found == (None, None, {"ref": OWN, "digest": None})


# ── the digest file is read only when it is needed ─────────────────────────


def _count_reads(monkeypatch) -> list[int]:
    reads: list[int] = []
    real = workflow_plans._known_image_digests

    def counted() -> dict[str, Any]:
        reads.append(1)
        return real()

    monkeypatch.setattr(workflow_plans, "_known_image_digests", counted)
    return reads


def test_a_run_in_the_servers_own_process_does_not_read_the_digest_file(wf, monkeypatch):  # noqa: F811
    client, _store, _ = wf
    reads = _count_reads(monkeypatch)
    _plan(client)
    assert reads == []


def test_the_digest_file_is_read_once_for_a_quote(hpc, monkeypatch):  # noqa: F811
    client, _store, _ = hpc
    reads = _count_reads(monkeypatch)
    _plan(client, project=LISTED)
    assert reads == [1]
