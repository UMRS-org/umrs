"""ADR-115 D-7 (slice S4): a workflow's ``selection`` block and the frozen
input manifest a run is pinned to.

The second half of this file is adversarial: each test tries to run a
workflow on bytes other than the ones selected, and asserts the named
refusal.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_workflow_plans import CODE, _h, _step_env_clean, _Store
from umrs.pipeline_sdk.step import StepContext
from umrs.server import workflow_selection as sel
from umrs.server.step_executor import StepExecutionError
from umrs.server.step_staging import (
    STAGE_REQUEST_METADATA_KEY,
    build_stage_plan,
    register_bucket_registry,
    stage_request,
)
from umrs.server.workflow_selection import SelectionRefused

from umrs_protocol.errors import SELECTION_ERRORS, known_error_codes

BUCKET = "alice.p.a"
SHA_A, SHA_B = "a" * 64, "b" * 64


# ── a fake store: objects, their provenance rows, who may read a bucket ────


@dataclass
class _Row:
    sha256: str | None
    sha256_state: str
    size: int
    legacy: bool = False


@dataclass
class _World:
    """What the server would read: ``objects[(bucket, key)] = (etag, size)``
    and ``rows[(bucket, key, etag)]``."""

    objects: dict[tuple[str, str], tuple[str, int]] = field(default_factory=dict)
    rows: dict[tuple[str, str, str], _Row] = field(default_factory=dict)
    readable: set[str] = field(default_factory=lambda: {BUCKET})
    heads: list[tuple[str, str]] = field(default_factory=list)

    def put(self, key: str, etag: str, size: int, sha: str | None, state="verified", bucket=BUCKET):
        self.objects[(bucket, key)] = (etag, size)
        if sha is not None or state != "verified":
            self.rows[(bucket, key, etag)] = _Row(sha, state, size)

    def replace(self, key: str, etag: str, size: int, bucket=BUCKET):
        """Other bytes at the same key; no provenance for the new version."""
        self.objects[(bucket, key)] = (etag, size)

    def _live(self, bucket: str, key: str):
        self.heads.append((bucket, key))
        return self.objects.get((bucket, key))

    def _rows(self, refs):
        out = {}
        for bucket, key, etag in refs:
            if etag:
                row = self.rows.get((bucket, key, etag))
            else:
                row = next(
                    (r for (b, k, _e), r in self.rows.items() if (b, k) == (bucket, key)), None
                )
            out[(bucket, key)] = row or _Row(None, "pending", 0, legacy=True)
        return out

    def reader(self) -> sel.Reader:
        return sel.Reader(
            readable=lambda bucket: bucket in self.readable, live=self._live, rows=self._rows
        )


@pytest.fixture
def world():
    w = _World()
    w.put("cam_a/v1.mp4", "e1", 10, SHA_A)
    w.put("cam_a/v2.mp4", "e2", 20, SHA_B)
    return w


def _ref(key: str, bucket: str = BUCKET) -> str:
    return f"s3://{bucket}/{key}"


def _decl(**extra: Any) -> sel.Declaration:
    return sel.parse_declaration({"param": "videos", "form": "refs", **extra})


def _freeze(world: _World, refs: list[str], expected: str | None = None, **decl: Any):
    value: Any = refs if expected is None else {"refs": refs, "selection_digest": expected}
    return sel.freeze(_decl(**decl), sel.parse_request(value), world.reader())


class _Named:
    """``with _Named("x"):`` asserts a ``selection.x`` refusal."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> _Named:
        return self

    def __exit__(self, exc_type, exc, _tb) -> bool:
        assert exc_type is SelectionRefused, f"expected selection.{self.name}, got {exc!r}"
        assert exc.code == f"selection.{self.name}", exc.code
        return True


# ── the declaration ────────────────────────────────────────────────────────


def test_a_full_declaration_parses():
    declared = sel.parse_declaration(
        {
            "param": "videos",
            "form": "refs",
            "accept": [".MP4"],
            "max_items": 5,
            "max_total_bytes": 100,
            "mode": "one_run",
        }
    )
    assert declared.accept == (".mp4",) and declared.max_items == 5
    assert declared.max_total_bytes == 100 and declared.mode == "one_run"


@pytest.mark.parametrize(
    "block",
    [
        "videos",
        {"form": "refs"},
        {"param": "videos"},
        {"param": "videos", "form": "names"},
        {"param": "_input_manifest", "form": "refs"},
        {"param": "project_id", "form": "refs"},
        {"param": "videos", "form": "refs", "accept": ["mp4"]},
        {"param": "videos", "form": "refs", "max_items": 0},
        {"param": "videos", "form": "refs", "max_items": True},
        {"param": "videos", "form": "refs", "max_total_bytes": -1},
        {"param": "videos", "form": "refs", "max_bytes": 1, "max_total_bytes": 1},
        {"param": "videos", "form": "refs", "mode": "fan_out"},
        {"param": "videos", "form": "refs", "chunk_items": 5},
        {"param": "videos", "form": "refs", "mode": "chunked", "chunk_items": 0},
        {"param": "videos", "form": "refs", "selection_digest": "sha256:xyz"},
        {"param": "videos", "form": "refs", "max_itmes": 3},
    ],
)
def test_a_bad_declaration_is_refused_by_name(block):
    with _Named("invalid_declaration"):
        sel.parse_declaration(block)


def _workflow(selection: dict | None, stage_params: list[str] | None = None) -> dict:
    root: dict[str, Any] = {"name": "s1", "entrypoint": "steps:S1", "depends_on": []}
    if stage_params is not None:
        root["stage_inputs"] = {"params": stage_params}
    late = {
        "name": "s2",
        "entrypoint": "steps:S2",
        "depends_on": ["s1"],
        "stage_inputs": {"params": ["late_only"]},
    }
    out: dict[str, Any] = {
        "name": "sel",
        "version": "1.0.0",
        "description": "selection test",
        "source": {"type": "local_path", "path": "."},
        "steps": [root, late],
    }
    if selection is not None:
        out["selection"] = selection
    return out


def test_registration_needs_the_refs_parameter_staged_by_a_root_step():
    sel.check_registration(_workflow(None))
    sel.check_registration(_workflow({"param": "videos", "form": "refs"}, ["videos"]))
    # A form "stems" step reads objects itself: nothing to stage.
    sel.check_registration(_workflow({"param": "only_videos", "form": "stems"}))
    for staged in (None, ["other"]):
        with _Named("invalid_declaration"):
            sel.check_registration(_workflow({"param": "videos", "form": "refs"}, staged))
    with _Named("invalid_declaration"):  # staged only by a later step
        sel.check_registration(_workflow({"param": "late_only", "form": "refs"}, ["x"]))


@pytest.fixture
def upload_root(tmp_path, monkeypatch):
    root = tmp_path / "state"
    root.mkdir()
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(root))
    return root


def _bundle(tmp_path: Path, definition: dict) -> str:
    path = tmp_path / f"upload-{len(list(tmp_path.glob('upload-*')))}.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("workflow.json", json.dumps(definition))
        zf.writestr("steps.py", "class S1:\n    pass\n\n\nclass S2:\n    pass\n")
    return str(path)


def test_an_upload_with_a_bad_selection_stores_nothing(tmp_path, upload_root):
    from umrs.server import file_handling as fh

    bad = _workflow({"param": "videos", "form": "refs", "max_itmes": 3}, ["videos"])
    outcome = fh.upload_workflow_bundle("alice", _bundle(tmp_path, bad), "sel")
    assert not outcome.ok and outcome.code == "selection.invalid_declaration"
    assert "max_itmes" in str(outcome.message)
    assert not list(upload_root.rglob("workflow.json"))

    good = _workflow({"param": "videos", "form": "refs"}, ["videos"])
    outcome = fh.upload_workflow_bundle("alice", _bundle(tmp_path, good), "sel")
    assert outcome.ok, outcome.message


# ── the request ────────────────────────────────────────────────────────────


def test_a_request_is_refs_with_an_optional_expected_digest():
    plain = sel.parse_request([_ref("a.mp4")])
    assert plain.refs == ((BUCKET, "a.mp4"),) and plain.expected is None
    bound = sel.parse_request({"refs": [_ref("a.mp4")], "selection_digest": "sha256:" + SHA_A})
    assert bound.expected == "sha256:" + SHA_A


@pytest.mark.parametrize(
    ("value", "name"),
    [
        ("s3://alice.p.a/a.mp4", "invalid"),
        ([], "invalid"),
        (["a.mp4"], "invalid"),  # a bare key: which bucket is a guess
        (["s3://alice.p.a/"], "invalid"),
        (["s3://alice.p.a/dir/"], "invalid"),
        (["s3://alice.p.a/a b.mp4"], "invalid"),
        (["s3://alice.p.a/a\u200b.mp4\n"], "invalid"),
        ([7], "invalid"),
        ({"refs": [_ref("a.mp4")], "selection_digest": "abc"}, "invalid"),
        ({"refs": [_ref("a.mp4")], "manifest": []}, "invalid"),
        ([_ref("a.mp4"), _ref("a.mp4")], "duplicate_ref"),
        ({"stems": ["a"]}, "refs_required"),
        ({"input_batch": ""}, "invalid"),
        ({"input_batch": "b-1", "refs": [_ref("a.mp4")]}, "invalid"),
    ],
)
def test_a_request_the_server_cannot_read_as_objects_is_refused(value, name):
    with _Named(name):
        sel.parse_request(value)


# ── stems ──────────────────────────────────────────────────────────────────


def test_stems_are_basenames_without_the_last_suffix():
    refs = [(BUCKET, "cam_a/v1.mp4"), (BUCKET, "cam_a/v2.tar.gz")]
    assert sel.stems_of(refs) == ["v1", "v2.tar"]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("cam_a/20260330_000001.mp4", "cam_b/20260330_000001.mp4"),  # two cameras
        ("a/clip.mp4", "a/clip.mov"),  # one stem, two containers
        ("a/Clip.mp4", "b/clip.mp4"),  # case
        ("a/caf\u00e9.mp4", "b/cafe\u0301.mp4"),  # composed and decomposed
        ("a/\uff56\uff11.mp4", "b/v1.mp4"),  # full-width and ASCII
    ],
)
def test_two_refs_with_one_stem_collide_after_normalisation(first, second):
    with _Named("stem_collision"):
        sel.stems_of([(BUCKET, first), (BUCKET, second)])


def test_a_stems_selection_collides_before_any_object_is_read(world):
    refs = [_ref("cam_a/v1.mp4"), _ref("cam_b/V1.mp4")]
    with _Named("stem_collision"):
        _freeze(world, refs, form="stems")
    assert world.heads == []
    # The same two objects are a fine "refs" selection: keys tell them apart.
    world.put("cam_b/V1.mp4", "e3", 5, SHA_A)
    assert len(_freeze(world, refs)["items"]) == 2


# ── the manifest ───────────────────────────────────────────────────────────


def test_the_manifest_lists_what_the_server_read(world):
    manifest = _freeze(world, [_ref("cam_a/v2.mp4"), _ref("cam_a/v1.mp4")])
    assert manifest["items"] == [
        {"bucket": BUCKET, "key": "cam_a/v1.mp4", "etag": "e1", "sha256": SHA_A, "bytes": 10},
        {"bucket": BUCKET, "key": "cam_a/v2.mp4", "etag": "e2", "sha256": SHA_B, "bytes": 20},
    ]
    assert manifest["digest"] == sel.manifest_digest(manifest["items"])
    assert manifest["digest"].startswith("sha256:") and len(manifest["digest"]) == 71
    assert (manifest["param"], manifest["form"], manifest["version"]) == ("videos", "refs", 1)


def test_the_digest_is_of_the_set_not_the_order(world):
    one = _freeze(world, [_ref("cam_a/v1.mp4"), _ref("cam_a/v2.mp4")])
    two = _freeze(world, [_ref("cam_a/v2.mp4"), _ref("cam_a/v1.mp4")])
    assert one["digest"] == two["digest"]
    assert one["digest"] != _freeze(world, [_ref("cam_a/v1.mp4")])["digest"]


@pytest.mark.parametrize("state", ["pending", "mismatch"])
def test_an_object_that_is_not_verified_is_refused(world, state):
    world.put("cam_a/v3.mp4", "e3", 30, SHA_A, state=state)
    with _Named("input_unverified"):
        _freeze(world, [_ref("cam_a/v3.mp4")])


def test_an_object_the_server_never_hashed_is_refused(world):
    world.replace("cam_a/legacy.mp4", "e9", 9)
    with _Named("input_unverified"):
        _freeze(world, [_ref("cam_a/legacy.mp4")])


def test_a_legacy_object_that_object_verify_attested_can_be_selected(world):
    """Its origin stays ``legacy``; its hash is the server's own."""
    world.replace("cam_a/legacy.mp4", "e9", 9)
    world.rows[(BUCKET, "cam_a/legacy.mp4", "e9")] = _Row(SHA_A, "verified", 9, legacy=True)
    (item,) = _freeze(world, [_ref("cam_a/legacy.mp4")])["items"]
    assert item["sha256"] == SHA_A


def test_a_verified_row_without_a_hash_or_of_another_size_is_refused(world):
    world.rows[(BUCKET, "cam_a/v1.mp4", "e1")] = _Row(None, "verified", 10)
    with _Named("input_unverified"):
        _freeze(world, [_ref("cam_a/v1.mp4")])
    world.rows[(BUCKET, "cam_a/v1.mp4", "e1")] = _Row(SHA_A, "verified", 11)
    with _Named("input_unverified"):
        _freeze(world, [_ref("cam_a/v1.mp4")])


def test_a_missing_object_and_an_unreadable_bucket_are_refused(world):
    with _Named("object_missing"):
        _freeze(world, [_ref("cam_a/gone.mp4")])
    world.put("x.mp4", "e7", 1, SHA_A, bucket="bob.p.b")
    world.heads.clear()
    with _Named("bucket_denied"):
        _freeze(world, [_ref("cam_a/v1.mp4"), _ref("x.mp4", "bob.p.b")])
    assert world.heads == []  # nothing is read before every bucket is admitted


def test_the_declared_limits_hold(world):
    refs = [_ref("cam_a/v1.mp4"), _ref("cam_a/v2.mp4")]
    with _Named("too_many_items"):
        _freeze(world, refs, max_items=1)
    with _Named("too_large"):
        _freeze(world, refs, max_total_bytes=29)
    assert _freeze(world, refs, max_total_bytes=30, max_items=2)
    world.put("cam_a/notes.txt", "e5", 1, SHA_A)
    with _Named("extension_refused"):
        _freeze(world, [_ref("cam_a/notes.txt")], accept=[".mp4"])
    world.put("cam_a/UP.MP4", "e6", 1, SHA_A)
    assert _freeze(world, [_ref("cam_a/UP.MP4")], accept=[".mp4"])


def test_the_stage_cap_bounds_a_selection_without_a_declared_limit(world, monkeypatch):
    from umrs.server import step_staging

    monkeypatch.setattr(step_staging, "DEFAULT_CAPS", step_staging.StageCaps(max_in_bytes=25))
    with _Named("too_large"):
        _freeze(world, [_ref("cam_a/v1.mp4"), _ref("cam_a/v2.mp4")])


# ── a run's parameters ─────────────────────────────────────────────────────

_REFS_WF = _workflow({"param": "videos", "form": "refs", "accept": [".mp4"]}, ["videos"])
_STEMS_WF = _workflow({"param": "only_videos", "form": "stems"})


def test_admit_puts_refs_and_the_manifest_in_the_parameters(world):
    params = {"videos": {"refs": [_ref("cam_a/v1.mp4")]}, "bucket": BUCKET}
    out = sel.admit(_REFS_WF, params, world.reader)
    assert out["videos"] == [_ref("cam_a/v1.mp4")] and out["bucket"] == BUCKET
    assert out[sel.RESERVED_PARAM]["items"][0]["sha256"] == SHA_A
    assert sel.digest_of(out) == out[sel.RESERVED_PARAM]["digest"]
    assert "_input_manifest" not in params  # the caller's dict is not changed


def test_admit_hands_a_stems_workflow_stems_and_keeps_the_refs_in_the_manifest(world):
    out = sel.admit(_STEMS_WF, {"only_videos": [_ref("cam_a/v1.mp4")]}, world.reader)
    assert out["only_videos"] == ["v1"]
    assert out[sel.RESERVED_PARAM]["items"][0]["key"] == "cam_a/v1.mp4"


def test_a_run_without_a_selection_is_unchanged_and_unpinned(world):
    def no_reader():
        raise AssertionError("nothing to read")

    assert sel.admit(_REFS_WF, {"x": 1}, no_reader) == {"x": 1}
    assert sel.admit(_workflow(None), {"videos": ["anything"]}, no_reader) == {
        "videos": ["anything"]
    }
    assert sel.digest_of({"x": 1}) is None and sel.digest_of(None) is None


def test_an_internal_run_freezes_nothing_and_keeps_no_manifest():
    params = {"only_videos": "a,b", sel.RESERVED_PARAM: {"digest": "sha256:" + SHA_A}}
    out = sel.admit_run(_STEMS_WF, params, owner="alice", project=None, internal=True)
    assert out == {"only_videos": "a,b"}


# ── attempts to run on bytes other than the ones selected ──────────────────


def test_attempt_a_manifest_supplied_by_the_caller(world):
    forged = {"digest": "sha256:" + SHA_A, "items": [{"bucket": BUCKET, "key": "evil.mp4"}]}
    for workflow in (_REFS_WF, _workflow(None)):  # reserved for every workflow
        with _Named("manifest_reserved"):
            sel.admit(
                workflow,
                {"videos": [_ref("cam_a/v1.mp4")], "_input_manifest": forged},
                world.reader,
            )


def test_attempt_a_digest_supplied_by_the_caller_is_only_compared(world):
    honest = _freeze(world, [_ref("cam_a/v1.mp4")])["digest"]
    assert _freeze(world, [_ref("cam_a/v1.mp4")], expected=honest)["digest"] == honest
    with _Named("digest_mismatch"):
        _freeze(world, [_ref("cam_a/v1.mp4")], expected="sha256:" + "0" * 64)
    with _Named("digest_mismatch"):  # the digest of other objects
        _freeze(world, [_ref("cam_a/v2.mp4")], expected=honest)
    with _Named("digest_mismatch"):  # a digest the workflow itself pins
        _freeze(world, [_ref("cam_a/v2.mp4")], selection_digest=honest)


def test_attempt_select_a_pending_object(world):
    world.put("cam_a/big.mp4", "abc-3", 99, SHA_A, state="pending")  # multipart, not re-hashed
    with _Named("input_unverified"):
        sel.admit(_REFS_WF, {"videos": [_ref("cam_a/big.mp4")]}, world.reader)


def test_attempt_swap_an_object_before_the_selection_is_frozen(world):
    world.replace("cam_a/v1.mp4", "e1-swapped", 10)  # same size, other bytes
    with _Named("input_changed"):
        sel.admit(_REFS_WF, {"videos": [_ref("cam_a/v1.mp4")]}, world.reader)


def test_attempt_swap_then_reverify_changes_the_digest(world):
    before = _freeze(world, [_ref("cam_a/v1.mp4")])["digest"]
    world.put("cam_a/v1.mp4", "e1-new", 10, SHA_B)  # other bytes, verified again
    after = _freeze(world, [_ref("cam_a/v1.mp4")])
    assert after["digest"] != before and after["items"][0]["sha256"] == SHA_B
    with _Named("digest_mismatch"):
        _freeze(world, [_ref("cam_a/v1.mp4")], expected=before)


def test_attempt_a_key_in_a_bucket_the_caller_cannot_read(world):
    world.put("secret.mp4", "e8", 3, SHA_A, bucket="bob.p.b")  # exists and is verified
    with _Named("bucket_denied"):
        sel.admit(_REFS_WF, {"videos": [_ref("secret.mp4", "bob.p.b")]}, world.reader)
    world.heads.clear()
    with _Named("bucket_denied"):  # a key that does not exist reads the same
        sel.admit(_REFS_WF, {"videos": [_ref("nope.mp4", "bob.p.b")]}, world.reader)
    assert world.heads == []


def test_attempt_two_stems_that_collide_after_normalisation(world):
    world.put("cam_b/V1.MP4", "e4", 5, SHA_B)
    with _Named("stem_collision"):
        sel.admit(
            _STEMS_WF,
            {"only_videos": [_ref("cam_a/v1.mp4"), _ref("cam_b/V1.MP4")]},
            world.reader,
        )


def test_attempt_stems_instead_of_refs(world):
    with _Named("refs_required"):
        sel.admit(_STEMS_WF, {"only_videos": {"stems": ["v1"]}}, world.reader)
    with _Named("invalid"):  # a list of stems is not a list of objects
        sel.admit(_STEMS_WF, {"only_videos": ["v1"]}, world.reader)


# ── the server's own reader ────────────────────────────────────────────────


@pytest.fixture
def _no_registry():
    register_bucket_registry(None)
    yield
    register_bucket_registry(None)


class _Heads:
    def __init__(self, objects: dict[tuple[str, str], dict]) -> None:
        self.objects = objects

    def head_object(self, *, Bucket, Key):  # noqa: N803 - boto3 shape
        return self.objects[(Bucket, Key)]


def test_the_store_reader_fails_closed(monkeypatch, _no_registry):
    from umrs.data_catalog import provenance
    from umrs.server import intent_proposal

    client = _Heads(
        {
            (BUCKET, "ok.mp4"): {"ETag": '"e1"', "ContentLength": 4},
            (BUCKET, "weak.mp4"): {"ETag": 'W/"e1"', "ContentLength": 4},
            (BUCKET, "nosize.mp4"): {"ETag": '"e1"'},
        }
    )
    monkeypatch.setattr(intent_proposal, "proposal_s3", lambda _params, _project: client)
    monkeypatch.setattr(provenance, "provenance_pool", lambda: None)
    reader = sel.store_reader("alice", "proj-a", {"bucket": BUCKET})
    assert reader.live(BUCKET, "ok.mp4") == ("e1", 4)
    for key in ("weak.mp4", "nosize.mp4", "gone.mp4"):
        assert reader.live(BUCKET, key) is None
    # No registry and no ownership row: nobody owns the bucket.
    assert reader.readable(BUCKET) is False and reader.readable("bob.p.b") is False
    # No provenance database: every object reads as never hashed.
    assert reader.rows([(BUCKET, "ok.mp4", "e1")])[(BUCKET, "ok.mp4")].legacy is True


def test_without_a_provenance_database_nothing_can_be_selected(monkeypatch, _no_registry):
    from umrs.data_catalog import provenance
    from umrs.server import intent_proposal, step_staging

    client = _Heads({(BUCKET, "ok.mp4"): {"ETag": '"e1"', "ContentLength": 4}})
    monkeypatch.setattr(intent_proposal, "proposal_s3", lambda _params, _project: client)
    monkeypatch.setattr(provenance, "provenance_pool", lambda: None)
    monkeypatch.setattr(step_staging, "bucket_owned_by", lambda _bucket, _owner: True)
    with _Named("input_unverified"):
        sel.admit_run(_REFS_WF, {"videos": [_ref("ok.mp4")]}, owner="alice", project="proj-a")


# ── staging: the run reads only the frozen version ─────────────────────────


class _StageS3:
    def __init__(self, etag: str, size: int) -> None:
        self.etag, self.size = etag, size

    def head_object(self, *, Bucket, Key):  # noqa: N803, ARG002 - boto3 shape
        return {"ContentLength": self.size, "ETag": f'"{self.etag}"'}


def _stage(world: _World, s3: _StageS3):
    params = sel.admit(_REFS_WF, {"videos": [_ref("cam_a/v1.mp4")]}, world.reader)
    spec = {"name": "s1", "stage_inputs": {"params": ["videos"]}}
    request = stage_request(spec, params, "alice")
    ctx = StepContext(
        s3=s3,
        input_bucket=BUCKET,
        input_keys=[],
        output_bucket=BUCKET + "-output",
        parent_output_bucket="",
        metadata={STAGE_REQUEST_METADATA_KEY: request},
        run_id="wf-0123456789ab",
    )
    return build_stage_plan(ctx, s3)


def test_staging_takes_the_frozen_version(world, _no_registry):
    plan = _stage(world, _StageS3("e1", 10))
    (obj,) = plan.objects
    assert (obj.key, obj.size, obj.etag) == ("cam_a/v1.mp4", 10, '"e1"')


@pytest.mark.parametrize(("etag", "size"), [("e1-swapped", 10), ("e1", 11)])
def test_attempt_swap_an_object_after_the_run_was_accepted(world, _no_registry, etag, size):
    with pytest.raises(StepExecutionError, match=r"selection\.input_changed"):
        _stage(world, _StageS3(etag, size))


def test_a_run_without_a_manifest_stages_as_before(_no_registry):
    request = stage_request(
        {"name": "s1", "stage_inputs": {"params": ["videos"]}},
        {"videos": [_ref("cam_a/v1.mp4")]},
        "alice",
    )
    assert "input_manifest" not in request
    sel.check_staged(None, [SimpleNamespace(bucket=BUCKET, key="k", etag="x", size=1)])


# ── the routes: plan signs the digest, commit and trigger freeze again ─────

_ROUTE_WF = {
    "name": "sel",
    "version": "1.0",
    "steps": [
        {
            "name": "s1",
            "entrypoint": "m:S1",
            "timeout_seconds": 600,
            "stage_inputs": {"params": ["videos"]},
        }
    ],
    "selection": {"param": "videos", "form": "refs", "accept": [".mp4"], "max_items": 3},
}


@pytest.fixture
def routes(monkeypatch, tmp_path, world):
    from umrs.api.workflows import router
    from umrs.server.workflow_execution_registry import reset_execution_registry_for_tests
    from umrs.server.workflow_registry_handler import register_workflow

    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", "plan-test-handshake")
    monkeypatch.setenv("UMRS_SECRET_KEY", "plan-signing-secret")
    _step_env_clean(monkeypatch)
    reset_execution_registry_for_tests()
    readers: list[str] = []

    def reader(owner, _project, _params):
        readers.append(owner)
        return world.reader()

    monkeypatch.setattr(sel, "store_reader", reader)
    store = _Store()
    with (
        patch(
            "umrs.server.workflow_registry_handler._catalog_path",
            return_value=str(tmp_path / "workflow_catalog.json"),
        ),
        patch("umrs.api.workflows.get_optional_job_store", return_value=store),
    ):
        workflow_dir = tmp_path / "sel"
        workflow_dir.mkdir()
        (workflow_dir / "workflow.json").write_text(json.dumps(_ROUTE_WF))
        register_workflow(
            workflow_name="sel",
            version="1.0",
            user_id="alice",
            source_path=str(workflow_dir),
            workflow_json=_ROUTE_WF,
        )
        app = FastAPI()
        app.include_router(router)
        yield TestClient(app), store, world, readers


def _post(client: TestClient, action: str, body: dict):
    return client.post(f"/umrs/workflows/sel/{action}", json=body, headers=_h())


def _plan(client: TestClient, videos: Any):
    return _post(client, "plan", {"parameters": {"videos": videos}})


def _commit(client: TestClient, plan: dict):
    return _post(client, "commit", {"signed": plan["signed"], "digest": plan["digest"]})


def _code(response) -> tuple[int, str]:
    return response.status_code, response.headers.get(CODE, "")


def test_a_plan_shows_and_signs_the_manifest(routes):
    client, store, _world, _ = routes
    r = _plan(client, [_ref("cam_a/v1.mp4")])
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["input_manifest"]["items"] == [
        {"bucket": BUCKET, "key": "cam_a/v1.mp4", "etag": "e1", "sha256": SHA_A, "bytes": 10}
    ]
    assert plan["input_manifest_digest"] == plan["input_manifest"]["digest"]
    assert plan["signed"]["input_manifest_digest"] == plan["input_manifest_digest"]
    assert plan["signed"]["parameters"] == {"videos": [_ref("cam_a/v1.mp4")]}
    assert store.jobs == {}


def test_a_commit_runs_on_the_planned_manifest(routes):
    client, store, _world, _ = routes
    plan = _plan(client, [_ref("cam_a/v1.mp4"), _ref("cam_a/v2.mp4")]).json()
    r = _commit(client, plan)
    assert r.status_code == 200, r.text
    assert r.json()["input_manifest_digest"] == plan["input_manifest_digest"]
    (job,) = store.jobs.values()
    params = job.spec["params"]
    assert params["videos"] == [_ref("cam_a/v1.mp4"), _ref("cam_a/v2.mp4")]
    assert params["_input_manifest"] == plan["input_manifest"]

    from umrs.api.workflow_auth import execution_payload_from_job

    assert execution_payload_from_job(job)["input_manifest_digest"] == plan["input_manifest_digest"]


def test_a_trigger_freezes_the_selection_and_reports_the_digest(routes):
    client, store, _world, readers = routes
    r = _post(client, "trigger", {"parameters": {"videos": [_ref("cam_a/v1.mp4")]}})
    assert r.status_code == 200, r.text
    (job,) = store.jobs.values()
    assert r.json()["input_manifest_digest"] == job.spec["params"]["_input_manifest"]["digest"]
    assert readers == ["alice"]  # read as the run owner


def test_the_execution_record_shows_the_digest():
    from umrs.server.workflow_execution_registry import ExecutionRecord

    manifest = {"digest": "sha256:" + SHA_A, "items": []}
    pinned = ExecutionRecord("wf-1", "sel", "alice", params={"_input_manifest": manifest})
    assert pinned.to_dict()["input_manifest_digest"] == "sha256:" + SHA_A
    assert ExecutionRecord("wf-2", "sel", "alice").to_dict()["input_manifest_digest"] is None


def test_attempt_swap_an_object_between_plan_and_commit(routes):
    client, store, world, _ = routes
    plan = _plan(client, [_ref("cam_a/v1.mp4")]).json()
    world.replace("cam_a/v1.mp4", "e1-swapped", 10)
    assert _code(_commit(client, plan)) == (409, "selection.input_changed")
    assert store.jobs == {}


def test_attempt_swap_and_reverify_between_plan_and_commit(routes):
    client, store, world, _ = routes
    plan = _plan(client, [_ref("cam_a/v1.mp4")]).json()
    world.put("cam_a/v1.mp4", "e1-new", 10, SHA_B)  # other bytes, honestly verified
    r = _commit(client, plan)
    assert _code(r) == (409, "workflows.plan_stale")
    assert "input_manifest_digest" in r.json()["detail"] and store.jobs == {}


def test_attempt_swap_an_object_between_the_commit_checks(routes, monkeypatch):
    """The commit route froze the planned manifest; the object is replaced
    (and verified) before the run handler freezes it again."""
    client, store, world, _ = routes
    plan = _plan(client, [_ref("cam_a/v1.mp4")]).json()
    calls: list[int] = []

    def reader(_owner, _project, _params):
        calls.append(1)
        if len(calls) == 2:  # the handler's read
            world.put("cam_a/v1.mp4", "e1-new", 10, SHA_B)
        return world.reader()

    monkeypatch.setattr(sel, "store_reader", reader)
    assert _code(_commit(client, plan)) == (409, "selection.digest_mismatch")
    assert len(calls) == 2 and store.jobs == {}


def test_attempt_edit_the_signed_digest_or_refs(routes):
    client, store, _world, _ = routes
    plan = _plan(client, [_ref("cam_a/v1.mp4")]).json()
    other = _plan(client, [_ref("cam_a/v2.mp4")]).json()
    forged = {
        **plan,
        "signed": {**plan["signed"], "input_manifest_digest": other["input_manifest_digest"]},
    }
    assert _code(_commit(client, forged)) == (403, "workflows.plan_invalid")
    forged = {
        **plan,
        "signed": {**plan["signed"], "parameters": {"videos": [_ref("cam_a/v2.mp4")]}},
    }
    assert _code(_commit(client, forged)) == (403, "workflows.plan_invalid")
    assert store.jobs == {}


@pytest.mark.parametrize(
    ("videos", "extra", "expected"),
    [
        (
            [_ref("cam_a/v1.mp4")],
            {"_input_manifest": {"digest": "sha256:" + "a" * 64}},
            (400, "selection.manifest_reserved"),
        ),
        (
            {"refs": [_ref("cam_a/v1.mp4")], "selection_digest": "sha256:" + "0" * 64},
            {},
            (409, "selection.digest_mismatch"),
        ),
        ([_ref("secret.mp4", "bob.p.b")], {}, (403, "selection.bucket_denied")),
        ([_ref("cam_a/gone.mp4")], {}, (404, "selection.object_missing")),
        ([_ref("cam_a/pending.mp4")], {}, (409, "selection.input_unverified")),
        ([_ref("cam_a/notes.txt")], {}, (400, "selection.extension_refused")),
        ({"input_batch": "b-1"}, {}, (409, "selection.input_batch_unavailable")),
        ([_ref(f"cam_a/v{n}.mp4") for n in range(4)], {}, (413, "selection.too_many_items")),
    ],
)
@pytest.mark.parametrize("action", ["trigger", "plan"])
def test_attempt_through_the_routes(routes, action, videos, extra, expected):
    client, store, world, _ = routes
    world.put("cam_a/pending.mp4", "p-2", 7, SHA_A, state="pending")
    r = _post(client, action, {"parameters": {"videos": videos, **extra}})
    assert _code(r) == expected, r.text
    assert store.jobs == {}


def test_attempt_through_zmq_run_workflow(routes):
    from umrs.server.job_tracking_handler import DurableJobCommandBackend
    from umrs.server.workflow_registry_handler import _handle_run_workflow

    _client, store, world, _ = routes
    backend = DurableJobCommandBackend(store)

    def run(params: dict) -> dict:
        payload = json.dumps({"workflow_name": "sel", "params": params})
        return json.loads(_handle_run_workflow("alice", payload, backend))

    world.replace("cam_a/v1.mp4", "e1-swapped", 10)
    refused = run({"videos": [_ref("cam_a/v1.mp4")]})
    assert (refused["status"], refused["code"]) == ("error", "selection.input_changed")
    forged = run({"videos": [_ref("cam_a/v2.mp4")], "_input_manifest": {"digest": "x"}})
    assert forged["code"] == "selection.manifest_reserved"
    assert store.jobs == {}
    ok = run({"videos": [_ref("cam_a/v2.mp4")]})
    assert ok["status"] == "ok" and ok["params"]["_input_manifest"]["items"][0]["etag"] == "e2"


def test_an_ingest_run_keeps_its_composed_parameters(routes, monkeypatch):
    from umrs.server import workflow_registry_handler as wrh

    _client, _store, _world, readers = routes
    seen: dict[str, Any] = {}

    def launch(**kwargs):
        seen.update(kwargs["params"])
        return (
            SimpleNamespace(execution_id="wf-x", durable_job_id=None, intent_id=None),
            kwargs["source_path"],
            1,
        )

    monkeypatch.setattr(wrh, "_launch_workflow_from_catalog", launch)
    payload = json.dumps(
        {"workflow_name": "sel", "params": {"videos": "a,b", "_input_manifest": {"digest": "x"}}}
    )
    answer = json.loads(wrh.run_ingest_workflow("alice", payload, event_project=None))
    assert answer["status"] == "ok", answer
    assert seen == {"videos": "a,b"} and readers == []


# ── the error family ───────────────────────────────────────────────────────


def test_every_refusal_has_a_registered_code():
    registered = known_error_codes()
    for name, http_status in sel._HTTP_STATUS.items():
        assert registered[f"selection.{name}"] == http_status
    assert set(SELECTION_ERRORS) == {f"selection.{name}" for name in sel._HTTP_STATUS}
