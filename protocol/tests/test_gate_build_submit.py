"""``submit <wd> build`` with a signed build message (gate version 6, ADR-141).

The gate runs in-process against a scratch home, a fake Slurm and keys made
at test time; ``ssh-keygen`` checks every signature for real.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import gate_build_kit as kit
import pytest

from umrs_protocol import hpc_gate as g


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> kit.World:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return kit.make_world(tmp_path)


def _refused(result: kit.Result) -> str:
    assert result.code == g.EXIT_REFUSED, result
    return str(result.err["error"])


def _staged(world: kit.World, **over: Any) -> tuple[dict[str, Any], str]:
    body = world.body(**over)
    return body, world.staged(body)


def test_a_build_is_queued_and_logged_with_its_plan(world: kit.World) -> None:
    body, wd = _staged(world)
    bid = g.intent_id(g.canonical_bytes(body, True))
    done = world.submit_build(body, wd)
    detail = world.log_details()[-1]
    assert done.code == 0, done
    assert set(done.out) == {"job_id", "wd", "step", "log_head", "build_id"}
    assert (done.out["job_id"], done.out["step"], done.out["build_id"]) == ("4242", "build", bid)
    assert detail.startswith(f"build={bid} plan={kit.PLAN} step=build wd={wd} job=4242 signer=")
    assert len(detail.encode()) < g.DETAIL_CAP


def test_the_gate_writes_the_checksum_list_and_the_script(world: kit.World) -> None:
    body, wd = _staged(world)
    assert world.submit_build(body, wd).code == 0
    base = Path(os.path.realpath(world.root / "work")) / wd
    listing = (base / "src.sha256").read_bytes()
    script = (base / "job.sbatch").read_text()
    assert listing == g.build_src_list(body)
    assert (
        listing.decode().splitlines()[0]
        == f"{kit.sha(kit.SRC['CMakeLists.txt'])}  ./CMakeLists.txt"
    )
    assert script.startswith("#!/bin/bash -p\n#SBATCH --job-name=umrs-gated-")
    held = (
        hashlib.sha256(listing).hexdigest(),
        '[[ ! -e "${_p}" && ! -L "${_p}" ]] || _no absent',
        str(world.home),
        str(base.parent),
    )
    assert list(filter(script.__contains__, held)) == list(held)
    absent = ((base / "input.json").exists(), (base / "in" / "manifest.json").exists())
    assert absent == (False, False)


def test_later_verbs_read_a_build_like_a_run(world: kit.World) -> None:
    body, wd = _staged(world)
    assert world.submit_build(body, wd).code == 0
    bid = g.intent_id(g.canonical_bytes(body, True))
    stored = json.loads((world.root / "state" / "intents" / bid / "intent.json").read_text())
    looked = world.run(f"lookup {bid} build")
    assert set(stored) == {"payload", "signature"}
    assert g.parse_strict(base64.b64decode(stored["payload"])) == body
    assert (looked.code, looked.out["job_id"], looked.out["wd"]) == (0, "4242", wd)
    assert _refused(world.run(f"mkwd {bid} build")) == "replayed"


def test_a_finished_build_is_read_collected_and_removed_like_a_step(world: kit.World) -> None:
    body, wd = _staged(world)
    assert world.submit_build(body, wd).code == 0
    base = Path(os.path.realpath(world.root / "work")) / wd
    report = b'{"outcome":"built","type":"build-report","v":1}'
    pub = base / "out" / kit.OUT_BUCKET
    for made in (pub / "artefact", base / "build" / "b", base / "ns"):
        made.mkdir(parents=True)
    (base / "reply" / "output.json").write_bytes(report)
    (pub / "build.log").write_bytes(b"log")
    (pub / "artefact" / "artefact.tar").write_bytes(b"tar")
    (world.tmp / "slurm" / "sacct.out").write_text("COMPLETED\n")
    reply = world.run(f"read-reply {wd}")
    collected = world.run(f"collect-out {wd}")
    removed = world.run(f"rmwd {wd}")
    with tarfile.open(fileobj=io.BytesIO(collected.raw)) as tar:
        names = tar.getnames()
    assert (reply.code, reply.out) == (0, report)
    assert names == [f"{kit.OUT_BUCKET}/artefact/artefact.tar", f"{kit.OUT_BUCKET}/build.log"]
    assert (removed.out, base.exists()) == ({"removed": True}, False)


def test_a_build_and_any_other_key_is_a_bad_envelope(world: kit.World) -> None:
    body, wd = _staged(world)
    inner = world.envelope(body)
    grant = {"build": inner, "grant": inner, "run_spec": "", "workflow_steps": ""}
    extra = {"build": inner, "endpoint_credential": {}}
    flat = {"build": inner, **inner}
    assert [_refused(world.submit(wd, env)) for env in (grant, extra, flat)] == ["bad_envelope"] * 3
    assert _refused(world.submit(wd, {"build": "x"})) == "bad_envelope"
    assert _refused(world.submit(wd, {"build": {**inner, "more": 1}})) == "bad_envelope"
    assert _refused(world.submit(wd, {"build": {"payload": inner["payload"]}})) == "not_signed"
    assert world.submit_build(body, wd).code == 0


def test_a_build_message_is_only_ever_step_build(world: kit.World) -> None:
    body, wd = _staged(world)
    inner = world.envelope(body)
    intent = kit.intent_body(site_profile_sha256=world.profile_sha)
    iid = g.intent_id(g.canonical_bytes(intent, True))
    other = world.run(f"mkwd {iid} a").out["wd"]
    assert _refused(world.submit(other, {"build": inner}, step="a")) == "wrong_step"
    assert world.submit_build(body, wd).code == 0


def _intent_refusal(world: kit.World, step: str) -> str:
    """How far an ordinary intent for ``step`` gets with its source staged
    and no image archive at the site."""
    intent = kit.intent_body(step=step, site_profile_sha256=world.profile_sha)
    wd = world.run(f"mkwd {g.intent_id(g.canonical_bytes(intent, True))} {step}").out["wd"]
    staged = world.run(f"stage-in {wd}", kit.tar_of({"src/pkg/step.py": kit.STEP_SOURCE}))
    assert staged.code == 0, staged
    return _refused(world.submit(wd, world.envelope(intent, "intent"), step=step))


def test_an_intent_step_may_be_named_build(world: kit.World) -> None:
    """The name ``build`` is no reserved word: an intent step of that name is
    checked exactly as any other, up to the image this site does not hold."""
    assert (_intent_refusal(world, "build"), _intent_refusal(world, "a")) == (
        "image_absent",
        "image_absent",
    )


def test_a_build_payload_is_never_accepted_as_an_intent(world: kit.World) -> None:
    body, wd = _staged(world)
    as_build, as_intent = world.envelope(body), world.envelope(body, "intent")
    grant = {"grant": as_build, "run_spec": "", "workflow_steps": ""}
    assert _refused(world.submit(wd, as_build)) == "bad_signature"
    assert _refused(world.submit(wd, as_intent)) == "bad_schema"
    assert world.submit(wd, grant).code == g.EXIT_REFUSED
    assert not (world.tmp / "slurm" / "sbatch.calls").exists()
    assert world.submit_build(body, wd).code == 0


def test_a_build_must_be_signed_under_its_own_namespace(world: kit.World) -> None:
    body, wd = _staged(world)
    as_intent = {"build": world.envelope(body, "intent")}
    as_control = {"build": world.envelope(body, "control")}
    assert _refused(world.submit(wd, as_intent)) == "bad_signature"
    assert _refused(world.submit(wd, as_control)) == "bad_signature"
    assert world.log_details()[-1] == "bad_signature: before a valid signature"


BINDINGS = [
    ({"site": "s2"}, "wrong_site"),
    ({"principal": "bob"}, "wrong_principal"),
    ({"login": "zz-nobody"}, "wrong_login"),
    ({"site_profile_sha256": "0" * 64}, "profile_mismatch"),
    ({"account": "acct9"}, "account_not_held"),
    ({"plan_digest": ""}, "bad_schema"),
    ({"type": "intent"}, "bad_schema"),
    (
        {"resources": {"partition": "gpu", "cpus": 4, "mem": "", "time": 600}},
        "resource_not_allowed",
    ),
    (
        {"resources": {"partition": "cpu", "cpus": 9, "mem": "", "time": 600}},
        "resource_not_allowed",
    ),
    (
        {"resources": {"partition": "cpu", "cpus": 4, "mem": "", "time": 3601}},
        "resource_not_allowed",
    ),
    (
        {"resources": {"partition": "cpu", "cpus": 4, "mem": "8G", "time": 600}},
        "resource_not_allowed",
    ),
]


@pytest.mark.parametrize(("over", "name"), BINDINGS, ids=[str(i) for i in range(len(BINDINGS))])
def test_a_build_is_bound_like_an_intent(world: kit.World, over: dict[str, Any], name: str) -> None:
    body, wd = _staged(world, **over)
    assert _refused(world.submit_build(body, wd)) == name
    assert world.log_details()[-1].startswith(f"{name}: ")


def test_an_expired_build_and_another_builds_workdir_refuse(world: kit.World) -> None:
    now = int(time.time())
    old, old_wd = _staged(world, issued=now - 7200, expires=now - 3600)
    body, _wd = _staged(world)
    assert _refused(world.submit_build(old, old_wd)) == "expired"
    assert _refused(world.submit_build(body, old_wd)) == "wrong_intent"


def test_a_profile_without_an_enabled_build_offers_none(world: kit.World) -> None:
    world.set_offer(enabled=False)
    body, wd = _staged(world)
    assert _refused(world.submit_build(body, wd)) == "build_not_offered"
    del world.profile["build"]
    world.write_profile()
    body, wd = _staged(world)
    assert _refused(world.submit_build(body, wd)) == "build_not_offered"


def _unsafe_trees(world: kit.World) -> dict[str, list[str]]:
    open_dir, link = world.tmp / "open", world.tmp / "link"
    open_dir.mkdir()
    open_dir.chmod(0o777)
    link.symlink_to(world.tmp / "bin")
    work = os.path.realpath(world.root / "work")
    return {
        "home": [str(world.home)],
        "above": [str(world.tmp)],
        "work": [work],
        "below": [str(world.root)],
        "writable": [str(open_dir)],
        "link": [str(link)],
        "missing": [str(world.tmp / "nowhere")],
    }


@pytest.mark.parametrize("case", ["home", "above", "work", "below", "writable", "link", "missing"])
def test_a_declared_tree_that_could_undo_the_namespace_is_unsafe(
    world: kit.World, case: str
) -> None:
    assert world.run("mkwd " + "0" * 64 + " probe").code == 0  # makes work/
    world.set_offer(ro_trees=sorted([*_unsafe_trees(world)[case], str(world.tmp / "bin")]))
    body, wd = _staged(world)
    assert _refused(world.submit_build(body, wd)) == "profile_unsafe"


def test_a_module_setup_file_others_can_write_is_unsafe(world: kit.World) -> None:
    Path(world.profile["build"]["module_init"]).chmod(0o666)
    body, wd = _staged(world)
    assert _refused(world.submit_build(body, wd)) == "profile_unsafe"
    world.set_offer(module_init=str(world.tmp / "bin"))
    body, wd = _staged(world)
    assert _refused(world.submit_build(body, wd)) == "profile_unsafe"


def test_the_module_setup_file_lies_in_a_tree_the_namespace_has(world: kit.World) -> None:
    """Sound in itself is not enough: the namespace sources the declared path,
    so it must be under /usr, /etc or a declared tree."""
    world.set_offer(ro_trees=[])
    body, wd = _staged(world)
    refused = world.submit_build(body, wd)
    assert _refused(refused) == "profile_unsafe"
    assert refused.err["detail"] == "build: module_init is in no tree the namespace has"
    world.set_offer(ro_trees=[str(world.tmp / "bin")])
    body, wd = _staged(world)
    assert world.submit_build(body, wd).code == 0


def test_the_root_is_never_a_tree() -> None:
    assert g._paths_overlap("/", "/home/alice") and g._paths_overlap("/home/alice", "/")
    assert g._paths_overlap("/a", "/a/b") and not g._paths_overlap("/a", "/ab")
    assert g._path_under("/usr/share/x", "/usr") and not g._path_under("/usr", "/usr/share")
    assert g._build_path_problem("/", True, {0}, []) == "/ is not a tree a build may be given"
    for over in ({"ro_trees": ["/"]}, {"module_init": "/"}):
        with pytest.raises(g.ContractError, match="neither a tree"):
            g.validate_site_profile(kit.site_profile(build=kit.build_offer(**over)))


def test_the_staged_source_must_be_the_signed_manifest(world: kit.World) -> None:
    body = world.body()
    short = world.staged(body, {"CMakeLists.txt": kit.SRC["CMakeLists.txt"]})
    changed = world.staged(body, {**kit.SRC, "src/main.c": b"int main(void){return 1;}\n"})
    assert _refused(world.submit_build(body, short)) == "src_mismatch"
    assert _refused(world.submit_build(body, changed)) == "src_mismatch"


def test_a_build_takes_no_staged_inputs(world: kit.World) -> None:
    body, wd = _staged(world)
    blob = b"input bytes"
    staged = world.run(f"stage-in {wd}", kit.tar_of({f"in/blobs/{kit.sha(blob)}": blob}))
    assert staged.code == 0, staged
    assert _refused(world.submit_build(body, wd)) == "input_mismatch"


def test_a_build_is_submitted_once(world: kit.World) -> None:
    body, wd = _staged(world)
    assert world.submit_build(body, wd).code == 0
    assert _refused(world.submit_build(body, wd)) == "sealed"
    calls = (world.tmp / "slurm" / "sbatch.calls").read_text().splitlines()
    assert len(calls) == 1 and json.dumps(wd)[1:-1] in calls[0]
