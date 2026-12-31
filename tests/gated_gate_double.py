"""A scripted stand-in for the person's gate (ADR-112 B2 server tests).

Run as ``python gated_gate_double.py <state dir> <verb> [args...]``: the
argv the server's ``GateTransport`` builds in tests (the real transport is
``ssh ... <login>@<target> '<verb line>'``). It speaks the B2.0 §5 verb
answers and exit codes, records every verb line and every stdin it got in
``<state>/calls.jsonl``, and reads its behaviour from ``<state>/plan.json``:

- ``refuse``: ``{verb: [name, detail]}`` refuses that verb (exit 4);
- ``fail``: ``{verb: code}`` exits with that code (5 = Slurm, 255 = ssh);
- ``states``: the job states ``status`` answers in turn (last repeats);
- ``reply``: the reply object ``read-reply`` returns;
- ``out``: ``{member: text}`` that ``collect-out`` streams;
- ``nonce``: ``{"job_id", "state"}`` a ``lookup`` finds before any submit;
- ``refuse_once``: ``{verb: [name, detail]}`` refuses that verb once (wave C);
- ``tail``: the text ``tail-log`` answers;
- ``build``: how a signed build (gate v6) ends, one of ``built``, ``failed``
  (with ``stage`` and ``exit_status``), ``TIMEOUT`` and ``no_namespace`` (the
  job could make no isolated namespace and ended FAILED). It fills
  ``states``, ``reply`` (the build report), ``out`` (the log, and the
  artefact of a built one) and ``tail`` unless the plan names them.

An intent or run spec is taken as sent, with or without ``plan_digest``: the
double checks no schema. A build is submitted as step ``build`` with exactly
``{"build": {"payload", "signature"}}`` and answers its ``build_id``; like
the gate, ``read-reply`` and ``collect-out`` of a build that did not end
COMPLETED refuse ``not_finished``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tarfile


def _load(path: str, default):
    try:
        with open(path) as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def _save(path: str, value) -> None:
    with open(path, "w") as handle:
        json.dump(value, handle)


def _answer(obj) -> int:
    sys.stdout.write(json.dumps(obj))
    return 0


def _refuse(name: str, detail: str = "") -> int:
    sys.stderr.write(json.dumps({"error": name, "detail": detail}) + "\n")
    return 4


def _lookup(state: dict, plan: dict, intent: str, step: str) -> int:
    nonce = state["nonces"].get(f"{intent}/{step}") or plan.get("nonce")
    if not nonce:
        return 3
    return _answer({"wd": nonce.get("wd", ""), "job_id": nonce["job_id"], "submitted": 1, "state": nonce.get("state", "RUNNING")})


def _mkwd(state: dict, intent: str, step: str) -> int:
    state["seq"] += 1
    wd = f"{intent[:16]}-{step}-{state['seq']:08x}"
    state["wds"][wd] = {"intent": intent, "step": step, "members": []}
    return _answer({"wd": wd})


def _stage_in(state: dict, wd: str, data: bytes) -> int:
    members = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as tar:
        for member in tar:
            content = tar.extractfile(member).read()
            members.append([member.name, len(content)])
    state["wds"][wd]["members"] = members
    return _answer({"files": len(members), "bytes": sum(m[1] for m in members), "free_bytes": 1 << 40})


def _submit(state: dict, wd: str, step: str, data: bytes) -> int:
    envelope = json.loads(data)
    if "build" in envelope:
        return _submit_build(state, wd, step, envelope)
    if step == BUILD_STEP:
        return _refuse("wrong_step", "step build takes a build message")
    record = state["wds"][wd]
    job_id = str(4000 + state["seq"])
    state["nonces"][f"{record['intent']}/{step}"] = {"wd": wd, "job_id": job_id, "state": "PENDING"}
    state["envelopes"].append(envelope)
    return _answer({"job_id": job_id, "wd": wd, "intent_id": record["intent"], "step": step, "log_head": {"n": 7, "h": "ab" * 32}})


BUILD_STEP = "build"
FATAL_NS = "[umrs-step] FATAL: no isolated build namespace could be made on node 0; nothing of the build ran"


def build_report(outcome: str = "built", stage: str = "done", exit_status: int = 0) -> dict:
    """A build report as the gate's job script writes it (contract 1.4)."""
    return {
        "v": 1,
        "type": "build-report",
        "isolation": "bwrap",
        "node": 0,
        "outcome": outcome,
        "stage": stage,
        "exit_status": exit_status,
        "seconds": {"configure": 2, "build": 40, "install": 1, "package": 1},
        "modules_loaded": ["gcc/13.2.0"],
        "compilers": {
            "c": {"name": "gcc", "version": "13.2.0"},
            "cxx": {"name": "", "version": ""},
            "fortran": {"name": "", "version": ""},
        },
        "tools": {"cmake": "3.27.4", "make": "4.3"},
        "cpu": {"arch": "x86_64", "model": "Example CPU @ 2.0GHz", "cores": 8},
        "module_init_sha256": "ab" * 32,
        "dropped": 0,
    }


def _build_endings(plan: dict, bucket: str) -> dict:
    """The four scripted endings of a build, by ``plan["build"]``."""
    log = {f"{bucket}/build.log": "the build's log\n"}
    stage, status = plan.get("stage", "build"), int(plan.get("exit_status", 2))
    return {
        "built": {
            "states": ["RUNNING", "COMPLETED"],
            "reply": build_report(),
            "out": {**log, f"{bucket}/artefact/artefact.tar": "the artefact's bytes"},
        },
        "failed": {
            "states": ["RUNNING", "COMPLETED"],
            "reply": build_report("failed", stage, status),
            "out": log,
        },
        "TIMEOUT": {"states": ["RUNNING", "TIMEOUT"], "tail": "make: still compiling"},
        "no_namespace": {"states": ["FAILED"], "tail": FATAL_NS},
    }


def _scripted(plan: dict, state: dict) -> dict:
    """*plan* with the defaults of its build ending (the plan's own keys win)."""
    ending = plan.get("build")
    if not ending:
        return plan
    return {**_build_endings(plan, state.get("build_bucket", "out"))[ending], **plan}


def _final_state(plan: dict) -> str:
    return (plan.get("states") or ["COMPLETED"])[-1]


def _build_wd(state: dict, wd: str) -> bool:
    return state["wds"].get(wd, {}).get("step") == BUILD_STEP


def _submit_build(state: dict, wd: str, step: str, envelope: dict) -> int:
    inner = envelope["build"]
    if set(envelope) != {"build"} or set(inner) != {"payload", "signature"}:
        return _refuse("bad_envelope", 'expected {"build": {"payload", "signature"}}')
    if step != BUILD_STEP:
        return _refuse("wrong_step", "a build message is submitted as step build")
    record = state["wds"][wd]
    body = json.loads(base64.b64decode(inner["payload"]))
    job_id = str(4000 + state["seq"])
    state["nonces"][f"{record['intent']}/{step}"] = {"wd": wd, "job_id": job_id, "state": "PENDING"}
    state["envelopes"].append(envelope)
    state["build_bucket"] = body["output_bucket"]
    head = {"n": 7, "h": "ab" * 32}
    return _answer({"job_id": job_id, "wd": wd, "step": step, "log_head": head, "build_id": record["intent"]})


def _finished_only(state: dict, plan: dict, wd: str, answer) -> int:
    """``read-reply`` / ``collect-out``: a build must have ended COMPLETED."""
    if _build_wd(state, wd) and _final_state(plan) != "COMPLETED":
        return _refuse("not_finished", f"job is {_final_state(plan)}")
    return answer()


def _status(state: dict, plan: dict, job_id: str) -> int:
    states = plan.get("states") or ["COMPLETED"]
    index = state["polls"].get(job_id, 0)
    state["polls"][job_id] = index + 1
    return _answer({"job_id": job_id, "state": states[min(index, len(states) - 1)]})


def _collect_out(plan: dict) -> int:
    buffer = io.BytesIO()
    out = plan.get("out") or {}
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, text in out.items():
            raw = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    sys.stdout.buffer.write(buffer.getvalue())
    sys.stderr.write(json.dumps({"files": len(out), "bytes": sum(len(t) for t in out.values())}) + "\n")
    return 0


def _usage(plan: dict, job_id: str) -> int:
    row = {"job_id": job_id, "state": "COMPLETED", "elapsed": "00:02:00", "alloc_tres": "cpu=1,gres/gpu=2"}
    if plan.get("build"):
        row = {**row, "state": _final_state(plan), "alloc_tres": "cpu=4", "alloc_cpus": "4"}
    return _answer({"jobs": [row]})


def _dispatch(state: dict, plan: dict, verb: str, args: list[str], data: bytes) -> int:
    plan = _scripted(plan, state)
    wd = [*args, ""][0]
    simple = {
        "rmwd": lambda: _answer({"removed": True}),
        "cancel": lambda: _answer({"job_id": args[0], "cancelled": True}),
        "tail-log": lambda: _answer({"tail": plan.get("tail", "the step's last words")}),
        "read-reply": lambda: _finished_only(
            state, plan, wd, lambda: _answer(plan.get("reply") or {"status": "ok", "result": {"output_keys": []}})
        ),
        "collect-out": lambda: _finished_only(state, plan, wd, lambda: _collect_out(plan)),
        "usage": lambda: _usage(plan, args[0]),
        "sweep": lambda: _answer({"removed": [], "kept": 0, "pruned": 0}),
        "hello": lambda: _answer(plan.get("hello") or {}),
    }
    if verb in simple:
        return simple[verb]()
    if verb == "lookup":
        return _lookup(state, plan, args[0], args[1])
    if verb == "mkwd":
        return _mkwd(state, args[0], args[1])
    if verb == "stage-in":
        return _stage_in(state, args[0], data)
    if verb == "submit":
        return _submit(state, args[0], args[1], data)
    if verb == "status":
        return _status(state, plan, args[0])
    return _refuse("unknown_verb", verb)


def main(argv: list[str]) -> int:
    root, verb, args = argv[1], argv[2], argv[3:]
    data = sys.stdin.buffer.read()
    plan = _load(os.path.join(root, "plan.json"), {})
    state = _load(os.path.join(root, "state.json"), {"seq": 0, "wds": {}, "nonces": {}, "envelopes": [], "polls": {}})
    with open(os.path.join(root, "calls.jsonl"), "a") as log:
        log.write(json.dumps({"line": [verb, *args], "stdin": len(data)}) + "\n")
    if verb in (plan.get("refuse") or {}):
        name, detail = plan["refuse"][verb]
        return _refuse(name, detail)
    once = plan.get("refuse_once") or {}
    if verb in once:  # wave C (K6): a refusal the next call no longer gets
        name, detail = once.pop(verb)
        _save(os.path.join(root, "plan.json"), plan)
        return _refuse(name, detail)
    fails = plan.get("fail") or {}
    if verb in fails:
        code = fails.pop(verb)
        _save(os.path.join(root, "plan.json"), plan)  # fail once
        return int(code)
    try:
        return _dispatch(state, plan, verb, args, data)
    finally:
        _save(os.path.join(root, "state.json"), state)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
