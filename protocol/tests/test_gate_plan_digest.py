"""``plan_digest`` in the intent body and in the gate's log (gate version 6).

A run names the plan it was committed from. The gate cannot verify the
digest; it requires the key and writes the value to its log.
"""

from __future__ import annotations

from typing import Any

import gate_build_kit as kit
import pytest

from umrs_protocol import hpc_gate as g

LONG_WD = "0" * 16 + "-" + "s" * 40 + "-" + "0" * 8
SIGNER = "SHA256:" + "A" * 43


def _submit(kind: str, body: dict[str, Any], **fields: Any) -> Any:
    sub = g._Submit(None, LONG_WD, "s" * 40, {}, b"", "", None, kind=kind)  # type: ignore[arg-type]
    sub.body, sub.iid, sub.signer, sub.job_id = body, "f" * 64, SIGNER, "9" * 20
    for name, value in fields.items():
        setattr(sub, name, value)
    return sub


def test_an_intent_without_plan_digest_refuses() -> None:
    body = kit.intent_body()
    del body["plan_digest"]
    assert kit.refusal(g.validate_intent, body) == "bad_schema"


@pytest.mark.parametrize("digest", ["", kit.PLAN], ids=["empty", "hex64"])
def test_an_intent_with_plan_digest_validates(digest: str) -> None:
    body = kit.intent_body(plan_digest=digest)
    assert g.validate_intent(body) is body


BAD_DIGESTS = ["d" * 63, "D" * 64, "-", None, 0]


@pytest.mark.parametrize("digest", BAD_DIGESTS, ids=[str(i) for i in range(len(BAD_DIGESTS))])
def test_a_malformed_plan_digest_refuses(digest: Any) -> None:
    with pytest.raises(g.ContractError) as caught:
        g.validate_intent(kit.intent_body(plan_digest=digest))
    assert (caught.value.error, caught.value.detail) == (
        "bad_schema",
        "intent.plan_digest is malformed",
    )


def test_a_run_spec_of_type_build_refuses() -> None:
    """A grant's run spec is an intent body: a grant can never start a build."""
    build = _submit("grant", {}, gid="0" * 32)
    build.spec = g.canonical_bytes(kit.build_body())
    typed = _submit("grant", {}, gid="0" * 32)
    typed.spec = g.canonical_bytes(kit.intent_body(type="build"), True)
    with pytest.raises(g.GateError) as caught:
        g._parse_run_spec(typed)
    assert kit.refusal(g._parse_run_spec, build) == "bad_schema"
    assert (caught.value.error, caught.value.detail) == (
        "bad_schema",
        "intent.type must be 'intent'",
    )


def test_the_intent_detail_ends_with_the_plan() -> None:
    planned = g._submit_detail(_submit("intent", kit.intent_body(plan_digest=kit.PLAN)))
    direct = g._submit_detail(_submit("intent", kit.intent_body()))
    assert planned.startswith("intent=" + "f" * 64 + " step=")
    assert planned.endswith(f" signer={SIGNER} plan={kit.PLAN}")
    assert direct.endswith(f" signer={SIGNER} plan=-")


def test_the_longest_grant_detail_fits_the_log() -> None:
    body = kit.intent_body(plan_digest=kit.PLAN)
    big = 2**53 - 1
    sub = _submit("grant", body, gid="0" * 32, spec_id="e" * 64, reserved=[big, big])
    detail = g._submit_detail(sub)
    assert detail.startswith("grant=" + "0" * 32 + f" run={kit.RUN_ID} spec=")
    assert detail.endswith(f" plan={kit.PLAN}")
    assert len(detail.encode()) < g.DETAIL_CAP
    assert g._clip(detail) == detail


def test_the_build_detail_names_the_plan_first() -> None:
    sub = _submit("build", kit.build_body())
    sub.step = "build"
    detail = g._submit_detail(sub)
    want = f"build={'f' * 64} plan={kit.PLAN} step=build wd={LONG_WD} job={'9' * 20}"
    assert detail == f"{want} signer={SIGNER}"
    assert len(detail.encode()) < g.DETAIL_CAP


def test_the_release_names_the_new_refusal_and_namespace() -> None:
    line = g.allowed_signers_line(kit.PRINCIPAL, kit.DOMAIN, "ssh-ed25519", kit.signer_blob())
    names = line.split('"')[1].split(",")
    assert g.REFUSALS[-1] == "build_not_offered"
    assert g.refuse("build_not_offered").code == g.EXIT_REFUSED
    assert names == [
        g.namespace(kind, kit.DOMAIN) for kind in ("intent", "grant", "control", "build")
    ]
    assert set(g.NAMESPACES) == {"intent", "grant", "control", "build"}
    assert g.VERBS.count("submit") == 1 and "build" not in g.VERBS
