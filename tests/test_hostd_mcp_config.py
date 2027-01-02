"""MCP claims are bounded launch references, never runtime operations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from umrs.hosts.agent.guard import (
    ROLES,
    McpOffer,
    OfferRefused,
    read_mcp_config,
    read_mcp_offer,
    read_offer,
)
from umrs.hosts.mcp_launch import McpInstanceConfig
from umrs.hosts.work import mcp_document

IMAGE = "registry.example.org/mcp-trusted@sha256:" + "a" * 64
PROXY = "registry.example.org/squid@sha256:" + "b" * 64
OTHER_IMAGE = "registry.example.org/other@sha256:" + "c" * 64
ALLOWED = frozenset({IMAGE, PROXY})
TOKEN = "a-lease-token-that-must-not-appear-in-a-repr"


def _config() -> McpInstanceConfig:
    return McpInstanceConfig(
        instance_id="job-mcp-1",
        attempt_id="att-1",
        server_name="docs",
        image=IMAGE,
        egress=("api.example.org",),
        readonly_mounts=("/data/manuals",),
        proxy_image=PROXY,
        credentials=("API_KEY",),
        memory="2g",
        cpus="1",
        pids=512,
    )


def _offer() -> dict[str, Any]:
    return {
        "assignment_id": "asg-" + "1" * 32,
        "role": "mcp",
        "job_id": "job-mcp-1",
        "mcp": mcp_document(_config()),
        "lease": {
            "lease_id": "lease-1",
            "token": TOKEN,
            "expires_at": "2027-01-01T00:00:00+00:00",
            "max_lifetime_at": "2027-01-02T00:00:00+00:00",
        },
    }


def _refusal(document: Any, allowed: frozenset[str] = ALLOWED) -> str:
    with pytest.raises(OfferRefused) as refused:
        read_mcp_offer(document, allowed)
    return refused.value.name


def test_valid_mcp_offer_preserves_ids_and_lease_without_exposing_token() -> None:
    document = _offer()
    offer = read_mcp_offer(document, ALLOWED)

    assert isinstance(offer, McpOffer)
    assert offer.assignment_id == document["assignment_id"]
    assert (offer.instance_id, offer.attempt_id) == ("job-mcp-1", "att-1")
    assert offer.cfg == _config()
    assert offer.lease_id == "lease-1"
    assert offer.token == TOKEN
    assert TOKEN not in repr(offer)
    with pytest.raises(FrozenInstanceError):
        offer.lease_id = "another-lease"


def test_mcp_config_defaults_match_the_launcher_dataclass() -> None:
    document = _offer()
    document["mcp"] = {
        "instance_id": "job-mcp-1",
        "attempt_id": "att-1",
        "server_name": "docs",
        "image": IMAGE,
    }

    offer = read_mcp_offer(document, ALLOWED)

    assert offer.cfg == McpInstanceConfig(
        instance_id="job-mcp-1",
        attempt_id="att-1",
        server_name="docs",
        image=IMAGE,
    )


@pytest.mark.parametrize("proxy_image", [None, False, 0, [], {}])
@pytest.mark.parametrize("egress", [[], ["api.example.org"]])
def test_mcp_config_rejects_non_string_proxy_image(proxy_image: Any, egress: list[str]) -> None:
    document = _offer()
    document["mcp"]["proxy_image"] = proxy_image
    document["mcp"]["egress"] = egress

    assert _refusal(document) == "proxy_image_invalid"


@pytest.mark.parametrize("proxy_image", [None, "", PROXY])
def test_missing_or_empty_proxy_requires_empty_egress(proxy_image: str | None) -> None:
    document = _offer()
    document["mcp"]["egress"] = []
    if proxy_image is None:
        document["mcp"].pop("proxy_image")
    else:
        document["mcp"]["proxy_image"] = proxy_image

    offer = read_mcp_offer(document, ALLOWED)

    assert offer.cfg.proxy_image == (proxy_image or "")


@pytest.mark.parametrize("proxy_image", [None, ""])
def test_nonempty_egress_requires_a_proxy(proxy_image: str | None) -> None:
    document = _offer()
    if proxy_image is None:
        document["mcp"].pop("proxy_image")
    else:
        document["mcp"]["proxy_image"] = proxy_image

    assert _refusal(document) == "proxy_image_invalid"


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (lambda d: d.update(role="session"), "role_not_served"),
        (lambda d: d.update(job_id="job-other"), "job_mismatch"),
        (lambda d: d.update(session_id="job-mcp-1"), "assignment_field_unknown"),
        (lambda d: d.update(url="https://upstream.invalid"), "assignment_field_unknown"),
        (lambda d: d.update(auth_config={}), "assignment_field_unknown"),
        (lambda d: d["mcp"].update(unknown=True), "mcp_field_unknown"),
        (lambda d: d["mcp"].update(url="https://upstream.invalid"), "mcp_field_unknown"),
        (lambda d: d["mcp"].update(auth_config={}), "mcp_field_unknown"),
        (lambda d: d["mcp"].pop("instance_id"), "mcp_field_missing"),
        (lambda d: d["mcp"].pop("attempt_id"), "mcp_field_missing"),
        (lambda d: d["mcp"].pop("server_name"), "mcp_field_missing"),
        (lambda d: d["mcp"].pop("image"), "mcp_field_missing"),
        (lambda d: d["mcp"].update(instance_id="../escape"), "instance_id_invalid"),
        (lambda d: d["mcp"].update(attempt_id=False), "attempt_id_invalid"),
        (lambda d: d["mcp"].update(server_name="Docs"), "server_name_invalid"),
        (lambda d: d["mcp"].update(memory=2), "memory_invalid"),
        (lambda d: d["mcp"].update(cpus=1), "cpus_invalid"),
        (lambda d: d["mcp"].update(cpus="0"), "cpus_invalid"),
        (lambda d: d["mcp"].update(pids=True), "pids_invalid"),
        (lambda d: d["mcp"].update(pids=0), "pids_invalid"),
        (lambda d: d["mcp"].update(credentials=["API_KEY", "API_KEY"]), "credentials_invalid"),
        (lambda d: d["mcp"].update(credentials=["API_KEY", 1]), "credentials_invalid"),
        (lambda d: d["mcp"].update(readonly_mounts=["/data", "/data"]), "readonly_mounts_invalid"),
        (lambda d: d["mcp"].update(readonly_mounts=["/data/../etc"]), "readonly_mounts_invalid"),
        (lambda d: d["mcp"].update(readonly_mounts=["relative/path"]), "readonly_mounts_invalid"),
        (lambda d: d["mcp"].update(readonly_mounts="/data"), "readonly_mounts_invalid"),
        (lambda d: d["mcp"].update(egress="api.example.org"), "egress_invalid"),
        (lambda d: d["mcp"].update(egress=["https://api.example.org"]), "egress_invalid"),
        (lambda d: d["mcp"].update(egress=[None]), "egress_invalid"),
        (lambda d: d["mcp"].update(image=OTHER_IMAGE), "image_not_allowed"),
        (lambda d: d["mcp"].update(image="registry.example.org/mcp:latest"), "image_invalid"),
        (lambda d: d["mcp"].update(proxy_image=OTHER_IMAGE), "sidecar_image_not_allowed"),
        (
            lambda d: d["mcp"].update(proxy_image="registry.example.org/squid:latest"),
            "proxy_image_invalid",
        ),
    ],
)
def test_invalid_mcp_claims_are_named_refusals(change: Any, name: str) -> None:
    document = _offer()
    change(document)

    assert _refusal(document) == name


@pytest.mark.parametrize("document", [None, False, 0, [], "mcp"])
def test_non_json_object_offers_are_refused(document: Any) -> None:
    assert _refusal(document) == "assignment_invalid"


@pytest.mark.parametrize("document", [None, False, 0, [], "mcp"])
def test_non_json_object_configs_are_refused(document: Any) -> None:
    with pytest.raises(OfferRefused, match="mcp_invalid"):
        read_mcp_config(document, ALLOWED)


def test_session_role_set_and_parser_are_unchanged() -> None:
    assert set(ROLES) == {"session"}
    document = deepcopy(_offer())
    document["session_id"] = document.pop("job_id")
    document["sandbox"] = document["worker"] = document.pop("mcp")
    with pytest.raises(OfferRefused, match="role_not_served"):
        read_offer(document, ALLOWED)
