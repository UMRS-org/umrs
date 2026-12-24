"""Sealing a data source's credential to the transfer recipient (ADR-131 D-3).

Only the transfer recipient's private key opens the envelope; the envelope
is bound to who the source belongs to, its id, kind, host, base URL and
root; the transfer key is never the inference recipient's.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from umrs.security.seal import (
    SealError,
    generate_recipient_keypair,
    seal_credential,
    unseal_credential,
)
from umrs.security.source_seal import (
    TRANSFER_PUBKEY_ENV,
    SourceBinding,
    seal_source_credential,
    transfer_pubkey,
    unseal_source_credential,
)

pytest.importorskip("cryptography")

SECRET = "app-password-9f3c1e77"
CREDENTIAL = {"username": "svc-reader", "password": SECRET}
BINDING = SourceBinding(
    principal="user:alice",
    source_id="src-0123456789abcdef",
    kind="webdav",
    host="files.site-a.example:443",
    base_url="https://files.site-a.example/dav",
    root_path="/data",
)


def test_the_transfer_key_opens_what_was_sealed_to_it() -> None:
    priv, pub = generate_recipient_keypair()
    blob = seal_source_credential(CREDENTIAL, pubkey_b64=pub, binding=BINDING)
    assert unseal_source_credential(blob, privkey_b64=priv, binding=BINDING) == CREDENTIAL


def test_the_envelope_holds_no_plaintext() -> None:
    _priv, pub = generate_recipient_keypair()
    blob = seal_source_credential(CREDENTIAL, pubkey_b64=pub, binding=BINDING)
    stored = blob.ciphertext + blob.nonce + blob.dek_wrapped + blob.seal_key_id.encode()
    for value in (SECRET, "svc-reader"):
        assert value.encode() not in stored


def test_another_key_does_not_open_it() -> None:
    _priv, pub = generate_recipient_keypair()
    other_priv, _other_pub = generate_recipient_keypair()
    blob = seal_source_credential(CREDENTIAL, pubkey_b64=pub, binding=BINDING)
    with pytest.raises(SealError):
        unseal_source_credential(blob, privkey_b64=other_priv, binding=BINDING)


@pytest.mark.parametrize(
    "moved",
    [
        {"principal": "user:mallory"},
        {"principal": "project:alice"},
        {"source_id": "src-ffffffffffffffff"},
        {"kind": "s3"},
        {"host": "files.site-b.example:443"},
        {"host": "files.site-a.example:8443"},
        {"base_url": "https://files.site-b.example/dav"},
        {"root_path": "/"},
    ],
)
def test_a_row_moved_to_another_owner_host_or_root_does_not_open(moved: dict) -> None:
    priv, pub = generate_recipient_keypair()
    blob = seal_source_credential(CREDENTIAL, pubkey_b64=pub, binding=BINDING)
    with pytest.raises(SealError):
        unseal_source_credential(blob, privkey_b64=priv, binding=replace(BINDING, **moved))


def test_a_source_envelope_is_not_a_provider_envelope() -> None:
    """The two recipients' envelopes are not interchangeable even under one
    key: the AAD layouts differ."""
    priv, pub = generate_recipient_keypair()
    blob = seal_source_credential(CREDENTIAL, pubkey_b64=pub, binding=BINDING)
    with pytest.raises(SealError):
        unseal_credential(
            blob,
            privkey_b64=priv,
            owner="alice",
            name=BINDING.source_id,
            provider_kind="webdav",
            allow_host=BINDING.host,
        )


def test_the_provider_envelope_still_round_trips() -> None:
    priv, pub = generate_recipient_keypair()
    kwargs = {"owner": "o", "name": "n", "provider_kind": "openai", "allow_host": "https://h"}
    blob = seal_credential("sk-test", pubkey_b64=pub, **kwargs)
    assert unseal_credential(blob, privkey_b64=priv, **kwargs) == "sk-test"


def test_a_failure_message_never_carries_the_credential() -> None:
    with pytest.raises(SealError) as caught:
        seal_source_credential(CREDENTIAL, pubkey_b64="not-a-key", binding=BINDING)
    assert SECRET not in str(caught.value)


def test_a_binding_with_the_separator_is_refused() -> None:
    _priv, pub = generate_recipient_keypair()
    bad = replace(BINDING, root_path="/data\x1fuser:mallory")
    with pytest.raises(SealError):
        seal_source_credential(CREDENTIAL, pubkey_b64=pub, binding=bad)


# -- the server's transfer key ---------------------------------------------------------


def test_without_a_transfer_key_nothing_seals(monkeypatch) -> None:
    monkeypatch.delenv(TRANSFER_PUBKEY_ENV, raising=False)
    with pytest.raises(SealError, match="not set"):
        transfer_pubkey()


def test_the_inference_key_alone_does_not_stand_in(monkeypatch) -> None:
    _priv, pub = generate_recipient_keypair()
    monkeypatch.setenv("UMRS_SEAL_PUBKEY_B64", pub)
    monkeypatch.delenv(TRANSFER_PUBKEY_ENV, raising=False)
    with pytest.raises(SealError):
        transfer_pubkey()


def test_the_transfer_key_is_never_the_inference_key(monkeypatch) -> None:
    _priv, pub = generate_recipient_keypair()
    monkeypatch.setenv("UMRS_SEAL_PUBKEY_B64", pub)
    monkeypatch.setenv(TRANSFER_PUBKEY_ENV, pub)
    with pytest.raises(SealError, match="own keypair"):
        transfer_pubkey()


@pytest.mark.parametrize("value", ["zzzz", "c2hvcnQ=", "not base64 !"])
def test_a_value_that_is_not_a_key_is_refused(monkeypatch, value: str) -> None:
    monkeypatch.setenv(TRANSFER_PUBKEY_ENV, value)
    with pytest.raises(SealError):
        transfer_pubkey()


def test_its_own_key_is_returned(monkeypatch) -> None:
    _priv, infer_pub = generate_recipient_keypair()
    _priv2, pub = generate_recipient_keypair()
    monkeypatch.setenv("UMRS_SEAL_PUBKEY_B64", infer_pub)
    monkeypatch.setenv(TRANSFER_PUBKEY_ENV, pub)
    assert transfer_pubkey() == pub
