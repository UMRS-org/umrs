"""D-49.2: strict, transport-neutral trusted-host tunnel frame tests."""

from __future__ import annotations

import inspect
import json
import math

import pytest
from umrs.mcp.tunnel import (
    OutboundTunnelConnection,
    TunnelCallError,
    TunnelCapacityError,
    TunnelError,
    TunnelFrameCodec,
    TunnelFrameError,
    TunnelTimeoutError,
    TunnelUnavailableError,
    UnknownInstanceError,
)

SCOPE = ("project-a", "instance-a", "trusted-host-a")
REQUEST_ID = "request-1"


def _call(codec: TunnelFrameCodec | None = None, **changes: object) -> bytes:
    codec = codec or TunnelFrameCodec()
    values = {
        "project_id": SCOPE[0],
        "instance_id": SCOPE[1],
        "host": SCOPE[2],
        "request_id": REQUEST_ID,
        "payload": {"method": "tools/call", "params": {"value": 1}},
    }
    values.update(changes)
    return codec.encode_call(**values)


def _reply(codec: TunnelFrameCodec | None = None, **changes: object) -> bytes:
    codec = codec or TunnelFrameCodec()
    values = {
        "project_id": SCOPE[0],
        "instance_id": SCOPE[1],
        "host": SCOPE[2],
        "request_id": REQUEST_ID,
    }
    if "result" not in changes and "error_code" not in changes:
        values["result"] = {"content": []}
    values.update(changes)
    return codec.encode_reply(**values)


def test_connection_protocol_is_injected_and_module_constructs_no_connection() -> None:
    assert inspect.isclass(OutboundTunnelConnection)
    assert inspect.iscoroutinefunction(OutboundTunnelConnection.send)
    assert inspect.iscoroutinefunction(OutboundTunnelConnection.recv)
    assert inspect.iscoroutinefunction(OutboundTunnelConnection.close)
    assert not hasattr(TunnelFrameCodec, "connect")


def test_call_and_success_reply_round_trip_with_exact_scope() -> None:
    codec = TunnelFrameCodec()
    call = codec.decode(_call(codec))
    assert call == {
        "version": 1,
        "type": "call",
        "project_id": SCOPE[0],
        "instance_id": SCOPE[1],
        "host": SCOPE[2],
        "request_id": REQUEST_ID,
        "payload": {"method": "tools/call", "params": {"value": 1}},
    }
    reply = codec.decode(_reply(codec))
    assert reply["type"] == "reply"
    assert reply["result"] == {"content": []}
    assert "error" not in reply


def test_error_reply_has_a_bounded_code_and_no_body() -> None:
    codec = TunnelFrameCodec()
    reply = codec.decode(_reply(codec, error_code="tool_failed"))
    assert reply["error"] == {"code": "tool_failed"}
    assert "result" not in reply
    with pytest.raises(TunnelFrameError, match="exactly one"):
        codec.decode(_reply(codec, result={}, error_code="tool_failed"))
    malformed = json.loads(_reply(codec, error_code="tool_failed"))
    malformed["error"]["message"] = "sensitive reply"
    with pytest.raises(TunnelFrameError, match="only a code") as caught:
        codec.decode(json.dumps(malformed).encode())
    assert "sensitive reply" not in str(caught.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("project_id", ""),
        ("instance_id", ""),
        ("host", ""),
        ("project_id", None),
        ("instance_id", 4),
        ("host", "x" * 9),
    ],
)
def test_scope_fields_are_exact_non_empty_and_bounded(field: str, value: object) -> None:
    codec = TunnelFrameCodec(max_scope_bytes=8)
    with pytest.raises(TunnelFrameError):
        _call(codec, **{field: value})


@pytest.mark.parametrize("value", ["", "has space", "slash/value", "x" * 9, None, 4])
def test_request_ids_are_bounded_tokens(value: object) -> None:
    codec = TunnelFrameCodec(max_request_id_bytes=8)
    with pytest.raises(TunnelFrameError):
        _call(codec, request_id=value)


@pytest.mark.parametrize("value", ["", "has space", "x" * 9, None, 4])
def test_error_codes_are_bounded_tokens(value: object) -> None:
    codec = TunnelFrameCodec(max_error_code_bytes=8)
    with pytest.raises(TunnelFrameError):
        _reply(codec, error_code=value)


@pytest.mark.parametrize(
    "field",
    ["max_frame_bytes", "max_scope_bytes", "max_request_id_bytes", "max_error_code_bytes"],
)
@pytest.mark.parametrize("value", [0, -1, 1.5, True, "8"])
def test_all_byte_bounds_must_be_positive_integers(field: str, value: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        TunnelFrameCodec(**{field: value})


def test_frame_bound_applies_to_encoding_and_decoding() -> None:
    codec = TunnelFrameCodec(max_frame_bytes=128)
    with pytest.raises(TunnelFrameError, match="byte limit"):
        _call(codec, payload={"data": "x" * 128})
    with pytest.raises(TunnelFrameError, match="byte limit"):
        codec.decode(b" " * 129)


@pytest.mark.parametrize(
    "encoded",
    [b"", b"not-json", b"[]", b"null", b"{}", b'{"version":1,"type":"call"} trailing'],
)
def test_malformed_and_non_object_frames_are_rejected(encoded: bytes) -> None:
    with pytest.raises(TunnelFrameError):
        TunnelFrameCodec().decode(encoded)


def test_unknown_fields_and_missing_reply_scope_are_rejected() -> None:
    codec = TunnelFrameCodec()
    call = json.loads(_call(codec))
    call["payload"]["unexpected"] = {"still": "allowed as payload"}
    call["extra"] = "not allowed"
    with pytest.raises(TunnelFrameError, match="schema"):
        codec.decode(json.dumps(call).encode())
    for field in ("project_id", "instance_id", "host"):
        reply = json.loads(_reply(codec))
        reply.pop(field)
        with pytest.raises(TunnelFrameError, match=field):
            codec.decode(json.dumps(reply).encode())


def test_payload_and_result_must_be_json_objects() -> None:
    codec = TunnelFrameCodec()
    with pytest.raises(TunnelFrameError, match="payload"):
        _call(codec, payload=[])
    with pytest.raises(TunnelFrameError, match="result"):
        _reply(codec, result=[])


def test_non_finite_values_are_rejected_while_encoding() -> None:
    codec = TunnelFrameCodec()
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(TunnelFrameError):
            _call(codec, payload={"nested": [value]})


def test_tunnel_frames_reject_non_finite_and_duplicate_json() -> None:
    """Nested duplicate keys and every non-finite JSON spelling fail closed."""
    codec = TunnelFrameCodec()
    original = _call(codec, payload={"nested": {"value": 1}})
    duplicate = original.replace(
        b'"payload":{"nested":{"value":1}}',
        b'"payload":{"nested":{"value":1,"value":2}}',
    )
    with pytest.raises(TunnelFrameError, match="duplicate"):
        codec.decode(duplicate)

    for token in (b"NaN", b"Infinity", b"-Infinity", b"1e9999"):
        encoded = original.replace(b'"value":1', b'"value":' + token)
        with pytest.raises(TunnelFrameError, match="non-finite|finite float"):
            codec.decode(encoded)

        reply = _reply(codec, result={"nested": {"value": 1}})
        encoded_reply = reply.replace(b'"value":1', b'"value":' + token)
        with pytest.raises(TunnelFrameError, match="non-finite|finite float"):
            codec.decode(encoded_reply)


def test_error_taxonomy_is_distinct_and_does_not_include_transport_text() -> None:
    assert issubclass(UnknownInstanceError, TunnelError)
    assert issubclass(TunnelUnavailableError, TunnelError)
    assert issubclass(TunnelCallError, TunnelError)
    assert issubclass(TunnelTimeoutError, TunnelCallError)
    assert issubclass(TunnelCapacityError, TunnelError)
    error = TunnelCallError(code="tool_failed")
    assert error.code == "tool_failed"
    assert "sensitive transport text" not in str(error)
