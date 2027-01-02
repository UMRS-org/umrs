"""D-49.2: correlated calls on injected, strictly scoped tunnel connections."""

from __future__ import annotations

import asyncio
import gc
import json
from typing import Any

import pytest
from umrs.mcp.tunnel import (
    TunnelBroker,
    TunnelCapacityError,
    TunnelFrameCodec,
    TunnelTimeoutError,
    TunnelUnavailableError,
    UnknownInstanceError,
)

pytestmark = pytest.mark.asyncio

PROJECT = "project-a"
INSTANCE = "instance-a"
HOST = "trusted-host-a"
SCOPE = (PROJECT, INSTANCE, HOST)


class FakeOutboundConnection:
    """A controllable frame fake; it opens no socket or host transport."""

    def __init__(self, *, cancellation_resistant_recv: bool = False) -> None:
        self.incoming: asyncio.Queue[bytes | BaseException] = asyncio.Queue()
        self.sent: list[bytes] = []
        self.closed = False
        self.close_calls = 0
        self.block_send = False
        self.send_error: Exception | None = None
        self.send_started = asyncio.Event()
        self.send_release = asyncio.Event()
        self.close_finished = asyncio.Event()
        self._sent_changed = asyncio.Event()
        self._cancellation_resistant_recv = cancellation_resistant_recv

    async def send(self, frame: bytes) -> None:
        self.sent.append(frame)
        self._sent_changed.set()
        self.send_started.set()
        if self.block_send:
            await self.send_release.wait()
        if self.send_error is not None:
            raise self.send_error

    async def recv(self) -> bytes:
        if self._cancellation_resistant_recv:
            try:
                return await self.incoming.get()
            except asyncio.CancelledError:
                await self.close_finished.wait()
                return b""
        item = await self.incoming.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        self.close_calls += 1
        self.closed = True
        self.close_finished.set()
        self.incoming.put_nowait(b"")

    def reply(self, request: dict[str, Any], **changes: Any) -> None:
        values = {
            "project_id": request["project_id"],
            "instance_id": request["instance_id"],
            "host": request["host"],
            "request_id": request["request_id"],
        }
        if "error_code" not in changes:
            values["result"] = {"content": []}
        values.update(changes)
        self.incoming.put_nowait(TunnelFrameCodec().encode_reply(**values))

    async def requests(self, count: int = 1) -> list[dict[str, Any]]:
        async def wait_for_sends() -> None:
            while len(self.sent) < count:
                self._sent_changed.clear()
                await self._sent_changed.wait()

        await asyncio.wait_for(wait_for_sends(), 0.5)
        return [json.loads(frame) for frame in self.sent]


async def _wait_until(predicate: Any) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), 0.5)


def _future_warnings(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        message
        for message in messages
        if "Future exception was never retrieved" in message.get("message", "")
    ]


async def test_round_trip_is_exactly_scoped() -> None:
    broker = TunnelBroker(max_pending_calls=2)
    connection = FakeOutboundConnection()
    await broker.bind(*SCOPE, connection)
    try:
        first = asyncio.create_task(broker.call(*SCOPE, {"call": 1}))
        second = asyncio.create_task(broker.call(*SCOPE, {"call": 2}))
        requests = await connection.requests(2)
        assert requests[0]["request_id"] != requests[1]["request_id"]
        assert requests[0]["project_id"] == requests[1]["project_id"] == PROJECT
        assert requests[0]["instance_id"] == requests[1]["instance_id"] == INSTANCE
        assert requests[0]["host"] == requests[1]["host"] == HOST
        with pytest.raises(UnknownInstanceError):
            await broker.call("foreign-project", INSTANCE, HOST, {})
        assert len(connection.sent) == 2

        connection.reply(requests[1], result={"call": 2})
        connection.reply(requests[0], result={"call": 1})
        assert await asyncio.wait_for(first, 0.5) == {"call": 1}
        assert await asyncio.wait_for(second, 0.5) == {"call": 2}
        assert broker.pending_count == 0
    finally:
        await broker.close()


async def test_pending_limit_preserves_the_call_already_in_flight() -> None:
    broker = TunnelBroker(max_pending_calls=1)
    connection = FakeOutboundConnection()
    await broker.bind(*SCOPE, connection)
    try:
        pending = asyncio.create_task(broker.call(*SCOPE, {}))
        request = (await connection.requests())[0]
        with pytest.raises(TunnelCapacityError, match="pending-call"):
            await broker.call(*SCOPE, {})
        connection.reply(request, result={"ok": True})
        assert await asyncio.wait_for(pending, 0.5) == {"ok": True}
    finally:
        await broker.close()


async def test_strict_reply_admission_ignores_bad_and_duplicate_frames() -> None:
    broker = TunnelBroker(max_frame_bytes=512)
    connection = FakeOutboundConnection()
    await broker.bind(*SCOPE, connection)
    try:
        first = asyncio.create_task(broker.call(*SCOPE, {}))
        second = asyncio.create_task(broker.call(*SCOPE, {}))
        first_request, second_request = await connection.requests(2)
        connection.incoming.put_nowait(b"{not-json")
        connection.incoming.put_nowait(b" " * 513)
        duplicate = json.loads(TunnelFrameCodec().encode_reply(*SCOPE, first_request["request_id"], {}))
        raw = json.dumps(duplicate, separators=(",", ":"))
        connection.incoming.put_nowait(
            raw.replace('"type":"reply"', '"type":"reply","type":"reply"').encode()
        )
        for number in ("NaN", "1e9999"):
            connection.incoming.put_nowait(
                raw.replace('"result":{}', f'"result":{{"value":{number}}}').encode()
            )
        connection.reply(first_request, project_id="foreign-project", result={"bad": 1})
        connection.reply(first_request, instance_id="foreign-instance", result={"bad": 2})
        connection.reply(first_request, host="foreign-host", result={"bad": 3})
        connection.reply(first_request, request_id="unknown-request", result={"bad": 4})
        connection.reply(first_request, result={"ok": 1})
        connection.reply(first_request, result={"duplicate": True})
        connection.reply(second_request, result={"ok": 2})

        assert await asyncio.wait_for(first, 0.5) == {"ok": 1}
        assert await asyncio.wait_for(second, 0.5) == {"ok": 2}
        assert broker.pending_count == 0
        assert broker.has_binding(*SCOPE)
    finally:
        await broker.close()


async def test_blocked_send_uses_call_deadline_and_cleans_pending() -> None:
    broker = TunnelBroker(call_timeout=0.02)
    connection = FakeOutboundConnection()
    connection.block_send = True
    await broker.bind(*SCOPE, connection)
    messages: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, message: messages.append(message))
    try:
        blocked = asyncio.create_task(broker.call(*SCOPE, {}))
        request = (await connection.requests())[0]
        # Complete the future with an exception while send is still blocked.
        # Deadline cleanup must retrieve it, not leave an asyncio warning.
        connection.reply(request, error_code="tool_failed")
        await _wait_until(
            lambda: not any(
                binding.pending for binding in broker._bindings.values()
            )
        )
        with pytest.raises(TunnelTimeoutError) as caught:
            await asyncio.wait_for(blocked, 0.5)
        assert "tool_failed" not in str(caught.value)
        assert caught.value.__cause__ is None
        assert broker.pending_count == 0

        connection.block_send = False
        following = asyncio.create_task(broker.call(*SCOPE, {}))
        following_request = (await connection.requests(2))[1]
        connection.reply(request, result={"late": True})
        connection.reply(following_request, result={"current": True})
        assert await asyncio.wait_for(following, 0.5) == {"current": True}
        gc.collect()
        await asyncio.sleep(0)
        assert _future_warnings(messages) == []
    finally:
        connection.block_send = False
        connection.send_release.set()
        await broker.close()
        loop.set_exception_handler(previous_handler)


async def test_send_failure_is_sanitized_and_retrieves_completed_future() -> None:
    broker = TunnelBroker()
    connection = FakeOutboundConnection()
    connection.block_send = True
    await broker.bind(*SCOPE, connection)
    messages: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, message: messages.append(message))
    try:
        pending = asyncio.create_task(broker.call(*SCOPE, {}))
        request = (await connection.requests())[0]
        connection.reply(request, error_code="tool_failed")
        await _wait_until(
            lambda: not any(
                binding.pending for binding in broker._bindings.values()
            )
        )
        connection.send_error = ConnectionError("sensitive transport response")
        connection.send_release.set()
        with pytest.raises(TunnelUnavailableError, match="send failed") as caught:
            await asyncio.wait_for(pending, 0.5)
        assert "sensitive" not in str(caught.value)
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None
        assert broker.pending_count == 0
        gc.collect()
        await asyncio.sleep(0)
        assert _future_warnings(messages) == []
    finally:
        connection.send_release.set()
        await broker.close()
        loop.set_exception_handler(previous_handler)


async def test_close_and_replacement_refuse_pending_calls_without_disturbing_them() -> None:
    broker = TunnelBroker()
    original = FakeOutboundConnection()
    replacement = FakeOutboundConnection()
    await broker.bind(*SCOPE, original)
    pending = asyncio.create_task(broker.call(*SCOPE, {}))
    request = (await original.requests())[0]

    with pytest.raises(TunnelUnavailableError, match="pending"):
        await broker.close()
    assert broker.has_binding(*SCOPE)
    assert original.close_calls == 0
    with pytest.raises(TunnelUnavailableError, match="pending"):
        await broker.bind(*SCOPE, replacement)
    assert replacement.closed
    assert original.close_calls == 0
    assert broker.pending_count == 1

    original.reply(request, result={"ok": True})
    assert await asyncio.wait_for(pending, 0.5) == {"ok": True}
    await broker.close()
    assert original.closed


async def test_close_closes_connection_before_awaiting_cancellation_resistant_reader() -> None:
    broker = TunnelBroker()
    connection = FakeOutboundConnection(cancellation_resistant_recv=True)
    await broker.bind(*SCOPE, connection)
    await asyncio.sleep(0)

    await asyncio.wait_for(broker.close(), 0.5)

    assert connection.closed
    assert connection.close_calls == 1


async def test_early_reply_does_not_make_blocked_send_replaceable() -> None:
    broker = TunnelBroker()
    original = FakeOutboundConnection()
    original.block_send = True
    replacement = FakeOutboundConnection()
    await broker.bind(*SCOPE, original)
    pending = asyncio.create_task(broker.call(*SCOPE, {}))
    request = (await original.requests())[0]
    original.reply(request, result={"early": True})
    await asyncio.sleep(0)

    with pytest.raises(TunnelUnavailableError, match="pending"):
        await broker.close()
    with pytest.raises(TunnelUnavailableError, match="pending"):
        await broker.bind(*SCOPE, replacement)
    assert original.close_calls == 0
    assert replacement.closed

    original.send_release.set()
    assert await asyncio.wait_for(pending, 0.5) == {"early": True}
    await broker.close()
