"""D-49.2: serialized ownership tests for the trusted tunnel registry."""

from __future__ import annotations

import asyncio

import pytest
from umrs.mcp.tunnel import (
    TunnelBroker,
    TunnelCapacityError,
    TunnelFrameError,
    TunnelUnavailableError,
    UnknownInstanceError,
)

pytestmark = pytest.mark.asyncio

PROJECT = "project-a"
INSTANCE = "instance-a"
HOST = "trusted-host-a"
SCOPE = (PROJECT, INSTANCE, HOST)


class ControlledConnection:
    """An injected close-only fake whose completion is controlled by each test."""

    def __init__(self, *, block_close: bool = False, close_error: Exception | None = None) -> None:
        self.close_calls = 0
        self.closed = False
        self.close_started = asyncio.Event()
        self.close_finished = asyncio.Event()
        self.close_release = asyncio.Event()
        self._block_close = block_close
        self._close_error = close_error

    async def close(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        if self._block_close:
            await self.close_release.wait()
        if self._close_error is not None:
            error = self._close_error
            self._close_error = None
            raise error
        self.closed = True
        self.close_finished.set()


async def test_concurrent_close_and_rebind_never_revives_closed_broker() -> None:
    broker = TunnelBroker(max_bindings=1)
    old = ControlledConnection(block_close=True)
    replacement = ControlledConnection()
    await broker.bind(*SCOPE, old)

    rebind = asyncio.create_task(broker.bind(*SCOPE, replacement))
    await asyncio.wait_for(old.close_started.wait(), timeout=1)
    # Replacement is transactional: the old owner remains usable until its
    # close succeeds, while the incoming connection is owned by cleanup.
    assert broker.lookup(*SCOPE) is old
    assert old.close_calls == 1

    closing = asyncio.create_task(broker.close())
    await asyncio.sleep(0)  # Run close to its lock wait; no timing-based race.
    assert not closing.done()
    with pytest.raises(TunnelUnavailableError):
        broker.lookup(*SCOPE)

    refused = ControlledConnection()
    reviving_bind = asyncio.create_task(broker.bind(*SCOPE, refused))
    await asyncio.sleep(0)
    assert not reviving_bind.done()
    old.close_release.set()

    with pytest.raises(TunnelUnavailableError, match="closed"):
        await asyncio.wait_for(rebind, timeout=1)
    await asyncio.wait_for(closing, timeout=1)
    with pytest.raises(TunnelUnavailableError, match="closed"):
        await asyncio.wait_for(reviving_bind, timeout=1)

    assert (old.close_calls, replacement.close_calls, refused.close_calls) == (1, 1, 1)
    assert (old.closed, replacement.closed, refused.closed) == (True, True, True)
    assert not broker.has_binding(*SCOPE)
    with pytest.raises(TunnelUnavailableError):
        broker.lookup(*SCOPE)

    await broker.close()
    assert (old.close_calls, replacement.close_calls, refused.close_calls) == (1, 1, 1)


async def test_capacity_refusal_closes_incoming_and_preserves_old_binding() -> None:
    broker = TunnelBroker(max_bindings=1)
    existing = ControlledConnection()
    refused = ControlledConnection()
    await broker.bind(*SCOPE, existing)

    with pytest.raises(TunnelCapacityError, match="binding limit"):
        await broker.bind(PROJECT, "instance-b", "trusted-host-b", refused)

    assert refused.close_calls == 1
    assert refused.closed
    assert existing.close_calls == 0
    assert broker.lookup(*SCOPE) is existing
    await broker.close()
    assert existing.close_calls == 1


async def test_replacement_close_failure_restores_old_and_closes_incoming() -> None:
    broker = TunnelBroker()
    old = ControlledConnection(close_error=ConnectionError("sensitive transport detail"))
    incoming = ControlledConnection()
    await broker.bind(*SCOPE, old)

    with pytest.raises(TunnelUnavailableError, match="close failed") as caught:
        await broker.bind(*SCOPE, incoming)

    assert "sensitive" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert broker.lookup(*SCOPE) is old
    assert (old.close_calls, incoming.close_calls, incoming.closed) == (1, 1, True)

    await broker.close()
    assert (old.close_calls, old.closed) == (2, True)


async def test_cancelled_first_close_finishes_through_successful_retry() -> None:
    broker = TunnelBroker()
    connection = ControlledConnection(block_close=True)
    await broker.bind(*SCOPE, connection)

    first_close = asyncio.create_task(broker.close())
    await asyncio.wait_for(connection.close_started.wait(), timeout=1)
    first_close.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_close
    assert not broker.has_binding(*SCOPE)

    retry = asyncio.create_task(broker.close())
    await asyncio.sleep(0)
    assert connection.close_calls == 1
    connection.close_release.set()
    await asyncio.wait_for(retry, timeout=1)

    assert connection.closed
    assert connection.close_calls == 1
    await broker.close()
    assert connection.close_calls == 1


async def test_cancelled_rebind_retires_old_and_closes_incoming() -> None:
    broker = TunnelBroker()
    old = ControlledConnection(block_close=True)
    incoming = ControlledConnection()
    await broker.bind(*SCOPE, old)

    rebind = asyncio.create_task(broker.bind(*SCOPE, incoming))
    await asyncio.wait_for(old.close_started.wait(), timeout=1)
    rebind.cancel()
    with pytest.raises(asyncio.CancelledError):
        await rebind
    assert not broker.has_binding(*SCOPE)
    with pytest.raises(UnknownInstanceError):
        broker.lookup(*SCOPE)
    await asyncio.wait_for(incoming.close_finished.wait(), timeout=1)

    old.close_release.set()
    await asyncio.wait_for(old.close_finished.wait(), timeout=1)
    await broker.close()
    assert (old.close_calls, incoming.close_calls) == (1, 1)
    assert (old.closed, incoming.closed) == (True, True)


async def test_cancelled_close_adopts_a_close_completed_before_retry() -> None:
    broker = TunnelBroker()
    connection = ControlledConnection(block_close=True)
    await broker.bind(*SCOPE, connection)
    first_close = asyncio.create_task(broker.close())
    await asyncio.wait_for(connection.close_started.wait(), timeout=1)
    first_close.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_close
    connection.close_release.set()
    await asyncio.wait_for(connection.close_finished.wait(), timeout=1)

    await broker.close()
    assert connection.close_calls == 1


async def test_cancelled_bind_waiting_for_lock_closes_unowned_connection() -> None:
    broker = TunnelBroker()
    old = ControlledConnection(block_close=True)
    incoming = ControlledConnection()
    await broker.bind(*SCOPE, old)
    closing = asyncio.create_task(broker.close())
    await asyncio.wait_for(old.close_started.wait(), timeout=1)

    waiting_bind = asyncio.create_task(broker.bind(*SCOPE, incoming))
    await asyncio.sleep(0)
    waiting_bind.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_bind
    await asyncio.wait_for(incoming.close_finished.wait(), timeout=1)

    old.close_release.set()
    await asyncio.wait_for(closing, timeout=1)
    await broker.close()
    assert (old.close_calls, incoming.close_calls) == (1, 1)


async def test_cancelled_bind_close_failure_is_reported_and_retried() -> None:
    broker = TunnelBroker()
    old = ControlledConnection(block_close=True)
    incoming = ControlledConnection(close_error=ConnectionError("sensitive close detail"))
    await broker.bind(*SCOPE, old)
    closing = asyncio.create_task(broker.close())
    await asyncio.wait_for(old.close_started.wait(), timeout=1)

    waiting_bind = asyncio.create_task(broker.bind(*SCOPE, incoming))
    await asyncio.sleep(0)
    waiting_bind.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_bind
    await asyncio.wait_for(incoming.close_started.wait(), timeout=1)
    await asyncio.sleep(0)

    old.close_release.set()
    with pytest.raises(TunnelUnavailableError, match="close failed"):
        await asyncio.wait_for(closing, timeout=1)
    assert not incoming.closed

    await broker.close()
    assert incoming.closed
    assert (old.close_calls, incoming.close_calls) == (1, 2)


async def test_one_connection_has_one_owner_and_alias_refusal_preserves_it() -> None:
    broker = TunnelBroker(max_bindings=2)
    first = ControlledConnection()
    second = ControlledConnection()
    other_scope = (PROJECT, "instance-b", "trusted-host-b")
    third_scope = (PROJECT, "instance-c", "trusted-host-c")
    await broker.bind(*SCOPE, first)
    await broker.bind(*other_scope, second)

    await broker.bind(*SCOPE, first)
    with pytest.raises(TunnelUnavailableError, match="already owned"):
        await broker.bind(*third_scope, first)
    assert broker.lookup(*SCOPE) is first
    assert first.close_calls == 0

    extra = ControlledConnection()
    with pytest.raises(TunnelCapacityError):
        await broker.bind(*third_scope, extra)
    assert extra.close_calls == 1
    await broker.close()
    assert (first.close_calls, second.close_calls) == (1, 1)
    with pytest.raises(TunnelUnavailableError, match="closed"):
        await broker.bind(*SCOPE, first)
    assert first.close_calls == 1


async def test_close_failure_is_sanitized_and_retryable() -> None:
    broker = TunnelBroker()
    connection = ControlledConnection(close_error=OSError("secret response text"))
    await broker.bind(*SCOPE, connection)

    with pytest.raises(TunnelUnavailableError, match="close failed") as caught:
        await broker.close()
    assert "secret" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert not broker.has_binding(*SCOPE)

    await broker.close()
    assert connection.closed
    assert connection.close_calls == 2
    await broker.close()
    assert connection.close_calls == 2


async def test_foreign_project_lookup_is_unknown_instead_of_borrowing() -> None:
    broker = TunnelBroker()
    connection = ControlledConnection()
    await broker.bind(*SCOPE, connection)

    assert broker.lookup(*SCOPE) is connection
    foreign_scopes = (
        ("foreign-project", INSTANCE, HOST),
        (PROJECT, "foreign-instance", HOST),
        (PROJECT, INSTANCE, "foreign-host"),
    )
    for scope in foreign_scopes:
        assert not broker.has_binding(*scope)
        with pytest.raises(UnknownInstanceError):
            broker.lookup(*scope)
    assert connection.close_calls == 0
    await broker.close()


async def test_invalid_scope_refusal_closes_injected_connection() -> None:
    broker = TunnelBroker()
    connection = ControlledConnection()

    with pytest.raises(TunnelFrameError):
        await broker.bind("", INSTANCE, HOST, connection)

    assert connection.close_calls == 1
    assert connection.closed
    await broker.close()
    assert connection.close_calls == 1
