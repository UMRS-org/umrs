"""Transport-neutral vocabulary and bounded JSON frames for trusted MCP tunnels.

D-49.2 defines only the contract shared by a later broker and its trusted-host
adapter.  An adapter supplies an already authenticated, frame-oriented
:class:`OutboundTunnelConnection`; this module never constructs one.  Calls and
replies carry the exact project, instance, host, and request id so a later
broker can correlate them without a direct-URL fallback.

The codec accepts one complete JSON frame at a time.  It rejects malformed or
oversized input, duplicate object keys, non-finite numbers (including numeric
overflow), and fields outside the fixed schema.  Errors contain field names and
static reasons only: payload text, reply bodies, and transport exception text
are never copied into them.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, NoReturn, Protocol

__all__ = [
    "DEFAULT_MAX_ERROR_CODE_BYTES",
    "DEFAULT_MAX_FRAME_BYTES",
    "DEFAULT_MAX_REQUEST_ID_BYTES",
    "DEFAULT_MAX_SCOPE_BYTES",
    "OutboundTunnelConnection",
    "TunnelBroker",
    "TunnelCallError",
    "TunnelCapacityError",
    "TunnelError",
    "TunnelFrameCodec",
    "TunnelFrameError",
    "TunnelTimeoutError",
    "TunnelUnavailableError",
    "UnknownInstanceError",
]

PROTOCOL_VERSION = 1
DEFAULT_MAX_FRAME_BYTES = 64 * 1024
DEFAULT_MAX_SCOPE_BYTES = 256
DEFAULT_MAX_REQUEST_ID_BYTES = 64
DEFAULT_MAX_ERROR_CODE_BYTES = 128

_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]+\Z")
_ERROR_CODE = re.compile(r"[A-Za-z0-9_.-]+\Z")
_SCOPE_FIELDS = ("project_id", "instance_id", "host")
_CALL_FIELDS = frozenset({"version", "type", "request_id", "payload", *_SCOPE_FIELDS})
_REPLY_FIELDS = frozenset(
    {"version", "type", "request_id", "result", "error", *_SCOPE_FIELDS}
)
_UNSET = object()


class TunnelError(RuntimeError):
    """Base class for trusted-host tunnel outcomes an adapter can map."""


class UnknownInstanceError(TunnelError):
    """No tunnel is known for the exact project, instance, and host."""


class TunnelUnavailableError(TunnelError):
    """A known trusted-host tunnel is unavailable."""


class TunnelCallError(TunnelError):
    """A trusted host rejected a call, without exposing its reply body."""

    def __init__(self, *, code: str = "call_failed") -> None:
        super().__init__("trusted MCP call failed")
        self.code = code


class TunnelTimeoutError(TunnelCallError):
    """A trusted-host call exceeded its deadline."""


class TunnelCapacityError(TunnelError):
    """A configured trusted-host tunnel capacity would be exceeded."""


class TunnelFrameError(TunnelError, ValueError):
    """A tunnel frame or one of its fields violates the wire contract."""


class OutboundTunnelConnection(Protocol):
    """An injected, authenticated connection carrying complete byte frames."""

    async def send(self, frame: bytes) -> None:
        """Send one complete frame; framing and transport belong to the adapter."""

    async def recv(self) -> bytes:
        """Receive one complete frame, or ``b''`` after an orderly close."""

    async def close(self) -> None:
        """Close the connection and wake a pending receive."""


class _JSONRejection(ValueError):
    """Internal, static-reason JSON rejection."""


def _positive_bound(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _JSONRejection("duplicate JSON object key")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise _JSONRejection("literal non-finite JSON number")


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise _JSONRejection("JSON number exceeds the finite float range")
    return number


def _require_json_string_keys(value: Any) -> None:
    """Refuse json.dumps' lossy coercion of non-string object keys."""
    if isinstance(value, dict):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise TunnelFrameError("JSON object keys must be strings")
            _require_json_string_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            _require_json_string_keys(nested)


class TunnelFrameCodec:
    """Encode and decode bounded, exactly scoped tunnel call/reply frames.

    Each scope-field limit is measured in UTF-8 bytes.  Request ids use
    ``[A-Za-z0-9_-]`` and error codes use ``[A-Za-z0-9_.-]`` so their character
    and byte bounds coincide.  The frame limit applies to the complete encoded
    frame in both directions.
    """

    def __init__(
        self,
        *,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        max_scope_bytes: int = DEFAULT_MAX_SCOPE_BYTES,
        max_request_id_bytes: int = DEFAULT_MAX_REQUEST_ID_BYTES,
        max_error_code_bytes: int = DEFAULT_MAX_ERROR_CODE_BYTES,
    ) -> None:
        self.max_frame_bytes = _positive_bound(max_frame_bytes, "max_frame_bytes")
        self.max_scope_bytes = _positive_bound(max_scope_bytes, "max_scope_bytes")
        self.max_request_id_bytes = _positive_bound(
            max_request_id_bytes, "max_request_id_bytes"
        )
        self.max_error_code_bytes = _positive_bound(
            max_error_code_bytes, "max_error_code_bytes"
        )

    def encode_call(
        self,
        project_id: str,
        instance_id: str,
        host: str,
        request_id: str,
        payload: dict[str, Any],
    ) -> bytes:
        """Encode one call after validating its scope and JSON-object payload."""
        frame = {
            "version": PROTOCOL_VERSION,
            "type": "call",
            "project_id": project_id,
            "instance_id": instance_id,
            "host": host,
            "request_id": request_id,
            "payload": payload,
        }
        return self._encode(frame)

    def encode_reply(
        self,
        project_id: str,
        instance_id: str,
        host: str,
        request_id: str,
        result: dict[str, Any] | object = _UNSET,
        *,
        error_code: str | None = None,
    ) -> bytes:
        """Encode exactly one JSON-object result or one bounded error code."""
        frame = {
            "version": PROTOCOL_VERSION,
            "type": "reply",
            "project_id": project_id,
            "instance_id": instance_id,
            "host": host,
            "request_id": request_id,
        }
        if result is not _UNSET:
            frame["result"] = result
        if error_code is not None:
            frame["error"] = {"code": error_code}
        return self._encode(frame)

    def decode(self, encoded: bytes) -> dict[str, Any]:
        """Decode and fully validate one complete call or reply frame."""
        if not isinstance(encoded, bytes):
            raise TunnelFrameError("tunnel frame must be bytes")
        if len(encoded) > self.max_frame_bytes:
            raise TunnelFrameError("tunnel frame exceeds the byte limit")
        frame = self._decode_json(encoded)
        self._validate_frame(frame)
        return frame

    def _encode(self, frame: dict[str, Any]) -> bytes:
        self._validate_frame(frame)
        try:
            _require_json_string_keys(frame)
            encoded = json.dumps(
                frame,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        except TunnelFrameError:
            raise
        except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
            raise TunnelFrameError(
                "frame contains invalid or non-finite JSON"
            ) from None
        if len(encoded) > self.max_frame_bytes:
            raise TunnelFrameError("tunnel frame exceeds the byte limit")
        return encoded

    @staticmethod
    def _decode_json(encoded: bytes) -> Any:
        try:
            return json.loads(
                encoded,
                object_pairs_hook=_object_without_duplicate_keys,
                parse_constant=_reject_json_constant,
                parse_float=_finite_json_float,
            )
        except _JSONRejection as error:
            raise TunnelFrameError(str(error)) from None
        except (ValueError, UnicodeError, RecursionError, OverflowError):
            raise TunnelFrameError("malformed JSON tunnel frame") from None

    def _validate_frame(self, frame: Any) -> None:
        if not isinstance(frame, dict):
            raise TunnelFrameError("tunnel frame must be a JSON object")
        if (
            type(frame.get("version")) is not int
            or frame["version"] != PROTOCOL_VERSION
        ):
            raise TunnelFrameError("unsupported tunnel frame version")
        kind = frame.get("type")
        if kind == "call":
            self._validate_call(frame)
        elif kind == "reply":
            self._validate_reply(frame)
        else:
            raise TunnelFrameError("unknown tunnel frame type")

    def _validate_call(self, frame: dict[str, Any]) -> None:
        if set(frame) != _CALL_FIELDS:
            raise TunnelFrameError("call frame fields do not match the schema")
        self._validate_scope(frame)
        self._validate_request_id(frame.get("request_id"))
        if not isinstance(frame.get("payload"), dict):
            raise TunnelFrameError("call payload must be a JSON object")

    def _validate_reply(self, frame: dict[str, Any]) -> None:
        has_result = "result" in frame
        has_error = "error" in frame
        if has_result == has_error or not set(frame) <= _REPLY_FIELDS:
            raise TunnelFrameError("reply must contain exactly one result or error")
        self._validate_scope(frame)
        self._validate_request_id(frame.get("request_id"))
        if has_result:
            if not isinstance(frame["result"], dict):
                raise TunnelFrameError("reply result must be a JSON object")
        else:
            self._validate_error(frame["error"])

    def _validate_scope(self, frame: dict[str, Any]) -> None:
        for scope_field in _SCOPE_FIELDS:
            value = frame.get(scope_field)
            if not isinstance(value, str) or not value:
                raise TunnelFrameError(f"{scope_field} must be a non-empty string")
            try:
                size = len(value.encode("utf-8"))
            except UnicodeError:
                raise TunnelFrameError(f"{scope_field} must be valid UTF-8") from None
            if size > self.max_scope_bytes:
                raise TunnelFrameError(f"{scope_field} exceeds its byte limit")

    def _validate_request_id(self, value: Any) -> None:
        if not isinstance(value, str) or _REQUEST_ID.fullmatch(value) is None:
            raise TunnelFrameError("request_id has an invalid format")
        if len(value.encode("utf-8")) > self.max_request_id_bytes:
            raise TunnelFrameError("request_id exceeds its byte limit")

    def _validate_error(self, value: Any) -> None:
        if not isinstance(value, dict) or set(value) != {"code"}:
            raise TunnelFrameError("reply error must contain only a code")
        code = value["code"]
        if not isinstance(code, str) or _ERROR_CODE.fullmatch(code) is None:
            raise TunnelFrameError("error code has an invalid format")
        if len(code.encode("utf-8")) > self.max_error_code_bytes:
            raise TunnelFrameError("error code exceeds its byte limit")


@dataclass(frozen=True)
class _Scope:
    project_id: str
    instance_id: str
    host: str


def _scope(project_id: str, instance_id: str, host: str) -> _Scope:
    """Use the frame codec's one scope validator for registry keys too."""
    values = {"project_id": project_id, "instance_id": instance_id, "host": host}
    TunnelFrameCodec()._validate_scope(values)
    return _Scope(project_id, instance_id, host)


@dataclass(eq=False)
class _Binding:
    """One injected connection, owned by exactly one broker collection."""

    connection: OutboundTunnelConnection
    close_task: asyncio.Task[None] | None = None
    closed: bool = False
    reader: asyncio.Task[None] | None = None
    pending: dict[str, asyncio.Future[dict[str, Any]]] = field(default_factory=dict)
    in_flight: set[str] = field(default_factory=set)
    next_request_id: int = 0


def _close_task_succeeded(task: asyncio.Task[None]) -> bool:
    """Inspect a finished close without retaining or exposing its exception."""
    return not task.cancelled() and task.exception() is None


def _consume_close_result(task: asyncio.Task[None]) -> None:
    """Observe a close that outlives a cancelled registry operation."""
    if not task.cancelled():
        task.exception()


class TunnelBroker:
    """Own a bounded set of exact-scope connections, without transport tasks.

    Live bindings belong to ``_bindings``.  Replaced, refused, or closing
    connections belong to ``_cleanup`` until their close succeeds.  All moves
    between those owners and all close awaits hold ``_mutation_lock``.  Setting
    ``_closed`` before waiting for that lock prevents an in-flight replacement
    from reviving the broker.
    """

    def __init__(
        self,
        *,
        max_bindings: int = 32,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        max_pending_calls: int = 64,
        call_timeout: float = 30.0,
    ) -> None:
        self._max_bindings = _positive_bound(max_bindings, "max_bindings")
        self._max_pending_calls = _positive_bound(max_pending_calls, "max_pending_calls")
        self._call_timeout = self._validate_timeout(call_timeout)
        self._codec = TunnelFrameCodec(max_frame_bytes=max_frame_bytes)
        self._bindings: dict[_Scope, _Binding] = {}
        self._cleanup: set[_Binding] = set()
        self._mutation_lock = asyncio.Lock()
        self._closed = False

    @property
    def pending_count(self) -> int:
        """Return the number of calls still sending or awaiting a reply."""
        return sum(len(binding.in_flight) for binding in self._bindings.values())

    def has_binding(self, project_id: str, instance_id: str, host: str) -> bool:
        """Return whether this exact scope has a usable binding."""
        return (
            not self._closed and _scope(project_id, instance_id, host) in self._bindings
        )

    def lookup(
        self, project_id: str, instance_id: str, host: str
    ) -> OutboundTunnelConnection:
        """Return only the connection owned by this exact scope."""
        binding = self._bindings.get(_scope(project_id, instance_id, host))
        if binding is not None and (self._closed or binding.closed):
            raise TunnelUnavailableError("trusted host tunnel is unavailable")
        if binding is None:
            raise UnknownInstanceError(
                "unknown MCP instance for this project and trusted host"
            )
        return binding.connection

    async def bind(
        self,
        project_id: str,
        instance_id: str,
        host: str,
        connection: OutboundTunnelConnection,
    ) -> None:
        """Install a fresh, unowned injected connection.

        A live connection already owned by this broker is never transferred or
        closed by an alias bind; an identical live scope bind is idempotent.
        Refused and replaced connections are closed by their owning operation.
        """
        try:
            await self._mutation_lock.acquire()
        except asyncio.CancelledError:
            self._close_unowned(connection)
            raise
        try:
            try:
                scope = _scope(project_id, instance_id, host)
            except TunnelFrameError as error:
                if self._owned_connection(connection) is not None:
                    raise
                await self._reject(connection, error)
            if self._closed:
                if self._owned_connection(connection) is not None:
                    raise TunnelUnavailableError("tunnel broker is closed")
                await self._reject(
                    connection, TunnelUnavailableError("tunnel broker is closed")
                )
            if self._reuse_owned_connection(scope, connection):
                return
            previous = self._bindings.get(scope)
            if previous is None:
                if len(self._bindings) >= self._max_bindings:
                    await self._reject(
                        connection,
                        TunnelCapacityError("trusted tunnel binding limit reached"),
                    )
                self._install(scope, _Binding(connection))
                return
            await self._replace(scope, previous, connection)
        finally:
            self._mutation_lock.release()

    def _install(self, scope: _Scope, binding: _Binding) -> None:
        """Install one binding and its sole reply reader while serialized."""
        self._bindings[scope] = binding
        binding.reader = asyncio.create_task(self._read_loop(scope, binding))

    async def call(
        self,
        project_id: str,
        instance_id: str,
        host: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Send one exactly scoped call and await its correlated JSON reply."""
        deadline = asyncio.get_running_loop().time() + self._validate_timeout(
            self._call_timeout if timeout is None else timeout
        )
        binding, request_id, frame, future = await self._prepare_call(
            _scope(project_id, instance_id, host), payload
        )
        try:
            await asyncio.wait_for(
                self._send(binding.connection, frame), self._remaining(deadline)
            )
            return await asyncio.wait_for(
                asyncio.shield(future), self._remaining(deadline)
            )
        except asyncio.TimeoutError:
            raise TunnelTimeoutError(code="call_timeout") from None
        finally:
            self._abandon(binding, request_id, future)

    async def _prepare_call(
        self, scope: _Scope, payload: dict[str, Any]
    ) -> tuple[_Binding, str, bytes, asyncio.Future[dict[str, Any]]]:
        """Register a pending call atomically with close and replacement."""
        async with self._mutation_lock:
            binding = self._bindings.get(scope)
            if binding is not None and (self._closed or binding.closed):
                raise TunnelUnavailableError("trusted host tunnel is unavailable")
            if binding is None:
                raise UnknownInstanceError(
                    "unknown MCP instance for this project and trusted host"
                )
            if len(binding.in_flight) >= self._max_pending_calls:
                raise TunnelCapacityError("trusted tunnel pending-call limit reached")
            request_id = self._new_request_id(binding)
            frame = self._codec.encode_call(
                scope.project_id,
                scope.instance_id,
                scope.host,
                request_id,
                payload,
            )
            future = asyncio.get_running_loop().create_future()
            binding.pending[request_id] = future
            binding.in_flight.add(request_id)
            return binding, request_id, frame, future

    @staticmethod
    def _validate_timeout(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("timeout must be a positive finite number")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("timeout must be a positive finite number")
        return float(value)

    @staticmethod
    def _remaining(deadline: float) -> float:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError
        return remaining

    @staticmethod
    def _new_request_id(binding: _Binding) -> str:
        if binding.next_request_id >= 1 << 128:
            raise TunnelCapacityError("trusted tunnel request-id space exhausted")
        request_id = f"{binding.next_request_id:032x}"
        binding.next_request_id += 1
        return request_id

    @staticmethod
    async def _send(connection: OutboundTunnelConnection, frame: bytes) -> None:
        failed = False
        try:
            await connection.send(frame)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - transport text must not cross this boundary
            failed = True
        if failed:
            raise TunnelUnavailableError("trusted host tunnel send failed") from None

    @staticmethod
    def _abandon(
        binding: _Binding, request_id: str, future: asyncio.Future[dict[str, Any]]
    ) -> None:
        """Remove one call and retrieve an exception racing its abandonment."""
        if binding.pending.get(request_id) is future:
            binding.pending.pop(request_id, None)
        binding.in_flight.discard(request_id)
        if not future.done():
            future.cancel()
        elif not future.cancelled():
            future.exception()

    async def _read_loop(self, scope: _Scope, binding: _Binding) -> None:
        """Consume only strict replies for this binding; loss handling is D-49.3."""
        while True:
            try:
                encoded = await binding.connection.recv()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - transport errors are untrusted input
                return
            if not encoded:
                return
            try:
                frame = self._codec.decode(encoded)
            except TunnelFrameError:
                continue
            self._receive(scope, binding, frame)

    @staticmethod
    def _receive(scope: _Scope, binding: _Binding, frame: dict[str, Any]) -> None:
        if frame.get("type") != "reply" or any(
            frame.get(field) != getattr(scope, field) for field in _SCOPE_FIELDS
        ):
            return
        request_id = frame["request_id"]
        future = binding.pending.get(request_id)
        if future is None or future.done():
            return
        binding.pending.pop(request_id, None)
        if "error" in frame:
            future.set_exception(TunnelCallError(code=frame["error"]["code"]))
        else:
            future.set_result(frame["result"])

    def _reuse_owned_connection(
        self, scope: _Scope, connection: OutboundTunnelConnection
    ) -> bool:
        """Reuse only the same live scope; never close an aliased owner."""
        owner = self._owned_connection(connection)
        if owner is None:
            return False
        if self._closed:
            raise TunnelUnavailableError("tunnel broker is closed")
        if (
            self._bindings.get(scope) is owner
            and not owner.closed
            and owner.close_task is None
        ):
            return True
        raise TunnelUnavailableError("tunnel connection is already owned")

    def _owned_connection(
        self, connection: OutboundTunnelConnection
    ) -> _Binding | None:
        for binding in self._bindings.values():
            if binding.connection is connection:
                return binding
        for binding in self._cleanup:
            if binding.connection is connection:
                return binding
        return None

    def _has_active_calls(self) -> bool:
        """Check calls before close requests latch the registry closed."""
        owned = [*self._bindings.values(), *self._cleanup]
        return any(binding.in_flight or binding.pending for binding in owned)

    def _close_unowned(self, connection: OutboundTunnelConnection) -> None:
        """Give a lock-acquisition-cancelled connection one cleanup owner."""
        if self._owned_connection(connection) is not None:
            return
        binding = _Binding(connection)
        self._cleanup.add(binding)
        self._get_close_task(binding)

    async def close(self) -> None:
        """Close every owned connection; retry unfinished cleanup on each call."""
        if self._has_active_calls():
            raise TunnelUnavailableError("trusted tunnel close has pending calls")
        self._closed = True
        async with self._mutation_lock:
            if self._has_active_calls():
                raise TunnelUnavailableError("trusted tunnel close has pending calls")
            self._cleanup.update(self._bindings.values())
            # Keep the bounded scope entries as closed tombstones.  Lookup
            # rejects them, while their identity prevents a post-close alias
            # from being closed a second time.
            failure: TunnelUnavailableError | None = None
            attempted: set[_Binding] = set()
            while True:
                pending = self._cleanup - attempted
                if not pending:
                    break
                binding = pending.pop()
                attempted.add(binding)
                try:
                    await self._close_binding(binding)
                except TunnelUnavailableError as error:
                    if failure is None:
                        failure = error
            if failure is not None:
                raise failure

    async def _replace(
        self,
        scope: _Scope,
        previous: _Binding,
        connection: OutboundTunnelConnection,
    ) -> None:
        if previous.in_flight or previous.pending:
            await self._reject(
                connection,
                TunnelUnavailableError("trusted tunnel replacement has pending calls"),
            )
        incoming = _Binding(connection)
        self._cleanup.add(incoming)
        try:
            await self._close_binding(previous)
        except asyncio.CancelledError:
            # A cancelled replacement still refuses the incoming connection.
            # Start its close while the old close remains independently owned.
            self._get_close_task(incoming)
            if self._bindings.get(scope) is previous:
                self._bindings.pop(scope, None)
            if not previous.closed:
                self._cleanup.add(previous)
            raise
        except TunnelUnavailableError:
            await self._close_failed_incoming(incoming)
            raise
        if self._closed:
            await self._retire(
                incoming, TunnelUnavailableError("tunnel broker is closed")
            )
        self._bindings.pop(scope, None)
        self._install(scope, incoming)
        self._cleanup.discard(incoming)

    async def _close_failed_incoming(self, binding: _Binding) -> None:
        """Close an uninstalled replacement without masking the old close error."""
        try:
            await self._close_binding(binding)
        except TunnelUnavailableError:
            return

    async def _reject(
        self, connection: OutboundTunnelConnection, error: TunnelError
    ) -> NoReturn:
        await self._retire(_Binding(connection), error)

    async def _retire(self, binding: _Binding, error: TunnelError) -> NoReturn:
        """Best-effort close a refused binding, preserving its typed refusal."""
        self._cleanup.add(binding)
        try:
            await self._close_binding(binding)
        except TunnelUnavailableError:
            pass
        raise error

    def _get_close_task(self, binding: _Binding) -> asyncio.Task[None]:
        task = binding.close_task
        if task is not None and task.done() and task.cancelled():
            task = None
        if task is None:
            task = asyncio.create_task(self._close_connection(binding.connection))
            task.add_done_callback(_consume_close_result)
            binding.close_task = task
        return task

    async def _close_binding(self, binding: _Binding) -> None:
        if binding.closed:
            self._cleanup.discard(binding)
            return
        task = self._get_close_task(binding)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                if task.cancelled():
                    binding.close_task = None
                elif _close_task_succeeded(task):
                    await self._finish_reader(binding)
                    self._mark_closed(binding)
                else:
                    binding.close_task = None
            raise
        except TunnelUnavailableError:
            binding.close_task = None
            raise
        else:
            await self._finish_reader(binding)
            self._mark_closed(binding)

    @staticmethod
    async def _finish_reader(binding: _Binding) -> None:
        """Close has already woken recv; cancellation is only a final backstop."""
        reader = binding.reader
        if reader is None or reader is asyncio.current_task():
            return
        if not reader.done():
            reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        binding.reader = None

    def _mark_closed(self, binding: _Binding) -> None:
        binding.closed = True
        self._cleanup.discard(binding)

    @staticmethod
    async def _close_connection(connection: OutboundTunnelConnection) -> None:
        failed = False
        try:
            await connection.close()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - transport text must not cross this boundary
            failed = True
        if failed:
            # Raise after the except block so no raw cause or context is retained.
            raise TunnelUnavailableError("trusted host tunnel close failed") from None
