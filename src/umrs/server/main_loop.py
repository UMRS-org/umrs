"""The server's main event loop, reachable from worker threads.

A workflow run executes in its own thread. Some of what it starts must
outlive the call that started it: a provision submits its Slurm job and
leaves a ``_finalize_provision`` task running until the endpoint is READY
(``EndpointProvisioningService.provision``). Under ``asyncio.run`` in the run
thread, that task is cancelled when the call returns, so a run-started
endpoint could stay PROVISIONING until its walltime, its serving clock never
started.

The sidecar registers its loop at boot (:func:`set_main_loop`, next to the
janitor start) and clears it at shutdown. :func:`run_on_main_loop` submits a
coroutine to that loop and waits for its result in the calling thread, so
the tasks the coroutine starts keep running on a loop that lives as long as
the server.

With no loop registered (unit tests, a process without the sidecar) it falls
back to ``asyncio.run`` and logs a WARNING: the old behaviour.

Rule: code running on the main loop never takes a threading lock that a run
thread holds while it waits here (``step_endpoint_ensure._ENSURE_LOCK``): the
run thread would wait for the loop and the loop for the lock.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Seconds a caller waits for the main loop's answer by default.
DEFAULT_TIMEOUT_SEC = 120.0

_lock = threading.Lock()
_main_loop: asyncio.AbstractEventLoop | None = None


def set_main_loop(loop: asyncio.AbstractEventLoop | None) -> None:
    """Register the server's loop (``None`` clears it, at shutdown)."""
    global _main_loop
    with _lock:
        _main_loop = loop


def get_main_loop() -> asyncio.AbstractEventLoop | None:
    """The registered loop while it can still run work, else None."""
    with _lock:
        loop = _main_loop
    if loop is None or loop.is_closed() or not loop.is_running():
        return None
    return loop


def _on_thread_of(loop: asyncio.AbstractEventLoop) -> bool:
    try:
        return asyncio.get_running_loop() is loop
    except RuntimeError:
        return False


def run_on_main_loop(
    coro: Coroutine[Any, Any, T], timeout_sec: float = DEFAULT_TIMEOUT_SEC
) -> T:
    """Run *coro* on the main loop and return its result in this thread.

    Raises ``TimeoutError`` after *timeout_sec*, and ``RuntimeError`` when
    called from the main loop's own thread, which would wait on itself
    forever.

    A timeout stops the wait, never the coroutine: cancelled inside a
    provision after the scheduler accepted the job, it would leave a job
    running that no registry row tracks (nothing could stop it before its
    walltime). It finishes on the main loop; its outcome is logged.
    """
    loop = get_main_loop()
    if loop is None:
        logger.warning(
            "no main event loop registered; running on a private loop "
            "(tasks the call leaves running are cancelled when it returns)"
        )
        return asyncio.run(coro)
    if _on_thread_of(loop):
        coro.close()
        raise RuntimeError("run_on_main_loop called from the main loop's own thread")
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return future.result(timeout_sec)
    except concurrent.futures.TimeoutError:
        future.add_done_callback(_log_late_outcome)
        raise


def _log_late_outcome(future: concurrent.futures.Future) -> None:
    """The outcome of a call its caller stopped waiting for."""
    if future.cancelled():
        logger.warning("main-loop call ended cancelled after its caller timed out")
    elif future.exception() is not None:
        logger.warning(
            "main-loop call failed after its caller timed out: %s", future.exception()
        )
    else:
        logger.info("main-loop call finished after its caller timed out")
