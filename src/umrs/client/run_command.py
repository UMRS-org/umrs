"""``umrs workflow run NAME --data PATH --download DIR``: the command line of
:meth:`umrs.client.session.Session.run`. It reads arguments and prints; the
work is in the session."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any

from umrs.client.errors import UMRSError
from umrs.client.session import RunResult, connect
from umrs.client.transport import GatewayConfig


def data_argument(items: list[str]) -> dict[str, list[str]] | None:
    """``[DEST=]PATH`` items as the ``data`` argument of ``Session.run``.

    A path that exists is a path, also when its name holds a ``=``.
    """
    data: dict[str, list[str]] = {}
    for item in items:
        destination, sign, path = item.partition("=")
        if not sign or Path(item).expanduser().exists():
            destination, path = "", item
        data.setdefault(destination.strip(), []).append(path)
    return data or None


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _print_warning(message: Warning | str, *_args: Any, **_kwargs: Any) -> None:
    _say(f"warning: {message}")


def run(
    args: argparse.Namespace, config: GatewayConfig, params: dict[str, Any]
) -> dict[str, Any]:
    """Call ``Session.run``; returns the reply that the command prints."""
    try:
        session = connect(gateway_url=config.gateway_url, token=config.api_key)
        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)
            warnings.showwarning = _print_warning
            result = session.run(
                args.workflow_name,
                data=data_argument(args.data),
                download=args.download,
                params=params,
                on_progress=_say,
            )
    except UMRSError as exc:
        return _error_reply(exc)
    return _result_reply(args.workflow_name, result)


def _error_reply(exc: UMRSError) -> dict[str, Any]:
    return {
        "status": "error",
        "message": exc.message,
        "code": exc.code,
        "http_status": exc.http_status,
        "request_id": exc.request_id,
        "execution_id": exc.run_id,
    }


def _result_reply(name: str, result: RunResult) -> dict[str, Any]:
    return {
        "status": "ok",
        "execution_id": result.run_id,
        "workflow_name": name,
        "bucket": result.bucket,
        "execution": {
            "execution_id": result.run_id,
            "status": result.status,
            "results": result.results,
        },
        "files": [str(path) for path in result.files],
    }
