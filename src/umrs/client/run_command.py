"""The commands that send files, run something and get files back::

    umrs workflow run NAME --data PATH --download DIR
    umrs model run NAME --data PATH --download DIR
    umrs model register NAME --type science --script-file FILE --from FOLDER

They are the command line of ``Session.run``, ``run_model`` and
``register_model`` (:mod:`umrs.client.session`). This module reads arguments
and prints; the work is in the session.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from umrs.client.errors import UMRSError
from umrs.client.model_script import register_fields
from umrs.client.session import RunResult, Session, connect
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


def _reply(
    config: GatewayConfig, work: Callable[[Session], dict[str, Any]]
) -> dict[str, Any]:
    """Do *work* in a session; a failure becomes the reply of the command."""
    try:
        session = connect(gateway_url=config.gateway_url, token=config.api_key)
        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)
            warnings.showwarning = _print_warning
            return work(session)
    except UMRSError as exc:
        return _error_reply(exc)


def run(
    args: argparse.Namespace, config: GatewayConfig, params: dict[str, Any]
) -> dict[str, Any]:
    """Call ``Session.run``; returns the reply that the command prints."""

    def work(session: Session) -> dict[str, Any]:
        result = session.run(
            args.workflow_name,
            data=data_argument(args.data),
            download=args.download,
            params=params,
            on_progress=_say,
        )
        return _result_reply(result)

    return _reply(config, work)


def results(args: argparse.Namespace, config: GatewayConfig) -> dict[str, Any]:
    """Download the files of a finished run; returns the reply to print."""

    def work(session: Session) -> dict[str, Any]:
        execution = session.status(args.execution_id)
        state = str(execution.get("status") or "unknown")
        if state != "succeeded":
            reason = execution.get("error") or "the server gave no reason"
            raise UMRSError(
                f"The run {args.execution_id} is {state}: {reason}", code="run_not_finished"
            )
        values = session.results(args.execution_id)
        files = session.download(args.execution_id, args.download)
        result = RunResult(
            args.execution_id,
            state,
            results=dict(values.get("results") or {}),
            files=files,
        )
        return _result_reply(result)

    return _reply(config, work)


def run_model(
    args: argparse.Namespace,
    config: GatewayConfig,
    params: dict[str, Any],
    bucket: str | None,
) -> dict[str, Any]:
    """Call ``Session.run_model``; returns the reply that the command prints."""

    def work(session: Session) -> dict[str, Any]:
        result = session.run_model(
            args.name,
            data=data_argument(args.data),
            download=args.download,
            params=params,
            bucket=bucket,
            on_progress=_say,
        )
        return _result_reply(result)

    return _reply(config, work)


def register_model(
    args: argparse.Namespace, config: GatewayConfig, bucket: str | None
) -> dict[str, Any]:
    """Call ``Session.register_model``; returns the reply of the command."""

    def work(session: Session) -> dict[str, Any]:
        fields = register_fields(args)
        del fields["path"], fields["model_type"]  # --from says both
        entry = session.register_model(
            folder=args.from_folder, bucket=bucket, on_progress=_say, **fields
        )
        name, scope = entry["name"], entry["scope"]
        message = f"Model '{name}' registered ({scope} scope)"
        state = {"model_status": entry.get("status"), "message": message}
        return {**entry, **state, "status": "ok"}

    return _reply(config, work)


def _error_reply(exc: UMRSError) -> dict[str, Any]:
    return {
        "status": "error",
        "message": exc.message,
        "code": exc.code,
        "http_status": exc.http_status,
        "request_id": exc.request_id,
        "execution_id": exc.run_id,
    }


def _result_reply(result: RunResult) -> dict[str, Any]:
    return {
        "status": "ok",
        "execution_id": result.run_id,
        "workflow_name": result.workflow,
        "bucket": result.bucket,
        "execution": {
            "execution_id": result.run_id,
            "status": result.status,
            "results": result.results,
        },
        "files": [str(path) for path in result.files],
    }
