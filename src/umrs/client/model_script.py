"""``umrs model register --type science --script-file FILE``, client half.

Reads the ``script`` block from a YAML or JSON file. The file holds the block
itself, or an object whose only key is ``script``. The server checks the
values (``umrs.model_registry.script_contract``); this module only makes sure
that there is an object to send.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from umrs.client import model_http

MAX_FILE_BYTES = 256 * 1024


def _parsed(path: Path) -> Any:
    """The file's content. Raises ValueError when it cannot be read."""
    import yaml

    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"larger than {MAX_FILE_BYTES} bytes")
        text = raw.decode("utf-8")
        data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
        json.dumps(data)  # a YAML date, for example, has no JSON form
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read script file {path}: {exc}") from exc
    return data


def read_script_file(path: str) -> dict[str, Any]:
    """The script block in *path*. Raises ValueError naming the defect."""
    data = _parsed(Path(path).expanduser())
    if isinstance(data, dict) and set(data) == {"script"}:
        data = data["script"]
    if not isinstance(data, dict):
        raise ValueError(f"Script file {path} must hold one object")  # noqa: TRY004 — one error type for the CLI
    return data


def _check_place(args: argparse.Namespace) -> None:
    folder = getattr(args, "from_folder", None)
    if bool(args.path) == bool(folder):
        raise ValueError(
            "Say where the model is: a PATH on the server, or --from FOLDER to send "
            "a local folder"
        )
    if folder and args.model_type != "science":
        raise ValueError("--from is only for --type science")
    if getattr(args, "bucket", None) and not folder:
        raise ValueError("--bucket goes with --from")


def register_fields(args: argparse.Namespace) -> dict[str, Any]:
    """What ``model register`` sends, over ZeroMQ and over HTTP alike."""
    _check_place(args)
    # ``model delete`` would take a name of the id form as an id.
    model_http.check_not_an_id(args.name)
    script_file = getattr(args, "script_file", None)
    if bool(script_file) != (args.model_type == "science"):
        raise ValueError("--type science and --script-file go together")
    return {
        "name": args.name,
        "path": args.path,
        "model_type": args.model_type,
        "scope": args.scope,
        "project_id": getattr(args, "project_id", None),
        "description": args.description,
        "huggingface_id": args.huggingface_id,
        "script": read_script_file(script_file) if script_file else None,
    }
