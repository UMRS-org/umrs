"""
UMRS Python Client.

Experimental: run a registered workflow over HTTPS, without R4::

    import umrs.client

    session = umrs.client.connect()
    result = session.run("count-words", data="./texts", download="./out")

See ``doc/python_client.md``. The names in ``__all__`` are the public ones.
They are loaded on first use, so this import stays small and never loads
server code.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cli import main
    from .client import UMRSClient
    from .errors import UMRSError
    from .session import RunResult, Session, connect

_EXPORTS = {
    "RunResult": "session",
    "Session": "session",
    "UMRSClient": "client",
    "UMRSError": "errors",
    "connect": "session",
    "main": "cli",
}

__all__ = [
    "RunResult",
    "Session",
    "UMRSClient",
    "UMRSError",
    "connect",
    "main",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module}"), name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
