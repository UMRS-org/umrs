"""The host's token for a sandbox's sidecar (ADR-098 D-6).

A lease issued to an agent host is bound to that host. The server takes it
on the worker rail and the inference relay only beside a host token, so the
worker's calls must carry one. The worker never holds it: the sidecar
(nginx in the egress pod) adds the header to what it forwards, from one
file::

    <session dir>/host/token.conf      (0600, in a 0700 directory)
        proxy_set_header x-umrs-host-token "<token>";

which the launch code mounts read-only into the nginx container and includes
in both proxied locations (``umrs.hosts.inline``). The sidecar replaces
whatever the worker sent under that name.

A host token lives 300 s. The agent writes a new one every
:data:`REFRESH_SECONDS` (the file is replaced by a rename) and signals nginx
to read its configuration again; requests in flight keep the connection they
have, and the worker is not restarted. The token is in that file and in
nginx's memory only: not in an argument, not in a container's environment,
not in a log.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

from umrs.hosts.agent.client import TOKEN_HEADER
from umrs.hosts.inline import EDGE_CA_FILE, HOST_TOKEN_FILE

#: Three refreshes within one token's life: two may fail.
REFRESH_SECONDS = 100.0
#: What may stand between the quotes of the nginx directive.
_TOKEN = re.compile(r"umrs-host\.v1\.[A-Za-z0-9_-]{1,2048}\.[A-Za-z0-9_-]{1,512}")


class RelayRefused(ValueError):
    """The signer answered something that is not a host token."""

    def __init__(self) -> None:
        super().__init__("host_token_shape")


class RelayToken:
    """Writes the sidecar's token file. ``sign`` returns a fresh host token
    (no use, no body: the kind the rail and the relay take). ``ca_bundle``
    is the file of certificates the sidecar checks the edge against; it is
    copied beside the token when the sidecar forwards to an edge."""

    def __init__(self, sign: Callable[[], str], ca_bundle: Path | None = None) -> None:
        self._sign = sign
        self._ca_bundle = ca_bundle

    def __repr__(self) -> str:
        return "RelayToken()"

    def write(self, directory: Path) -> None:
        """A fresh token into ``directory`` (created 0700), by a rename."""
        token = self._sign()
        if not isinstance(token, str) or not _TOKEN.fullmatch(token):
            raise RelayRefused
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self._ca_bundle is not None:
            _replace(directory / EDGE_CA_FILE, self._ca_bundle.read_bytes())
        line = f'proxy_set_header {TOKEN_HEADER} "{token}";\n'
        _replace(directory / HOST_TOKEN_FILE, line.encode("ascii"))


def _replace(target: Path, data: bytes) -> None:
    """``target`` with new content, 0600, never seen half written."""
    fresh = target.with_name(target.name + ".new")
    handle = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    os.replace(fresh, target)


__all__ = ["REFRESH_SECONDS", "RelayRefused", "RelayToken"]
