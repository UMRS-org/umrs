"""Sandboxes on an agent host: the inline runtime, driven by the agent.

Nothing is launched here by hand. :class:`Sandboxes` builds an
``InlineHostRuntime`` (``umrs.hosts.inline``) for each call, so the network,
the egress pod, the hardening of the worker container and the teardown are
the inline mode's, argument for argument. Two things differ, both through the
seams that runtime already has:

- the *broker* it asks for a lease is :class:`_HandedLease`, which answers
  with the lease the server issued at the claim. The token leaves it once,
  into ``podman secret create … -`` (stdin). A lease of an agent host is
  bound to the host, not to the egress address, and is revoked by the
  server, so binding and revoking are no-ops here;
- the *podman runner* adds three labels to the worker container. That is
  how a restarted agent finds the sandboxes it started.

With a ``relay`` (``umrs.hosts.agent.relay``) the runtime also gives the
sidecar the host's token, which the server asks for beside a lease of an
agent host, and :meth:`Sandboxes.refresh` renews it.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from umrs.hosts.agent.guard import ASSIGNMENT_ID, SESSION_ID, Offer
from umrs.hosts.agent.relay import RelayRefused
from umrs.hosts.inline import (
    HOST_TOKEN_DIR,
    EdgeUplink,
    InlineHostRuntime,
    TeardownError,
    sidecar_name,
)
from umrs.hosts.runtime import (
    SESSION_DIR_ROOT,
    PodmanRunner,
    WorkerSpec,
    default_podman_runner,
)

logger = logging.getLogger(__name__)

LABEL_HOST = "io.umrs.hostd.host"
LABEL_ASSIGNMENT = "io.umrs.hostd.assignment"
LABEL_SESSION = "io.umrs.hostd.session"
_PODMAN_FAILURES = (OSError, subprocess.SubprocessError)


class _HandedLease:
    """The lease of a claim answer, as the broker the inline runtime asks."""

    __slots__ = ("_lease_id", "_token")

    def __init__(self, lease_id: str = "", token: str = "") -> None:
        self._lease_id = lease_id
        self._token = token

    def issue_lease(self, *_args: Any, **_kwargs: Any) -> tuple[Any, str]:
        return SimpleNamespace(lease_id=self._lease_id, expires_at=None), self._token

    def bind_egress_ip(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    def revoke_by_session(self, *_args: Any, **_kwargs: Any) -> int:
        return 0


def _labelled(
    podman: PodmanRunner, worker: str, labels: dict[str, str]
) -> PodmanRunner:
    """``podman`` with ``labels`` on the ``run`` of the container ``worker``."""
    extra = tuple(arg for k, v in labels.items() for arg in ("--label", f"{k}={v}"))

    def run(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
        if args[:1] == ("run",) and worker in args:
            args = ("run", *extra, *args[1:])
        return podman(*args, input_text=input_text)

    return run


@dataclass(frozen=True)
class Started:
    ok: bool
    #: The step that failed.
    step: str = ""
    #: False when something of the sandbox may be left on the host.
    clean: bool = True


@dataclass(frozen=True)
class Found:
    """A worker container this host's agent started."""

    assignment_id: str
    session_id: str
    running: bool
    exit_code: int = 0


def _found(row: Any) -> Found | None:
    labels = row.get("Labels") if isinstance(row, dict) else None
    if not isinstance(labels, dict):
        return None
    assignment_id = str(labels.get(LABEL_ASSIGNMENT, ""))
    session_id = str(labels.get(LABEL_SESSION, ""))
    if not ASSIGNMENT_ID.fullmatch(assignment_id) or not SESSION_ID.fullmatch(
        session_id
    ):
        return None
    code = row.get("ExitCode")
    return Found(
        assignment_id,
        session_id,
        running=str(row.get("State", "")).lower() == "running",
        exit_code=code if isinstance(code, int) else 0,
    )


class Sandboxes:
    """Start, stop and find the sandboxes of one agent host."""

    def __init__(
        self,
        host_id: str,
        *,
        podman: PodmanRunner = default_podman_runner,
        session_root: Path = SESSION_DIR_ROOT,
        relay: Any = None,
        uplink: EdgeUplink | None = None,
    ) -> None:
        self._host_id = host_id
        self._podman = podman
        self._root = Path(session_root)
        #: ``umrs.hosts.agent.relay.RelayToken``; None = no host token is
        #: given to a sidecar (its worker's lease is then refused).
        self._relay = relay
        #: The edge a sidecar forwards to; None = the addresses the server
        #: sent, which only a host on the front's own network reaches.
        self._uplink = uplink

    def _runtime(
        self, broker: _HandedLease, spec: WorkerSpec, podman: PodmanRunner
    ) -> InlineHostRuntime:
        return InlineHostRuntime(
            broker,
            lambda _cfg: spec,
            podman=podman,
            session_root=self._root,
            host_token=self._relay.write if self._relay is not None else None,
            uplink=self._uplink,
        )

    def start(self, offer: Offer) -> Started:
        """Provision ``offer`` with the inline launch code."""
        labels = {
            LABEL_HOST: self._host_id,
            LABEL_ASSIGNMENT: offer.assignment_id,
            LABEL_SESSION: offer.session_id,
        }
        podman = _labelled(self._podman, f"worker-{offer.session_id}", labels)
        runtime = self._runtime(
            _HandedLease(offer.lease_id, offer.token), offer.spec, podman
        )
        try:
            # What an earlier start of this session, cut short, left behind.
            runtime.teardown(offer.session_id)
            result = runtime.provision(offer.cfg)
        except TeardownError as exc:
            logger.warning("sandbox %s: %s", offer.session_id, exc)
            return Started(False, "teardown", clean=False)
        except RelayRefused:
            logger.warning(
                "sandbox %s: no host token for its sidecar", offer.session_id
            )
            return Started(False, "host_token", clean=False)
        except _PODMAN_FAILURES as exc:
            # The class only: an error text may quote what it was given.
            logger.warning(
                "sandbox %s: podman %s", offer.session_id, type(exc).__name__
            )
            return Started(False, "podman", clean=False)
        if result.state == "running":
            return Started(True)
        step, _, detail = result.reason.partition(": ")
        # The secret step was given the token on stdin: podman's words about
        # it are cut to a length by the runtime and may hold a part of it.
        shown = "" if step == "secret" else detail.replace(offer.token, "[lease token]")
        logger.warning(
            "sandbox %s not started, step %s: %s", offer.session_id, step, shown
        )
        return Started(False, step or "provision")

    def stop(self, session_id: str) -> bool:
        """Tear the sandbox down; False when something is left (try again)."""
        runtime = self._runtime(_HandedLease(), WorkerSpec(image=""), self._podman)
        try:
            runtime.teardown(session_id)
        except TeardownError as exc:
            logger.warning("sandbox %s: %s", session_id, exc)
            return False
        except _PODMAN_FAILURES as exc:
            logger.warning("sandbox %s: podman %s", session_id, type(exc).__name__)
            return False
        return True

    def refresh(self, session_id: str) -> bool:
        """A fresh host token for the sandbox's sidecar, which is then told
        to read it. False when it could not be done (try again soon); True
        also when this host gives its sidecars no token."""
        if self._relay is None:
            return True
        try:
            if not (self._root / session_id).is_dir():
                return False
            self._relay.write(self._root / session_id / HOST_TOKEN_DIR)
            proc = self._podman("kill", "--signal", "HUP", sidecar_name(session_id))
        except (*_PODMAN_FAILURES, ValueError) as exc:
            logger.warning(
                "sandbox %s: host token not renewed (%s)",
                session_id,
                type(exc).__name__,
            )
            return False
        if proc.returncode != 0:
            # No podman text: only that it failed.
            logger.warning(
                "sandbox %s: the sidecar did not take the signal", session_id
            )
        return proc.returncode == 0

    def found(self) -> list[Found] | None:
        """The worker containers that carry this host's label, running or
        not; None when podman could not be asked."""
        try:
            proc = self._podman(
                "ps",
                "-a",
                "--filter",
                f"label={LABEL_HOST}={self._host_id}",
                "--format",
                "json",
            )
            rows = json.loads(proc.stdout or "[]") if proc.returncode == 0 else None
        except (*_PODMAN_FAILURES, ValueError):
            rows = None
        if not isinstance(rows, list):
            return None
        return [item for item in map(_found, rows) if item is not None]


__all__ = [
    "LABEL_ASSIGNMENT",
    "LABEL_HOST",
    "LABEL_SESSION",
    "Found",
    "Sandboxes",
    "Started",
]
