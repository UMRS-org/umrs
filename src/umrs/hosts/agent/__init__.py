"""``umrs-hostd``: the agent process of an agent host (ADR-098 D-3, SH-H3c).

An outbound-only client of ``/umrs/hosts``. It enrolls once, heartbeats,
pulls work (``claim``), starts each sandbox with the inline runtime's own
launch code, reports on it and confirms stop orders. The server never opens
a connection to the host.

    config   the identity file, the key file rule, the server URL rule
    client   one signed call per token over a strict HTTP client
    guard    what a claim answer may ask this host to run
    sandbox  ``InlineHostRuntime`` driven with the lease the server handed out
    loop     the state machine: heartbeat, claim, report, stop, back off
    cli      ``python -m umrs.hosts.agent enroll|run``

The host defends itself: an assignment is checked field by field before any
podman call, and no key, host token, enrollment token or lease token is
logged, printed, put in an argument list or written to a file. The lease
token reaches the sandbox as a podman secret, written through stdin.

Core: nothing here imports an extension (ADR-117 D-3).
"""

from umrs.hosts.agent.config import AgentConfig, ConfigError, load_config

__all__ = ["AgentConfig", "ConfigError", "load_config"]
