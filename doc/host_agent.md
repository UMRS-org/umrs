# The host agent `umrs-hostd`

An *agent host* is a machine other than the UMRS front that runs session
sandboxes. `umrs-hostd` is the process on it. It only connects out, to the
UMRS HTTPS edge: it enrolls once, heartbeats, asks for work, starts each
sandbox with rootless podman and reports on it. The server never connects to
the host. Design: ADR-098 (D-3 to D-6).

The server side is off by default (`UMRS_HOST_AGENT_API_ENABLED`).

## What the host needs

- Python with `umrs[server]` and `cryptography` installed, as the user that
  owns the sandboxes (not root).
- Rootless podman for that user, a podman network named `egress-net`, and the
  images listed below already pulled or pullable.
- A directory that user owns for the sidecar configuration of each sandbox
  (`session_dir`).

## Configuration

One YAML file. It holds no secret.

```yaml
server_url: https://umrs.example.org     # https; http only for a loopback address
site: site-a                             # the site that enrolled the host
host_id: hostd-1                         # the id the admin enrolled
key_file: /home/umrs/.config/umrs-hostd/host.key
ca_file: ""                              # optional CA bundle for the server certificate
session_dir: /home/umrs/.local/state/umrs-hostd/sessions
stop_sandboxes_on_exit: false
allowed_images:                          # the only images this host starts
  - registry.example.org/worker@sha256:<digest>
  - registry.example.org/nginx@sha256:<digest>
  - registry.example.org/squid@sha256:<digest>
labels: {zone: a}
capacity: {cpus: 16, memory_gb: 64, max_sessions: 4}
isolation: {runtime: crun, egress: squid-only}
```

An unknown setting is refused by name. There is no setting that switches
certificate checks off, and redirects are never followed.

`allowed_images` names the worker image and the two sidecar images exactly as
the site's server sends them. An assignment that names any other image is
refused on the host.

## Enroll once

An admin issues a one-time token on the server:

```
umrs-server admin host enroll hostd-1
```

Put the token in a file only the agent's user can read, or pipe it. It is
never given on the command line.

```
umrs-hostd enroll --config hostd.yaml --token-file /path/to/token
# or
umrs-hostd enroll --config hostd.yaml --token-file - < /path/to/token
```

`enroll` creates the key file (mode 0600) when there is none, and sends the
public key with the token. Delete the token file afterwards: the token is
used up. A token issued for another host id or site is refused
(`enrolled_as_another_host`); ask for a new one.

## Run

```
umrs-hostd run --config hostd.yaml
```

`python -m umrs.hosts.agent run --config hostd.yaml` is the same. The agent
refuses to start, naming the reason, unless the key file is mode 0600 and
owned by the user running it (`key_file_mode`, `key_file_owner`,
`key_file_missing`, `key_file_invalid`).

A user systemd unit, as an example:

```ini
[Service]
ExecStart=%h/.venv/bin/umrs-hostd run --config %h/.config/umrs-hostd/hostd.yaml
Restart=on-failure
RestartPreventExitStatus=2 3
TimeoutStopSec=120
```

Exit codes: `0` ended as told; `1` enroll could not reach the server;
`2` refused (configuration, key file, enrollment); `3` the server does not
know the host any more.

## What it does, and when it stops things

| Event | The agent |
|---|---|
| Work is offered | checks the assignment, starts the sandbox, reports `started`, then `heartbeat` twice per heartbeat period |
| The assignment asks for something outside the launch code (a flag, a mount, an image not on the list, a malformed value) | starts nothing, logs `refused by this host: <rule>`, reports `ended` with that reason |
| A stop order (in a claim answer or a report answer) | tears the sandbox down, then confirms (`ack-stop`); retries the teardown until nothing is left |
| The worker container exits or is gone | tears the rest down, reports `ended` (`exited(code=N)`, `sandbox_missing`) |
| The server cannot be reached | leaves running sandboxes alone; tries again after 1, 2, 4 … 60 s (with jitter); sends what it owes when the server is back |
| The server refuses its tokens as expired or invalid | logs the difference between the two clocks when known; tries again every 60 s. Check the host's clock first |
| The host is drained (`host_draining`) | claims nothing new; running sandboxes go on; claims again when a heartbeat says the drain is over |
| The server does not know the host (`not_registered`, `host_unenrolled`) | stops all its sandboxes, exits `3` |
| `SIGTERM` or `SIGINT` | claims nothing more, sends one report per sandbox, exits `0`. Sandboxes are stopped only with `stop_sandboxes_on_exit: true` |
| The agent starts again | finds its worker containers by the label `io.umrs.hostd.host=<host id>` and goes on reporting; a sandbox the server no longer knows is torn down |

A host whose agent is silent for the server's `down_after_seconds` (90 s by
default) is marked down, and the server ends its assignments (`host_lost`).
So sandboxes left running over a restart survive only a short one.

## Secrets

The agent holds one secret of its own, the private key, and passes one on,
the worker's lease token from the claim answer. The lease token goes into a
podman secret through standard input and is mounted into the worker
container; it is not put in an argument list, an environment variable, a log
line or a file. Host tokens, the enrollment token and the key are never
logged, also at `DEBUG`.

## Limits of this version

- One thread: while a sandbox is being started or torn down, nothing else is
  sent. Podman steps time out after 30 s each.
- A claim answer that is lost on the way cannot be asked for again. The
  server ends that assignment (`start_timeout`) and the user starts the
  session again.
- The sidecar does not yet present a host token on the worker rail and the
  inference relay, which the server requires for a lease bound to an agent
  host. Until that is added to the launch code, a sandbox starts and is
  reported, but its worker's calls are refused (`host_token_required`).
