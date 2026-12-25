# The host agent `umrs-hostd`

An *agent host* is a machine other than the UMRS front that runs session
sandboxes. `umrs-hostd` is the process on it. It only connects out, to the
UMRS HTTPS edge: it enrolls once, heartbeats, asks for work, starts each
sandbox with rootless podman and reports on it. The server never connects to
the host. Design: ADR-098 (D-3 to D-6).

The server side is off by default (`UMRS_HOST_AGENT_API_ENABLED`).

## What the host needs

- Python with `umrs`, `umrs-protocol` and `cryptography` installed (no extra of
  `umrs`: the agent imports nothing of the server), as the user that
  owns the sandboxes (not root).
- Rootless podman for that user, a podman network named `egress-net`, and the
  images listed below already pulled or pullable.
- A directory that user owns for the sidecar configuration of each sandbox
  (`session_dir`).

## Configuration

One YAML file. It holds no secret.

```yaml
server_url: https://umrs.example.org     # the edge; with a path when the site has one: https://umrs.example.org/site-a
api_prefix: /gw                          # default. /umrs: server_url is the UMRS server on this machine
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

## What the edge serves

The host makes three kinds of calls, all to `server_url`. The reverse proxy in
front of UMRS has to map them:

| Path at the edge | Goes to |
|---|---|
| `/gw/hosts/<call>` (`enroll`, `heartbeat`, `claim`, `report`, `ack-stop`) | UMRS server, `/umrs/hosts/<call>` |
| `/gw/hosts/rail/<session>/…` | UMRS server, `/umrs/companion/sessions/<session>/rail/…` |
| `/gw/hosts/infer/<session>/…` | the inference relay, `/s/<session>/…` |

None of them carries a user login: UMRS checks the host token, and for the
last two the worker's lease as well. The edge must refuse the last two when
`x-umrs-host-token` is missing, so that the lease of a sandbox on the front
cannot be used from outside, and must drop identity headers a caller sends.

The last two are sent by the sidecar of each sandbox, over TLS with the
certificate checked against `ca_file` (or the system's CA bundle, copied to
`<session_dir>/<session>/host/ca.pem`). The addresses the server names in an
assignment (`infer_host`, `rail_upstream`) are those of the front's own
network and are not used. With `api_prefix: /umrs`, allowed only for a
loopback `server_url`, they are used as sent.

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
| A claim answer did not arrive | claims again and is handed the same assignment, with a new lease token (the one in the lost answer is dead) |
| A first report is still owed (`started`, or `ended` for a refused assignment) | does not claim until the server has it: a claim would hand that assignment out again and replace the token of its sandbox |
| A sandbox runs | writes a fresh host token for its sidecar every 100 s and signals the sidecar (`podman kill --signal HUP egress-nginx-<session>`); the worker is not restarted. Also while the server is away |
| A claim answer's `live` does not list a sandbox | tears it down: the server no longer holds it |
| A claim answer's `live` lists an assignment with no sandbox here | reports it `ended` (`sandbox_missing`) |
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

A running assignment the host sends no report on, while the host itself still
heartbeats, ends `report_timeout` after six heartbeat periods (180 s by
default; never less than twice `down_after_seconds`). Its lease is revoked,
the session reads `host_lost`, and the host is told to tear the sandbox down
by its next report or claim.

A heartbeat is taken only when its token is newer, by its second, than the
last one. An agent started again within the second of its last heartbeat is
therefore refused once (`host_token_replayed` in the log); it tries again
after a second.

## Secrets

The agent holds one secret of its own, the private key, and passes one on,
the worker's lease token from the claim answer. The lease token goes into a
podman secret through standard input and is mounted into the worker
container; it is not put in an argument list, an environment variable, a log
line or a file. Host tokens, the enrollment token and the key are never
logged, also at `DEBUG`.

### The host token beside the lease

A lease issued to an agent host is bound to that host. The server takes it on
the worker rail and the inference relay only together with a token of the
same host (`x-umrs-host-token`); with none it answers `host_token_required`,
with another host's `rail.host_mismatch` (403). The worker never holds that
token. The sidecar (nginx in the sandbox's egress pod) adds it to every call
it forwards, and replaces whatever the worker sent under that name.

- The token is in one file, `<session_dir>/<session>/host/token.conf` (mode
  0600, directory 0700), a single `proxy_set_header` line. The directory is
  mounted read-only into the nginx container only, and `nginx.conf` includes
  the file in its two proxied locations. The worker container has no mount of
  it.
- It is not in an argument list, not in a container's environment (so not in
  `podman inspect`), not in `nginx.conf` and not in a log.
- A host token lives 300 s. The agent replaces the file (by a rename) every
  100 s and sends nginx `SIGHUP`, which re-reads the configuration without
  dropping requests in flight. Two renewals in a row may fail before a token
  expires; a failed one is tried again at the next poll.
- While the agent is not running nothing renews the token: after 300 s the
  worker's calls are refused (`host_token_expired`) until the agent is back,
  which renews at once.
- The file is removed with the sandbox.

The same launch code in inline mode (the UMRS front's own sandboxes) is given
no token: its sidecar configuration and podman arguments are unchanged.

## Limits of this version

- One thread: while a sandbox is being started or torn down, nothing else is
  sent. Podman steps time out after 30 s each.
- A host starts one sandbox at a time: it is handed a second assignment only
  after it reported the first `started` (or `ended`).
- The sidecar looks the edge's name up when it reads its configuration, so a
  changed address is used after the next token renewal (100 s).
