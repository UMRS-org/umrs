# UMRS ZeroMQ API Contract

This document defines the ZeroMQ control and data planes between client(s) and server.

## Channels
- Control channel: `DEALER` (client) ↔ `ROUTER` (server) on `tcp://<server-host>:5555`.
- Data channel: Per-client `PUSH` (client) → `PULL` (server) on dynamically assigned ports `> 5555`.

DEALER/ROUTER framing: The client sends single-frame messages; the server receives `[sender_id, message]` and replies with `[sender_id, reply]`. On the client side, `recv_multipart()` returns either 1 or 2 frames (empty delimiter + payload); the client always takes the last frame.

## Environment
- `UMRS_SERVER_HOST`: When set on the server process, it is used to advertise the routable host in data channel endpoints returned to clients (e.g., container name `umrs-server`).
- `UMRS_CONTROL_PORT`: Server control port (default `5555`).
- `UMRS_TUNNEL_MODE`: When `true`, server binds to `127.0.0.1` instead of `*`.

## Control Commands
1) HAND_CHECK (Handshake)
- Request: `HAND_CHECK`
- Response: `READY!`
- Purpose: Liveness/handshake. Client retries once with `READY?` on timeout; server responds `READY!` to both.

2) CREATE_DATA_QUEUE
- Request: `CREATE_DATA_QUEUE:<username>`
- Response: `tcp://<server-host>:<port>`
- Behavior: Server allocates or reuses a dedicated PULL socket bound on `<port>` and maps it to `<username>`; returns a connectable endpoint.

3) OBJECT
- Request: `OBJECT:<username>:<count>`
- Response: `ACKNOWLEDGE` | `NO_DATA_QUEUE`
- Behavior: Server reads `<count>` text messages from the per-client data socket (each is `s3://<bucket>/<key>`), then acknowledges. On missing data queue, responds `NO_DATA_QUEUE`.

4) FILE
- Request: `FILE:<username>:<count>`
- Response: `ACKNOWLEDGE` | `NO_DATA_QUEUE`
- Behavior: Server receives `<count>` files over the per-client data socket using chunked transfer terminated by `__END_OF_FILE__`, writes them under `./tmp`, then acknowledges.

## Data Channel Payloads
- S3 event notification: `notify_s3(s3_object)` sends a single frame string like `s3://<bucket>/<key>`.
- File transfer: `send_file(path)` sends binary chunks followed by `__END_OF_FILE__` sentinel.

## Timeouts and Reliability
- Client REQ socket uses send/recv timeouts and retries once for `READY?`.
- Server REP/ PULL sockets use blocking receive on control, and configured timeouts on data sockets.
- HWM: Client `PUSH` uses `SNDHWM`, server `PULL` uses `RCVHWM`, default `10240` messages.

## Error Handling
- `NO_DATA_QUEUE`: Server couldn’t find an existing data queue mapping for the username.
- Unexpected replies raise runtime errors on the client.
- File not found or wrong modality errors are surfaced at the client CLI and do not send notifications.

## Versioning
- Base port: `5555`.
- Protocol strings are stable: `READY?`, `READY!`, `CREATE_DATA_QUEUE`, `OBJECT`, `FILE`, `ACKNOWLEDGE`, `NO_DATA_QUEUE`, `EXPORT_EMBEDDINGS`.

## Additional Control Commands

5) STATUS
- Request: `STATUS:<username>:<key>`
- Response: JSON payload with task summaries
- Behavior: Server returns status overview for the given user/key. Synchronous request/response on the control channel.

6) RECOMPUTE / UPDATE / CHECK / RELOAD
- Request: `<CMD>:<username>:0`
- Response: `ACKNOWLEDGE`
- Behavior: Server schedules the maintenance command and acknowledges immediately. The operation runs in a background thread. RECOMPUTE and UPDATE end in `Error` when an object was not indexed: their STATUS entry then has an `error` text with the buckets concerned, and each bucket in `data` has `status` `Done` or `Error`. The other objects and buckets are indexed.

7) WAIT_OUTPUT
- Request: `WAIT_OUTPUT:<username>:<bucket_name>;<timeout>`
- Response: Status message (blocking until done or timeout)
- Behavior: Server waits for DB table modifications on the bucket's table and replies when new data is detected.

8) EXPORT_EMBEDDINGS
- Request: `EXPORT_EMBEDDINGS:<username>:<path_to_bucket>;<format>`
- Response: JSON payload `{"status": "ok", "database": "...", "table": "...", "columns": [...], "rows": [[...], ...], "rows_exported": N, "format": "csv|jsonl"}`
- Behavior: Server queries the pgvector database for all embeddings in the table associated with the given bucket path. Results are serialised as JSON and returned inline on the control channel. The client writes the data to a local file. **The client never connects directly to the database** — the server mediates all DB access (Client → Server → Database).
- Error: `{"status": "error", "message": "..."}`
