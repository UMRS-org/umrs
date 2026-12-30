# UMRS User Guide

Getting started with UMRS as an end-user: install the client, upload data,
compute embeddings, and use vision models.

## 1. Install the Client

The UMRS client is a Python package that provides the `umrs` CLI.

```bash
# Clone the repository (or get a copy of src/)
cd umrs/src

# Install with pip (in a virtual environment)
python3 -m venv ~/.venv/umrs
source ~/.venv/umrs/bin/activate   # or: . ~/.venv/umrs/bin/activate
pip install '.[client-full]'       # direct ZMQ, data transfer, and S3 operations

# Or with uv
uv pip install '.[client-full]'

# Gateway-only installations can instead use '.[client]'.
# The native umrs-mcp server uses HTTP and needs no R4 installation.
```

Verify:
```bash
umrs --help
```

## 2. Get Your Configuration

Your admin provides two files:

1. **User config** (`conf_umrs.json`) — defines your username, experiments,
   modalities, and bucket aliases.
2. **S3 credentials** (`.s3cfg`) — access key for the object store.

Place them where your config references them (typically `~/.config/umrs/s3cfg_<username>`).

Example user config:
```json
{
  "username": "alice",
  "fullname": "Alice Researcher",
  "s3_configuration_file": "~/.config/umrs/s3cfg_alice",
  "experiences": [
    {
      "xp_name": "TextAnalysis",
      "sql_username": "alice",
      "modalities": [
        {
          "modality_name": "text",
          "s3": { "bucket_alias": "alice-text" },
          "model": {
            "model_name": "intfloat/e5-base-v2",
            "vector_size": "768"
          },
          "sql": {
            "store_embeddings": "yes",
            "table_name": "text"
          }
        }
      ]
    }
  ]
}
```

## 3. Connect to the Server

```bash
# Check if the UMRS server is reachable
umrs -c conf_umrs.json --server-ip <SERVER_IP> ping
```

Expected output:
```json
{"status": "ok", "server_ready": true}
```

If your server is on a remote machine, use SSH port forwarding:
```bash
ssh -L 5555:localhost:5555 login-node
```

## 4. List Your Buckets

```bash
umrs -c conf_umrs.json list_buckets
```

This shows the bucket aliases defined in your config, mapped to S3 paths.

## 5. Upload Data

### Text Files

```bash
# Upload a single text file
umrs -c conf_umrs.json upload_file myfile.txt alice-text

# Upload all files in a directory
umrs -c conf_umrs.json upload_dir ./texts/ alice-text
```

### Images

For image modalities (segmentation, tomography):
```bash
umrs -c conf_umrs.json upload_file photo.jpg alice-images
umrs -c conf_umrs.json upload_dir ./images/ alice-images
```

Upload automatically triggers embedding computation on the server.

### When the server offers no direct storage access

`upload_file`, `upload_dir`, `download_results` (also as `umrs data ...`) and
`knn` talk to the object store themselves. They need its address: from
`UMRS_S3_URL`, from `services.s3_url` in the connection profile, or from the
s3cfg file of your user configuration. The client does not guess one. Only for
a server on this machine (`localhost` or a loopback address, no tunnel) it uses
port 9000 there.

Without an address these commands end with an error and send nothing. Use the
server instead:

- `r4 files upload <file> --bucket <bucket>`, with `--recursive` for a folder;
- `r4 files download <key> --bucket <bucket>`;
- from Python, `umrs.client.connect().upload(bucket, path)`.

After an upload through the server, start indexing with
`POST /umrs/buckets/<bucket>/ready` (section 6). `knn` has no such form yet.

If your site publishes a storage address, `umrs login` through the gateway
writes it to the profile. Where login could not get it, set `UMRS_S3_URL` or
`services.s3_url` in the profile to the published address.

A profile written by an earlier `umrs login` or `umrs profile init` may still
hold a guessed `minio_url`. First set the published address, if there is one;
then log in again or remove that line.

A file whose bytes and metadata already match the stored object is not sent
again (`UMRS_S3_UPLOAD_SKIP_UNCHANGED=0` turns this off). botocore retries
transient errors of each S3 request (upload, part, HEAD, ...) up to
`UMRS_S3_MAX_ATTEMPTS` times in total (default 5, 1..10; an invalid value
keeps 5 with a warning), with its standard backoff. One error is handled
apart: an upload the store answers with `IncompleteBody` (short request body,
which botocore does not retry) is sent again, up to 3 times in total.
When an upload ends, the client keeps flushing queued object notices to the
server for up to `UMRS_DATA_LINGER_MS` milliseconds (default 30000, 0..600000).

### Subdirectories

Use `/` in the bucket alias to organise data:
```bash
umrs -c conf_umrs.json upload_dir ./batch1/ alice-text/experiment-a
```

## 6. Check Processing Status

```bash
# All summaries
umrs -c conf_umrs.json status all

# Specific target
umrs -c conf_umrs.json status process_objects

# Human-readable output
umrs -c conf_umrs.json --output text status all
```

Wait until all tasks show `"Done"` before exporting results.

The status of one bucket is also available over HTTPS:
`GET /umrs/buckets/<bucket>/status` (`GET /gw/buckets/<bucket>/status` through
the platform gateway). `status` is `Idle`, `Queued`, `Pending`, `Running`,
`Done` or `Error`. `objects_indexed` counts the objects in the bucket's table;
`submitted`, `already_indexed` and `waiting` count the objects of unfinished
work. `failed` is always `null`: the server keeps no such count.
`pipeline_configured: false` means the pipeline does not index the bucket.
`settings_source`, `modality` and `model` say how it does.
`Error` means that the last work failed for at least one object: the server log
names it, and the other objects of the bucket are indexed when they could be.

Indexing can be started over HTTPS too, for objects that are already stored:
`POST /umrs/buckets/<bucket>/ready` (`POST /gw/buckets/<bucket>/ready`) with

```json
{"objects": [{"key": "images/1.png", "size": 52311}, {"key": "images/2.png"}]}
```

It does what `PROCESS_OBJECTS` does over ZeroMQ. The answer is 202 with a
`task_id`, before the work runs; the bucket status shows the progress. One
request takes up to 1000 objects. The server looks up each of them in the store
and compares the `size` when it is given: one missing object or wrong size
refuses the whole request. A project with its own object store cannot use this
route: the pipeline does not read that store. `sha256` is accepted, but the server neither checks nor stores it.
Sending the same list twice starts two tasks; objects that are already indexed
are skipped in plain embedding buckets only.

### A bucket without a configuration file

A bucket made over HTTPS needs no entry in your user configuration file. Give
the data type (`modality`) when you create it:
`POST /umrs/buckets` (`POST /gw/buckets`) with

```json
{"project": "proj", "alias": "photos", "modality": "image"}
```

For a bucket you already have, use `PUT /umrs/buckets/<bucket>/pipeline`
(`PUT /gw/buckets/<bucket>/pipeline`) with `modality`, and `model` if you do not
want the first one of this list:

| `modality` | `model` |
|---|---|
| `text`, `text_file` | `e5-base-v2`, `all-mpnet-base-v2` |
| `image` | `clip-vit-b-32` |

Then upload, and start indexing with `POST .../ready` as above. Good to know:

- Only the owner can set this. Any other value is refused with 400 and the
  allowed names. A model of your own still needs a configuration file.
- The settings survive a reload and a restart of the server. Another server on
  the same database sees a change after its own reload.
- When the settings are saved but could not be loaded at a start (the model hub
  was down, for example), `status` and `ready` answer 503. The server tries
  again at a later request, at most once a minute.
- An entry for the same bucket in a configuration file wins, also when the
  server could not set it up. `PUT` then answers 409 and changes nothing;
  `settings_source` is `config_file`.
- You can change the settings later. The new index starts empty: the answer
  gives in `objects_set_aside` how many objects you have to index again, and in
  `objects_unfinished` how many are still being indexed with the old settings.
  Send those again too. The old rows are kept, and used again if you go back to
  the old settings.
- Purging the bucket (`umrs bucket purge`) also removes its settings.
- When the bucket was created but its settings were not set, the error says so.
  Send only the `PUT` then.
- A project with its own object store cannot use this: the pipeline does not
  read that store.

## 7. Export Embeddings

Once processing is complete, export computed embeddings:

```bash
# CSV format
umrs -c conf_umrs.json export_embeddings alice-text ./embeddings.csv

# JSONL format
umrs -c conf_umrs.json export_embeddings alice-text ./embeddings.jsonl --format jsonl
```

Database connection defaults to environment variables (`DB_HOST`, `DB_PORT`,
`POSTGRES_USER`, `POSTGRES_PASSWORD`) or can be overridden:
```bash
umrs -c conf_umrs.json export_embeddings alice-text ./out.csv \
    --db-host localhost --db-port 15432 --db-user umrs --db-password umrs_dev
```

To find the `n` most similar indexed images to a local one (cosine, server-side;
`alias/subdir` searches only under `subdir/`). The query is uploaded to a fresh
key under `[subdir/].umrs-knn/`, so it never replaces an object of the bucket,
and deleted after the reply:
```bash
umrs -c conf_umrs.json knn 5 ./query.png alice-images/pets
```

## 8. Download Results

If your modality produces output files (e.g., segmentation masks):

```bash
umrs -c conf_umrs.json download_results alice-images ./results/ \
    --force-overwrite
```

This polls the server and downloads results as they become available.

## 9. Using Vision Models

Vision models (SAM3 segmentation, HMAE feature extraction) run inside
Mini-Rivault for security isolation. Your admin configures the vision profile;
from the user side the workflow is the same as any modality.

### SAM3 Image Segmentation

1. Your config includes an image modality with `model_type: "bentoml://..."`:
   ```json
   {
     "modality_name": "image",
     "s3": { "bucket_alias": "alice-images" },
     "model": {
       "model_name": "facebook/sam3",
       "vector_size": "256",
       "model_type": "bentoml://http://localhost:{LOCAL_PORT}/vision/submit"
     }
   }
   ```

2. Upload images — the server routes them through a Mini-Rivault instance with
   the `vision-bentoml` profile:
   ```bash
   umrs -c conf_umrs.json upload_dir ./images/ alice-images
   ```

3. Check status and download results as usual.

### HMAE Feature Extraction

Same workflow — your config specifies the HMAE model:
```json
{
  "modality_name": "tomography",
  "model": {
    "model_name": "HMAE ViT-B",
    "vector_size": "768",
    "model_type": "bentoml://http://localhost:{LOCAL_PORT}/vision/submit"
  }
}
```

## 10. Server Maintenance Commands

These tell the server to reprocess data (useful after model updates):

```bash
# Recompute all embeddings from scratch
umrs -c conf_umrs.json recompute

# Update only missing/changed embeddings
umrs -c conf_umrs.json update

# Check S3 ↔ database consistency
umrs -c conf_umrs.json check

# Reload server config (e.g., after admin adds new users)
umrs -c conf_umrs.json reload
```

### Site check-up

A site check-up measures what the cluster behind this server has: the
scheduler and its version, the partitions with their node groups (CPUs,
memory, GPUs, features), the module names, the compilers, MPI launchers and
container runtimes on the login node, and the size of the step work
directory's filesystem. The server runs one fixed, read-only survey on the
login node through the step lane's helper; it collects names and versions
only.

| Route | Who | What |
|---|---|---|
| `GET /umrs/sites/me/capabilities` | any verified caller | the execution flags, the stored record and its status: `never`, `measured` or `stale` |
| `POST /umrs/sites/me/checkup` | an admin, in person | runs the survey, stores the record in place of the earlier one and starts the compute-node round |
| `GET /umrs/sites/me/capabilities/drift` | an admin, in person | the drift report: the site's declared profile beside the stored record, as typed values; each kind per declared partition is a finding, agreed or not compared with its reason. Read only: nothing is stored and a measured value is never the allowed limit |

A check-up is refused when the request comes from an assistant or from
inside a work level: an admin starts it. A survey that cannot read the
partitions is refused and the earlier record is kept. A record older than
`UMRS_SITE_CHECKUP_MAX_AGE_DAYS` is served with status `stale` (unset or 0:
never stale).

The flags say what the step lane runs at this site today (one node, several
nodes, MPI, arrays and so on). They come from the site's configuration and
the server's code, not from the survey: a measured fact never grants
anything. The check-up needs the remote step lane and the database
(migrations `0186_site_capabilities.sql` and `0187_site_checkup_round.sql`).

#### The compute part

The login node says what the scheduler lists. The compute part says what a
node of each partition has when a job runs on it. After the login survey the
server submits one short job to each partition the operator declared for the
step lane (`step_executor.partition`), under the site's service account, with
the GPU request the step lane itself would make there. The job runs one
fixed, read-only collector: CPU model, sockets, cores, threads and
instruction sets; memory; GPU models, their memory and driver version;
interconnect kind, driver and rate; the size and type of `/tmp`. It reports
names, versions and sizes only: no host name, path, address or serial.
From collector `slurm-node/2` on it also tries, with bubblewrap and with
`unshare`, to make a new user and mount namespace in which the account's home
directory is covered, and reports under `isolation` one yes or no per tool
(`bwrap`, `unshare`); facts without `isolation` say nothing either way, and a
yes grants nothing by itself.

The request does not wait for the jobs. It answers at once with the record,
whose `compute` part holds one entry per partition; read
`GET /umrs/sites/me/capabilities` again to see the entries fill in.

| `state` | Meaning |
|---|---|
| `pending` | the job of this check-up has not ended yet; facts of an earlier check-up stay visible with their own date |
| `measured` | `facts` holds what the node reported, `measured_at` says when |
| `not_measured` | nothing is known; `reason` says why |

An entry describes one node of the partition: the node the scheduler gave
the job. A partition with several node groups (`node_groups` counts them) can
hold nodes that differ from the measured one.

| Reason | Meaning | Earlier facts |
|---|---|---|
| `queue` | the job was still waiting after 15 minutes and was cancelled | kept |
| `timeout` | the scheduler ended the job at its 2-minute limit, or the job ran past that limit plus a grace of 5 minutes and was cancelled | kept |
| `unreachable` | the server could not reach the cluster or read the job's state for 10 minutes | kept |
| `interrupted` | the server stopped or the round ended before the job did | kept |
| `unavailable` | the login survey does not list the partition, or lists it as not available | kept |
| `refused` | the cluster refused the job script or the submission | cleared |
| `failed` | the job ended without an answer; this includes a compute node that cannot write the shared work directory | cleared |
| `unreadable` | the answer did not pass the server's checks | cleared |
| `no_python` | the node has no Python 3.6 or later | cleared |
| `identity` | the site does not allow service-account runs, or does not declare the step lane; nothing was submitted | cleared |

When a reason keeps the earlier facts, the entry stays `measured` with its
earlier date and `last_attempt` names the reason and the time of the attempt
that did not succeed. When there are no earlier facts, or the reason clears
them, the entry reads `not_measured`.

Limits: one round at a time, and a new check-up is refused for 10 minutes
after one started (`workflows.conflict`); at most 16 partitions per round;
each job asks for 2 minutes. A round left running by a server
restart is picked up at the next start: its jobs are followed to their end,
none is submitted again, and a round older than 40 minutes is closed as
`interrupted`. When the step lane cannot be built at that start, the round is
closed at once: its waiting entries read `unreachable` and a new check-up can
be run once the lane works again.

Like the login part, the compute part never grants anything: the flags and
the step lane do not read it.

## 11. Adding a Custom Processing Pipeline

To add a new model or modality:

1. **Pre-stage model weights** on the shared filesystem (or use an existing
   model already deployed by admin)
2. **Add a modality entry** in your user config JSON
3. **Set `model_type`** to an appropriate scheme (`openai://`, `bentoml://`,
   or `user_script://` for custom pipelines)
4. **Reload** the server: `umrs -c conf_umrs.json reload`

### Custom Embedding Pipelines (`user_script://`)

You can run your own embedding/processing code without modifying UMRS:

1. Write a `Step` subclass (see §8 below)
2. Create a `workflow.json` pointing to your scripts
3. Set `model_type` to `user_script:///path/to/workflow.json` in your config

No admin changes required. See [Demo 01](../demos/01_text_embedding/README.md)
for a custom text embedding example, or [Demo 07](../demos/07_user_model/README.md)
for the full API reference.

### Custom Vision Adapters (`VisionModelAdapter`)

For GPU inference models running in the BentoML vision service:

1. Write a Python file with a `VisionModelAdapter` subclass
2. Place it (+ optional `requirements.txt`) in your adapter directory
3. Set `USER_ADAPTERS_DIR` before starting the Slurm job:
   ```bash
   export USER_ADAPTERS_DIR=/home/user/my_adapters
   ```
4. Reference your adapter's name as `vision_model_type` in the model config

The adapter is auto-registered by filename stem (e.g. `my_model.py` →
`model_type="my_model"`). Built-in adapters (SAM3, HMAE) use the same
mechanism — they ship as `.py` files in `rivault/default_adapters/`.

If your adapter needs model weights, mount them via `USER_MODEL_PATH`:
```bash
export USER_MODEL_PATH=/home/user/model_weights
```
Inside the container, they are available at `/models/user/`.

See [Demo 07](../demos/07_user_model/README.md) for a complete example
(`example_adapters/grayscale_adapter.py`).

## 12. Run Your Own Model Script

Your model can be one Python script. You register it once. Then one command
sends your files, runs the script on the server and brings the results back.
You need a token and an HTTPS address ([set-up](python_client.md#before-the-first-run)).

**1. Put the script and the model files in one folder**, here `linear-demo`.

`linear-demo/weights.json`:

```json
{"slope": 2.0, "offset": 1.0}
```

`linear-demo/run_model.py`:

```python
"""Predict y = slope * x + offset for every CSV file of a run."""

import csv
import json
import os
from pathlib import Path

model = Path(os.environ["UMRS_MODEL_DIR"])  # this folder, read-only
inputs = Path(os.environ["UMRS_INPUTS_DIR"])  # the files of this run, read-only
outputs = Path(os.environ["UMRS_OUTPUTS_DIR"])  # write your results here
params = json.loads(Path(os.environ["UMRS_PARAMS_FILE"]).read_text())

weights = json.loads((model / "weights.json").read_text())
scale = params.get("scale", 1.0)

for path in sorted(inputs.glob("*.csv")):
    with path.open(newline="") as source:
        xs = [float(row["x"]) for row in csv.DictReader(source)]
    with (outputs / f"{path.stem}_pred.csv").open("w", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["x", "y"])
        for x in xs:
            writer.writerow([x, scale * (weights["slope"] * x + weights["offset"])])
    print(f"{path.name}: {len(xs)} rows")
```

**2. Describe it** in a small file next to the folder, `entry.yaml`:

```yaml
file: run_model.py                    # the script, inside the folder
input: {prefix: "inputs/"}            # where the input files go
output: {globs: ["outputs/*_pred.csv"]}   # what the script must write
resources: {gpu_count: 0, timeout_seconds: 600}
parameters:                           # optional: what --params may hold
  type: object
  properties: {scale: {type: number}}
  additionalProperties: false
```

**3. Register it once:**

```bash
umrs model register linear-demo --type science --script-file entry.yaml --from ./linear-demo
```

**4. Run it** on a file or a folder:

```bash
umrs model run linear-demo --data ./mydata --download ./results --params '{"scale": 10}'
```

The results are in `./results/model/`. The same from Python:

```python
import umrs.client

result = umrs.client.connect().run_model(
    "linear-demo", data="./mydata", download="./results", params={"scale": 10}
)
print(result.files)
```

Good to know:

- Register sends the folder to your bucket `models`; `--bucket` names another
  one of yours. The server records the SHA-256 of each file as it receives
  it, and register sends the SHA-256 of your local files too. Register then
  records the folder. It takes the recorded SHA-256 of a file that you sent,
  or that a teammate sent before you with the same contents, and reads the
  other files, at most 64 MiB of them. If another writer of the bucket sent
  other contents under the same name first and the folder is too large to
  read, send it to a bucket that only you write to, with `--bucket`. With
  `--from` the folder must hold exactly your local files, with their
  contents: a file that your local copy has not, lacks or has with other
  contents (another writer of the bucket can have changed it after your
  upload) stops the registration, which names the file. Register again, or
  use a bucket that only you write to. A registration that names a bucket
  folder without `--from` takes the files that are there, and reads every
  file that you did not send yourself. A run uses exactly these
  files, wherever your site runs it: if a file of the
  folder is changed, added or removed later, the run is refused and asks you
  to register the model again. If you share the bucket, the people you share
  it with can read the model and change its files; a changed file runs only
  after you register again.
- Hidden files (such as `.env` or `.git`), `__pycache__` and `.pyc` files are
  not sent, and the command lists them. The server refuses a model folder with
  compiled Python. A file that looks like a key or a token stops the command.
  So does a link that leads out of the folder or to a hidden file. Hidden
  files in a `--data` folder are left out too. To send one, name the file
  itself.
- After a change, run `umrs model delete linear-demo` and register it again.
  For a model of a project, add `--scope project`. Only its owner, or an
  administrator, can delete a model with a script.
  The changed model gets a new folder. The old files stay in the bucket.
- `--data` is needed. The input goes into your bucket `m-runs`,
  or into the one you name with `--bucket`. Each set of input files gets its
  own folder there, so a run reads only the files you give it, not those of
  an earlier or a later run.
- The script has no network and cannot install anything. The standard image
  has numpy, pandas, pillow, opencv, pyyaml and jsonschema. For other
  libraries ask your administrator for an image and name it as `image:` in
  `entry.yaml`.
- With `gpu_count: 1` or more the model runs only where it gets that many
  GPUs; elsewhere the run is refused, and nothing runs. This holds on every
  kind of site: on a cluster a partition must give `gpu_count` GPUs per job,
  under your own HPC account your account's profile must give steps GPUs, and
  on a site that runs steps on the server itself a model may ask for one GPU
  at most (its script then sees every GPU of that computer).
- Model and input together may have at most 32 GiB, and one file 8 GiB.
- A pattern in `output` that matches no file makes the run fail.
- If your site runs steps under your own HPC account, `umrs` alone cannot
  start the run yet.

## Quick Reference

| Command | Description |
|---------|-------------|
| `umrs ping` | Check server readiness |
| `umrs bucket list` | Show available bucket aliases |
| `umrs bucket status <bucket>` | Show what the pipeline did with a bucket |
| `umrs workflow list` | List the workflows you can run |
| `umrs workflow run <name> [--params <json>]` | Start a workflow |
| `umrs workflow run <name> --data <path> --download <dir>` | Send the input, run, wait and get the result files ([more](python_client.md)) |
| `umrs model run <name> --data <path> --download <dir>` | Run your registered model script ([more](#12-run-your-own-model-script)) |
| `umrs workflow executions` | List your runs, newest first |
| `umrs workflow status <execution id>` | Show one run and its steps |
| `umrs workflow results <execution id> [--download <dir>]` | Show the results of a run, optionally downloading its files |
| `umrs workflow cancel <execution id>` | Stop a run |
| `umrs job list`, `umrs job status <job id>`, `umrs job cancel <job id>` | Show or cancel your jobs |
| `umrs endpoint list`, `umrs endpoint status <job id>` | List endpoint jobs, or show one |
| `umrs data upload <file> <bucket>` | Upload single file |
| `umrs data dir-upload <dir> <bucket>` | Upload directory |
| `umrs status [target]` | Check processing status |
| `umrs data download <bucket> <path>` | Download output files |
| `umrs export_embeddings <bucket> <path>` | Export embeddings to CSV/JSONL |
| `umrs knn <n> <image> <bucket[/subdir]>` | Nearest indexed images to a local image |
| `umrs recompute` | Recompute all embeddings |
| `umrs update` | Update missing embeddings |
| `umrs check` | S3 ↔ DB consistency check |
| `umrs reload` | Reload server configuration |

All commands accept `-c <config>` (config file), `--server-ip <ip>`, `--output json|text`, and `-v` (verbose).

The `workflow` commands above, `job list`, `job status`, `job cancel`,
`endpoint list`, `endpoint status` and `bucket status` use HTTPS when the
connection profile has an `https` gateway address and you have a token
(`umrs login <token>`). They then need no ZeroMQ port. The token decides who
you are and which project you work in. A failed request is not sent again over
ZeroMQ. `bucket status` needs the gateway; the other commands use ZeroMQ when
the profile has no gateway address.

If you name a ZeroMQ server yourself, the workflow, job and endpoint commands
above with a ZeroMQ form, plus `model list`, `workflow upload` and `reload`, go
to that server and never to the gateway of the profile. You name one with
`--server-ip`, `--control-port`, `UMRS_SERVER_HOST` or `UMRS_CONTROL_PORT`.
`bucket status`, `bucket list` and `workflow export` then end with an error,
because they have no ZeroMQ form.

## See Also

- [Run a workflow from the command line or from Python](python_client.md) — over HTTPS, with one command
- [Admin Guide](admin_guide.md) — deployment and administration
- [UMRS Overview](umrs_overview.md) — architecture details
- [Demo: Text Embedding](../demos/01_text_embedding/README.md)
- [Demo: SAM3 Segmentation](../demos/02_sam3_segmentation/README.md)
- [Demo: HMAE Inference](../demos/03_hmae_inference/README.md)
- [Demo: User-Defined Workflow](../demos/07_user_model/README.md)
- [UDM Design Document](design_user_defined_models.md) — architecture of user workflows

---

## 8. User-Defined Model Workflows

Run your own models / processing pipelines without modifying UMRS code.

### 8.1 Write a Step

Create a Python file that inherits `Step`:

```python
# my_model.py
from umrs.pipeline_sdk import Step, StepContext, StepResult

class DenoiseStep(Step):
    name = "denoise"

    def setup(self, config: dict) -> None:
        self.strength = config.get("strength", 0.1)

    def run(self, ctx: StepContext) -> StepResult:
        output_keys = []
        for key in ctx.input_keys:
            data = ctx.download_bytes(key)
            processed = self._denoise(data)
            out_key = f"denoised/{key}"
            ctx.upload_bytes(out_key, processed)
            output_keys.append(out_key)
        return StepResult(output_keys=output_keys)
```

### 8.2 Write a Workflow Definition

Create `workflow.json` in your scripts directory:

```json
{
    "name": "my-denoise-pipeline",
    "version": "1.0",
    "description": "Removes noise from each input image with scikit-image; writes one denoised image per input.",
    "source": {"type": "local_path", "path": "/home/user/my_scripts/"},
    "requirements": ["scikit-image"],
    "resources": {"gpu_count": 0, "memory_limit": "4Gi", "timeout_seconds": 600},
    "steps": [
        {
            "name": "denoise",
            "entrypoint": "my_model:DenoiseStep",
            "depends_on": [],
            "config": {"strength": 0.1}
        }
    ],
    "output": {"return_type": "file"}
}
```

#### Typed resources: a step across several nodes

*(Added 2026-12-29, ADR-139 D-3. The document contract only: no step lane
runs a typed request yet, so a run or a plan of one is refused with the
step's name. It is never run on one node instead.)*

`resources` takes six typed fields, at the top level as the default of every
step and in a step's own `resources` object as that step's request:

```json
{
    "resources": {"node_count": 2, "gpus_per_node": 4, "ranks_per_node": 4},
    "steps": [
        {"name": "fit", "entrypoint": "train:Fit"},
        {
            "name": "report",
            "entrypoint": "train:Report",
            "depends_on": ["fit"],
            "resources": {"node_count": 1, "gpus_per_node": 0}
        }
    ]
}
```

| Field | Value | Default |
|---|---|---|
| `node_count` | whole number, 1 or more | required |
| `gpus_per_node` | whole number, 0 or more | required |
| `ranks_per_node` | whole number, 1 or more | 1 |
| `cpus_per_task` | whole number, 1 or more | 1 |
| `launcher` | `srun` or `mpirun` | `srun` |
| `parallelism` | `mpi` or `tasks` (`mpirun` takes `mpi` only) | `mpi` |

- One step attempt is one allocation of `node_count` nodes. UMRS calculates
  the totals (`node_count × gpus_per_node` GPUs, `node_count ×
  ranks_per_node` ranks); a document that supplies `total_gpus` or
  `world_size` is refused.
- A step's own block replaces the default whole: fields of the two levels
  are never mixed. A gate step takes no default and carries no block.
- `gpu_count` keeps its meaning for a request without typed fields. Beside
  typed fields it may only repeat `gpus_per_node` on one node; with
  `node_count` above 1 it is refused, and so is `routing_hints.gpu_count` on
  a step with typed resources.
- Other spellings of nodes or ranks (`nodes`, `num_nodes`, `ntasks`,
  `ntasks_per_node`, `ranks`) in `resources`, `resources.extra` or
  `routing_hints` are refused. The platform never read them.
- There is no field for scheduler or launcher text. A typed `resources`
  object takes no key besides the fields above (a step's block) or those and
  the untyped ones (the top level, with `extra` empty).

**Where typed resources run** *(2026-12-29)*: on the connected-HPC step lane
only. On any other lane, a platform-template step of a mixed workflow
included, the step is refused before it runs; it is never run on one node. A
run through your own gate (a signed intent) is refused too: the intent
carries no topology yet.

- A partition runs a step only as far as its site profile says
  (`partition_profiles.<name>`: `step_max_nodes`, `step_launchers`,
  `step_parallelism`, `step_rank_network`). Without these keys a partition
  gives a step one node and one rank. A request beyond the profile is refused
  by name with nothing submitted; it is never cut down.
- Of the lane's candidate partitions, only those that give the topology are
  asked. `gpus_per_node` of 2 or more needs a partition that gives that many
  GPUs to a job; a partition with a fixed GPU count per node runs only that
  count.
- A retry is a new attempt with its own job. A job of an earlier attempt is
  taken over only when it ran the same inputs and the same topology; any
  other live job of the step is cancelled first, so a step never holds two
  allocations.
- Cancelling the run cancels the one job, and with it every rank.

**In a plan** *(2026-12-29)*: the plan signs each typed step's resolved
topology (`signed.step_topology`, by step name, with the calculated totals;
`null` when no step is typed), and each step row shows it. A commit resolves
it again: any other shape, the same total GPUs on other nodes included, is
refused as stale (`workflows.plan_stale`, `step_topology changed`), and you
plan again.

**How a step of several ranks runs** *(the site's profile must offer it; see
above)*

- One attempt is one Slurm job: `--nodes`, `--ntasks-per-node`,
  `--cpus-per-task` and the GPUs of a node. One `srun` in it starts every
  rank; there is never a job per rank.
- Each rank is its own container with the step's posture and the same code.
  It reads its place from its environment: `UMRS_STEP_RANK` (0 to
  `UMRS_STEP_WORLD_SIZE` − 1), `UMRS_STEP_NODE_INDEX`, `UMRS_STEP_NODE_COUNT`,
  `UMRS_STEP_LOCAL_RANK`, `UMRS_STEP_RANKS_PER_NODE`, `UMRS_STEP_GPUS_PER_NODE`
  and `UMRS_STEP_RANK0_HOST` (where rank 0 runs, to meet there).
- Rank 0 writes the step's reply. What the other ranks return is dropped;
  they share `out/` with rank 0.
- A rank that fails ends the others, and the step fails.
- The partition's profile must offer the nodes, the launcher, the
  parallelism and a network on which ranks reach each other. Today the lane
  can start `launcher: srun` with `parallelism: tasks` only; an MPI world is
  refused by name. A step with a routed model endpoint runs as one rank.

### 8.3 Register in UMRS

Add to your model configuration (the same JSON where you define SAM3, HMAE, etc.):

```json
{
    "model_name": "my-denoise-pipeline",
    "model_type": "user_script:///home/user/my_scripts/workflow.json",
    "return_type": "file",
    "vector_size": 0
}
```

### 8.4 Multi-Step Workflows

Chain steps with `depends_on`: a step receives the outputs of the steps it
lists. List every edge, and give a step that starts the run `[]`; uploads
are refused without them (2026-10-02).

```json
{
    "steps": [
        {"name": "preprocess",  "entrypoint": "preproc:ResizeStep",  "depends_on": [],             "config": {"size": 1024}},
        {"name": "infer",       "entrypoint": "model:InferStep",     "depends_on": ["preprocess"], "config": {"checkpoint": "/models/net.pt"}},
        {"name": "postprocess", "entrypoint": "postproc:FilterStep", "depends_on": ["infer"],      "config": {"threshold": 0.5}}
    ]
}
```

### 8.5 StepContext Helpers

| Method | Description |
|--------|-------------|
| `ctx.download_bytes(key)` | Download S3 object as raw bytes |
| `ctx.download_numpy(key)` | Download `.npy` file as NumPy array |
| `ctx.upload_bytes(key, data)` | Upload bytes to S3 |
| `ctx.upload_numpy(key, arr)` | Upload NumPy array as `.npy` |
| `ctx.head_object(key)` | Get S3 metadata (ETag, size, custom metadata) |

### 8.6 Source Types

| Type | Example | Notes |
|------|---------|-------|
| `local_path` | `/home/user/scripts/` | Direct mount — simplest for dev and Slurm |
| `s3` | `s3://bucket/scripts.zip` | Downloaded at load time (future) |
| `git` | `https://github.com/org/repo.git@abc123` | Pinned commit (future) |

### 8.7 Execution Modes

By default, steps run **in-process** (fastest, best for development).
For production, choose an execution mode via the workflow's
`resources.extra.execution_mode` or the model config's `execution_mode` field.

| Mode | Value | How it works |
|------|-------|--------------|
| In-process | `in_process` | Direct Python call inside the UMRS server process |
| Subprocess | `subprocess` | Isolated child process with `resource.setrlimit` memory/CPU caps |
| Slurm | `slurm` | `sbatch` job with Singularity container; user code bind-mounted to `/user_code:ro` |
| Kubernetes | `k8s` | K8s Job; user code mounted via `hostPath` or PVC |

**Example — workflow.json with Slurm execution:**

```json
{
  "name": "my-pipeline",
  "description": "Runs the model on each input image as one Slurm GPU job per step.",
  "source": {"type": "local_path", "path": "/data/user/scripts"},
  "steps": [
    {"name": "infer", "entrypoint": "my_model:InferStep", "depends_on": []}
  ],
  "resources": {
    "gpu_count": 1,
    "memory_limit": "16Gi",
    "timeout_seconds": 7200,
    "extra": {
      "execution_mode": "slurm"
    }
  }
}
```

**Or set it in the model config** (`vision_models.json`):

```json
{
  "model_type": "user_script:///data/user/workflow.json",
  "execution_mode": "slurm"
}
```

### 8.8 Staging & Cleanup

Intermediate step outputs are written to a staging prefix:

```
s3://<bucket>/_staging/<run_id>/step_<i>_<name>/…
```

These artifacts are **automatically cleaned up** after a successful
workflow run.  The final step's output goes directly to the output bucket.
