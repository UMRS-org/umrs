# Run a Workflow from the Command Line or from Python

This page is for users of a UMRS server that has an HTTPS address. You send
your input, start a registered workflow, wait, and get the result files. One
command or one Python call does all of it. R4 is not needed.

The Python interface is **experimental**: names, arguments and return values
may still change.

## Before the first run

Install the client ([user guide, section 1](user_guide.md#1-install-the-client))
and log in once with the token and the address from your administrator:

```bash
umrs login <token> --gateway-url https://umrs.example.org
```

The examples below use a registered workflow named `count-words`. It declares
one input folder in its `workflow.json`:

```json
"stage_inputs": {"prefixes": ["texts/"]}
```

## From the command line

```bash
umrs workflow run count-words --data ./my-texts --download ./out
```

- `--data` is a file or a folder. Repeat it for more.
- `--download` is the local folder for the output files.
- `--params '{"top": 5}'` gives parameters to the workflow.
- `--output json` (before `workflow`) prints one JSON object.

Both flags use the gateway of your profile. Together with `--server-ip`,
`--control-port`, `UMRS_SERVER_HOST` or `UMRS_CONTROL_PORT` they are refused.

The command waits until the run ends. The exit code is 0 only when the run
succeeded. If you stop the command with Ctrl-C, the run goes on:
`umrs workflow status <run id>` shows it.

Without `--data` and `--download`, `umrs workflow run` only starts the run, as
before.

To run a model that is one Python script, use `umrs model run` or
`session.run_model(...)`: see the
[user guide, section 12](user_guide.md#12-run-your-own-model-script).

## From Python

```python
import umrs.client

session = umrs.client.connect()
result = session.run(
    "count-words",
    data="./my-texts",
    download="./out",
    params={"top": 5},
    on_progress=print,
)
print(result.run_id, result.status)
print(result.results)
print(result.files)
```

The same in single steps:

```python
bucket = session.create_bucket("my-texts")
session.upload(bucket, "./my-texts", prefix="texts")
run_id = session.start("count-words", {"bucket": bucket, "top": 5})
session.wait(run_id, timeout=3600)
values = session.results(run_id)
files = session.download(run_id, "./out")
```

`session.status(run_id)` reads the state once. `session.cancel(run_id)` stops
a run.

`connect()` uses the profile that `umrs login` wrote. You can also give
`profile=`, or `gateway_url=` with `token=`. The variables `UMRS_GATEWAY_URL`
and `UMRS_JWT_TOKEN` work as well. The address must be https, or your own
machine.

### Errors

Every failure raises `umrs.client.UMRSError`:

```python
try:
    session.run("count-words", data="./my-texts")
except umrs.client.UMRSError as problem:
    print(problem.message, problem.code, problem.http_status, problem.request_id)
    print(problem.run_id)  # set when a run was started
```

`wait()` does not raise when a run fails: look at the `status` it returns.
`run()` raises with the code `run_failed`.

## Where the input goes

The workflow decides. Each step can declare folders (`prefixes`) and
parameters (`params`) in `stage_inputs`. With one declared input you only give
the path. With more than one, name it:

```bash
umrs workflow run segment --data images/=./scans --data mask=./mask.png
```

```python
session.run("segment", data={"images/": "./scans", "mask": "./mask.png"})
```

- The files go into your bucket `<user>.<project>.<workflow name>`, which is
  created when it is missing. To use another bucket, pass it in the parameters
  (`bucket`) or with `--bucket`.
- A file that the server already holds with the same SHA-256 is not sent again.
- Files from an earlier call stay in the folder, and the workflow reads them
  too. You get a warning. Use another bucket to keep two inputs apart.
- A link that leads out of the folder you send is refused.
- The run does not start when a declared folder is empty, or when you name an
  input that the workflow does not declare. A folder inside a declared folder
  is fine.
- Every file must be readable. A file or folder that cannot be read stops the
  call before the run starts. An empty path is refused; write `.` for the
  current folder.

Output files come from `runs/<run id>/` in the bucket `<your bucket>-output`.
Two names that differ only in case are one file on most macOS and Windows
computers. The second one is then not copied, and the call ends with an error.

## Running on a selection of objects

A workflow can take a list of objects you choose, and the run is then pinned
to exactly those bytes. The workflow declares which parameter carries the
selection:

```json
"selection": {"param": "videos", "form": "refs", "accept": [".mp4"],
              "max_items": 200, "max_total_bytes": 20000000000}
```

With `form: "refs"`, a first step must list the parameter in its
`stage_inputs.params`; an upload that does not is refused
(`selection.invalid_declaration`), like any other mistake in the block.

You pass full object addresses, either as a list or with the digest you
expect:

```json
{"parameters": {"videos": ["s3://<bucket>/cam_a/v1.mp4", "s3://<bucket>/cam_b/v1.mp4"]}}
{"parameters": {"videos": {"refs": ["s3://<bucket>/cam_a/v1.mp4"],
                           "selection_digest": "sha256:<64 hex>"}}}
```

The server reads every object itself and builds the **input manifest**:
bucket, key, ETag, SHA-256 and size of each one. You never send a manifest.
`POST /umrs/workflows/{name}/plan` returns it as `input_manifest`, with its
`input_manifest_digest`; the plan signs that digest, and a commit runs only
on that manifest. A run's status shows `input_manifest_digest`, and the
manifest itself is in the run's parameters as `_input_manifest`.

An object can be selected only when the server has verified its SHA-256 for
the version the store holds now. The refusals, each by name (the
`x-platform-error-code` header):

| Code | Meaning |
|---|---|
| `selection.input_unverified` | The object was never hashed by the server, or its check is pending or failed. Submit an `object_verify` job for it. |
| `selection.input_changed` | The object was replaced after it was verified, after the run was accepted, or after the upload an `input_batch` names. |
| `selection.digest_mismatch` | The manifest is not the one you (or the plan) expected. |
| `selection.bucket_denied`, `selection.object_missing` | A bucket you may not read; no such object. |
| `selection.extension_refused`, `selection.too_many_items`, `selection.too_large` | Outside what the workflow declares, or above the staging limit. |
| `selection.stem_collision` | `form: "stems"` only: two objects have the same file name without its extension (case and Unicode form ignored). |
| `selection.manifest_reserved`, `selection.refs_required`, `selection.duplicate_ref`, `selection.invalid` | The request itself: you sent `_input_manifest`, sent stems, named an object twice, or sent another shape. |
| `selection.chunked_unavailable` | `mode: "chunked"` under your own HPC account (a signature or grant covers one run), or on a server without the durable job store. |
| `selection.input_batch_unavailable` | The server cannot read its upload records now. |

A `form: "stems"` workflow receives the file names without extension and
finds the objects itself. Its manifest records what you selected; the server
does not control what such a step then reads. Use `form: "refs"` when the
run must be tied to the selected bytes.

### An input batch

`{"input_batch": "<batch id>"}` selects the objects you uploaded under that
batch id, in place of `refs`:

```json
{"parameters": {"videos": {"input_batch": "2026-12-field-trip"}}}
```

It covers your own upload records whose state is `verified`, and the bytes
you uploaded then: a key that holds other bytes now is refused with
`selection.input_changed`. A selection, in either form, holds at most 10,000
objects.
A file that was still uploading or being checked is left out, and so is one
the server answered `already_present` (it made no new record): compare the
plan's `input_manifest` with what you expect. A file that arrives between the
plan and the commit makes the commit `workflows.plan_stale`.

### Large selections: one run per chunk

With `"mode": "chunked"` the server splits the selection and starts one run
per chunk. You still make one plan and one commit:

```json
"selection": {"param": "videos", "form": "refs", "mode": "chunked",
              "chunk_items": 50, "max_concurrent_children": 2}
```

- A chunk holds at most `chunk_items` objects (the site's own limit, 200 by
  default, is a ceiling), and `max_items` and `max_total_bytes` then bound a
  chunk, not the whole selection. A selection makes at most 500 chunks.
- The plan's `input_manifest.chunks` lists the chunk sizes, and the digest
  covers them. `max_wall_seconds` and `max_gpu_hours` are those of all chunks
  together.
- The commit answers the execution id of the whole selection, and `chunks`
  with the execution id of each run. The status of the first shows the state
  of every chunk; `progress` is the share that succeeded. Read results and
  outputs from each chunk's own execution.
- Every chunk is pinned to its own part of the manifest. The stems of a
  `form: "stems"` selection must differ over all chunks.
- At most 4 of your chunks run at once at a site by default, over all your
  selections; the rest wait in the queue, also over a server restart.
- A failed chunk stops no other chunk. The selection ends `failed` after the
  last one, and only the failed chunk needs to run again: call
  `POST /umrs/jobs/{durable_job_id}/reproduce` for that chunk, or for the
  whole selection, which runs its failed and cancelled chunks again. After
  you cancelled the whole selection, use the second.
- Cancelling the whole selection cancels every chunk that has not ended, all
  or none: when the call fails, nothing was cancelled and you send it again.
- Sending the same commit again answers the same selection, also when its own
  chunks have used up the project's GPU-hour budget.

## Planning a batch script job

A batch script that is already at the site (`hpc_script`) can be planned like
a workflow. Nothing runs and nothing is stored until you commit:

1. `POST /umrs/jobs/plan` with
   `{"spec": {"script_path": "/work/run.sh", "sbatch_args": ["--time=02:00:00", "--gpus=1"]}}`.
   The answer names the site, the partition and account your arguments ask
   for, the GPU hours and the project's threshold, with `signed` and `digest`.
   `max_attempts` (default 1) is how often the script may run; the plan counts
   every attempt.
2. `POST /umrs/jobs/commit` with `signed` and `digest` unchanged, within 15
   minutes. The answer holds the `job_id`. Sending it again answers the same
   job.

Between the two, UMRS checks your access, the site and the project's GPU-hour
budget again. A refusal names its reason: `jobs.plan_expired` and
`jobs.plan_stale` mean plan again.

The plan covers the script's path and arguments, not its content. UMRS runs
what the file holds when each attempt is submitted, so whoever can write the
file can change it after the plan was approved, also between attempts.

UMRS does not read the script. A `#SBATCH` line in it can ask for more than
the arguments, so `estimate_complete` is true only when the arguments name
`--time`, a `--partition` the site has a profile of and one GPU request with
its count (`--gpus=0` for none), and nothing else that changes the amount,
such as a job array. Where the partition allocates whole
nodes, the plan counts every GPU of every node, and a GPU job must also name
`--nodes`. With several partitions the plan counts the most expensive one.
`max_gpu_hours` counts `--gres` and `--gpus-per-node` on every node, and every
task of an array the arguments name; its `%limit` does not lower the hours.
Of a range such as `--nodes=1-4` it counts the most nodes, but no more than
`--ntasks`; on a shared partition the finished job is charged what it got.
For an array `attempt_seconds` is the time of all its tasks together.
`cpus` is null when the arguments do not determine it.

A job array is one job with one status. It is `running` while any of its tasks
is queued or runs. After the last one it is `succeeded` when every task
succeeded, `failed` when one failed, and `cancelled` when tasks were cancelled
in Slurm and none failed. The reason says how many tasks failed and names the
first five, for example
`slurm array 77: 2 of 9 tasks failed (1 FAILED, 6 TIMEOUT); a retry runs all tasks again`.
A retry repeats the whole array, also the tasks that succeeded, and also when
UMRS retries by itself because `max_attempts` allows it. To repeat only the
failed tasks, submit a new job with `--array=1,6`. Name the tasks with
`--array` in `sbatch_args`: of an array in a `#SBATCH` line UMRS sees only the
tasks Slurm's accounting lists. Slurm keeps no record of a task that was
cancelled while it still waited in the array: when nothing of the array is
queued any more, UMRS waits ten minutes for the missing records and then counts
those tasks as cancelled. Give each task its own output file, with `%a`
in the path; Slurm fills it in and UMRS does not read these files.

`auto: true` says that no person approved the commit: it is refused when
`estimate_complete` is false, when the project has no
`auto_commit_max_gpu_hours`, or above that threshold.

In a project with `require_plan` set, `POST /umrs/jobs` refuses a script job
with `jobs.plan_required`. So does reproducing one, or a fan-out job whose
retry can run one again. Every other project and every other kind of job works
as before.
