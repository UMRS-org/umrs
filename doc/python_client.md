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
