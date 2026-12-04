# System demo workflows

Added 2026-12-04. Four small workflows that follow the current upload and
step contract. They are meant to be registered once per platform with catalog
scope `system`, so that every user can list, read, export and run them.

They are **not** installed by a deploy. A platform has them only after an
admin uploads them (below).

| Workflow | What it shows | Needs |
| --- | --- | --- |
| [`demo-hello`](demo-hello/) | The simplest workflow: one step, one result file | nothing |
| [`demo-pipeline`](demo-pipeline/) | A DAG: preprocess, two steps side by side, a joining step; `stage_inputs`, parent outputs, step config and trigger params | a bucket (it may be empty) |
| [`demo-custom-model`](demo-custom-model/) | A step calling an LLM endpoint the caller may use, for example a model they serve themselves | a live LLM endpoint the caller may use |
| [`demo-vision-bentoml`](demo-vision-bentoml/) | A step calling a BentoML vision endpoint (SAM3) | a vision endpoint the caller may use (the site's, or `r4 endpoint up --model <model> --for <duration>`), and images |

## The contract they follow

- `"version"` is a semantic version `X.Y.Z`. A version is stored once; to
  change a bundle, raise its version.
- `"execution_mode": "slurm"` and `"source": {"type": "uploaded", "path": "."}`:
  the step code ships in the bundle and runs on a connected HPC site, in a
  container without network access and without credentials.
- Every step lists `depends_on` (`[]` for a step that starts the run).
- A step reads source objects only when it declares them in `stage_inputs`
  (`{"params": [...], "prefixes": [...]}`). It reads what its parents
  returned in `output_keys` with `ctx.download_parent_bytes(key)`, and writes
  with `ctx.upload_bytes(key, data)`.
- A step that calls a model declares `model_type` (and, where they apply,
  `requires` and `model`). The platform routes it to an endpoint, and the
  step reaches that endpoint through `ctx.endpoint_http()` (`/v1/*` of a
  vLLM endpoint) or `ctx.endpoint_vision()` (the BentoML vision service).
- A trigger parameter is a default for the step config key of the same name:
  `--param message=hi` arrives as `config["message"]` in every step whose
  `config` in workflow.json does not set `message`. It cannot set a step
  field such as `model` or `requires`.
- The steps import only the standard library and `umrs.pipeline_sdk`, so they
  run in the stock step image.

`tests/test_system_demo_bundles.py` checks all of this and runs the steps
against the staged S3 client and a local endpoint socket.

## Publishing them (admin)

From the `umrs` checkout, logged in to the platform as an admin:

```bash
r4 workflow upload demos/system/demo-hello --scope system
r4 workflow upload demos/system/demo-pipeline --scope system
r4 workflow upload demos/system/demo-custom-model --scope system
r4 workflow upload demos/system/demo-vision-bentoml --scope system
```

Each is registered under the `name` in its workflow.json. The server refuses
`--scope system` from an account that is not an admin. Uploading the same
bundle again answers `unchanged`.

Fronts that share one workflow catalog get the four with one upload; a
platform with its own catalog needs its own upload.

## Running one (any user)

```bash
r4 workflow list --scope system
r4 workflow show demo-hello
r4 bucket list                      # pick a bucket you own
r4 workflow trigger demo-hello --param bucket=<your bucket>
r4 workflow watch <execution id>
r4 workflow results <execution id>
```

Results land in the bucket's `-output` pair. A workflow being listed does not
mean it can run for you on every site: the steps run as you, so the site must
admit you to its HPC lane, and the two model demos also need an endpoint.
