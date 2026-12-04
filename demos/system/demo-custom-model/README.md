# demo-custom-model

A step asks an LLM endpoint a few questions. The endpoint is one **you** may
use: typically a model you registered and serve yourself.

```
prompt ── ask ── report
```

## What it shows

- A step that calls a model declares `"model_type": "llm"` in workflow.json.
  The platform then routes the step to a live LLM endpoint the run's user may
  use (their own project's, or one shared with them).
- The step has no network and holds no key. It reaches the routed endpoint,
  and only that, through `ctx.endpoint_http()`, here
  `POST /v1/chat/completions` and `GET /v1/models`.
- `prompt` writes `prompts.json`, `ask` writes `answers.json`, `report`
  writes `answers.md`.

## Run it

1. Register and serve your model (once):

   ```bash
   r4 model register my-model --path <path on the site> --type llm
   r4 endpoint up --model my-model --for 2h --wait
   ```

   `--for` is how long it serves once it is ready. On a site that bills GPU
   hours (RIKYU) every endpoint you start has such a window: without `--for`
   it gets the site's default, a longer one than the site's ceiling is
   refused, and `r4 endpoint extend <job id> --by 30m` adds time up to that
   ceiling. `r4 endpoint status <job id>` shows what is left; `r4 endpoint
   down <job id>` stops it early.

2. Trigger the demo with the model's name:

   ```bash
   r4 workflow trigger demo-custom-model --param bucket=<your bucket> --param model=my-model
   r4 workflow results <execution id>
   ```

   Add `--param question="..."` to ask one question of your own instead of the
   three built-in ones.

## How the model is chosen (read this)

The endpoint is chosen by the platform's step router from the **step fields**
in workflow.json, never from a trigger parameter. This demo's `ask` step sets
only `"model_type": "llm"`, so the router picks among the live LLM endpoints
you may use; when several qualify, system-scope models come before project
and user ones. On a platform that serves a system LLM, this demo therefore
talks to that one, not to yours, until you pin your model (below).

The step has no `"requires": ["llm"]`: `llm` is a model type, not a
capability tag. `requires` takes capability tags (`vision`, `tool_calling`,
`structured_output`, `embedding`, `gpu`), and a tag the router does not know
matches no model, so the step would fail at routing on every site.

`--param model=<name>` therefore does **not** steer routing. It is the model
name the step sends in its requests. The step first asks the routed endpoint
what it serves (`GET /v1/models`):

- it serves `<name>`: the step uses it;
- it serves something else: the step fails and names what the endpoint does
  serve, instead of sending a request that cannot be answered;
- no `model` parameter: the step uses the model name the platform filled in
  for the endpoint it chose (failing that, the first model the endpoint
  lists).

To pin the routing to your model, make your own copy with the step field
`model` set (a registered model name or a role alias):

```bash
r4 workflow export demo-custom-model --extract ./my-custom-model
# in ./my-custom-model/workflow.json: change "name" to "my-custom-model"
# and add  "model": "my-model"  to the "ask" step
r4 workflow upload ./my-custom-model
r4 workflow trigger my-custom-model --param bucket=<your bucket>
```

With `model` pinned and the model registered but not serving, the platform
tries to start its endpoint as you when the run is triggered (your quota and
the model's scope apply; on a site that caps serving time it gets the site's
default window). Only models you may see are candidates: another user's
private model never is.

## What it needs

- A live LLM endpoint you may use. **Without one the `ask` step fails at
  routing** ("no matching active endpoint was found", with the
  `r4 endpoint up --model <model> --for <duration>` line to start one); `prompt`
  still runs.
- A site whose HPC lane admits you.
