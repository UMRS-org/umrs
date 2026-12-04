# demo-hello

The simplest workflow: one step, no inputs.

## What it shows

- The smallest valid bundle: `workflow.json` and one `steps.py`.
- A step writing a result with `ctx.upload_bytes` and naming it in
  `StepResult.output_keys`.
- A trigger parameter (`message`) arriving as a step config value.

## What it writes

`hello.json` in the run's output bucket: the message, the run id, the input
and output bucket names, the node the step ran on and a UTC timestamp.
It does not name who triggered the run: the step context (`StepContext`)
carries the run id and the buckets, but no user name.

## Run it

```bash
r4 workflow trigger demo-hello --param bucket=<your bucket>
r4 workflow trigger demo-hello --param bucket=<your bucket> --param message="good morning"
r4 workflow results <execution id>
```

`<your bucket>` is one from `r4 bucket list`; the result lands in its
`-output` pair.

## What it needs

A site whose HPC lane admits you. No data, no model.
