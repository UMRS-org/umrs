# demo-pipeline

A four-step DAG over text files.

```
preprocess ─┬─ word_count ─┬─ postprocess
            └─ text_stats ─┘
```

## What it shows

- **`stage_inputs`**: `preprocess` declares the prefix `inputs/`, so it may
  list and read the objects under `inputs/` of the run bucket. A step that
  declares nothing reads no source object.
- **Parent outputs**: `word_count` and `text_stats` get the keys `preprocess`
  returned as `ctx.input_keys` and read them with
  `ctx.download_parent_bytes`. They run side by side because both depend only
  on `preprocess`.
- **Fan-in**: `postprocess` depends on both and gets the output keys of both.
- **Step config and trigger params**: `top_n` is set in workflow.json, so it
  is fixed. `min_word_length` is not set there, so
  `--param min_word_length=5` fills it (default 3).
- **`StepResult.extra`**: each step returns a few numbers next to its output
  keys (files cleaned, words counted, totals).

## What it writes

| Step | Objects in the output bucket |
| --- | --- |
| preprocess | `clean/<file>.txt` (lower-cased, whitespace collapsed, blank lines dropped), `clean/source.json` |
| word_count | `word_count.json` |
| text_stats | `text_stats.json` |
| postprocess | `report.md`, `summary.json` |

If the bucket holds no `.txt` file under `inputs/`, `preprocess` writes one
built-in sample text instead and says so in its result, in
`clean/source.json`, in `summary.json` (`used_builtin_sample`) and in
`report.md`. The demo therefore runs on an empty bucket.

## Run it

```bash
# optional: your own text files
r4 files upload ./my-texts --bucket <your bucket> --key inputs/ --recursive

r4 workflow trigger demo-pipeline --param bucket=<your bucket>
r4 workflow trigger demo-pipeline --param bucket=<your bucket> --param min_word_length=5
r4 workflow results <execution id>
```

## What it needs

A bucket you own (`r4 bucket list`; `bucket` is a required parameter) on a
site whose HPC lane admits you. No model. At most 50 files are read
(`max_files` in workflow.json).
