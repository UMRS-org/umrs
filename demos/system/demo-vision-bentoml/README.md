# demo-vision-bentoml

A step sends images to the site's BentoML vision service (`svc-vision2`:
SAM3 text-prompted segmentation) and a second step summarises what was found.

```
segment ── summary
```

## What it shows

- A vision step declares `"requires": ["vision"]`, `"model_type": "vision"`
  and `"model": "svc-vision2"` in workflow.json. The platform routes it to
  the vision service; no service URL appears in the workflow.
- `ctx.endpoint_vision()` gives a client for the service's task API:
  `submit_and_wait(adapter, image_url, inference_config)` submits one task,
  polls it and returns the result. The adapter here is `sam3`
  (`config.adapter`), with `{"prompt": ..., "threshold": ...}`.
- `stage_inputs` with the prefix `images/` lets the step list the images. The
  step only names each image as `s3://<bucket>/<key>`; the service reads the
  image itself.

## What it writes

| Step | Objects in the output bucket |
| --- | --- |
| segment | `segments.json`: per image the number of objects, scores and boxes |
| summary | `summary.md`, `summary.json` |

The vision service also writes its own artifacts (an overlay image and a
result file per image); the step asks it to put them in the run's output
bucket and records the keys the service reports.

## Run it

```bash
r4 files upload ./my-images --bucket <your bucket> --key images/ --recursive
r4 workflow trigger demo-vision-bentoml --param bucket=<your bucket> --param prompt="cell"
r4 workflow results <execution id>
```

`prompt` says in words what to segment (default `object`). At most 8 images
are sent (`max_images` in workflow.json); `.png`, `.jpg`, `.jpeg`, `.tif`,
`.tiff` and `.bmp` are taken.

## What it needs

- **A vision endpoint on the site**: a live `svc-vision2` (SAM3 on the
  BentoML vision service). Where the site does not serve it, the `segment`
  step fails at routing. Not every site serves it.
- The vision service must be able to read your bucket: it fetches the image
  from the `s3://` URL. If it cannot, each task reports an error and the step
  fails with the first one.
- At least one image under `images/` of the bucket; with none the step fails
  and says so.
- A site whose HPC lane admits you.
