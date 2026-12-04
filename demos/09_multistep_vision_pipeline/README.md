# Demo 09: Multi-Step Vision Pipeline

End-to-end **3-step** image analysis pipeline demonstrating the UMRS
Step/`workflow.json` pattern.

## Pipeline Overview

```
┌─────────────┐     ┌───────────────┐     ┌──────────────┐
│  1. Segment  │────▶│ 2. Crop Boxes │────▶│ 3. Statistics │
│  (SAM3 GPU)  │     │   (CPU PIL)   │     │  (CPU numpy)  │
└─────────────┘     └───────────────┘     └──────────────┘
    Input images       Per-object patches    Per-patch metrics
```

| Step | Class | Runs on | Description |
|------|-------|---------|-------------|
| 1 | `SegmentStep` | GPU (BentoML) | Submit images to a vision model, get bounding boxes + scores |
| 2 | `CropRegionsStep` | CPU | Crop each bounding box from the original image |
| 3 | `ImageStatsStep` | CPU | Compute RGB mean/std, brightness, contrast, histograms |

## Quick Start

```bash
# From demos/ directory — see "Running Manually" section below for all steps
cd "$(git rev-parse --show-toplevel)/$(test -d "$(git rev-parse --show-toplevel)/umrs/demos" && echo umrs)/demos/09_multistep_vision_pipeline"

# With your own images
IMAGE_DIR=/path/to/images bash ./run_demo.sh
```

> **Note:** The inline script `run_demo.sh` does not exist yet. Use the
> step-by-step commands in the "Running Manually" section below instead.

## What the Script Does

1. **Pre-flight** — verifies `umrs` can reach the server
2. **Upload workflow** — pushes the upload-ready `workflow/` bundle to the server
3. **Upload images** — sends images to the configured bucket
4. **Wait & download** — polls until the 3-step pipeline completes, then
   downloads all results
5. **Show report** — prints the aggregate analysis report

## Running Manually

```bash
# 1. Verify server connectivity
umrs ping

# 2. Load the experience fragment into your user config
#    This registers the vision pipeline experience (model + bucket + table)
umrs experience add experience.json

# 3. Reload to apply the new experience and provision buckets
umrs reload

# 4. Upload the workflow definition to the server
#    The upload-ready bundle lives under workflow/ and already contains
#    workflow.json plus the referenced step modules.
#    to the server. The server stores the pipeline definition and
#    will execute it when data arrives in the associated bucket.
umrs workflow upload workflow/ --name "vision-pipeline-demo"

# 4a. (Optional) Visualize the workflow DAG before running
umrs workflow visualize vision-pipeline-demo
# Expected: ASCII art showing the 3-step pipeline DAG

# 5. Upload images to the pipeline's bucket
#    Images uploaded here will trigger the 3-step pipeline:
#    segment → crop → stats. Each step's output feeds into the next.
umrs data dir-upload ../sample_data/images user1-pipeline

# 6. Download results once all 3 steps complete
#    Results include segmentation metadata, cropped patches, and
#    per-patch statistics. The download blocks until processing finishes.
#    If you rerun against a shared bucket, clear the corresponding
#    *-output bucket first or use clean filenames to avoid mixing old
#    artifacts into the download.
umrs data download user1-pipeline ./results --force-overwrite
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PIPELINE_BUCKET` | `user1-pipeline` | S3 bucket alias for this pipeline |
| `MAX_IMAGES` | `3` | Limit how many images to upload |
| `UMRS_CONF` | `~/.config/umrs/conf_umrs.json` | Server configuration file |

## Customising

### Change what is segmented

Edit `workflow.json` → `steps[0].config` (2026-12-04: the `bentoml_url` key
shown here before was never read by the step and is gone from workflow.json;
a workflow on the current contract reaches the vision service through
`ctx.endpoint_vision()`, see [demo-vision-bentoml](../system/demo-vision-bentoml/)):

```json
{
  "prompt": "defect",
  "threshold": 0.3
}
```

### Add a new step

1. Create `steps/my_step.py` implementing `Step`
2. Add an entry to `workflow/workflow.json → steps[]`
3. Re-upload the workflow: `umrs workflow upload workflow/`
4. Visualize the updated DAG: `umrs workflow visualize vision-pipeline-demo`

This demo shows the normal user path: upload the workflow bundle, upload data,
and collect outputs. If your site requires extra server-side activation, that is
an operator concern rather than part of the user demo.

## Output

```
results/
├── demo09_cat_segment_meta.json     # per-image segmentation metadata
├── demo09_cat_sam3_seg.png          # segmentation preview
├── demo09_cat_sam3_results.pkl      # raw SAM3 adapter payload
├── demo09_cat_patch_0000.png        # cropped region
├── demo09_cat_patch_0000_stats.json # per-patch statistics
├── demo09_dog_segment_meta.json
├── demo09_dog_patch_0000.png
├── demo09_dog_patch_0000_stats.json
└── report.json                      # aggregate summary
```

`download_results` currently flattens S3 object prefixes into a single local
directory, so patch and analysis files land directly under `./results/` even
though the objects on S3 are stored under prefixes such as `patches/` and
`analysis/`.

## See Also

- **Demo 08** — Step/workflow.json basics
- **Demo 12** — Pipeline SDK (6-phase lifecycle)
- **Demo 15** — Complex DAG with parallel branches
