"""demo-vision-bentoml: segment images with the routed BentoML vision service.

The ``segment`` step declares ``"requires": ["vision"]`` and ``"model_type":
"vision"`` in workflow.json (no model pin), so the platform routes it to a
vision endpoint the run's user may use. ``ctx.endpoint_vision()`` submits one
task per image, polls it and returns the result. The service reads the image
itself from the ``s3://`` URL the step sends; the step only names it.

Standard library and ``umrs.pipeline_sdk`` only.
"""

import json

from umrs.pipeline_sdk import Step, StepContext, StepResult

IMAGE_PREFIX = "images/"  # must match stage_inputs.prefixes in workflow.json
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _put_json(ctx: StepContext, key: str, body) -> None:
    ctx.upload_bytes(
        key, json.dumps(body, indent=2).encode("utf-8"), content_type="application/json"
    )


def plain(value):
    """*value* as JSON types: arrays and tuples become lists, numbers stay."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def image_keys(ctx: StepContext, limit: int) -> list:
    listing = ctx.s3.list_objects_v2(Bucket=ctx.input_bucket, Prefix=IMAGE_PREFIX)
    keys = sorted(item["Key"] for item in listing.get("Contents", []))
    return [key for key in keys if key.lower().endswith(IMAGE_SUFFIXES)][:limit]


def segment_record(key: str, result) -> dict:
    """What the demo keeps of one task result (the service's dict)."""
    if not isinstance(result, dict):
        return {"image": key, "error": f"unexpected result type {type(result).__name__}"}
    if result.get("error"):
        return {"image": key, "error": str(result["error"])}
    wanted = ("num_objects", "scores", "boxes", "overlay_s3_key", "results_pkl_s3_key")
    return {"image": key, **{name: plain(result[name]) for name in wanted if name in result}}


class Segment(Step):
    """One vision task per image under images/."""

    name = "segment"

    def setup(self, config):
        self.adapter = str(config.get("adapter") or "sam3")
        # `--param prompt=...` fills this (workflow.json sets no prompt).
        self.prompt = str(config.get("prompt") or "object")
        self.threshold = float(config.get("threshold", 0.5))
        self.max_images = int(config.get("max_images", 8))
        # The first task after the service starts also loads the model.
        self.task_timeout = float(config.get("task_timeout_seconds", 600))

    def run(self, ctx: StepContext) -> StepResult:
        keys = image_keys(ctx, self.max_images)
        if not keys:
            raise RuntimeError(
                f"no image under {IMAGE_PREFIX} of {ctx.input_bucket} "
                f"({', '.join(IMAGE_SUFFIXES)}): upload one and run again"
            )
        vision = ctx.endpoint_vision(timeout=self.task_timeout)
        records = []
        for index, key in enumerate(keys, 1):
            result = vision.submit_and_wait(
                self.adapter,
                f"s3://{ctx.input_bucket}/{key}",
                {"prompt": self.prompt, "threshold": self.threshold},
                output_bucket=ctx.output_bucket,
            )
            records.append(segment_record(key, result))
            ctx.report_progress(100.0 * index / len(keys), key)
        failed = [record for record in records if record.get("error")]
        if len(failed) == len(records):
            raise RuntimeError(f"every vision task failed; first error: {failed[0]['error']}")
        body = {"adapter": self.adapter, "prompt": self.prompt, "images": records}
        _put_json(ctx, "segments.json", body)
        return StepResult(
            output_keys=["segments.json"],
            extra={"images": len(records), "failed": len(failed), "prompt": self.prompt},
        )


class Summary(Step):
    """Write summary.md and summary.json from segments.json."""

    name = "summary"

    def run(self, ctx: StepContext) -> StepResult:
        key = next((item for item in ctx.input_keys if item.endswith("segments.json")), None)
        if key is None:
            raise RuntimeError(f"no segments.json from the parent; input_keys={ctx.input_keys}")
        body = json.loads(ctx.download_parent_bytes(key))
        rows = body["images"]
        total = sum(int(row.get("num_objects") or 0) for row in rows)
        lines = [
            "# demo-vision-bentoml summary",
            "",
            f"run: {ctx.run_id}",
            f"adapter: {body['adapter']}, prompt: {body['prompt']}",
            "",
            "| image | objects | note |",
            "| --- | ---: | --- |",
        ]
        lines += [
            f"| {row['image']} | {row.get('num_objects', 0)} | {row.get('error', '')} |"
            for row in rows
        ]
        lines += ["", f"total objects: {total}"]
        summary = {"run_id": ctx.run_id, "images": len(rows), "total_objects": total}
        ctx.upload_bytes(
            "summary.md", ("\n".join(lines) + "\n").encode("utf-8"), content_type="text/markdown"
        )
        _put_json(ctx, "summary.json", summary)
        return StepResult(output_keys=["summary.md", "summary.json"], extra=summary)
