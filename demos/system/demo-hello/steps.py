"""demo-hello: one step that writes one small JSON result file."""

import json
import platform
from datetime import datetime, timezone

from umrs.pipeline_sdk import Step, StepContext, StepResult

DEFAULT_MESSAGE = "hello from a UMRS workflow step"


class Hello(Step):
    """Write hello.json: what ran, where and when."""

    name = "hello"

    def setup(self, config):
        # A trigger param is a default for the step config key of the same
        # name, so `--param message=...` arrives here.
        self.message = str(config.get("message") or DEFAULT_MESSAGE)

    def run(self, ctx: StepContext) -> StepResult:
        body = {
            "message": self.message,
            "run_id": ctx.run_id,
            "input_bucket": ctx.input_bucket,
            "output_bucket": ctx.output_bucket,
            "node": platform.node(),
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        ctx.upload_bytes(
            "hello.json",
            json.dumps(body, indent=2).encode("utf-8"),
            content_type="application/json",
        )
        return StepResult(output_keys=["hello.json"], extra={"message": self.message})
