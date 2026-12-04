"""demo-pipeline: preprocess, a two-step fan-out, and a fan-in report.

What each step may read, by the contract of the connected-HPC lane:

- ``preprocess`` reads source objects under ``inputs/`` because
  workflow.json declares that prefix in its ``stage_inputs``.
- ``word_count`` and ``text_stats`` read only what ``preprocess`` returned in
  ``output_keys`` (they arrive as ``ctx.input_keys``), with
  ``ctx.download_parent_bytes``.
- ``postprocess`` gets the output keys of both of its parents.

Standard library and ``umrs.pipeline_sdk`` only.
"""

import json
from collections import Counter

from umrs.pipeline_sdk import Step, StepContext, StepResult

INPUT_PREFIX = "inputs/"  # must match stage_inputs.prefixes in workflow.json
SOURCE_KEY = "clean/source.json"
SAMPLE_KEY = "builtin-sample.txt"
SAMPLE_TEXT = (
    "This is the built-in sample of demo-pipeline.\n"
    "The run bucket held no .txt file under inputs/, so the preprocess step\n"
    "wrote this text instead.   Upload your own files to inputs/ and run again.\n"
)


def _put_json(ctx: StepContext, key: str, body: dict) -> None:
    ctx.upload_bytes(
        key, json.dumps(body, indent=2).encode("utf-8"), content_type="application/json"
    )


def _parent_json(ctx: StepContext, name: str) -> dict:
    """The parent artifact whose key ends with *name*; {} when no parent wrote it."""
    for key in ctx.input_keys:
        if key.endswith(name):
            return json.loads(ctx.download_parent_bytes(key))
    return {}


def _clean_texts(ctx: StepContext) -> dict:
    """{key: text} of the cleaned files the preprocess step handed over."""
    keys = [key for key in ctx.input_keys if key.endswith(".txt")]
    return {
        key: ctx.download_parent_bytes(key).decode("utf-8", errors="replace")
        for key in sorted(keys)
    }


def clean_text(text: str) -> str:
    """Lower-case, collapse runs of whitespace inside a line, drop blank lines."""
    lines = (" ".join(line.lower().split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


class Preprocess(Step):
    """Clean every .txt file under inputs/; fall back to one built-in sample."""

    name = "preprocess"

    def setup(self, config):
        self.max_files = int(config.get("max_files", 50))

    def _source_keys(self, ctx: StepContext) -> list:
        listing = ctx.s3.list_objects_v2(Bucket=ctx.input_bucket, Prefix=INPUT_PREFIX)
        keys = sorted(item["Key"] for item in listing.get("Contents", []))
        return [key for key in keys if key.endswith(".txt")][: self.max_files]

    def run(self, ctx: StepContext) -> StepResult:
        keys = self._source_keys(ctx)
        texts = {
            key[len(INPUT_PREFIX) :]: ctx.download_bytes(key).decode("utf-8", errors="replace")
            for key in keys
        }
        used_sample = not texts
        if used_sample:
            texts = {SAMPLE_KEY: SAMPLE_TEXT}
        out = []
        for name, text in texts.items():
            ctx.upload_bytes(
                "clean/" + name, clean_text(text).encode("utf-8"), content_type="text/plain"
            )
            out.append("clean/" + name)
        note = (
            f"no .txt file under {INPUT_PREFIX} of {ctx.input_bucket}: used the built-in sample"
            if used_sample
            else f"cleaned {len(keys)} file(s) from {INPUT_PREFIX}"
        )
        _put_json(
            ctx, SOURCE_KEY, {"inputs": keys, "used_builtin_sample": used_sample, "note": note}
        )
        return StepResult(
            output_keys=[*out, SOURCE_KEY],
            extra={"cleaned": len(out), "used_builtin_sample": used_sample, "note": note},
        )


class WordCount(Step):
    """Count words of at least min_word_length; list the top_n most frequent."""

    name = "word_count"

    def setup(self, config):
        # top_n is set in workflow.json. min_word_length is not, so a trigger
        # param of that name fills it (`--param min_word_length=5`).
        self.min_len = int(config.get("min_word_length", 3))
        self.top_n = int(config.get("top_n", 10))

    def run(self, ctx: StepContext) -> StepResult:
        per_file = {}
        frequency = Counter()
        for key, text in _clean_texts(ctx).items():
            words = [word.strip(".,;:!?()[]\"'") for word in text.split()]
            kept = [word for word in words if len(word) >= self.min_len]
            per_file[key] = len(kept)
            frequency.update(kept)
        body = {
            "min_word_length": self.min_len,
            "files": per_file,
            "total_words": sum(per_file.values()),
            "top_words": [list(pair) for pair in frequency.most_common(self.top_n)],
        }
        _put_json(ctx, "word_count.json", body)
        return StepResult(
            output_keys=["word_count.json"],
            extra={"files": len(per_file), "total_words": body["total_words"]},
        )


class TextStats(Step):
    """Line and character statistics of each cleaned file."""

    name = "text_stats"

    def run(self, ctx: StepContext) -> StepResult:
        per_file = {}
        for key, text in _clean_texts(ctx).items():
            lines = text.splitlines()
            per_file[key] = {
                "lines": len(lines),
                "characters": len(text),
                "longest_line": max((len(line) for line in lines), default=0),
            }
        totals = {
            "lines": sum(item["lines"] for item in per_file.values()),
            "characters": sum(item["characters"] for item in per_file.values()),
        }
        body = {"files": per_file, "totals": totals, "source": _parent_json(ctx, SOURCE_KEY)}
        _put_json(ctx, "text_stats.json", body)
        return StepResult(output_keys=["text_stats.json"], extra={"files": len(per_file), **totals})


def report_lines(run_id: str, counts: dict, stats: dict) -> list:
    """The Markdown report, line by line."""
    source = stats.get("source") or {}
    lines = ["# demo-pipeline report", "", f"run: {run_id}", ""]
    if source.get("note"):
        lines += [f"input: {source['note']}", ""]
    lines += ["| file | words | lines | characters |", "| --- | ---: | ---: | ---: |"]
    for key, item in sorted((stats.get("files") or {}).items()):
        words = (counts.get("files") or {}).get(key, 0)
        lines.append(f"| {key} | {words} | {item['lines']} | {item['characters']} |")
    top = ", ".join(f"{word} ({count})" for word, count in counts.get("top_words") or [])
    lines += [
        "",
        f"words of at least {counts.get('min_word_length')} characters: "
        f"{counts.get('total_words', 0)}",
        f"most frequent: {top or 'none'}",
    ]
    return lines


class Postprocess(Step):
    """Join the two branches into report.md and summary.json."""

    name = "postprocess"

    def run(self, ctx: StepContext) -> StepResult:
        counts = _parent_json(ctx, "word_count.json")
        stats = _parent_json(ctx, "text_stats.json")
        if not counts or not stats:
            raise RuntimeError(
                "postprocess needs word_count.json and text_stats.json from its parents; "
                f"got input_keys={ctx.input_keys}"
            )
        summary = {
            "run_id": ctx.run_id,
            "files": len(stats["files"]),
            "total_words": counts["total_words"],
            "total_lines": stats["totals"]["lines"],
            "total_characters": stats["totals"]["characters"],
            "used_builtin_sample": bool((stats.get("source") or {}).get("used_builtin_sample")),
        }
        report = "\n".join(report_lines(ctx.run_id, counts, stats)) + "\n"
        ctx.upload_bytes("report.md", report.encode("utf-8"), content_type="text/markdown")
        _put_json(ctx, "summary.json", summary)
        return StepResult(output_keys=["report.md", "summary.json"], extra=summary)
