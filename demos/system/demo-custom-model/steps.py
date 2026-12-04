"""demo-custom-model: ask a routed LLM endpoint a few questions.

The ``ask`` step declares ``"model_type": "llm"`` in workflow.json. That makes
the platform route it to a live LLM endpoint the run's user may use, and the
step reaches that endpoint (and nothing else: it has no network and holds no
key) through ``ctx.endpoint_http()``, which allows the ``/v1/*`` paths.

Standard library and ``umrs.pipeline_sdk`` only.
"""

import json

from umrs.pipeline_sdk import Step, StepContext, StepResult

DEFAULT_QUESTIONS = [
    "In one sentence: what is a workflow step?",
    "Name three prime numbers greater than 10.",
    "Reply with the single word: ready",
]


def _put_json(ctx: StepContext, key: str, body) -> None:
    ctx.upload_bytes(
        key, json.dumps(body, indent=2).encode("utf-8"), content_type="application/json"
    )


def _parent_json(ctx: StepContext, name: str):
    for key in ctx.input_keys:
        if key.endswith(name):
            return json.loads(ctx.download_parent_bytes(key))
    raise RuntimeError(f"no parent artifact {name}; got input_keys={ctx.input_keys}")


class Prompt(Step):
    """Write prompts.json: the trigger's ``question``, or the built-in set."""

    name = "prompt"

    def setup(self, config):
        question = str(config.get("question") or "").strip()
        self.questions = [question] if question else list(DEFAULT_QUESTIONS)

    def run(self, ctx: StepContext) -> StepResult:
        prompts = [{"id": index, "question": text} for index, text in enumerate(self.questions, 1)]
        _put_json(ctx, "prompts.json", prompts)
        return StepResult(output_keys=["prompts.json"], extra={"prompts": len(prompts)})


def served_models(http) -> list:
    """Model names the routed endpoint lists; [] when it does not answer the list."""
    reply = http.get("/v1/models")
    if not reply.ok:
        return []
    rows = reply.json().get("data") or []
    return [str(row.get("id")) for row in rows if isinstance(row, dict) and row.get("id")]


def pick_model(asked: str, routed: str, served: list) -> str:
    """The model name to request.

    *asked* is the trigger's ``model`` parameter, *routed* the name the
    platform filled in for the endpoint it chose, *served* what the endpoint
    lists. A name the caller asked for must be one the endpoint serves.
    """
    if asked and served and asked not in served:
        raise RuntimeError(
            f"the routed endpoint does not serve '{asked}' (it serves: {', '.join(served)}). "
            "A trigger param does not choose the endpoint; to pin one model, set the ask "
            'step\'s "model" field in your own copy of this workflow (see README.md).'
        )
    chosen = asked or routed or (served[0] if served else "")
    if not chosen:
        raise RuntimeError(
            "no model name: the routed endpoint lists none; pass --param model=<name>"
        )
    return chosen


def ask_one(http, model: str, question: str, max_tokens: int, temperature: float) -> str:
    reply = http.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": question}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    ).raise_for_status()
    message = reply.json()["choices"][0]["message"]
    return str(message.get("content") or "").strip()


class Ask(Step):
    """Send every prompt to the routed endpoint's /v1/chat/completions."""

    name = "ask"

    def setup(self, config):
        # The run's trigger parameters arrive as config["_workflow_params"].
        # config["model"] is the `model` parameter when one was given; without
        # one the platform fills in the model of the endpoint it routed the
        # step to.
        params = config.get("_workflow_params") or {}
        self.asked = str(params.get("model") or "").strip()
        self.routed = "" if self.asked else str(config.get("model") or "").strip()
        self.max_tokens = int(config.get("max_tokens", 200))
        self.temperature = float(config.get("temperature", 0.0))

    def run(self, ctx: StepContext) -> StepResult:
        prompts = _parent_json(ctx, "prompts.json")
        http = ctx.endpoint_http()
        model = pick_model(self.asked, self.routed, served_models(http))
        answers = [
            {
                **prompt,
                "answer": ask_one(
                    http, model, prompt["question"], self.max_tokens, self.temperature
                ),
            }
            for prompt in prompts
        ]
        _put_json(ctx, "answers.json", {"model": model, "answers": answers})
        return StepResult(
            output_keys=["answers.json"], extra={"model": model, "answered": len(answers)}
        )


class Report(Step):
    """Write answers.md from answers.json."""

    name = "report"

    def run(self, ctx: StepContext) -> StepResult:
        body = _parent_json(ctx, "answers.json")
        lines = ["# demo-custom-model answers", "", f"run: {ctx.run_id}", f"model: {body['model']}"]
        for item in body["answers"]:
            lines += ["", f"## {item['id']}. {item['question']}", "", item["answer"] or "(empty)"]
        ctx.upload_bytes(
            "answers.md", ("\n".join(lines) + "\n").encode("utf-8"), content_type="text/markdown"
        )
        return StepResult(
            output_keys=["answers.md"],
            extra={"model": body["model"], "answers": len(body["answers"])},
        )
