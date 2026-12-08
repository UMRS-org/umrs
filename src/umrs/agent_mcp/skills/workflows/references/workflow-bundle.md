# Portable workflow bundle example

This is a site-neutral example of a workflow definition that an authorized operator can adapt and register through a supported external authoring process. It is not an automatic upload procedure and grants no permission to upload or register anything. It does not establish the schema of any deployed workflow. The separate elevated `workflow_upload` operation accepts only an explicitly user-designated ZIP beneath `UMRS_MCP_UPLOAD_ROOTS`.

Always compare an actual registered workflow with `workflow_describe` and inspect the current MCP input schemas before using it.

## Example layout

```text
my-workflow/
├── workflow.json
└── params.example.json
```

The definition describes the step graph and accepted run parameters. Extra code and data belong in a bundle only when the external authoring and deployment process explicitly supports them. No path is read or uploaded by implication: only the elevated, root-confined `workflow_upload` operation can submit a user-designated ZIP.

## workflow.json

```json
{
  "name": "my-workflow",
  "version": "1.0",
  "description": "Summarizes a pre-registered input and reviews the summary. Requires an input key accepted by the deployed workflow and produces a reviewed summary.",
  "source": { "type": "local_path", "path": "." },
  "parameter_schema": {
    "type": "object",
    "properties": {
      "input_key": {
        "type": "string",
        "description": "Platform-supported identifier for an existing input."
      }
    },
    "required": ["input_key"],
    "additionalProperties": false
  },
  "execution_mode": "in_process",
  "requirements": [],
  "resources": {
    "gpu_count": 0,
    "cpu_limit": "1",
    "memory_limit": "1Gi",
    "timeout_seconds": 600
  },
  "steps": [
    {
      "name": "collect",
      "entrypoint": "umrs.pipeline_sdk.templates.llm_step:LLMStep",
      "depends_on": [],
      "model_type": "llm",
      "config": {
        "temperature": 0,
        "max_tokens": 512,
        "system_prompt": "You extract facts.",
        "prompt_template": "Summarize the input identified by {{ params.input_key }}."
      }
    },
    {
      "name": "review",
      "entrypoint": "umrs.pipeline_sdk.templates.llm_step:LLMStep",
      "depends_on": ["collect"],
      "model_type": "llm",
      "config": {
        "temperature": 0,
        "max_tokens": 512,
        "system_prompt": "You critique drafts for unsupported claims.",
        "prompt_template": "Review this summary: {{ steps.collect.response_text }}"
      },
      "max_retries": 1,
      "retry_delay": 2.0,
      "timeout_seconds": 300
    }
  ]
}
```

## params.example.json

```json
{
  "input_key": "replace-with-an-identifier-returned-by-the-platform"
}
```

The placeholder is deliberately not a workstation path. Replace it only with an identifier accepted by the registered workflow and supplied by a supported data-discovery or deployment response. Never add storage credentials or presigned URLs to parameters.

## Structure and portability rules

- `description` states inputs, outputs, and the purpose of the workflow.
- `parameter_schema` is a JSON Schema object for flat run parameters. Required parameters and additional-property behavior are validated by the deployed platform, not by this example.
- `source` is relative to the bundle. It must never name a workstation-specific absolute path.
- Every step has a `depends_on` list, including an empty list for a root step. Explicit edges, not file order, define dependencies.
- The example omits a fixed model so the platform can route by `model_type`. A real deployment may use different model or image references; discover them rather than copying assumptions.
- Resource values and `execution_mode` are illustrative, not site recommendations. Use the actual registered definition and deployment data for current capabilities.
- Entrypoints must exist in the target UMRS runtime. This example has no client-package dependency and cannot make an entrypoint available on a server.

## Limited templating

The example uses two template forms supported by this step type:

- `{{ params.input_key }}` reads a flat run parameter.
- `{{ steps.collect.response_text }}` reads a named output from an upstream step.

Do not invent other roots, contract placeholders, scheduler expressions, or credential interpolation. Templates in other fields are not guaranteed to render. The registered workflow and server behavior are authoritative.

## Using the example with MCP discovery

1. Have an authorized operator adapt and validate the bundle through a supported external process. When submission is intended, the operator must explicitly enable elevated operations and designate the ZIP beneath `UMRS_MCP_UPLOAD_ROOTS`; `workflow_upload` can then submit that exact archive. This example alone does not make upload or registration authorized.
2. Use `workflow_list` to determine whether the resulting workflow is visible to the current user and site.
3. Use `workflow_describe` to inspect the registered definition rather than assuming it matches this file.
4. Use `workflow_plan` for non-executing inspection. Execution remains an elevated action subject to explicit user intent, the adapter elevation gate, and server authorization.

A readable plan is not proof that execution is available, and a bundle example is never signed authorization material.
