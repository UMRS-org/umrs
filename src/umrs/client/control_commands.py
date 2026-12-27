from __future__ import annotations

import argparse
import json
import re

from umrs.core.TaskCmdStatus import TaskCmd

PING_TIMEOUT_MS_DEFAULT = 2000
MODEL_TYPE_CHOICES = (
    "llm",
    "embedding",
    "vision",
    "reranker",
    "ocr",
    "vlm",
    "science",
)
MODEL_SCOPE_CHOICES = ("system", "project", "user")
WORKFLOW_SCOPE_CHOICES = ("system", "user")
JOB_TYPE_CHOICES = ("endpoint_provision", "index_build", "cleanup")
GRANT_ASSET_KIND_CHOICES = ("model", "knowledge_graph", "endpoint", "workflow")
GRANTEE_KIND_CHOICES = ("user", "project", "circle")
JOB_STATUS_FILTER_CHOICES = (
    "planned",
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
)
STATUS_CHOICES = tuple(TaskCmd.status_cmd())

MODEL_REGISTER_SCOPE_DEFAULT = "user"
MODEL_DOWNLOAD_SCOPE_DEFAULT = "user"
JOB_SPEC_DEFAULT = "{}"
JOB_PROJECT_DEFAULT = "default"
JOB_MAX_ATTEMPTS_DEFAULT = 3
ENDPOINT_IDLE_TTL_DEFAULT = "30m"
WORKFLOW_PARAMS_DEFAULT = "{}"

MAINTENANCE_ACTIONS = {
    "recompute": TaskCmd.RECOMPUTE,
    "update": TaskCmd.UPDATE,
    "check": TaskCmd.CHECK,
    "reload": TaskCmd.RELOAD,
}


def configure_ping_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--timeout-ms", type=int, default=PING_TIMEOUT_MS_DEFAULT)


def configure_status_parser(
    parser: argparse.ArgumentParser,
    *,
    include_username: bool = False,
) -> None:
    parser.add_argument(
        "--all",
        action="store_true",
        dest="status_all",
        help="Alias for 'status all'",
    )
    parser.add_argument(
        "target",
        choices=STATUS_CHOICES,
        metavar="key",
        nargs="?",
        default="all",
        help=(
            f"Summary to fetch (options: {', '.join(STATUS_CHOICES)}; defaults to all)"
        ),
    )
    if include_username:
        parser.add_argument(
            "--username",
            help="User whose summary should be retrieved (defaults to config if omitted)",
        )


def configure_maintenance_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "maintenance_action",
        choices=sorted(MAINTENANCE_ACTIONS.keys()),
    )


class _InPlaceOfPath(argparse.Action):
    """``--from``: the argument ``path`` is then not needed.

    ``nargs="?"`` for ``path`` would refuse ``NAME --type llm PATH``, which
    works today.
    """

    path: argparse.Action

    def __call__(self, _parser, namespace, values, _option=None):
        self.path.required = False
        setattr(namespace, self.dest, values)


def configure_model_register_parser(
    parser: argparse.ArgumentParser, *, from_folder: bool = False
) -> None:
    """*from_folder* adds ``--from``, which needs HTTPS."""
    parser.add_argument("name", help="Model name (e.g., e5-base-v2)")
    path = parser.add_argument("path", help="Filesystem path to model weights")
    if from_folder:
        source = parser.add_argument(
            "--from",
            action=_InPlaceOfPath,
            dest="from_folder",
            default=None,
            metavar="FOLDER",
            help=(
                "In place of PATH: send this local folder with the script and the "
                "model files to your bucket (needs --type science and an HTTPS "
                "gateway address)"
            ),
        )
        source.path = path  # type: ignore[attr-defined]
        parser.add_argument(
            "--bucket",
            default=None,
            help="Your bucket for --from (default: your bucket 'models')",
        )
    parser.add_argument(
        "--type",
        choices=MODEL_TYPE_CHOICES,
        default="llm",
        dest="model_type",
        help="Model type (science: one Python script, see --script-file)",
    )
    parser.add_argument(
        "--script-file",
        default=None,
        metavar="FILE",
        help=(
            "YAML or JSON file with the script block of a science model: file, "
            "input, output, image, resources, parameters (needs --type science)"
        ),
    )
    parser.add_argument(
        "--scope",
        choices=MODEL_SCOPE_CHOICES,
        default=MODEL_REGISTER_SCOPE_DEFAULT,
        help="Model scope",
    )
    parser.add_argument(
        "--project-id",
        default=None,
        help="Project identifier (required for project scope)",
    )
    parser.add_argument("--description", default=None, help="Model description")
    parser.add_argument(
        "--huggingface-id",
        default=None,
        help="HuggingFace repo ID (for reference)",
    )


def configure_run_files_parser(parser: argparse.ArgumentParser) -> None:
    """``--data`` and ``--download`` of the commands that run something."""
    parser.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="[DEST=]PATH",
        help="Local file or folder to send as input (repeatable). It goes where the "
        "workflow declares its input; with more than one, name it: images/=./scans. "
        "Needs an HTTPS gateway address. The command then waits for the run",
    )
    parser.add_argument(
        "--download",
        default=None,
        metavar="DIR",
        help="Wait for the run, then copy its output files into DIR",
    )


def configure_model_run_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", help="Name or id of a registered script model")
    configure_run_files_parser(parser)
    parser.add_argument(
        "--params",
        default=WORKFLOW_PARAMS_DEFAULT,
        help="JSON object with the parameters of the script",
    )
    parser.add_argument(
        "--bucket",
        default=None,
        help="Your bucket for input and output (default: your bucket 'm-runs')",
    )


def configure_model_list_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope",
        default=None,
        choices=MODEL_SCOPE_CHOICES,
        help="Filter by scope",
    )


def configure_model_download_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "repo_id",
        help="HuggingFace repository ID (e.g., intfloat/e5-base-v2)",
    )
    parser.add_argument(
        "--name", default=None, help="Local name (defaults to repo basename)"
    )
    parser.add_argument(
        "--scope",
        choices=MODEL_SCOPE_CHOICES,
        default=MODEL_DOWNLOAD_SCOPE_DEFAULT,
        help="Model scope",
    )
    parser.add_argument(
        "--project-id",
        default=None,
        help="Project identifier (required for project scope)",
    )


def configure_job_submit_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_type", choices=JOB_TYPE_CHOICES, help="Job type")
    parser.add_argument(
        "--spec", default=JOB_SPEC_DEFAULT, help="Job spec as JSON string"
    )
    parser.add_argument("--project", default=JOB_PROJECT_DEFAULT, help="Project ID")
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=JOB_MAX_ATTEMPTS_DEFAULT,
        help="Max retry attempts",
    )
    parser.add_argument(
        "--keep-alive",
        action="store_true",
        default=False,
        help=(
            "Keep backend Slurm/K8s endpoint running after task completes "
            "(for endpoint_provision; default: auto-release)"
        ),
    )
    parser.add_argument(
        "--partition",
        default=None,
        help="Override Slurm partition for this job (must be in site-configured candidates)",
    )
    parser.add_argument(
        "--node",
        default=None,
        help='Slurm nodelist hint (e.g. "ai-h200-brc-00"); passed as --nodelist to sbatch',
    )
    parser.add_argument(
        "--reservation",
        default=None,
        help='Slurm reservation ID (e.g. "demo_day_2026"); passed as --reservation to sbatch',
    )


def configure_job_cancel_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_id", help="Job ID to cancel")


def configure_job_status_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_id", help="Job ID to inspect")


def configure_job_receipt_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_id", help="Job ID whose stored receipt to inspect")
    parser.add_argument(
        "--manifest",
        action="store_true",
        default=False,
        help="Print the complete native result manifest as JSON",
    )
    parser.add_argument(
        "--download",
        metavar="DIR",
        default=None,
        help="Download object-store outputs from the receipt manifest into DIR",
    )


def configure_job_list_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", default=None, help="Filter by project ID")
    parser.add_argument(
        "--status",
        default=None,
        choices=JOB_STATUS_FILTER_CHOICES,
        help="Filter by job status",
    )
    parser.add_argument(
        "--type",
        dest="job_type",
        default=None,
        choices=JOB_TYPE_CHOICES,
        help="Filter by job type",
    )
    parser.add_argument("--limit", type=int, default=200, help="Maximum jobs to return")
    parser.add_argument(
        "--offset", type=int, default=0, help="Offset into the result set"
    )


def configure_endpoint_up_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Model name to provision")
    parser.add_argument(
        "--model-path", default=None, help="Explicit server-side model path"
    )
    parser.add_argument("--project", default=JOB_PROJECT_DEFAULT, help="Project ID")
    parser.add_argument(
        "--experience", default=None, help="Experience name used for endpoint defaults"
    )
    parser.add_argument(
        "--idle-ttl",
        default=None,
        help=(
            "Idle timeout before UMRS cleans up the endpoint "
            f"(default: {ENDPOINT_IDLE_TTL_DEFAULT}, overridable in experience JSON)"
        ),
    )
    parser.add_argument(
        "--tier",
        default="user",
        choices=("user", "project", "system"),
        help="Endpoint tier",
    )
    parser.add_argument("--gpu-count", type=int, default=1, help="GPU count")
    parser.add_argument(
        "--node-count",
        type=int,
        default=1,
        help="Number of Slurm nodes for multi-node pipeline parallelism (default: 1)",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=4096, help="vLLM max model length"
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=JOB_MAX_ATTEMPTS_DEFAULT,
        help="Max retry attempts",
    )
    parser.add_argument(
        "--spec",
        default=JOB_SPEC_DEFAULT,
        help="Additional endpoint spec as JSON string",
    )
    parser.add_argument(
        "--partition", default=None, help="Override Slurm partition for this endpoint"
    )
    parser.add_argument(
        "--node", default=None, help='Slurm nodelist hint (e.g. "ai-h200-brc-00")'
    )


def configure_endpoint_list_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", default=None, help="Filter by project ID")
    parser.add_argument(
        "--status",
        default=None,
        choices=JOB_STATUS_FILTER_CHOICES,
        help="Filter by durable job status",
    )
    parser.add_argument(
        "--limit", type=int, default=200, help="Maximum endpoints to return"
    )
    parser.add_argument(
        "--offset", type=int, default=0, help="Offset into the result set"
    )


def configure_endpoint_status_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_id", help="Endpoint provision job ID to inspect")


def configure_endpoint_stop_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job_id", help="Endpoint provision job ID to stop")


def configure_bucket_access_parser(parser: argparse.ArgumentParser) -> None:
    """Show or replace a bucket's ADR-080 access list."""
    parser.add_argument("bucket", help="Bucket name, e.g. <you>.<project>.<alias>")
    parser.add_argument(
        "--set",
        dest="access_set",
        action="append",
        default=None,
        metavar="SCOPE",
        help=(
            "Grant user:<id>, project:<id>, circle:<project>/<id>, or system; "
            "repeat for several scopes"
        ),
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Remove every access entry (owner only)",
    )


def configure_grant_parser(parser: argparse.ArgumentParser) -> None:
    """Share an asset through the version-pinned grant routes."""
    subparsers = parser.add_subparsers(dest="grant_action", required=True)

    create = subparsers.add_parser("create", help="Share an asset")
    create.add_argument("asset_kind", choices=GRANT_ASSET_KIND_CHOICES)
    create.add_argument("asset_id", help="Asset identifier")
    create.add_argument("grantee_kind", choices=GRANTEE_KIND_CHOICES)
    create.add_argument(
        "grantee_id", help="User, project, or project/circle identifier"
    )
    create.add_argument(
        "--version-pin",
        default=None,
        help="Share only this asset version (default: follow the current version)",
    )
    create.add_argument(
        "--expires-at",
        default=None,
        help="Optional expiry as an ISO-8601 timestamp",
    )

    list_parser = subparsers.add_parser("list", help="List grants on an asset")
    list_parser.add_argument("asset_kind", choices=GRANT_ASSET_KIND_CHOICES)
    list_parser.add_argument("asset_id", help="Asset identifier")

    subparsers.add_parser("mine", help="List grants received by the caller")

    revoke = subparsers.add_parser("revoke", help="Revoke a grant")
    revoke.add_argument("grant_id", help="Grant identifier")


def configure_quota_parser(parser: argparse.ArgumentParser) -> None:
    """Add the read-only ``quota show`` command."""
    quota_sub = parser.add_subparsers(dest="quota_action", required=True)
    quota_sub.add_parser("show", help="Show the caller's quota units (HTTPS)")


def configure_vision_parser(parser: argparse.ArgumentParser) -> None:
    """Add the HTTPS-only vision inference task commands."""
    vision_sub = parser.add_subparsers(dest="vision_action", required=True)

    submit = vision_sub.add_parser("submit", help="Submit an S3 image for inference")
    submit.add_argument("image_uri", help="S3 URI or project-scoped image key")
    submit.add_argument("--model", default=None, help="Vision endpoint model name")
    submit.add_argument(
        "--endpoint-id", default=None, help="Specific endpoint job identifier"
    )
    submit.add_argument("--adapter", default=None, help="Vision adapter name")
    submit.add_argument(
        "--config",
        dest="inference_config",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Inference config entry (repeatable; a JSON object is also accepted)",
    )
    submit.add_argument(
        "--config-json",
        default=None,
        help="Inference configuration as a JSON object",
    )
    submit.add_argument("--output-bucket", default=None, help="Output S3 bucket")
    submit.add_argument("--ttl-sec", type=int, default=None, help="Presigned URL TTL")

    for action in ("status", "get", "cancel"):
        task = vision_sub.add_parser(action, help=f"{action.title()} a vision task")
        task.add_argument("task_id", help="Vision inference task identifier")
        task.add_argument("--model", default=None, help="Vision endpoint model name")
        task.add_argument(
            "--endpoint-id", default=None, help="Specific endpoint job identifier"
        )


def configure_hpc_parser(parser: argparse.ArgumentParser) -> None:
    """The caller's own HPC account: read it, link and unlink projects."""
    hpc_sub = parser.add_subparsers(dest="hpc_action", required=True)
    hpc_sub.add_parser("show", help="Show your HPC account and project links")
    link = hpc_sub.add_parser("link", help="Link a project to your allocation")
    link.add_argument("project_id", metavar="PROJECT", help="Project identifier")
    link.add_argument(
        "--account",
        required=True,
        metavar="ALLOCATION",
        help="Allocation (Slurm account) the site lists for your login",
    )
    unlink = hpc_sub.add_parser("unlink", help="Remove the link of a project")
    unlink.add_argument("project_id", metavar="PROJECT", help="Project identifier")


_LONG_DURATION_RE = re.compile(
    r"(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)"
)


def _short_duration(text: str) -> str:
    """``"30 minutes"`` -> ``"30m"``: the long unit spellings this CLI has
    always taken, in the shared grammar's form."""
    match = _LONG_DURATION_RE.fullmatch(text)
    return f"{match.group(1)}{match.group(2)[0]}" if match else text


def parse_duration_seconds(raw: object, *, field_name: str = "duration") -> int:
    """A positive duration; the grammar is ``umrs_protocol.endpoint_policy``'s
    (seconds or ``<n>s|m|h|d``) plus the long unit spellings."""
    from umrs_protocol.endpoint_policy import parse_duration_seconds as parse_shared

    if isinstance(raw, bool):
        raise ValueError(f"{field_name} must be a positive duration")
    text = raw if isinstance(raw, int) else _short_duration(str(raw).strip().lower())
    if text == "":
        raise ValueError(f"{field_name} must not be empty")
    try:
        seconds = parse_shared(text)
    except ValueError:
        raise ValueError(
            f"Invalid {field_name}: {raw!r}. Use seconds or a suffix like 30m, 1h, or 2d."
        ) from None
    if seconds <= 0:
        raise ValueError(f"{field_name} must be positive")
    return seconds


def configure_workflow_run_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "workflow_name", help="Name of the registered workflow to execute"
    )
    parser.add_argument(
        "--bucket", default=None, help="Bucket alias to use as input data source"
    )
    parser.add_argument(
        "--params",
        default=WORKFLOW_PARAMS_DEFAULT,
        help="JSON string of additional parameters",
    )


def configure_workflow_list_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope",
        default=None,
        choices=WORKFLOW_SCOPE_CHOICES,
        help="Filter by scope",
    )
    parser.add_argument("--user", default=None, help="Filter by owner user ID")
    parser.add_argument(
        "--name", default=None, help="Filter by workflow name (substring match)"
    )


def configure_workflow_upload_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow upload`` — upload a workflow directory."""
    parser.add_argument(
        "path", help="Local directory containing workflow.json and step scripts"
    )
    parser.add_argument(
        "--name", default=None, help="Workflow name (defaults to directory basename)"
    )
    parser.add_argument(
        "--scope",
        default="user",
        choices=WORKFLOW_SCOPE_CHOICES,
        help="Workflow visibility scope (default: user)",
    )


def configure_workflow_status_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow status`` — show execution status."""
    parser.add_argument("execution_id", help="Execution ID to inspect")


def configure_workflow_manifest_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow manifest`` — read native result references."""
    parser.add_argument("execution_id", help="Execution ID whose manifest to read")
    parser.add_argument(
        "--limit", type=int, default=None, help="Maximum number of output references"
    )
    page = parser.add_mutually_exclusive_group()
    page.add_argument(
        "--cursor", default=None, help="Cursor returned by the previous manifest page"
    )
    page.add_argument(
        "--all",
        action="store_true",
        dest="all_pages",
        help="Read every output page (cannot be used with --cursor)",
    )
    parser.add_argument(
        "--download",
        default=None,
        metavar="DIR",
        help="Download every object-store output in the finished manifest into DIR",
    )


def configure_workflow_executions_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow executions`` — list workflow execution ids.

    Reads the in-process registry (executions submitted since UMRS start).
    Durable scheduler jobs are under ``umrs job list`` instead."""
    parser.add_argument(
        "--user",
        default=None,
        help="Owner filter (admins; regular users see their own scope)",
    )
    parser.add_argument(
        "--status",
        default=None,
        choices=("submitted", "running", "succeeded", "failed", "cancelled"),
        help="Filter by execution status",
    )
    parser.add_argument(
        "--project",
        "--project-id",
        dest="project_id",
        default=None,
        help=(
            "Caller project context — executions are only visible when this "
            "matches the execution's project (same rule as workflow status)"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Max executions shown, newest first (1–500, default 50)",
    )


def configure_workflow_results_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow results`` — fetch results."""
    parser.add_argument("execution_id", help="Execution ID to fetch results for")


def configure_workflow_cancel_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow cancel`` — cancel execution."""
    parser.add_argument("execution_id", help="Execution ID to cancel")


def configure_workflow_errors_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow errors`` — show error logs for failed Attempts."""
    parser.add_argument("execution_id", help="Execution ID to fetch error logs for")
    parser.add_argument(
        "--tail",
        type=int,
        default=50,
        help="Maximum number of error log lines to show (default: 50)",
    )


def configure_workflow_logs_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow logs`` — stream execution logs for a workflow run."""
    parser.add_argument("execution_id", help="Execution ID to stream logs for")
    parser.add_argument(
        "--tail",
        type=int,
        default=200,
        help="Maximum number of log lines to show (default: 200)",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        default=False,
        help="Follow log output until workflow reaches a terminal state",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds for --follow (default: 2.0)",
    )


def configure_workflow_visualize_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow visualize`` — render the workflow DAG."""
    parser.add_argument("name", help="Registered workflow name to visualize")
    parser.add_argument(
        "--format",
        default="ascii",
        choices=["ascii", "dot"],
        help="Output format: ascii (default) or dot (Graphviz)",
    )


def configure_workflow_validate_sandbox_parser(parser: argparse.ArgumentParser) -> None:
    """Parser for ``workflow validate-sandbox`` — validate Dockerfile sandbox."""
    parser.add_argument(
        "path", help="Local directory containing Dockerfile + workflow.json"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate syntax without building the image",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        default=False,
        help="Attempt a real container build (podman/docker) to verify the Dockerfile",
    )


def build_control_command_parser(
    *,
    prog: str = "umrs-control",
    add_help: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, add_help=add_help)
    subparsers = parser.add_subparsers(dest="action", required=True)

    ping = subparsers.add_parser("ping", add_help=add_help)
    configure_ping_parser(ping)

    status = subparsers.add_parser("status", add_help=add_help)
    configure_status_parser(status)

    maintenance = subparsers.add_parser("maintenance", add_help=add_help)
    configure_maintenance_parser(maintenance)

    model = subparsers.add_parser("model", add_help=add_help)
    model_subparsers = model.add_subparsers(dest="model_action", required=True)
    model_list = model_subparsers.add_parser("list", add_help=add_help)
    configure_model_list_parser(model_list)
    model_register = model_subparsers.add_parser("register", add_help=add_help)
    configure_model_register_parser(model_register)
    model_download = model_subparsers.add_parser("download", add_help=add_help)
    configure_model_download_parser(model_download)

    job = subparsers.add_parser("job", add_help=add_help)
    job_subparsers = job.add_subparsers(dest="job_action", required=True)
    job_submit = job_subparsers.add_parser("submit", add_help=add_help)
    configure_job_submit_parser(job_submit)
    job_cancel = job_subparsers.add_parser("cancel", add_help=add_help)
    configure_job_cancel_parser(job_cancel)
    job_status = job_subparsers.add_parser("status", add_help=add_help)
    configure_job_status_parser(job_status)
    job_receipt = job_subparsers.add_parser("receipt", add_help=add_help)
    configure_job_receipt_parser(job_receipt)
    job_list = job_subparsers.add_parser("list", add_help=add_help)
    configure_job_list_parser(job_list)

    endpoint = subparsers.add_parser("endpoint", add_help=add_help)
    endpoint_subparsers = endpoint.add_subparsers(dest="endpoint_action", required=True)
    endpoint_up = endpoint_subparsers.add_parser("up", add_help=add_help)
    configure_endpoint_up_parser(endpoint_up)
    endpoint_list = endpoint_subparsers.add_parser("list", add_help=add_help)
    configure_endpoint_list_parser(endpoint_list)
    endpoint_status = endpoint_subparsers.add_parser("status", add_help=add_help)
    configure_endpoint_status_parser(endpoint_status)
    endpoint_stop = endpoint_subparsers.add_parser("stop", add_help=add_help)
    configure_endpoint_stop_parser(endpoint_stop)

    workflow = subparsers.add_parser("workflow", add_help=add_help)
    workflow_subparsers = workflow.add_subparsers(dest="workflow_action", required=True)

    # workflow upload
    workflow_upload = workflow_subparsers.add_parser("upload", add_help=add_help)
    configure_workflow_upload_parser(workflow_upload)

    # workflow list
    workflow_list = workflow_subparsers.add_parser("list", add_help=add_help)
    configure_workflow_list_parser(workflow_list)

    # workflow run
    workflow_run = workflow_subparsers.add_parser("run", add_help=add_help)
    configure_workflow_run_parser(workflow_run)

    # workflow status
    workflow_status = workflow_subparsers.add_parser("status", add_help=add_help)
    configure_workflow_status_parser(workflow_status)

    # workflow manifest
    workflow_manifest = workflow_subparsers.add_parser("manifest", add_help=add_help)
    configure_workflow_manifest_parser(workflow_manifest)

    # workflow executions
    workflow_executions = workflow_subparsers.add_parser(
        "executions", add_help=add_help
    )
    configure_workflow_executions_parser(workflow_executions)

    # workflow results
    workflow_results = workflow_subparsers.add_parser("results", add_help=add_help)
    configure_workflow_results_parser(workflow_results)

    # workflow cancel
    workflow_cancel = workflow_subparsers.add_parser("cancel", add_help=add_help)
    configure_workflow_cancel_parser(workflow_cancel)

    # workflow errors
    workflow_errors = workflow_subparsers.add_parser("errors", add_help=add_help)
    configure_workflow_errors_parser(workflow_errors)

    # workflow logs
    workflow_logs = workflow_subparsers.add_parser("logs", add_help=add_help)
    configure_workflow_logs_parser(workflow_logs)

    # workflow visualize
    workflow_visualize = workflow_subparsers.add_parser("visualize", add_help=add_help)
    configure_workflow_visualize_parser(workflow_visualize)

    # workflow validate-sandbox
    workflow_validate = workflow_subparsers.add_parser(
        "validate-sandbox", add_help=add_help
    )
    configure_workflow_validate_sandbox_parser(workflow_validate)

    return parser


def parse_json_object_arg(raw: str, *, field_name: str) -> dict[str, object]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for {field_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must decode to a JSON object")
    return parsed


def _parse_vision_scalar(value: str) -> object:
    """Parse the scalar values accepted by ``r4 vision --config``."""
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def parse_vision_config(
    entries: list[str] | str | None, config_json: str | None
) -> dict[str, object]:
    """Combine the JSON and repeatable KEY=VALUE vision config options."""
    config = (
        parse_json_object_arg(config_json, field_name="config-json")
        if config_json
        else {}
    )
    if isinstance(entries, str):
        entries = [entries]
    for item in entries or []:
        if item.lstrip().startswith("{"):
            config.update(parse_json_object_arg(item, field_name="config"))
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --config value {item!r}; expected KEY=VALUE")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError("Invalid --config value: the key must not be empty")
        config[key] = _parse_vision_scalar(value)
    return config


def prepare_control_command_line(command_line: str) -> str:
    prepared = command_line
    for option_name in ("--params", "--spec"):
        prepared = _quote_braced_option(prepared, option_name)
    return prepared


def _quote_braced_option(command_line: str, option_name: str) -> str:
    start = 0
    while True:
        option_idx = command_line.find(option_name, start)
        if option_idx == -1:
            return command_line

        value_idx = option_idx + len(option_name)
        while value_idx < len(command_line) and command_line[value_idx].isspace():
            value_idx += 1
        if value_idx >= len(command_line):
            return command_line
        if command_line[value_idx] in ('"', "'"):
            start = value_idx + 1
            continue
        if command_line[value_idx] != "{":
            start = value_idx + 1
            continue

        depth = 0
        end_idx = value_idx
        while end_idx < len(command_line):
            char = command_line[end_idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end_idx += 1
                    break
            end_idx += 1

        if depth != 0:
            return command_line

        json_blob = command_line[value_idx:end_idx]
        quoted = json.dumps(json_blob)
        command_line = command_line[:value_idx] + quoted + command_line[end_idx:]
        start = value_idx + len(quoted)


def configure_admin_token_parser(
    parser: argparse.ArgumentParser,
    *,
    add_help: bool = False,
) -> None:
    """Add ``admin token {generate,list,revoke}`` subparsers."""
    token_sub = parser.add_subparsers(dest="token_action", required=True)

    gen_p = token_sub.add_parser(
        "generate", add_help=add_help, help="Generate a new admin token"
    )
    gen_p.add_argument("name", help="Token name (for identification)")
    gen_p.add_argument("--description", default="", help="Optional description")

    token_sub.add_parser("list", add_help=add_help, help="List existing admin tokens")

    rev_p = token_sub.add_parser(
        "revoke", add_help=add_help, help="Revoke an admin token by name"
    )
    rev_p.add_argument("name", help="Token name to revoke")


def configure_admin_user_parser(
    parser: argparse.ArgumentParser,
    *,
    add_help: bool = False,
) -> None:
    """Add ``admin user {add,list,remove}`` subparsers."""
    user_sub = parser.add_subparsers(dest="user_action", required=True)

    add_p = user_sub.add_parser(
        "add", add_help=add_help, help="Enroll a new user on the server"
    )
    add_p.add_argument("config_path", help="Path to the user config JSON file")

    user_sub.add_parser(
        "list", add_help=add_help, help="List enrolled users on the server"
    )

    rm_p = user_sub.add_parser(
        "remove",
        add_help=add_help,
        help="Remove an enrolled user (not yet implemented)",
    )
    rm_p.add_argument("username", help="Username to remove")


__all__ = [
    "ENDPOINT_IDLE_TTL_DEFAULT",
    "GRANTEE_KIND_CHOICES",
    "GRANT_ASSET_KIND_CHOICES",
    "JOB_MAX_ATTEMPTS_DEFAULT",
    "JOB_PROJECT_DEFAULT",
    "JOB_SPEC_DEFAULT",
    "JOB_TYPE_CHOICES",
    "MAINTENANCE_ACTIONS",
    "MODEL_DOWNLOAD_SCOPE_DEFAULT",
    "MODEL_REGISTER_SCOPE_DEFAULT",
    "MODEL_SCOPE_CHOICES",
    "MODEL_TYPE_CHOICES",
    "PING_TIMEOUT_MS_DEFAULT",
    "STATUS_CHOICES",
    "WORKFLOW_PARAMS_DEFAULT",
    "WORKFLOW_SCOPE_CHOICES",
    "build_control_command_parser",
    "configure_admin_token_parser",
    "configure_admin_user_parser",
    "configure_bucket_access_parser",
    "configure_endpoint_list_parser",
    "configure_endpoint_status_parser",
    "configure_endpoint_stop_parser",
    "configure_endpoint_up_parser",
    "configure_grant_parser",
    "configure_hpc_parser",
    "configure_job_cancel_parser",
    "configure_job_receipt_parser",
    "configure_job_submit_parser",
    "configure_maintenance_parser",
    "configure_model_download_parser",
    "configure_model_list_parser",
    "configure_model_register_parser",
    "configure_model_run_parser",
    "configure_ping_parser",
    "configure_quota_parser",
    "configure_run_files_parser",
    "configure_status_parser",
    "configure_vision_parser",
    "configure_workflow_cancel_parser",
    "configure_workflow_errors_parser",
    "configure_workflow_executions_parser",
    "configure_workflow_list_parser",
    "configure_workflow_logs_parser",
    "configure_workflow_manifest_parser",
    "configure_workflow_results_parser",
    "configure_workflow_run_parser",
    "configure_workflow_status_parser",
    "configure_workflow_upload_parser",
    "configure_workflow_validate_sandbox_parser",
    "configure_workflow_visualize_parser",
    "parse_duration_seconds",
    "parse_json_object_arg",
    "parse_vision_config",
    "prepare_control_command_line",
]
