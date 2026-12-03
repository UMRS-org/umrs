"""Audit policy refusals of workflow steps (ADR-088 W0, D-3).

This is deliberately not a ``StepExecutionError`` logger: only declared lane,
image and HPC-identity refusals call :func:`emit_step_refusal`. The stream gets
ids and stable reason codes only, never an image ref, source path or error text.
"""

from __future__ import annotations

import re

from umrs.audit.security_events import emit_security

LANE_UNAVAILABLE = "lane_unavailable"
IMAGE_NOT_ALLOWED = "image_not_allowed"
ENTRYPOINT_INVALID = "entrypoint_invalid"
LANE_NOT_GATED = "lane_not_gated"
OTHER = "other"

_HPC_REASONS = frozenset(
    {
        "mode_undeclared",
        "project_not_allowed",
        "not_enrolled",
        "allocation_not_linked",
        "lane_not_gated",
        "signature_required",
        "intent_invalid",
    }
)
HPC_REFUSAL_CODES = frozenset(f"hpcaccess.{reason}" for reason in _HPC_REASONS)
_TYPED_REASON = re.compile(r"hpcaccess\.([a-z_]+)")


def _reason_code(reason: str) -> str:
    """A stable code for an internal refusal string; never its free text."""
    if reason in _HPC_REASONS or reason in {
        LANE_UNAVAILABLE,
        IMAGE_NOT_ALLOWED,
        ENTRYPOINT_INVALID,
    }:
        return reason
    match = _TYPED_REASON.search(reason)
    if match and match.group(1) in _HPC_REASONS:
        return match.group(1)
    return OTHER


def emit_step_refusal(
    *,
    reason: str,
    stage: str,
    actor: str = "",
    project_id: str = "",
    execution_id: str = "",
    job_id: str = "",
    workflow_name: str = "",
    step: str = "",
) -> None:
    """Write one event; return values/exceptions never affect admission."""
    details = {
        "execution_id": execution_id,
        "job_id": job_id,
        "workflow_name": workflow_name,
        "step": step,
        "stage": stage,
        "reason": _reason_code(reason),
    }
    populated = {name: value for name, value in details.items() if value}
    emit_security("step.refused", actor=actor, project_id=project_id, **populated)
