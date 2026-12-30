"""Gateway-facing vision inference API.

UMRS owns endpoint discovery, presigned URL creation, and BentoML request
forwarding so external clients never receive presigned URLs directly.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
)
from pydantic import BaseModel, Field

from umrs.api import vision_durable
from umrs.api.files import _header_str, validate_key
from umrs.orchestrator.endpoint_access import is_owner_base
from umrs.orchestrator.endpoint_registry import (
    EndpointRegistry,
    EndpointStatus,
    RegisteredEndpoint,
    get_registry,
)
from umrs.orchestrator.registry_route import (
    RegistryRouteRefused,
    resolve_registry_endpoint,
)
from umrs.shared.endpoint_locality import SOURCE_CLASS_REFUSED
from umrs.shared.storage.s3_config import S3Config, get_s3_config
from umrs.shared.storage.s3_presign import (
    generate_presigned_get,
    generate_presigned_put,
)
from umrs.vision_service.output_specs import describe_output_artifacts

from ._verified_headers import CallerIdentity, get_verified_caller
from .typed_errors import PlatformError, raise_typed

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/umrs/vision", tags=["vision"])


def get_vision_caller(
    x_user_id: str | None = Header(None),
    x_verified_project_id: str | None = Header(None),
    x_verified_is_admin: str | None = Header(None),
    x_verified_hmac: str | None = Header(None),
    x_project_id: str | None = Header(None),
) -> CallerIdentity:
    """The signed caller; a raw header that names another project is refused."""
    caller = get_verified_caller(
        x_user_id, x_verified_project_id, x_verified_is_admin, x_verified_hmac
    )
    requested = _header_str(x_project_id)
    if requested and requested != caller.project_id:
        raise_typed(
            PlatformError.verified(
                "forbidden",
                f"project_id '{requested}' is outside the caller's verified project",
            )
        )
    return caller


class VisionInferSubmitRequest(BaseModel):
    """Submit a BentoML vision inference task through UMRS."""

    image_uri: str = Field(
        ..., description="S3 URI or project-scoped object key for the input image"
    )
    model: str | None = Field(None, description="Endpoint model name to use")
    endpoint_id: str | None = Field(None, description="Specific endpoint job_id to use")
    adapter: str | None = Field(None, description="BentoML vision adapter name")
    model_type: str | None = Field(
        None, description="Alias for adapter, matching BentoML payload naming"
    )
    inference_config: dict[str, Any] = Field(default_factory=dict)
    output_bucket: str | None = None
    output_artifacts: dict[str, str] | None = Field(
        None,
        description="Optional output object keys mapped to content types for custom adapters",
    )
    ttl_sec: int | None = Field(
        None, ge=60, le=86400, description="Presigned URL TTL for internal BentoML use"
    )


class VisionOutputArtifact(BaseModel):
    """Output artifact planned for a vision task."""

    bucket: str
    key: str
    uri: str
    content_type: str


class VisionSubmitResponse(BaseModel):
    """Submission response with endpoint and output metadata."""

    endpoint_id: str
    endpoint_model: str
    adapter: str
    task: dict[str, Any]
    outputs: list[VisionOutputArtifact] = Field(default_factory=list)
    # WP-09 (ADR-044): durable attribution row for this call — additive.
    job_id: str | None = None


def _parse_s3_uri(image_uri: str, project_id: str, config: S3Config) -> tuple[str, str]:
    if image_uri.startswith("s3://"):
        path = image_uri[5:]
        parts = path.split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise_typed(
                PlatformError.vision("bad_request", "Invalid image_uri S3 format")
            )
        bucket, key = parts
    else:
        bucket, key = config.bucket, image_uri
    return bucket, validate_key(key, project_id)


def _has_project_access(endpoint: RegisteredEndpoint, project_id: str) -> bool:
    owner_type = str(
        endpoint.metadata.get("owner_type") or endpoint.metadata.get("tier") or ""
    )
    if owner_type == "system":
        return True
    # ADR-122 D-5: this route carries no caller, so an owner-base row of the
    # project is not reachable here (fail closed).
    return endpoint.project_id == project_id and not is_owner_base(endpoint)


def _is_vision_endpoint(endpoint: RegisteredEndpoint) -> bool:
    metadata = endpoint.metadata
    return (
        metadata.get("model_type") == "vision"
        or metadata.get("service_kind") == "bentoml_vision"
        or metadata.get("serving_backend") == "bentoml"
    )


def _named_candidate(
    registry: EndpointRegistry, project_id: str, endpoint_id: str
) -> list[RegisteredEndpoint]:
    endpoint = registry.get_by_job_id(endpoint_id)
    if endpoint and endpoint.is_usable and _has_project_access(endpoint, project_id):
        return [endpoint]
    return []


def _vision_candidates(
    registry: EndpointRegistry,
    project_id: str,
    endpoint_id: str | None,
    model: str | None,
) -> list[RegisteredEndpoint]:
    """The usable vision rows the project may reach (UNGATED), its own first;
    the one named row when ``endpoint_id`` is given."""
    if endpoint_id:
        return _named_candidate(registry, project_id, endpoint_id)
    statuses = [EndpointStatus.READY, EndpointStatus.DEGRADED]
    matches = [
        endpoint
        for endpoint in registry.list_all(status_filter=statuses)
        if _has_project_access(endpoint, project_id)
        and _is_vision_endpoint(endpoint)
        and (model is None or endpoint.model == model)
    ]
    matches.sort(key=lambda ep: 0 if ep.project_id == project_id else 1)
    return matches


def _resolve_endpoint(
    registry: EndpointRegistry,
    project_id: str,
    *,
    endpoint_id: str | None = None,
    model: str | None = None,
) -> RegisteredEndpoint:
    """The vision row for this call, through the one gated resolver (gap
    D-63, 2026-12-24): a sensitive project is refused a public passthrough
    row by name (``source_class_refused``), also when it names the row."""
    target = endpoint_id or model or "vision"
    candidates = _vision_candidates(registry, project_id, endpoint_id, model)
    try:
        endpoint = resolve_registry_endpoint(project_id, role="any", rows=candidates)
    except RegistryRouteRefused as exc:
        if exc.reason != SOURCE_CLASS_REFUSED:  # unreadable class: 503, try again
            raise_typed(PlatformError.llm("unavailable", str(exc)), cause=exc)
        raise_typed(PlatformError.vision("not_found", str(exc)), cause=exc)
    if endpoint is None:
        separator = ": " if endpoint_id else " for "
        raise_typed(
            PlatformError.vision(
                "not_found", f"No ready vision endpoint{separator}{target}"
            ),
        )
    return endpoint


def _adapter_name(
    request: VisionInferSubmitRequest, endpoint: RegisteredEndpoint
) -> str:
    adapter = (
        request.adapter
        or request.model_type
        or endpoint.metadata.get("vision_adapter")
        or endpoint.model
    )
    return str(adapter)


def _endpoint_base_url(endpoint: RegisteredEndpoint) -> str:
    base_url = str(endpoint.metadata.get("service_url") or endpoint.litellm_url).rstrip(
        "/"
    )
    invoke_base_path = endpoint.metadata.get("invoke_base_path")
    if invoke_base_path:
        return f"{base_url}/{str(invoke_base_path).strip('/')}"
    return base_url


def _resolve_output_artifacts(
    request: VisionInferSubmitRequest,
    *,
    adapter: str,
    input_key: str,
    project_id: str,
    output_bucket: str,
    config: S3Config,
) -> tuple[dict[str, str], list[VisionOutputArtifact]]:
    raw_outputs = request.output_artifacts or describe_output_artifacts(
        adapter,
        input_key,
        request.inference_config,
    )
    presigned_urls: dict[str, str] = {}
    artifacts: list[VisionOutputArtifact] = []
    if not raw_outputs:
        return presigned_urls, artifacts

    ttl_sec = min(request.ttl_sec or config.default_ttl, config.max_ttl)
    s3_client = config.get_client()
    for raw_key, content_type in raw_outputs.items():
        key = validate_key(raw_key, project_id)
        media_type = content_type or "application/octet-stream"
        presigned_urls[key] = generate_presigned_put(
            s3_client,
            output_bucket,
            key,
            content_type=media_type,
            ttl=ttl_sec,
            use_external_endpoint=False,
        )
        artifacts.append(
            VisionOutputArtifact(
                bucket=output_bucket,
                key=key,
                uri=f"s3://{output_bucket}/{key}",
                content_type=media_type,
            )
        )
    return presigned_urls, artifacts


async def _request_endpoint(
    endpoint: RegisteredEndpoint,
    method: str,
    path: str,
    *,
    json_payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> httpx.Response:
    url = f"{_endpoint_base_url(endpoint)}{path}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=10.0)) as client:
        response = await client.request(method, url, json=json_payload, params=params)
    if response.status_code >= 400:
        raise HTTPException(status_code=response.status_code, detail=response.text)
    return response


def _response_from_downstream(response: httpx.Response) -> Response:
    content_type = response.headers.get("content-type", "application/octet-stream")
    return Response(
        content=response.content,
        status_code=response.status_code,
        media_type=content_type,
    )


@router.post("/infer/submit", response_model=VisionSubmitResponse)
async def submit_inference(
    request: VisionInferSubmitRequest,
    http_request: Request,
    caller: CallerIdentity = Depends(get_vision_caller),
    registry: EndpointRegistry = Depends(get_registry),
    config: S3Config = Depends(get_s3_config),
) -> VisionSubmitResponse:
    project_id = caller.project_id
    endpoint = _resolve_endpoint(
        registry,
        project_id,
        endpoint_id=request.endpoint_id,
        model=request.model,
    )
    durable_store = vision_durable.store_for(http_request)
    durable_job, durable_attempt = None, None
    adapter = _adapter_name(request, endpoint)
    input_bucket, input_key = _parse_s3_uri(request.image_uri, project_id, config)
    ttl_sec = min(request.ttl_sec or config.default_ttl, config.max_ttl)
    s3_client = config.get_client()
    input_url = generate_presigned_get(
        s3_client,
        input_bucket,
        input_key,
        ttl=ttl_sec,
        use_external_endpoint=False,
    )
    output_bucket = request.output_bucket or input_bucket
    output_urls, outputs = _resolve_output_artifacts(
        request,
        adapter=adapter,
        input_key=input_key,
        project_id=project_id,
        output_bucket=output_bucket,
        config=config,
    )

    payload = {
        "model_type": adapter,
        "inference_config": request.inference_config,
        "image_url": f"s3://{input_bucket}/{input_key}",
        "output_bucket": output_bucket,
        "presigned_input_url": input_url,
        "presigned_output_urls": output_urls,
    }
    durable_job, durable_attempt = vision_durable.admit(
        durable_store,
        project_id=project_id,
        user_id=caller.user_id,
        spec={
            "endpoint_job_id": endpoint.job_id,
            "endpoint_model": endpoint.model,
            "adapter": adapter,
            "input": f"s3://{input_bucket}/{input_key}",
            "output_bucket": output_bucket,
        },
    )
    try:
        response = await _request_endpoint(
            endpoint, "POST", "/infer/submit", json_payload=payload
        )
    except Exception as exc:
        vision_durable.terminal(
            durable_store, durable_attempt, "failed", reason=str(exc)
        )
        raise
    try:
        task = response.json()
    except ValueError:
        task = {"raw": response.text}
    if response.status_code >= 400:
        vision_durable.terminal(
            durable_store,
            durable_attempt,
            "failed",
            reason=f"http {response.status_code}",
        )

    registry.mark_used(endpoint.job_id)
    return VisionSubmitResponse(
        endpoint_id=endpoint.job_id,
        endpoint_model=endpoint.model,
        adapter=adapter,
        task=task,
        outputs=outputs,
        job_id=durable_job,
    )


@router.get("/infer/status")
async def get_inference_status(
    http_request: Request,
    task_id: str = Query(...),
    model: str | None = Query(None),
    endpoint_id: str | None = Query(None),
    job_id: str | None = Query(None),
    caller: CallerIdentity = Depends(get_vision_caller),
    registry: EndpointRegistry = Depends(get_registry),
) -> Response:
    project_id = caller.project_id
    endpoint = _resolve_endpoint(
        registry, project_id, endpoint_id=endpoint_id, model=model
    )
    response = await _request_endpoint(
        endpoint, "GET", "/infer/status", params={"task_id": task_id}
    )
    if 200 <= response.status_code < 300:
        _record_status_transition(http_request, job_id, response, project_id)
    return _response_from_downstream(response)


def _record_status_transition(
    http_request: Request,
    job_id: str | None,
    response: httpx.Response,
    project_id: str,
) -> None:
    """WP-09: best-effort attempt-terminal transition on a terminal poll
    (the caller's own vision jobs only)."""
    store = vision_durable.store_for(http_request)
    job_id = vision_durable.owned_job_id(store, job_id, project_id)
    if job_id is None:
        return
    try:
        job = store.get_job(job_id)
        attempt_id = job.active_attempt_id
    except Exception:  # noqa: BLE001
        attempt_id = None
    if attempt_id is None:
        return
    state = ""
    try:
        state = str(response.json().get("status") or "").lower()
    except ValueError:
        return
    if state in ("completed", "success", "done", "succeeded"):
        vision_durable.terminal(store, attempt_id, "succeeded")
    elif state in ("failed", "error"):
        vision_durable.terminal(
            store, attempt_id, "failed", reason=f"downstream status {state}"
        )
    elif state in ("cancelled", "canceled"):
        vision_durable.cancel(store, job_id, reason="downstream_cancelled")


@router.get("/infer/get")
async def get_inference_result(
    task_id: str = Query(...),
    model: str | None = Query(None),
    endpoint_id: str | None = Query(None),
    caller: CallerIdentity = Depends(get_vision_caller),
    registry: EndpointRegistry = Depends(get_registry),
) -> Response:
    project_id = caller.project_id
    endpoint = _resolve_endpoint(
        registry, project_id, endpoint_id=endpoint_id, model=model
    )
    response = await _request_endpoint(
        endpoint, "GET", "/infer/get", params={"task_id": task_id}
    )
    registry.mark_used(endpoint.job_id)
    return _response_from_downstream(response)


@router.post("/infer/cancel")
async def cancel_inference(
    http_request: Request,
    task_id: str = Query(...),
    model: str | None = Query(None),
    endpoint_id: str | None = Query(None),
    job_id: str | None = Query(None),
    caller: CallerIdentity = Depends(get_vision_caller),
    registry: EndpointRegistry = Depends(get_registry),
) -> Response:
    project_id = caller.project_id
    endpoint = _resolve_endpoint(
        registry, project_id, endpoint_id=endpoint_id, model=model
    )
    response = await _request_endpoint(
        endpoint, "POST", "/infer/cancel", params={"task_id": task_id}
    )
    if 200 <= response.status_code < 300:
        store = vision_durable.store_for(http_request)
        vision_durable.cancel(
            store,
            vision_durable.owned_job_id(store, job_id, project_id),
            reason="user_cancelled",
        )
    return _response_from_downstream(response)
