"""A failed start remains diagnosable without holding its resources."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from umrs.orchestrator.base import EndpointInfo, JobInfo, JobStatus
from umrs.orchestrator.detection import BackendType
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.ports import PortAllocationConfig, RegistryLockAllocator
from umrs.orchestrator.readiness import ReadinessResult, ReadinessState
from umrs.orchestrator.service import OrchestrationService, ProvisionRequest


class _Backend:
    def __init__(self) -> None:
        self.config = SimpleNamespace(readiness_poll_interval_sec=1)
        self.submitted: list[str] = []
        self.cleaned: list[str] = []

    async def submit_job(self, **kwargs) -> JobInfo:
        del kwargs
        job_id = f"job-{len(self.submitted) + 1}"
        self.submitted.append(job_id)
        return JobInfo(job_id=job_id, status=JobStatus.PENDING)

    async def get_job_status_before_ready(self, job_id: str) -> JobInfo:
        if job_id == "job-1":
            return JobInfo(
                job_id=job_id,
                status=JobStatus.FAILED,
                error_message="model weights missing",
            )
        return JobInfo(
            job_id=job_id,
            status=JobStatus.RUNNING,
            endpoint=EndpointInfo(node="compute", litellm_port=12001),
        )

    async def cleanup(self, job_id: str, force: bool = False) -> bool:
        del force
        self.cleaned.append(job_id)
        return True


class _OnePort:
    def __init__(self) -> None:
        self.allocated = False

    def allocate(self, job_id: str, host: str) -> int | None:
        del job_id, host
        if self.allocated:
            return None
        self.allocated = True
        return 12001

    def release(self, port: int, host: str) -> bool:
        del port, host
        self.allocated = False
        return True


class _Readiness:
    config = SimpleNamespace(timeout_sec=60)

    async def wait_for_ready(self, **kwargs) -> ReadinessResult:
        return ReadinessResult(
            state=ReadinessState.READY,
            job_id=kwargs["job_id"],
            host=kwargs["host"],
            port=kwargs["port"],
            models=["model"],
        )


def _service() -> tuple[OrchestrationService, EndpointRegistry, _Backend, _OnePort]:
    registry = EndpointRegistry()
    backend = _Backend()
    ports = _OnePort()
    service = OrchestrationService(
        registry=registry,
        port_manager=ports,
        readiness_poller=_Readiness(),
        backend=backend,
    )
    service._backend_type = BackendType.SLURM
    return service, registry, backend, ports


def _assert_failed_row_is_unusable(
    registry: EndpointRegistry, backend: _Backend, ports: _OnePort
) -> None:
    failed = registry.get_by_job_id("job-1")
    assert failed is not None
    assert failed.status is EndpointStatus.FAILED
    assert failed.error_message is not None
    assert "model weights missing" in failed.error_message
    assert ports.allocated is False
    assert backend.cleaned == ["job-1"]
    assert registry.get("project", "model") is None
    assert registry.select_endpoint("project", "model") is None


def _assert_retry_succeeded(
    registry: EndpointRegistry, backend: _Backend, ports: _OnePort, result
) -> None:
    assert result.success is True
    assert result.job_id == "job-2"
    assert result.reused is False
    assert backend.submitted == ["job-1", "job-2"]
    assert ports.allocated is True
    assert registry.get_by_job_id("job-2").status is EndpointStatus.READY
    assert registry.get_by_job_id("job-1").status is EndpointStatus.FAILED


def test_failed_start_stays_readable_and_does_not_block_retry() -> None:
    async def run() -> None:
        service, registry, backend, ports = _service()
        request = ProvisionRequest("project", "model")

        first = await service.provision(request)

        assert first.success is False
        _assert_failed_row_is_unusable(registry, backend, ports)

        second = await service.provision(request)

        _assert_retry_succeeded(registry, backend, ports, second)

    asyncio.run(run())


def test_outer_provision_failure_marks_registered_row_failed(monkeypatch) -> None:
    service, registry, backend, ports = _service()

    def fail_after_registration(*_args, **_kwargs):
        raise RuntimeError("post-registration failure")

    monkeypatch.setattr(registry, "set_backend_job_id", fail_after_registration)

    result = asyncio.run(service.provision(ProvisionRequest("project", "model")))

    assert result.success is False
    failed = registry.get_by_job_id("job-1")
    assert failed is not None
    assert failed.status is EndpointStatus.FAILED
    assert failed.error_message == "post-registration failure"
    assert backend.cleaned == ["job-1"]
    assert ports.allocated is False


def test_failed_row_releases_registry_lock_port() -> None:
    registry = EndpointRegistry()
    registry.register(
        project_id="project",
        model="model",
        job_id="job-1",
        host="node",
        port=12001,
    )
    allocator = RegistryLockAllocator(
        PortAllocationConfig(min_port=12001, max_port=12001, strategy="registry_lock")
    )
    allocator._get_registry = lambda: registry

    assert allocator.is_allocated(12001, "node") is True
    assert allocator.allocate("job-active", "node") is None
    registry.mark_failed("job-1", "model weights missing")
    assert allocator.release(12001, "node") is True
    assert allocator.is_allocated(12001, "node") is False
    assert allocator.allocate("job-2", "node") == 12001
