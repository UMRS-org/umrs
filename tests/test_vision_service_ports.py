"""A vision service and the LiteLLM proxy beside it need two ports.

One nginx container publishes both. With the same number for both, podman
refuses the second publish ("rootlessport conflict with ID 1") and the job
ends before the model loads, so no stand-alone vision endpoint could start.
"""

import asyncio
import subprocess
from pathlib import Path

from test_co_serve_lifecycle import _service
from umrs.api.endpoints import _metadata_profiles_and_plan
from umrs.orchestrator.base import EndpointInfo
from umrs.orchestrator.service import ProvisionRequest

WRAPPER = (
    Path(__file__).parents[1] / "src/umrs/mini-rivault-llm/serve-model.slurm"
).read_text()


def _report_the_service_port(monkeypatch, backend) -> None:
    """Answer like the Slurm backends: the service's port when it has its own."""
    submit = backend.submit_job

    async def submit_job(*, env, **kwargs):
        job = await submit(env=env, **kwargs)
        port = int(env.get("RIVAULT_SERVICE_PORT") or env["LITELLM_PORT"])
        job.endpoint = EndpointInfo(node="gb10-01", litellm_port=port)
        return job

    monkeypatch.setattr(backend, "submit_job", submit_job)


async def _provision(monkeypatch, metadata):
    service, backend = _service()
    _report_the_service_port(monkeypatch, backend)
    monkeypatch.setattr(service, "_determine_target_host", lambda: "gb10-01")

    async def finalize_later(**_kwargs):
        return None

    monkeypatch.setattr(service, "_finalize_provision", finalize_later)
    result = await service.provision(
        ProvisionRequest(
            project_id="default",
            model="sam3.1",
            ttl_sec=0,
            prefer_warm=False,
            wait_for_ready=False,
            metadata=metadata,
        )
    )
    assert result.success
    await asyncio.sleep(0)
    return backend.env, service.registry.list_all()


async def test_a_vision_service_and_its_proxy_get_two_ports(monkeypatch):
    env, rows = await _provision(
        monkeypatch, {"service_kind": "bentoml_vision", "serving_backend": "bentoml"}
    )
    assert env["BENTOML_VISION_DOCKER_PORT"] != env["LITELLM_PORT"]
    # The front calls the vision service, on the port it allocated.
    assert [str(row.port) for row in rows] == [env["BENTOML_VISION_DOCKER_PORT"]]
    assert env["RIVAULT_SERVICE_PORT"] == env["BENTOML_VISION_DOCKER_PORT"]


async def test_a_text_model_keeps_its_port(monkeypatch):
    env, rows = await _provision(monkeypatch, {})
    assert env["LITELLM_PORT"] == str(rows[0].port)
    assert "RIVAULT_SERVICE_PORT" not in env


def _published_port(**env: str) -> str:
    (line,) = [x for x in WRAPPER.splitlines() if 'echo "RIVAULT_LITELLM_PORT=' in x]
    done = subprocess.run(
        ["bash", "-c", line], env=env, capture_output=True, text=True, check=True
    )
    return done.stdout.strip().partition("=")[2]


def test_the_info_file_names_the_port_the_front_calls():
    proxy = {"NGINX_LITELLM_DOCKER_PORT": "13640"}
    assert _published_port(**proxy) == "13640"
    assert _published_port(**proxy, RIVAULT_SERVICE_PORT="12640") == "12640"


def _job_profiles(launch_profiles: list[str]) -> str | None:
    env: dict[str, str] = {}
    _metadata_profiles_and_plan({}, launch_profiles, env, None)
    return env.get("RIVAULT_PROFILES")


def test_a_vision_job_names_its_whole_profile_set():
    """The wrapper adds to a default set that holds vLLM, unless told the set."""
    assert _job_profiles(["harness", "vision-bentoml"]) == "harness vision-bentoml"
    assert _job_profiles(["harness", "vllm", "vision-bentoml"]) is None
    assert _job_profiles(["harness", "vllm"]) is None
