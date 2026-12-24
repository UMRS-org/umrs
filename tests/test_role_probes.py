"""D-67 role probes: a server that lists its model but answers its role wrongly
is degraded with a named reason, and a bad fixture never passes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml
from pydantic import ValidationError
from umrs.api import endpoints, llm
from umrs.api.endpoints import ProvisionRequest, _resolve_readiness_probe_mode
from umrs.orchestrator import readiness, role_probes
from umrs.orchestrator.endpoint_registry import EndpointRegistry, EndpointStatus
from umrs.orchestrator.janitor import Janitor, JanitorConfig
from umrs.orchestrator.readiness import ReadinessConfig, ReadinessPoller, ReadinessState

ROOT = Path(__file__).resolve().parents[1]
MODEL = "example-model"

EMBEDDING = {
    "models": [MODEL],
    "dimension": 3,
    "items": [
        {"text": "one", "vector": [1.0, 0.0, 0.0]},
        {"text": "two", "vector": [0.0, 1, 0.0]},
    ],
}
RERANK = {
    "models": [MODEL],
    "query": "q",
    "documents": ["bad", "best", "good"],
    "order": [1, 2, 0],
}
OCR = {"models": [MODEL], "image": "page.png", "text": "Sample  page 1", "max_cer": 0.1}
FIXTURES = {"embedding": EMBEDDING, "rerank": RERANK, "ocr": OCR}


def _tool_answer(name="report_status", arguments='{"status": "ready"}'):
    call = {"type": "function", "function": {"name": name, "arguments": arguments}}
    return {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}


def _tool_answers(*answers):
    calls = [a["choices"][0]["message"]["tool_calls"][0] for a in answers]
    return {"choices": [{"message": {"content": None, "tool_calls": calls}}]}


def _vectors(*vectors):
    return {"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}


def _scores(*scores):
    return {"results": [{"index": i, "relevance_score": s} for i, s in enumerate(scores)]}


def _text(content):
    return {"choices": [{"message": {"content": content}}]}


GOOD = {
    "chat_tool_call": _tool_answer(),
    "embedding": _vectors([2.0, 0.0, 0.0], [0.0, 3.0, 0.01]),
    "rerank": _scores(0.1, 0.9, 0.5),
    "ocr": _text("Sample page\n1"),
}
PATHS = {
    "chat_tool_call": "/v1/chat/completions",
    "embedding": "/v1/embeddings",
    "rerank": "/v1/rerank",
    "ocr": "/v1/chat/completions",
}


@pytest.fixture
def fixture_dir(tmp_path):
    for kind, entry in FIXTURES.items():
        _write(tmp_path, kind, entry)
    (tmp_path / "page.png").write_bytes(b"\x89PNG page")
    return tmp_path


def _write(directory, kind, *entries):
    (directory / f"{kind}.json").write_text(json.dumps({"fixtures": list(entries)}))


def _poller(reply, directory, seen=None, **config) -> ReadinessPoller:
    """A poller against a server that lists MODEL and answers with ``reply``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": MODEL}]})
        if seen is not None:
            seen.append(request)
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    settings = {"role_fixture_dir": str(directory), "auth_token": "test-token", **config}
    poller = ReadinessPoller(ReadinessConfig(**settings))
    poller._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return poller


async def _check(kind, reply, directory, **options):
    poller = _poller(reply, directory, **options)
    return await poller.check_ready_detail("node-1", 1, probe_model=MODEL, probe_kind=kind)


def _assert_degraded(result, kind, reason):
    ok, degraded, models, error = result
    assert (ok, degraded, models) == (False, True, [MODEL])
    assert error.startswith(f"{kind} probe: {reason}: ")
    assert len(error) <= 240


@pytest.mark.parametrize("kind", GOOD)
async def test_a_right_answer_is_ready(kind, fixture_dir):
    seen: list[httpx.Request] = []
    result = await _check(kind, GOOD[kind], fixture_dir, seen=seen)
    assert result == (True, False, [MODEL], "")
    assert [request.url.path for request in seen] == [PATHS[kind]]
    assert seen[0].headers["authorization"] == "Bearer test-token"
    assert json.loads(seen[0].content)["model"] == MODEL


async def test_the_requests_carry_what_the_role_needs(fixture_dir):
    seen: list[httpx.Request] = []
    for kind in GOOD:
        await _check(kind, GOOD[kind], fixture_dir, seen=seen)
    chat, embedding, rerank, ocr = (json.loads(r.content) for r in seen)
    assert chat["tool_choice"] == "required" and len(chat["tools"]) == 1
    assert embedding["input"] == ["one", "two"]
    assert rerank["documents"] == RERANK["documents"]
    image = ocr["messages"][0]["content"][1]["image_url"]["url"]
    assert image == "data:image/png;base64,iVBORyBwYWdl"


@pytest.mark.parametrize(
    ("kind", "reply", "reason"),
    [
        ("chat_tool_call", _text("ready"), "no_tool_call"),
        ("chat_tool_call", {"choices": []}, "malformed_answer"),
        ("chat_tool_call", _tool_answer(name="other"), "wrong_tool"),
        ("chat_tool_call", _tool_answer(arguments='{"status": '), "bad_tool_arguments"),
        ("chat_tool_call", _tool_answer(arguments="{}"), "bad_tool_arguments"),
        ("chat_tool_call", _tool_answer(arguments={"status": "ready"}), "malformed_answer"),
        (
            "chat_tool_call",
            _tool_answers(_tool_answer(), _tool_answer("zzz", "{bad")),
            "wrong_tool",
        ),
        (
            "chat_tool_call",
            _tool_answers(_tool_answer(), _tool_answer(arguments="{bad")),
            "bad_tool_arguments",
        ),
        ("embedding", _vectors([1.0, 0.0], [0.0, 1.0]), "wrong_dimension"),
        ("embedding", _vectors([1.0, 0.05, 0.0], [0.0, 1.0, 0.0]), "wrong_vector"),
        ("embedding", _vectors([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), "wrong_vector"),
        ("embedding", _vectors([1e308] * 3, [0.0, 1.0, 0.0]), "wrong_vector"),
        ("embedding", _vectors([1.0, 0.0, 0.0]), "malformed_answer"),
        ("embedding", _vectors(["x"], [0.0]), "malformed_answer"),
        ("rerank", _scores(0.9, 0.5, 0.1), "wrong_order"),
        ("rerank", _scores(0.5, 0.5, 0.5), "tied_scores"),
        ("rerank", _scores(0.1, 0.9), "wrong_order"),
        ("rerank", {"results": None}, "malformed_answer"),
        ("ocr", _text("Sample stage 7"), "too_many_errors"),
        ("ocr", _text(None), "too_many_errors"),
        ("ocr", _text("Sample page 1 " * 5000), "too_many_errors"),
        ("rerank", httpx.Response(500, text="boom"), "bad_status"),
        ("rerank", httpx.Response(200, text="<html>"), "malformed_answer"),
        ("rerank", httpx.Response(200, text="[" * 100000), "malformed_answer"),
    ],
)
async def test_a_wrong_answer_is_degraded_with_its_reason(kind, reply, reason, fixture_dir):
    _assert_degraded(await _check(kind, reply, fixture_dir), kind, reason)


async def test_an_oversized_answer_is_not_read_to_the_end(fixture_dir, monkeypatch):
    monkeypatch.setattr(role_probes, "MAX_ANSWER_BYTES", 1000)
    sent = []

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            while len(sent) < 100:
                sent.append(1)
                yield b" " * 400

    reply = httpx.Response(200, stream=Endless())
    _assert_degraded(await _check("rerank", reply, fixture_dir), "rerank", "answer_too_large")
    assert len(sent) == 3


async def test_a_dripping_answer_ends_at_the_time_limit(fixture_dir):
    class Drip(httpx.AsyncByteStream):
        async def __aiter__(self):
            while True:
                await asyncio.sleep(0.01)
                yield b" "

    reply = httpx.Response(200, stream=Drip())
    check = _check("rerank", reply, fixture_dir, probe_read_timeout_sec=0.1)
    _assert_degraded(await asyncio.wait_for(check, 10), "rerank", "timed_out")


@pytest.mark.parametrize("kind", FIXTURES)
async def test_a_missing_fixture_never_passes(kind, fixture_dir):
    unset = await _check(kind, GOOD[kind], "", seen=(seen := []))
    _assert_degraded(unset, kind, "fixture_missing")
    assert role_probes.FIXTURE_DIR_ENV in unset[3]
    _write(fixture_dir, kind, {**FIXTURES[kind], "models": ["another"]})
    _assert_degraded(await _check(kind, GOOD[kind], fixture_dir), kind, "fixture_missing")
    (fixture_dir / f"{kind}.json").unlink()
    _assert_degraded(await _check(kind, GOOD[kind], fixture_dir), kind, "fixture_missing")
    assert seen == []


@pytest.mark.parametrize(
    ("kind", "change"),
    [
        ("embedding", {"dimension": 4}),
        ("embedding", {"items": []}),
        ("embedding", {"items": [{"text": "one", "vector": [0.0, 0.0, 0.0]}]}),
        ("embedding", {"items": [{"text": "one", "vector": [float("nan"), 1.0, 0.0]}]}),
        ("rerank", {"order": [0, 1, 2]}),
        ("rerank", {"order": [1, 2]}),
        ("rerank", {"order": [1, 1, 0]}),
        ("ocr", {"max_cer": 1.0}),
        ("ocr", {"image": "../page.png"}),
        ("ocr", {"image": "page.svg"}),
        ("ocr", {"text": "  "}),
        ("ocr", {"max_error": 0.1}),
    ],
)
async def test_a_malformed_fixture_never_passes(kind, change, fixture_dir):
    _write(fixture_dir, kind, {**FIXTURES[kind], **change})
    _assert_degraded(await _check(kind, GOOD[kind], fixture_dir), kind, "fixture_malformed")


@pytest.mark.parametrize("text", ["", "{", "[]", '{"fixtures": [{}]}', '{"fixtures": 1}'])
async def test_a_file_of_another_shape_never_passes(text, fixture_dir):
    (fixture_dir / "rerank.json").write_text(text)
    result = await _check("rerank", GOOD["rerank"], fixture_dir)
    _assert_degraded(result, "rerank", "fixture_malformed")


async def test_two_entries_for_one_model_never_pass(fixture_dir):
    _write(fixture_dir, "rerank", RERANK, RERANK)
    result = await _check("rerank", GOOD["rerank"], fixture_dir)
    _assert_degraded(result, "rerank", "fixture_malformed")


async def test_a_missing_page_image_never_passes(fixture_dir):
    (fixture_dir / "page.png").unlink()
    _assert_degraded(await _check("ocr", GOOD["ocr"], fixture_dir), "ocr", "fixture_missing")


async def test_the_reason_survives_the_readiness_timeout(fixture_dir):
    poller = _poller(_text("no"), fixture_dir, timeout_sec=1, initial_delay_sec=0.2)
    result = await poller.wait_for_ready(
        "job-1", "node-1", 1, probe_model=MODEL, probe_kind="chat_tool_call"
    )
    assert result.state is ReadinessState.TIMEOUT
    assert "chat_tool_call probe: no_tool_call" in result.error


def test_the_fixture_directory_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(role_probes.FIXTURE_DIR_ENV, "/fixtures")
    assert ReadinessConfig.from_env().role_fixture_dir == "/fixtures"


@pytest.mark.parametrize("kind", [*GOOD, "models", "chat", "http", "bentoml"])
def test_a_request_may_name_the_kind(kind):
    request = ProvisionRequest(model=MODEL, project_id="p", readiness_probe=kind)
    assert request.readiness_probe == kind


def test_an_unknown_kind_is_still_refused():
    with pytest.raises(ValidationError, match="chat_tool_call"):
        ProvisionRequest(model=MODEL, project_id="p", readiness_probe="tool_call")


@pytest.mark.parametrize("model_type", ["llm", "embedding", "reranker", "ocr"])
def test_role_probes_are_never_a_default(model_type):
    entry = {"model_type": model_type}
    kind = _resolve_readiness_probe_mode(MODEL, entry, serving_backend="vllm")
    assert kind not in role_probes.ROLE_PROBES


def test_the_documented_examples_are_valid():
    guide = (ROOT / "doc/admin_guide.md").read_text()
    section = guide.split("### Role probes before READY")[1].split("\n### ")[0]
    blocks = re.findall(r"```json\n(.*?)```", section, flags=re.DOTALL)
    kinds = [role_probes.EmbeddingFixture, role_probes.RerankFixture, role_probes.OcrFixture]
    for kind, block in zip(kinds, blocks, strict=True):
        kind.model_validate(json.loads(block)["fixtures"][0])


def _registry(probe, status) -> EndpointRegistry:
    registry = EndpointRegistry()
    registry.register(
        project_id="p",
        model=MODEL,
        job_id="job-1",
        host="node-1",
        port=1,
        backend="slurm",
        metadata={"readiness_probe": probe},
    )
    registry.update_status("job-1", status)
    return registry


def _use_poller(monkeypatch, poller):
    monkeypatch.setattr(readiness, "get_readiness_poller", lambda: poller)
    monkeypatch.setattr(endpoints, "get_readiness_poller", lambda: poller)


WRONG_VECTORS = _vectors([0.0, 1.0, 0.0], [0.0, 1.0, 0.0])


@pytest.mark.parametrize(
    "status", [EndpointStatus.PENDING, EndpointStatus.PROVISIONING, EndpointStatus.STARTING]
)
async def test_a_failed_role_probe_before_ready_gets_no_traffic(status, fixture_dir, monkeypatch):
    _use_poller(monkeypatch, _poller(WRONG_VECTORS, fixture_dir))
    registry = _registry("embedding", status)
    row = await endpoints._refresh_endpoint_readiness(registry, registry.get_by_job_id("job-1"))
    assert (row.status, row.is_usable) == (status, False)
    assert llm._routable_rows(registry, "p", None, (MODEL,)) == []
    assert row.metadata["readiness_error"].startswith("embedding probe: wrong_vector: ")
    assert "wrong_vector" in row.metadata["detail"]


async def test_the_same_row_turns_ready_on_a_right_answer(fixture_dir, monkeypatch):
    registry = _registry("embedding", EndpointStatus.STARTING)
    for reply in (WRONG_VECTORS, GOOD["embedding"]):
        _use_poller(monkeypatch, _poller(reply, fixture_dir))
        await endpoints._refresh_endpoint_readiness(registry, registry.get_by_job_id("job-1"))
    assert [ep.job_id for ep in llm._routable_rows(registry, "p", None, (MODEL,))] == ["job-1"]


def test_the_older_probes_still_degrade_a_starting_row():
    registry = _registry("chat", EndpointStatus.STARTING)
    assert registry.mark_degraded("job-1").status is EndpointStatus.DEGRADED


async def _probe_three_times(registry) -> tuple[Janitor, list[tuple[int, int]]]:
    config = JanitorConfig(engine_probe_degrade_after=3, engine_probe_grace_sec=0)
    janitor = Janitor(config=config, registry=registry)
    return janitor, [await janitor._probe_ready_engines() for _ in range(3)]


@pytest.mark.parametrize("text", [None, "{"])
async def test_a_bad_fixture_leaves_a_ready_row_alone(text, fixture_dir, monkeypatch, caplog):
    (fixture_dir / "embedding.json").unlink()
    if text:
        (fixture_dir / "embedding.json").write_text(text)
    _use_poller(monkeypatch, _poller(GOOD["embedding"], fixture_dir))
    registry = _registry("embedding", EndpointStatus.READY)
    janitor, counts = await _probe_three_times(registry)
    row = registry.get_by_job_id("job-1")
    assert counts == [(0, 0)] * 3 and row.status is EndpointStatus.READY
    assert "degraded_since" not in row.metadata and janitor._probe_failures == {}
    assert "embedding probe: fixture_" in caplog.text


async def test_a_wrong_answer_still_degrades_a_ready_row(fixture_dir, monkeypatch):
    _use_poller(monkeypatch, _poller(WRONG_VECTORS, fixture_dir))
    registry = _registry("embedding", EndpointStatus.READY)
    _, counts = await _probe_three_times(registry)
    assert counts == [(0, 0), (0, 0), (1, 0)]
    assert registry.get_by_job_id("job-1").status is EndpointStatus.DEGRADED


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("ocr probe: fixture_missing: ocr.json: FileNotFoundError", True),
        ("rerank probe: fixture_malformed: rerank.json lists m twice", True),
        ("chat_tool_call probe: wrong_tool: called 'fixture_missing: x'", False),
        ("Connection error: fixture_missing: ", False),
        ("", False),
        (None, False),
    ],
)
def test_only_a_fixture_error_is_a_configuration_error(error, expected):
    assert role_probes.is_configuration_error(error) is expected


@pytest.mark.parametrize(
    ("metadata", "provider"),
    [
        ({"readiness_probe": "rerank", "model_type": "llm"}, "hosted_vllm"),
        ({"readiness_probe": "models", "model_type": "reranker"}, "hosted_vllm"),
        ({"readiness_probe": "embedding", "model_type": "embedding"}, None),
        ({"readiness_probe": "chat", "model_type": "llm"}, None),
    ],
)
def test_a_reranker_asks_for_the_provider_with_a_rerank_route(metadata, provider):
    env: dict[str, str] = {}
    request = SimpleNamespace(model=MODEL, models=None, loras=None, serving_mode="single")
    endpoints._apply_served_name_env(request, {"name": MODEL}, dict(metadata), env)
    assert env.get("RIVAULT_LITELLM_PROVIDER") == provider


def _render_litellm_config(directory, **env):
    """Run the wrapper's own rendering lines on the shipped config."""
    source = ROOT / "src/umrs/mini-rivault-llm"
    text = (source / "serve-model.slurm").read_text()
    end = text.index('_substitute_required "litellm/config.yaml"')
    start = text.rindex("_substitute_required ", 0, end)
    snippet = text[text.index("\n", start) : end]
    (directory / "litellm_fs").mkdir()
    (directory / "litellm_fs/config.yaml").write_text(
        (source / "litellm_fs/config.yaml").read_text()
    )
    (directory / "env.u").write_text(f"VLLM_SERVED_MODEL_NAME={MODEL}\nVLLM_MODEL=org/m\n")
    clean = {"PATH": os.environ["PATH"], "uuid": "u", **env}
    done = subprocess.run(
        ["bash", "-c", snippet], cwd=directory, env=clean, capture_output=True, text=True
    )
    return done, directory / "litellm_fs/config.yaml.u"


@pytest.mark.parametrize(
    ("env", "provider"),
    [({}, "openai"), ({"RIVAULT_LITELLM_PROVIDER": "hosted_vllm"}, "hosted_vllm")],
)
def test_the_wrapper_registers_the_model_under_the_provider(env, provider, tmp_path):
    done, rendered = _render_litellm_config(tmp_path, **env)
    assert done.returncode == 0, done.stderr
    (entry,) = yaml.safe_load(rendered.read_text())["model_list"]
    assert entry["model_name"] == MODEL
    assert entry["litellm_params"]["model"] == f"{provider}/{MODEL}"


def test_the_wrapper_refuses_an_unknown_provider(tmp_path):
    done, rendered = _render_litellm_config(tmp_path, RIVAULT_LITELLM_PROVIDER="x@y")
    assert done.returncode == 1 and "FATAL" in done.stdout
    assert not rendered.exists()
