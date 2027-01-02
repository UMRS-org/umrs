"""The media encoder's request, its refusals, and the ingest hand-over
(ADR-083 amendment 2027-01-02)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from umrs.jobs import knowledge_adapters as ka
from umrs.jobs import knowledge_media_chain as chain
from umrs.knowledge import media_embedding as me
from umrs.orchestrator import registry_route

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
def endpoint():
    """A fake ``/v1/embeddings`` that records bodies; ``status`` is settable."""
    state = SimpleNamespace(bodies=[], status=200, vectors=None, error=None)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802 — http.server's name
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.bodies.append((self.path, body))
            chat = isinstance(body["input"][0], dict)
            count = 1 if chat else len(body["input"])
            vectors = state.vectors or [[0.6, 0.8]] * count
            data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
            raw = json.dumps({"data": data}).encode() if state.error is None else state.error
            self.send_response(state.status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.encoder = me.MediaEncoder(f"http://127.0.0.1:{server.server_port}/v1", "omni")
    yield state
    server.shutdown()
    server.server_close()


def test_an_image_travels_as_a_chat_message_in_input(endpoint):
    """LiteLLM refuses a body without ``input``; vLLM reads the message there."""
    assert endpoint.encoder.encode_image(PNG) == [0.6, 0.8]
    path, body = endpoint.bodies[0]
    assert path == "/v1/embeddings" and "messages" not in body
    part = body["input"][0]["content"][0]
    assert part["image_url"]["url"].startswith("data:image/png;base64,iVBOR")


def test_queries_carry_the_spaces_prefix(endpoint):
    assert len(endpoint.encoder.encode_queries(["a", "b"], "query: ")) == 2
    assert endpoint.bodies[0][1]["input"] == ["query: a", "query: b"]


@pytest.mark.parametrize(("status", "permanent"), [(400, True), (413, True), (500, False), (401, False)])
def test_only_a_refusal_of_the_content_is_permanent(endpoint, status, permanent):
    endpoint.status = status
    with pytest.raises(me.MediaEncoderError) as failure:
        endpoint.encoder.encode_image(PNG)
    assert failure.value.permanent is permanent


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (json.dumps({"error": {"message": "engine is dead"}}).encode(), "HTTP 500: engine is dead"),
        (json.dumps({"error": "engine is dead"}).encode(), "HTTP 500: engine is dead"),
        (b"<html> bad gateway", "HTTP 500: <html> bad gateway"),
        (b"", "HTTP 500"),
    ],
)
def test_a_failure_says_what_the_endpoint_said(endpoint, answer, said):
    endpoint.status, endpoint.error = 500, answer
    with pytest.raises(me.MediaEncoderError) as failure:
        endpoint.encoder.encode_image(PNG)
    assert str(failure.value).endswith(said)


def test_a_failure_leaves_out_the_content_and_addresses(endpoint):
    message = f"no answer from http://10.0.0.22:8000/v1 for data:image/png;base64,{'A' * 5000} " + "x " * 900
    endpoint.status, endpoint.error = 500, json.dumps({"error": {"message": message}}).encode()
    with pytest.raises(me.MediaEncoderError) as failure:
        endpoint.encoder.encode_image(PNG)
    said = str(failure.value)
    assert "AAAA" not in said and "10.0.0.22" not in said and len(said) < 400


@pytest.mark.parametrize("vectors", [[[0.0, 0.0]], [[float("nan"), 1.0]], [[1.0], [1.0]], [[]]])
def test_an_unusable_answer_is_refused(endpoint, vectors):
    endpoint.vectors = vectors
    with pytest.raises(me.MediaEncoderError):
        endpoint.encoder.encode_image(PNG)


def test_unknown_image_bytes_are_never_sent(endpoint):
    with pytest.raises(me.MediaEncoderError, match="format not supported") as failure:
        endpoint.encoder.encode_image(b"not an image")
    assert failure.value.permanent and endpoint.bodies == []


# ── the site switch ─────────────────────────────────────────────────────────


def _site(monkeypatch, roles):
    extra = {"service_roles": roles} if roles is not None else {}
    monkeypatch.setattr(
        "umrs.knowledge.service_roles.load_site_config", lambda: SimpleNamespace(extra=extra)
    )


@pytest.mark.parametrize(
    ("roles", "kind", "passes"),
    [
        (None, "image", False),
        ({"knowledge_ocr": ["svc-ocr"]}, "image", False),
        ({me.STAGE: []}, "image", False),
        ({me.STAGE: ["svc-embed-omni"]}, "image", True),
        ({me.STAGE: ["svc-embed-omni"]}, "document", False),
        ({me.STAGE: ["svc-embed-omni"]}, "binary", False),
    ],
)
def test_media_pass_understand_only_on_a_site_with_an_encoder(monkeypatch, roles, kind, passes):
    _site(monkeypatch, roles)
    assert chain.passes_understand({"kind": kind}) is passes


def _row(model, model_type):
    return SimpleNamespace(
        model=model,
        litellm_url="http://node:8001/",
        project_id="p",
        metadata={"model_type": model_type, "locality": "site"},
    )


def test_the_encoder_is_the_configured_embedding_row(monkeypatch):
    _site(monkeypatch, {me.STAGE: ["omni"]})
    rows = [_row("omni", "llm"), _row("text-embedder", "embedding"), _row("omni", "embedding")]
    monkeypatch.setattr(
        registry_route,
        "registry_rows",
        lambda _project, role: [r for r in rows if registry_route._ROLES[role](r)],
    )
    encoder = me.media_encoder("p")
    assert (encoder.base_url, encoder.model) == ("http://node:8001/v1", "omni")


def test_no_ready_endpoint_is_named_and_transient(monkeypatch):
    _site(monkeypatch, {me.STAGE: ["omni"]})
    monkeypatch.setattr(registry_route, "registry_rows", lambda *_a: [])
    with pytest.raises(me.MediaEncoderError, match="no READY endpoint") as failure:
        me.media_encoder("p")
    assert not failure.value.permanent


# ── job status and reading ──────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(("media", "status"), [(0, "failed"), (1, "succeeded")])
async def test_an_understand_job_that_only_hands_media_on_succeeds(media, status):
    ref = f"knowledge_understand|project=p|ir_ids=0|already=0|fail=1|media={media}"
    attempt = SimpleNamespace(backend_ref=ref, metrics={})
    got = await ka.KnowledgeUnderstandStatusChecker().check_status(attempt, SimpleNamespace())
    assert got.status == status


def test_an_image_over_the_limit_is_refused_not_cut(monkeypatch):
    monkeypatch.setattr(me, "MAX_MEDIA_BYTES", 8)
    monkeypatch.setattr(ka, "_fetch_artifact_prefix", lambda *_a: (PNG[:8], len(PNG)))
    with pytest.raises(me.MediaEncoderError, match="over the 8 byte limit") as failure:
        chain._read_whole({"artifact_id": "a", "kind": "image", "source_ref": "k"}, (None, "b"))
    assert failure.value.permanent
