"""D-12 move leg: KNOWLEDGE_EMBED compute in the ``embedding-job`` sandbox
(ADR-061) — isolation flags, JSON contract, named failures, site opt-in."""

from __future__ import annotations

import io
import json
import signal
import subprocess
from types import SimpleNamespace

import pytest
from umrs.knowledge import embed_sandbox as es
from umrs.knowledge import embed_worker as ew


class _FakeEmbedder:
    client = SimpleNamespace(tokenizer=None)

    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]


CONFIG = es.SandboxConfig(image="localhost/umrs-server:abc", model_host_dir="/srv/models/e5")


def test_argv_carries_the_profile_isolation():
    argv = es.build_argv(CONFIG)
    isolation = {
        "--network=none",
        "--read-only",
        "--security-opt=no-new-privileges",
        "--cap-drop=all",
        "--rm",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
    }
    assert isolation <= set(argv)
    assert argv[argv.index("-v") + 1] == "/srv/models/e5:/model:ro"
    assert argv[-4:] == ["localhost/umrs-server:abc", "python", "-m", "umrs.knowledge.embed_worker"]
    assert not [a for a in argv if "AWS_" in a or "DATABASE" in a]  # no credentials cross


def test_sandbox_limits_container_processes():
    argv = es.build_argv(CONFIG)
    assert argv.count("--pids-limit=512") == 1

    seen = {}
    reply = json.dumps({"ok": True, "chunks": [], "vectors": []})
    result = es.run_worker(
        CONFIG,
        {"texts": []},
        module=es.EMBED_WORKER_MODULE,
        runner=_runner(reply, capture=seen),
    )

    assert result == {"ok": True, "chunks": [], "vectors": []}
    assert seen["argv"].count("--pids-limit=512") == 1


def test_embedding_sandbox_bounds_file_descriptors():
    argv = es.build_argv(CONFIG)
    assert argv.count("--ulimit") == 1
    assert argv[argv.index("--ulimit") + 1] == "nofile=256:256"

    seen = {}
    reply = json.dumps({"ok": True, "chunks": [], "vectors": []})
    result = es.run_worker(
        CONFIG,
        {"texts": []},
        module=es.EMBED_WORKER_MODULE,
        runner=_runner(reply, capture=seen),
    )

    assert result == {"ok": True, "chunks": [], "vectors": []}
    assert seen["argv"] == argv
    assert seen["argv"].count("--ulimit") == 1
    assert seen["argv"][seen["argv"].index("--ulimit") + 1] == "nofile=256:256"


def test_podman_profile_uses_bounded_noexec_scratch():
    argv = es.build_argv(CONFIG)
    scratch = [arg for arg in argv if arg.startswith("--tmpfs=/tmp")]

    assert scratch == ["--tmpfs=/tmp:size=1g,noexec,nosuid,nodev"]


def test_config_is_a_site_opt_in(monkeypatch):
    monkeypatch.delenv(es.SANDBOX_ENV, raising=False)
    assert es.sandbox_config_from_env("/m") is None
    monkeypatch.setenv(es.SANDBOX_ENV, "podman")
    monkeypatch.delenv(es.IMAGE_ENV, raising=False)
    monkeypatch.delenv("UMRS_STEP_IMAGE", raising=False)
    with pytest.raises(es.EmbeddingSandboxError, match="no image"):
        es.sandbox_config_from_env("/m")
    monkeypatch.setenv(es.IMAGE_ENV, "img")
    monkeypatch.setenv(es.MODEL_HOST_DIR_ENV, "/host/m")
    cfg = es.sandbox_config_from_env("/container/m")
    assert (cfg.image, cfg.model_host_dir) == ("img", "/host/m")


def _runner(stdout, code=0, capture=None):
    def run(argv, *, input_text, timeout):
        if capture is not None:
            capture.update(argv=argv, request=json.loads(input_text), timeout=timeout)
        return SimpleNamespace(stdout=stdout, stderr="boom-trace", returncode=code)

    return run


def _missing_podman(argv, *, input_text, timeout):
    raise FileNotFoundError(2, "No such file or directory", argv[0])


def test_round_trip_and_request_shape():
    seen = {}
    reply = json.dumps({"results": [{"chunks": [{"text": "a"}], "vectors": [[0.1]]}]})
    emb = es.SandboxChunkEmbedder(
        CONFIG, prefix_model_name="/m/e5", max_tokens=64, runner=_runner(reply, capture=seen)
    )
    assert emb.chunk_and_embed(["hello"]) == [{"chunks": [{"text": "a"}], "vectors": [[0.1]]}]
    assert seen["request"] == {
        "model_dir": "/model",
        "prefix_model_name": "/m/e5",
        "max_tokens": 64,
        "texts": ["hello"],
        "scheme": "fixed-v0",  # ADR-093 D-11: the site's scheme rides along
        "titles": [],
    }


@pytest.mark.parametrize(
    ("results", "reason"),
    [
        (["not an object"], r"result 0.*object"),
        ([{"chunks": [], "vectors": []}, None], r"result 1.*object"),
        ([{"vectors": []}], r"result 0.*chunks"),
        ([{"chunks": []}], r"result 0.*vectors"),
        ([{"chunks": {}, "vectors": []}], r"result 0.*chunks"),
        ([{"chunks": [], "vectors": {}}], r"result 0.*vectors"),
        (
            [{"chunks": [{"text": "a"}], "vectors": []}],
            r"result 0.*1 chunks.*0 vectors",
        ),
        (
            [{"chunks": [{"text": "a"}], "vectors": [0.1]}],
            r"result 0.*vector 0.*list",
        ),
        (
            [{"chunks": ["a"], "vectors": [[0.1]]}],
            r"result 0.*chunk 0.*object",
        ),
        (
            [{"chunks": [{"text": "a"}], "vectors": [["0.1"]]}],
            r"result 0.*vector 0.*component 0.*finite number",
        ),
        (
            [{"chunks": [{"text": "a"}], "vectors": [[True]]}],
            r"result 0.*vector 0.*component 0.*finite number",
        ),
        (
            [{"chunks": [{"text": "a"}], "vectors": [[float("nan")]]}],
            r"result 0.*vector 0.*component 0.*finite number",
        ),
        (
            [{"chunks": [{"text": "a"}], "vectors": [[float("inf")]]}],
            r"result 0.*vector 0.*component 0.*finite number",
        ),
        (
            [{"chunks": [{"text": "a"}], "vectors": [[float("-inf")]]}],
            r"result 0.*vector 0.*component 0.*finite number",
        ),
    ],
)
def test_malformed_embedding_result_entries_are_refused(results, reason):
    emb = es.SandboxChunkEmbedder(
        CONFIG,
        prefix_model_name="",
        max_tokens=8,
        runner=_runner(json.dumps({"results": results})),
    )
    with pytest.raises(es.EmbeddingSandboxError, match=reason):
        emb.chunk_and_embed(["text"] * len(results))


def test_valid_multi_text_reply_is_returned_unchanged():
    results = [
        {"chunks": [{"text": "a", "start": 0, "end": 1}], "vectors": [[0.1, -2, 3]]},
        {"chunks": [], "vectors": [], "scheme": "sent-v1"},
        {
            "chunks": [{"text": "c", "header": "Heading", "section": "S", "num_tokens": 1}],
            "vectors": [[1, 2]],
            "scheme": "sent-v1",
        },
    ]
    emb = es.SandboxChunkEmbedder(
        CONFIG,
        prefix_model_name="",
        max_tokens=8,
        runner=_runner(json.dumps({"results": results})),
        scheme="sent-v1",
    )
    assert emb.chunk_and_embed(["a", "", "c"]) == results


def test_a_sent_v1_request_carries_one_title_per_text():
    seen = {}
    reply = json.dumps({"results": [{"chunks": [], "vectors": []}] * 2})
    emb = es.SandboxChunkEmbedder(
        CONFIG,
        prefix_model_name="/m/e5",
        max_tokens=64,
        runner=_runner(reply, capture=seen),
        scheme="sent-v1",
    )
    emb.chunk_and_embed(["a", "b"], ["Title A", "Title B"])
    assert (seen["request"]["scheme"], seen["request"]["titles"]) == (
        "sent-v1",
        ["Title A", "Title B"],
    )


def test_a_sent_v1_request_carries_the_heading_rule_per_text():
    seen = {}
    reply = json.dumps({"results": [{"chunks": [], "vectors": []}] * 2})
    emb = es.SandboxChunkEmbedder(
        CONFIG,
        prefix_model_name="/m/e5",
        max_tokens=64,
        runner=_runner(reply, capture=seen),
        scheme="sent-v1",
    )
    emb.chunk_and_embed(["a", "b"], ["notes.md", "plot.py"], [True, False])
    assert seen["request"]["headings"] == [True, False]


CODE = "# helpers for the plot\nimport os\n\n# the main loop\nx = 1\n"


def _sections(results):
    return [[c["section"] for c in r["chunks"]] for r in results]


def test_the_worker_reads_no_section_from_a_code_comment(monkeypatch):
    """The sandbox lane: headings[i] false keeps a '# comment' out of the
    section (review chunk-data-8); a text without an entry keeps the rule."""
    monkeypatch.setattr(ew, "_load_embedder", lambda _d: _FakeEmbedder())
    request = {
        "model_dir": "/model",
        "texts": [CODE, CODE],
        "scheme": "sent-v1",
        "titles": ["plot.py", "notes.md"],
        "headings": [False],
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request)))
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    assert ew.main() == 0
    as_code, as_markdown = _sections(json.loads(out.getvalue())["results"])
    assert set(as_code) == {""}
    assert as_markdown[0] == "helpers for the plot"


def test_the_in_process_lane_passes_the_heading_rule_through():
    emb = es.InProcessChunkEmbedder(
        _FakeEmbedder(), prefix_model_name="", max_tokens=64, scheme="sent-v1"
    )
    results = emb.chunk_and_embed([CODE], ["plot.py"], [False])
    assert _sections(results) == [[""] * len(results[0]["chunks"])]


@pytest.mark.parametrize(
    ("stdout", "code", "match"),
    [
        ("not json", 1, "unreadable reply"),
        (json.dumps({"error": "OSError: no model"}), 1, "OSError: no model"),
        (json.dumps({"results": []}), 0, "0 results for 1 texts"),
    ],
)
def test_failures_are_named_never_masked(stdout, code, match):
    emb = es.SandboxChunkEmbedder(
        CONFIG, prefix_model_name="", max_tokens=8, runner=_runner(stdout, code)
    )
    with pytest.raises(es.EmbeddingSandboxError, match=match):
        emb.chunk_and_embed(["x"])


@pytest.mark.parametrize("stdout", ["[]", "null", "1", '"text"', "true"])
def test_non_object_sandbox_reply_is_named(stdout):
    emb = es.SandboxChunkEmbedder(
        CONFIG, prefix_model_name="", max_tokens=8, runner=_runner(stdout)
    )
    with pytest.raises(es.EmbeddingSandboxError, match="not an object") as caught:
        emb.chunk_and_embed(["x"])
    assert str(caught.value) == "embedding sandbox exit=0: not an object"


def test_timeout_is_named():
    def slow(argv, *, input_text, timeout):
        raise subprocess.TimeoutExpired(argv, timeout)

    emb = es.SandboxChunkEmbedder(CONFIG, prefix_model_name="", max_tokens=8, runner=slow)
    with pytest.raises(es.EmbeddingSandboxError, match="timed out"):
        emb.chunk_and_embed(["x"])


def test_timeout_kills_the_sandbox_process_group(monkeypatch):
    class FakeProcess:
        def __init__(self, reply=None):
            self.pid = 4242
            self.reply = reply
            self.returncode = 0
            self.communicate_calls = []
            self.wait_calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def communicate(self, *, input, timeout):
            self.communicate_calls.append((input, timeout))
            if self.reply is None:
                raise subprocess.TimeoutExpired(self.argv, timeout)
            return self.reply

        def wait(self):
            self.wait_calls.append(None)
            self.returncode = -signal.SIGKILL
            return self.returncode

    popen_calls = []
    process = FakeProcess(("sandbox stdout", "sandbox stderr"))

    def fake_popen(argv, **kwargs):
        process.argv = argv
        process.kwargs = kwargs
        popen_calls.append(process)
        return process

    def unexpected_run(*_args, **_kwargs):
        pytest.fail("the default runner bypassed its Popen boundary")

    monkeypatch.setattr(es.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(es.subprocess, "run", unexpected_run)
    done = es._default_runner(["podman", "run"], input_text="request", timeout=1.5)

    assert isinstance(done, subprocess.CompletedProcess)
    assert (done.args, done.stdout, done.stderr, done.returncode) == (
        ["podman", "run"],
        "sandbox stdout",
        "sandbox stderr",
        0,
    )
    assert process.kwargs == {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "start_new_session": True,
    }
    assert process.communicate_calls == [("request", 1.5)]

    process = FakeProcess()
    killed_groups = []
    monkeypatch.setattr(
        es.os, "killpg", lambda pid, sig: killed_groups.append((pid, sig))
    )
    emb = es.SandboxChunkEmbedder(CONFIG, prefix_model_name="", max_tokens=8)
    with pytest.raises(es.EmbeddingSandboxError, match="timed out"):
        emb.chunk_and_embed(["x"])

    assert (process.kwargs["start_new_session"], killed_groups, process.wait_calls) == (
        True,
        [(process.pid, signal.SIGKILL)],
        [None],
    )

    injected = _runner(json.dumps({"results": [{"chunks": [], "vectors": []}]}))
    emb = es.SandboxChunkEmbedder(
        CONFIG, prefix_model_name="", max_tokens=8, runner=injected
    )
    assert (emb._runner is injected, emb.chunk_and_embed(["x"]), len(popen_calls)) == (
        True,
        [{"chunks": [], "vectors": []}],
        2,
    )


def test_missing_podman_is_named_sandbox_failure():
    with pytest.raises(es.EmbeddingSandboxError, match="could not start.*podman") as caught:
        es.run_worker(
            CONFIG, {}, module=es.EMBED_WORKER_MODULE, runner=_missing_podman
        )
    assert isinstance(caught.value.__cause__, FileNotFoundError)
    assert "No such file or directory" in str(caught.value)


def test_missing_podman_never_falls_back_to_in_process(monkeypatch):
    def in_process(*_args, **_kwargs):
        pytest.fail("missing podman fell back to in-process compute")

    monkeypatch.setattr(ew, "chunk_and_embed", in_process)
    emb = es.SandboxChunkEmbedder(
        CONFIG, prefix_model_name="", max_tokens=8, runner=_missing_podman
    )
    with pytest.raises(es.EmbeddingSandboxError, match="could not start.*podman") as caught:
        emb.chunk_and_embed(["x"])

    from umrs.knowledge import doc_parse, pretag

    assert doc_parse._reason(caught.value) == "sandbox_failed"
    assert pretag._reason(caught.value) == "sandbox_failed"


def test_worker_contract_over_stdin_stdout(monkeypatch):
    monkeypatch.setattr(ew, "_load_embedder", lambda _d: _FakeEmbedder())
    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(
            json.dumps({"model_dir": "/model", "texts": ["abc def", ""], "max_tokens": 16})
        ),
    )
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    assert ew.main() == 0
    results = json.loads(out.getvalue())["results"]
    assert len(results) == 2
    assert results[0]["chunks"] and len(results[0]["vectors"]) == len(results[0]["chunks"])
    assert results[1] == {"chunks": [], "vectors": []}  # empty text embeds nothing


def test_worker_reports_errors(monkeypatch):
    def broken(_d):
        raise OSError("model dir missing")

    monkeypatch.setattr(ew, "_load_embedder", broken)
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps({"model_dir": "/model", "texts": ["a"]}))
    )
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    assert ew.main() == 1
    assert "OSError: model dir missing" in json.loads(out.getvalue())["error"]


def test_embed_job_picks_the_sandbox_lane_without_loading_the_model(monkeypatch):
    from umrs.jobs import knowledge_adapters as ka

    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/e5")
    monkeypatch.setenv(es.SANDBOX_ENV, "podman")
    monkeypatch.setenv(es.IMAGE_ENV, "img")
    monkeypatch.setattr(ka, "_get_node_embedder", lambda: pytest.fail("server loaded the model"))
    emb, reason = ka._chunk_embedder_for_site()
    assert (emb.lane, reason) == ("sandbox", "")


def test_embed_job_default_lane_is_in_process(monkeypatch):
    from umrs.jobs import knowledge_adapters as ka

    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/e5")
    monkeypatch.delenv(es.SANDBOX_ENV, raising=False)
    monkeypatch.setattr(ka, "_get_node_embedder", lambda: _FakeEmbedder())
    emb, _ = ka._chunk_embedder_for_site()
    assert emb.lane == "in_process"


@pytest.mark.asyncio
async def test_failed_batch_fails_its_artifacts_by_name(monkeypatch):
    from umrs.jobs import knowledge_adapters as ka
    from umrs.jobs.knowledge_adapters import KnowledgeEmbedResult

    monkeypatch.setattr(ka, "_read_bounded", lambda *_a, **_k: ka._Bounded(b"some text", 9))

    class _Broken:
        lane = "sandbox"

        def chunk_and_embed(self, _texts):
            raise es.EmbeddingSandboxError("sandbox exit=137")

    result = KnowledgeEmbedResult()
    sources = [{"artifact_id": "a1", "source_ref": "k1"}, {"artifact_id": "a2", "source_ref": "k2"}]
    await ka._embed_sources(object(), sources, "p", "", _Broken(), (None, "b"), result)
    assert [f["artifact_id"] for f in result.failed_items] == ["a1", "a2"]
    assert all("exit=137" in f["error"] for f in result.failed_items)


@pytest.mark.asyncio
async def test_a_batch_embeds_off_the_event_loop(monkeypatch):
    """The model run blocks for seconds per batch; inline it held every API
    request on the umrs event loop (504s through the gateway, 2026-10-10)."""
    import asyncio
    import time

    from umrs.jobs import knowledge_adapters as ka
    from umrs.jobs.knowledge_adapters import KnowledgeEmbedResult

    monkeypatch.setattr(ka, "_read_bounded", lambda *_a, **_k: ka._Bounded(b"some text", 9))

    class _Slow:
        lane = "in_process"

        def chunk_and_embed(self, texts):
            time.sleep(0.3)
            return [{"chunks": [], "vectors": []} for _ in texts]

    ticks = []

    async def _ticker():
        for _ in range(5):
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)

    sources = [{"artifact_id": "a1", "source_ref": "k1"}]
    started = time.monotonic()
    await asyncio.gather(
        ka._embed_sources(object(), sources, "p", "", _Slow(), (None, "b"), KnowledgeEmbedResult()),
        _ticker(),
    )
    assert len(ticks) == 5 and ticks[-1] - started < 0.25  # the loop ran during the batch


class _StampPool:
    def __init__(self):
        self.updates = []

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return pool

            async def __aexit__(self, *_):
                return False

        return _Ctx()

    def transaction(self):
        return self.acquire()

    async def fetchval(self, *_args):
        return 1  # the artifact row and the writer's own file node exist

    async def fetch(self, *_args):
        return []  # the embedding-space registry (KN-S5): empty = bundled

    async def execute(self, sql, *args):
        self.updates.append((sql, args))


class _Store:
    def __init__(self):
        self._pool = _StampPool()
        self.vectors = []

    async def upsert_node(self, *_a, **_k):
        pass

    async def upsert_edge(self, *_a, **_k):
        pass

    async def upsert_node_embedding(self, node_id, *_a, **_k):
        self.vectors.append(node_id)


@pytest.mark.asyncio
async def test_embed_stamps_the_artifact_only_after_vectors_are_written(monkeypatch):
    """The only honest stamper: model + real dimension, after the writes."""
    from umrs.jobs import knowledge_adapters as ka
    from umrs.jobs.knowledge_adapters import KnowledgeEmbedResult

    # A name of the bundled e5-base-v2 space (KN-S5: the writer refuses an
    # unregistered model).
    monkeypatch.setenv("UMRS_KNOWLEDGE_EMBED_MODEL", "/srv/models/e5-base-v2")
    store, result = _Store(), KnowledgeEmbedResult()
    embedded = {"chunks": [{"text": "a"}, {"text": "b"}], "vectors": [[0.1, 0.2, 0.3]] * 2}
    await ka._write_embedded_chunks(store, "art-1", "p", "", embedded, result)
    assert len(store.vectors) == 2
    # ADR-093 D-11: the orphan delete and the stale-vector delete run first;
    # the stamp, last, records the chunk scheme and the counts beside the
    # model and dimension.
    (delete_sql, _), (vectors_sql, _), (sql, args) = store._pool.updates
    assert delete_sql.startswith("DELETE FROM knowledge_nodes")
    assert vectors_sql.startswith("DELETE FROM knowledge_node_embeddings")
    assert "embedding_status = 'current'" in sql
    assert args == ("/srv/models/e5-base-v2", 3, "art-1", "fixed-v0", 2, 2)

    empty_store = _Store()
    await ka._write_embedded_chunks(
        empty_store, "art-2", "p", "", {"chunks": [], "vectors": []}, result
    )
    assert empty_store._pool.updates == []  # nothing embedded → nothing stamped
