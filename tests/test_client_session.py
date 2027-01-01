"""``umrs.client``: connect, and a workflow run with files, from Python."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from types import SimpleNamespace

import client_umrs
import pytest
import umrs.client
from tests.client_gateway_support import BUCKET, RUN, TOKEN, running_gateway
from umrs.client import errors, run_inputs, session
from umrs.client import transport as transport_module
from umrs.client.errors import UMRSError
from umrs.client.run_inputs import Declared
from umrs.client.transport import HTTPResult

_SETTINGS = (
    "UMRS_GATEWAY_URL",
    "UMRS_JWT_TOKEN",
    "UMRS_API_KEY",
    "UMRS_JWT",
    "UMRS_API_PREFIX",
    "UMRS_PROFILE",
)


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch, tmp_path):
    for name in _SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path / "settings"))


@pytest.fixture
def pauses(monkeypatch):
    """No real waiting; the clock moves by each pause."""
    seen: list[float] = []
    clock = SimpleNamespace(sleep=seen.append, monotonic=lambda: float(sum(seen)))
    monkeypatch.setattr(errors, "time", clock)
    monkeypatch.setattr(session, "time", clock)
    return seen


@pytest.fixture
def gateway(monkeypatch, pauses):
    with running_gateway(monkeypatch) as running:
        yield running


@pytest.fixture
def client(gateway, monkeypatch):
    opened = umrs.client.connect(gateway_url=gateway.url, token=TOKEN)
    monkeypatch.setattr(opened, "_token_project", lambda: "demo")
    return opened


@pytest.fixture
def source_import_cli(monkeypatch, capsys):
    """Run the source-import command against a recording HTTPS transport."""
    gateway = SimpleNamespace(sent=[], answer=None)

    def open_request(_transport, request, **_kwargs):
        gateway.sent.append(request)
        return gateway.answer

    monkeypatch.setattr(transport_module.GatewayTransport, "_open", open_request)
    connection = SimpleNamespace(
        gateway_url="https://gateway.example/site",
        profile_name="test",
        profile_path=None,
        server_host=None,
        control_port=None,
    )
    config_state = SimpleNamespace(
        user=SimpleNamespace(path=None, valid=False),
        s3=SimpleNamespace(path=None, valid=False, source=None),
    )
    monkeypatch.setattr(client_umrs, "resolve_connection", lambda **_kwargs: connection)
    monkeypatch.setattr(client_umrs, "resolve_loaded_config", lambda **_kwargs: config_state)
    monkeypatch.setattr(client_umrs, "_try_read_r4_token", lambda _name: None)
    monkeypatch.setenv("UMRS_JWT_TOKEN", TOKEN)

    def no_zmq(*_args, **_kwargs):
        raise AssertionError("source import must not open a ZeroMQ queue")

    monkeypatch.setattr(client_umrs, "_open_control_queue", no_zmq)
    monkeypatch.setattr(client_umrs, "MessageQueue", no_zmq)

    def command(*arguments):
        monkeypatch.setattr(client_umrs.sys, "argv", ["umrs", *arguments])
        with pytest.raises(SystemExit) as exited:
            client_umrs.main()
        captured = capsys.readouterr()
        return exited.value.code, captured.out, captured.err

    return command, gateway


@pytest.fixture
def texts(tmp_path):
    folder = tmp_path / "texts"
    folder.mkdir()
    (folder / "a.txt").write_text("one two", encoding="utf-8")
    (folder / "b.txt").write_text("three", encoding="utf-8")
    return folder


def _profile(tmp_path, name, url, token=None, current=False):
    folder = tmp_path / "settings" / "connections"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(
        json.dumps(
            {"name": name, "mode": "direct", "gateway_url": url, "zmq": {"host": "127.0.0.1"}}
        ),
        encoding="utf-8",
    )
    if token:
        path.with_suffix(".token").write_text(f"{token}\n", encoding="utf-8")
    if current:
        (tmp_path / "settings" / "current_connection_profile").write_text(name, encoding="utf-8")


# -- connect -----------------------------------------------------------------


def _target(opened):
    config = opened._transport.config
    return config.gateway_url, config.api_key


def test_connect_uses_the_current_profile_and_its_token(tmp_path):
    _profile(tmp_path, "site", "https://site.example/a", "saved", current=True)

    assert _target(umrs.client.connect()) == ("https://site.example/a", "saved")


def test_connect_reads_the_environment_before_the_profile(tmp_path, monkeypatch):
    _profile(tmp_path, "site", "https://site.example", "saved", current=True)
    monkeypatch.setenv("UMRS_GATEWAY_URL", "https://env.example")
    monkeypatch.setenv("UMRS_JWT_TOKEN", "env-token")

    assert _target(umrs.client.connect()) == ("https://env.example", "env-token")


def test_a_named_profile_gives_its_own_address(tmp_path, monkeypatch):
    _profile(tmp_path, "site", "https://site.example", "saved")
    monkeypatch.setenv("UMRS_GATEWAY_URL", "https://env.example")

    assert _target(umrs.client.connect(profile="site")) == ("https://site.example", "saved")


def test_a_saved_token_is_not_sent_to_another_address(tmp_path):
    _profile(tmp_path, "site", "https://site.example", "saved", current=True)

    with pytest.raises(UMRSError) as refused:
        umrs.client.connect(gateway_url="https://other.example")

    assert refused.value.code == "token_missing"


@pytest.mark.parametrize(
    ("arguments", "code"),
    [
        ({}, "not_configured"),
        ({"profile": "nobody"}, "not_configured"),
        ({"gateway_url": "http://site.example", "token": "t"}, "not_configured"),
        ({"gateway_url": "https://site.example"}, "token_missing"),
    ],
)
def test_connect_errors_are_umrs_errors(arguments, code):
    with pytest.raises(UMRSError) as refused:
        umrs.client.connect(**arguments)

    assert (refused.value.code, refused.value.http_status) == (code, None)


# -- run ---------------------------------------------------------------------


def test_run_sends_waits_and_downloads(client, gateway, texts, tmp_path):
    told = []

    result = client.run(
        "count-words",
        data=texts,
        download=tmp_path / "out",
        params={"top": 5},
        on_progress=told.append,
    )

    assert gateway.store.keys(BUCKET) == ["texts/a.txt", "texts/b.txt"]
    assert gateway.started == [{"top": 5, "bucket": BUCKET}]
    assert (result.run_id, result.status, result.bucket) == (RUN, "succeeded", BUCKET)
    assert result.results["steps"] == {"count": {"words": 3}}
    assert [path.relative_to(tmp_path / "out").as_posix() for path in result.files] == [
        "counts.csv",
        "plots/hist.txt",
    ]
    assert (tmp_path / "out" / "counts.csv").read_bytes() == b"a,1\n"
    assert f"run {RUN}: started" in told


def test_run_uses_the_bucket_it_is_given(client, gateway, texts):
    bucket = client.create_bucket("other")

    client.run("count-words", data=texts, params={"bucket": bucket})

    assert gateway.started == [{"bucket": bucket}]
    assert gateway.store.keys(bucket) == ["texts/a.txt", "texts/b.txt"]


def test_run_without_files_only_starts_and_waits(client, gateway):
    result = client.run("count-words")

    assert gateway.started == [{}]
    assert gateway.count("POST", "/buckets") == 0
    assert gateway.count("GET", "/package") == 0
    assert (result.status, result.bucket, result.files) == ("succeeded", None, [])


def test_data_for_a_parameter_sets_the_uploaded_keys(client, gateway, texts):
    gateway.definition = {"steps": [{"stage_inputs": {"params": ["input_files"]}}]}

    client.run("count-words", data=[texts / "a.txt", texts / "b.txt"])

    assert gateway.started[0]["input_files"] == ["input_files/a.txt", "input_files/b.txt"]


def test_a_text_parameter_gets_one_key_and_not_a_list(client, gateway, texts):
    gateway.definition = {
        "steps": [{"stage_inputs": {"params": ["table"], "prefixes": ["texts/"]}}],
        "parameter_schema": {"properties": {"table": {"type": "string"}}},
    }

    client.run("count-words", data={"table": texts / "a.txt", "texts": texts})
    assert gateway.started[0]["table"] == "table/a.txt"

    with pytest.raises(UMRSError, match="takes one file, and 2 were given"):
        client.run("count-words", data={"table": texts})


@pytest.mark.parametrize(
    ("rule", "sent"),
    [
        ({"type": ["string", "null"]}, "table/a.txt"),
        ({"anyOf": [{"type": "string"}, {"type": "null"}]}, "table/a.txt"),
        ({"oneOf": [{"type": "string"}, {"type": "array"}]}, ["table/a.txt"]),
        ({"type": "array"}, ["table/a.txt"]),
        ({}, ["table/a.txt"]),
    ],
)
def test_the_schema_decides_between_one_key_and_a_list(client, gateway, texts, rule, sent):
    gateway.definition = {
        "steps": [{"stage_inputs": {"params": ["table"]}}],
        "parameter_schema": {"properties": {"table": rule}},
    }

    client.run("count-words", data=texts / "a.txt")

    assert gateway.started[0]["table"] == sent


@pytest.mark.parametrize("name", ["text/", "maks", "mask/", "texts2"])
def test_a_place_the_workflow_does_not_declare_is_refused(client, gateway, texts, name):
    """The folder holds files of an earlier call: the run would read those."""
    gateway.definition = {"steps": [{"stage_inputs": {"prefixes": ["texts/"], "params": ["mask"]}}]}
    client.run("count-words", data={"texts/": texts})

    with pytest.raises(UMRSError, match="It declares: texts/, mask") as refused:
        client.run("count-words", data={name: texts})

    assert refused.value.code == "destination_unknown"
    assert len(gateway.started) == 1
    assert len(gateway.store.keys(BUCKET)) == 2


def test_a_folder_inside_or_above_a_declared_one_is_accepted(client, gateway, texts, tmp_path):
    client.run("count-words", data={"texts/new": texts / "a.txt"})
    with pytest.warns(UserWarning, match="1 file"):
        client.run("count-words", data={"/": texts})

    assert gateway.store.keys(BUCKET) == ["a.txt", "b.txt", "texts/new/a.txt"]


def test_a_workflow_without_declared_input_takes_any_folder(client, gateway, texts):
    gateway.definition = {"steps": [{"name": "count"}]}

    client.run("count-words", data={"free": texts / "a.txt"})

    assert gateway.store.keys(BUCKET) == ["free/a.txt"]


@pytest.mark.parametrize("arguments", [{"data": ""}, {"data": {"texts/": ["  "]}}])
def test_an_empty_path_is_not_the_current_folder(client, gateway, texts, monkeypatch, arguments):
    monkeypatch.chdir(texts)

    with pytest.raises(UMRSError, match="is empty") as refused:
        client.run("count-words", **arguments)

    assert refused.value.code == "input_missing"
    assert gateway.store.objects == {}


def test_an_empty_download_folder_is_refused(client, gateway):
    with pytest.raises(UMRSError, match="is empty") as refused:
        client.run("count-words", download="")

    assert (refused.value.code, gateway.requests) == ("output_unwritable", [])


def test_the_list_after_a_run_is_repeated(client, gateway, tmp_path):
    gateway.refusals = [("GET", "/files/list", 502)]

    result = client.run("count-words", download=tmp_path / "out")

    assert len(result.files) == 2


def test_run_does_not_start_when_a_declared_folder_is_empty(client, gateway, texts):
    gateway.definition = {"steps": [{"stage_inputs": {"prefixes": ["texts/", "masks/"]}}]}

    with pytest.raises(UMRSError, match="masks/") as refused:
        client.run("count-words", data={"texts/": texts})

    assert refused.value.code == "input_missing"
    assert gateway.started == []


def test_run_warns_about_older_files_the_workflow_also_reads(client, gateway, texts):
    client.upload(client.create_bucket("count-words"), texts / "b.txt", "texts")

    with pytest.warns(UserWarning, match="1 file"):
        client.run("count-words", data=texts / "a.txt")


def test_nothing_is_created_for_a_wrong_path(client, gateway, tmp_path):
    with pytest.raises(UMRSError) as refused:
        client.run("count-words", data=tmp_path / "missing")

    assert refused.value.code == "input_missing"
    assert gateway.store.buckets == set()


def test_a_failed_run_raises_with_its_id_and_reason(client, gateway, tmp_path):
    gateway.states = ["running", "failed"]
    gateway.error = "step count: out of memory"

    with pytest.raises(UMRSError, match="out of memory") as failed:
        client.run("count-words", download=tmp_path / "out")

    assert (failed.value.code, failed.value.run_id) == ("run_failed", RUN)
    assert gateway.count("GET", "/files/download") == 0


def test_a_timeout_names_the_run_that_goes_on(client, gateway, pauses):
    gateway.states = ["running"]

    with pytest.raises(UMRSError, match="It goes on") as stopped:
        client.run("count-words", timeout=3)

    assert (stopped.value.code, stopped.value.run_id) == ("wait_timeout", RUN)
    assert sum(pauses) == 3


@pytest.mark.parametrize("status", [0, 502, 429])
def test_a_timeout_is_kept_while_the_gateway_does_not_answer(client, monkeypatch, pauses, status):
    limits = []

    def silent(transport, _run_id):
        limits.append(transport.config.timeout)
        return HTTPResult(status, {"message": "nothing"})

    monkeypatch.setattr(session.workflow_http, "status", silent)

    with pytest.raises(UMRSError, match="It goes on") as stopped:
        client.wait(RUN, timeout=5)

    assert (stopped.value.code, stopped.value.run_id) == ("wait_timeout", RUN)
    assert sum(pauses) == 5
    assert limits == [5, 4, 2, 1]


def test_the_wait_survives_a_server_restart(client, gateway):
    gateway.refusals = [("GET", f"/executions/{RUN}", 502)] * 3

    assert client.wait(RUN)["status"] == "succeeded"


def test_a_start_without_an_answer_is_not_repeated(client, monkeypatch, pauses):
    calls = []
    monkeypatch.setattr(
        session.workflow_http,
        "run",
        lambda *_args: calls.append(1) or HTTPResult(0, {"message": "timed out"}),
    )

    with pytest.raises(UMRSError, match="look for a new run before a second try") as refused:
        client.start("count-words")

    assert (len(calls), refused.value.http_status, refused.value.code) == (1, 0, None)


def test_a_download_folder_that_cannot_be_made_stops_before_the_run(client, gateway, texts):
    with pytest.raises(UMRSError) as refused:
        client.run("count-words", data=texts, download=texts / "a.txt")

    assert refused.value.code == "output_unwritable"
    assert gateway.requests == []


# -- the single calls --------------------------------------------------------


def test_upload_returns_keys_and_skips_what_the_server_has(client, gateway, texts):
    bucket = client.create_bucket("scans")
    first = client.upload(bucket, texts, "/in/")
    (texts / "b.txt").write_text("THREE", encoding="utf-8")  # the same size

    second = client.upload(bucket, texts, "in")

    assert first == second == ["in/a.txt", "in/b.txt"]
    assert gateway.count("POST", "/files/upload") == 3
    assert gateway.store.objects[(bucket, "in/b.txt")] == b"THREE"


def test_two_files_for_one_key_are_refused(client, texts, tmp_path):
    (tmp_path / "a.txt").write_text("other", encoding="utf-8")

    with pytest.raises(UMRSError) as refused:
        client.upload("b", [texts / "a.txt", tmp_path / "a.txt"])

    assert refused.value.code == "input_conflict"


def test_download_finds_the_bucket_of_the_run(client, gateway, tmp_path):
    gateway.states = ["succeeded"]
    client.start("count-words", {"bucket": client.create_bucket("count-words")})

    assert len(client.download(RUN, tmp_path / "out")) == 2


def test_download_of_a_run_without_a_bucket_says_so(client, gateway, tmp_path):
    client.start("count-words")

    with pytest.raises(UMRSError, match="used no bucket") as refused:
        client.download(RUN, tmp_path / "out")

    assert (refused.value.code, refused.value.run_id) == ("no_output_files", RUN)


def test_cancel_and_results(client):
    assert client.cancel(RUN)["status"] == "cancelled"
    assert client.results(RUN)["results"]["steps"] == {"count": {"words": 3}}


def test_native_result_manifest_and_job_receipt(client, gateway, monkeypatch):
    manifest = {
        "schema_version": 1,
        "execution_id": "wf/1",
        "status": "failed",
        "partial": True,
        "error": "segment: out of memory",
        "steps": [{"name": "segment", "status": "failed", "error": "out of memory"}],
        "outputs": [
            {
                "bucket": "results",
                "key": "runs/wf-1/segment/mask.png",
                "partial": True,
                "size_bytes": None,
            }
        ],
        "outputs_total": 1,
        "warnings": [{"section": "outputs", "reason": "partial output"}],
    }
    receipt = {
        "job_id": "job/1",
        "status": "failed",
        "error": "segment: out of memory",
        "outputs": [{"name": "mask.png", "source_ref": "s3://results/mask.png"}],
        "result_manifest": manifest,
        "warnings": [{"section": "artifacts", "reason": "not stored"}],
    }
    requests = []

    def answer(request):
        requests.append(request)
        body = manifest if "/manifest" in request.full_url else receipt
        return HTTPResult(200, body)

    monkeypatch.setattr(client._transport, "_open", answer)

    assert client.manifest("wf/1", limit=2, cursor="next cursor") == manifest
    assert client.job_receipt("job/1") == receipt
    assert [(request.get_method(), request.full_url) for request in requests] == [
        (
            "GET",
            f"{gateway.url}/gw/workflows/executions/wf%2F1/manifest"
            "?limit=2&cursor=next+cursor",
        ),
        ("GET", f"{gateway.url}/gw/jobs/job%2F1/receipt"),
    ]
    assert all(request.data is None for request in requests)


def _assert_manifest_rejections(client, pages, tmp_path, first_key):
    for name, manifest in (
        ("empty", {"outputs": []}),
        (
            "unsupported",
            {"outputs": [{"bucket": BUCKET, "key": first_key, "storage": "run_record"}]},
        ),
    ):
        pages[None] = manifest
        rejected = tmp_path / name
        with pytest.raises(UMRSError, match="no downloadable object-store outputs") as refused:
            client.download_manifest(RUN, rejected)
        assert refused.value.code == "no_downloadable_outputs"
        assert not rejected.exists()


def test_download_manifest_uses_declared_output_files(monkeypatch, tmp_path):
    first_key = f"runs/{RUN}/first.txt"
    second_key = f"runs/{RUN}/nested/second.txt"
    unrelated_key = f"runs/{RUN}/unrelated.txt"
    pages = {
        None: {
            "execution_id": RUN,
            "outputs": [{"bucket": BUCKET, "key": first_key, "storage": "object_store"}],
            "outputs_total": 2,
            "next_cursor": "page-2",
        },
        "page-2": {
            "execution_id": RUN,
            "outputs": [{"bucket": BUCKET, "key": second_key, "storage": "object_store"}],
            "outputs_total": 2,
            "next_cursor": None,
        },
    }
    manifest_requests = []

    def manifest_routes(app):
        @app.get("/umrs/workflows/executions/{run_id}/manifest")
        def native_manifest(run_id: str, limit: int = 100, cursor: str | None = None):
            assert run_id == RUN
            manifest_requests.append((limit, cursor))
            return pages[cursor]

    with running_gateway(monkeypatch, manifest_routes) as gateway:
        client = umrs.client.connect(gateway_url=gateway.url, token=TOKEN)
        assert client.create_bucket("count-words", "demo") == BUCKET
        gateway.store.objects.update(
            {
                (BUCKET, first_key): b"first",
                (BUCKET, second_key): b"second",
                (BUCKET, unrelated_key): b"unrelated",
            }
        )
        dest = tmp_path / "manifest"

        written = client.download_manifest(RUN, dest)

        assert written == [dest / first_key, dest / second_key]
        assert [path.read_bytes() for path in written] == [b"first", b"second"]
        assert not (dest / unrelated_key).exists()
        assert manifest_requests == [(100, None), (100, "page-2")]
        assert gateway.requests[-4:] == [
            ("GET", f"/gw/workflows/executions/{RUN}/manifest"),
            ("GET", f"/gw/workflows/executions/{RUN}/manifest"),
            ("GET", f"/gw/files/download/{first_key}"),
            ("GET", f"/gw/files/download/{second_key}"),
        ]

        _assert_manifest_rejections(client, pages, tmp_path, first_key)


def test_a_refusal_carries_status_code_and_request_id(client, monkeypatch):
    refusal = HTTPResult(403, {"message": "needs a plan"}, "workflows.plan_required", "req-7")
    monkeypatch.setattr(session.workflow_http, "run", lambda *_args: refusal)

    with pytest.raises(UMRSError, match="needs a plan") as refused:
        client.start("count-words")

    problem = refused.value
    assert (problem.http_status, problem.code, problem.request_id) == (
        403,
        "workflows.plan_required",
        "req-7",
    )


def test_the_bucket_is_named_after_the_project_of_the_token(gateway):
    def opened(claims):
        body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        return umrs.client.connect(gateway_url=gateway.url, token=f"h.{body}.s")

    assert opened({"project_id": "demo"})._token_project() == "demo"
    with pytest.raises(UMRSError) as refused:
        opened({}).create_bucket("scans")
    assert refused.value.code == "project_missing"


# -- where the data goes -----------------------------------------------------


def test_declared_inputs_of_all_steps_once():
    declared = run_inputs.declared_inputs(
        {
            "steps": [
                {"stage_inputs": {"prefixes": ["a/", "s3://other/x"], "params": ["p"]}},
                {"stage_inputs": {"prefixes": ["a/", "b/"]}},
                {"stage_inputs": None},
                "broken",
            ]
        }
    )

    assert (declared.prefixes, declared.params) == (("a/", "b/"), ("p",))


@pytest.mark.parametrize("declared", [Declared(), Declared(prefixes=("a/",), params=("p",))])
def test_data_without_a_place_is_refused(declared):
    with pytest.raises(UMRSError) as refused:
        run_inputs.input_groups("x", declared)

    assert refused.value.code == "destination_missing"


def test_a_parameter_and_data_for_it_conflict():
    groups = run_inputs.input_groups("x", Declared(params=("p",)))

    with pytest.raises(UMRSError, match="use one"):
        run_inputs.refuse_param_conflicts(groups, {"p": ["k"]})


def _assert_source_import_text(command, gateway):
    gateway.answer = HTTPResult(
        202, {"status": "queued", "job_id": "job-import", "files": 2}
    )
    code, out, err = command(
        "source",
        "import",
        "src/a ?",
        "--path",
        "images/a.txt",
        "--path",
        "images/b.txt",
        "--bucket",
        "alice-data",
        "--prefix",
        "incoming",
        "--batch-id",
        "batch-7",
    )

    assert code == 0, err
    request = gateway.sent[-1]
    assert request.get_method() == "POST"
    assert request.full_url == (
        "https://gateway.example/site/gw/sources/src%2Fa%20%3F/import"
    )
    assert json.loads(request.data) == {
        "paths": ["images/a.txt", "images/b.txt"],
        "bucket": "alice-data",
        "prefix": "incoming",
        "batch_id": "batch-7",
    }
    assert "job-import" in out
    assert "queued" in out
    assert "completed" not in out.lower()


def _assert_source_import_json(command, gateway):
    code, out, err = command(
        "source",
        "import",
        "src/a ?",
        "--path",
        "images/a.txt",
        "--bucket",
        "alice-data",
        "--json",
    )

    assert code == 0, err
    assert json.loads(out) == {
        "status": "queued",
        "job_id": "job-import",
        "files": 2,
    }
    assert json.loads(gateway.sent[-1].data) == {
        "paths": ["images/a.txt"],
        "bucket": "alice-data",
    }


def test_source_import_command_queues_server_lane_job(source_import_cli):
    command, gateway = source_import_cli

    code, _out, _err = command("source", "import", "src/a ?", "--bucket", "alice-data")

    assert code == 2
    assert gateway.sent == []

    _assert_source_import_text(command, gateway)
    _assert_source_import_json(command, gateway)


def test_source_import_forwards_recursive_flag(source_import_cli):
    command, gateway = source_import_cli
    gateway.answer = HTTPResult(
        202, {"status": "queued", "job_id": "job-recursive", "files": 2}
    )
    arguments = (
        "source",
        "import",
        "src/a ?",
        "--path",
        "images/a.txt",
        "--path",
        "images/b.txt",
        "--bucket",
        "alice-data",
        "--prefix",
        "incoming",
        "--batch-id",
        "batch-7",
    )
    expected = {
        "paths": ["images/a.txt", "images/b.txt"],
        "bucket": "alice-data",
        "prefix": "incoming",
        "batch_id": "batch-7",
    }

    code, out, err = command(*arguments, "--recursive")

    assert code == 0, err
    assert "job-recursive" in out
    assert len(gateway.sent) == 1
    assert json.loads(gateway.sent[0].data) == {**expected, "recursive": True}

    gateway.sent.clear()
    code, out, err = command(*arguments)

    assert code == 0, err
    assert "job-recursive" in out
    assert len(gateway.sent) == 1
    assert json.loads(gateway.sent[0].data) == expected


def _assert_source_tree_final_page(command, arguments, reply):
    code, out, err = command(*arguments)

    assert code == 0, err
    assert "Next offset" not in out
    assert "continue with --offset" not in out

    code, out, err = command(*arguments, "--json")

    assert code == 0, err
    assert json.loads(out) == reply


def _assert_source_tree_rejects_pagination(command, gateway, option, value):
    gateway.sent.clear()
    code, _out, err = command("source", "tree", "src-1", option, value)

    assert code == 2
    assert option in err
    assert gateway.sent == []


def test_source_tree_forwards_pagination_and_reports_next_offset(source_import_cli):
    command, gateway = source_import_cli
    reply = {
        "status": "ok",
        "source_id": "src/a ?",
        "path": "images/a b?",
        "entries": [{"name": "c.txt", "path": "images/a b?/c.txt", "is_dir": False}],
        "next_offset": 7,
    }
    gateway.answer = HTTPResult(200, reply)
    arguments = (
        "source", "tree", "src/a ?", "--path", "images/a b?",
        "--limit", "3", "--offset", "4",
    )

    code, out, err = command(*arguments)

    assert code == 0, err
    assert gateway.sent[-1].full_url == (
        "https://gateway.example/site/gw/sources/src%2Fa%20%3F/tree"
        "?path=images%2Fa+b%3F&limit=3&offset=4"
    )
    assert "Next offset: 7" in out
    assert "--offset 7" in out

    final_reply = {**reply, "next_offset": None}
    gateway.answer = HTTPResult(200, final_reply)
    _assert_source_tree_final_page(command, arguments, final_reply)

    gateway.answer = HTTPResult(200, reply)
    gateway.sent.clear()
    code, _out, err = command(
        "source", "tree", "src/a ?", "--path", "images/a b?"
    )

    assert code == 0, err
    assert gateway.sent[-1].full_url == (
        "https://gateway.example/site/gw/sources/src%2Fa%20%3F/tree"
        "?path=images%2Fa+b%3F"
    )

    for option, value in (("--limit", "0"), ("--limit", "1001"), ("--offset", "-1")):
        _assert_source_tree_rejects_pagination(command, gateway, option, value)


# -- the public surface ------------------------------------------------------


def test_the_public_names_are_these():
    assert umrs.client.__all__ == [
        "RunResult",
        "Session",
        "UMRSClient",
        "UMRSError",
        "connect",
        "main",
    ]
    for name in umrs.client.__all__:
        assert getattr(umrs.client, name).__name__ == name
    with pytest.raises(AttributeError):
        _ = umrs.client.no_such_name


_IMPORT_CHECK = """
import json, sys
import umrs.client
early = sorted(name for name in sys.modules if name.startswith("umrs."))
session = umrs.client.connect(gateway_url="http://127.0.0.1:9", token="t")
umrs.client.UMRSError
try:
    session.status("wf-1")
except umrs.client.UMRSError as problem:
    assert problem.http_status == 0
print(json.dumps([early, sorted(sys.modules)]))
"""


def test_the_client_loads_no_server_code():
    done = subprocess.run(
        [sys.executable, "-c", _IMPORT_CHECK], capture_output=True, text=True, check=True
    )
    early, loaded = json.loads(done.stdout)

    assert early == ["umrs.client"]
    heavy = {"r4", "mcp", "torch", "zmq", "boto3", "botocore", "fastapi", "psycopg2", "httpx"}
    assert heavy.isdisjoint(name.split(".")[0] for name in loaded)
    parts = {name.split(".")[1] for name in loaded if name.startswith("umrs.")}
    assert parts == {"client", "shared"}
