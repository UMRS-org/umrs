"""``umrs model register --from`` and ``umrs model run`` (plan step B2).

The command, the HTTPS routes, the catalog code, the generated workflow, the
runner and the step are real. The table, the object store and the container
are fakes. The example is the one of the user guide.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import test_model_script_step as step_tests
from botocore.exceptions import ClientError
from tests import test_client_run_command as run_tests
from tests.client_gateway_support import TOKEN, MemoryStore, running_gateway
from tests.model_catalog_fake import FakeCatalog, catalog_store
from umrs.api import buckets as buckets_api
from umrs.api import models as models_api
from umrs.api import workflows as wf
from umrs.client import model_folder, model_http, session
from umrs.client.control_commands import build_control_command_parser
from umrs.client.errors import UMRSError
from umrs.client.model_script import register_fields
from umrs.client.transport import HTTPResult
from umrs.model_registry.script_workflow import _MODEL_NAME_RE
from umrs.shared.storage import user_buckets

umrs = run_tests.umrs  # the command line, as in the tests of `workflow run`

GUIDE = Path(__file__).parents[1] / "doc" / "user_guide.md"
MODELS, RUNS = "alice.demo.models", "alice.demo.m-runs"


SCRIPT = {
    "file": "run_model.py",
    "input": {"prefix": "inputs/"},
    "output": {"globs": ["outputs/*"]},
}


def _example(language: str) -> str:
    """The first code block of *language* in the guide's section 12."""
    section = GUIDE.read_text(encoding="utf-8").split("\n## 12. ")[1].split("\n## ")[0]
    return re.search(rf"```{language}\n(.*?)```", section, re.DOTALL).group(1)


class Store(MemoryStore):
    """What the copy into and out of the sandbox needs as well."""

    def head_object(self, Bucket, Key):  # noqa: N803 - the names of boto3
        return super().head_object(Bucket, Key) | {
            "ETag": step_tests.etag(self.objects[(Bucket, Key)])
        }

    def list_objects_v2(self, *, Bucket, **kwargs):  # noqa: N803
        page = super().list_objects_v2(Bucket=Bucket, **kwargs)
        for row in page["Contents"]:
            row["ETag"] = step_tests.etag(self.objects[(Bucket, row["Key"])])
        return page

    def put_object(self, *, Bucket, Key, Body, **_):  # noqa: N803
        self.objects[(Bucket, Key)] = Body if isinstance(Body, bytes) else Body.read()

    def get_object(self, Bucket, Key, IfMatch=None):  # noqa: N803
        if IfMatch not in (None, step_tests.etag(self.objects[(Bucket, Key)])):
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "GetObject")
        return super().get_object(Bucket, Key)


@pytest.fixture
def catalog() -> FakeCatalog:
    return FakeCatalog()


@pytest.fixture
def gateway(monkeypatch, tmp_path, catalog):
    """The test gateway with the real model, package and trigger routes."""
    clock = run_tests.SimpleNamespace(sleep=lambda _seconds: None, monotonic=lambda: 0.0)
    monkeypatch.setattr(run_tests.errors, "time", clock)
    monkeypatch.setattr(session, "time", clock)
    monkeypatch.setattr(session.Session, "_token_project", lambda _self: "demo")
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "state").mkdir()
    monkeypatch.setattr("umrs.server.step_reaper.durable_job_store", lambda: None)

    def real_routes(app):
        app.include_router(models_api.router)
        app.dependency_overrides[models_api.get_model_store] = lambda: catalog_store(catalog)
        ends = ("/{workflow_name}/package", "/{workflow_name}/trigger")
        app.router.routes.extend(r for r in wf.router.routes if r.path.endswith(ends))

    monkeypatch.setattr("tests.client_gateway_support.MemoryStore", Store)
    with running_gateway(monkeypatch, real_routes) as running:
        running.dispatched = []

        def only_note(resolved, _session):
            running.dispatched.append(resolved)
            return {"status": "ok", "execution_id": run_tests.RUN, "job_id": None}

        monkeypatch.setattr(wf, "_dispatch_trigger", only_note)
        running.states = ["succeeded"]
        yield running


@pytest.fixture
def files(tmp_path):
    """The example of the guide, and one input file."""
    model, data = tmp_path / "linear-demo", tmp_path / "mydata"
    model.mkdir()
    data.mkdir()
    (model / "run_model.py").write_text(_example("python"))
    (model / "weights.json").write_text(_example("json"))
    (tmp_path / "entry.yaml").write_text(_example("yaml"))
    (data / "a.csv").write_text("x\n1\n2.5\n")
    return run_tests.SimpleNamespace(model=model, data=data, entry=tmp_path / "entry.yaml")


@pytest.fixture
def register(umrs, files):
    def command(*extra):
        return umrs.command(
            "--output", "json", "model", "register", "linear-demo", "--type", "science",
            "--script-file", str(files.entry), "--from", str(files.model), *extra,
        )  # fmt: skip

    return command


@pytest.fixture
def client(gateway):
    return session.connect(gateway_url=gateway.url, token=TOKEN)


# -- the whole way -------------------------------------------------------------


def _run_now(tmp_path, monkeypatch, gateway, resolved) -> dict:
    """Run a started workflow with the real runner and step."""
    workflow = json.loads(Path(resolved.entry["source_path"], "workflow.json").read_text())
    record = step_tests.run_on_podman(
        tmp_path, monkeypatch, workflow, gateway.store, resolved.params
    )
    gateway.states, gateway.error = [record.status], record.error
    gateway.started.append(resolved.params)
    return {"status": "ok", "execution_id": record.execution_id, "job_id": None}


def test_the_example_of_the_guide_runs_from_register_to_the_results(
    umrs, gateway, files, register, tmp_path, monkeypatch
):
    """Register, generate, copy in, run the script in a process, copy out."""
    monkeypatch.setattr(
        wf,
        "_dispatch_trigger",
        lambda resolved, _session: _run_now(tmp_path, monkeypatch, gateway, resolved),
    )
    code, out, _err = register()
    assert code == 0, out

    code, out, err = umrs.command(
        "model", "run", "linear-demo", "--data", str(files.data),
        "--download", str(tmp_path / "results"), "--params", '{"scale": 10}',
    )  # fmt: skip

    assert code == 0, out
    results = tmp_path / "results" / "model" / "a_pred.csv"
    assert results.read_text().split() == ["x,y", "1.0,30.0", "2.5,60.0"]
    (key,) = gateway.started[0]["inputs"]
    assert re.fullmatch(r"input-[0-9a-f]{12}/inputs/a\.csv", key)
    assert gateway.store.keys(RUNS) == [key]
    assert "1 downloaded" in out
    assert "workflow: model.linear-demo@1.0.0-e" in err


def test_a_later_run_does_not_change_the_input_of_a_waiting_one(
    gateway, client, files, register, tmp_path, monkeypatch
):
    """Two starts with one file name; the first one runs after the second start."""
    register()
    for x in (1, 100):
        (files.data / "a.csv").write_text(f"x\n{x}\n")
        client.run_model("linear-demo", data=files.data)
    _run_now(tmp_path, monkeypatch, gateway, gateway.dispatched[0])
    assert gateway.states == ["succeeded"], gateway.error
    result = gateway.store.objects[(f"{RUNS}-output", f"runs/{step_tests.RUN}/model/a_pred.csv")]
    assert result.split() == [b"x,y", b"1.0,3.0"]


# -- run -----------------------------------------------------------------------


def test_the_default_bucket_fits_also_with_long_names(gateway, client, files, catalog, monkeypatch):
    """A model that can be registered can be run: no name is cut or refused."""
    user, project = "firstname.lastname@example.org", "ocean-temps"
    real = buckets_api.bucket_name
    monkeypatch.setattr(buckets_api, "bucket_name", lambda _o, p, a: real(user, p, a))
    monkeypatch.setattr(session.Session, "_token_project", lambda _self: project)
    name = "n" * 122
    client.register_model(name, files.model, SCRIPT)
    assert client.run_model(name, data=files.data).status == "succeeded"
    assert gateway.dispatched[0].params["bucket"].endswith(".ocean-temps.m-runs")

    monkeypatch.setattr(session.Session, "_token_project", lambda _self: "p" * 42)
    for call in (
        lambda: client.run_model(name, data=files.data),
        lambda: client.register_model("m", files.model, SCRIPT),
    ):
        with pytest.raises(
            UMRSError, match=r"longer than 56 characters\. Name a bucket .* --bucket"
        ):
            call()


def test_hidden_files_of_an_input_folder_are_left_out_and_named(
    umrs, gateway, client, files, register
):
    """The same rule as for the model folder. A file that is named is sent."""
    register()
    for name in (".DS_Store", ".env"):
        (files.data / name).write_text("A=1")
    code, out, err = umrs.command("model", "run", "linear-demo", "--data", str(files.data))
    assert code == 0, out
    assert "warning: Hidden files and caches are not sent: .DS_Store, .env\n" in err
    sent = gateway.store.keys(RUNS)
    assert [key.rsplit("/", 1)[-1] for key in sent] == ["a.csv"]
    with pytest.warns(UserWarning, match="Hidden files") as caught:
        client.run_model("linear-demo", data=files.data)
    assert caught[0].filename == __file__
    client.run_model("linear-demo", data=files.data / ".env")
    assert gateway.dispatched[-1].params["inputs"][0].endswith("/inputs/.env")


def test_a_folder_of_only_hidden_files_says_what_was_left_out(umrs, files, register):
    register()
    hidden = files.data.parent / "hidden"
    (hidden / ".git").mkdir(parents=True)
    (hidden / ".env").write_text("A=1")
    (hidden / ".git" / "HEAD").write_text("x")
    code, out, _err = umrs.command("model", "run", "linear-demo", "--data", str(hidden))
    assert code == 1
    named = out.split("holds no files. Hidden files and caches are not sent: ")[1]
    assert sorted(named.split(". ")[0].split(", ")) == [".env", ".git"]
    assert "To send one, name the file itself" in out


def test_each_input_file_is_read_at_most_twice(gateway, client, files, register, monkeypatch):
    """Once for its digest and once to send it; a second run sends nothing."""
    register()
    target, opened, real = files.data / "a.csv", [], Path.open

    def counting(self, *args, **kwargs):
        if self == target:
            opened.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting)
    client.run_model("linear-demo", data=files.data)
    first = len(opened)
    client.run_model("linear-demo", data=files.data)
    assert (first, len(opened) - first) == (2, 1)


def test_register_refuses_a_name_exactly_when_run_would():
    """Both default buckets have the user and the project in their name."""
    for length in range(1, 60):
        fits = []
        for alias in (session._MODELS, session._MODEL_RUNS):
            try:
                user_buckets.bucket_name("firstname.lastname@example.org", "p" * length, alias)
                fits.append(True)
            except user_buckets.UserBucketError:
                fits.append(False)
        assert fits[0] == fits[1], length


def test_the_same_input_is_sent_once(gateway, client, files, register):
    register()
    before = gateway.count("POST", "/files/upload")
    for _ in range(2):
        client.run_model("linear-demo", data=files.data)
    assert gateway.count("POST", "/files/upload") == before + 1
    first, second = (run.params["inputs"] for run in gateway.dispatched)
    assert first == second


def _change(gateway, text: bytes) -> bytes:
    """Put another script into the stored folder; returns the old one."""
    key = next(k for k in gateway.store.objects if k[1].endswith("/run_model.py"))
    old = gateway.store.objects[key]
    gateway.store.objects[key] = text
    return old


def _register_again(client, catalog) -> None:
    """What the owner does after a change of the folder: record it anew."""
    ((model_id, row),) = catalog.rows.items()
    ref = {key: row["model_ref_json"][key] for key in ("type", "bucket", "key")}
    path = f"/umrs/models/{model_id}"
    assert client._transport.request("PATCH", path, json_body={"model_ref": ref}).ok


def test_exactly_the_answered_version_is_started(gateway, client, catalog, files, register):
    """Also when the catalog holds a higher one: versions have no order."""
    register()
    old = None
    started = []
    for text in (None, b"# other\n", None):
        if text or old:
            old = _change(gateway, text or old)
            with pytest.raises(UMRSError, match="changed after registration. Register"):
                client.run_model("linear-demo", data=files.data)
            _register_again(client, catalog)
        result = client.run_model("linear-demo", data=files.data)
        started.append(gateway.dispatched[-1].entry["version"])
        assert result.workflow == f"model.linear-demo@{started[-1]}"
        assert ("POST", f"/gw/workflows/{result.workflow}/trigger") in gateway.requests
    assert started[0] == started[2] != started[1]


def test_the_script_parameters_and_the_bucket_are_kept_apart(gateway, client, files, register):
    register()
    own = client.create_bucket("own")
    client.run_model("linear-demo", data=files.data, params={"scale": 2}, bucket=own)
    sent = gateway.dispatched[-1].params
    assert {key: sent[key] for key in ("bucket", "inputs", "parameters")} == {
        "bucket": own,
        "inputs": gateway.store.keys(own),
        "parameters": {"scale": 2},
    }
    with pytest.raises(UMRSError, match="scal"):  # a mistyped name does not pass silently
        client.run_model("linear-demo", data=files.data, params={"scal": 2})


def test_a_model_is_found_by_name_or_id_and_never_guessed(gateway, client, files, register):
    model_id = json.loads(register()[1])["model_id"]
    client.run_model(model_id, data=files.data)
    assert json.loads(register("--scope", "project", "--project-id", "demo")[1])["status"] == "ok"
    with pytest.raises(UMRSError) as caught:
        client.run_model("linear-demo", data=files.data)
    assert caught.value.code == "model_ambiguous"
    assert model_id in caught.value.message
    with pytest.raises(UMRSError) as caught:
        client.run_model("other", data=files.data)
    assert caught.value.code == "model_not_found"
    assert len(gateway.dispatched) == 1


def test_every_page_of_the_model_list_is_read():
    rows = [{"model_id": f"mdl-{n}", "name": f"m{n}"} for n in range(5)]
    asked = []

    def request(_method, _path, params):
        asked.append(params["offset"])
        page = rows[params["offset"] : params["offset"] + 2]
        return HTTPResult(200, {"models": page, "total": 5}, {})

    assert model_http.find(run_tests.SimpleNamespace(request=request), "m4") == "mdl-4"
    assert asked == [0, 2, 4]


def test_a_run_without_data_is_refused_before_any_request(umrs, gateway):
    code, out, _err = umrs.command("model", "run", "linear-demo")
    assert (code, gateway.requests) == (1, [])
    assert "--data PATH" in out


@pytest.mark.parametrize("command", [("run", "m", "--data", "x"), ("register", "m", "--from", "x")])
def test_both_commands_need_the_gateway(umrs, gateway, command):
    code, out, _err = umrs.command(
        "--output", "json", "--server-ip", "127.0.0.2", "model", *command
    )
    assert (code, json.loads(out)["code"]) == (1, "server_not_used")
    umrs.connection.gateway_url = None
    code, out, _err = umrs.command("--output", "json", "model", *command)
    assert (code, json.loads(out)["code"]) == (1, "not_configured")
    assert gateway.requests == []


# -- register ------------------------------------------------------------------


def test_the_folder_goes_to_a_place_named_by_its_content(gateway, catalog, files, register):
    (files.model / "deep").mkdir()
    (files.model / "deep" / "w.bin").write_bytes(b"\x00\x01")

    code, out, _err = register("--description", "d")

    reply = json.loads(out)
    prefix = reply["model_ref"]["key"]
    assert (code, reply["status"], reply["model_status"]) == (0, "ok", "available")
    recorded = reply["model_ref"].pop("folder_state")
    assert reply["model_ref"] == {"type": "s3_ref", "bucket": MODELS, "key": prefix}
    assert set(recorded) == {"script_sha256", "files_sha256", "listing_sha256"}
    assert re.fullmatch(r"models/linear-demo/[0-9a-f]{12}/", prefix)
    names = ("deep/w.bin", "run_model.py", "weights.json")
    assert gateway.store.keys(MODELS) == [prefix + name for name in names]
    (row,) = catalog.rows.values()
    assert (row["description"], row["script"]["file"]) == ("d", "run_model.py")


def test_the_digest_follows_names_and_contents(files):
    def digest():
        found = model_folder.read_folder(files.model, "run_model.py")
        return model_folder.folder_digest(model_folder.file_digests(found.files))

    first = digest()
    os.utime(files.model / "weights.json", (1, 1))
    (files.model / "__pycache__").mkdir()
    (files.model / "__pycache__" / "x.pyc").write_bytes(b"1")
    (files.model / "stray.pyc").write_bytes(b"1")  # the server would refuse it
    assert digest() == first
    (files.model / "weights.json").rename(files.model / "w.json")
    renamed = digest()
    (files.model / "w.json").write_text("{}")
    assert len({first, renamed, digest()}) == 3


def test_a_named_bucket_is_used_and_the_same_files_are_sent_once(gateway, client, register):
    own = client.create_bucket("own")
    register("--bucket", own)
    code, out, _err = register("--bucket", own)
    reply = json.loads(out)
    assert (code, reply["code"]) == (1, "models.conflict")
    assert reply["message"].endswith("first run `umrs model delete linear-demo --scope user`")
    assert gateway.count("POST", "/files/upload") == 2
    assert MODELS not in gateway.store.buckets


PROJECT = ("--scope", "project", "--project-id", "demo")


def test_the_advice_after_a_conflict_deletes_the_model_in_the_way(umrs, catalog, register):
    """Not the user's own model of the same name."""
    for extra in ((), PROJECT):
        assert register(*extra)[0] == 0
    message = json.loads(register(*PROJECT)[1])["message"]
    command = re.search(r"`umrs (.*)`", message).group(1).split()
    code, out, _err = umrs.command(*command, "--force")
    assert code == 0, out
    assert [row["scope"] for row in catalog.rows.values()] == ["user"]
    assert register(*PROJECT)[0] == 0


def test_delete_takes_an_id(umrs, catalog, register):
    model_id = json.loads(register(*PROJECT)[1])["model_id"]
    assert umrs.command("model", "delete", model_id, "--force")[0] == 0
    assert catalog.rows == {}


def test_delete_by_id_needs_no_list(umrs, catalog, register, monkeypatch):
    """The list has pages; an id is deleted wherever it would be."""
    model_id = json.loads(register()[1])["model_id"]

    def no_list(*_args, **_kwargs):
        raise AssertionError("an id is not looked up in the list")

    monkeypatch.setattr(run_tests.client_umrs, "_http_model_list", no_list)
    code, out, _err = umrs.command("model", "delete", "mdl-000000000000", "--force")
    assert code == 1
    assert "not found in user scope" not in out
    assert "Model not found: mdl-000000000000" in out
    assert umrs.command("model", "delete", model_id, "--force")[0] == 0
    assert catalog.rows == {}


def test_a_name_that_starts_like_an_id_is_deleted_by_its_name(umrs, files, catalog):
    def register(name):
        return umrs.command(
            "--output", "json", "model", "register", name, "--type", "science",
            "--script-file", str(files.entry), "--from", str(files.model),
        )  # fmt: skip

    assert register("mdl-demo")[0] == 0
    message = json.loads(register("mdl-demo")[1])["message"]
    command = re.search(r"`umrs (.*)`", message).group(1).split()
    code, out, _err = umrs.command(*command, "--force")
    assert code == 0, out
    assert catalog.rows == {}
    code, out, _err = register("mdl-0123456789ab")
    assert (code, json.loads(out)["code"]) == (1, "model_name_invalid")
    assert "the form of a model id" in json.loads(out)["message"]
    assert catalog.rows == {}


@pytest.mark.parametrize("name", ["mdl-0123456789ab", " mdl-0123456789ab"])
def test_register_without_a_folder_refuses_a_name_of_the_id_form(umrs, catalog, name):
    """``model delete`` would take that name as an id."""
    code, out, _err = umrs.command(
        "--output", "json", "model", "register", name, "/models/m", "--type", "llm",
    )  # fmt: skip
    assert code == 1, out
    assert "the form of a model id" in json.loads(out)["message"]
    assert catalog.rows == {}


ID_FORM = "mdl-0123456789ab"


@pytest.mark.parametrize(
    "argv",
    [
        ("download", "org/some-model", "--name", ID_FORM),
        ("download", "org/some-model", "--name", ID_FORM, "--server-side"),
        ("download", f"org/{ID_FORM}"),
        ("upload", "{model}", "--name", ID_FORM),
    ],
)
def test_download_and_upload_refuse_a_name_of_the_id_form(umrs, files, tmp_path, monkeypatch, argv):
    """They register the model too: before anything is fetched, copied or sent."""
    sent = []

    class Control:
        def __init__(self, *_args, **_kwargs):
            pass

        def register_model(self, **fields):
            sent.append(fields["name"])
            return {"status": "ok"}

        download_model_server_side = register_model

    cli = run_tests.client_umrs
    monkeypatch.setattr(cli, "UMRSControlAPI", Control)
    monkeypatch.setattr(cli, "_bootstrap_curve_session_or_exit", lambda _connection: None)
    queue = run_tests.SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(cli, "_open_control_queue", lambda _connection: queue)
    umrs.connection.server_host, umrs.connection.control_port = "server.test", 1
    staging = tmp_path / "staging"
    (staging / ID_FORM).mkdir(parents=True)  # never downloaded: it is there
    (staging / ID_FORM / "w.bin").write_bytes(b"w")
    argv = tuple(word.format(model=files.model) for word in argv)
    code, out, _err = umrs.command(
        "--output", "json", "--no-check-server", "model", *argv, "--staging-dir", str(staging),
    )  # fmt: skip
    assert code == 1, out
    assert "the form of a model id" in out
    assert sent == []


def test_the_server_refuses_a_name_of_the_id_form(gateway, client, catalog):
    """For every client, also an older one."""
    body = {"name": f" {ID_FORM}", "scope": "user", "storage_ref": "/models/m"}
    refused = client._transport.request("POST", "/umrs/models", json_body=body)
    assert refused.status == 400
    assert "the form of a model id" in json.dumps(refused.body)
    assert catalog.rows == {}


def test_delete_never_guesses_between_two_projects():
    rows = [
        {"model_id": f"mdl-{n}", "name": "m", "scope": "project", "project_id": f"p{n}"}
        for n in (1, 2)
    ]
    choose = run_tests.client_umrs._model_to_delete
    with pytest.raises(ValueError, match=r"Use an id: mdl-1 \(project p1\), mdl-2 \(project p2\)"):
        choose(rows, "m", "project")
    assert choose(rows, "mdl-2", "user") is rows[1]


def test_the_token_of_the_environment_is_enough_to_replace_a_model(umrs, catalog, register):
    """``list`` and ``delete`` read only the saved token, unlike ``run``."""
    assert register()[0] == 0
    code, out, _err = umrs.command("model", "list")
    assert (code, "linear-demo" in out) == (0, True), out
    code, out, _err = umrs.command("model", "delete", "linear-demo", "--force")
    assert (code, catalog.rows) == (0, {}), out
    assert register()[0] == 0


def test_what_is_left_out_is_named(gateway, client, files, register):
    """Also from Python, where nobody listens to the progress. A link out of
    the folder inside a hidden folder is no problem."""
    (files.model / ".env").write_text("A=1")
    (files.model / "__pycache__").mkdir()
    (files.model / ".venv").mkdir()
    (files.model / ".venv" / "python").symlink_to("/bin/sh")
    code, out, err = register()
    assert code == 0, out
    assert "warning: Hidden files and caches are not sent: .venv, __pycache__, .env\n" in err
    assert len(gateway.store.keys(MODELS)) == 2
    with pytest.warns(UserWarning, match=r"not sent: .venv, __pycache__, .env"):
        client.register_model("m", files.model, SCRIPT)


TOKEN_TEXT = "hf_" + "Zz9" * 11


@pytest.mark.parametrize(
    ("name", "text", "link", "message"),
    [
        ("id_rsa", "x", None, "SSH private key file"),
        ("notes.txt", f"\n{TOKEN_TEXT}", None, "secret in line 2 (Hugging Face token)"),
        ("settings", None, ".env", "a link to the hidden file .env"),
        ("settings", None, "/etc/hosts", "a place outside"),
        ("more", None, "deep", "a link to a folder"),
    ],
)
def test_a_secret_or_a_link_out_stops_before_anything_is_sent(
    gateway, files, register, name, text, link, message
):
    (files.model / ".env").write_text("A=1")
    (files.model / "deep").mkdir()
    if link:
        (files.model / name).symlink_to(link)
    else:
        (files.model / name).write_text(text)
    code, out, _err = register()
    shown = json.loads(out)["message"]
    assert code == 1
    assert message in shown
    assert TOKEN_TEXT not in shown
    assert gateway.requests == []


def test_a_missing_script_and_a_bad_name_stop_before_anything_is_sent(umrs, gateway, files, client):
    for name in ("org/model", "..", "n" * 123, ""):
        with pytest.raises(UMRSError, match="cannot be used"):
            client.register_model(name, files.model, {"file": "run_model.py"})
    for folder, script in ((files.model, "other.py"), (files.entry, "x.py"), ("", "x.py")):
        with pytest.raises(UMRSError) as caught:
            client.register_model("m", folder, {"file": script})
        assert caught.value.code == "input_missing"
    assert gateway.requests == []
    assert model_http.MODEL_NAME_RE.pattern == _MODEL_NAME_RE.pattern


def test_a_file_that_changes_while_it_is_sent_registers_nothing(
    gateway, catalog, files, client, monkeypatch
):
    """Between the digest that names the folder and the upload."""
    digests = model_folder.file_digests

    def read_and_change(found):
        known = digests(found)
        (files.model / "weights.json").write_text("{}")
        return known

    monkeypatch.setattr(model_folder, "file_digests", read_and_change)
    with pytest.raises(UMRSError) as caught:
        client.register_model("m", files.model, {"file": "run_model.py"})
    assert caught.value.code == "input_changed"
    assert catalog.rows == {}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("/models/m",), "Say where the model is"),
        (("--from", ""), "Say where the model is"),
        (("--from", "m", "--type", "llm"), "only for --type science"),
    ],
)
def test_a_wrong_mix_of_places_is_refused(umrs, gateway, files, extra, message):
    line = ("model", "register", "m", "--type", "science", "--script-file", str(files.entry))
    code, out, _err = umrs.command(*line, "--from", str(files.model), *extra)
    assert code == 1
    assert message in out
    assert gateway.requests == []


def test_a_path_may_still_follow_the_options(umrs, catalog):
    """As before ``--from``: it must not make argparse refuse this order."""
    line = ("model", "register", "m", "--type", "llm", "/models/m")
    code, out, _err = umrs.command(*line)
    assert code == 0, out
    assert [row["storage_ref"] for row in catalog.rows.values()] == ["/models/m"]
    assert umrs.command(*line[:-1])[0] == 2


def test_the_zeromq_console_has_no_from():
    parser = build_control_command_parser()
    args = parser.parse_args(["model", "register", "m", "/models/m"])
    assert register_fields(args)["path"] == "/models/m"
    with pytest.raises(SystemExit):
        parser.parse_args(["model", "register", "m", "--from", "x"])
