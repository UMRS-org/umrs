"""From a registered script model to a run: the generated workflow, the route
that stores it, the reserved name and the site rule (2026-12-18, plan step B2).

Runs without services: the model table, the bucket and the container are
fakes. The store of workflow versions, the runner and the step are real.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_model_script_step as step_tests
from botocore.exceptions import ClientError, EndpointConnectionError
from fastapi import HTTPException
from tests.model_catalog_fake import FakeCatalog, catalog_client, catalog_store
from tests.test_upload_workflow_name import _zip
from umrs.api import audit_events, files, governance
from umrs.api.workflows import _PLATFORM_INJECTED_PARAMS, _validate_params_against_schema
from umrs.data_catalog import provenance
from umrs.model_registry.models import ModelEntry, ModelRef, ModelScope, ModelType
from umrs.model_registry.script_contract import ModelScript
from umrs.model_registry.script_workflow import (
    MAX_INPUT_NAME_CHARS,
    RESERVED_PARAMETERS,
    FolderState,
    build_script_workflow,
)
from umrs.pipeline_sdk.staged_s3 import parse_stage_inputs, rows_sha256
from umrs.pipeline_sdk.templates.model_script_step import ModelScriptStep
from umrs.pipeline_sdk.workflow import WorkflowDefinition
from umrs.server import file_handling, model_bucket, model_registry_handler
from umrs.server import workflow_registry_handler as wrh
from umrs.server.provisioning import BucketsCfg
from umrs.server.step_staging import register_bucket_registry
from umrs.shared.storage import user_buckets

from umrs_protocol.handshake_hmac import sign_claims, sign_workflow_author_claim
from umrs_protocol.workflow_package import workflow_package_problems

BUCKET, FOLDER = step_tests.IN, step_tests.PREFIX
SHA = step_tests.sha256(step_tests.MODEL["run_model.py"])
FILES = step_tests.model_files(step_tests.MODEL)
LISTED = rows_sha256((name, len(b), step_tests.etag(b)) for name, b in step_tests.MODEL.items())
STATE = FolderState(SHA, FILES["files_sha256"], LISTED)
SCRIPT = {
    "file": "run_model.py",
    "input": {"prefix": "inputs/"},
    "output": {"globs": ["outputs/*.pred", "outputs/deep/*.pred"]},
    "resources": {"timeout_seconds": 60},
}
REF = {"type": "s3_ref", "bucket": BUCKET, "key": FOLDER}
BODY = {"name": "linear-demo", "scope": "user", "model_type": "science"}
BODY |= {"script": SCRIPT, "model_ref": REF}
ALICE, BOB = {"user_id": "alice"}, {"user_id": "bob"}


# -- the generator -------------------------------------------------------------


def _entry(name: str = "linear-demo", ref: dict | None = REF, **script) -> ModelEntry:
    return ModelEntry(
        model_id="mdl-1",
        name=name,
        scope=ModelScope.USER,
        owner_id="alice",
        storage_ref="" if ref else "/models/linear-demo",
        model_type=ModelType.SCIENCE,
        model_ref=ModelRef.from_dict(ref) if ref else None,
        script=ModelScript.from_dict(SCRIPT | script),
    )


def _built(**script) -> dict:
    return build_script_workflow(_entry(**script), STATE)


def test_the_workflow_passes_the_upload_check_and_the_step_takes_its_config():
    workflow = _built()
    assert workflow_package_problems(workflow) == []
    WorkflowDefinition.from_dict(workflow)
    (step,) = workflow["steps"]
    ModelScriptStep().setup(step["config"])
    assert workflow["name"] == "model.linear-demo"
    assert step["stage_inputs"] == {"params": ["inputs"], "prefixes": [f"s3://{BUCKET}/{FOLDER}"]}
    assert step["config"]["script_sha256"] == SHA
    assert step["config"]["model_files"] == FILES
    assert step["config"]["timeout_seconds"] == 60 < step["timeout_seconds"]


def test_the_version_follows_the_content():
    version = _built()["version"]
    assert _built()["version"] == version
    assert version.startswith("1.0.0-e") and len(version) == len("1.0.0-e") + 12
    moved = _entry(ref=REF | {"key": "models/linear-demo/v2/"})
    others = {
        _built(image="img:1")["version"],
        build_script_workflow(_entry(), replace(STATE, script_sha256="0" * 64))["version"],
        build_script_workflow(_entry(), replace(STATE, files_sha256="0" * 64))["version"],
        build_script_workflow(moved, STATE)["version"],
    }
    assert len(others | {version}) == 5


@pytest.mark.parametrize(
    ("script", "hints"),
    [
        ({"resources": {"gpu_count": 0}}, {"gpu": False}),
        ({"resources": {"gpu_count": 2}}, {"gpu": True, "gpu_count": 2}),
        ({"image": "site/torch:1"}, {"gpu": False, "image": "site/torch:1"}),
    ],
)
def test_the_gpu_count_is_written_only_when_there_is_one(script, hints):
    assert _built(**script)["steps"][0]["routing_hints"] == hints


def test_no_run_parameter_replaces_a_setting_of_the_step():
    (step,) = _built()["steps"]
    hostile = dict.fromkeys(step["config"], "x") | {"parameters": {"script": "y"}}
    config = step_tests.wr._assemble_step_config(step, hostile)
    assert {key: config[key] for key in step["config"]} == step["config"]
    assert config["parameters"] == {"script": "y"}


PARAMETERS = {
    "type": "object",
    "required": ["scale"],
    "properties": {"scale": {"$ref": "#/$defs/small"}},
    "$defs": {"small": {"type": "integer", "maximum": 9}},
}


@pytest.mark.parametrize(
    ("parameters", "params", "refused"),
    [
        (None, {}, False),
        (None, {"parameters": {"anything": 1}}, False),
        ({"type": "object"}, {}, False),
        (PARAMETERS, {"parameters": {"scale": 3}}, False),
        (PARAMETERS, {"parameters": {"scale": 30}}, True),
        (PARAMETERS, {"parameters": {}}, True),
        (PARAMETERS, {}, True),
    ],
)
def test_the_parameters_of_the_script_are_checked(parameters, params, refused):
    """With the server's own check; a ``$ref`` still points into the schema."""
    schema = _built(parameters=parameters)["parameter_schema"]
    run = {"bucket": BUCKET, "inputs": ["inputs/a"], **params}
    if not refused:
        _validate_params_against_schema(run, schema)
        return
    with pytest.raises(HTTPException) as caught:
        _validate_params_against_schema(run, schema)
    assert caught.value.status_code == 400


@pytest.mark.parametrize("key", ["$ref", "$dynamicRef"])
@pytest.mark.parametrize("place", ["properties", "anyOf"])
def test_the_schema_of_a_script_names_no_other_document(key, place):
    rule = {key: "file:///etc/secret.json"}
    part = {"properties": {"a": rule}, "anyOf": [{"items": rule}]}[place]
    with pytest.raises(ValueError, match="must start with '#'"):
        _built(parameters={"type": "object", place: part})


@pytest.mark.parametrize("keyword", ["const", "enum", "default", "examples"])
def test_a_reference_in_data_names_nothing(keyword):
    """Such a value is data; a property with the name of the keyword is not."""
    value = [{"$ref": "x"}] if keyword in ("enum", "examples") else {"$ref": "x"}
    own = {"type": "object", "properties": {"a": {keyword: value}}}
    assert _built(parameters=own)["parameter_schema"]
    named = {"type": "object", "properties": {keyword: {"$ref": "http://x.example/s"}}}
    with pytest.raises(ValueError, match="must start with '#'"):
        _built(parameters=named)


def test_the_check_of_a_run_opens_no_file(tmp_path):
    """An uploaded workflow can name one too. The schema then cannot be used,
    and the old rule for such a schema applies: only required names count."""
    secret = tmp_path / "secret.json"
    secret.write_text('{"const": "file-secret"}')
    schema = {"type": "object", "properties": {"a": {"$ref": secret.as_uri()}}}
    _validate_params_against_schema({"a": 1}, schema)


def test_a_parameter_may_have_the_name_of_a_keyword():
    own = {"type": "object", "properties": {"$ref": {"type": "string"}}}
    assert _built(parameters=own)["parameter_schema"]["properties"]["parameters"]


@pytest.mark.parametrize("name", sorted(RESERVED_PARAMETERS))
def test_an_input_folder_with_the_name_of_another_parameter_is_refused(name):
    with pytest.raises(ValueError, match="has another meaning"):
        _built(input={"prefix": f"{name}/"})


def test_the_limits_agree_with_those_of_the_server():
    assert (_PLATFORM_INJECTED_PARAMS | {"bucket", "parameters"}).issubset(RESERVED_PARAMETERS)
    longest = _built(input={"prefix": "i" * MAX_INPUT_NAME_CHARS + "/"})
    assert parse_stage_inputs(longest["steps"][0]["stage_inputs"])
    with pytest.raises(ValueError, match="longer than 128"):
        _built(input={"prefix": "i" * (MAX_INPUT_NAME_CHARS + 1) + "/"})
    name = build_script_workflow(_entry(name="n" * 122), STATE)["name"]
    assert file_handling.WORKFLOW_NAME_RE.fullmatch(name)


@pytest.mark.parametrize("name", ["org/model", "my model", "n" * 123, "a\n", "\u3042"])
def test_a_model_name_that_fits_no_workflow_name_is_refused(name):
    with pytest.raises(ValueError, match="cannot be part of a workflow name"):
        build_script_workflow(_entry(name=name), STATE)


# -- the route -----------------------------------------------------------------


class Bucket(step_tests.Store):
    """A missing key answers like a real store."""

    broken = False

    def list_objects_v2(self, *, Bucket, **kwargs):
        if self.broken:
            raise EndpointConnectionError(endpoint_url="https://store.example.test")
        return super().list_objects_v2(Bucket=Bucket, **kwargs)

    def get_object(self, *, Bucket, Key, **kwargs):
        if self.broken:
            raise EndpointConnectionError(endpoint_url="https://store.example.test")
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return super().get_object(Bucket=Bucket, Key=Key, **kwargs)


@pytest.fixture
def bucket(monkeypatch) -> Bucket:
    """Alice's bucket with the model folder and this run's files."""
    registry = BucketsCfg()
    registry.store(BUCKET, SimpleNamespace(s3_username="alice", output_path_to_bucket=None))
    register_bucket_registry(registry)
    store = Bucket(step_tests._store().objects)
    config = SimpleNamespace(get_client=lambda: store)
    monkeypatch.setattr(files, "get_s3_config", lambda: config)
    monkeypatch.setattr("umrs.shared.storage.s3_config.get_s3_config", lambda: config)
    yield store
    register_bucket_registry(None)


@pytest.fixture
def catalog() -> FakeCatalog:
    return FakeCatalog()


@pytest.fixture
def client(bucket, catalog, tmp_path, monkeypatch):
    monkeypatch.setenv("UMRS_WORKFLOW_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr("umrs.server.step_reaper.durable_job_store", lambda: None)
    (tmp_path / "state").mkdir()
    return catalog_client(catalog_store(catalog))


def _register(client, **changes) -> str:
    response = client.post("/umrs/models", params=ALICE, json=BODY | changes)
    assert response.status_code == 201, response.text
    return response.json()["model_id"]


def _workflow(client, model_id: str, who=ALICE, **kwargs):
    return client.post(f"/umrs/models/{model_id}/workflow", params=who, **kwargs)


def _versions(user: str = "alice") -> list[str]:
    return [row["version"] for row in wrh.workflow_access_entries("model.linear-demo", user)]


def test_the_same_entry_twice_gives_the_same_version(client):
    model_id = _register(client)
    first, second = (_workflow(client, model_id) for _ in range(2))
    assert (first.status_code, second.status_code) == (200, 200), first.text
    assert (first.json()["status"], second.json()["status"]) == ("ok", "unchanged")
    assert first.json() | {"status": ""} == second.json() | {"status": ""}
    assert first.json()["workflow_name"] == "model.linear-demo"
    assert _versions() == [first.json()["version"]]


def test_registration_records_the_files_of_the_folder(client, catalog):
    """The state is that of the stored files; the client sends none."""
    model_id = _register(client)
    stored = catalog.rows[model_id]["model_ref_json"]["folder_state"]
    assert stored == {"script_sha256": SHA, "files_sha256": FILES["files_sha256"]} | {
        "listing_sha256": LISTED
    }


@pytest.mark.parametrize("name", ["run_model.py", "scaling.py", "weights/w.txt", "new.py"])
def test_a_folder_changed_after_registration_runs_only_after_a_new_one(client, bucket, name):
    """Who may write to the bucket cannot change what the next run executes."""
    model_id = _register(client)
    first = _workflow(client, model_id).json()
    key = (BUCKET, FOLDER + name)
    bucket.objects[key] = bucket.objects.get(key, b"") + b"\n"
    refused = _workflow(client, model_id)
    assert refused.status_code == 400, refused.text
    assert "changed after registration. Register the model again" in refused.json()["detail"]
    assert _versions() == [first["version"]]
    again = client.patch(f"/umrs/models/{model_id}", params=ALICE, json={"model_ref": REF})
    assert again.status_code == 200, again.text
    changed = _workflow(client, model_id).json()
    assert changed["status"] == "ok"
    assert _versions() == [first["version"], changed["version"]]


def test_an_entry_without_recorded_files_is_not_run(client, catalog):
    model_id = _register(client)
    del catalog.rows[model_id]["model_ref_json"]["folder_state"]
    refused = _workflow(client, model_id)
    assert refused.status_code == 400
    assert "were not recorded. Register the model again" in refused.json()["detail"]


@pytest.mark.parametrize(
    "name", ["__pycache__/scaling.cpython-311.pyc", "scaling.pyc", "deep/__pycache__/x"]
)
def test_a_folder_with_compiled_python_is_not_registered(client, bucket, catalog, name):
    bucket.objects[(BUCKET, FOLDER + name)] = b"\x00"
    response = client.post("/umrs/models", params=ALICE, json=BODY)
    assert response.status_code == 400, response.text
    assert "holds compiled Python" in response.json()["detail"]
    assert catalog.rows == {}


def test_a_file_that_grows_after_the_listing_is_read_no_further(client, bucket, catalog):
    """Registration reads each file once, never past the listed size."""
    reads: list[int] = []
    real = bucket.get_object

    def longer(**kwargs):
        got = real(**kwargs)
        body = got["Body"]

        class Endless:
            def read(self, n=-1):
                reads.append(n)
                return body.read(n) or b"x" * n

            def close(self):
                body.close()

        return got | {"Body": Endless()}

    bucket.get_object = longer
    response = client.post("/umrs/models", params=ALICE, json=BODY)
    assert response.status_code == 400, response.text
    assert "changed while it was read" in response.json()["detail"]
    assert catalog.rows == {}
    assert max(reads) <= 1024 * 1024 and len(reads) < 10


def test_a_file_replaced_while_it_is_registered_is_refused(client, bucket, catalog, monkeypatch):
    """The listed version is read, or none."""
    page = Bucket.list_objects_v2

    def listing(self, *, Bucket, **kwargs):
        result = page(self, Bucket=Bucket, **kwargs)
        self.objects[(BUCKET, FOLDER + "weights/w.txt")] = b"9"  # after the listing
        return result

    monkeypatch.setattr(Bucket, "list_objects_v2", listing)
    response = client.post("/umrs/models", params=ALICE, json=BODY)
    assert response.status_code == 400, response.text
    assert "weights/w.txt changed while it was read" in response.json()["detail"]


def test_the_stored_version_runs_the_script(client, bucket, tmp_path, monkeypatch):
    """Entry -> route -> stored version -> runner -> the step in a process."""
    answer = _workflow(client, _register(client)).json()
    entry = wrh.resolve_workflow_version(
        answer["workflow_name"], "alice", version=answer["version"]
    ).entry
    assert entry["source_sha256"] == answer["source_sha256"]
    workflow = json.loads(Path(entry["source_path"], "workflow.json").read_text())
    _validate_params_against_schema(step_tests.PARAMS, workflow["parameter_schema"])
    record = step_tests.run_on_podman(tmp_path, monkeypatch, workflow, bucket)
    assert record.status == "succeeded", record.error
    assert step_tests._outputs(bucket) == step_tests.EXPECTED


def test_another_person_gets_no_workflow(client, catalog, bucket):
    """Neither from a private entry nor from a shared one in a closed bucket."""
    model_id = _register(client)
    assert _workflow(client, model_id, BOB).status_code == 404
    assert _workflow(client, "mdl-unknown", BOB).status_code == 404
    catalog.rows[model_id] |= {"scope": "project", "project_id": "p1", "owner_id": None}
    refused = _workflow(client, model_id, BOB | {"project_memberships": "p1"})
    assert refused.status_code == 403, refused.text
    assert refused.headers["x-platform-error-code"] == "models.forbidden"
    assert _versions("bob") == []


def test_a_reader_of_entry_and_bucket_gets_a_workflow_of_their_own(client, catalog):
    model_id = _register(client)
    catalog.rows[model_id] |= {"scope": "project", "project_id": "p1", "owner_id": None}
    shared = SimpleNamespace(owner_of=lambda _b: None, can_access=lambda _b, user: user == "bob")
    user_buckets.set_user_bucket_store(shared)
    try:
        answer = _workflow(client, model_id, BOB | {"project_memberships": "p1"})
    finally:
        user_buckets.set_user_bucket_store(None)
    assert answer.status_code == 200, answer.text
    assert (_versions("bob"), _versions("alice")) == ([answer.json()["version"]], [])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"script": SCRIPT | {"input": {"prefix": "bucket/"}}}, "has another meaning"),
        ({"model_ref": None, "storage_ref": "/models/linear-demo"}, "is at a path"),
        (
            {"model_type": "llm", "script": None, "model_ref": None, "storage_ref": "/models/m"},
            "has no script; only a model of type 'science'",
        ),
        ({"name": "org/model"}, "cannot be part of a workflow name"),
    ],
)
def test_an_entry_that_cannot_run_says_why(client, changes, message):
    response = _workflow(client, _register(client, **changes))
    assert response.status_code == 400, response.text
    assert response.headers["x-platform-error-code"] == "models.bad_request"
    assert message in response.json()["detail"]


def test_a_folder_without_the_script_is_not_registered(client, catalog):
    response = client.post(
        "/umrs/models", params=ALICE, json=BODY | {"script": SCRIPT | {"file": "other.py"}}
    )
    assert response.status_code == 400, response.text
    assert "has no script 'other.py'" in response.json()["detail"]
    assert catalog.rows == {}


def test_more_than_a_run_may_copy_is_not_registered(client, catalog, monkeypatch):
    """Registration reads every file once: at most what one run may stage."""
    monkeypatch.setattr(
        model_bucket, "DEFAULT_CAPS", replace(model_bucket.DEFAULT_CAPS, max_in_bytes=1)
    )
    response = client.post("/umrs/models", params=ALICE, json=BODY)
    assert response.status_code == 400
    assert "the per-step cap is 1" in response.json()["detail"]
    assert catalog.rows == {}


class Recorded:
    """The database where the upload route records the SHA-256 of each file:
    a pool, its connection and its cursor at once."""

    def __init__(self, **changes: dict) -> None:
        self.rows = [
            replace(_uploaded(name, body), **changes.get(name, {}))
            for name, body in step_tests.MODEL.items()
        ]

    def getconn(self) -> Recorded:
        return self

    def putconn(self, _conn: Recorded) -> None:
        return None

    def cursor(self) -> Recorded:
        return self

    def __enter__(self) -> Recorded:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def execute(self, _sql: str, _params: tuple) -> None:
        return None

    def fetchall(self) -> list[tuple]:
        return [tuple(getattr(row, c) for c in provenance._COLUMNS) for row in self.rows]


def _uploaded(name: str, body: bytes) -> provenance.ObjectProvenance:
    md5 = step_tests.etag(body).strip('"')
    sha = step_tests.sha256(body)
    return provenance.ObjectProvenance(
        BUCKET, FOLDER + name, md5, len(body), sha, "verified", None, "local_upload",
        uploader="alice",
    )  # fmt: skip


@pytest.fixture
def reads(bucket, monkeypatch) -> list[str]:
    """The keys registration reads, with a cap of 0 bytes for that."""
    read: list[str] = []
    real = bucket.get_object

    def counted(**kwargs):
        read.append(kwargs["Key"])
        return real(**kwargs)

    monkeypatch.setattr(bucket, "get_object", counted)
    monkeypatch.setattr(model_bucket, "MAX_READ_BYTES", 0, raising=False)
    return read


def test_registration_takes_the_sha256_recorded_at_upload(client, catalog, reads):
    """A large model registers in about the time of one query."""
    client.app.state.umrs_db_pool = Recorded()
    model_id = _register(client)
    assert reads == []
    state = catalog.rows[model_id]["model_ref_json"]["folder_state"]
    assert state == STATE.to_dict()
    assert _workflow(client, model_id).json()["status"] == "ok"


@pytest.mark.parametrize(
    "change",
    [
        {"etag": "0" * 32},
        {"size": 12345},
        {"sha256_state": "mismatch"},
        {"sha256": None},
        {"uploader": "mallory"},
        {"uploader": None},
    ],
)
def test_a_file_without_a_recorded_sha256_is_read_within_a_bound(client, catalog, reads, change):
    """Another version, a hash that failed a check, or the upload of another
    person does not count."""
    client.app.state.umrs_db_pool = Recorded(**{"weights/w.txt": change})
    response = client.post("/umrs/models", params=ALICE, json=BODY)
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "no SHA-256 it can take for 1 files" in detail
    assert "largest weights/w.txt" in detail
    assert "reads at most 0 bytes during a registration" in detail
    assert "Register from a local copy of the folder: `umrs model register --from" in detail
    assert (reads, catalog.rows) == ([], {})


def test_another_writer_cannot_pin_the_sha256_of_other_bytes(client, catalog, reads, monkeypatch):
    """A writer of the bucket uploads other bytes with the same ETag (the MD5)
    and size first; the row of that upload stays, and its SHA-256 must not
    become the one of the model. The file is read instead."""
    monkeypatch.setattr(model_bucket, "MAX_READ_BYTES", 1024)
    other = {"uploader": "mallory", "sha256": "e" * 64}
    client.app.state.umrs_db_pool = Recorded(**{"weights/w.txt": other})
    model_id = _register(client)
    assert reads == [FOLDER + "weights/w.txt"]
    assert catalog.rows[model_id]["model_ref_json"]["folder_state"] == STATE.to_dict()


SENT = {name: step_tests.sha256(body) for name, body in step_tests.MODEL.items()}


def test_the_upload_of_a_teammate_counts_when_the_client_sent_the_same_sha256(
    client, catalog, reads
):
    """The folder is named by its content, so a teammate who sent the same
    files first owns the rows. The SHA-256 of the local files proves that the
    person who registers holds those very bytes."""
    client.app.state.umrs_db_pool = Recorded(**{name: {"uploader": "bob"} for name in SENT})
    model_id = _register(client, local_sha256=SENT)
    assert reads == []
    assert catalog.rows[model_id]["model_ref_json"]["folder_state"] == STATE.to_dict()


def test_a_sent_sha256_cannot_take_the_row_of_other_bytes(client, catalog, reads, monkeypatch):
    """A writer of the bucket sent other bytes with the same MD5 and size
    first: the SHA-256 of that row is not the one of the local file, so the
    file is read, and a folder too large to read names a bucket of one's own."""
    other = {"uploader": "mallory", "sha256": "e" * 64}
    client.app.state.umrs_db_pool = Recorded(**{"weights/w.txt": other})
    response = client.post("/umrs/models", params=ALICE, json=BODY | {"local_sha256": SENT})
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "another writer of the bucket can have sent other contents" in detail
    assert "`umrs model register --from <folder> --bucket <bucket>`" in detail
    monkeypatch.setattr(model_bucket, "MAX_READ_BYTES", 1024)
    model_id = _register(client, local_sha256=SENT)
    assert reads == [FOLDER + "weights/w.txt"]
    assert catalog.rows[model_id]["model_ref_json"]["folder_state"] == STATE.to_dict()


@pytest.mark.parametrize("sent", [{"run_model.py": "E" * 64}, {"run_model.py": "e" * 63}])
def test_a_malformed_local_sha256_is_refused(client, catalog, sent):
    response = client.post("/umrs/models", params=ALICE, json=BODY | {"local_sha256": sent})
    assert response.status_code == 400, response.text
    assert "64 hex digits" in response.json()["detail"]
    assert catalog.rows == {}


def test_zeromq_registration_takes_the_recorded_sha256_too(bucket, reads, monkeypatch):
    monkeypatch.setattr(model_bucket, "provenance_pool", Recorded, raising=False)
    folder = ModelRef.s3(BUCKET, FOLDER)
    script = ModelScript.from_dict(SCRIPT)
    recorded = model_bucket.with_folder_state(folder, script, lambda _f: bucket, user_id="alice")
    assert (recorded.folder_state, reads) == (STATE, [])


def test_a_bucket_that_is_gone_is_named(client, bucket, monkeypatch):
    model_id = _register(client)

    def gone(**_kwargs):
        raise ClientError({"Error": {"Code": "NoSuchBucket"}}, "ListObjectsV2")

    monkeypatch.setattr(bucket, "list_objects_v2", gone)
    response = _workflow(client, model_id)
    assert response.status_code == 400
    assert BUCKET in response.json()["detail"]


def test_a_store_that_does_not_answer_is_no_fault_of_the_entry(client, bucket):
    model_id = _register(client)
    bucket.broken = True
    response = _workflow(client, model_id)
    assert response.status_code == 503
    assert "example.test" not in response.text


def test_a_project_with_its_own_store_is_read_there(client, bucket, monkeypatch):
    """The same rule as for the run, so both see the same script."""
    asked: list[str] = []

    def bound(project: str, **_kwargs) -> SimpleNamespace:
        asked.append(project)
        return SimpleNamespace(get_client=lambda: Bucket(bucket.objects))

    monkeypatch.setattr("umrs.shared.storage.project_storage.project_s3_config", bound)
    model_id = _register(client)
    bucket.broken = True  # the default store
    response = _workflow(client, model_id, headers={"X-Verified-Project-ID": "p1"})
    assert response.status_code == 200, response.text
    assert asked == ["p1"]


def test_a_secret_in_the_schema_is_refused_like_in_an_upload(client):
    token = "hf_" + "a" * 34
    parameters = {"type": "object", "properties": {"t": {"default": token}}}
    response = _workflow(client, _register(client, script=SCRIPT | {"parameters": parameters}))
    assert response.status_code == 400, response.text
    assert token not in response.text
    assert _versions() == []


def test_only_a_new_version_counts_against_the_quota(client, monkeypatch):
    """The client asks for the workflow before every run."""
    used: list[str] = []
    full = HTTPException(409, "quota")

    def check(_project: str, _kind: str) -> None:
        if used:
            raise full

    monkeypatch.setattr(governance, "check_quota", check)
    monkeypatch.setattr(
        governance, "record_resource_created", lambda kind, *_a, **_k: used.append(kind)
    )
    model_id, other = _register(client), _register(client, name="other")
    used.clear()
    assert _workflow(client, model_id).status_code == 200
    assert _workflow(client, model_id).status_code == 200
    assert used == ["workflows"]
    assert _workflow(client, other).status_code == 409


# -- the reserved name ---------------------------------------------------------


def test_an_upload_cannot_take_a_reserved_name(client, tmp_path):
    bundle = _zip(tmp_path)
    outcome = file_handling.upload_workflow_bundle("alice", bundle, "model.linear-demo")
    assert not outcome.ok and "are kept for workflows the server makes" in outcome.message
    assert not Path(bundle).exists()
    assert not (tmp_path / "state" / "extracted").exists()
    for name in ("model", "models.x", "my.model.x"):
        assert file_handling.upload_workflow_bundle("alice", _zip(tmp_path), name).ok


def test_adopting_an_old_workflow_cannot_take_a_reserved_name(client, tmp_path):
    stored = file_handling.upload_workflow_bundle("alice", _zip(tmp_path), "wf")
    wrh.register_workflow("wf", "1.0.0", "alice", stored.dest, {"steps": []})
    with pytest.raises(wrh.WorkflowVersionError, match="are kept for workflows") as caught:
        wrh.adopt_workflow("wf", "model.wf", "1.0.0", caller="alice", is_admin=False)
    assert caught.value.code == "workflows.bad_request"


# -- who may register a script -------------------------------------------------

SECRET = "test-secret"


def _signed(author: bool = False, admin: bool = False) -> dict[str, str]:
    """The headers the gateway sends for alice in project p1."""
    return {
        "X-User-ID": "alice",
        "X-Verified-Project-ID": "p1",
        "X-Verified-Is-Admin": "true" if admin else "false",
        "X-Verified-HMAC": sign_claims(SECRET, "alice", "p1", admin),
        "X-Verified-Workflow-Author": "true" if author else "false",
        "X-Verified-Workflow-Author-HMAC": sign_workflow_author_claim(
            SECRET, "alice", "p1", author
        ),
    }


@pytest.fixture
def authors_only(client, monkeypatch):
    """A site where only workflow authors upload, with signed identities."""
    monkeypatch.setenv("UMRS_AUTH_MODE", "strict")
    monkeypatch.setenv("UMRS_HANDSHAKE_HMAC_SECRET", SECRET)
    monkeypatch.setenv("UMRS_WORKFLOW_UPLOAD_ROLE", "workflow_author")
    monkeypatch.setattr(audit_events, "_audit_buffer", [])
    return client


def _status(client, method: str, path: str, who: dict[str, str], body: dict) -> int:
    return client.request(method, f"/umrs/models{path}", headers=who, json=body).status_code


def test_registering_a_script_needs_the_right_to_upload_a_workflow(authors_only, catalog):
    forged = _signed() | {"X-Verified-Workflow-Author": "true"}
    for who in (_signed(), forged):
        assert _status(authors_only, "POST", "", who, BODY) == 403
    assert catalog.rows == {}
    assert _status(authors_only, "POST", "", _signed(author=True), BODY) == 201
    assert _status(authors_only, "POST", "", _signed(admin=True), BODY | {"name": "b"}) == 201


@pytest.mark.parametrize(
    ("method", "path", "body", "done"),
    [
        ("PATCH", "", {"script": SCRIPT}, 200),
        ("PATCH", "", {"model_ref": REF}, 200),
        ("POST", "/publish", {"target_project_id": "p1", "new_name": "shared"}, 201),
    ],
)
def test_changing_and_publishing_a_script_need_it_too(authors_only, method, path, body, done):
    author = _signed(author=True)
    made = authors_only.post("/umrs/models", headers=author, json=BODY).json()
    path = f"/{made['model_id']}{path}"
    assert _status(authors_only, method, path, _signed(), body) == 403
    assert _status(authors_only, method, path, author, body) == done


def test_running_a_script_does_not_need_it(authors_only):
    """The entry and its bucket decide; nor does another change of the entry."""
    author = _signed(author=True)
    made = authors_only.post("/umrs/models", headers=author, json=BODY).json()
    path = f"/{made['model_id']}"
    assert _status(authors_only, "POST", f"{path}/workflow", _signed(), {}) == 200
    assert _status(authors_only, "PATCH", path, _signed(), {"description": "d"}) == 200


def test_a_served_model_needs_no_such_right(authors_only):
    body = {"name": "m", "scope": "user", "model_type": "llm", "storage_ref": "/models/m"}
    assert authors_only.post("/umrs/models", headers=_signed(), json=body).status_code == 201


@pytest.mark.parametrize(("role", "status"), [("verified", "ok"), ("workflow_author", "error")])
def test_zeromq_cannot_show_the_role(client, tmp_path, monkeypatch, role, status):
    monkeypatch.setenv("UMRS_WORKFLOW_UPLOAD_ROLE", role)
    path = str(tmp_path / "catalog.json")
    monkeypatch.setattr("umrs.shared.model_catalog._catalog_path", lambda: path)
    answer = json.loads(
        model_registry_handler.handle_model_command("MODEL_REGISTER", "alice", json.dumps(BODY))
    )
    assert answer["status"] == status, answer
    assert status == "ok" or "only workflow authors" in answer["message"]
