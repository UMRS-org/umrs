"""A science model entry in a bucket folder: the API, the store and ZeroMQ
(2026-12-18, plan step B2). Runs without services."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from tests.model_catalog_fake import FakeCatalog, catalog_client, catalog_store
from tests.test_science_model_entry import ENTRY, SCRIPT
from umrs.api.jobs import get_job_store
from umrs.client.control_api import UMRSControlAPI
from umrs.model_registry.models import ModelRef, ModelScope, ModelType
from umrs.model_registry.script_contract import MAX_PATH_CHARS, ModelScript
from umrs.pipeline_sdk.step import StepContext
from umrs.server import model_registry_handler as handler
from umrs.server.provisioning import BucketsCfg
from umrs.server.step_staging import build_stage_plan, register_bucket_registry, stage_request
from umrs.shared.model_catalog import entry_location
from umrs.shared.storage import user_buckets

MINE = "alice.demo.models"
SHARED = "carol.demo.shared"
FOREIGN = "bob.demo.models"
MISSING = "bob.demo.missing"
FOLDER = {"type": "s3_ref", "bucket": MINE, "key": "models/linear-demo/0123456789ab/"}
BODY = {k: v for k, v in ENTRY.items() if k != "storage_ref"} | {"model_ref": FOLDER}
ALICE = {"user_id": "alice", "project_memberships": "p1"}
ADMIN = {"user_id": "root", "is_admin": "true"}


def _in(bucket: str) -> dict:
    return FOLDER | {"bucket": bucket}


def _place(ref: dict | None) -> dict | None:
    """The folder of a stored or answered ``model_ref``, without its state."""
    return {k: v for k, v in ref.items() if k != "folder_state"} if ref else ref


class Folders:
    """Every folder of every bucket holds the script of ``SCRIPT``."""

    body = b"print('run')\n"

    def list_objects_v2(self, *, Prefix, **_kwargs):  # noqa: N803
        row = {"Key": Prefix + SCRIPT["file"], "Size": len(self.body), "ETag": '"e"'}
        return {"Contents": [row], "IsTruncated": False}

    def get_object(self, **_kwargs):
        return {"Body": io.BytesIO(self.body)}


@pytest.fixture(autouse=True)
def folders(monkeypatch):
    """Registration reads the folder, over HTTPS and over ZeroMQ."""
    config = SimpleNamespace(get_client=Folders)
    monkeypatch.setattr("umrs.api.files.get_s3_config", lambda: config)
    monkeypatch.setattr("umrs.shared.storage.s3_config.get_s3_config", lambda: config)


@pytest.fixture(autouse=True)
def buckets():
    """Alice and bob have a bucket each; carol shares hers with alice."""
    registry = BucketsCfg()
    for bucket in (MINE, SHARED, FOREIGN):
        owner = bucket.split(".")[0]
        registry.store(bucket, SimpleNamespace(s3_username=owner, output_path_to_bucket=None))
    shares = SimpleNamespace(
        owner_of=lambda _bucket: None,
        can_access=lambda bucket, user: (bucket, user) == (SHARED, "alice"),
    )
    register_bucket_registry(registry)
    user_buckets.set_user_bucket_store(shares)
    yield
    register_bucket_registry(None)
    user_buckets.set_user_bucket_store(None)


@pytest.fixture
def catalog() -> FakeCatalog:
    return FakeCatalog()


@pytest.fixture
def client(catalog):
    return catalog_client(catalog_store(catalog))


def _post(client, who=ALICE, **changes):
    return client.post("/umrs/models", params=who, json=BODY | changes)


def _created(client, **changes) -> dict:
    response = _post(client, **changes)
    assert response.status_code == 201, response.text
    return response.json()


# -- register, get, list -------------------------------------------------------


@pytest.mark.parametrize("bucket", [MINE, SHARED, f"{MINE}-output"])
def test_create_get_and_list_return_the_folder(client, catalog, bucket):
    model = _created(client, model_ref=_in(bucket))
    row = catalog.rows[model["model_id"]]
    assert (row["storage_ref"], _place(row["model_ref_json"])) == ("", _in(bucket))
    assert row["model_ref_json"]["folder_state"]["listing_sha256"]
    one = client.get(f"/umrs/models/{model['model_id']}", params=ALICE).json()
    listed = client.get("/umrs/models", params=ALICE).json()["models"][0]
    for answer in (model, one, listed):
        assert (answer["storage_ref"], _place(answer["model_ref"])) == ("", _in(bucket))
        assert answer["script"] == SCRIPT


def test_staging_takes_the_folder_of_the_entry(client):
    """The run side accepts what the registration accepted: same bucket rule."""
    ref = _created(client)["model_ref"]
    spec = {"name": "model", "stage_inputs": {"prefixes": [entry_location({"model_ref": ref})]}}
    page = {"Contents": [{"Key": ref["key"] + "run_model.py", "Size": 3, "ETag": "e"}]}
    ctx = StepContext(
        run_id="r1",
        input_keys=[],
        input_bucket=MINE,
        output_bucket=f"{MINE}-output",
        s3=SimpleNamespace(list_objects_v2=lambda **_k: page),
    )
    plan = build_stage_plan(ctx, request=stage_request(spec, {}, "alice"))
    assert [(o.bucket, o.key) for o in plan.objects] == [(MINE, ref["key"] + "run_model.py")]


@pytest.mark.parametrize("who", [ALICE, ADMIN])
def test_a_foreign_and_a_missing_bucket_get_the_same_answer(client, catalog, who):
    answers = [_post(client, who, model_ref=_in(name)) for name in (FOREIGN, MISSING)]
    assert [a.status_code for a in answers] == [403, 403]
    assert {a.headers["x-platform-error-code"] for a in answers} == {"models.forbidden"}
    foreign, missing = (a.json()["detail"] for a in answers)
    assert foreign.replace(FOREIGN, MISSING) == missing
    assert catalog.rows == {}


def test_an_entry_of_another_person_cannot_get_my_folder(client, catalog):
    assert _post(client, owner_id="bob").status_code == 403
    assert catalog.rows == {}


@pytest.mark.parametrize(
    "key",
    [
        "/models/a/",
        "models/../a/",
        "../a/",
        "models/a",
        "models//a/",
        "./a/",
        "/",
        "",
        "models/*/",
        "a\\b/",
        "a\x00/",
        "a" * MAX_PATH_CHARS + "/",
        "\u3042" * 400 + "/",
        None,
        3,
    ],
)
def test_a_bad_folder_is_refused(client, catalog, key):
    response = _post(client, model_ref=FOLDER | {"key": key})
    assert response.status_code == 400, response.text
    assert response.headers["x-platform-error-code"] == "models.bad_request"
    assert catalog.rows == {}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"model_ref": {"type": "filesystem_path", "path": "/etc"}}, "model_ref must be"),
        ({"model_ref": FOLDER | {"endpoint_url": "http://x.example"}}, "model_ref must be"),
        ({"model_ref": {"type": "s3_ref", "bucket": MINE}}, "model_ref must be"),
        ({"model_ref": {}}, "model_ref must be"),
        ({"model_ref": _in("a/b")}, "bucket name"),
        ({"storage_ref": "/models/linear-demo"}, "not both"),
        ({"model_type": "llm", "script": None}, "needs model type 'science', not 'llm'"),
        ({"model_type": "vision", "script": None, "storage_ref": "/models/m"}, "not 'vision'"),
        ({"script": None}, "needs a script block"),
    ],
)
def test_create_refuses_a_wrong_place(client, catalog, changes, message):
    response = _post(client, **changes)
    assert response.status_code == 400, response.text
    assert message in response.json()["detail"]
    assert catalog.rows == {}


@pytest.mark.parametrize("model_type", ["llm", "science"])
def test_without_a_folder_the_path_is_required_and_checked_as_before(client, model_type):
    body = {"model_type": model_type, "script": SCRIPT if model_type == "science" else None}
    assert _post(client, **body, model_ref=None).status_code == 422
    refused = _post(client, **body, model_ref=None, storage_ref="/etc")
    assert refused.status_code == 400
    assert "is not allowed" in refused.json()["detail"]


# -- change, publish, copy -------------------------------------------------------


def _patch(client, model_id: str, who=ALICE, **body):
    return client.patch(f"/umrs/models/{model_id}", params=who, json=body)


def test_an_administrator_cannot_put_a_folder_into_the_entry_of_another_person(client, catalog):
    """The same rule as for a new entry: that person would run the script."""
    model_id = _created(client)["model_id"]
    register_bucket_registry(None)
    everywhere = SimpleNamespace(owner_of=lambda _b: None, can_access=lambda *_a: True)
    user_buckets.set_user_bucket_store(everywhere)
    response = _patch(client, model_id, ADMIN, model_ref=_in("root.demo.models"))
    assert response.status_code == 403, response.text
    assert response.headers["x-platform-error-code"] == "models.forbidden"
    assert _place(catalog.rows[model_id]["model_ref_json"]) == FOLDER
    assert _patch(client, model_id, ADMIN, description="d").status_code == 200


def _published(client) -> str:
    """Alice's model, published to project p1: an entry without an owner."""
    model_id = _created(client)["model_id"]
    url = f"/umrs/models/{model_id}/publish"
    response = client.post(url, params=ALICE, json={"target_project_id": "p1"})
    assert response.status_code == 201, response.text
    assert response.json()["owner_id"] is None
    return response.json()["model_id"]


@pytest.mark.parametrize("change", [{"model_ref": _in(SHARED)}, {"script": SCRIPT}])
def test_a_member_cannot_change_what_a_published_model_runs(client, catalog, change):
    """Every member of the project runs it; only an administrator may."""
    published = _published(client)
    bob = {"user_id": "bob", "project_memberships": "p1"}
    user_buckets.set_user_bucket_store(
        SimpleNamespace(owner_of=lambda _b: None, can_access=lambda *_a: True)
    )
    before = dict(catalog.rows[published])
    for who in (bob, ALICE):
        response = _patch(client, published, who, **change)
        assert response.status_code == 403, response.text
        detail = response.json()["detail"]
        assert f"cannot update model '{before['name']}'" in detail
        assert "Only an administrator can change" in detail
    assert catalog.rows[published] == before
    assert _patch(client, published, bob, description="d").status_code == 200
    assert _patch(client, published, ADMIN, **change).status_code == 200


def test_another_member_cannot_change_the_script_of_my_model(client, catalog):
    model_id = _created(client, scope="project", project_id="p1")["model_id"]
    bob = {"user_id": "bob", "project_memberships": "p1"}
    response = _patch(client, model_id, bob, script=SCRIPT)
    assert response.status_code == 403, response.text
    assert "Only the owner can change" in response.json()["detail"]


def test_a_member_cannot_delete_a_model_with_a_script_and_take_its_name(client, catalog):
    """Deleting and registering again would change what the name runs."""
    bob = {"user_id": "bob", "project_memberships": "p1"}
    published = _published(client)
    mine = _created(client, name="mine", scope="project", project_id="p1")["model_id"]
    for model_id, who in ((published, "an administrator"), (mine, "the owner")):
        response = client.delete(f"/umrs/models/{model_id}", params=bob)
        assert response.status_code == 403, response.text
        assert f"Only {who} can delete a model with a script" in response.json()["detail"]
    assert {published, mine} <= set(catalog.rows)
    taken = _post(client, bob, scope="project", project_id="p1", model_ref=_in(FOREIGN))
    assert taken.status_code == 409, taken.text
    assert client.delete(f"/umrs/models/{mine}", params=ALICE).status_code == 204
    assert client.delete(f"/umrs/models/{published}", params=ADMIN).status_code == 204
    assert not {published, mine} & set(catalog.rows)


def test_a_member_still_deletes_a_project_model_without_a_script(client, catalog):
    served = {"model_type": "llm", "script": None, "model_ref": None, "storage_ref": "/models/m"}
    model_id = _created(client, scope="project", project_id="p1", **served)["model_id"]
    bob = {"user_id": "bob", "project_memberships": "p1"}
    assert client.delete(f"/umrs/models/{model_id}", params=bob).status_code == 204


def test_patch_moves_the_entry_to_a_new_folder(client, catalog):
    model_id = _created(client)["model_id"]
    assert _place(_patch(client, model_id, description="new").json()["model_ref"]) == FOLDER
    assert _place(_patch(client, model_id, model_ref=None).json()["model_ref"]) == FOLDER
    moved = FOLDER | {"key": "models/linear-demo/ba9876543210/"}
    response = _patch(client, model_id, model_ref=moved)
    assert response.status_code == 200, response.text
    assert response.json()["model_ref"] == catalog.rows[model_id]["model_ref_json"]
    assert _place(response.json()["model_ref"]) == moved


def test_patch_moves_an_entry_from_a_path_to_a_folder(client, catalog):
    model_id = _created(client, model_ref=None, storage_ref="/models/linear-demo")["model_id"]
    answer = _patch(client, model_id, model_ref=FOLDER).json()
    assert (answer["storage_ref"], _place(answer["model_ref"])) == ("", FOLDER)
    assert catalog.rows[model_id]["storage_ref"] == ""


@pytest.mark.parametrize(
    ("model_ref", "status"),
    [(_in(FOREIGN), 403), (_in(MISSING), 403), (FOLDER | {"key": "../x/"}, 400)],
)
def test_patch_follows_the_same_rules(client, catalog, model_ref, status):
    model_id = _created(client)["model_id"]
    assert _patch(client, model_id, model_ref=model_ref).status_code == status
    assert _place(catalog.rows[model_id]["model_ref_json"]) == FOLDER


def test_patch_keeps_a_served_model_at_its_path(client, catalog):
    served = {"model_type": "llm", "script": None, "model_ref": None, "storage_ref": "/models/m"}
    model_id = _created(client, **served)["model_id"]
    response = _patch(client, model_id, model_ref=FOLDER)
    assert response.status_code == 400
    assert "needs model type 'science'" in response.json()["detail"]
    assert catalog.rows[model_id]["storage_ref"] == "/models/m"


def test_publish_copies_the_folder_and_the_script(client):
    model_id = _created(client)["model_id"]
    url = f"/umrs/models/{model_id}/publish"
    response = client.post(url, params=ALICE, json={"target_project_id": "p1"})
    assert response.status_code == 201, response.text
    assert (_place(response.json()["model_ref"]), response.json()["script"]) == (FOLDER, SCRIPT)
    assert response.json()["model_ref"]["folder_state"]  # the state goes with it
    register_bucket_registry(BucketsCfg())  # the bucket is gone, or no longer alice's
    again = client.post(url, params=ALICE, json={"target_project_id": "p1", "new_name": "b"})
    assert again.status_code == 403


def test_a_system_model_in_a_folder_is_not_copied_as_a_path(client, catalog):
    catalog_store(catalog).create_model(
        "linear-demo",
        ModelScope.SYSTEM,
        "",
        ModelType.SCIENCE,
        script=ModelScript.from_dict(SCRIPT),
        model_ref=ModelRef.from_dict(FOLDER),
    )
    jobs = MagicMock()
    client.app.dependency_overrides[get_job_store] = lambda: jobs
    response = client.post("/umrs/models/linear-demo/download", params=ALICE, json={})
    assert response.status_code == 400, response.text
    assert "is in a bucket folder" in response.json()["detail"]
    jobs.create_job.assert_not_called()


# -- ZeroMQ ----------------------------------------------------------------------


@pytest.fixture(params=["postgres", "json"])
def register(request, catalog, tmp_path, monkeypatch):
    """``UMRSControlAPI.register_model`` against each of the two backends."""
    monkeypatch.setenv("MODEL_ALLOWED_PATHS", "/models/*")
    path = str(tmp_path / "catalog.json")
    monkeypatch.setattr("umrs.shared.model_catalog._catalog_path", lambda: path)
    backend = None
    if request.param == "postgres":
        backend = handler.DurableModelCommandBackend.__new__(handler.DurableModelCommandBackend)
        backend._with_store = lambda callback: callback(catalog_store(catalog))
    server = SimpleNamespace(
        request_model_command=lambda user, cmd, payload, **_k: handler.handle_model_command(
            cmd, user, payload, backend=backend
        )
    )
    api = UMRSControlAPI(server, "alice")

    def send(**changes) -> tuple[dict, list[dict]]:
        fields = {"name": "linear-demo", "model_type": "science", "script": SCRIPT}
        answer = api.register_model(**fields | {"model_ref": FOLDER} | changes)
        return answer, api.list_models()["models"]

    return send


def test_register_and_list_over_zeromq(register):
    answer, listed = register()
    assert answer["status"] == "ok", answer
    assert answer["message"].endswith(f"registered at s3://{MINE}/{FOLDER['key']}")
    for entry in (answer["model"], listed[0]):
        assert (entry["storage_ref"], _place(entry["model_ref"])) == ("", FOLDER)
        assert entry["model_ref"]["folder_state"]["script_sha256"]


@pytest.mark.parametrize("register", ["postgres"], indirect=True)
def test_the_member_who_registers_a_project_model_over_zeromq_owns_it(
    register, client, monkeypatch
):
    """As over HTTPS: the member who registered it may delete it, another may not."""
    monkeypatch.setenv("UMRS_MODEL_PROJECT_MEMBERSHIPS", '{"alice": ["p1"]}')
    answer, _listed = register(scope="project", project_id="p1")
    assert answer["model"]["owner_id"] == "alice", answer
    url = f"/umrs/models/{answer['model']['model_id']}"
    bob = {"user_id": "bob", "project_memberships": "p1"}
    assert client.delete(url, params=bob).status_code == 403
    assert client.delete(url, params=ALICE).status_code == 204


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"model_ref": _in(FOREIGN)}, "not one of yours or shared"),
        ({"model_ref": _in(MISSING)}, "not one of yours or shared"),
        ({"model_ref": FOLDER | {"key": "/a/"}}, "relative path"),
        ({"path": "/models/linear-demo"}, "not both"),
        ({"model_type": "embedding", "script": None}, "needs model type 'science'"),
        ({"model_ref": None}, "Model path is required"),
        ({"name": "mdl-0123456789ab"}, "the form of a model id"),
    ],
)
def test_zeromq_follows_the_same_rules(register, changes, message):
    answer, listed = register(**changes)
    assert answer["status"] == "error", answer
    assert message in answer["message"]
    assert listed == []


def test_the_place_is_shown_as_text():
    assert entry_location({"storage_ref": "/models/a"}) == "/models/a"
    assert entry_location({"storage_ref": "", "model_ref": None}) == ""
    assert (
        entry_location({"storage_ref": "", "model_ref": FOLDER}) == f"s3://{MINE}/{FOLDER['key']}"
    )
