"""A bucket made through the API gets its pipeline settings through the API
too: no user config file (parent ADR-128, step A3).

The routes, the live configuration, the status store and the dispatch are the
real ones; the model, the SQL tables and the object store are fakes. The last
test builds an entry in a real PostgreSQL.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from botocore.exceptions import ClientError
from pipeline_http_fakes import OWNER, Backend, bucket_entry, client, make_pipeline
from umrs.api import buckets as buckets_api
from umrs.server import bucket_pipeline, indexed_prefilter, maintenance, provisioning, sql
from umrs.shared.buckets import BucketsCfg
from umrs.shared.config_identity import ConfigRefused
from umrs.shared.storage import user_buckets as ub

CODE = "x-platform-error-code"
BUCKET = "alice.proj.photos"
URL = f"/umrs/buckets/{BUCKET}"
NEW = {"project": "proj", "alias": "photos"}
TIMEOUT = 5


class Rows(ub.UserBucketStore):
    """``user_buckets`` in memory; it outlives a "restart" of the server."""

    def __init__(self):
        super().__init__(lambda: None)
        self.rows: dict[str, ub.UserBucket] = {}
        self.pipelines: dict[str, dict] = {}
        self.shared: set[str] = set()
        self.error: Exception | None = None

    def _raise(self):
        if self.error is not None:
            raise self.error

    def add(self, entry):
        return self.rows.setdefault(entry.bucket, entry) is entry

    def get(self, bucket):
        return self.rows.get(bucket)

    def can_access(self, bucket, user_id):
        return bucket in self.rows and user_id in self.shared

    def set_pipeline(self, bucket, settings):
        self._raise()
        before = self.pipelines.get(bucket)
        self.pipelines[bucket] = dict(settings)
        return before != settings

    def pipeline_of(self, bucket):
        self._raise()
        settings = self.pipelines.get(bucket)
        return (self.rows[bucket].owner_id, settings) if settings is not None else None

    def clear_pipelines(self, buckets=None, *, owner=None):
        self._raise()
        for bucket in list(self.pipelines):
            if bucket in (buckets or []) or self.rows[bucket].owner_id == owner:
                del self.pipelines[bucket]

    def list_pipelines(self):
        self._raise()
        return [(b, self.rows[b].owner_id, s) for b, s in sorted(self.pipelines.items())]


class Store:
    """Object store and its client in one; ``closed`` like a boto3 client."""

    endpoint_url = "http://store:9000"
    meta = SimpleNamespace(endpoint_url=endpoint_url)

    def __init__(self):
        self.buckets: set[str] = set()

    def get_client(self):
        return self

    def head_bucket(self, Bucket):
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "404"}}, "HeadBucket")

    def create_bucket(self, Bucket):
        self.buckets.add(Bucket)

    def head_object(self, Bucket, Key):  # noqa: ARG002 — boto3 signature
        return {"ETag": '"e"', "ContentLength": 1}

    def close(self):
        pass


class Tables:
    """Every table of every database: ``{table: {object}}``."""

    db_name = "d"

    def __init__(self):
        self.rows: dict[str, set[str]] = {}

    def count_s3_objects(self, table):
        return len(self.rows[table])


class IndexingBackend(Backend):
    """Writes the objects of a job into their tables, as the real one does."""

    def __init__(self):
        super().__init__()
        self.release.set()

    def compute_and_store_batch(self, items, on_bucket_start=None, on_bucket_done=None):
        for item in items:
            rows = item["data_base"].rows[item["table_name"]]
            rows.update(f"{item['path_to_bucket']}/{key}" for key in item["s3_keys"])
        return super().compute_and_store_batch(items, on_bucket_start, on_bucket_done)


class Server:
    """What a test may ask of the running server; ``restart`` starts another
    one on the same stored rows, tables and buckets."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.rows, self.store, self.tables = Rows(), Store(), Tables()
        self.loaded: list[tuple] = []
        self.roles: list[str] = []
        self.databases: list[tuple] = []
        self.threads: list = []
        monkeypatch.setattr(bucket_pipeline, "load_model", self._load_model)
        monkeypatch.setattr(bucket_pipeline, "create_db_user", self.roles.append)
        monkeypatch.setattr(bucket_pipeline, "create_db", self._create_db)
        monkeypatch.setattr(bucket_pipeline, "configure_table", self._configure_table)
        monkeypatch.setattr(bucket_pipeline, "_ready_roles", set())
        monkeypatch.setattr(bucket_pipeline, "_retry_at", {})
        monkeypatch.setattr(bucket_pipeline, "_purged", set())
        monkeypatch.setattr(bucket_pipeline, "get_s3_config", lambda: self.store)
        monkeypatch.setattr(buckets_api, "get_s3_config", lambda: self.store)
        self.start()

    def _load_model(self, cfg, modality, task=None):
        self.loaded.append((cfg["model_type"], cfg["model_name"], modality, task))
        return SimpleNamespace(
            model_name=cfg["model_name"], type="loaded", return_type=cfg["return_type"]
        )

    def _create_db(self, role, name):
        self.databases.append((role, name))
        return self.tables, f"{name}_{role}"

    def _configure_table(self, data_base, sql_cfg, modality, model):  # noqa: ARG002
        data_base.rows.setdefault(sql_cfg["table_name"], set())
        return sql_cfg["table_name"], sql_cfg["store_embeddings"] == "yes", {}

    def start(self, entries=None):
        stack = make_pipeline(self.monkeypatch, entries or {})
        self.cfg, self.tasks, self.ctx = stack.cfg, stack.tasks, stack.ctx
        self.threads.append(stack.threads)
        self.ctx.embedding_backend = IndexingBackend()
        self.monkeypatch.setattr(
            self.cfg, "update_num_objects", lambda b: BucketsCfg.update_num_objects(self.cfg, b)
        )
        self.monkeypatch.setattr(ub, "_store", self.rows)

    def restart(self, entries=None):
        self.start(entries)
        bucket_pipeline.add_stored_buckets(self.cfg)

    def reload(self, entries=None, *, fails=False):
        """The real reload, with *entries* as the content of the config files."""
        fresh = SimpleNamespace(buckets_cfg=BucketsCfg(), user_config_map={})
        for bucket, entry in (entries or {}).items():
            fresh.buckets_cfg.store(bucket, entry)
        patch = self.monkeypatch.setattr
        patch("umrs.server.json_config.load_server_cfg_file", lambda _f: ("", [], {}))
        patch(maintenance, "_provision_all_users", lambda *_a: (fresh, []))
        outcome = maintenance.reload_configuration("conf", self.cfg, {}, log_output=False)
        assert ("error" in outcome) is fails, outcome
        return outcome

    def break_models(self):
        """The model hub is down until the answer is called."""
        load = bucket_pipeline.load_model

        def _down(*_args, **_kwargs):
            raise RuntimeError("hub down")

        self.monkeypatch.setattr(bucket_pipeline, "load_model", _down)
        return lambda: self.monkeypatch.setattr(bucket_pipeline, "load_model", load)

    def index(self, *keys):
        self.tasks.finished.clear()
        answer = client().post(f"{URL}/ready", json={"objects": [{"key": k} for k in keys]})
        assert answer.status_code == 202, answer.text
        assert self.tasks.finished.wait(TIMEOUT)


@pytest.fixture
def server(monkeypatch):
    running = Server(monkeypatch)
    yield running
    for threads in running.threads:
        threads.close()


def _create(**more):
    return client().post("/umrs/buckets", json={**NEW, **more})


def _put(user=OWNER, url=URL, **body):
    return client(user).put(f"{url}/pipeline", json={"modality": "image", **body})


def _status():
    return client().get(f"{URL}/status").json()


def _refused(response, status, code):
    assert (response.status_code, response.headers.get(CODE)) == (status, code), response.text
    return response.json()["detail"]


# -- create, ready, Done -------------------------------------------------------


def test_create_ready_done_without_a_config_file(server):
    created = _create(modality="image", model="clip-vit-b-32")
    assert created.status_code == 201, created.text
    assert created.json()["pipeline"] == {
        "bucket": BUCKET,
        "modality": "image",
        "task": "embedding",
        "model": "clip-vit-b-32",
        "registered_model": None,
        "changed": True,
        "objects_indexed": 0,
        "objects_set_aside": 0,
        "objects_unfinished": 0,
        "message": "Objects sent to POST .../ready are indexed with these settings.",
    }
    assert (_status()["status"], _status()["settings_source"]) == ("Idle", "api")

    server.index("a.png", "b.png")
    body = _status()
    assert (body["status"], body["status_source"], body["objects_indexed"]) == ("Done", "live", 2)
    assert (body["modality"], body["model"]) == ("image", "clip-vit-b-32")


def test_a_create_without_modality_is_the_one_of_before(server):
    created = _create()
    assert (created.status_code, created.json()["pipeline"]) == (201, None)
    assert server.rows.pipelines == {}
    assert _status()["pipeline_configured"] is False
    assert _put().status_code == 200
    assert _status()["pipeline_configured"] is True


def test_the_model_of_a_modality_can_be_left_to_the_server(server):
    _create()
    for modality, model in (("image", "clip-vit-b-32"), ("text_file", "e5-base-v2")):
        assert _put(modality=modality).json()["model"] == model


# -- reload, restart, config file ----------------------------------------------


def test_settings_survive_a_reload_and_a_restart(server):
    _create(modality="image")
    server.index("a.png")
    entry = server.cfg.get(BUCKET)

    server.reload()
    assert server.cfg.get(BUCKET) is entry  # same lock, count and tables
    assert _status()["status"] == "Done"

    server.restart()
    assert server.cfg.get(BUCKET) is not entry
    body = _status()
    assert (body["status"], body["status_source"], body["objects_indexed"]) == (
        "Done",
        "table_count",
        1,
    )
    server.index("b.png")
    assert _status()["objects_indexed"] == 2


def test_a_reload_takes_the_stored_settings_of_another_server(server):
    _create(modality="text")
    server.rows.pipelines[BUCKET] = bucket_pipeline.checked_settings("image")
    server.reload()
    assert _status()["modality"] == "image"


def test_a_reload_that_cannot_read_the_rows_keeps_the_buckets(server):
    _create(modality="image")
    server.rows.error = OSError("database down")
    server.reload()
    assert _status()["pipeline_configured"] is True


def test_one_stored_row_that_does_not_work_costs_only_its_bucket(server):
    _create(modality="image")
    row = ub.UserBucket("alice.proj.bad", OWNER, "proj", "bad")
    for bucket, settings in {
        "alice.proj.bad": {"modality": "image", "task": "embedding", "model": "user_script://x"},
        "alice.proj.odd": {},
    }.items():
        server.rows.rows[bucket] = row
        server.rows.pipelines[bucket] = settings
    server.restart()
    assert list(server.cfg.keys()) == [BUCKET]


def test_a_config_file_entry_wins_and_the_answer_says_so(server):
    _create(modality="image")
    from_file = {BUCKET: bucket_entry(BUCKET, num_objects=3)}
    for start in (server.reload, server.restart):
        start(from_file)
        assert server.cfg.get(BUCKET) is from_file[BUCKET]
        assert _status()["settings_source"] == "config_file"
    detail = _refused(_put(modality="text"), 409, "files.pipeline_in_config_file")
    assert "config file" in detail and "wins" in detail
    assert server.rows.pipelines[BUCKET]["modality"] == "image"

    server.reload()  # the file no longer names the bucket
    assert _status()["settings_source"] == "api"


def _user_file(bucket_alias="photos"):
    return {
        "fullname": "A",
        "username": OWNER,
        "config_file_path": "/x",
        "s3_configuration_file": "/x",
        "experiences": [
            {
                "xp_name": "proj",
                "sql_username": OWNER,
                "modalities": [
                    {
                        "modality": "image",
                        "s3": {"bucket_alias": bucket_alias},
                        "model": {"model_name": "m"},
                        "sql": {"table_name": "t", "store_embeddings": "yes", "meta_data": []},
                    }
                ],
            }
        ],
    }


def _provision_for_real(server, monkeypatch, user_file, load_model):
    """The next reload sets up *user_file* with the real code."""
    for name, value in {
        "create_s3_sql_users": lambda *_a: None,
        "connect_to_s3": lambda *_a: (server.store, "x"),
        "create_db": lambda *_a: (server.tables, "d"),
        "configure_bucket": lambda _s3, alias, xp, user, _location: f"{user}.{xp}.{alias}",
        "configure_table": server._configure_table,
        "load_model": load_model,
    }.items():
        monkeypatch.setattr(provisioning, name, value)
    monkeypatch.setattr(
        "umrs.server.json_config.load_server_cfg_file", lambda _f: ("", [user_file], {})
    )


def _file_model(*_args, **_kwargs):
    return SimpleNamespace(model_name="m", type="loaded", return_type=None)


def _with_a_duplicate():
    """The second experience names BUCKET and is dropped: it has the database
    of the first one."""
    user_file = _user_file("other")
    user_file["experiences"] += _user_file()["experiences"]
    return user_file


def test_a_config_file_entry_dropped_as_a_duplicate_still_wins(server, monkeypatch):
    _create(modality="text_file")
    _provision_for_real(server, monkeypatch, _with_a_duplicate(), _file_model)
    maintenance.reload_configuration("conf", server.cfg, {}, log_output=False)
    assert list(server.cfg.keys()) == ["alice.proj.other"]
    assert _status()["pipeline_configured"] is False
    _refused(_put(modality="text"), 409, "files.pipeline_in_config_file")

    server.reload()  # the file no longer names the bucket
    assert _status()["settings_source"] == "api"


def test_a_config_file_entry_that_fails_still_wins(server, monkeypatch):
    """The real provisioning of a file whose model does not load."""
    _create(modality="text_file")

    def _down(*_args, **_kwargs):
        raise RuntimeError("hub down")

    _provision_for_real(server, monkeypatch, _user_file(), _down)
    outcome = maintenance.reload_configuration("conf", server.cfg, {}, log_output=False)
    assert "hub down" in outcome["error"]
    assert _status()["pipeline_configured"] is False
    _refused(_put(modality="text"), 409, "files.pipeline_in_config_file")

    server.reload()  # the file no longer names the bucket
    assert _status()["settings_source"] == "api"


# -- settings that could not be loaded -----------------------------------------


def test_settings_not_loaded_at_the_start_are_loaded_later(server, monkeypatch):
    _create(modality="image")
    server.index("a.png")
    repair = server.break_models()
    server.restart()
    ready = client().post(f"{URL}/ready", json={"objects": [{"key": "b.png"}]})
    for answer in (client().get(f"{URL}/status"), ready):
        detail = _refused(answer, 503, "files.pipeline_unavailable")
        assert "saved" in detail and "hub down" not in detail

    repair()
    # A status is polled: it does not try the model again at once.
    _refused(client().get(f"{URL}/status"), 503, "files.pipeline_unavailable")
    monkeypatch.setattr(bucket_pipeline, "_retry_at", {})
    assert (_status()["status"], _status()["objects_indexed"]) == ("Done", 1)


def test_rows_not_read_at_the_start_are_read_later(server):
    _create(modality="image")
    server.rows.error = OSError("database down")
    server.restart()
    server.rows.error = None
    assert _status()["settings_source"] == "api"


def test_a_request_does_not_wait_for_the_model_of_another_one(server):
    _create(modality="image")
    server.start()
    with bucket_pipeline._LOAD_LOCK:
        _refused(client().get(f"{URL}/status"), 503, "files.pipeline_unavailable")
    assert _status()["pipeline_configured"] is True


def test_a_reload_that_cannot_load_new_settings_keeps_the_bucket_and_says_so(server):
    _create(modality="image")
    server.index("a.png")
    server.rows.pipelines[BUCKET] = bucket_pipeline.checked_settings("text_file")
    repair = server.break_models()
    outcome = server.reload(fails=True)
    assert BUCKET in outcome["error"] and "hub down" in outcome["error"]
    assert (_status()["modality"], _status()["objects_indexed"]) == ("image", 1)
    repair()
    server.reload()
    assert _status()["modality"] == "text_file"


# -- purge ---------------------------------------------------------------------


def _purge(server, *buckets):
    return json.loads(
        maintenance.handle_purge_buckets(
            "PURGE_BUCKETS", OWNER, json.dumps({"buckets": buckets}), "conf", server.cfg
        )
    )


@pytest.fixture
def purgeable(server, monkeypatch, tmp_path):
    (tmp_path / "admin.s3cfg").write_text("")
    monkeypatch.setattr(
        "umrs.shared.json_config.load_server_cfg_file",
        lambda _f: (str(tmp_path / "admin.s3cfg"), [], {}),
    )
    monkeypatch.setattr(
        "umrs.shared.storage.backends.get_backend",
        lambda: SimpleNamespace(remove_bucket=lambda b, _c: server.store.buckets.discard(b)),
    )
    monkeypatch.setattr(maintenance, "_remove_purged_experiences_from_user_config", lambda *_a: [])
    return server


def test_a_purged_bucket_loses_its_settings_for_good(purgeable):
    server = purgeable
    _create(modality="image")
    client().post("/umrs/buckets", json={**NEW, "alias": "other", "modality": "image"})
    assert _purge(server, f"{BUCKET}-output")["status"] == "ok"
    assert _status()["pipeline_configured"] is True  # only the results are gone

    assert _purge(server, BUCKET)["status"] == "ok"
    for again in (lambda: None, server.reload, server.restart):
        again()
        assert _status()["pipeline_configured"] is False
        assert list(server.cfg.keys()) == ["alice.proj.other"]


def test_a_purge_that_keeps_the_settings_says_so(purgeable):
    _create(modality="image")
    purgeable.rows.error = OSError("database down")
    answer = _purge(purgeable, BUCKET)
    assert (answer["status"], answer["deleted"]) == ("partial", [BUCKET])
    assert "settings were kept" in answer["errors"][0]["error"]


@contextlib.contextmanager
def _busy(work, *args):
    """*work* runs in another thread, from its call of the ``pause`` it gets
    until the end of the block."""
    paused, go = threading.Event(), threading.Event()

    def _pause():
        paused.set()
        assert go.wait(TIMEOUT)

    thread = threading.Thread(target=work, args=(_pause, *args))
    thread.start()
    try:
        assert paused.wait(TIMEOUT)
        yield
    finally:
        go.set()
        thread.join(TIMEOUT)


@pytest.fixture
def impatient(purgeable, monkeypatch):
    """A purge that waits as long as a request would fail its test."""
    monkeypatch.setattr(bucket_pipeline, "LOCK_WAIT_S", 0.2)
    monkeypatch.setattr(bucket_pipeline, "PURGE_WAIT_S", 0.05, raising=False)
    return purgeable


@pytest.mark.parametrize("live", [True, False])
def test_a_purge_does_not_wait_for_a_reload_that_read_the_settings(impatient, live):
    """The reload would bring the bucket back, from the live entry or the row."""
    server = impatient
    _create(modality="image")
    if not live:
        server.start()
    read_rows = server.rows.list_pipelines

    def _reload(pause):
        def _slow_rows():
            rows = read_rows()
            pause()
            return rows

        server.rows.list_pipelines = _slow_rows
        server.reload()

    with _busy(_reload):
        assert _purge(server, BUCKET)["status"] == "ok"
        assert server.rows.pipelines == {}
        assert _status()["pipeline_configured"] is False
    assert list(server.cfg.keys()) == []
    assert bucket_pipeline._purged == set()


def _hold_the_lock(pause):
    with bucket_pipeline.CONFIGURATION_LOCK:
        pause()


def test_a_request_withdraws_what_a_purge_could_not(impatient):
    server = impatient
    _create(modality="image")
    with _busy(_hold_the_lock):
        assert _purge(server, BUCKET)["status"] == "ok"
        for _ in range(2):
            assert _status()["pipeline_configured"] is False
        ready = client().post(f"{URL}/ready", json={"objects": [{"key": "a.png"}]})
        _refused(ready, 409, "files.pipeline_not_configured")
    assert _status()["pipeline_configured"] is False
    assert list(server.cfg.keys()) == []


def test_a_bucket_made_again_after_such_a_purge_keeps_its_new_settings(impatient):
    server = impatient
    _create(modality="image")
    with _busy(_hold_the_lock):
        _purge(server, BUCKET)
    _create(modality="image")
    for again in (lambda: None, server.reload, server.restart):
        again()
        assert _status()["pipeline_configured"] is True


def test_settings_saved_during_a_purge_go_with_the_bucket(impatient):
    server = impatient
    _create()
    save = server.rows.set_pipeline

    def _purge_then_save(bucket, settings):
        purge = threading.Thread(target=_purge, args=(server, bucket))
        purge.start()
        purge.join(TIMEOUT)
        return save(bucket, settings)

    server.rows.set_pipeline = _purge_then_save
    _put()
    assert (server.rows.pipelines, list(server.cfg.keys())) == ({}, [])
    assert _status()["pipeline_configured"] is False


def test_a_purge_of_a_config_file_bucket_never_takes_the_lock(impatient, monkeypatch):
    bucket = "alice.xp.images"
    monkeypatch.setattr(bucket_pipeline, "PURGE_WAIT_S", TIMEOUT)
    impatient.start({bucket: bucket_entry(bucket)})
    with _busy(_hold_the_lock):
        started = time.monotonic()
        assert _purge(impatient, bucket)["status"] == "ok"
        assert time.monotonic() - started < TIMEOUT / 2


def test_a_bucket_known_only_from_a_config_file_says_so_to_its_owner(server):
    server.start({"alice.xp.images": bucket_entry("alice.xp.images")})
    url = "/umrs/buckets/alice.xp.images"
    _refused(_put(url=url), 409, "files.pipeline_in_config_file")
    _refused(_put(url=url, user="bob"), 404, "files.not_found")


def test_settings_wait_for_a_running_reload(server, monkeypatch):
    """Without the shared lock the reload would replace the configuration
    with one that does not know the new settings."""
    _create()
    monkeypatch.setattr(bucket_pipeline, "LOCK_WAIT_S", 0.05)
    reloading, finish = threading.Event(), threading.Event()

    def _slow_load(_file):
        reloading.set()
        assert finish.wait(TIMEOUT)
        return "", [], {}

    monkeypatch.setattr("umrs.server.json_config.load_server_cfg_file", _slow_load)
    thread = threading.Thread(
        target=maintenance.reload_configuration, args=("conf", server.cfg, {}, False)
    )
    thread.start()
    try:
        assert reloading.wait(TIMEOUT)
        _refused(_put(), 503, "files.pipeline_unavailable")
    finally:
        finish.set()
        thread.join(TIMEOUT)
    assert server.rows.pipelines == {}
    assert _put().status_code == 200


def test_new_settings_do_not_disturb_a_loop_over_the_configuration(server):
    server.start({"alice.xp.images": bucket_entry("alice.xp.images")})
    _create()
    for _bucket, _entry in server.cfg.items():
        assert _put().status_code == 200
    assert server.cfg.get(BUCKET) is not None


@pytest.fixture
def start_server(monkeypatch, tmp_path):
    """The real server start with *users* as the config files."""
    import server_umrs

    conf = tmp_path / "conf.json"
    conf.write_text("{}")
    for name, value in {
        "enforce_model_paths": lambda **_k: None,
        "_init_session_curve_provider": lambda: None,
        "_log_zmq_bind": lambda _q: None,
        "MessageQueue": lambda **_k: SimpleNamespace(set_debug=lambda _on: None),
    }.items():
        monkeypatch.setattr(server_umrs, name, value)

    def _start(*users):
        monkeypatch.setattr(server_umrs, "load_server_cfg_file", lambda _f: ("", list(users), {}))
        return server_umrs.perform_initial_config(str(conf), None, True)[1].buckets_cfg

    return _start


def test_the_server_start_adds_the_stored_buckets(server, start_server):
    _create(modality="image")
    assert start_server().get(BUCKET).api_settings == server.rows.pipelines[BUCKET]


def test_the_server_start_lets_a_dropped_duplicate_win(server, monkeypatch, start_server):
    _create(modality="image")
    _provision_for_real(server, monkeypatch, None, _file_model)
    assert list(start_server(_with_a_duplicate()).keys()) == ["alice.proj.other"]


# -- a second PUT --------------------------------------------------------------


def test_other_settings_keep_the_indexed_rows_and_say_what_to_do(server):
    _create(modality="text_file", model="e5-base-v2")
    server.index("a.txt", "b.txt")

    body = _put(modality="text_file", model="all-mpnet-base-v2").json()
    assert (body["changed"], body["objects_indexed"], body["objects_set_aside"]) == (True, 0, 2)
    assert "2 objects" in body["message"] and "index them again" in body["message"]
    status = _status()  # the earlier Done says nothing about the new index
    assert (status["status"], status["objects_indexed"]) == ("Idle", 0)
    server.index("a.txt")
    assert (_status()["status"], _status()["objects_indexed"]) == ("Done", 1)

    back = _put(modality="text_file", model="e5-base-v2").json()
    assert (back["objects_indexed"], back["objects_set_aside"]) == (2, 1)


def _wait(condition):
    deadline = time.monotonic() + TIMEOUT
    while not condition():
        assert time.monotonic() < deadline, _status()
        time.sleep(0.01)


def _ready(key):
    answer = client().post(f"{URL}/ready", json={"objects": [{"key": key}]})
    assert answer.status_code == 202, answer.text


def test_work_of_the_earlier_settings_is_counted_and_never_shown_as_the_new(server):
    """One job runs and two wait when the settings change: they all write to
    the earlier table, so the new index is not "Done"."""
    _create(modality="text_file", model="e5-base-v2")
    backend, old = server.ctx.embedding_backend, server.cfg.get(BUCKET)
    backend.release.clear()
    _ready("a.txt")
    assert backend.started.acquire(timeout=TIMEOUT)
    for key in ("b.txt", "c.txt"):
        _ready(key)
    _wait(lambda: (_status()["submitted"], _status()["waiting"]) == (3, 2))

    body = _put(modality="text_file", model="all-mpnet-base-v2").json()
    assert (body["objects_set_aside"], body["objects_unfinished"]) == (0, 3)
    assert "3 objects are still being indexed" in body["message"]
    assert "index them again" in body["message"]

    backend.release.set()
    _wait(lambda: len(server.tables.rows[old.table_name]) == 3)
    _wait(lambda: sum(row["statuses"][-1] == "Completed" for row in server.tasks.rows) == 3)
    body = _status()
    assert (body["status"], body["objects_indexed"]) == ("Idle", 0)
    assert server.tables.rows[server.cfg.get(BUCKET).table_name] == set()


def test_objects_found_in_the_earlier_index_say_nothing_about_the_new_one(server, monkeypatch):
    """The settings change while the pre-filter looks the objects up."""
    _create(modality="text_file", model="e5-base-v2")
    server.index("a.txt", "b.txt")

    def _change_then_answer(entry, bucket, keys):
        assert _put(modality="text_file", model="all-mpnet-base-v2").status_code == 200
        return {key for key in keys if f"{bucket}/{key}" in server.tables.rows[entry.table_name]}

    monkeypatch.setattr(indexed_prefilter, "_indexed_keys", _change_then_answer)
    server.index("a.txt", "b.txt")
    _wait(lambda: _status()["submitted"] == 0)
    assert (_status()["status"], _status()["objects_indexed"]) == ("Idle", 0)

    _put(modality="text_file", model="e5-base-v2")
    assert (_status()["status"], _status()["objects_indexed"]) == ("Done", 2)


def test_the_same_settings_replace_the_ones_another_server_saved(server, monkeypatch):
    events = []
    monkeypatch.setattr("umrs.api.audit_events.emit_audit", lambda name, **_k: events.append(name))
    _create(modality="image")
    server.rows.pipelines[BUCKET] = bucket_pipeline.checked_settings("text")
    body = _put().json()
    assert body["changed"] is True
    assert "other server" in body["message"] and "reload" in body["message"]
    assert events == ["bucket.pipeline_changed"] * 2
    assert _put().json()["changed"] is False and len(events) == 2


def test_the_same_settings_again_change_nothing(server):
    _create(modality="image")
    entry = server.cfg.get(BUCKET)
    body = _put().json()
    assert (body["changed"], body["objects_set_aside"]) == (False, 0)
    assert server.cfg.get(BUCKET) is entry


# -- refusals ------------------------------------------------------------------


def test_only_the_owner_sets_the_pipeline(server):
    _create()
    server.rows.shared.add("carol")
    missing = _refused(_put("bob", "/umrs/buckets/bob.x.none"), 404, "files.not_found")
    for user in ("bob", "carol"):  # carol may use the bucket's objects
        detail = _refused(_put(user, model="nope"), 404, "files.not_found")
        assert detail == missing.replace("bob.x.none", BUCKET)
    assert server.rows.pipelines == {}


@pytest.mark.parametrize(
    ("body", "allowed"),
    [
        ({"model": "nope"}, "Allowed: clip-vit-b-32"),
        ({"modality": "text", "model": "clip-vit-b-32"}, "Allowed: e5-base-v2, all-mpnet-base-v2"),
        ({"model": "user_script://s3/evil"}, "Allowed: clip-vit-b-32"),
        ({"model": "user_workflow://evil"}, "Allowed: clip-vit-b-32"),
        ({"model": "/srv/models/x"}, "Allowed: clip-vit-b-32"),
        ({"model": "openai://http://elsewhere/v1"}, "Allowed: clip-vit-b-32"),
        ({"modality": "volume"}, "Allowed: image, text, text_file"),
        ({"task": "segmentation"}, "Allowed: embedding"),
    ],
)
def test_a_value_off_the_list_is_400_with_the_allowed_names(server, body, allowed):
    _create()
    detail = _refused(_put(**body), 400, "files.pipeline_settings_invalid")
    assert detail.endswith(allowed)
    assert (server.loaded, server.rows.pipelines) == ([], {})


def test_an_unknown_field_is_refused(server):
    _create()
    assert _put(checkpoint_path="/etc/passwd").status_code == 422


def test_the_presets_name_no_path_url_or_uploaded_code():
    for preset in bucket_pipeline.PRESETS.values():
        assert "://" not in preset.model_type + preset.model_name
        assert not preset.model_name.startswith(("/", ".", "~"))
        assert not {"checkpoint_path", "model_cfg_file"} & set(preset.model_cfg())


def test_a_project_with_its_own_store_is_refused(server, monkeypatch):
    """The pipeline reads the server's store only, also after a restart."""
    bound = SimpleNamespace(endpoint_url="http://project-store:9000")
    _create()
    monkeypatch.setattr(buckets_api, "bucket_store", lambda *_a: bound)
    _refused(_put(), 409, "files.pipeline_not_configured")
    _refused(_create(modality="image"), 409, "files.pipeline_not_configured")
    assert server.rows.pipelines == {}


# -- a request that fails half way ---------------------------------------------


@pytest.mark.parametrize("body", [{"modality": "image", "model": "nope"}, {"model": "e5-base-v2"}])
def test_a_create_with_bad_settings_makes_no_bucket(server, body):
    _refused(_create(**body), 400, "files.pipeline_settings_invalid")
    assert (server.rows.rows, server.store.buckets) == ({}, set())


def test_a_create_on_a_server_without_a_pipeline_makes_no_bucket(server, monkeypatch):
    monkeypatch.setattr(buckets_api, "_pipeline_ctx", None)
    _refused(_create(modality="image"), 503, "files.pipeline_unavailable")
    assert server.store.buckets == set()


def test_a_create_whose_second_part_fails_says_which_part_is_done(server, monkeypatch):
    def _no_model(*_args, **_kwargs):
        raise RuntimeError("hub token abc")

    monkeypatch.setattr(bucket_pipeline, "load_model", _no_model)
    detail = _refused(_create(modality="image"), 503, "files.pipeline_unavailable")
    assert detail.startswith(f"Bucket '{BUCKET}' exists and can be used")
    assert f"PUT /umrs/buckets/{BUCKET}/pipeline" in detail
    assert "hub token" not in detail
    assert BUCKET in server.rows.rows and server.rows.pipelines == {}


@pytest.mark.parametrize("failure", [ConfigRefused("no such column"), OSError("down")])
def test_settings_that_cannot_be_set_up_are_not_saved(server, monkeypatch, failure):
    _create(modality="text")

    def _fail(*_args):
        raise failure

    monkeypatch.setattr(bucket_pipeline, "configure_table", _fail)
    _refused(_put(), 503, "files.pipeline_unavailable")
    assert server.rows.pipelines[BUCKET]["modality"] == _status()["modality"] == "text"


def test_settings_that_cannot_be_saved_are_not_used(server):
    _create()
    server.rows.error = ub.UserBucketError("no database")
    _refused(_put(), 503, "files.bucket_registry_unavailable")
    server.rows.error = None
    assert _status()["pipeline_configured"] is False


def test_a_bucket_missing_from_the_store_is_refused(server):
    _create()
    server.store.buckets.clear()
    _refused(_put(), 500, "files.bucket_unreachable")
    assert server.rows.pipelines == {}


# -- databases and tables ------------------------------------------------------


def test_one_database_per_owner_one_table_per_bucket_and_settings(server):
    _create(modality="image")
    client().post("/umrs/buckets", json={**NEW, "alias": "other", "modality": "image"})
    client("bob").post("/umrs/buckets", json={**NEW, "modality": "image"})
    assert len(set(server.databases)) == len(server.roles) == 2
    assert len({entry.table_name for entry in server.cfg.values()}) == 3


def test_sql_names_fit_and_do_not_show_the_owner():
    long = f"{'o' * 10}.{'p' * 10}.{'a' * 34}"
    table = bucket_pipeline.table_name(long, bucket_pipeline.checked_settings("image"))
    assert len(f"idx_{table}_embedding_hnsw") <= 63
    role = bucket_pipeline.owner_role("Some One@example.org")
    assert role.replace("_", "").isalnum() and len(f"buckets_{role}") <= 63


# -- PostgreSQL ----------------------------------------------------------------


def _check_clear_pipelines(store, bucket, owner, settings):
    for mine in ({"buckets": [bucket]}, {"owner": owner}):
        store.clear_pipelines(["no.such.bucket"], owner="nobody")
        assert store.pipeline_of(bucket) == (owner, settings)
        store.clear_pipelines(**mine)
        assert store.pipeline_of(bucket) is None
        assert store.set_pipeline(bucket, settings) is True


@pytest.mark.skipif(
    os.environ.get("UMRS_TEST_DB_URL") is None, reason="UMRS_TEST_DB_URL is not set"
)
def test_the_entry_and_the_row_in_a_real_database(monkeypatch):
    import psycopg2
    from umrs.migrations import apply_migrations

    url = urlsplit(os.environ["UMRS_TEST_DB_URL"])
    for name, value in {
        "DB_HOST": url.hostname,
        "DB_PORT": str(url.port or 5432),
        "DB_SUPERUSER": url.username,
        "DB_SUPERUSER_PASSWORD": url.password,
        "DB_USER_PASSWORD": "test",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(bucket_pipeline, "_ready_roles", set())
    monkeypatch.setattr(
        bucket_pipeline,
        "load_model",
        lambda cfg, *_a, **_k: SimpleNamespace(
            model_name=cfg["model_name"], embedding_vector_size=3, return_type=None
        ),
    )
    owner = f"a3-{os.getpid()}"
    bucket = f"{owner}.proj.photos"
    pool = SimpleNamespace(
        getconn=lambda: psycopg2.connect(url.geturl()), putconn=lambda conn: conn.close()
    )
    apply_migrations(pool)
    store, cfg = ub.UserBucketStore(lambda: pool), BucketsCfg()
    settings = bucket_pipeline.checked_settings("text_file")
    role = bucket_pipeline.owner_role(owner)
    try:
        with pytest.raises(ub.UserBucketError):
            store.set_pipeline(bucket, settings)  # no row yet
        store.add(ub.UserBucket(bucket, owner, "proj", "photos"))
        for expected in (True, False):
            applied = bucket_pipeline.apply_settings(cfg, store, bucket, owner, settings, None)
            assert applied.changed is expected
        assert (bucket, owner, settings) in store.list_pipelines()
        entry = bucket_pipeline.build_entry(bucket, owner, settings, None)  # table exists now
        assert entry.table_name == applied.entry.table_name
        assert (entry.num_objects, entry.store_embeddings_flag) == (0, True)
        assert entry.data_base.has_column(entry.table_name, "chunk_start")
        _check_clear_pipelines(store, bucket, owner, settings)
    finally:
        sql.drop_db(f"buckets_{role}")
        sql.drop_db_user(role)
        conn = pool.getconn()
        with conn, conn.cursor() as cur:
            cur.execute("DELETE FROM user_buckets WHERE owner_id = %s", (owner,))
        conn.close()
